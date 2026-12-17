/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <taosim/event/serialization/CancellationEvent.hpp>
#include <taosim/event/serialization/L3RecordContainer.hpp>
#include <taosim/event/serialization/OrderEvent.hpp>
#include <taosim/event/serialization/TradeEvent.hpp>
#include <taosim/simulation/util.hpp>
#include <taosim/simulation/serialization/AccountPack.hpp>
#include <taosim/simulation/serialization/LimitOrder.hpp>
#include <taosim/simulation/serialization/NoticePack.hpp>
#include <common.hpp>

#include <boost/algorithm/string.hpp>
#include <msgpack.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>

#include <source_location>
#include <utility>

//-------------------------------------------------------------------------

class Simulation;

//-------------------------------------------------------------------------

namespace taosim::simulation::serialization
{

// A serializable view over a contiguous run of Simulations. Every book id on the wire is
// canonical and each Simulation knows its own numbering (Simulation::bookIdCanon, from its
// bookIdBase), so the view carries no arithmetic of its own: the single-config manager
// passes all of its blocks, the multi-asset request composes one of these per realization
// (a single-element span), and decanonize() on the way back reads the same bases.
struct ValidatorRequest
{
    std::span<const std::unique_ptr<Simulation>> simulations;
    std::filesystem::path logDir;
    // Every level with every order, each book marked 'w': the state a validator keeping books from the events
    // starts from (fullDepthFirstState).
    bool fullDepth{};
    // Books listed whole this once, marked 'w' (canonical ids): asked in the validator's answer ("fullDepthBooks").
    std::set<BookId> fullDepthBooks{};
    // Every N-th publish each book carries 'h', the validator's book checksum computed here (0: never), over the best
    // checksumDepth price levels a side ('hd'; 0: every order).
    uint64_t publishIndex{};
    uint32_t checksumEvery{};
    uint32_t checksumDepth{21};
};

// The answer's "fullDepthBooks": canonical book ids. Anything else is ignored, so a malformed request costs no orders.
inline void readFullDepthBooks(const msgpack::object& v, std::set<BookId>& books)
{
    if (v.type != msgpack::type::ARRAY) return;
    for (const auto& b : v.via.array) {
        if (b.type == msgpack::type::POSITIVE_INTEGER && b.via.u64 <= std::numeric_limits<BookId>::max()) {
            books.insert(static_cast<BookId>(b.via.u64));
        }
    }
}

// A decimal in units of 1e-8 as llround(double * 1e8) gives them, which is what the validator and miners hash. Integer
// arithmetic where that provably agrees: a positive value with at most 8 decimals and under 2^50 units, where the
// double path errs by under a quarter of a unit. The double path otherwise; a decimal-to-double conversion per order
// was most of the checksum's cost.
inline uint64_t checksumUnits(taosim::decimal_t d)
{
    static constexpr uint64_t kPow10[] = {1ull, 10ull, 100ull, 1'000ull, 10'000ull, 100'000ull, 1'000'000ull,
                                          10'000'000ull, 100'000'000ull, 1'000'000'000ull, 10'000'000'000ull};
    int sign{}, exponent{};
    BloombergLP::bdldfp::Uint128 significand;
    if (BloombergLP::bdldfp::DecimalUtil::decompose(&sign, &significand, &exponent, d) == FP_NORMAL
        && sign == 1 && significand.high() == 0 && exponent >= -8 && exponent <= 2) {
        const unsigned __int128 units = static_cast<unsigned __int128>(significand.low()) * kPow10[exponent + 8];
        if (units < (1ull << 50)) {
            return static_cast<uint64_t>(units);
        }
    }
    return static_cast<uint64_t>(std::llround(taosim::util::decimal2double(d) * 1e8));
}

// The book checksum the validator and miners hash: the sum of splitmix64(id ^ mix(side ^ mix(price ^ mix(quantity))))
// over the resting orders with a quantity, price and quantity as llround(double * 1e8). A validator keeping the book
// from the events compares its copy with it, exactly. depth 0 covers every order; otherwise the orders of the best
// `depth` price levels a side that hold a quantity, which is what miners act on: an order wrong deeper in the book is
// caught once it reaches them.
inline uint64_t bookChecksum(const auto& book, uint32_t depth = 0)
{
    auto mix = [](uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    uint64_t h{};
    auto add = [&](auto first, auto last) {  // best level first
        for (uint32_t levels = 0; first != last && (depth == 0 || levels < depth); ++first) {
            const auto price = checksumUnits(first->price());
            bool quantity = false;
            for (const auto& order : *first) {
                const auto q = checksumUnits(order->m_volume);
                if (q == 0) continue;
                quantity = true;
                const uint64_t side = std::to_underlying(order->m_direction);
                h += mix(static_cast<uint64_t>(order->m_id) ^ mix(side ^ mix(price ^ mix(q))));
            }
            levels += quantity;
        }
    };
    add(book->buyQueue().rbegin(), book->buyQueue().rend());
    add(book->sellQueue().begin(), book->sellQueue().end());
    return h;
}

}  // taosim::simulation::serialization

//-------------------------------------------------------------------------

namespace msgpack
{

MSGPACK_API_VERSION_NAMESPACE(MSGPACK_DEFAULT_API_NS)
{

namespace adaptor
{

template<>
struct pack<taosim::simulation::serialization::ValidatorRequest>
{
    template<typename Stream>
    msgpack::packer<Stream>& operator()(
        msgpack::packer<Stream>& o,
        const taosim::simulation::serialization::ValidatorRequest& v) const
    {
        using namespace std::string_literals;

        static constexpr auto ctx = std::source_location::current().function_name();

        const auto& representativeSimulation = v.simulations.front();
        const auto bookCount = static_cast<uint32_t>(ranges::accumulate(
            v.simulations
                | views::transform([](const auto& simulation) {
                    return simulation->exchange()->books().size();
                }),
            size_t{}));
        const auto remoteAgentCount = ranges::count_if(
            views::keys(representativeSimulation->exchange()->accounts()),
            [](AgentId agentId) {
                return agentId >= 0; 
            });

        // An exchange under dirtyAccountsOnly says so and lists each book's shared fee rates: the validator then
        // fills in the account entries it leaves out and may ask for every account in full. Without it the state
        // is exactly as before.
        const bool dirtyAccountsOnly = representativeSimulation->exchange()->dirtyAccountsOnly();
        o.pack_map(dirtyAccountsOnly ? 9 : 7);
        // The engine reads the handshake header: a validator that does too answers with it.
        o.pack("tsn"s);
        o.pack(1);
        if (dirtyAccountsOnly) {
            o.pack("dirtyAccountsOnly"s);
            o.pack(true);
        }

        // Log directory.
        o.pack("logDir"s);
        o.pack(v.logDir.string());

        // Timestamp.
        o.pack("timestamp"s);
        o.pack(representativeSimulation->currentTimestamp());

        // Model.
        o.pack("model"s);
        o.pack("im"s);

        // Books.
        o.pack("books"s);
        o.pack_map(bookCount);
        for (const auto& simulation : v.simulations) {
            const auto exchange = simulation->exchange();
            for (const auto& book : exchange->books()) {
                const BookId bookIdCanon = simulation->bookIdCanon(book->id());

                o.pack(bookIdCanon);

                const bool whole = v.fullDepth || v.fullDepthBooks.contains(bookIdCanon);
                const bool hashed = v.checksumEvery != 0 && v.publishIndex % v.checksumEvery == 0;
                o.pack_map(6 + Trade::packRemaining + whole + 2 * hashed);

                o.pack("i"s);
                o.pack(bookIdCanon);

                if (whole) {
                    o.pack("w"s);
                    o.pack(true);
                }
                if (hashed) {
                    o.pack("h"s);
                    o.pack(taosim::simulation::serialization::bookChecksum(book, v.checksumDepth));
                    o.pack("hd"s);
                    o.pack(v.checksumDepth);
                }

                if (Trade::packRemaining) {
                    o.pack("k"s);
                    o.pack(exchange->signals().at(book->id())->publishedEvents);
                }

                o.pack("r"s);
                o.pack(exchange->clearingManager().feePolicy()->makerTakerRatio(book->id(), 0));

                // THE RATES THE ENGINE ACTUALLY APPLIES, alongside the ratio they derive from.
                // Sent rather than recomputed downstream: a consumer deriving these from a
                // curve of its own has no way to match the engine's parameters or getRates' zero-MTR
                // early return, and would display plausible rates the venue never charged. Same 'fs'/'mk'/'tk' shape a trade's fees already use.
                o.pack("fs"s);
                {
                    const auto rates = exchange->clearingManager().feePolicy()->getRates(book->id(), 0);
                    o.pack_map(2);
                    o.pack("mk"s);
                    o.pack(rates.maker);
                    o.pack("tk"s);
                    o.pack(rates.taker);
                }

                o.pack("e"s);
                o.pack(exchange->L3Record().at(book->id()));

                auto packLevel = [&](auto& o, const taosim::book::TickContainer& v) {
                    o.pack_map(3);

                    o.pack("p"s);
                    o.pack(v.price());
                
                    o.pack("q"s);
                    o.pack(v.volume());

                    o.pack("o"s);
                    if (v.empty()) {
                        o.pack_nil();
                    }
                    else {
                        o.pack_array(v.size());
                        for (const auto& order : v) {
                            o.pack_map(8);

                            o.pack("y"s);
                            o.pack("o"s);

                            o.pack("i"s);
                            o.pack(order->m_id);

                            o.pack("c"s);
                            o.pack(book->orderToClientInfo().at(order->m_id).clientOrderId);

                            o.pack("t"s);
                            o.pack(order->m_timestamp);

                            o.pack("q"s);
                            o.pack(order->m_volume);

                            o.pack("s"s);
                            o.pack(order->m_direction);

                            o.pack("p"s);
                            if (auto limitOrder = std::dynamic_pointer_cast<::LimitOrder>(order)) {
                                o.pack(limitOrder->m_price);
                            } else {
                                o.pack_nil();
                            }

                            o.pack("l"s);
                            o.pack(order->m_leverage);
                        }
                    }
                };

                auto packLevelBroad = [&](auto& o, const taosim::book::TickContainer& v) {
                    o.pack_map(2);

                    o.pack("p"s);
                    o.pack(v.price());

                    o.pack("q"s);
                    o.pack(v.volume());
                };

                // Whole: every level of either side. The views below take the depths as signed counts, so "no limit"
                // is the deeper side's size rather than the largest size_t, which they would read as -1.
                const auto maxDepth = whole
                    ? std::max(book->buyQueue().size(), book->sellQueue().size())
                    : book->maxDepth();
                const auto detailedDepth = whole ? maxDepth : book->detailedDepth();

                const auto& buyQueue = book->buyQueue();
                o.pack("b"s);
                o.pack_array(std::min(buyQueue.size(), maxDepth));
                for (const auto& level : buyQueue | views::reverse | views::take(detailedDepth)) {
                    packLevel(o, level);
                }
                auto broadBuyView = buyQueue
                    | views::reverse
                    | views::drop(detailedDepth)
                    | views::take(maxDepth - detailedDepth);
                for (const auto& level : broadBuyView) {
                    packLevelBroad(o, level);
                }
    
                const auto& sellQueue = book->sellQueue();
                o.pack("a"s);
                o.pack_array(std::min(sellQueue.size(), maxDepth));
                for (const auto& level : sellQueue | views::take(detailedDepth)) {
                    packLevel(o, level);
                }
                auto broadSellView = sellQueue
                    | views::drop(detailedDepth)
                    | views::take(maxDepth - detailedDepth);
                for (const auto& level : broadSellView) {
                    packLevelBroad(o, level);
                }
            }
        }

        // Accounts.
        o.pack("accounts"s);
        o.pack_map(remoteAgentCount);

        // A book's rates, computed once: an untiered policy prices every agent it covers the same on a book (the
        // dynamic fee follows the book's maker/taker ratio), and computing them is decimal pow and exp.
        std::map<BookId, taosim::matching::Fees> bookRates;
        for (AgentId agentId : views::keys(representativeSimulation->exchange()->accounts())) {
            if (agentId < 0) continue;

            o.pack(agentId);

            uint32_t entries{};
            for (const auto& simulation : v.simulations) {
                entries += taosim::simulation::serialization::entriesPacked(*simulation, agentId);
            }
            o.pack_map(entries);
            for (const auto& simulation : v.simulations) {
                taosim::simulation::serialization::packAccount(o, *simulation, agentId, bookRates);
            }
        }

        if (dirtyAccountsOnly) {
            o.pack("bookFees"s);
            taosim::simulation::serialization::packBookFees(o, v.simulations, bookRates);
        }

        // Notices.
        o.pack("notices"s);

        // Book ids are canonized at write time by handing each notice its source block's
        // offset; the buffered payload objects are never mutated.
        struct NoticeWithOffset
        {
            Message::Ptr msg;
            BookId bookIdOffset;
        };

        auto collectiveRemoteResponses = [&] {
            std::unordered_map<std::string, uint32_t> msgTypeToCount{
                { "RESPONSE_DISTRIBUTED_RESET_AGENT", 0 },
                { "ERROR_RESPONSE_DISTRIBUTED_RESET_AGENT", 0 }
            };
            std::set<std::string> lifecycleSeen;
            auto checkGlobalDuplicate = [&](Message::Ptr msg) -> bool {
                const auto payload = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
                if (payload == nullptr) {
                    // A LIFECYCLE NOTICE IS NOT A RESPONSE, AND DROPPING IT HERE BROKE THE ONE PATH
                    // THAT WAS SUPPOSED TO CARRY IT.
                    //
                    // This guard exists so the reset-dedup below can cast safely. It also silently
                    // removed every notice whose payload is not an agent response -- which is exactly
                    // EVENT_SIMULATION_START (StartSimulationPayload) and EVENT_SIMULATION_END
                    // (EmptyPayload). The consequence is that the fan-out further down, which goes to
                    // the trouble of naming those two payload types and pushing them to EVERY agent,
                    // could never receive one: it has been unreachable since it was written, and so
                    // has NoticePack's EVENT_SIMULATION_END branch.
                    //
                    // Without this, the published state carries an empty notice list for every
                    // agent and the end event reaches only the lifecycle HTTP, so an agent cannot be
                    // told a simulation started or ended by the route every other event takes.
                    //
                    // Let exactly the two lifecycle notices the fan-out handles through
                    // (isLifecycleNotice, by type and payload together) -- not everything, because
                    // packNotice reads any other notice as an agent's response. Anything else that is
                    // not a response is dropped, and said so.
                    if (!taosim::simulation::serialization::isLifecycleNotice(msg)) {
                        fmt::println(
                            "PUBLISH : DROPPED A NOTICE OF TYPE '{:.64}' : its payload is not an agent's response",
                            msg->type);
                        return false;
                    }
                    // ONE PER PUBLISH, NOT ONE PER REALIZATION. Every block's proxy queues its own
                    // copy of a global event, so a multi-book wrapper would hand each agent one
                    // identical start and end notice per realization. The agent dispatch calls
                    // onStart inside its notice loop, so that would be one onStart call per block
                    // for a single simulation starting. Deduplicated here, by the same counter this function
                    // already uses for reset notices, which is the thing it is named for.
                    return lifecycleSeen.emplace(msg->type).second;
                }
                auto relevantPayload = [&] {
                    const auto pld = payload->payload;
                    return std::dynamic_pointer_cast<ResetAgentsResponsePayload>(pld) != nullptr
                        || std::dynamic_pointer_cast<ResetAgentsErrorResponsePayload>(pld) != nullptr;
                };
                if (!relevantPayload()) return true;
                auto it = msgTypeToCount.find(msg->type);
                if (it == msgTypeToCount.end()) return true;
                if (it->second > 0) return false;
                it->second++;
                return true;
            };
            std::vector<NoticeWithOffset> res;
            for (const auto& simulation : v.simulations) {
                // The notice's source realization offsets its local book ids by its
                // canonical base at pack time (NoticePack.hpp), so the buffered payload
                // objects are never mutated.
                const BookId bookIdOffset = simulation->bookIdBase();
                // A background without a DistributedProxyAgent is a purely-local
                // constituent: it publishes books/accounts but produces no notices.
                if (simulation->proxy() == nullptr) continue;
                for (const auto& msg : simulation->proxy()->messages()) {
                    if (!checkGlobalDuplicate(msg)) continue;
                    res.push_back({msg, bookIdOffset});
                }
                simulation->proxy()->clearMessages();
            }
            return res;
        }();
        // SORT ON WHAT THE AGENT IS TOLD, which for a scheduled lifecycle notice is its arrival
        // rather than the moment it was queued. See NoticePack.hpp: the end event is queued at the
        // simulation's start and arrives at its end, so ordering by occurrence put it first in the
        // final update's notice list. Ordinary notices are unaffected -- their occurrence and arrival
        // are the same timestamp -- so this only moves the two lifecycle events to where they belong.
        auto effectiveTimestamp = [](const Message::Ptr& msg) {
            return taosim::simulation::serialization::isLifecycleNotice(msg) ? msg->arrival : msg->occurrence;
        };
        ranges::sort(
            collectiveRemoteResponses,
            [&](auto&& lhs, auto&& rhs) {
                const auto lt = effectiveTimestamp(lhs.msg);
                const auto rt = effectiveTimestamp(rhs.msg);
                if (lt != rt) {
                    return lt < rt;
                }
                return lhs.msg->arrival - lhs.msg->occurrence
                    > rhs.msg->arrival - rhs.msg->occurrence;
            });
        const auto remoteResponsesPerAgent = [&] {
            std::map<AgentId, std::vector<NoticeWithOffset>> res;
            for (const auto& notice : collectiveRemoteResponses) {
                if (taosim::simulation::serialization::isLifecycleNotice(notice.msg)) {
                    for (auto agentId : views::keys(representativeSimulation->exchange()->accounts())) {
                        if (agentId < 0) continue;
                        res[agentId].push_back(notice);
                    }
                    continue;
                }
                const auto pld =
                    std::dynamic_pointer_cast<DistributedAgentResponsePayload>(notice.msg->payload);
                if (pld == nullptr) {
                    throw std::runtime_error{fmt::format(
                        "{}: Failed to cast to DistributedAgentResponsePayload in 'remoteResponsesPerAgent'", ctx)};
                }
                res[pld->agentId].push_back(notice);
            }
            return res;
        }();

        auto packNotice = [&](auto& o, const NoticeWithOffset& notice) {
            // Body lives in NoticePack.hpp so the exchange mechanism serializes notices with the very
            // same code. See that header for why.
            taosim::simulation::serialization::packNotice(
                o, notice.msg, v.logDir.string(), std::string{ctx}, notice.bookIdOffset);
        };

        // Under the ids the accounts are listed by, not 0 to the count less one: with ids that do not run from 0, an
        // agent's notices went missing and an id with no account was listed.
        o.pack_map(remoteAgentCount);
        for (AgentId agentId : views::keys(representativeSimulation->exchange()->accounts())) {
            if (agentId < 0) continue;
            o.pack(agentId);
            auto it = remoteResponsesPerAgent.find(agentId);
            if (it == remoteResponsesPerAgent.end()) {
                o.pack_array(0);
            } else {
                const auto& notices = it->second;
                o.pack_array(notices.size());
                for (const auto& notice : notices) {
                    packNotice(o, notice);
                }
            }
        }

        return o;
    }
};

}  // namespace adaptor

}  // MSGPACK_API_VERSION_NAMESPACE

}  // namespace msgpack

//-------------------------------------------------------------------------
