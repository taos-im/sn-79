/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#include <taosim/simulation/util.hpp>

#include "Simulation.hpp"
#include <taosim/message/ExchangeAgentMessagePayloads.hpp>
#include <taosim/message/MessagePayload.hpp>
#include <taosim/message/MultiBookMessagePayloads.hpp>

#include <fmt/core.h>

#include <charconv>
#include <limits>
#include <utility>

//-------------------------------------------------------------------------

namespace taosim::simulation
{

//-------------------------------------------------------------------------

Message::Ptr canonize(Message::Ptr msg, uint32_t blockIdx, uint32_t blockDim)
{
    const auto payload = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);

    if (payload == nullptr) return msg;

    auto canonizeBookId = [=](BookId& bookId) -> void {
        bookId = blockIdx * blockDim + bookId;
    };

    if (const auto pld = std::dynamic_pointer_cast<PlaceOrderMarketPayload>(payload->payload)) {
        canonizeBookId(pld->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<PlaceOrderMarketResponsePayload>(payload->payload)) {
        canonizeBookId(pld->requestPayload->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<PlaceOrderMarketErrorResponsePayload>(payload->payload)) {
        canonizeBookId(pld->requestPayload->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<PlaceOrderLimitPayload>(payload->payload)) {
        canonizeBookId(pld->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<PlaceOrderLimitResponsePayload>(payload->payload)) {
        canonizeBookId(pld->requestPayload->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<PlaceOrderLimitErrorResponsePayload>(payload->payload)) {
        canonizeBookId(pld->requestPayload->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<ReplaceOrderPayload>(payload->payload)) {
        canonizeBookId(pld->replacement->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<ReplaceOrderErrorResponsePayload>(payload->payload)) {
        canonizeBookId(pld->requestPayload->replacement->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<RetrieveOrdersPayload>(payload->payload)) {
        canonizeBookId(pld->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<RetrieveOrdersResponsePayload>(payload->payload)) {
        canonizeBookId(pld->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<CancelOrdersPayload>(payload->payload)) {
        canonizeBookId(pld->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<ClosePositionsPayload>(payload->payload)) {
        canonizeBookId(pld->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<CancelOrdersResponsePayload>(payload->payload)) {
        canonizeBookId(pld->requestPayload->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<CancelOrdersErrorResponsePayload>(payload->payload)) {
        canonizeBookId(pld->requestPayload->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<RetrieveL1Payload>(payload->payload)) {
        canonizeBookId(pld->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<RetrieveL1ResponsePayload>(payload->payload)) {
        canonizeBookId(pld->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<RetrieveL1ExtPayload>(payload->payload)) {
        canonizeBookId(pld->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<RetrieveL1ExtResponsePayload>(payload->payload)) {
        canonizeBookId(pld->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<RetrieveL2Payload>(payload->payload)) {
        canonizeBookId(pld->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<RetrieveL2ResponsePayload>(payload->payload)) {
        canonizeBookId(pld->bookId);
    }
    else if (const auto pld = std::dynamic_pointer_cast<EventTradePayload>(payload->payload)) {
        canonizeBookId(pld->bookId);
        canonizeBookId(pld->context.bookId);
    }

    return msg;
}

//-------------------------------------------------------------------------

namespace
{

// Applies `decanonizeBookId` to the book id(s) a validator instruction names and hands
// back the canonical id it carried, or nothing when the payload names no book.
template<typename Rewrite>
std::optional<BookId> rewriteBookId(
    const std::shared_ptr<DistributedAgentResponsePayload>& payload, Rewrite&& decanonizeBookId)
{
    return [&] -> std::optional<BookId> {
        if (const auto pld = std::dynamic_pointer_cast<PlaceOrderMarketPayload>(payload->payload)) {
            return decanonizeBookId(pld->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<PlaceOrderMarketResponsePayload>(payload->payload)) {
            return decanonizeBookId(pld->requestPayload->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<PlaceOrderMarketErrorResponsePayload>(payload->payload)) {
            return decanonizeBookId(pld->requestPayload->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<PlaceOrderLimitPayload>(payload->payload)) {
            return decanonizeBookId(pld->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<PlaceOrderLimitResponsePayload>(payload->payload)) {
            return decanonizeBookId(pld->requestPayload->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<PlaceOrderLimitErrorResponsePayload>(payload->payload)) {
            return decanonizeBookId(pld->requestPayload->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<ReplaceOrderPayload>(payload->payload)) {
            return decanonizeBookId(pld->replacement->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<ReplaceOrderErrorResponsePayload>(payload->payload)) {
            return decanonizeBookId(pld->requestPayload->replacement->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<RetrieveOrdersPayload>(payload->payload)) {
            return decanonizeBookId(pld->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<RetrieveOrdersResponsePayload>(payload->payload)) {
            return decanonizeBookId(pld->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<CancelOrdersPayload>(payload->payload)) {
            return decanonizeBookId(pld->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<ClosePositionsPayload>(payload->payload)) {
            return decanonizeBookId(pld->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<CancelOrdersResponsePayload>(payload->payload)) {
            return decanonizeBookId(pld->requestPayload->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<CancelOrdersErrorResponsePayload>(payload->payload)) {
            return decanonizeBookId(pld->requestPayload->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<RetrieveL1Payload>(payload->payload)) {
            return decanonizeBookId(pld->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<RetrieveL1ResponsePayload>(payload->payload)) {
            return decanonizeBookId(pld->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<RetrieveL1ExtPayload>(payload->payload)) {
            return decanonizeBookId(pld->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<RetrieveL1ExtResponsePayload>(payload->payload)) {
            return decanonizeBookId(pld->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<RetrieveL2Payload>(payload->payload)) {
            return decanonizeBookId(pld->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<RetrieveL2ResponsePayload>(payload->payload)) {
            return decanonizeBookId(pld->bookId);
        }
        if (const auto pld = std::dynamic_pointer_cast<EventTradePayload>(payload->payload)) {
            decanonizeBookId(pld->bookId);
            return decanonizeBookId(pld->context.bookId);
        }
        return {};
    }();
}

}  // namespace

//-------------------------------------------------------------------------

DecanonizeResult decanonize(Message::Ptr msg, uint32_t blockDim, uint32_t blockCount)
{
    const auto payload = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);

    if (payload == nullptr) return {.msg = msg, .blockIdx = {}};

    std::optional<uint32_t> block;
    const auto bookIdCanon = rewriteBookId(payload, [&](BookId& bookId) -> BookId {
        if (bookId / blockDim >= blockCount) return bookId;
        block = bookId / blockDim;
        return std::exchange(bookId, bookId % blockDim);
    });

    return {
        .msg = msg,
        .blockIdx = block,
        .unrouted = bookIdCanon.has_value() && !block.has_value()
    };
}

//-------------------------------------------------------------------------

std::optional<RealizationRoute> routeCanonicalBookId(
    uint32_t canon, std::span<const uint32_t> bases, std::span<const uint32_t> counts)
{
    for (size_t i = bases.size(); i-- > 0;) {
        if (canon < bases[i]) continue;
        if (canon - bases[i] < counts[i]) {
            return RealizationRoute{.idx = static_cast<uint32_t>(i), .local = canon - bases[i]};
        }
        return {};
    }
    return {};
}

//-------------------------------------------------------------------------

DecanonizeResult decanonize(
    Message::Ptr msg, std::span<const uint32_t> bases, std::span<const uint32_t> counts)
{
    const auto payload = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);

    if (payload == nullptr) return {.msg = msg, .blockIdx = {}};

    std::optional<uint32_t> realization;
    const auto bookIdCanon = rewriteBookId(payload, [&](BookId& bookId) -> BookId {
        if (const auto route = routeCanonicalBookId(bookId, bases, counts)) {
            realization = route->idx;
            return std::exchange(bookId, route->local);
        }
        return bookId;
    });

    return {
        .msg = msg,
        .blockIdx = realization,
        .unrouted = bookIdCanon.has_value() && !realization.has_value()
    };
}

//-------------------------------------------------------------------------

void queueValidatorResponse(
    Message::Ptr response, const std::vector<std::unique_ptr<Simulation>>& blocks, uint32_t blockDim)
{
    const auto [msg, blockIdx, unrouted] =
        decanonize(std::move(response), blockDim, static_cast<uint32_t>(blocks.size()));
    if (unrouted) {
        fmt::println("Dropping a validator instruction that names a book no block owns");
        return;
    }
    if (!blockIdx) {
        for (const auto& block : blocks) {
            block->queueMessage(msg);
        }
        return;
    }
    blocks.at(*blockIdx)->queueMessage(msg);
}

//-------------------------------------------------------------------------

std::optional<DeliveredSeed> readStepSeed(const msgpack::object& batch)
{
    if (batch.type != msgpack::type::MAP) return std::nullopt;
    const msgpack::object* seed{};
    for (const auto& [k, v] : batch.via.map) {
        if (k.type == msgpack::type::STR && k.as<std::string_view>() == "seed") seed = &v;
    }
    if (seed == nullptr || seed->type != msgpack::type::ARRAY || seed->via.array.size < 2) return std::nullopt;
    const auto& round = seed->via.array.ptr[0];
    const auto& randomness = seed->via.array.ptr[1];
    if (round.type != msgpack::type::POSITIVE_INTEGER) return std::nullopt;
    uint64_t word{};
    if (randomness.type == msgpack::type::BIN && randomness.via.bin.size >= 8) {
        for (size_t i = 0; i < 8; ++i) {
            word = (word << 8) | static_cast<uint8_t>(randomness.via.bin.ptr[i]);
        }
    }
    else if (randomness.type == msgpack::type::STR && randomness.via.str.size >= 16) {
        // Exactly 16 hex digits: no sign, white space or 0x prefix, and no seed from a prefix of them.
        const char* first = randomness.via.str.ptr;
        const auto [end, ec] = std::from_chars(first, first + 16, word, 16);
        if (ec != std::errc{} || end != first + 16) return std::nullopt;
    }
    else {
        return std::nullopt;
    }
    return DeliveredSeed{.round = round.as<uint64_t>(), .word = word};
}

//-------------------------------------------------------------------------

namespace
{
std::string_view msgpackTypeName(msgpack::type::object_type t)
{
    switch (t) {
    case msgpack::type::NIL: return "NIL";
    case msgpack::type::BOOLEAN: return "BOOLEAN";
    case msgpack::type::POSITIVE_INTEGER: return "POSITIVE_INTEGER";
    case msgpack::type::NEGATIVE_INTEGER: return "NEGATIVE_INTEGER";
    case msgpack::type::FLOAT32: return "FLOAT32";
    case msgpack::type::FLOAT64: return "FLOAT64";
    case msgpack::type::STR: return "STR";
    case msgpack::type::BIN: return "BIN";
    case msgpack::type::ARRAY: return "ARRAY";
    case msgpack::type::MAP: return "MAP";
    case msgpack::type::EXT: return "EXT";
    }
    return "UNKNOWN";
}
}  // namespace

bool answersState(const msgpack::object& answer, Timestamp published)
{
    if (answer.type != msgpack::type::MAP) return true;
    for (const auto& [k, v] : answer.via.map) {
        if (k.type != msgpack::type::STR || k.as<std::string_view>() != "answers") continue;
        if (v.type != msgpack::type::POSITIVE_INTEGER) {
            // taken as before, so the check is off for this answer; said, so it is not off without a trace
            fmt::println("VALIDATOR ANSWER : an 'answers' of msgpack type {} cannot be read; taken as the answer",
                msgpackTypeName(v.type));
            return true;
        }
        return v.as<uint64_t>() == static_cast<uint64_t>(published);
    }
    return true;
}

//-------------------------------------------------------------------------

LateStates readLateStates(const msgpack::object& batch)
{
    if (batch.type != msgpack::type::MAP) return {};
    const msgpack::object* late{};
    for (const auto& [k, v] : batch.via.map) {
        if (k.type == msgpack::type::STR && k.as<std::string_view>() == "late") late = &v;
    }
    if (late == nullptr || late->type != msgpack::type::MAP) return {};
    LateStates states;
    for (const auto& [agent, state] : late->via.map) {
        // Both checked before either is converted, so an entry that cannot be read is skipped, not thrown on.
        const bool readable = agent.type == msgpack::type::POSITIVE_INTEGER
            && std::cmp_less_equal(agent.via.u64, std::numeric_limits<AgentId>::max())
            && state.type == msgpack::type::POSITIVE_INTEGER;
        if (readable) states.insert_or_assign(static_cast<AgentId>(agent.via.u64), Timestamp{state.via.u64});
    }
    return states;
}

//-------------------------------------------------------------------------

namespace
{

[[nodiscard]] bool marksExternal(const msgpack::object& item) noexcept
{
    if (item.type != msgpack::type::MAP) return false;
    for (const auto& [k, val] : item.via.map) {
        const auto named = k.type == msgpack::type::STR
            && std::string_view{k.via.str.ptr, k.via.str.size} == "external";
        if (named) return val.type == msgpack::type::BOOLEAN && val.via.boolean;
    }
    return false;
}

}  // namespace

void tagLateAnswer(const msgpack::object& item, const Message::Ptr& instruction, const LateStates& late)
{
    if (late.empty() || marksExternal(item)) return;
    const auto envelope = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(instruction->payload);
    if (envelope == nullptr) return;
    if (const auto it = late.find(envelope->agentId); it != late.end()) envelope->lateState = it->second;
}

//-------------------------------------------------------------------------

std::optional<std::vector<CappedPair>> readCappedPairs(const msgpack::object& batch)
{
    if (batch.type != msgpack::type::MAP) return std::nullopt;
    const msgpack::object* capped{};
    for (const auto& [k, v] : batch.via.map) {
        if (k.type == msgpack::type::STR && k.as<std::string_view>() == "capped") capped = &v;
    }
    if (capped == nullptr) return std::nullopt;
    std::vector<CappedPair> pairs;
    if (capped->type != msgpack::type::ARRAY) return pairs;
    for (const auto& entry : capped->via.array) {
        if (entry.type != msgpack::type::ARRAY || entry.via.array.size != 2) continue;
        const auto& agent = entry.via.array.ptr[0];
        const auto& book = entry.via.array.ptr[1];
        if (agent.type != msgpack::type::POSITIVE_INTEGER || book.type != msgpack::type::POSITIVE_INTEGER) continue;
        pairs.emplace_back(agent.as<AgentId>(), book.as<BookId>());
    }
    return pairs;
}

//-------------------------------------------------------------------------

std::vector<std::vector<CappedPair>> splitCappedPairs(
    std::span<const CappedPair> pairs, std::span<const uint32_t> bases, std::span<const uint32_t> counts)
{
    std::vector<std::vector<CappedPair>> split(bases.size());
    for (const auto& [agent, book] : pairs) {
        if (const auto route = routeCanonicalBookId(static_cast<uint32_t>(book), bases, counts)) {
            split[route->idx].emplace_back(agent, route->local);
        }
    }
    return split;
}

//-------------------------------------------------------------------------

std::vector<std::vector<CappedPair>> splitCappedPairs(
    std::span<const CappedPair> pairs, uint32_t blockDim, uint32_t blockCount)
{
    std::vector<std::vector<CappedPair>> split(blockCount);
    for (const auto& [agent, book] : pairs) {
        if (book / blockDim < blockCount) split[book / blockDim].emplace_back(agent, book % blockDim);
    }
    return split;
}

//-------------------------------------------------------------------------

}  // namespace taosim::simulation

//-------------------------------------------------------------------------