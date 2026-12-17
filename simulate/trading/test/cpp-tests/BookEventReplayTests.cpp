/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#include "MultiBookExchangeAgent.hpp"
#include "Order.hpp"
#include "Simulation.hpp"
#include "Trade.hpp"
#include "formatting.hpp"
#include "util.hpp"
#include <taosim/book/Book.hpp>
#include <taosim/decimal/decimal.hpp>
#include <taosim/matching/ClearingManager.hpp>
#include <taosim/message/PayloadFactory.hpp>
#include <taosim/serialization/msgpack/common.hpp>
#include <taosim/simulation/serialization/ValidatorRequest.hpp>

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <msgpack.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <random>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <vector>

//-------------------------------------------------------------------------
// A validator keeps every book from the events the engine publishes (taos/im/protocol/delta.py), so every change
// to a resting order's volume must reach the events in a form that rebuilds the book exactly. Each test drives the
// book down the paths that change volume -- leveraged fills, a dust remainder, a remainder ghosted for want of a
// reservation, cancels, self-trade prevention, and a random walk over all of them -- and after every operation
// replays that step's packed events onto a kept copy the way delta.py does. The copy must then equal the engine's
// book order for order (price and quantity in units of 1e-8), and k must advance by the number of events.

using namespace taosim;
using namespace taosim::book;
using namespace taosim::matching;
using namespace taosim::literals;

using namespace testing;

namespace fs = std::filesystem;

namespace
{

const auto kTestDataPath = fs::path{__FILE__}.parent_path() / "data";

// volumeDecimals in MultiAgentFees.xml.
constexpr uint32_t kVolumeDecimals = 4;

Timestamp nextTimestamp() noexcept
{
    static Timestamp ts{};
    return ++ts;
}

[[nodiscard]] int64_t units(double x)
{
    return std::llround(x * 1e8);
}

//-------------------------------------------------------------------------

struct KeptOrder
{
    uint32_t side;
    double price;
    double volume;
    double leverage;
};

using KeptBook = std::map<OrderID, KeptOrder>;

// (side, price, volume) in units of 1e-8, of the orders with a volume.
using Orders = std::map<OrderID, std::tuple<uint32_t, int64_t, int64_t>>;

// delta.py's Book._take: a trade takes its leveraged quantity / (1 + leverage) off the order's own volume unless
// the engine sends what is left (Mr, Tr); a cancel takes own volume.
void take(KeptBook& kept, OrderID id, double quantity, bool trade, std::optional<double> left)
{
    const auto it = kept.find(id);
    if (it == kept.end()) return;
    auto& order = it->second;
    const double rest =
        left.value_or(order.volume - (trade ? quantity / (1.0 + order.leverage) : quantity));
    if (rest <= 1e-9) {
        kept.erase(it);
    }
    else {
        order.volume = rest;
    }
}

// delta.py's Book.apply over one step's packed events. Returns the number of trades.
size_t replayEvents(KeptBook& kept, const msgpack::object& events)
{
    size_t trades{};
    for (const auto& event : std::span{events.via.array.ptr, events.via.array.size}) {
        std::map<std::string, msgpack::object> field;
        for (const auto& kv : std::span{event.via.map.ptr, event.via.map.size}) {
            field[kv.key.as<std::string>()] = kv.val;
        }
        auto number = [&](const char* key) -> std::optional<double> {
            const auto it = field.find(key);
            if (it == field.end() || it->second.is_nil()) return std::nullopt;
            return it->second.as<double>();
        };
        const auto type = field.at("y").as<std::string>();
        if (type == "o") {
            if (number("p") && number("q").value_or(0.0) > 0.0) {
                kept[field.at("i").as<OrderID>()] = {
                    .side = field.at("s").as<uint32_t>(),
                    .price = *number("p"),
                    .volume = *number("q"),
                    .leverage = number("l").value_or(0.0)
                };
            }
        }
        else if (type == "t") {
            ++trades;
            EXPECT_TRUE(number("Mr") && number("Tr")) << "a trade without the remaining volumes";
            take(kept, field.at("Mi").as<OrderID>(), *number("q"), true, number("Mr"));
            take(kept, field.at("Ti").as<OrderID>(), *number("q"), true, number("Tr"));
        }
        else if (type == "c") {
            take(kept, field.at("i").as<OrderID>(), number("q").value_or(0.0), false, std::nullopt);
        }
    }
    return trades;
}

[[nodiscard]] Orders keptOrders(const KeptBook& kept)
{
    Orders orders;
    for (const auto& [id, order] : kept) {
        if (const auto volume = units(order.volume); volume != 0) {
            orders[id] = {order.side, units(order.price), volume};
        }
    }
    return orders;
}

[[nodiscard]] Orders engineOrders(const Book& book)
{
    Orders orders;
    for (const auto* side : {&book.buyQueue(), &book.sellQueue()}) {
        for (const auto& level : *side) {
            for (const auto& order : level) {
                const auto volume = units(util::decimal2double(order->volume()));
                if (volume == 0) continue;
                orders[order->id()] = {
                    std::to_underlying(order->direction()),
                    units(util::decimal2double(level.price())),
                    volume};
            }
        }
    }
    return orders;
}

// delta.py's book checksum written again, over every order of a kept copy: the sum of
// splitmix64(id ^ mix(side ^ mix(price ^ mix(quantity)))), price and quantity in units of 1e-8.
[[nodiscard]] uint64_t checksumOf(const Orders& orders)
{
    auto mix = [](uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    uint64_t h{};
    for (const auto& [id, order] : orders) {
        const auto& [side, price, volume] = order;
        h += mix(static_cast<uint64_t>(id)
            ^ mix(side ^ mix(static_cast<uint64_t>(price) ^ mix(static_cast<uint64_t>(volume)))));
    }
    return h;
}

[[nodiscard]] std::map<std::string, msgpack::object> fieldsOf(const msgpack::object& map)
{
    std::map<std::string, msgpack::object> fields;
    for (const auto& kv : std::span{map.via.map.ptr, map.via.map.size}) {
        fields[kv.key.as<std::string>()] = kv.val;
    }
    return fields;
}

//-------------------------------------------------------------------------

class BookEventReplayTest : public Test
{
public:
    static constexpr AgentId agent1 = -1, agent2 = -2, agent3 = -3, agent4 = -4;
    static constexpr std::array<AgentId, 4> kAgents{agent1, agent2, agent3, agent4};
    const BookId bookId{};

    taosim::util::Nodes nodes;
    std::unique_ptr<Simulation> simulation;
    MultiBookExchangeAgent* exchange{};
    Book::Ptr book;
    KeptBook kept;
    uint64_t lastK{};
    size_t trades{};

    [[nodiscard]] LimitOrder::Ptr tryPlaceLimit(
        AgentId agentId,
        OrderDirection direction,
        decimal_t volume,
        decimal_t price,
        decimal_t leverage = 0_dec,
        STPFlag stpFlag = STPFlag::CO)
    {
        const auto payload = MessagePayload::create<PlaceOrderLimitPayload>(
            direction, volume, price, leverage, bookId, Currency::BASE, std::nullopt, false,
            TimeInForce::GTC, std::nullopt, stpFlag);
        const auto result = exchange->clearingManager().handleOrder(
            LimitOrderDesc{.agentId = agentId, .payload = payload});
        if (result.ec != OrderErrorCode::VALID) {
            return nullptr;
        }
        return book->placeLimitOrder(
            OrderClientContext{agentId},
            nextTimestamp(),
            result.orderSize,
            payload->direction,
            payload->price,
            payload->leverage,
            payload->stpFlag);
    }

    LimitOrder::Ptr placeLimit(
        AgentId agentId,
        OrderDirection direction,
        decimal_t volume,
        decimal_t price,
        decimal_t leverage = 0_dec,
        STPFlag stpFlag = STPFlag::CO)
    {
        auto order = tryPlaceLimit(agentId, direction, volume, price, leverage, stpFlag);
        if (!order) {
            throw std::runtime_error{fmt::format(
                "limit {}@{} x{} by agent {} rejected", volume, price, leverage, agentId)};
        }
        return order;
    }

    [[nodiscard]] MarketOrder::Ptr tryPlaceMarket(
        AgentId agentId, OrderDirection direction, decimal_t volume, decimal_t leverage = 0_dec)
    {
        const auto payload = MessagePayload::create<PlaceOrderMarketPayload>(
            direction, volume, leverage, bookId, Currency::BASE, std::nullopt, STPFlag::CO);
        const auto result = exchange->clearingManager().handleOrder(
            MarketOrderDesc{.agentId = agentId, .payload = payload});
        if (result.ec != OrderErrorCode::VALID) {
            return nullptr;
        }
        return book->placeMarketOrder(
            OrderClientContext{agentId},
            nextTimestamp(),
            result.orderSize,
            payload->direction,
            payload->leverage,
            payload->stpFlag);
    }

    MarketOrder::Ptr placeMarket(
        AgentId agentId, OrderDirection direction, decimal_t volume, decimal_t leverage = 0_dec)
    {
        auto order = tryPlaceMarket(agentId, direction, volume, leverage);
        if (!order) {
            throw std::runtime_error{fmt::format(
                "market {} x{} by agent {} rejected", volume, leverage, agentId)};
        }
        return order;
    }

    // As MultiBookExchangeAgent::handleDistributedCancelOrders cancels: the book, then cancelLog, which advances k.
    bool cancel(OrderID id, std::optional<decimal_t> volume = {})
    {
        const auto agentId = book->orderToClientInfo().at(id).agentId;
        if (!book->cancelOrder(id, volume)) return false;
        exchange->signals().at(bookId)->cancelLog(CancellationWithLogContext(
            taosim::event::Cancellation{id, volume},
            std::make_shared<CancellationLogContext>(agentId, bookId, simulation->currentTimestamp())));
        return true;
    }

    // One published step: its events replayed onto the kept copy, which must then be the engine's book.
    void publish(std::string_view what)
    {
        SCOPED_TRACE(what);
        taosim::serialization::HumanReadableStream stream{1uz << 16};
        msgpack::pack(stream, exchange->L3Record().at(bookId));
        const auto handle = msgpack::unpack(stream.data(), stream.size());
        const auto& events = handle.get();
        trades += replayEvents(kept, events);
        const auto k = exchange->signals().at(bookId)->publishedEvents;
        EXPECT_EQ(k - lastK, uint64_t{events.via.array.size}) << "k counts every published event";
        lastK = k;
        EXPECT_EQ(keptOrders(kept), engineOrders(*book));
        EXPECT_EQ(checksumOf(keptOrders(kept)), taosim::simulation::serialization::bookChecksum(book))
            << "the engine's checksum is the kept copy's";
        exchange->L3Record().clear();
    }

    // This book as a state lists it, under the request's switches; its fields point into the handle.
    [[nodiscard]] std::map<std::string, msgpack::object> listedBook(
        taosim::simulation::serialization::ValidatorRequest request, msgpack::object_handle& handle) const
    {
        request.simulations = std::span{&simulation, 1};
        request.logDir = fs::temp_directory_path();
        taosim::serialization::HumanReadableStream buffer;
        msgpack::pack(buffer, request);
        handle = msgpack::unpack(buffer.data(), buffer.size());
        const auto books = fieldsOf(handle.get()).at("books");
        for (const auto& kv : std::span{books.via.map.ptr, books.via.map.size}) {
            if (kv.key.as<BookId>() == bookId) return fieldsOf(kv.val);
        }
        throw std::runtime_error{"the book is not in the state"};
    }

    // 30 price levels a side, more than the configured 21.
    void deepBook()
    {
        for (int level = 0; level < 30; ++level) {
            const auto offset = decimal_t{level} * DEC(0.25);
            placeLimit(agent1, OrderDirection::BUY, DEC(0.1), 290_dec - offset);
            placeLimit(agent2, OrderDirection::BUY, DEC(0.2), 290_dec - offset);
            placeLimit(agent3, OrderDirection::SELL, DEC(0.1), 310_dec + offset);
        }
    }

protected:
    void SetUp() override
    {
        Trade::packRemaining = true;
        nodes = taosim::util::parseSimulationFile(kTestDataPath / "MultiAgentFees.xml");
        simulation = std::make_unique<Simulation>();
        simulation->setDebug(false);
        simulation->configure(nodes.simulation);
        exchange = simulation->exchange();
        book = exchange->books()[bookId];
        for (auto name : {"agent1", "agent2", "agent3", "agent4"}) {
            exchange->accounts().registerLocal(name);
        }
        exchange->L3Record().clear();
        lastK = exchange->signals().at(bookId)->publishedEvents;
    }

    void TearDown() override { Trade::packRemaining = false; }
};

}  // namespace

//-------------------------------------------------------------------------

TEST_F(BookEventReplayTest, LeveragedRestingBidFilledInPieces)
{
    // 1 + 0.5 does not divide the fills exactly, so the engine rounds the own volume on every fill.
    const auto resting = placeLimit(agent4, OrderDirection::BUY, DEC(1.0), 299_dec, DEC(0.5));
    publish("leveraged bid");
    for (const auto take : {DEC(0.1), DEC(0.3333), DEC(0.0001), DEC(0.7)}) {
        placeMarket(agent1, OrderDirection::SELL, take);
        publish(fmt::format("market sell {}", take));
    }
    placeMarket(agent2, OrderDirection::SELL, DEC(5.0));
    publish("market sell takes the rest");
    EXPECT_EQ(resting->volume(), 0_dec);
    EXPECT_GE(trades, 5uz);
}

//-------------------------------------------------------------------------

TEST_F(BookEventReplayTest, LeveragedRestingAskFilledByLimitBuys)
{
    placeLimit(agent3, OrderDirection::SELL, DEC(2.0), 301_dec, DEC(3.0));
    placeLimit(agent4, OrderDirection::SELL, DEC(1.0), 302_dec);
    publish("leveraged and plain asks");
    placeLimit(agent1, OrderDirection::BUY, DEC(1.0), 301_dec);
    publish("limit buy inside the leveraged level");
    placeLimit(agent2, OrderDirection::BUY, DEC(9.5), 302_dec);
    publish("limit buy sweeps both levels and rests its remainder");
    EXPECT_GE(trades, 3uz);
}

//-------------------------------------------------------------------------

TEST_F(BookEventReplayTest, LeveragedAggressorRestsItsRemainder)
{
    placeLimit(agent4, OrderDirection::SELL, DEC(1.0), 301_dec);
    placeLimit(agent3, OrderDirection::SELL, DEC(1.0), 302_dec);
    publish("two asks");
    const auto taker = placeLimit(agent1, OrderDirection::BUY, DEC(1.5), 302_dec, DEC(1.0));
    publish("leveraged limit buy takes both and rests");
    EXPECT_GT(taker->volume(), 0_dec);
    placeMarket(agent2, OrderDirection::SELL, DEC(0.4));
    publish("market sell into the leveraged remainder");
    EXPECT_GE(trades, 3uz);
}

//-------------------------------------------------------------------------

TEST_F(BookEventReplayTest, DustRemainderAfterAFillIsZeroed)
{
    // Total volume 3.0003; a fill of 3.0002 leaves an own remainder of 0.0000333..., which rounds to zero at the
    // book's four volume decimals, so the engine zeroes it without any event of its own.
    const auto resting = placeLimit(agent4, OrderDirection::BUY, DEC(1.0001), 299_dec, DEC(2.0));
    placeLimit(agent3, OrderDirection::BUY, DEC(1.0), 298_dec);
    publish("leveraged bid");
    placeMarket(agent1, OrderDirection::SELL, DEC(3.0002));
    publish("market sell leaves dust");
    EXPECT_EQ(resting->volume(), 0_dec);
}

//-------------------------------------------------------------------------

TEST_F(BookEventReplayTest, RemainderWithoutReservationIsPublishedAsCancel)
{
    const auto resting = placeLimit(agent4, OrderDirection::BUY, DEC(1.0), 299_dec);
    placeLimit(agent3, OrderDirection::BUY, DEC(1.0), 298_dec);
    publish("two bids");
    exchange->accounts()[agent4][bookId].releaseReservation(resting->id(), bookId);
    placeMarket(agent1, OrderDirection::SELL, DEC(0.5));
    publish("market sell meets a remainder without reservation");
    EXPECT_EQ(resting->volume(), 0_dec);
    EXPECT_EQ(trades, 1uz);  // the ghosted best level does not stop the sell: it trades with the 298 bid
}

//-------------------------------------------------------------------------

TEST_F(BookEventReplayTest, CancelsTakeOwnVolume)
{
    const auto plain = placeLimit(agent1, OrderDirection::BUY, DEC(1.5), 299_dec);
    const auto leveraged = placeLimit(agent2, OrderDirection::BUY, DEC(2.0), 299_dec, DEC(1.0));
    publish("plain and leveraged bids");
    ASSERT_TRUE(cancel(leveraged->id(), DEC(0.25)));
    publish("partial cancel of the leveraged bid");
    ASSERT_TRUE(cancel(plain->id(), DEC(0.4)));
    publish("partial cancel of the plain bid");
    ASSERT_TRUE(cancel(leveraged->id()));
    publish("full cancel of the leveraged bid");
    ASSERT_TRUE(cancel(plain->id(), DEC(5.0)));
    publish("cancel of more than rests");
}

//-------------------------------------------------------------------------

TEST_F(BookEventReplayTest, SelfTradePreventionCancels)
{
    placeLimit(agent4, OrderDirection::BUY, DEC(1.0), 299_dec);
    placeLimit(agent3, OrderDirection::BUY, DEC(1.0), 299_dec);
    publish("own and other bids");
    placeLimit(agent4, OrderDirection::SELL, DEC(0.5), 299_dec, 0_dec, STPFlag::CO);
    publish("CO cancels the resting own bid");
    placeLimit(agent1, OrderDirection::SELL, DEC(1.0), 301_dec);
    publish("ask");
    placeLimit(agent1, OrderDirection::BUY, DEC(0.5), 301_dec, 0_dec, STPFlag::CN);
    publish("CN drops the incoming bid");
}

//-------------------------------------------------------------------------

// fullDepthFirstState, or the book named in the validator's fullDepthBooks: the state lists every order of every level,
// marked 'w', and seeds a copy equal to the engine's book; any other state keeps the configured depth (maxDepth 21).
TEST_F(BookEventReplayTest, FullDepthStateSeedsTheWholeBook)
{
    deepBook();

    auto expectWhole = [&](const std::map<std::string, msgpack::object>& listed) {
        ASSERT_TRUE(listed.contains("w"));
        EXPECT_TRUE(listed.at("w").as<bool>());
        KeptBook seeded;
        size_t levels{};
        for (const char* side : {"b", "a"}) {
            const auto& ladder = listed.at(side);
            levels += ladder.via.array.size;
            for (const auto& level : std::span{ladder.via.array.ptr, ladder.via.array.size}) {
                if (const auto orders = fieldsOf(level).at("o"); !orders.is_nil()) {
                    replayEvents(seeded, orders);  // a listed order has an order event's fields
                }
            }
        }
        EXPECT_EQ(levels, book->buyQueue().size() + book->sellQueue().size());
        EXPECT_EQ(keptOrders(seeded), engineOrders(*book));
    };
    auto expectCut = [&](const std::map<std::string, msgpack::object>& listed) {
        EXPECT_FALSE(listed.contains("w"));
        EXPECT_EQ(listed.at("b").via.array.size, book->maxDepth());
    };

    msgpack::object_handle first, asked, other, plain;
    {
        SCOPED_TRACE("first state");
        expectWhole(listedBook({.fullDepth = true}, first));
    }
    {
        SCOPED_TRACE("asked for");
        expectWhole(listedBook({.fullDepthBooks = {bookId}}, asked));
    }
    {
        SCOPED_TRACE("another book asked for");
        expectCut(listedBook({.fullDepthBooks = {bookId + 1}}, other));
    }
    {
        SCOPED_TRACE("nothing asked");
        expectCut(listedBook({}, plain));
    }
}

// bookChecksumEvery: every N-th state each book carries the checksum over its best bookChecksumDepth levels a side.
TEST_F(BookEventReplayTest, ChecksumOnEveryNthState)
{
    deepBook();
    using taosim::simulation::serialization::bookChecksum;
    ASSERT_NE(bookChecksum(book, 21), bookChecksum(book)) << "levels past the 21st count only at depth 0";
    for (uint64_t index = 0; index < 4; ++index) {
        SCOPED_TRACE(index);
        msgpack::object_handle handle;
        const auto listed = listedBook({.publishIndex = index, .checksumEvery = 2, .checksumDepth = 21}, handle);
        ASSERT_EQ(listed.contains("h"), index % 2 == 0);
        if (index % 2 == 0) {
            EXPECT_EQ(listed.at("h").as<uint64_t>(), bookChecksum(book, 21));
            EXPECT_EQ(listed.at("hd").as<uint32_t>(), 21u);
        }
    }
    msgpack::object_handle off;
    EXPECT_FALSE(listedBook({}, off).contains("h")) << "0: never";
}

// The checksum's units come from integer arithmetic where that provably agrees with llround(double * 1e8), which
// the validator and miners hash; every value outside that domain takes the double path itself.
TEST(BookChecksum, IntegerUnitsMatchTheDoublePath)
{
    using taosim::simulation::serialization::checksumUnits;
    using BloombergLP::bdldfp::DecimalUtil;
    const auto viaDouble = [](taosim::decimal_t d) {
        return static_cast<uint64_t>(std::llround(taosim::util::decimal2double(d) * 1e8));
    };
    std::mt19937_64 rng{7};
    for (int i = 0; i < 200'000; ++i) {
        const int places = static_cast<int>(rng() % 11);
        const auto coefficient = static_cast<long long>(rng() % 10'000'000'000'000ull);
        const taosim::decimal_t d = DecimalUtil::multiplyByPowerOf10(taosim::decimal_t{coefficient}, -places);
        ASSERT_EQ(checksumUnits(d), viaDouble(d)) << coefficient << "e-" << places;
    }
    for (const taosim::decimal_t d : {DEC(0.0), DEC(0.00000001), DEC(1e2), DEC(300.06), DEC(26.7862), DEC(0.000000005),
                                      DEC(0.123456789), DEC(22517998.13685248), DEC(9.0e7), -DEC(1.5)}) {
        EXPECT_EQ(checksumUnits(d), viaDouble(d)) << d;
    }
}

//-------------------------------------------------------------------------

// The answer's fullDepthBooks: book ids are taken, anything else is ignored rather than failing the answer.
TEST(FullDepthBooks, OnlyBookIdsAreTaken)
{
    auto read = [](const auto& value) {
        taosim::serialization::HumanReadableStream buffer;
        msgpack::pack(buffer, value);
        const auto handle = msgpack::unpack(buffer.data(), buffer.size());
        std::set<BookId> books;
        taosim::simulation::serialization::readFullDepthBooks(handle.get(), books);
        return books;
    };
    EXPECT_EQ(read(std::vector<uint64_t>{3, 64, 3}), (std::set<BookId>{3, 64}));
    EXPECT_EQ(read(std::vector<int64_t>{-1, 5}), (std::set<BookId>{5}));
    EXPECT_EQ(read(std::vector<uint64_t>{uint64_t{1} << 40, 7}), (std::set<BookId>{7}));
    EXPECT_EQ(read(std::vector<std::string>{"3"}), std::set<BookId>{});
    EXPECT_EQ(read(true), std::set<BookId>{});
}

//-------------------------------------------------------------------------

TEST_F(BookEventReplayTest, RandomWalkReplaysEveryStep)
{
    std::mt19937 rng{20261009};
    std::uniform_int_distribution<int> percent{0, 99};
    std::uniform_int_distribution<int> priceTicks{-12, 12};
    std::uniform_int_distribution<int> volumeTicks{1, 300};
    std::uniform_int_distribution<size_t> agentIndex{0, kAgents.size() - 1};
    std::uniform_int_distribution<int> leveragePick{0, 9};

    auto randomPrice = [&] { return 300_dec + decimal_t{priceTicks(rng)} * DEC(0.25); };
    auto randomVolume = [&] { return decimal_t{volumeTicks(rng)} * DEC(0.01); };
    auto randomLeverage = [&] {
        const auto pick = leveragePick(rng);
        return pick < 5 ? 0_dec : pick < 7 ? DEC(1.0) : pick < 9 ? DEC(0.5) : DEC(2.0);
    };
    auto randomDirection = [&] {
        return percent(rng) < 50 ? OrderDirection::BUY : OrderDirection::SELL;
    };
    auto liveOrders = [&] {
        std::vector<LimitOrder::Ptr> live;
        for (const auto& [id, order] : book->orderIdMap()) {
            if (order->volume() > 0_dec) live.push_back(order);
        }
        return live;
    };
    auto pick = [&](const auto& live) {
        return live[std::uniform_int_distribution<size_t>{0, live.size() - 1}(rng)];
    };

    size_t cancels{}, markets{};
    for (int step = 0; step < 800; ++step) {
        const auto agentId = kAgents[agentIndex(rng)];
        const auto action = percent(rng);
        if (action < 55) {
            std::ignore = tryPlaceLimit(
                agentId, randomDirection(), randomVolume(), randomPrice(), randomLeverage());
        }
        else if (action < 75) {
            if (const auto live = liveOrders(); !live.empty()) {
                const auto order = pick(live);
                const auto part = util::round(order->volume() * DEC(0.5), kVolumeDecimals);
                std::ignore = part > 0_dec && percent(rng) < 50
                    ? cancel(order->id(), part)
                    : cancel(order->id());
                ++cancels;
            }
        }
        else if (action < 95) {
            if (tryPlaceMarket(agentId, randomDirection(), randomVolume(), randomLeverage())) {
                ++markets;
            }
        }
        else {
            book->clearFilledOrders();
        }
        publish(fmt::format("step {}", step));
        if (HasFailure()) break;
    }
    EXPECT_GT(trades, 150uz);
    EXPECT_GT(cancels, 80uz);
    EXPECT_GT(markets, 60uz);
}

//-------------------------------------------------------------------------
