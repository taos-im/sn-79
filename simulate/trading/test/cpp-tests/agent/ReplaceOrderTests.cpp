/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */

// A miner's replace of its resting limit order, in simulation mode. A replace
// names the resting order and carries its replacement's limit fields. The exchange cancels the order and places the
// replacement at the back of its level, or moves nothing: the replacement is checked first, with the old order's
// reservation and its place among the agent's open orders counted free, and a replace refused for any reason leaves
// the old order resting where it was, under its id, with its reservation. A success is answered with the cancel's
// notice for the old order, then the placement's notice for the replacement; a refusal with one
// ERROR_RESPONSE_DISTRIBUTED_REPLACE_ORDER, packed for the miner as ERDRO. The replacement keeps the old order's book,
// side, delegate and settlement; a replace naming leverage, a stop-loss or a take-profit is refused.

#include "MultiBookExchangeAgent.hpp"
#include "Simulation.hpp"
#include "util.hpp"
#include <taosim/message/ExchangeAgentMessagePayloads.hpp>
#include <taosim/message/MultiBookMessagePayloads.hpp>
#include <taosim/message/PayloadFactory.hpp>
#include <taosim/message/serialization/helpers.hpp>
#include <taosim/serialization/msgpack/common.hpp>
#include <taosim/simulation/serialization/NoticePack.hpp>
#include <taosim/simulation/util.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <range/v3/algorithm/count_if.hpp>
#include <range/v3/algorithm/find.hpp>
#include <range/v3/algorithm/sort.hpp>

#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

//-------------------------------------------------------------------------

using namespace taosim::literals;

using testing::Test;

namespace fs = std::filesystem;

//-------------------------------------------------------------------------

namespace
{

const auto kTestDataPath = fs::path{__FILE__}.parent_path().parent_path() / "data";

constexpr BookId kBookId{};
constexpr AgentId kTrader{0};
constexpr AgentId kCounterparty{1};
constexpr ClientOrderID kClientId{9};

[[nodiscard]] PlaceOrderLimitPayload::Ptr limit(
    OrderDirection direction, taosim::decimal_t volume, taosim::decimal_t price, BookId bookId = kBookId)
{
    return MessagePayload::create<PlaceOrderLimitPayload>(direction, volume, price, bookId);
}

[[nodiscard]] ReplaceOrderPayload::Ptr replace(
    OrderID orderId, OrderDirection direction, taosim::decimal_t volume, taosim::decimal_t price)
{
    auto replacement = limit(direction, volume, price);
    replacement->clientOrderId = kClientId;
    return MessagePayload::create<ReplaceOrderPayload>(orderId, std::move(replacement));
}

class ReplaceOrderTest : public Test
{
protected:
    void SetUp() override { configure(kTestDataPath / "MultiAgentFees.xml"); }

    void configure(const fs::path& file)
    {
        nodes = taosim::util::parseSimulationFile(file);
        simulation = std::make_unique<Simulation>();
        simulation->setDebug(false);
        simulation->configure(nodes.simulation);
        exchange = simulation->exchange();
        ASSERT_NE(exchange, nullptr);
        book = exchange->books().at(kBookId);
    }

    void send(std::string type, AgentId agentId, MessagePayload::Ptr payload)
    {
        exchange->receiveMessage(Message::create(
            simulation->currentTimestamp(),
            simulation->currentTimestamp(),
            "DISTRIBUTED_PROXY_AGENT",
            "EXCHANGE",
            std::move(type),
            MessagePayload::create<DistributedAgentResponsePayload>(agentId, std::move(payload))));
    }

    // The exchange's answers to the proxy, in the order they were sent.
    [[nodiscard]] std::vector<Message::Ptr> answers() const
    {
        auto entries = simulation->messageQueue().queue().underlying();
        ranges::sort(entries, [](const auto& lhs, const auto& rhs) { return lhs.id < rhs.id; });
        std::vector<Message::Ptr> res;
        for (const auto& entry : entries) {
            const auto& msg = entry.pmsg.msg;
            if (ranges::find(msg->targets, std::string{"DISTRIBUTED_PROXY_AGENT"}) != msg->targets.end()) {
                res.push_back(msg);
            }
        }
        return res;
    }

    [[nodiscard]] std::vector<std::string> answerTypes() const
    {
        std::vector<std::string> res;
        for (const auto& msg : answers()) res.push_back(msg->type);
        return res;
    }

    template<typename T>
    [[nodiscard]] std::shared_ptr<T> answer(std::string_view type) const
    {
        for (const auto& msg : answers()) {
            if (msg->type != type) continue;
            const auto wrapped = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
            return wrapped ? std::dynamic_pointer_cast<T>(wrapped->payload) : nullptr;
        }
        return nullptr;
    }

    [[nodiscard]] std::string refusal() const
    {
        const auto error = answer<ReplaceOrderErrorResponsePayload>("ERROR_RESPONSE_DISTRIBUTED_REPLACE_ORDER");
        return error && error->errorPayload ? error->errorPayload->message : std::string{"no refusal"};
    }

    OrderID rest(AgentId agentId, PlaceOrderLimitPayload::Ptr payload)
    {
        send("DISTRIBUTED_PLACE_ORDER_LIMIT", agentId, std::move(payload));
        const auto ack = answer<PlaceOrderLimitResponsePayload>("RESPONSE_DISTRIBUTED_PLACE_ORDER_LIMIT");
        EXPECT_NE(ack, nullptr) << "the resting order was not placed";
        const auto id = ack ? ack->id : OrderID{};
        simulation->messageQueue() = taosim::message::MessageQueue{};
        return id;
    }

    OrderID rest(AgentId agentId, OrderDirection direction, taosim::decimal_t volume, taosim::decimal_t price)
    {
        return rest(agentId, limit(direction, volume, price));
    }

    // The ids resting at `price` on `side`, front of the queue first.
    [[nodiscard]] std::vector<OrderID> level(OrderDirection side, taosim::decimal_t price) const
    {
        std::vector<OrderID> ids;
        for (const auto& lvl : side == OrderDirection::BUY ? book->buyQueue() : book->sellQueue()) {
            if (lvl.price() != price) continue;
            for (const auto& order : lvl) ids.push_back(order->id());
        }
        return ids;
    }

    [[nodiscard]] taosim::accounting::Balances& balances(AgentId agentId) const
    {
        return exchange->accounts().at(agentId).at(kBookId);
    }

    [[nodiscard]] taosim::decimal_t reservedQuote(AgentId agentId, OrderID id) const
    {
        return balances(agentId).quote->getReservation(id).value_or(0_dec);
    }

    taosim::util::Nodes nodes;
    std::unique_ptr<Simulation> simulation;
    MultiBookExchangeAgent* exchange{};
    taosim::book::Book::Ptr book;
};

}  // namespace

//-------------------------------------------------------------------------

TEST_F(ReplaceOrderTest, AReplaceCancelsTheOrderAndRestsTheReplacementAtTheBackOfItsLevel)
{
    const auto old = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);
    const auto other = rest(kCounterparty, OrderDirection::BUY, 1_dec, 100_dec);

    send("DISTRIBUTED_REPLACE_ORDER", kTrader, replace(old, OrderDirection::BUY, 2_dec, 100_dec));

    EXPECT_FALSE(book->getOrder(old).has_value()) << "the old order still rests";
    EXPECT_THAT(
        answerTypes(),
        testing::ElementsAre("RESPONSE_DISTRIBUTED_CANCEL_ORDERS", "RESPONSE_DISTRIBUTED_PLACE_ORDER_LIMIT"));
    const auto cancel = answer<CancelOrdersResponsePayload>("RESPONSE_DISTRIBUTED_CANCEL_ORDERS");
    ASSERT_NE(cancel, nullptr);
    EXPECT_THAT(cancel->orderIds, testing::ElementsAre(old));
    const auto placed = answer<PlaceOrderLimitResponsePayload>("RESPONSE_DISTRIBUTED_PLACE_ORDER_LIMIT");
    ASSERT_NE(placed, nullptr);
    EXPECT_EQ(placed->requestPayload->clientOrderId, std::optional{kClientId});
    EXPECT_THAT(level(OrderDirection::BUY, 100_dec), testing::ElementsAre(other, placed->id));
    const auto replacement = book->getOrder(placed->id);
    ASSERT_TRUE(replacement.has_value());
    EXPECT_EQ((*replacement)->volume(), 2_dec);
}

TEST_F(ReplaceOrderTest, TheOldOrdersReservationCountsFreeForItsReplacement)
{
    // 50001 quote: 40000 rests in the old order, and its replacement needs 45000 of the whole.
    const auto old = rest(kTrader, OrderDirection::BUY, 400_dec, 100_dec);

    send("DISTRIBUTED_REPLACE_ORDER", kTrader, replace(old, OrderDirection::BUY, 450_dec, 100_dec));

    ASSERT_EQ(refusal(), "no refusal");
    const auto placed = answer<PlaceOrderLimitResponsePayload>("RESPONSE_DISTRIBUTED_PLACE_ORDER_LIMIT");
    ASSERT_NE(placed, nullptr);
    EXPECT_EQ(reservedQuote(kTrader, old), 0_dec);
    EXPECT_EQ(balances(kTrader).quote->getReserved(), reservedQuote(kTrader, placed->id));
    EXPECT_GT(reservedQuote(kTrader, placed->id), 0_dec);
}

TEST_F(ReplaceOrderTest, ARefusedReplacementMovesNothing)
{
    const auto old = rest(kTrader, OrderDirection::BUY, 400_dec, 100_dec);
    const auto other = rest(kCounterparty, OrderDirection::BUY, 1_dec, 100_dec);
    const auto reservedBefore = reservedQuote(kTrader, old);
    const auto freeBefore = balances(kTrader).quote->getFree();

    send("DISTRIBUTED_REPLACE_ORDER", kTrader, replace(old, OrderDirection::BUY, 600_dec, 100_dec));

    EXPECT_EQ(refusal(), "INSUFFICIENT_QUOTE");
    EXPECT_THAT(answerTypes(), testing::ElementsAre("ERROR_RESPONSE_DISTRIBUTED_REPLACE_ORDER"));
    EXPECT_THAT(level(OrderDirection::BUY, 100_dec), testing::ElementsAre(old, other)) << "the old order moved";
    EXPECT_EQ(reservedQuote(kTrader, old), reservedBefore);
    EXPECT_EQ(balances(kTrader).quote->getFree(), freeBefore);
    EXPECT_EQ(exchange->accounts().at(kTrader).activeOrders().at(kBookId).size(), 1uz);
}

TEST_F(ReplaceOrderTest, AnOrderGoneOrAnotherAgentsIsNotFound)
{
    send("DISTRIBUTED_REPLACE_ORDER", kTrader, replace(999, OrderDirection::BUY, 1_dec, 100_dec));
    EXPECT_EQ(refusal(), "ORDER_NOT_FOUND");
    simulation->messageQueue() = taosim::message::MessageQueue{};

    const auto theirs = rest(kCounterparty, OrderDirection::BUY, 1_dec, 100_dec);
    send("DISTRIBUTED_REPLACE_ORDER", kTrader, replace(theirs, OrderDirection::BUY, 1_dec, 101_dec));

    EXPECT_EQ(refusal(), "ORDER_NOT_FOUND");
    EXPECT_THAT(level(OrderDirection::BUY, 100_dec), testing::ElementsAre(theirs));
    EXPECT_TRUE(level(OrderDirection::BUY, 101_dec).empty());
}

// A filled order stays behind as a ghost until the step's end clears it, so getOrder still finds it, at volume 0. A
// replace of it in that window cancelled nothing, was answered as a cancel and committed its replacement: the miner
// bought twice. It is refused as a cancel of a filled order is answered.
TEST_F(ReplaceOrderTest, AReplaceOfAnOrderThatFilledThisStepIsAlreadyFilled)
{
    const auto old = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);
    send("DISTRIBUTED_PLACE_ORDER_LIMIT", kCounterparty, limit(OrderDirection::SELL, 1_dec, 100_dec));
    simulation->messageQueue() = taosim::message::MessageQueue{};

    send("DISTRIBUTED_REPLACE_ORDER", kTrader, replace(old, OrderDirection::BUY, 1_dec, 99_dec));

    EXPECT_EQ(refusal(), "ALREADY_FILLED");
    EXPECT_THAT(answerTypes(), testing::ElementsAre("ERROR_RESPONSE_DISTRIBUTED_REPLACE_ORDER"));
    EXPECT_TRUE(level(OrderDirection::BUY, 99_dec).empty()) << "the replacement rested for an order that had filled";
}

TEST_F(ReplaceOrderTest, AReplacementOnTheOtherSideIsAMismatch)
{
    const auto old = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);

    send("DISTRIBUTED_REPLACE_ORDER", kTrader, replace(old, OrderDirection::SELL, 1_dec, 300_dec));

    EXPECT_EQ(refusal(), "REPLACE_MISMATCH");
    EXPECT_THAT(level(OrderDirection::BUY, 100_dec), testing::ElementsAre(old));
    EXPECT_TRUE(book->sellQueue().empty());
}

TEST_F(ReplaceOrderTest, ACappedPairsReplaceIsRefusedAsAPlacementIs)
{
    const auto old = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);
    exchange->setCappedPairs({{kTrader, kBookId}});

    send("DISTRIBUTED_REPLACE_ORDER", kTrader, replace(old, OrderDirection::BUY, 1_dec, 101_dec));

    EXPECT_EQ(refusal(), "VOLUME_CAP_REACHED");
    EXPECT_THAT(level(OrderDirection::BUY, 100_dec), testing::ElementsAre(old));
}

TEST_F(ReplaceOrderTest, LeverageAStopLossOrATakeProfitOnAReplaceIsRefused)
{
    const auto old = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);

    auto leveraged = replace(old, OrderDirection::BUY, 1_dec, 101_dec);
    leveraged->replacement->leverage = 1_dec;
    send("DISTRIBUTED_REPLACE_ORDER", kTrader, leveraged);
    EXPECT_EQ(refusal(), "INVALID_LEVERAGE");
    simulation->messageQueue() = taosim::message::MessageQueue{};

    auto stopped = replace(old, OrderDirection::BUY, 1_dec, 101_dec);
    stopped->replacement->stopLoss = 90_dec;
    send("DISTRIBUTED_REPLACE_ORDER", kTrader, stopped);
    EXPECT_EQ(refusal(), "CONTRACT_VIOLATION");
    simulation->messageQueue() = taosim::message::MessageQueue{};

    auto taken = replace(old, OrderDirection::BUY, 1_dec, 101_dec);
    taken->replacement->takeProfit = 120_dec;
    send("DISTRIBUTED_REPLACE_ORDER", kTrader, taken);
    EXPECT_EQ(refusal(), "CONTRACT_VIOLATION");

    EXPECT_THAT(level(OrderDirection::BUY, 100_dec), testing::ElementsAre(old));
}

TEST_F(ReplaceOrderTest, TheReplacementKeepsTheOldOrdersDelegateAndSettlement)
{
    auto payload = limit(OrderDirection::BUY, 1_dec, 100_dec);
    payload->delegate = "delegate-of-the-old-order";
    payload->settleFlag = SettleType::NONE;
    const auto old = rest(kTrader, payload);

    send("DISTRIBUTED_REPLACE_ORDER", kTrader, replace(old, OrderDirection::BUY, 1_dec, 101_dec));

    const auto placed = answer<PlaceOrderLimitResponsePayload>("RESPONSE_DISTRIBUTED_PLACE_ORDER_LIMIT");
    ASSERT_NE(placed, nullptr) << refusal();
    const auto replacement = book->getOrder(placed->id);
    ASSERT_TRUE(replacement.has_value());
    EXPECT_EQ((*replacement)->settleFlag(), SettleFlag{SettleType::NONE});
    EXPECT_EQ(book->orderToClientInfo().at(placed->id).delegate, "delegate-of-the-old-order");
}

TEST_F(ReplaceOrderTest, AReplacementThatCrossesTradesOnArrival)
{
    const auto ask = rest(kCounterparty, OrderDirection::SELL, 1_dec, 300_dec);
    const auto old = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);

    send("DISTRIBUTED_REPLACE_ORDER", kTrader, replace(old, OrderDirection::BUY, 1_dec, 300_dec));
    // A filled order leaves the book at the step's end, as every filled order does.
    simulation->clearFilledOrders();

    EXPECT_FALSE(book->getOrder(old).has_value());
    EXPECT_FALSE(book->getOrder(ask).has_value()) << "the replacement did not trade with the ask";
    EXPECT_TRUE(book->buyQueue().empty());
}

TEST_F(ReplaceOrderTest, AReplaceAtTheOpenOrderCapStillPasses)
{
    // The open-order cap counts the order being replaced as gone: a replace never adds an order.
    std::ifstream in{kTestDataPath / "MultiAgentFees.xml"};
    std::stringstream text;
    text << in.rdbuf();
    auto xml = text.str();
    const auto at = xml.find("remoteAgentCount=");
    ASSERT_NE(at, std::string::npos);
    xml.insert(at, "maxOpenOrders=\"1\" ");
    const auto dir = fs::temp_directory_path() / fs::path{"replace-order-cap"};
    fs::create_directories(dir);
    const auto file = dir / "MultiAgentFeesCap1.xml";
    std::ofstream{file} << xml;
    configure(file);

    const auto old = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);
    send("DISTRIBUTED_PLACE_ORDER_LIMIT", kTrader, limit(OrderDirection::BUY, 1_dec, 99_dec));
    ASSERT_NE(answer<PlaceOrderLimitErrorResponsePayload>("ERROR_RESPONSE_DISTRIBUTED_PLACE_ORDER_LIMIT"), nullptr)
        << "the configured cap of one order did not hold";
    simulation->messageQueue() = taosim::message::MessageQueue{};

    send("DISTRIBUTED_REPLACE_ORDER", kTrader, replace(old, OrderDirection::BUY, 1_dec, 101_dec));

    EXPECT_EQ(refusal(), "no refusal");
    EXPECT_EQ(level(OrderDirection::BUY, 101_dec).size(), 1uz);
    fs::remove_all(dir);
}

TEST_F(ReplaceOrderTest, AGoodTillTimeReplacementQueuesItsOwnExpiry)
{
    const auto old = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);
    auto gtt = replace(old, OrderDirection::BUY, 1_dec, 101_dec);
    gtt->replacement->timeInForce = taosim::TimeInForce::GTT;
    gtt->replacement->expiryPeriod = Timestamp{5};

    send("DISTRIBUTED_REPLACE_ORDER", kTrader, gtt);

    const auto placed = answer<PlaceOrderLimitResponsePayload>("RESPONSE_DISTRIBUTED_PLACE_ORDER_LIMIT");
    ASSERT_NE(placed, nullptr) << refusal();
    int expiries{};
    for (const auto& entry : simulation->messageQueue().queue().underlying()) {
        if (entry.pmsg.msg->type != "DISTRIBUTED_EXPIRE_ORDERS") continue;
        const auto wrapped = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(entry.pmsg.msg->payload);
        const auto cancel = std::dynamic_pointer_cast<CancelOrdersPayload>(wrapped->payload);
        ASSERT_NE(cancel, nullptr);
        EXPECT_EQ(cancel->cancellations.front().id, placed->id);
        ++expiries;
    }
    EXPECT_EQ(expiries, 1);
}

//-------------------------------------------------------------------------
// The payload on the wire, in a checkpoint and in the miner's notice.

TEST(ReplaceOrderPayloadTest, TheValidatorsFlatMapDecodes)
{
    msgpack::sbuffer buffer;
    msgpack::packer packer{buffer};
    packer.pack_map(12);
    packer.pack("orderId"); packer.pack(41u);
    packer.pack("direction"); packer.pack(1);
    packer.pack("volume"); packer.pack(2.5);
    packer.pack("price"); packer.pack(99.5);
    packer.pack("bookId"); packer.pack(0u);
    packer.pack("currency"); packer.pack(0);
    packer.pack("clientOrderId"); packer.pack(7u);
    packer.pack("postOnly"); packer.pack(true);
    packer.pack("allowPartial"); packer.pack(false);
    packer.pack("timeInForce"); packer.pack(0);
    packer.pack("expiryPeriod"); packer.pack_nil();
    packer.pack("stp"); packer.pack(0);
    const auto handle = msgpack::unpack(buffer.data(), buffer.size());

    const auto payload = std::dynamic_pointer_cast<ReplaceOrderPayload>(
        PayloadFactory::createFromMessagePack(handle.get(), "REPLACE_ORDER"));

    ASSERT_NE(payload, nullptr);
    EXPECT_EQ(payload->orderId, 41u);
    const auto& r = *payload->replacement;
    EXPECT_EQ(r.direction, OrderDirection::SELL);
    EXPECT_EQ(r.volume, taosim::util::double2decimal(2.5));
    EXPECT_EQ(r.price, taosim::util::double2decimal(99.5));
    EXPECT_EQ(r.clientOrderId, std::optional<ClientOrderID>{7});
    EXPECT_TRUE(r.postOnly);
    EXPECT_FALSE(r.allowPartial);
    EXPECT_FALSE(r.expiryPeriod.has_value());
    EXPECT_EQ(r.leverage, 0_dec);
}

TEST(ReplaceOrderPayloadTest, AReplaceWithoutAnOrderIdIsNotDecoded)
{
    taosim::serialization::HumanReadableStream buffer;
    msgpack::pack(buffer, *limit(OrderDirection::BUY, 1_dec, 100_dec));
    const auto handle = msgpack::unpack(buffer.data(), buffer.size());

    EXPECT_ANY_THROW(std::ignore = PayloadFactory::createFromMessagePack(handle.get(), "REPLACE_ORDER"));
}

TEST(ReplaceOrderPayloadTest, AReplaceAndItsRefusalSurviveACheckpoint)
{
    auto request = replace(41, OrderDirection::BUY, 2_dec, 100_dec);
    request->replacement->timeInForce = taosim::TimeInForce::GTT;
    request->replacement->expiryPeriod = Timestamp{60};
    const auto roundTrip = [](const std::string& type, MessagePayload::Ptr payload) {
        taosim::serialization::BinaryStream buffer;
        msgpack::packer packer{buffer};
        taosim::message::serialization::packMessagePayload(
            packer, MessagePayload::create<DistributedAgentResponsePayload>(kTrader, std::move(payload)));
        const auto handle = msgpack::unpack(buffer.data(), buffer.size());
        const auto restored = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(
            PayloadFactory::createFromMessagePack(handle.get(), type));
        EXPECT_NE(restored, nullptr);
        EXPECT_EQ(restored ? restored->agentId : AgentId{-99}, kTrader);
        return restored ? restored->payload : nullptr;
    };

    const auto replay = std::dynamic_pointer_cast<ReplaceOrderPayload>(
        roundTrip("DISTRIBUTED_REPLACE_ORDER", request));
    ASSERT_NE(replay, nullptr);
    EXPECT_EQ(replay->orderId, 41u);
    EXPECT_EQ(replay->replacement->price, 100_dec);
    EXPECT_EQ(replay->replacement->clientOrderId, std::optional{kClientId});
    EXPECT_EQ(replay->replacement->expiryPeriod, std::optional{Timestamp{60}});

    const auto refused = std::dynamic_pointer_cast<ReplaceOrderErrorResponsePayload>(roundTrip(
        "ERROR_RESPONSE_DISTRIBUTED_REPLACE_ORDER",
        MessagePayload::create<ReplaceOrderErrorResponsePayload>(
            request, MessagePayload::create<ErrorResponsePayload>("REPLACE_MISMATCH"))));
    ASSERT_NE(refused, nullptr);
    EXPECT_EQ(refused->requestPayload->orderId, 41u);
    EXPECT_EQ(refused->errorPayload->message, "REPLACE_MISMATCH");
}

TEST(ReplaceOrderPayloadTest, TheRefusalIsPackedForTheMinerAsErdro)
{
    auto request = replace(41, OrderDirection::SELL, 2_dec, 100_dec);
    request->replacement->bookId = 1;
    const auto msg = Message::create(
        Timestamp{5},
        Timestamp{5},
        "EXCHANGE",
        "DISTRIBUTED_PROXY_AGENT",
        "ERROR_RESPONSE_DISTRIBUTED_REPLACE_ORDER",
        MessagePayload::create<DistributedAgentResponsePayload>(
            AgentId{4},
            MessagePayload::create<ReplaceOrderErrorResponsePayload>(
                request, MessagePayload::create<ErrorResponsePayload>("ORDER_NOT_FOUND"))));
    taosim::serialization::HumanReadableStream stream;
    msgpack::packer packer{stream};
    taosim::simulation::serialization::packNotice(packer, msg, std::string{}, "ReplaceOrderTests", BookId{10});
    const auto handle = msgpack::unpack(stream.data(), stream.size());

    std::map<std::string, msgpack::object> fields;
    for (const auto& kv : handle.get().via.map) fields.emplace(kv.key.as<std::string>(), kv.val);
    EXPECT_EQ(fields.size(), 10uz);
    EXPECT_EQ(fields.at("y").as<std::string>(), "ERDRO");
    EXPECT_EQ(fields.at("t").as<Timestamp>(), Timestamp{5});
    EXPECT_EQ(fields.at("a").as<AgentId>(), AgentId{4});
    EXPECT_EQ(fields.at("b").as<BookId>(), BookId{11});
    EXPECT_EQ(fields.at("o").as<OrderID>(), OrderID{41});
    EXPECT_EQ(fields.at("c").as<ClientOrderID>(), kClientId);
    EXPECT_EQ(fields.at("s").as<int>(), 1);
    EXPECT_DOUBLE_EQ(fields.at("q").as<double>(), 2.0);
    EXPECT_DOUBLE_EQ(fields.at("p").as<double>(), 100.0);
    EXPECT_EQ(fields.at("m").as<std::string>(), "ORDER_NOT_FOUND");
}

TEST(ReplaceOrderPayloadTest, AReplaceGoesToTheBlockOfItsBookAndItsRefusalComesBackCanonical)
{
    auto request = replace(41, OrderDirection::BUY, 1_dec, 100_dec);
    request->replacement->bookId = 3;
    const auto inbound = Message::create(
        Timestamp{}, Timestamp{}, "DISTRIBUTED_PROXY_AGENT", "EXCHANGE", "DISTRIBUTED_REPLACE_ORDER",
        MessagePayload::create<DistributedAgentResponsePayload>(kTrader, request));

    const auto routed = taosim::simulation::decanonize(inbound, 2, 2);

    EXPECT_EQ(routed.blockIdx, std::optional<uint32_t>{1});
    EXPECT_FALSE(routed.unrouted);
    EXPECT_EQ(request->replacement->bookId, 1u);

    const auto outbound = Message::create(
        Timestamp{}, Timestamp{}, "EXCHANGE", "DISTRIBUTED_PROXY_AGENT", "ERROR_RESPONSE_DISTRIBUTED_REPLACE_ORDER",
        MessagePayload::create<DistributedAgentResponsePayload>(
            kTrader,
            MessagePayload::create<ReplaceOrderErrorResponsePayload>(
                request, MessagePayload::create<ErrorResponsePayload>("ORDER_NOT_FOUND"))));
    taosim::simulation::canonize(outbound, 1, 2);

    EXPECT_EQ(request->replacement->bookId, 3u);
}

//-------------------------------------------------------------------------
