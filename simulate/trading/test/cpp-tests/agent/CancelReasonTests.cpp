/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */

// A failed cancel names its reason. Every failure answered one text, "Order IDs
// <ids> do not exist.", whether the order had filled, had been cancelled before or never existed, and a cancel volume
// that cut to zero was answered as cancelled while nothing was. Each failed cancellation now carries its own reason, on
// the response and in the miner's notice: ORDER_NOT_FOUND (never existed, or not the sender's), ALREADY_FILLED,
// ALREADY_CANCELLED, ZERO_AFTER_CUT; and the zero cut is refused, the order untouched.

#include "MultiBookExchangeAgent.hpp"
#include "Simulation.hpp"
#include "util.hpp"
#include <taosim/message/ExchangeAgentMessagePayloads.hpp>
#include <taosim/message/MultiBookMessagePayloads.hpp>
#include <taosim/serialization/msgpack/common.hpp>
#include <taosim/simulation/serialization/NoticePack.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <range/v3/algorithm/find.hpp>
#include <range/v3/algorithm/sort.hpp>

#include <filesystem>
#include <map>
#include <memory>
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

class CancelReasonTest : public Test
{
protected:
    void SetUp() override
    {
        nodes = taosim::util::parseSimulationFile(kTestDataPath / "MultiAgentFees.xml");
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

    OrderID rest(AgentId agentId, OrderDirection direction, taosim::decimal_t volume, taosim::decimal_t price)
    {
        send("DISTRIBUTED_PLACE_ORDER_LIMIT", agentId,
            MessagePayload::create<PlaceOrderLimitPayload>(direction, volume, price, kBookId));
        OrderID id{};
        for (const auto& entry : simulation->messageQueue().queue().underlying()) {
            const auto wrapped = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(entry.pmsg.msg->payload);
            const auto ack = wrapped ? std::dynamic_pointer_cast<PlaceOrderLimitResponsePayload>(wrapped->payload)
                : nullptr;
            if (ack) id = ack->id;
        }
        simulation->messageQueue() = taosim::message::MessageQueue{};
        return id;
    }

    void cancel(AgentId agentId, std::vector<taosim::event::Cancellation> cancellations)
    {
        simulation->messageQueue() = taosim::message::MessageQueue{};
        send("DISTRIBUTED_CANCEL_ORDERS", agentId,
            MessagePayload::create<CancelOrdersPayload>(std::move(cancellations), kBookId));
    }

    [[nodiscard]] Message::Ptr answer(std::string_view type) const
    {
        for (const auto& entry : simulation->messageQueue().queue().underlying()) {
            if (entry.pmsg.msg->type == type) return entry.pmsg.msg;
        }
        return nullptr;
    }

    // The refusal's reason for each order id, as the response carries it.
    [[nodiscard]] std::map<OrderID, std::string> refusals() const
    {
        std::map<OrderID, std::string> out;
        const auto msg = answer("ERROR_RESPONSE_DISTRIBUTED_CANCEL_ORDERS");
        if (!msg) return out;
        const auto wrapped = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
        const auto err = std::dynamic_pointer_cast<CancelOrdersErrorResponsePayload>(wrapped->payload);
        for (size_t i = 0; i < err->orderIds.size(); ++i) {
            out[err->orderIds[i]] = i < err->reasons.size() ? err->reasons[i] : std::string{"no reason"};
        }
        return out;
    }

    taosim::util::Nodes nodes;
    std::unique_ptr<Simulation> simulation;
    MultiBookExchangeAgent* exchange{};
    taosim::book::Book::Ptr book;
};

}  // namespace

//-------------------------------------------------------------------------

TEST_F(CancelReasonTest, AnOrderThatNeverExistedOrIsAnothersIsNotFound)
{
    const auto theirs = rest(kCounterparty, OrderDirection::BUY, 1_dec, 100_dec);

    cancel(kTrader, {taosim::event::Cancellation{OrderID{999}}, taosim::event::Cancellation{theirs}});

    EXPECT_THAT(refusals(), testing::ElementsAre(
        testing::Pair(theirs, "ORDER_NOT_FOUND"), testing::Pair(OrderID{999}, "ORDER_NOT_FOUND")));
    EXPECT_TRUE(book->getOrder(theirs).has_value());
}

// ANOTHER AGENT'S ORDER IS NOT FOUND WHATEVER BECAME OF IT: once it had left the book, a cancel naming it was answered
// with how it ended, telling the sender of another agent's fill or cancel.
TEST_F(CancelReasonTest, AnotherAgentsDepartedOrderIsNotFound)
{
    const auto filled = rest(kCounterparty, OrderDirection::BUY, 1_dec, 100_dec);
    rest(kTrader, OrderDirection::SELL, 1_dec, 100_dec);
    const auto cancelled = rest(kCounterparty, OrderDirection::BUY, 1_dec, 90_dec);
    cancel(kCounterparty, {taosim::event::Cancellation{cancelled}});
    simulation->clearFilledOrders();
    ASSERT_FALSE(book->getOrder(filled).has_value()) << "the order did not fill";
    ASSERT_FALSE(book->getOrder(cancelled).has_value()) << "the order was not cancelled";

    cancel(kTrader, {taosim::event::Cancellation{filled}, taosim::event::Cancellation{cancelled}});

    EXPECT_THAT(refusals(), testing::ElementsAre(
        testing::Pair(filled, "ORDER_NOT_FOUND"), testing::Pair(cancelled, "ORDER_NOT_FOUND")));
}

TEST_F(CancelReasonTest, AnOrderCancelledBeforeIsAlreadyCancelled)
{
    const auto mine = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);
    cancel(kTrader, {taosim::event::Cancellation{mine}});
    ASSERT_NE(answer("RESPONSE_DISTRIBUTED_CANCEL_ORDERS"), nullptr);

    cancel(kTrader, {taosim::event::Cancellation{mine}});

    EXPECT_THAT(refusals(), testing::ElementsAre(testing::Pair(mine, "ALREADY_CANCELLED")));
}

TEST_F(CancelReasonTest, AnOrderThatFilledIsAlreadyFilled)
{
    const auto mine = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);
    rest(kCounterparty, OrderDirection::SELL, 1_dec, 100_dec);
    simulation->clearFilledOrders();
    ASSERT_FALSE(book->getOrder(mine).has_value()) << "the order did not fill";

    cancel(kTrader, {taosim::event::Cancellation{mine}});

    EXPECT_THAT(refusals(), testing::ElementsAre(testing::Pair(mine, "ALREADY_FILLED")));
}

TEST_F(CancelReasonTest, ACancelVolumeThatCutsToZeroIsRefusedAndTheOrderUntouched)
{
    const auto mine = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);

    cancel(kTrader, {taosim::event::Cancellation{mine, taosim::util::double2decimal(1e-11, 12)}});

    EXPECT_EQ(answer("RESPONSE_DISTRIBUTED_CANCEL_ORDERS"), nullptr) << "a zero cut was answered as cancelled";
    EXPECT_THAT(refusals(), testing::ElementsAre(testing::Pair(mine, "ZERO_AFTER_CUT")));
    const auto order = book->getOrder(mine);
    ASSERT_TRUE(order.has_value());
    EXPECT_EQ((*order)->volume(), 1_dec);
}

// A MINER'S CANCEL IS CUT TO THE LOT, as a local agent's is. The book cuts at the finest of its decimals, so a cancel
// of less than the lot was answered as cancelled, left the order off its lot and freed nothing.
TEST_F(CancelReasonTest, AMinersCancelBelowTheLotIsCutToItAndRefused)
{
    const auto mine = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);
    const auto decimals = exchange->config().parameters().volumeIncrementDecimals;
    const auto halfALot = taosim::util::double2decimal(0.5 * std::pow(10.0, -static_cast<double>(decimals)), 12);

    cancel(kTrader, {taosim::event::Cancellation{mine, halfALot}});

    EXPECT_EQ(answer("RESPONSE_DISTRIBUTED_CANCEL_ORDERS"), nullptr) << "half a lot was answered as cancelled";
    EXPECT_THAT(refusals(), testing::ElementsAre(testing::Pair(mine, "ZERO_AFTER_CUT")));
    const auto order = book->getOrder(mine);
    ASSERT_TRUE(order.has_value());
    EXPECT_EQ((*order)->volume(), 1_dec) << "the order was taken off its lot";
}

TEST_F(CancelReasonTest, TheMinersNoticeCarriesEachEntrysReason)
{
    const auto mine = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);
    cancel(kTrader, {taosim::event::Cancellation{mine}});
    cancel(kTrader, {taosim::event::Cancellation{mine}, taosim::event::Cancellation{OrderID{999}}});
    const auto msg = answer("ERROR_RESPONSE_DISTRIBUTED_CANCEL_ORDERS");
    ASSERT_NE(msg, nullptr);

    taosim::serialization::HumanReadableStream stream;
    msgpack::packer packer{stream};
    taosim::simulation::serialization::packNotice(packer, msg, std::string{}, "CancelReasonTests");
    const auto handle = msgpack::unpack(stream.data(), stream.size());

    std::map<OrderID, std::string> told;
    for (const auto& kv : handle.get().via.map) {
        if (kv.key.as<std::string>() != "c") continue;
        for (const auto& entry : kv.val.via.array) {
            std::map<std::string, msgpack::object> fields;
            for (const auto& f : entry.via.map) fields.emplace(f.key.as<std::string>(), f.val);
            told[fields.at("o").as<OrderID>()] = fields.at("m").as<std::string>();
        }
    }
    EXPECT_THAT(told, testing::ElementsAre(
        testing::Pair(mine, "ALREADY_CANCELLED"), testing::Pair(OrderID{999}, "ORDER_NOT_FOUND")));
}

//-------------------------------------------------------------------------
