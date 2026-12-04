/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */

// A stop-loss or take-profit on the wrong side of its order is refused at placement.
// A trigger sits at the fill price times (1 + value), on both sides, with no sign check, so a buy's positive
// stop-loss sat above its entry and fired at once. A buy's stop-loss must be below 0 and its take-profit above; a sell's
// the reverse. One on the wrong side is refused SLTP_WRONG_SIDE, on a limit and on a market order.

#include "MultiBookExchangeAgent.hpp"
#include "Simulation.hpp"
#include "util.hpp"
#include <taosim/message/ExchangeAgentMessagePayloads.hpp>
#include <taosim/message/MultiBookMessagePayloads.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <range/v3/algorithm/find.hpp>

#include <filesystem>
#include <memory>
#include <optional>
#include <string>

//-------------------------------------------------------------------------

using namespace taosim::literals;

using testing::Test;
using testing::TestWithParam;
using testing::Values;

namespace fs = std::filesystem;

//-------------------------------------------------------------------------

namespace
{

const auto kTestDataPath = fs::path{__FILE__}.parent_path().parent_path() / "data";

constexpr BookId kBookId{};
constexpr AgentId kTrader{0};

struct SignCase
{
    OrderDirection side;
    std::optional<double> stopLoss;
    std::optional<double> takeProfit;
    bool market;
    std::string expected;
};

void PrintTo(const SignCase& c, std::ostream* os)
{
    *os << fmt::format("{{{} {} sl={} tp={} -> {}}}",
        c.market ? "MARKET" : "LIMIT", c.side == OrderDirection::BUY ? "BUY" : "SELL",
        c.stopLoss ? fmt::format("{}", *c.stopLoss) : "-", c.takeProfit ? fmt::format("{}", *c.takeProfit) : "-",
        c.expected);
}

class SLTPSignTest : public TestWithParam<SignCase>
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
        // A counterparty's ask and bid, so a market order on either side finds liquidity.
        place(1, "DISTRIBUTED_PLACE_ORDER_LIMIT",
            MessagePayload::create<PlaceOrderLimitPayload>(OrderDirection::SELL, 10_dec, 101_dec, kBookId));
        place(1, "DISTRIBUTED_PLACE_ORDER_LIMIT",
            MessagePayload::create<PlaceOrderLimitPayload>(OrderDirection::BUY, 10_dec, 99_dec, kBookId));
        simulation->messageQueue() = taosim::message::MessageQueue{};
    }

    void place(AgentId agentId, std::string type, MessagePayload::Ptr payload)
    {
        exchange->receiveMessage(Message::create(
            simulation->currentTimestamp(),
            simulation->currentTimestamp(),
            "DISTRIBUTED_PROXY_AGENT",
            "EXCHANGE",
            std::move(type),
            MessagePayload::create<DistributedAgentResponsePayload>(agentId, std::move(payload))));
    }

    // "placed", or the refusal's reason.
    [[nodiscard]] std::string outcome() const
    {
        for (const auto& entry : simulation->messageQueue().queue().underlying()) {
            const auto& msg = entry.pmsg.msg;
            if (ranges::find(msg->targets, std::string{"DISTRIBUTED_PROXY_AGENT"}) == msg->targets.end()) continue;
            const auto wrapped = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
            if (!wrapped) continue;
            if (msg->type.starts_with("RESPONSE_DISTRIBUTED_PLACE_ORDER")) return "placed";
            if (const auto e = std::dynamic_pointer_cast<PlaceOrderLimitErrorResponsePayload>(wrapped->payload)) {
                return e->errorPayload->message;
            }
            if (const auto e = std::dynamic_pointer_cast<PlaceOrderMarketErrorResponsePayload>(wrapped->payload)) {
                return e->errorPayload->message;
            }
        }
        return "no answer";
    }

    taosim::util::Nodes nodes;
    std::unique_ptr<Simulation> simulation;
    MultiBookExchangeAgent* exchange{};
};

std::optional<taosim::decimal_t> dec(std::optional<double> v)
{
    return v ? std::optional{taosim::util::double2decimal(*v)} : std::nullopt;
}

}  // namespace

//-------------------------------------------------------------------------

TEST_P(SLTPSignTest, AStopLossOrTakeProfitOnTheWrongSideIsRefused)
{
    const auto& c = GetParam();
    if (c.market) {
        auto pld = MessagePayload::create<PlaceOrderMarketPayload>(c.side, 1_dec, kBookId);
        pld->stopLoss = dec(c.stopLoss);
        pld->takeProfit = dec(c.takeProfit);
        place(kTrader, "DISTRIBUTED_PLACE_ORDER_MARKET", pld);
    }
    else {
        auto pld = MessagePayload::create<PlaceOrderLimitPayload>(
            c.side, 1_dec, c.side == OrderDirection::BUY ? 98_dec : 102_dec, kBookId);
        pld->stopLoss = dec(c.stopLoss);
        pld->takeProfit = dec(c.takeProfit);
        place(kTrader, "DISTRIBUTED_PLACE_ORDER_LIMIT", pld);
    }

    EXPECT_EQ(outcome(), c.expected);
}

INSTANTIATE_TEST_SUITE_P(
    BothSidesBothKinds,
    SLTPSignTest,
    Values(
        SignCase{OrderDirection::BUY, -0.05, 0.10, false, "placed"},
        SignCase{OrderDirection::BUY, 0.05, {}, false, "SLTP_WRONG_SIDE"},
        SignCase{OrderDirection::BUY, 0.0, {}, false, "SLTP_WRONG_SIDE"},
        SignCase{OrderDirection::BUY, {}, -0.10, false, "SLTP_WRONG_SIDE"},
        SignCase{OrderDirection::SELL, 0.05, -0.10, false, "placed"},
        SignCase{OrderDirection::SELL, -0.05, {}, false, "SLTP_WRONG_SIDE"},
        SignCase{OrderDirection::SELL, {}, 0.10, false, "SLTP_WRONG_SIDE"},
        SignCase{OrderDirection::BUY, -0.05, 0.10, true, "placed"},
        SignCase{OrderDirection::BUY, 0.05, {}, true, "SLTP_WRONG_SIDE"},
        SignCase{OrderDirection::SELL, {}, 0.10, true, "SLTP_WRONG_SIDE"}));

//-------------------------------------------------------------------------
