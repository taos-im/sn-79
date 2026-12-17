/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 *
 * The exchange's fee account, and the trade record that states each fill's fee legs.
 *
 * A fill charges its seller a fee in quote and its buyer a fee in base, rounded up to the base grid,
 * with the quote that rounding overshot handed back as a refund. A negative fee is a rebate, paid in
 * quote whichever side earns it. The fee account takes every fee charged and pays every rebate and
 * refund, so trading leaves the agents' balances plus the fee account unchanged in each asset.
 *
 * The record carries the same legs: the fees, the buyer's fee taken in base, its refund, and the
 * quote the seller was credited before its fee. From the record alone each agent's balance change
 * and the fee account can be recomputed exactly, and the checks below do so.
 */
#include "taosim/decimal/decimal.hpp"
#include "formatting.hpp"

#include "MultiBookExchangeAgent.hpp"
#include "Order.hpp"
#include "Simulation.hpp"
#include "taosim/message/PayloadFactory.hpp"
#include "util.hpp"
#include <taosim/checkpoint/serialization/matching/ClearingManager.hpp>
#include <taosim/matching/ClearingManager.hpp>

#include <fmt/format.h>
#include <msgpack.hpp>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <pugixml.hpp>

#include <algorithm>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

//-------------------------------------------------------------------------

using namespace taosim;
using namespace taosim::accounting;
using namespace taosim::matching;
using namespace taosim::literals;

using namespace testing;

namespace fs = std::filesystem;

//-------------------------------------------------------------------------

namespace
{

const auto kTestDataPath = fs::path{__FILE__}.parent_path().parent_path() / "data";

constexpr BookId kBookId{};

// remoteAgentCount="2" in the fixture makes 0 and 1 remote; two locals are registered in configure.
constexpr AgentId kA = 0, kB = 1;

struct FeeSchedule
{
    std::string_view name;
    std::string_view makerFee;
    std::string_view takerFee;
};

void PrintTo(const FeeSchedule& schedule, std::ostream* os)
{
    *os << fmt::format("{} (maker {}, taker {})", schedule.name, schedule.makerFee, schedule.takerFee);
}

struct Holdings
{
    decimal_t base{};
    decimal_t quote{};

    bool operator==(const Holdings&) const = default;
};

std::ostream& operator<<(std::ostream& os, const Holdings& h)
{
    return os << fmt::format("(base {}, quote {})", h.base, h.quote);
}

//-------------------------------------------------------------------------

class FeeAccountFixture : public Test
{
protected:
    // A derived fixture's change to the exchange's configuration, before the simulation is built from it.
    virtual void adjust(pugi::xml_node) {}

    void configure(const FeeSchedule& schedule)
    {
        nodes = taosim::util::parseSimulationFile(kTestDataPath / "MultiAgentFees.xml");
        // One tier, so every agent pays the schedule's rates from the first fill.
        auto feePolicy = nodes.exchange.child("FeePolicy");
        while (feePolicy.remove_child("Tier")) {}
        auto tier = feePolicy.append_child("Tier");
        tier.append_attribute("volumeRequired") = "0";
        tier.append_attribute("makerFee") = std::string{schedule.makerFee}.c_str();
        tier.append_attribute("takerFee") = std::string{schedule.takerFee}.c_str();
        adjust(nodes.exchange);

        simulation = std::make_unique<Simulation>();
        simulation->setDebug(false);
        simulation->configure(nodes.simulation);
        exchange = simulation->exchange();
        exchange->accounts().registerLocal("agentC");
        exchange->accounts().registerLocal("agentD");
        kC = exchange->accounts().getAgentId(LocalAgentId{"agentC"});
        kD = exchange->accounts().getAgentId(LocalAgentId{"agentD"});
        ASSERT_LT(kC, 0);
        ASSERT_LT(kD, 0);
        ASSERT_NE(kC, kD);

        for (const auto& [agentId, account] : exchange->accounts()) {
            const auto& balances = account.at(kBookId);
            before[agentId] = {.base = balances.base.getTotal(), .quote = balances.quote->getTotal()};
        }
        initial = total();
    }

    void limit(AgentId agentId, OrderDirection direction, decimal_t volume, decimal_t price)
    {
        const auto payload = MessagePayload::create<PlaceOrderLimitPayload>(
            direction, volume, price, 0_dec, kBookId);
        const auto result = exchange->clearingManager().handleOrder(
            LimitOrderDesc{.agentId = agentId, .payload = payload});
        ASSERT_EQ(result.ec, OrderErrorCode::VALID);
        std::ignore = exchange->books()[kBookId]->placeLimitOrder(
            OrderClientContext{agentId}, Timestamp{}, result.orderSize, direction, price, 0_dec);
    }

    void market(AgentId agentId, OrderDirection direction, decimal_t volume)
    {
        const auto payload = MessagePayload::create<PlaceOrderMarketPayload>(direction, volume, kBookId);
        const auto result = exchange->clearingManager().handleOrder(
            MarketOrderDesc{.agentId = agentId, .payload = payload});
        ASSERT_EQ(result.ec, OrderErrorCode::VALID);
        std::ignore = exchange->books()[kBookId]->placeMarketOrder(
            OrderClientContext{agentId}, Timestamp{}, result.orderSize, direction, 0_dec);
    }

    // Every agent's balances on the book, each shared quote balance counted once.
    [[nodiscard]] Holdings agents() const
    {
        Holdings sum;
        std::set<const Balance*> quotes;
        for (const auto& [agentId, account] : exchange->accounts()) {
            const auto& balances = account.at(kBookId);
            sum.base += balances.base.getTotal();
            if (quotes.insert(balances.quote.get()).second) {
                sum.quote += balances.quote->getTotal();
            }
        }
        return sum;
    }

    [[nodiscard]] Holdings feeAccount() const
    {
        const auto held = exchange->clearingManager().feeAccount().at(kBookId);
        return {.base = held.base, .quote = held.quote};
    }

    [[nodiscard]] Holdings total() const
    {
        const auto a = agents();
        const auto f = feeAccount();
        return {.base = a.base + f.base, .quote = a.quote + f.quote};
    }

    void expectConserved(std::string_view after) const
    {
        EXPECT_EQ(total(), initial)
            << "after " << after << ": the agents hold " << agents() << " and the fee account "
            << feeAccount() << "; together they started at " << initial;
    }

    // Ends the step: filled orders go, and what they reserved and did not spend is released.
    void endStep() { exchange->books()[kBookId]->clearFilledOrders(); }

    [[nodiscard]] std::vector<event::TradeEvent> trades() const
    {
        std::vector<event::TradeEvent> out;
        for (const auto& entry : exchange->L3Record().at(kBookId)) {
            if (const auto* trade = std::get_if<event::TradeEvent>(&entry)) {
                out.push_back(*trade);
            }
        }
        return out;
    }

    [[nodiscard]] std::string describe() const
    {
        std::string out;
        for (const auto& [trade, ctx] : trades()) {
            out += fmt::format(
                "\n  {} {}@{} taker #{} maker #{}",
                trade->direction() == OrderDirection::BUY ? "BUY" : "SELL", trade->volume(), trade->price(),
                ctx.aggressingAgentId, ctx.restingAgentId);
        }
        return out;
    }

    // The sequence every schedule runs: an aggressing buy and an aggressing sell, each filling part of a
    // resting order and then completing it, a buy sweeping two asks, and a market order on each side.
    void trade()
    {
        limit(kA, OrderDirection::SELL, DEC(3.0), DEC(300.37));
        limit(kB, OrderDirection::BUY, DEC(1.2345), DEC(301.0));
        expectConserved("an aggressing buy filled part of a resting sell");
        limit(kC, OrderDirection::BUY, DEC(1.7655), DEC(300.37));
        expectConserved("an aggressing buy completed a resting sell");
        endStep();

        limit(kD, OrderDirection::BUY, DEC(2.5), DEC(299.41));
        limit(kA, OrderDirection::SELL, DEC(1.1111), DEC(299.0));
        expectConserved("an aggressing sell filled part of a resting buy");
        limit(kB, OrderDirection::SELL, DEC(1.3889), DEC(299.41));
        expectConserved("an aggressing sell completed a resting buy");
        endStep();

        limit(kA, OrderDirection::SELL, DEC(0.5), DEC(300.5));
        limit(kC, OrderDirection::SELL, DEC(0.75), DEC(300.75));
        limit(kD, OrderDirection::BUY, DEC(1.25), DEC(301.0));
        expectConserved("a buy swept two asks");
        endStep();

        limit(kD, OrderDirection::BUY, DEC(1.0), DEC(298.13));
        market(kB, OrderDirection::SELL, DEC(0.4321));
        expectConserved("a market sell");
        limit(kC, OrderDirection::SELL, DEC(1.0), DEC(302.29));
        market(kA, OrderDirection::BUY, DEC(0.6789));
        expectConserved("a market buy");
        endStep();
        expectConserved("the step's filled orders were cleared");
    }

    taosim::util::Nodes nodes;
    std::unique_ptr<Simulation> simulation;
    MultiBookExchangeAgent* exchange{};
    AgentId kC{}, kD{};
    std::map<AgentId, Holdings> before;
    Holdings initial;
};

//-------------------------------------------------------------------------

class FeeAccountTest : public FeeAccountFixture, public WithParamInterface<FeeSchedule>
{
protected:
    void SetUp() override { configure(GetParam()); }
};

const FeeSchedule kBothCharged{"BothCharged", "0.0015", "0.0025"};
const FeeSchedule kMakerRebate{"MakerRebate", "-0.0005", "0.0025"};
const FeeSchedule kTakerRebate{"TakerRebate", "0.0025", "-0.0005"};

}  // namespace

//-------------------------------------------------------------------------

TEST_P(FeeAccountTest, TradingLeavesTheAgentsPlusTheFeeAccountUnchanged)
{
    trade();

    const auto record = trades();
    ASSERT_EQ(record.size(), 8u) << "the fills were:" << describe();

    // The schedule really charged and paid in both assets, so a pass is not a run of zero fees.
    const auto fees = feeAccount();
    EXPECT_NE(fees.base, 0_dec);
    EXPECT_NE(fees.quote, 0_dec);
    const bool rebates = GetParam().makerFee.starts_with('-') || GetParam().takerFee.starts_with('-');
    EXPECT_EQ(
        std::ranges::any_of(record, [](const auto& t) { return t.ctx.fees.maker < 0_dec || t.ctx.fees.taker < 0_dec; }),
        rebates);
}

//-------------------------------------------------------------------------

TEST_P(FeeAccountTest, TheRecordStatesWhatEachSidePaidAndReceived)
{
    trade();

    std::map<AgentId, Holdings> delta;
    Holdings fees;
    for (const auto& [trade, ctx] : trades()) {
        const bool takerBought = trade->direction() == OrderDirection::BUY;
        const AgentId buyer = takerBought ? ctx.aggressingAgentId : ctx.restingAgentId;
        const AgentId seller = takerBought ? ctx.restingAgentId : ctx.aggressingAgentId;
        const decimal_t buyerFee = takerBought ? ctx.fees.taker : ctx.fees.maker;
        const decimal_t sellerFee = takerBought ? ctx.fees.maker : ctx.fees.taker;
        const decimal_t buyerFeeBase = takerBought ? ctx.settlement.takerFeeBase : ctx.settlement.makerFeeBase;
        const decimal_t buyerRefund = takerBought ? ctx.settlement.takerRefund : ctx.settlement.makerRefund;
        const decimal_t otherFeeBase = takerBought ? ctx.settlement.makerFeeBase : ctx.settlement.takerFeeBase;
        const decimal_t otherRefund = takerBought ? ctx.settlement.makerRefund : ctx.settlement.takerRefund;
        const decimal_t settled = ctx.settlement.quoteSettled;

        // A seller's fee is in quote and has no base leg; a rebate is never taken in base.
        EXPECT_EQ(otherFeeBase, 0_dec);
        EXPECT_EQ(otherRefund, 0_dec);
        if (buyerFee < 0_dec) {
            EXPECT_EQ(buyerFeeBase, 0_dec);
            EXPECT_EQ(buyerRefund, 0_dec);
        } else {
            // The base fee is rounded up, and its refund is what that rounding overshot.
            EXPECT_GE(buyerFeeBase * trade->price(), buyerFee);
            EXPECT_EQ(buyerRefund, buyerFeeBase * trade->price() - buyerFee);
        }
        EXPECT_GT(settled, 0_dec);

        // A rebate to the buyer is paid in quote.
        const decimal_t buyerRebate = buyerFee < 0_dec ? -buyerFee : 0_dec;
        delta[buyer].base += trade->volume() - buyerFeeBase;
        delta[buyer].quote += buyerRefund + buyerRebate - settled;
        delta[seller].base -= trade->volume();
        delta[seller].quote += settled - sellerFee;
        fees.base += buyerFeeBase;
        fees.quote += sellerFee - buyerRefund - buyerRebate;
    }

    for (const auto& [agentId, account] : exchange->accounts()) {
        const auto& balances = account.at(kBookId);
        const Holdings moved{
            .base = balances.base.getTotal() - before.at(agentId).base,
            .quote = balances.quote->getTotal() - before.at(agentId).quote};
        EXPECT_EQ(moved, delta[agentId]) << "agent #" << agentId << " moved " << moved
            << " but its fills in the record add to " << delta[agentId];
    }
    EXPECT_EQ(feeAccount(), fees) << "the fee account holds " << feeAccount()
        << " but the record's fee legs add to " << fees;
}

//-------------------------------------------------------------------------

INSTANTIATE_TEST_SUITE_P(
    FeeSchedules,
    FeeAccountTest,
    Values(kBothCharged, kMakerRebate, kTakerRebate),
    [](const auto& info) { return std::string{info.param.name}; });

//-------------------------------------------------------------------------
// A maker rebate on a sell is paid out of the fee account, in quote, while the buyer's fee is taken
// into it in base. The fee account then holds base and has paid quote.

class FeeAccountRebateTest : public FeeAccountFixture
{
protected:
    void SetUp() override { configure(kMakerRebate); }
};

TEST_F(FeeAccountRebateTest, ARebateIsPaidFromTheFeeAccount)
{
    limit(kA, OrderDirection::SELL, DEC(3.0), DEC(300.37));
    limit(kB, OrderDirection::BUY, DEC(1.2345), DEC(301.0));

    const auto record = trades();
    ASSERT_EQ(record.size(), 1u);
    const auto& [trade, ctx] = record.front();
    ASSERT_LT(ctx.fees.maker, 0_dec);
    ASSERT_GT(ctx.fees.taker, 0_dec);

    EXPECT_EQ(feeAccount().base, ctx.settlement.takerFeeBase);
    EXPECT_GT(feeAccount().base, 0_dec);
    EXPECT_EQ(feeAccount().quote, ctx.fees.maker - ctx.settlement.takerRefund);
    EXPECT_LT(feeAccount().quote, 0_dec);

    const auto& seller = exchange->accounts()[kA].at(kBookId);
    EXPECT_EQ(seller.quote->getTotal() - before.at(kA).quote, ctx.settlement.quoteSettled - ctx.fees.maker)
        << "the maker's rebate is added to what it sold for";
    expectConserved("a fill whose maker earned a rebate");
}

//-------------------------------------------------------------------------
// A checkpoint carries the fee account, so a resumed run goes on from what it held.

TEST_F(FeeAccountRebateTest, ACheckpointKeepsTheFeeAccount)
{
    limit(kA, OrderDirection::SELL, DEC(3.0), DEC(300.37));
    limit(kB, OrderDirection::BUY, DEC(1.2345), DEC(301.0));
    const auto held = feeAccount();
    ASSERT_NE(held.base, 0_dec);
    ASSERT_NE(held.quote, 0_dec);

    taosim::serialization::BinaryStream checkpoint;
    msgpack::packer<taosim::serialization::BinaryStream> packer{checkpoint};
    packer.pack(exchange->clearingManager());

    configure(kMakerRebate);
    ASSERT_EQ(feeAccount(), Holdings{});
    const auto unpacked = msgpack::unpack(checkpoint.data(), checkpoint.size());
    unpacked.get().convert(exchange->clearingManager());

    EXPECT_EQ(feeAccount(), held);
}

//-------------------------------------------------------------------------

//-------------------------------------------------------------------------
// A LEVERAGED FILL IS THE EXCEPTION. Its loan's principal is balance the exchange lends, owed back to it, so the agents
// plus the fee account hold that much more after it than before.

namespace
{

class FeeAccountLeverageTest : public FeeAccountFixture
{
protected:
    void SetUp() override { configure(kBothCharged); }
    void adjust(pugi::xml_node exchange) override { exchange.append_attribute("maxLeverage") = 1.0; }
};

}  // namespace

TEST_F(FeeAccountLeverageTest, ALeveragedFillAddsItsLoansPrincipalToTheSum)
{
    limit(kA, OrderDirection::SELL, DEC(3.0), DEC(300.37));
    const auto payload = MessagePayload::create<PlaceOrderLimitPayload>(
        OrderDirection::BUY, DEC(1.0), DEC(301.0), DEC(1.0), kBookId);
    const auto result = exchange->clearingManager().handleOrder(LimitOrderDesc{.agentId = kB, .payload = payload});
    ASSERT_EQ(result.ec, OrderErrorCode::VALID);
    std::ignore = exchange->books()[kBookId]->placeLimitOrder(
        OrderClientContext{kB}, Timestamp{}, result.orderSize, OrderDirection::BUY, DEC(301.0), DEC(1.0));
    ASSERT_EQ(trades().size(), 1u) << "the leveraged buy did not fill";

    // The buyer pays for twice its order with half its own quote; the half the exchange lends is new quote.
    decimal_t lent{};
    for (const auto& [id, loan] : exchange->accounts().at(kB).at(kBookId).loans()) {
        lent += loan.amount() * loan.leverage() / (decimal_t{1} + loan.leverage());
    }
    ASSERT_GT(lent, 0_dec) << "the buy took no loan";
    const auto after = total();
    EXPECT_EQ(after.base, initial.base);
    EXPECT_EQ(after.quote - initial.quote, lent) << "the sum grew by other than what the exchange lent";
}
