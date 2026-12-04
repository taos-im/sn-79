/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */

#include "taosim/matching/FeePolicy.hpp"
#include "taosim/matching/FeePolicyWrapper.hpp"
#include "taosim/decimal/decimal.hpp"
#include "formatting.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "MultiBookExchangeAgent.hpp"
#include "taosim/agent/DistributedProxyAgent.hpp"
#include "taosim/message/MultiBookMessagePayloads.hpp"
#include <algorithm>
#include "Order.hpp"
#include "taosim/message/PayloadFactory.hpp"
#include "Simulation.hpp"
#include <taosim/net/server.hpp>
#include "util.hpp"
#include <taosim/matching/ClearingManager.hpp>

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <pugixml.hpp>

#include <regex>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <functional>
#include <latch>
#include <memory>
#include <string>
#include <thread>
#include <utility>

//-------------------------------------------------------------------------

using namespace taosim;
using namespace taosim::accounting;
using namespace taosim::book;
using namespace taosim::matching;
using namespace taosim::literals;

using namespace testing;

using testing::StrEq;
using testing::Values;

namespace fs = std::filesystem;

//-------------------------------------------------------------------------

static constexpr bool postOnly = false;
static constexpr taosim::TimeInForce timeInForce = taosim::TimeInForce::GTC;

//-------------------------------------------------------------------------

namespace
{

const auto kTestDataPath = fs::path{__FILE__}.parent_path() / "data";

std::string normalizeOutput(const std::string& input) {
    std::string result = std::regex_replace(input, std::regex(R"((\.\d*?[1-9])0+|\.(0+))"), "$1");
    result = std::regex_replace(result, std::regex(R"(\s{2,})"), " ");
    return result;

}

void printOrderbook(Book::Ptr book){
    const auto orderbookState = normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); }));
    fmt::println("{}", orderbookState);
}

void printBalances(const taosim::accounting::Balances& balances, const AgentId agentId){
    std::string baseString = normalizeOutput(fmt::format("{}", balances.base));
    std::string quoteString = normalizeOutput(fmt::format("{}", *balances.quote));
    fmt::println("Agent {} => \tBase: {} \n\t\tQuote: {}", agentId, baseString, quoteString);
    for (auto it = balances.m_loans.begin(); it != balances.m_loans.end(); it++){
        if (it == balances.m_loans.begin())
            fmt::println("----------------------------");

        const auto& loan = it->second;
        fmt::println("Loan id:{}  amount:{}  lev:{}  dir:{}  col:(B:{}|Q:{})  margin:{}", 
            it->first, loan.amount(), loan.leverage(), 
            loan.direction() == OrderDirection::BUY ? "BUY" : "SELL",
            loan.collateral().base(), loan.collateral().quote(), loan.marginCallPrice()
        );
    }
    fmt::println("======================================================");
}

//-------------------------------------------------------------------------

// The STP already-resting gate treats equal timestamps as "same instruction" and
// stands down; real placements arrive at distinct times, so these tests' do too.
Timestamp nextPlacementTimestamp() noexcept
{
    static Timestamp ts{};
    return ++ts;
}

template<typename... Args>
requires std::constructible_from<PlaceOrderMarketPayload, Args..., BookId>
std::pair<MarketOrder::Ptr, OrderErrorCode> placeMarketOrder(
    MultiBookExchangeAgent* exchange, AgentId agentId, BookId bookId, STPFlag stpFlag, Args&&... args)
{
    const auto payload = MessagePayload::create<PlaceOrderMarketPayload>(
        std::forward<Args>(args)..., bookId, Currency::BASE, std::nullopt, stpFlag);
    const auto orderResult = exchange->clearingManager().handleOrder(MarketOrderDesc{.agentId = agentId, .payload = payload});
    auto marketOrderPtr = exchange->books()[bookId]->placeMarketOrder(
        OrderClientContext{agentId},
        nextPlacementTimestamp(),
        orderResult.orderSize,
        payload->direction,
        payload->leverage,
        payload->stpFlag);
    return {marketOrderPtr, orderResult.ec};
}

// A miner's whole batch of orders carries ONE timestamp, so two orders on the same book in the
// same batch are separate instructions that share one. Pinning the clock reproduces that.
std::optional<Timestamp> g_pinnedOrderTimestamp{};

struct PinnedOrderTimestamp
{
    explicit PinnedOrderTimestamp(Timestamp ts) { g_pinnedOrderTimestamp = ts; }
    ~PinnedOrderTimestamp() { g_pinnedOrderTimestamp.reset(); }
};

template<typename... Args>
requires std::constructible_from<PlaceOrderLimitPayload, Args..., BookId>
std::pair<LimitOrder::Ptr, OrderErrorCode> placeLimitOrder(
    MultiBookExchangeAgent* exchange,
    AgentId agentId,
    BookId bookId,
    bool postOnly,
    taosim::TimeInForce timeInForce,
    std::optional<Timestamp> expiryPeriod,
    STPFlag stpFlag,
    Args&&... args)
{
    const auto payload = MessagePayload::create<PlaceOrderLimitPayload>(
        std::forward<Args>(args)..., bookId, Currency::BASE, std::nullopt, postOnly, timeInForce, std::nullopt, stpFlag);
    const auto orderResult = exchange->clearingManager().handleOrder(LimitOrderDesc{.agentId = agentId, .payload = payload});
    // DISTINCT TIMESTAMPS, because equal ones mean "same instruction" to the engine. Book.cpp stands STP
    // down when iop->timestamp() == order->timestamp(): that is the sweep-and-its-target case, where
    // cancelling the resting side would destroy the very order the sweep exists to fill. Passing
    // Timestamp{} for every order therefore told the engine these were all one instruction, STP correctly
    // never fired, and the test asserted that it had. Separate instructions carry separate timestamps in
    // production, so a monotonic counter is what this test actually means.
    static Timestamp s_testOrderClock{};
    ++s_testOrderClock;
    const Timestamp orderTimestamp = g_pinnedOrderTimestamp.value_or(s_testOrderClock);
    auto limitOrderPtr = exchange->books()[bookId]->placeLimitOrder(
        OrderClientContext{agentId},
        orderTimestamp,
        orderResult.orderSize,
        payload->direction,
        payload->price,
        payload->leverage,
        payload->stpFlag);
    return {limitOrderPtr, orderResult.ec};
}

template<typename... Args>
requires std::constructible_from<PlaceOrderLimitPayload, Args..., BookId>
std::pair<LimitOrder::Ptr, OrderErrorCode> placeLimitOrder(
    MultiBookExchangeAgent* exchange, AgentId agentId, BookId bookId, Args&&... args)
{
    return placeLimitOrder(
        exchange,
        agentId,
        bookId,
        false,
        taosim::TimeInForce::GTC,
        std::nullopt,
        STPFlag::CO,
        std::forward<Args>(args)...);
}

//-------------------------------------------------------------------------

class SelfTradePreventionTest
    : public testing::TestWithParam<std::pair<Timestamp, fs::path>>
{
public:
    const AgentId agent1 = -1, agent2 = -2, agent3 = -3, agent4 = -4;
    const BookId bookId{};

    taosim::util::Nodes nodes;
    std::unique_ptr<Simulation> simulation;
    MultiBookExchangeAgent* exchange;
    Book::Ptr book;

protected:
    void SetUp() override
    {
        static constexpr Timestamp kStepSize = 10;
        nodes = taosim::util::parseSimulationFile(kTestDataPath / "MultiAgentFees.xml");
        simulation = std::make_unique<Simulation>();
        simulation->setDebug(false);
        simulation->configure(nodes.simulation);
        exchange = simulation->exchange();
        book = exchange->books()[bookId];
    
        exchange->accounts().registerLocal("agent1");
        exchange->accounts().registerLocal("agent2");
        exchange->accounts().registerLocal("agent3");
        exchange->accounts().registerLocal("agent4");

        // filling the book
        placeLimitOrder(exchange, agent4, bookId, OrderDirection::BUY, 3_dec, 291_dec, DEC(0.));
        placeLimitOrder(exchange, agent4, bookId, OrderDirection::BUY, 1_dec, 297_dec, DEC(0.));
        placeLimitOrder(exchange, agent4, bookId, OrderDirection::SELL, 2_dec, 303_dec, DEC(0.));
        placeLimitOrder(exchange, agent4, bookId, OrderDirection::SELL, 8_dec, 307_dec, DEC(0.));
    }

};

//-------------------------------------------------------------------------

}  // namespace

//-------------------------------------------------------------------------

TEST_F(SelfTradePreventionTest, LimitOrderBuyCO)
{

    EXPECT_THAT(
        normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
        StrEq("ask,303,2,307,8\n"
              "bid,297,1,291,3\n"));
              
    
    //---------------------- No prevention trades
    placeLimitOrder(exchange, agent1, bookId, OrderDirection::BUY, 5_dec, 301_dec, DEC(0.));

    EXPECT_THAT(
        normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
        StrEq("ask,303,2,307,8\n"
              "bid,301,5,297,1,291,3\n"));

    placeLimitOrder(exchange, agent2, bookId, OrderDirection::SELL, 4_dec, 301_dec, DEC(1.));

    EXPECT_THAT(
        normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
        StrEq("ask,301,3,303,2,307,8\n"
              "bid,297,1,291,3\n"));

    placeLimitOrder(exchange, agent3, bookId, OrderDirection::SELL, 2_dec, 301_dec, DEC(.5));

    EXPECT_THAT(
        normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
        StrEq("ask,301,6,303,2,307,8\n"
              "bid,297,1,291,3\n"));
    //-------------------------------------------------------------------------

    
    //---------------------- Buy STP | Normal
    placeLimitOrder(exchange, agent2, bookId, OrderDirection::BUY, 5_dec, 301_dec, DEC(0.));

    EXPECT_THAT(
        normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
        StrEq("ask,303,2,307,8\n"
              "bid,301,2,297,1,291,3\n"));
    //-------------------------------------------------------------------------


    //---------------------- Buy STP | Margin
    placeLimitOrder(exchange, agent3, bookId, OrderDirection::SELL, 3_dec, 301_dec, DEC(1.));

    EXPECT_THAT(
        normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
        StrEq("ask,301,4,303,2,307,8\n"
              "bid,297,1,291,3\n"));

    placeLimitOrder(exchange, agent3, bookId, OrderDirection::BUY, 2_dec, 301_dec, DEC(0.));

    EXPECT_THAT(
        normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
        StrEq("ask,303,2,307,8\n"
              "bid,301,2,297,1,291,3\n"));
    //-------------------------------------------------------------------------

}

//-------------------------------------------------------------------------

// SEPARATE INSTRUCTIONS CAN SHARE A TIMESTAMP, so STP must not key off timestamp equality.
//
// Simulation::m_time.current is set per delivered message to instr.delay, a per-batch offset, so a
// miner's whole batch carries one timestamp. On a running exchange one agent registers
// well over a hundred orders under a single timestamp, one per book. Today's traffic happens to
// place at most one order per book per batch, which is the only reason Book.cpp's
// `iop->timestamp() != order->timestamp()` guard does not misfire. Two orders on the SAME book in
// one batch -- a bid and an ask, or two ladder levels -- are separate instructions sharing a
// timestamp, and the guard reads them as one instruction and stands STP down.
TEST_F(SelfTradePreventionTest, SameBatchTimestampStillPrevents)
{
    PinnedOrderTimestamp pinned{Timestamp{4242}};

    placeLimitOrder(exchange, agent1, bookId, OrderDirection::SELL, 3_dec, 301_dec, DEC(0.));

    EXPECT_THAT(
        normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
        StrEq("ask,301,3,303,2,307,8\n"
              "bid,297,1,291,3\n"));

    // Same agent, same book, same batch timestamp: CO must cancel the resting sell and rest the buy.
    placeLimitOrder(exchange, agent1, bookId, OrderDirection::BUY, 2_dec, 301_dec, DEC(0.));

    EXPECT_THAT(
        normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
        StrEq("ask,303,2,307,8\n"
              "bid,301,2,297,1,291,3\n"));
}

// //-------------------------------------------------------------------------

// TEST_F(SelfTradePreventionTest, LimitOrderSellCO)
// {
//     //---------------------- No prevention trades
//     placeLimitOrder(exchange, agent1, bookId, OrderDirection::SELL, 5_dec, 299_dec, DEC(0.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,299,5,303,2,307,8\n"
//               "bid,297,1,291,3\n"));

//     placeLimitOrder(exchange, agent2, bookId, OrderDirection::BUY, 4_dec, 299_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,3,297,1,291,3\n"));

//     placeLimitOrder(exchange, agent3, bookId, OrderDirection::BUY, 2_dec, 299_dec, DEC(.5));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,6,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

    
//     //---------------------- SELL STP | Normal
//     placeLimitOrder(exchange, agent2, bookId, OrderDirection::SELL, 5_dec, 299_dec, DEC(0.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,299,2,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------


//     //---------------------- SELL STP | Margin
//     placeLimitOrder(exchange, agent3, bookId, OrderDirection::BUY, 3_dec, 299_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,4,297,1,291,3\n"));

//     placeLimitOrder(exchange, agent3, bookId, OrderDirection::SELL, 1_dec, 299_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,299,2,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

// }

// //-------------------------------------------------------------------------

// TEST_F(SelfTradePreventionTest, LimitOrderBuyNone)
// {
//     //---------------------- No prevention trades
//     placeLimitOrder(exchange, agent1, bookId, OrderDirection::BUY, 5_dec, 301_dec, DEC(0.));
//     placeLimitOrder(exchange, agent2, bookId, OrderDirection::SELL, 4_dec, 301_dec, DEC(1.));
//     placeLimitOrder(exchange, agent3, bookId, OrderDirection::SELL, 2_dec, 301_dec, DEC(.5));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,301,6,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

//     const STPFlag stpFlag = STPFlag::NONE;

//     //---------------------- Buy STP | Normal
//     placeLimitOrder(exchange, agent2, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::BUY, 2_dec, 301_dec, DEC(0.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,301,4,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------


//     //---------------------- Buy STP | Margin
//     placeLimitOrder(exchange, agent3, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::BUY, 2_dec, 301_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

// }

// //-------------------------------------------------------------------------

// TEST_F(SelfTradePreventionTest, LimitOrderSellNone)
// {
//     //---------------------- No prevention trades
//     placeLimitOrder(exchange, agent1, bookId, OrderDirection::SELL, 5_dec, 299_dec, DEC(0.));
//     placeLimitOrder(exchange, agent2, bookId, OrderDirection::BUY, 4_dec, 299_dec, DEC(1.));
//     placeLimitOrder(exchange, agent3, bookId, OrderDirection::BUY, 2_dec, 299_dec, DEC(.5));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,6,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

//     const STPFlag stpFlag = STPFlag::NONE;
    
//     //---------------------- SELL STP | Normal
//     placeLimitOrder(exchange, agent2, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::SELL, 2_dec, 299_dec, DEC(0.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,4,297,1,291,3\n"));
//     //-------------------------------------------------------------------------


//     //---------------------- SELL STP | Margin
//     placeLimitOrder(exchange, agent3, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::SELL, 2_dec, 299_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

// }

// //-------------------------------------------------------------------------

// TEST_F(SelfTradePreventionTest, LimitOrderBuyCN)
// {
                 
//     //---------------------- No prevention trades
//     placeLimitOrder(exchange, agent1, bookId, OrderDirection::BUY, 5_dec, 301_dec, DEC(0.));
//     placeLimitOrder(exchange, agent2, bookId, OrderDirection::SELL, 4_dec, 301_dec, DEC(1.));
//     placeLimitOrder(exchange, agent3, bookId, OrderDirection::SELL, 2_dec, 301_dec, DEC(.5));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,301,6,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

    
//     const STPFlag stpFlag = STPFlag::CN;

//     //---------------------- Buy STP | Normal
//     placeLimitOrder(exchange, agent2, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::BUY, 5_dec, 301_dec, DEC(0.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,301,6,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------


//     //---------------------- Buy STP | Margin
//     placeLimitOrder(exchange, agent3, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::BUY, 1_dec, 301_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,301,4,303,2,307,8\n"
//               "bid,297,1,291,3\n"));

//     placeLimitOrder(exchange, agent3, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::BUY, 2_dec, 301_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,301,3,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

// }

// //-------------------------------------------------------------------------

// TEST_F(SelfTradePreventionTest, LimitOrderSellCN)
// {
//     //---------------------- No prevention trades
//     placeLimitOrder(exchange, agent1, bookId, OrderDirection::SELL, 5_dec, 299_dec, DEC(0.));
//     placeLimitOrder(exchange, agent2, bookId, OrderDirection::BUY, 4_dec, 299_dec, DEC(1.));
//     placeLimitOrder(exchange, agent3, bookId, OrderDirection::BUY, 2_dec, 299_dec, DEC(.5));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,6,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

//     const STPFlag stpFlag = STPFlag::CN;
    
//     //---------------------- SELL STP | Normal
//     placeLimitOrder(exchange, agent2, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::SELL, 5_dec, 299_dec, DEC(0.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,6,297,1,291,3\n"));
//     //-------------------------------------------------------------------------


//     //---------------------- SELL STP | Margin
//     placeLimitOrder(exchange, agent3, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::SELL, 1_dec, 299_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,4,297,1,291,3\n"));

//     placeLimitOrder(exchange, agent3, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::SELL, 2_dec, 299_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,3,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

// }

// //-------------------------------------------------------------------------

// TEST_F(SelfTradePreventionTest, LimitOrderBuyCB)
// {
                 
//     //---------------------- No prevention trades
//     placeLimitOrder(exchange, agent1, bookId, OrderDirection::BUY, 5_dec, 301_dec, DEC(0.));
//     placeLimitOrder(exchange, agent2, bookId, OrderDirection::SELL, 4_dec, 301_dec, DEC(1.));
//     placeLimitOrder(exchange, agent4, bookId, OrderDirection::SELL, 2_dec, 301_dec, DEC(0.));
//     placeLimitOrder(exchange, agent3, bookId, OrderDirection::SELL, 2_dec, 301_dec, DEC(.5));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,301,8,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

    
//     const STPFlag stpFlag = STPFlag::CB;

//     //---------------------- Buy STP | Normal
//     placeLimitOrder(exchange, agent2, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::BUY, 2_dec, 301_dec, DEC(0.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,301,5,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------


//     //---------------------- Buy STP | Margin
//     placeLimitOrder(exchange, agent3, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::BUY, 1_dec, 301_dec, DEC(.0));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,301,4,303,2,307,8\n"
//               "bid,297,1,291,3\n"));

//     placeLimitOrder(exchange, agent3, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::BUY, 1_dec, 301_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

// }

// //-------------------------------------------------------------------------

// TEST_F(SelfTradePreventionTest, LimitOrderSellCB)
// {
//     //---------------------- No prevention trades
//     placeLimitOrder(exchange, agent1, bookId, OrderDirection::SELL, 5_dec, 299_dec, DEC(0.));
//     placeLimitOrder(exchange, agent2, bookId, OrderDirection::BUY, 4_dec, 299_dec, DEC(1.));
//     placeLimitOrder(exchange, agent4, bookId, OrderDirection::BUY, 2_dec, 299_dec, DEC(0.));
//     placeLimitOrder(exchange, agent3, bookId, OrderDirection::BUY, 2_dec, 299_dec, DEC(.5));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,8,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

//     const STPFlag stpFlag = STPFlag::CB;
    
//     //---------------------- SELL STP | Normal
//     placeLimitOrder(exchange, agent2, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::SELL, 2_dec, 299_dec, DEC(0.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,5,297,1,291,3\n"));
//     //-------------------------------------------------------------------------


//     //---------------------- SELL STP | Margin
//     placeLimitOrder(exchange, agent3, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::SELL, 1_dec, 299_dec, DEC(0.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,4,297,1,291,3\n"));

//     placeLimitOrder(exchange, agent3, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::SELL, 2_dec, 299_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

// }

// //-------------------------------------------------------------------------

// TEST_F(SelfTradePreventionTest, LimitOrderBuyDC)
// {
                 
//     //---------------------- No prevention trades
//     placeLimitOrder(exchange, agent1, bookId, OrderDirection::BUY, 5_dec, 301_dec, DEC(0.));
//     placeLimitOrder(exchange, agent2, bookId, OrderDirection::SELL, 4_dec, 301_dec, DEC(1.));
//     placeLimitOrder(exchange, agent3, bookId, OrderDirection::SELL, 2_dec, 301_dec, DEC(.5));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,301,6,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

    
//     const STPFlag stpFlag = STPFlag::DC;

//     //---------------------- Buy STP | Normal
//     placeLimitOrder(exchange, agent2, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::BUY, 2_dec, 301_dec, DEC(0.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,301,4,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------


//     //---------------------- Buy STP | Margin
//     placeLimitOrder(exchange, agent2, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::BUY, 2_dec, 301_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

// }

// //-------------------------------------------------------------------------

// TEST_F(SelfTradePreventionTest, LimitOrderSellDC)
// {
//     //---------------------- No prevention trades
//     placeLimitOrder(exchange, agent1, bookId, OrderDirection::SELL, 5_dec, 299_dec, DEC(0.));
//     placeLimitOrder(exchange, agent2, bookId, OrderDirection::BUY, 4_dec, 299_dec, DEC(1.));
//     placeLimitOrder(exchange, agent3, bookId, OrderDirection::BUY, 2_dec, 299_dec, DEC(.5));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,6,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

//     const STPFlag stpFlag = STPFlag::DC;
    
//     //---------------------- SELL STP | Normal
//     placeLimitOrder(exchange, agent2, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::SELL, 2_dec, 299_dec, DEC(0.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,299,4,297,1,291,3\n"));
//     //-------------------------------------------------------------------------


//     //---------------------- SELL STP | Margin
//     placeLimitOrder(exchange, agent2, bookId, postOnly, timeInForce, std::nullopt, stpFlag, OrderDirection::SELL, 2_dec, 299_dec, DEC(1.));

//     EXPECT_THAT(
//         normalizeOutput(taosim::util::captureOutput([&] { book->printCSV(); })),
//         StrEq("ask,303,2,307,8\n"
//               "bid,297,1,291,3\n"));
//     //-------------------------------------------------------------------------

// }

//-------------------------------------------------------------------------
// ENGINE-INITIATED CANCELS REACH THE OWNER IN BOTH MECHANISMS.
//
// An STP cancel of a
// miner's order was narrated by the engine and never announced to the miner, because both notice
// sites in Book::preventSelfTrade were gated on exchangeServiceMode() on the belief that a simulation
// miner sees the cancellation as a book event. The published books carry no such field, and the
// validator builds a miner's notices from the proxy's messages alone. A GTT expiry did announce
// itself, but one expiry period late: scheduled as (now, expiryPeriod), the expiry message arrived
// with that latency and respondToMessage mirrored it onto the reply.
//
// This fixture IS the stepped simulation (MultiAgentFees.xml declares a DistributedProxyAgent with
// exchangeServiceMode off), so what it sees on the proxy is what a simulation miner is told.
//-------------------------------------------------------------------------

namespace
{

::Message::Ptr findCancelNotice(
    taosim::agent::DistributedProxyAgent* proxy, AgentId owner, OrderID orderId)
{
    for (const auto& msg : proxy->messages()) {
        if (msg->type != "RESPONSE_DISTRIBUTED_CANCEL_ORDERS") continue;
        const auto pld = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
        if (pld == nullptr || pld->agentId != owner) continue;
        const auto sub = std::dynamic_pointer_cast<CancelOrdersResponsePayload>(pld->payload);
        if (sub != nullptr && std::find(sub->orderIds.begin(), sub->orderIds.end(), orderId) != sub->orderIds.end()) {
            return msg;
        }
    }
    return nullptr;
}

}  // namespace

TEST_F(SelfTradePreventionTest, StpRestingCancelIsAnnouncedToTheOwnerInSimulationMode)
{
    auto* proxy = simulation->proxy();
    ASSERT_NE(proxy, nullptr);
    ASSERT_FALSE(proxy->exchangeServiceMode()) << "the stepped simulation is the mechanism that heard nothing";
    proxy->clearMessages();

    // The same sequence as LimitOrderBuyCO up to the STP step, with a miner in agent2's place: it rests a
    // SELL at 301, then buys through its own price. CANCEL_OLDEST removes the resting SELL.
    const AgentId miner = exchange->accounts().registerRemote();
    placeLimitOrder(exchange, agent1, bookId, OrderDirection::BUY, 5_dec, 301_dec, DEC(0.));
    auto [resting, restingEc] = placeLimitOrder(exchange, miner, bookId, OrderDirection::SELL, 4_dec, 301_dec, DEC(1.));
    ASSERT_NE(resting, nullptr);
    const OrderID restingId = resting->id();
    placeLimitOrder(exchange, agent3, bookId, OrderDirection::SELL, 2_dec, 301_dec, DEC(.5));
    placeLimitOrder(exchange, miner, bookId, OrderDirection::BUY, 5_dec, 301_dec, DEC(0.));

    const auto notice = findCancelNotice(proxy, miner, restingId);
    ASSERT_NE(notice, nullptr)
        << "STP cancelled resting order " << restingId << " of miner " << miner
        << " and no RESPONSE_DISTRIBUTED_CANCEL_ORDERS naming it reached the proxy";
}

TEST_F(SelfTradePreventionTest, StpIncomingCancelIsAnnouncedToTheOwnerInSimulationMode)
{
    auto* proxy = simulation->proxy();
    ASSERT_NE(proxy, nullptr);
    proxy->clearMessages();

    const AgentId miner = exchange->accounts().registerRemote();
    auto [resting, restingEc] = placeLimitOrder(exchange, miner, bookId, OrderDirection::SELL, 4_dec, 301_dec, DEC(1.));
    ASSERT_NE(resting, nullptr);
    // CANCEL_NEWEST: the incoming BUY is the one that goes.
    auto [incoming, incomingEc] = placeLimitOrder(
        exchange, miner, bookId, false, taosim::TimeInForce::GTC, std::nullopt, STPFlag::CN,
        OrderDirection::BUY, 5_dec, 301_dec, DEC(0.));
    ASSERT_NE(incoming, nullptr);

    ASSERT_NE(findCancelNotice(proxy, miner, incoming->id()), nullptr)
        << "STP cancelled the incoming order " << incoming->id() << " and its owner was not told";
    EXPECT_EQ(findCancelNotice(proxy, miner, resting->id()), nullptr)
        << "the resting order survived CANCEL_NEWEST and must not be announced as cancelled";
}

// A local agent's STP cancel is not the proxy's to forward: the
// notice went out under the local agent's negative id, every background self-cross added one to the validator
// request, and the validator dropped it. A miner's notice above is unchanged.
TEST_F(SelfTradePreventionTest, ALocalAgentsStpCancelIsNotPushedToTheProxy)
{
    auto* proxy = simulation->proxy();
    ASSERT_NE(proxy, nullptr);
    proxy->clearMessages();

    auto [resting, restingEc] = placeLimitOrder(exchange, agent2, bookId, OrderDirection::SELL, 4_dec, 301_dec, DEC(1.));
    ASSERT_NE(resting, nullptr);
    placeLimitOrder(exchange, agent2, bookId, OrderDirection::BUY, 5_dec, 301_dec, DEC(0.));
    auto [rest2, rest2Ec] = placeLimitOrder(exchange, agent3, bookId, OrderDirection::SELL, 4_dec, 302_dec, DEC(1.));
    ASSERT_NE(rest2, nullptr);
    auto [incoming, incomingEc] = placeLimitOrder(
        exchange, agent3, bookId, false, taosim::TimeInForce::GTC, std::nullopt, STPFlag::CN,
        OrderDirection::BUY, 5_dec, 302_dec, DEC(0.));
    ASSERT_NE(incoming, nullptr);

    for (const auto& msg : proxy->messages()) {
        const auto pld = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
        EXPECT_FALSE(pld != nullptr && pld->agentId < 0)
            << msg->type << " for local agent " << pld->agentId << " was pushed to the proxy";
    }
}

TEST_F(SelfTradePreventionTest, GttExpiryIsScheduledAtTheDeadlineSoItsAnswerIsNotDelayed)
{
    const Timestamp now = simulation->currentTimestamp();
    const Timestamp expiry = 60'000'000'000;  // 60 s, the s_gtd scenario's period
    auto& queue = simulation->messageQueue();
    while (!queue.empty()) queue.pop();

    exchange->receiveMessage(::Message::create(
        now, now, "agent1", exchange->name(), "PLACE_ORDER_LIMIT",
        MessagePayload::create<PlaceOrderLimitPayload>(
            OrderDirection::BUY, 1_dec, 290_dec, DEC(0.), bookId, Currency::BASE, std::nullopt, false,
            taosim::TimeInForce::GTT, std::optional<Timestamp>{expiry}, STPFlag::CO)));

    ::Message::Ptr cancel;
    while (!queue.empty()) {
        auto msg = queue.top();
        queue.pop();
        if (msg->type == "EXPIRE_ORDERS") { cancel = msg; break; }
    }
    ASSERT_NE(cancel, nullptr) << "a GTT placement schedules its own expiry cancel";
    EXPECT_EQ(cancel->occurrence, now + expiry);
    // respondToMessage replies with latency (arrival - occurrence). Scheduled as (now, expiry) this
    // message carried a 60 s latency and the owner's RDCO came back 60 s after the cancel.
    EXPECT_EQ(cancel->arrival, cancel->occurrence)
        << "an expiry that arrives later than it occurs is answered that much later again";
}

// A GTT order filled whole on arrival never rests, so it queues no expiry: every such placement used to queue
// one, a no-op message held in the queue and in every checkpoint until its deadline.
TEST_F(SelfTradePreventionTest, AGttOrderFilledWholeOnArrivalQueuesNoExpiry)
{
    const Timestamp now = simulation->currentTimestamp();
    auto& queue = simulation->messageQueue();
    while (!queue.empty()) queue.pop();
    ASSERT_EQ(book->bestAsk(), 303_dec);

    // The book's best ask is 2@303: a GTT buy of 2 at 303 fills it whole on arrival and never rests.
    exchange->receiveMessage(::Message::create(
        now, now, "agent1", exchange->name(), "PLACE_ORDER_LIMIT",
        MessagePayload::create<PlaceOrderLimitPayload>(
            OrderDirection::BUY, 2_dec, 303_dec, DEC(0.), bookId, Currency::BASE, std::nullopt, false,
            taosim::TimeInForce::GTT, std::optional<Timestamp>{60'000'000'000}, STPFlag::CO)));

    EXPECT_EQ(book->bestAsk(), 307_dec) << "the GTT buy did not fill the ask at 303 whole";
    EXPECT_EQ(book->bestBid(), 297_dec) << "the GTT buy rested";
    while (!queue.empty()) {
        EXPECT_NE(queue.top()->type, "EXPIRE_ORDERS") << "an order that never rested queued an expiry";
        queue.pop();
    }
}

// A local agent's GTT order: its expiry on an order already gone says nothing (it answered 'Order IDs
// ... do not exist'), and on a resting one it cancels the order and answers as a cancel.
TEST_F(SelfTradePreventionTest, AGttExpiryOfALocalOrderAlreadyGoneSaysNothing)
{
    const Timestamp now = simulation->currentTimestamp();
    auto& queue = simulation->messageQueue();
    const auto drain = [&] {
        std::vector<::Message::Ptr> out;
        while (!queue.empty()) {
            out.push_back(queue.top());
            queue.pop();
        }
        return out;
    };
    const auto place = [&] {
        exchange->receiveMessage(::Message::create(
            now, now, "agent1", exchange->name(), "PLACE_ORDER_LIMIT",
            MessagePayload::create<PlaceOrderLimitPayload>(
                OrderDirection::BUY, 1_dec, 290_dec, DEC(0.), bookId, Currency::BASE, std::nullopt, false,
                taosim::TimeInForce::GTT, std::optional<Timestamp>{60'000'000'000}, STPFlag::CO)));
        ::Message::Ptr expiry;
        for (const auto& msg : drain()) {
            if (msg->type == "EXPIRE_ORDERS") expiry = msg;
        }
        return expiry;
    };
    drain();

    const auto gone = place();
    ASSERT_NE(gone, nullptr);
    const OrderID goneId = std::static_pointer_cast<CancelOrdersPayload>(gone->payload)->cancellations.at(0).id;
    ASSERT_TRUE(exchange->books()[bookId]->cancelOrder(goneId, std::nullopt)) << "the owner cancels it first";
    exchange->receiveMessage(gone);
    for (const auto& msg : drain()) {
        EXPECT_NE(msg->type, "ERROR_RESPONSE_CANCEL_ORDERS") << "the expiry of an order already gone sent a notice";
    }

    const auto resting = place();
    ASSERT_NE(resting, nullptr);
    const OrderID restingId = std::static_pointer_cast<CancelOrdersPayload>(resting->payload)->cancellations.at(0).id;
    exchange->receiveMessage(resting);
    EXPECT_FALSE(exchange->books()[bookId]->getOrder(restingId).has_value()) << "the expired order is on the book";
    const auto answers = drain();
    EXPECT_TRUE(std::ranges::any_of(answers, [](const auto& m) { return m->type == "RESPONSE_CANCEL_ORDERS"; }))
        << "the owner is not told its order expired";
}
