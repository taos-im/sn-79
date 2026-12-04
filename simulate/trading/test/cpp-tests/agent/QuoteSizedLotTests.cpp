/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */

// Quote-sized orders where the base grid is finer than the lot (baseDecimals 9, volumeDecimals 4). A quote-sized limit
// that rests is cut to the lot, as every other rest is. A quote-sized buy that takes is charged at baseDecimals, the
// volume it receives. The simulation's configurations put the base grid on the lot; this config sets the two apart.

#include "MultiBookExchangeAgent.hpp"
#include "Simulation.hpp"
#include "util.hpp"
#include <taosim/message/ExchangeAgentMessagePayloads.hpp>
#include <taosim/message/MultiBookMessagePayloads.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <range/v3/algorithm/find.hpp>
#include <range/v3/algorithm/sort.hpp>

#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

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

class QuoteSizedLotTest : public Test
{
protected:
    // MultiAgentFees.xml with the base grid at nine decimals, the lot left at four.
    void SetUp() override
    {
        std::ifstream in{kTestDataPath / "MultiAgentFees.xml"};
        std::stringstream text;
        text << in.rdbuf();
        auto xml = text.str();
        const std::string from{"baseDecimals=\"4\""};
        const auto at = xml.find(from);
        ASSERT_NE(at, std::string::npos);
        xml.replace(at, from.size(), "baseDecimals=\"9\"");
        m_dir = fs::temp_directory_path() / fs::path{"quote-sized-lot"};
        fs::create_directories(m_dir);
        const auto file = m_dir / "MultiAgentFeesBase9.xml";
        std::ofstream{file} << xml;

        nodes = taosim::util::parseSimulationFile(file);
        simulation = std::make_unique<Simulation>();
        simulation->setDebug(false);
        simulation->configure(nodes.simulation);
        exchange = simulation->exchange();
        ASSERT_NE(exchange, nullptr);
        book = exchange->books().at(kBookId);
    }

    void TearDown() override
    {
        std::error_code ec;
        fs::remove_all(m_dir, ec);
    }

    void send(AgentId agentId, MessagePayload::Ptr payload)
    {
        exchange->receiveMessage(Message::create(
            simulation->currentTimestamp(),
            simulation->currentTimestamp(),
            "DISTRIBUTED_PROXY_AGENT",
            "EXCHANGE",
            "DISTRIBUTED_PLACE_ORDER_LIMIT",
            MessagePayload::create<DistributedAgentResponsePayload>(agentId, std::move(payload))));
    }

    [[nodiscard]] static PlaceOrderLimitPayload::Ptr limit(
        OrderDirection direction, taosim::decimal_t volume, taosim::decimal_t price, Currency currency)
    {
        return MessagePayload::create<PlaceOrderLimitPayload>(direction, volume, price, kBookId, currency);
    }

    // The volume resting on `side`, every order's.
    [[nodiscard]] std::vector<taosim::decimal_t> resting(OrderDirection side) const
    {
        std::vector<taosim::decimal_t> out;
        for (const auto& level : side == OrderDirection::BUY ? book->buyQueue() : book->sellQueue()) {
            for (const auto& order : level) out.push_back(order->volume());
        }
        return out;
    }

    [[nodiscard]] taosim::accounting::Balances& balances(AgentId agentId) const
    {
        return exchange->accounts().at(agentId).at(kBookId);
    }

    fs::path m_dir;
    taosim::util::Nodes nodes;
    std::unique_ptr<Simulation> simulation;
    MultiBookExchangeAgent* exchange{};
    taosim::book::Book::Ptr book;
};

}  // namespace

//-------------------------------------------------------------------------

TEST_F(QuoteSizedLotTest, AQuoteSizedBuyThatRestsIsCutToTheLot)
{
    send(kTrader, limit(OrderDirection::BUY, 100_dec, 3_dec, Currency::QUOTE));

    EXPECT_THAT(resting(OrderDirection::BUY), testing::ElementsAre(DEC(33.3333)));
}

TEST_F(QuoteSizedLotTest, AQuoteSizedSellThatRestsIsCutToTheLot)
{
    send(kTrader, limit(OrderDirection::SELL, 100_dec, 3_dec, Currency::QUOTE));

    EXPECT_THAT(resting(OrderDirection::SELL), testing::ElementsAre(DEC(33.3333)));
}

TEST_F(QuoteSizedLotTest, AQuoteSizedBuyThatTakesIsChargedForWhatItReceives)
{
    send(kCounterparty, limit(OrderDirection::SELL, 10_dec, 3_dec, Currency::BASE));
    const auto quoteBefore = balances(kTrader).quote->getTotal();
    const auto baseBefore = balances(kTrader).base.getTotal();

    send(kTrader, limit(OrderDirection::BUY, 10_dec, 3_dec, Currency::QUOTE));

    const auto received = balances(kTrader).base.getTotal() - baseBefore;
    const auto paid = quoteBefore - balances(kTrader).quote->getTotal();
    ASSERT_GT(received, 0_dec) << "the buy did not take";
    EXPECT_EQ(paid, taosim::util::round(received * 3_dec, 10))
        << "charged " << paid << " for " << received << " base at 3";
}

//-------------------------------------------------------------------------
