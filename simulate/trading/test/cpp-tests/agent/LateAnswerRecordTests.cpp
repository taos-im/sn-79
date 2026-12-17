/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */

// A LATE VALIDATOR ANSWER'S RECORDS NAME THE STATE IT WAS COMPUTED ON. The
// engine names that state on each instruction of a late agent as it reads the batch; while the exchange handles the
// instruction, every instruction, order and cancel record written for that agent carries it ("late" on the L3 line),
// and so does the order a close it asks for places. Trade and reset records, records of any other agent, and the
// records of every instruction that came on time carry none. The replay log keeps the state with each instruction it
// logs, so a replay names the same records the run did, and a replay places a close's order once.

#include "MultiBookExchangeAgent.hpp"
#include "Simulation.hpp"
#include "util.hpp"
#include <taosim/agent/DistributedProxyAgent.hpp>
#include <taosim/message/ExchangeAgentMessagePayloads.hpp>
#include <taosim/message/MultiBookMessagePayloads.hpp>
#include <taosim/message/serialization/Message.hpp>
#include <taosim/replay/helpers.hpp>

#include <boost/signals2.hpp>
#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <range/v3/algorithm/find.hpp>
#include <range/v3/algorithm/find_if.hpp>

#include <concepts>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

extern "C" {
#include <unistd.h>
}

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
constexpr Timestamp kState{29'000'000'000};

// An L3 record as the exchange emits it: its kind ('i'nstruction, 'o'rder, 't'rade, 'c'ancel, 'r'eset), the agent it
// is written for, and the state it names.
struct Record
{
    char kind{};
    AgentId agentId{};
    std::optional<Timestamp> lateState;

    bool operator==(const Record&) const = default;
};

void PrintTo(const Record& record, std::ostream* os)
{
    *os << record.kind << " agent " << record.agentId << " late "
        << (record.lateState ? std::to_string(*record.lateState) : std::string{"none"});
}

[[nodiscard]] Record recordOf(const taosim::L3LogEvent& event)
{
    return std::visit(
        [&](const auto& item) -> Record {
            using T = std::remove_cvref_t<decltype(item)>;
            if constexpr (std::same_as<T, taosim::InstructionLogContext>) {
                return {'i', item.agentId, event.lateState};
            } else if constexpr (std::same_as<T, OrderWithLogContext>) {
                return {'o', item.logContext->agentId, event.lateState};
            } else if constexpr (std::same_as<T, TradeWithLogContext>) {
                return {'t', item.logContext->aggressingAgentId, event.lateState};
            } else if constexpr (std::same_as<T, CancellationWithLogContext>) {
                return {'c', item.logContext->agentId, event.lateState};
            } else {
                return {'r', item.agentId, event.lateState};
            }
        },
        event.item);
}

//-------------------------------------------------------------------------

class LateAnswerRecordTest : public Test
{
protected:
    // MultiAgentFees.xml: one book, remote agents 0 and 1 registered at configure.
    void SetUp() override { configure(); }

    // With a log directory, the simulation logs there and the exchange keeps a replay log, Replay-0.log.
    void configure(const std::optional<fs::path>& logDir = std::nullopt)
    {
        nodes = taosim::util::parseSimulationFile(kTestDataPath / "MultiAgentFees.xml");
        if (logDir) {
            nodes.simulation.child("Agents").child("MultiBookExchangeAgent").append_child("Logging").append_child(
                "Replay");
        }
        simulation = logDir ? std::make_unique<Simulation>(0, 1, *logDir, nullptr) : std::make_unique<Simulation>();
        simulation->setDebug(false);
        simulation->configure(nodes.simulation);
        exchange = simulation->exchange();
        ASSERT_NE(exchange, nullptr);
        feed = exchange->signals().at(kBookId)->L3.connect(
            [this](taosim::L3LogEvent event) { records.push_back(recordOf(event)); });
    }

    // A validator instruction as the engine receives it, named with `lateState` as the engine names a late answer's.
    [[nodiscard]] Message::Ptr instruction(
        std::string type, AgentId agentId, MessagePayload::Ptr payload, std::optional<Timestamp> lateState) const
    {
        auto envelope = MessagePayload::create<DistributedAgentResponsePayload>(agentId, std::move(payload));
        envelope->lateState = lateState;
        return Message::create(
            simulation->currentTimestamp(), simulation->currentTimestamp(), std::string{"DISTRIBUTED_PROXY_AGENT"},
            std::string{"EXCHANGE"}, std::move(type), std::move(envelope));
    }

    void onTime(std::string type, AgentId agentId, MessagePayload::Ptr payload)
    {
        exchange->receiveMessage(instruction(std::move(type), agentId, std::move(payload), std::nullopt));
    }

    void late(std::string type, AgentId agentId, MessagePayload::Ptr payload)
    {
        exchange->receiveMessage(instruction(std::move(type), agentId, std::move(payload), kState));
    }

    [[nodiscard]] static MessagePayload::Ptr limit(
        OrderDirection direction, taosim::decimal_t volume, taosim::decimal_t price)
    {
        return MessagePayload::create<PlaceOrderLimitPayload>(direction, volume, price, kBookId);
    }

    [[nodiscard]] static MessagePayload::Ptr market(OrderDirection direction, taosim::decimal_t volume)
    {
        return MessagePayload::create<PlaceOrderMarketPayload>(direction, volume, kBookId);
    }

    // The messages the exchange has queued, in queue order.
    [[nodiscard]] std::vector<Message::Ptr> queued() const
    {
        std::vector<Message::Ptr> res;
        for (const auto& entry : simulation->messageQueue().queue().underlying()) res.push_back(entry.pmsg.msg);
        return res;
    }

    // The inner payload of the first queued message of `type`, as T.
    template<typename T>
    [[nodiscard]] std::shared_ptr<T> queuedPayload(std::string_view type) const
    {
        const auto all = queued();
        const auto it = ranges::find_if(all, [&](const auto& msg) { return msg->type == type; });
        if (it == all.end()) return nullptr;
        const auto wrapped = std::dynamic_pointer_cast<DistributedAgentResponsePayload>((*it)->payload);
        return wrapped ? std::dynamic_pointer_cast<T>(wrapped->payload) : nullptr;
    }

    // An order resting on the book for `agentId`, placed on time; its id.
    OrderID rest(AgentId agentId, OrderDirection direction, taosim::decimal_t volume, taosim::decimal_t price)
    {
        onTime("DISTRIBUTED_PLACE_ORDER_LIMIT", agentId, limit(direction, volume, price));
        const auto ack = queuedPayload<PlaceOrderLimitResponsePayload>("RESPONSE_DISTRIBUTED_PLACE_ORDER_LIMIT");
        EXPECT_NE(ack, nullptr) << "the resting order was not placed";
        forget();
        return ack ? ack->id : OrderID{};
    }

    // Clears the records and the queue, so a test reads only what follows.
    void forget()
    {
        records.clear();
        simulation->messageQueue() = taosim::message::MessageQueue{};
    }

    [[nodiscard]] std::vector<Record> recordsOf(char kind) const
    {
        std::vector<Record> res;
        for (const auto& record : records) {
            if (record.kind == kind) res.push_back(record);
        }
        return res;
    }

    // Whether every record is named as the rule says: the instruction, order and cancel records written for `agentId`
    // with kState, and every other record with none.
    [[nodiscard]] testing::AssertionResult namedOnlyFor(AgentId agentId) const
    {
        if (records.empty()) return testing::AssertionFailure() << "no record written";
        for (const auto& record : records) {
            const bool own = record.agentId == agentId && record.kind != 't' && record.kind != 'r';
            if (record.lateState != (own ? std::optional{kState} : std::nullopt)) {
                return testing::AssertionFailure() << testing::PrintToString(record) << " is named wrongly";
            }
        }
        return testing::AssertionSuccess();
    }

    [[nodiscard]] testing::AssertionResult namedNone() const
    {
        if (records.empty()) return testing::AssertionFailure() << "no record written";
        for (const auto& record : records) {
            if (record.lateState) return testing::AssertionFailure() << testing::PrintToString(record) << " is named";
        }
        return testing::AssertionSuccess();
    }

    taosim::util::Nodes nodes;
    std::unique_ptr<Simulation> simulation;
    MultiBookExchangeAgent* exchange{};
    std::vector<Record> records;
    boost::signals2::scoped_connection feed;
};

[[nodiscard]] std::optional<Timestamp> lateStateOf(const Message::Ptr& msg)
{
    const auto envelope = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
    return envelope != nullptr ? envelope->lateState : std::nullopt;
}

// The exchange keeps a replay log in a directory of the test's own.
class LateAnswerReplayLogTest : public LateAnswerRecordTest
{
protected:
    void SetUp() override
    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        configure(dir);
    }

    void TearDown() override
    {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }

    // The instructions in the replay log, read back as a replay reads them, in the order they were logged.
    [[nodiscard]] std::vector<Message::Ptr> logged() const
    {
        std::ifstream in{dir / "Replay-0.log"};
        std::vector<Message::Ptr> res;
        std::string line;
        std::getline(in, line);  // the header
        for (size_t lineNo = 2; std::getline(in, line); ++lineNo) {
            res.push_back(taosim::replay::helpers::createMessageFromLogFileEntry(line, lineNo));
        }
        return res;
    }

    const fs::path dir{fs::temp_directory_path() / fmt::format("taosim-test-late-replay-{}", ::getpid())};
};

// A REPLAY PLACES A CLOSE'S ORDER ONCE. The run logs the close and the order it places, and a replay feeds both, so a
// replayed close places none of its own; unless its sender is replaced, whose logged messages a replay does not feed.
class ReplayedCloseTest : public LateAnswerReplayLogTest
{
protected:
    // The run: a leveraged buy of kTrader, a bid to price its close, the close, late, and the order it places.
    void runAClose()
    {
        onTime("DISTRIBUTED_PLACE_ORDER_LIMIT", kCounterparty, limit(OrderDirection::SELL, 10_dec, 300_dec));
        onTime(
            "DISTRIBUTED_PLACE_ORDER_MARKET",
            kTrader,
            MessagePayload::create<PlaceOrderMarketPayload>(OrderDirection::BUY, 2_dec, 1_dec, kBookId));
        const auto ack = queuedPayload<PlaceOrderMarketResponsePayload>("RESPONSE_DISTRIBUTED_PLACE_ORDER_MARKET");
        ASSERT_NE(ack, nullptr);
        onTime("DISTRIBUTED_PLACE_ORDER_LIMIT", kCounterparty, limit(OrderDirection::BUY, 10_dec, 290_dec));
        late(
            "DISTRIBUTED_CLOSE_POSITIONS",
            kTrader,
            MessagePayload::create<ClosePositionsPayload>(ClosePosition{ack->id}, kBookId));
        const auto all = queued();
        const auto order = ranges::find_if(
            all, [](const auto& msg) { return msg->type == "DISTRIBUTED_PLACE_ORDER_MARKET"; });
        ASSERT_NE(order, all.end()) << "the close placed no order";
        exchange->receiveMessage(*order);
    }

    // The records a simulation in replay mode, replacing `replaced`, writes when `fed` is queued to it, as
    // SimulationManager::runReplay queues the log, and its exchange is handed each message for it in queue order.
    [[nodiscard]] std::vector<Record> replay(
        std::span<const Message::Ptr> fed, std::set<std::string> replaced = {}) const
    {
        auto replayNodes = taosim::util::parseSimulationFile(kTestDataPath / "MultiAgentFees.xml");
        fs::create_directories(dir / "replay");
        const auto replaying = std::make_unique<Simulation>(
            0, 1, dir / "replay", nullptr, true,
            taosim::replay::ReplayDesc{.dir = dir, .replacedAgents = std::move(replaced)});
        replaying->setDebug(false);
        replaying->configure(replayNodes.simulation);
        std::vector<Record> written;
        const boost::signals2::scoped_connection capture = replaying->exchange()->signals().at(kBookId)->L3.connect(
            [&written](taosim::L3LogEvent event) { written.push_back(recordOf(event)); });
        for (const auto& msg : fed) {
            replaying->queueMessage(msg);
        }
        auto& queue = replaying->messageQueue();
        while (!queue.empty()) {
            const auto msg = queue.top();
            queue.pop();
            if (ranges::find(msg->targets, "EXCHANGE") != msg->targets.end()) {
                replaying->exchange()->receiveMessage(msg);
            }
        }
        return written;
    }
};

}  // namespace

//-------------------------------------------------------------------------

TEST_F(LateAnswerRecordTest, ALateMarketOrderNamesItsStateOnItsInstructionLine)
{
    rest(kCounterparty, OrderDirection::SELL, 10_dec, 300_dec);

    late("DISTRIBUTED_PLACE_ORDER_MARKET", kTrader, market(OrderDirection::BUY, 1_dec));

    EXPECT_EQ(recordsOf('i'), (std::vector{Record{'i', kTrader, kState}}));
    EXPECT_FALSE(recordsOf('t').empty());
    EXPECT_TRUE(namedOnlyFor(kTrader));
}

TEST_F(LateAnswerRecordTest, ALateLimitOrderThatRestsNamesItsStateOnItsOrderLine)
{
    late("DISTRIBUTED_PLACE_ORDER_LIMIT", kTrader, limit(OrderDirection::BUY, 1_dec, 100_dec));

    EXPECT_EQ(records, (std::vector{Record{'o', kTrader, kState}}));
}

TEST_F(LateAnswerRecordTest, ALateLimitOrderThatCrossesNamesItsStateOnItsInstructionAndItsRestingRemainder)
{
    rest(kCounterparty, OrderDirection::SELL, 1_dec, 300_dec);

    late("DISTRIBUTED_PLACE_ORDER_LIMIT", kTrader, limit(OrderDirection::BUY, 2_dec, 301_dec));

    EXPECT_EQ(recordsOf('i'), (std::vector{Record{'i', kTrader, kState}}));
    EXPECT_EQ(recordsOf('o'), (std::vector{Record{'o', kTrader, kState}}));
    EXPECT_FALSE(recordsOf('t').empty());
    EXPECT_TRUE(namedOnlyFor(kTrader));
}

TEST_F(LateAnswerRecordTest, ALateCancelNamesItsStateOnItsCancelLine)
{
    const auto orderId = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);

    late(
        "DISTRIBUTED_CANCEL_ORDERS",
        kTrader,
        MessagePayload::create<CancelOrdersPayload>(std::vector{taosim::event::Cancellation{orderId}}, kBookId));

    EXPECT_EQ(records, (std::vector{Record{'c', kTrader, kState}}));
}

TEST_F(LateAnswerRecordTest, ALateReplaceNamesItsStateOnItsCancelAndItsPlacement)
{
    const auto orderId = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);
    auto replacement = MessagePayload::create<PlaceOrderLimitPayload>(OrderDirection::BUY, 1_dec, 101_dec, kBookId);

    late(
        "DISTRIBUTED_REPLACE_ORDER",
        kTrader,
        MessagePayload::create<ReplaceOrderPayload>(orderId, std::move(replacement)));

    EXPECT_EQ(records, (std::vector{Record{'c', kTrader, kState}, Record{'o', kTrader, kState}}));
}

TEST_F(LateAnswerRecordTest, ASelfTradeCancelALateOrderCausesNamesItsState)
{
    rest(kTrader, OrderDirection::SELL, 1_dec, 300_dec);
    rest(kCounterparty, OrderDirection::SELL, 1_dec, 301_dec);

    // Self-trade prevention cancels the trader's own resting sell (STPFlag::CO, the default).
    late("DISTRIBUTED_PLACE_ORDER_MARKET", kTrader, market(OrderDirection::BUY, 1_dec));

    EXPECT_EQ(recordsOf('c'), (std::vector{Record{'c', kTrader, kState}}));
    EXPECT_TRUE(namedOnlyFor(kTrader));
}

TEST_F(LateAnswerRecordTest, AnotherAgentsRecordsWrittenForALateInstructionNameNone)
{
    rest(kCounterparty, OrderDirection::BUY, 1_dec, 100_dec);

    // A reset the late agent sends, of the counterparty: its cancel and reset records are the counterparty's.
    late(
        "DISTRIBUTED_RESET_AGENT",
        kTrader,
        MessagePayload::create<ResetAgentsPayload>(std::vector{kCounterparty}));

    EXPECT_FALSE(recordsOf('c').empty());
    EXPECT_TRUE(namedNone());
}

TEST_F(LateAnswerRecordTest, AnInstructionThatCameOnTimeNamesNone)
{
    rest(kCounterparty, OrderDirection::SELL, 10_dec, 300_dec);

    onTime("DISTRIBUTED_PLACE_ORDER_MARKET", kTrader, market(OrderDirection::BUY, 1_dec));
    onTime("DISTRIBUTED_PLACE_ORDER_LIMIT", kTrader, limit(OrderDirection::BUY, 1_dec, 100_dec));

    EXPECT_TRUE(namedNone());
}

// Once handled, handled or refused, a late instruction leaves nothing in hand: a record written for its agent by
// any path after it, inside a handler or not, names no state.
TEST_F(LateAnswerRecordTest, NothingIsInHandOnceALateInstructionIsHandled)
{
    rest(kCounterparty, OrderDirection::SELL, 10_dec, 300_dec);
    const auto& signals = *exchange->signals().at(kBookId);

    late("DISTRIBUTED_PLACE_ORDER_MARKET", kTrader, market(OrderDirection::BUY, 1_dec));
    EXPECT_EQ(exchange->lateAnswer(), std::nullopt);
    EXPECT_EQ(signals.lateStateOf(kTrader), std::nullopt);
    // Refused for a book the exchange does not have.
    late(
        "DISTRIBUTED_PLACE_ORDER_MARKET",
        kTrader,
        MessagePayload::create<PlaceOrderMarketPayload>(OrderDirection::BUY, 1_dec, BookId{7}));

    EXPECT_EQ(exchange->lateAnswer(), std::nullopt);
    EXPECT_EQ(signals.lateStateOf(kTrader), std::nullopt);
}

TEST_F(LateAnswerRecordTest, ALateSelfResetNamesItsCancelsButNeverItsResetRecord)
{
    rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);

    late("DISTRIBUTED_RESET_AGENT", kTrader, MessagePayload::create<ResetAgentsPayload>(std::vector{kTrader}));

    EXPECT_EQ(recordsOf('c'), (std::vector{Record{'c', kTrader, kState}}));
    EXPECT_EQ(recordsOf('r'), (std::vector{Record{'r', kTrader, std::nullopt}}));
}

TEST_F(LateAnswerRecordTest, ALateCloseQueuesItsOrderWithItsStateAndThatOrderNamesIt)
{
    rest(kCounterparty, OrderDirection::SELL, 10_dec, 300_dec);
    onTime(
        "DISTRIBUTED_PLACE_ORDER_MARKET",
        kTrader,
        MessagePayload::create<PlaceOrderMarketPayload>(OrderDirection::BUY, 2_dec, 1_dec, kBookId));
    const auto ack = queuedPayload<PlaceOrderMarketResponsePayload>("RESPONSE_DISTRIBUTED_PLACE_ORDER_MARKET");
    ASSERT_NE(ack, nullptr);
    const auto loanId = ack->id;
    ASSERT_TRUE(exchange->accounts().at(kTrader).at(kBookId).getLoan(loanId).has_value());
    // A bid to price the closing sell.
    rest(kCounterparty, OrderDirection::BUY, 10_dec, 290_dec);

    late(
        "DISTRIBUTED_CLOSE_POSITIONS",
        kTrader,
        MessagePayload::create<ClosePositionsPayload>(ClosePosition{loanId}, kBookId));

    const auto all = queued();
    const auto close = ranges::find_if(all, [](const auto& msg) { return msg->type == "DISTRIBUTED_PLACE_ORDER_MARKET"; });
    ASSERT_NE(close, all.end()) << "the close placed no order";
    const auto envelope = std::dynamic_pointer_cast<DistributedAgentResponsePayload>((*close)->payload);
    ASSERT_NE(envelope, nullptr);
    EXPECT_EQ(envelope->lateState, kState);
    records.clear();

    exchange->receiveMessage(*close);

    EXPECT_EQ(recordsOf('i'), (std::vector{Record{'i', kTrader, kState}}));
    EXPECT_TRUE(namedOnlyFor(kTrader));
}

TEST_F(LateAnswerRecordTest, AnOnTimeCloseQueuesItsOrderWithNone)
{
    rest(kCounterparty, OrderDirection::SELL, 10_dec, 300_dec);
    onTime(
        "DISTRIBUTED_PLACE_ORDER_MARKET",
        kTrader,
        MessagePayload::create<PlaceOrderMarketPayload>(OrderDirection::BUY, 2_dec, 1_dec, kBookId));
    const auto ack = queuedPayload<PlaceOrderMarketResponsePayload>("RESPONSE_DISTRIBUTED_PLACE_ORDER_MARKET");
    ASSERT_NE(ack, nullptr);
    const auto loanId = ack->id;
    rest(kCounterparty, OrderDirection::BUY, 10_dec, 290_dec);

    onTime(
        "DISTRIBUTED_CLOSE_POSITIONS",
        kTrader,
        MessagePayload::create<ClosePositionsPayload>(ClosePosition{loanId}, kBookId));

    const auto all = queued();
    const auto close = ranges::find_if(all, [](const auto& msg) { return msg->type == "DISTRIBUTED_PLACE_ORDER_MARKET"; });
    ASSERT_NE(close, all.end()) << "the close placed no order";
    const auto envelope = std::dynamic_pointer_cast<DistributedAgentResponsePayload>((*close)->payload);
    ASSERT_NE(envelope, nullptr);
    EXPECT_EQ(envelope->lateState, std::nullopt);
}

//-------------------------------------------------------------------------

TEST_F(LateAnswerReplayLogTest, AReplayReadsALateInstructionBackWithItsStateAndNamesItsRecordsAsTheRunDid)
{
    rest(kCounterparty, OrderDirection::SELL, 10_dec, 300_dec);
    late("DISTRIBUTED_PLACE_ORDER_MARKET", kTrader, market(OrderDirection::BUY, 1_dec));
    onTime("DISTRIBUTED_PLACE_ORDER_MARKET", kTrader, market(OrderDirection::BUY, 1_dec));

    const auto replayed = logged();

    ASSERT_EQ(replayed.size(), 3uz);
    EXPECT_EQ(lateStateOf(replayed[0]), std::nullopt) << "the resting sell came on time";
    EXPECT_EQ(lateStateOf(replayed[1]), kState);
    EXPECT_EQ(lateStateOf(replayed[2]), std::nullopt);
    records.clear();

    exchange->receiveMessage(replayed[1]);

    EXPECT_EQ(recordsOf('i'), (std::vector{Record{'i', kTrader, kState}}));
    EXPECT_TRUE(namedOnlyFor(kTrader));
}

TEST_F(LateAnswerReplayLogTest, ALateReplaceLogsItsCancelAndItsPlacementWithItsState)
{
    const auto orderId = rest(kTrader, OrderDirection::BUY, 1_dec, 100_dec);

    late(
        "DISTRIBUTED_REPLACE_ORDER",
        kTrader,
        MessagePayload::create<ReplaceOrderPayload>(
            orderId, MessagePayload::create<PlaceOrderLimitPayload>(OrderDirection::BUY, 1_dec, 101_dec, kBookId)));

    const auto replayed = logged();

    ASSERT_EQ(replayed.size(), 3uz);
    EXPECT_EQ(lateStateOf(replayed[0]), std::nullopt) << "the replaced order came on time";
    EXPECT_EQ(replayed[1]->type, "DISTRIBUTED_CANCEL_ORDERS");
    EXPECT_EQ(lateStateOf(replayed[1]), kState);
    EXPECT_EQ(replayed[2]->type, "DISTRIBUTED_PLACE_ORDER_LIMIT");
    EXPECT_EQ(lateStateOf(replayed[2]), kState);
}

//-------------------------------------------------------------------------

TEST_F(ReplayedCloseTest, AReplayPlacesAClosesOrderOnceAndWritesTheRunsRecords)
{
    ASSERT_NO_FATAL_FAILURE(runAClose());
    const auto run = records;
    const auto log = logged();
    ASSERT_EQ(log.size(), 5uz);
    ASSERT_EQ(log.back()->type, "DISTRIBUTED_PLACE_ORDER_MARKET") << "the run did not log the close's order";

    EXPECT_EQ(replay(log), run);
}

TEST_F(ReplayedCloseTest, WithItsSenderReplacedAReplayedClosePlacesItsOwnOrder)
{
    ASSERT_NO_FATAL_FAILURE(runAClose());
    const auto run = records;
    const auto log = logged();
    ASSERT_EQ(log.size(), 5uz);

    // A replaced sender sends live, so its instructions come again, and the close's order only from the close.
    EXPECT_EQ(replay(std::span{log}.first(log.size() - 1), {"DISTRIBUTED_PROXY_AGENT"}), run);
}

//-------------------------------------------------------------------------
