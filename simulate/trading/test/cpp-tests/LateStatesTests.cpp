// SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
// SPDX-License-Identifier: MIT
//
// The validator's late answers as the engine reads them from a reply batch: the "late" member
// beside the responses, {agent id: the timestamp of the state that agent's answer was computed on}. Each instruction
// from a late agent is named with its state, for the records the exchange writes while it handles it, except an order
// the validator adds for the UI or the API ("external": true). The member is read without ever throwing, and nothing
// in an instruction itself can name a state.

#include <taosim/message/ExchangeAgentMessagePayloads.hpp>
#include <taosim/message/Message.hpp>
#include <taosim/message/MultiBookMessagePayloads.hpp>
#include <taosim/message/PayloadFactory.hpp>
#include <taosim/simulation/util.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <msgpack.hpp>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

//-------------------------------------------------------------------------

using taosim::simulation::LateStates;
using taosim::simulation::readLateStates;
using taosim::simulation::tagLateAnswer;

using namespace taosim::literals;

using testing::IsEmpty;

//-------------------------------------------------------------------------

namespace
{

constexpr BookId kBookId{};
constexpr AgentId kLate{4};
constexpr AgentId kOnTime{9};
// The validator's own pin (tests/test_a_batch_names_the_state_each_late_answer_answered.py).
constexpr Timestamp kState{29'000'000'000};

using Packer = msgpack::packer<msgpack::sbuffer>;

// A reply batch with an empty responses list and, when given, the packer's own "late" member.
template<typename Pack>
[[nodiscard]] msgpack::object_handle batch(Pack&& packLate)
{
    msgpack::sbuffer buf;
    Packer pk{buf};
    pk.pack_map(2);
    pk.pack(std::string{"responses"});
    pk.pack_array(0);
    pk.pack(std::string{"late"});
    packLate(pk);
    return msgpack::unpack(buf.data(), buf.size());
}

[[nodiscard]] msgpack::object_handle batchWithoutLate()
{
    msgpack::sbuffer buf;
    Packer pk{buf};
    pk.pack_map(1);
    pk.pack(std::string{"responses"});
    pk.pack_array(0);
    return msgpack::unpack(buf.data(), buf.size());
}

// A validator instruction as both run modes wrap it: the agent's payload in its envelope.
[[nodiscard]] Message::Ptr instruction(std::string type, AgentId agentId, MessagePayload::Ptr payload)
{
    return Message::create(
        Timestamp{}, Timestamp{}, std::string{"DISTRIBUTED_PROXY_AGENT"}, std::string{"EXCHANGE"},
        "DISTRIBUTED_" + type, MessagePayload::create<DistributedAgentResponsePayload>(agentId, std::move(payload)));
}

[[nodiscard]] MessagePayload::Ptr market()
{
    return MessagePayload::create<PlaceOrderMarketPayload>(OrderDirection::BUY, 1_dec, kBookId);
}

[[nodiscard]] MessagePayload::Ptr limit()
{
    return MessagePayload::create<PlaceOrderLimitPayload>(OrderDirection::BUY, 1_dec, 100_dec, kBookId);
}

[[nodiscard]] MessagePayload::Ptr cancel()
{
    return MessagePayload::create<CancelOrdersPayload>(std::vector{taosim::event::Cancellation{OrderID{3}}}, kBookId);
}

[[nodiscard]] std::optional<Timestamp> lateStateOf(const Message::Ptr& msg)
{
    const auto envelope = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
    return envelope != nullptr ? envelope->lateState : std::nullopt;
}

// An instruction's item in the batch, marked "external" when given; the tag reads nothing else from it.
[[nodiscard]] msgpack::object_handle item(std::optional<bool> external = std::nullopt)
{
    msgpack::sbuffer buf;
    Packer pk{buf};
    pk.pack_map(external ? 1 : 0);
    if (external) {
        pk.pack(std::string{"external"});
        pk.pack(*external);
    }
    return msgpack::unpack(buf.data(), buf.size());
}

}  // namespace

//-------------------------------------------------------------------------

TEST(LateStatesTest, EachLateAgentMapsToTheStateItsAnswerWasComputedOn)
{
    const auto oh = batch([](Packer& pk) {
        pk.pack_map(2);
        pk.pack(kLate);
        pk.pack(kState);
        pk.pack(kOnTime);
        pk.pack(Timestamp{28'000'000'000});
    });

    EXPECT_EQ(readLateStates(oh.get()), (LateStates{{kLate, kState}, {kOnTime, Timestamp{28'000'000'000}}}));
}

TEST(LateStatesTest, ABatchWithoutTheMemberHasNone)
{
    EXPECT_THAT(readLateStates(batchWithoutLate().get()), IsEmpty());

    msgpack::sbuffer buf;
    Packer{buf}.pack_array(0);
    EXPECT_THAT(readLateStates(msgpack::unpack(buf.data(), buf.size()).get()), IsEmpty());
}

TEST(LateStatesTest, AMemberThatIsNotAMapReadsAsNone)
{
    EXPECT_THAT(readLateStates(batch([](Packer& pk) { pk.pack_array(1); pk.pack(kLate); }).get()), IsEmpty());
    EXPECT_THAT(readLateStates(batch([](Packer& pk) { pk.pack(kState); }).get()), IsEmpty());
    EXPECT_THAT(readLateStates(batch([](Packer& pk) { pk.pack(std::string{"4"}); }).get()), IsEmpty());
    EXPECT_THAT(readLateStates(batch([](Packer& pk) { pk.pack_nil(); }).get()), IsEmpty());
}

TEST(LateStatesTest, AnEntryItCannotReadIsSkippedAndNothingThrows)
{
    constexpr auto kInt32Max = std::numeric_limits<int32_t>::max();
    constexpr auto kTimestampMax = std::numeric_limits<Timestamp>::max();
    msgpack::sbuffer buf;
    Packer pk{buf};
    pk.pack_map(3);
    // A key the engine does not read, of another type, ahead of the member.
    pk.pack(7);
    pk.pack(1);
    pk.pack(std::string{"responses"});
    pk.pack_array(0);
    pk.pack(std::string{"late"});
    pk.pack_map(14);
    pk.pack(kLate);
    pk.pack(kState);
    // Agent ids that are not a non-negative int32.
    pk.pack(-1);
    pk.pack(kState);
    pk.pack(int64_t{1} << 31);
    pk.pack(kState);
    pk.pack(std::numeric_limits<uint64_t>::max());
    pk.pack(kState);
    pk.pack(std::string{"5"});
    pk.pack(kState);
    pk.pack(1.5);
    pk.pack(kState);
    pk.pack_nil();
    pk.pack(kState);
    // States that are not a non-negative integer.
    pk.pack(AgentId{6});
    pk.pack(-5);
    pk.pack(AgentId{7});
    pk.pack(1.5);
    pk.pack(AgentId{8});
    pk.pack(std::string{"29"});
    pk.pack(AgentId{10});
    pk.pack_nil();
    pk.pack(AgentId{12});
    pk.pack_array(1);
    pk.pack(1);
    // The edges that are read.
    pk.pack(kInt32Max);
    pk.pack(1);
    pk.pack(AgentId{11});
    pk.pack(kTimestampMax);
    const auto oh = msgpack::unpack(buf.data(), buf.size());

    LateStates states;
    ASSERT_NO_THROW(states = readLateStates(oh.get()));
    EXPECT_EQ(states, (LateStates{{kLate, kState}, {AgentId{11}, kTimestampMax}, {kInt32Max, Timestamp{1}}}));
}

TEST(LateStatesTest, TheLastOfARepeatedEntryOrMemberIsTaken)
{
    const auto repeatedEntry = batch([](Packer& pk) {
        pk.pack_map(2);
        pk.pack(kLate);
        pk.pack(1);
        pk.pack(kLate);
        pk.pack(2);
    });
    EXPECT_EQ(readLateStates(repeatedEntry.get()), (LateStates{{kLate, Timestamp{2}}}));

    msgpack::sbuffer buf;
    Packer pk{buf};
    pk.pack_map(2);
    pk.pack(std::string{"late"});
    pk.pack_map(1);
    pk.pack(kLate);
    pk.pack(1);
    pk.pack(std::string{"late"});
    pk.pack_map(1);
    pk.pack(kOnTime);
    pk.pack(2);
    EXPECT_EQ(readLateStates(msgpack::unpack(buf.data(), buf.size()).get()), (LateStates{{kOnTime, Timestamp{2}}}));
}

//-------------------------------------------------------------------------

TEST(LateStatesTest, EveryInstructionFromALateAgentIsNamedAndNoOther)
{
    const std::vector instructions{
        instruction("PLACE_ORDER_MARKET", kLate, market()),
        instruction("PLACE_ORDER_LIMIT", kLate, limit()),
        instruction("CANCEL_ORDERS", kLate, cancel()),
        instruction("PLACE_ORDER_MARKET", kOnTime, market()),
        Message::create(
            Timestamp{}, Timestamp{}, std::string{"DISTRIBUTED_PROXY_AGENT"}, std::string{"EXCHANGE"},
            std::string{"PLACE_ORDER_MARKET"}, market())};

    const auto unmarked = item();
    for (const auto& msg : instructions) {
        tagLateAnswer(unmarked.get(), msg, LateStates{{kLate, kState}});
    }

    EXPECT_EQ(lateStateOf(instructions[0]), kState);
    EXPECT_EQ(lateStateOf(instructions[1]), kState);
    EXPECT_EQ(lateStateOf(instructions[2]), kState);
    EXPECT_EQ(lateStateOf(instructions[3]), std::nullopt) << "an agent the batch does not name was named";
    // A message without an agent's envelope has no state to name; it is passed over.
    EXPECT_EQ(lateStateOf(instructions[4]), std::nullopt);
}

TEST(LateStatesTest, ABatchWithoutLateAnswersNamesNothing)
{
    const std::vector instructions{instruction("PLACE_ORDER_MARKET", kLate, market())};

    tagLateAnswer(item().get(), instructions[0], {});

    EXPECT_EQ(lateStateOf(instructions[0]), std::nullopt);
}

TEST(LateStatesTest, AnOrderTheValidatorAddsUnderALateAgentsIdIsNotNamed)
{
    const LateStates late{{kLate, kState}};
    const auto added = instruction("PLACE_ORDER_MARKET", kLate, market());
    const auto answered = instruction("PLACE_ORDER_MARKET", kLate, market());

    tagLateAnswer(item(true).get(), added, late);
    tagLateAnswer(item(false).get(), answered, late);

    EXPECT_EQ(lateStateOf(added), std::nullopt) << "an order the validator added for the UI or the API was named";
    EXPECT_EQ(lateStateOf(answered), kState);
}

// The state rides on the message, never in its payload (LateAnswerCheckpointTests): an agent's envelope read from its
// packed form, carrying the member and the engine's name for it, names none. (An instruction carrying either in a
// batch is read the same way in both run modes: PublishedStateTests' stand-in sends one.)
TEST(LateStatesTest, AnEnvelopeReadFromItsPackedFormNamesNoState)
{
    msgpack::sbuffer marketBuf;
    Packer market{marketBuf};
    market.pack_map(3);
    market.pack(std::string{"direction"});
    market.pack(0u);
    market.pack(std::string{"volume"});
    market.pack(1.0);
    market.pack(std::string{"bookId"});
    market.pack(kBookId);
    const auto marketObj = msgpack::unpack(marketBuf.data(), marketBuf.size());
    msgpack::sbuffer envelopeBuf;
    Packer envelope{envelopeBuf};
    envelope.pack_map(4);
    envelope.pack(std::string{"agentId"});
    envelope.pack(kOnTime);
    envelope.pack(std::string{"payload"});
    envelope.pack(marketObj.get());
    envelope.pack(std::string{"late"});
    envelope.pack(kState);
    envelope.pack(std::string{"lateState"});
    envelope.pack(kState);
    const auto envelopeObj = msgpack::unpack(envelopeBuf.data(), envelopeBuf.size());

    const auto read = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(
        PayloadFactory::createFromMessagePack(envelopeObj.get(), "DISTRIBUTED_PLACE_ORDER_MARKET"));

    ASSERT_NE(read, nullptr);
    EXPECT_EQ(read->agentId, kOnTime);
    EXPECT_EQ(read->lateState, std::nullopt);
}

//-------------------------------------------------------------------------
