/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
// A LATE ANSWER'S INSTRUCTION IN FLIGHT AT A CHECKPOINT KEEPS THE STATE IT NAMES. A checkpoint holds
// the latest batch's instructions in the queue, so a resumed run handles them as the unbroken run does and names the
// same state on their records. The state packs as a seventh pair of the message, written only when set: every other
// message packs its six pairs as before, and a binary without it reads the pair past as an unknown key.

#include <taosim/message/Message.hpp>
#include <taosim/message/MultiBookMessagePayloads.hpp>
#include <taosim/message/serialization/Message.hpp>
#include <taosim/serialization/msgpack/common.hpp>

#include <gtest/gtest.h>
#include <msgpack.hpp>

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

//-------------------------------------------------------------------------

using namespace taosim::literals;

//-------------------------------------------------------------------------

namespace
{

constexpr BookId kBookId{};
constexpr AgentId kAgentId{4};
constexpr Timestamp kState{29'000'000'000};

[[nodiscard]] Message::Ptr instruction(std::string type, MessagePayload::Ptr payload, std::optional<Timestamp> state)
{
    auto envelope = MessagePayload::create<DistributedAgentResponsePayload>(kAgentId, std::move(payload));
    envelope->lateState = state;
    return Message::create(
        Timestamp{1'000'000'000}, Timestamp{1'600'000'000}, std::string{"DISTRIBUTED_PROXY_AGENT"},
        std::string{"EXCHANGE"}, std::move(type), std::move(envelope));
}

[[nodiscard]] std::string pack(const Message& msg)
{
    taosim::serialization::BinaryStream stream;
    msgpack::packer<taosim::serialization::BinaryStream> packer{stream};
    packer.pack(msg);
    return {stream.data(), stream.size()};
}

// Packs a whole message as a checkpoint writes it into the queue, and reads it back as a restore does.
[[nodiscard]] Message restore(const Message& msg)
{
    const auto bytes = pack(msg);
    return msgpack::unpack(bytes.data(), bytes.size()).get().as<Message>();
}

[[nodiscard]] std::optional<Timestamp> lateStateOf(const Message& msg)
{
    const auto envelope = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg.payload);
    return envelope != nullptr ? envelope->lateState : std::nullopt;
}

[[nodiscard]] std::vector<std::string> keysOf(const std::string& bytes)
{
    const auto oh = msgpack::unpack(bytes.data(), bytes.size());
    std::vector<std::string> keys;
    for (const auto& [k, v] : oh.get().via.map) keys.push_back(k.as<std::string>());
    return keys;
}

}  // namespace

//-------------------------------------------------------------------------

TEST(LateAnswerCheckpoint, AnInFlightLateInstructionKeepsItsStateAcrossARestore)
{
    const std::vector instructions{
        instruction(
            "DISTRIBUTED_PLACE_ORDER_MARKET",
            MessagePayload::create<PlaceOrderMarketPayload>(OrderDirection::BUY, 1_dec, kBookId), kState),
        instruction(
            "DISTRIBUTED_PLACE_ORDER_LIMIT",
            MessagePayload::create<PlaceOrderLimitPayload>(OrderDirection::SELL, 1_dec, 300_dec, kBookId), kState),
        instruction(
            "DISTRIBUTED_CANCEL_ORDERS",
            MessagePayload::create<CancelOrdersPayload>(
                std::vector{taosim::event::Cancellation{OrderID{3}}}, kBookId),
            kState)};

    for (const auto& msg : instructions) {
        const auto restored = restore(*msg);

        EXPECT_EQ(lateStateOf(restored), kState) << msg->type;
        EXPECT_EQ(restored.type, msg->type);
        EXPECT_EQ(restored.arrival, msg->arrival);
    }
}

TEST(LateAnswerCheckpoint, AnOnTimeInstructionRestoresWithNone)
{
    const auto msg = instruction(
        "DISTRIBUTED_PLACE_ORDER_MARKET",
        MessagePayload::create<PlaceOrderMarketPayload>(OrderDirection::BUY, 1_dec, kBookId), std::nullopt);

    EXPECT_EQ(lateStateOf(restore(*msg)), std::nullopt);
}

TEST(LateAnswerCheckpoint, OnlyALateInstructionPacksTheSeventhPair)
{
    const auto payload = MessagePayload::create<PlaceOrderMarketPayload>(OrderDirection::BUY, 1_dec, kBookId);
    const std::vector<std::string> six{"occurrence", "arrival", "source", "target", "type", "payload"};
    auto seven = six;
    seven.push_back("late");

    const auto onTime = pack(*instruction("DISTRIBUTED_PLACE_ORDER_MARKET", payload, std::nullopt));
    const auto late = pack(*instruction("DISTRIBUTED_PLACE_ORDER_MARKET", payload, kState));

    EXPECT_EQ(keysOf(onTime), six);
    EXPECT_EQ(keysOf(late), seven);
    // The six pairs are the on-time message's, byte for byte: the state is all a late instruction adds.
    EXPECT_EQ(late.substr(1, onTime.size() - 1), onTime.substr(1));
}

//-------------------------------------------------------------------------
