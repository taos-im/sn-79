/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <taosim/serialization/msgpack/common.hpp>
#include <taosim/message/ExchangeAgentMessagePayloads.hpp>
#include <taosim/message/MessagePayload.hpp>

//-------------------------------------------------------------------------

struct BookStateMessagePayload : public MessagePayload 
{
    using Ptr = std::shared_ptr<BookStateMessagePayload>;

    std::string bookStateJsonStr;

    BookStateMessagePayload(const rapidjson::Value& bookState)
        : bookStateJsonStr{taosim::json::json2str(bookState)}
    {}

    virtual void jsonSerialize(
        rapidjson::Document& json, const std::string& key = {}) const override;

    [[nodiscard]] static Ptr fromJson(const rapidjson::Value& json);
};

//-------------------------------------------------------------------------

struct DistributedAgentResponsePayload : public MessagePayload
{
    using Ptr = std::shared_ptr<DistributedAgentResponsePayload>;

    AgentId agentId;
    MessagePayload::Ptr payload;
    // The state the agent's late validator answer was computed on (the batch's "late"), when this instruction came
    // in one: named on the records written for the agent while the exchange handles it. Set by the engine from the
    // batch, never read from a message, and kept with the message in flight by a checkpoint.
    std::optional<Timestamp> lateState;

    DistributedAgentResponsePayload() noexcept = default;

    DistributedAgentResponsePayload(AgentId agentId, MessagePayload::Ptr payload)
        : agentId{agentId}, payload{payload}
    {}

    virtual void jsonSerialize(
        rapidjson::Document& json, const std::string& key = {}) const override;

    [[nodiscard]] static Ptr fromJson(const rapidjson::Value& json);
};

//-------------------------------------------------------------------------
