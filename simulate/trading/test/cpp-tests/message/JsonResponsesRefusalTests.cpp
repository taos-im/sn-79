/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */

// The exchange's own instruction types are refused from the network on the JSON publish path too. Only the msgpack
// path refused them, and the publish format is a configuration attribute that defaults to JSON.

#include <taosim/simulation/JsonResponses.hpp>

#include <gtest/gtest.h>
#include <rapidjson/document.h>

namespace
{

void addResponse(rapidjson::Document& doc, const char* type)
{
    auto& allocator = doc.GetAllocator();
    rapidjson::Value response{rapidjson::kObjectType};
    response.AddMember("agentId", 1, allocator);
    response.AddMember("delay", 0, allocator);
    response.AddMember("type", rapidjson::Value{type, allocator}, allocator);
    response.AddMember("payload", rapidjson::Value{rapidjson::kObjectType}, allocator);
    doc.PushBack(response, allocator);
}

}  // namespace

TEST(JsonResponsesRefusal, AnExchangeOwnTypeIsRefusedAndTheRestAreTaken)
{
    rapidjson::Document responses{rapidjson::kArrayType};
    addResponse(responses, "EXPIRE_ORDERS");
    addResponse(responses, "WAKEUP_ALGOTRADER");
    addResponse(responses, "PLACE_ORDER_MARKET_MC");

    const auto messages = taosim::simulation::messagesFromJsonResponses(responses, Timestamp{5}, "VALIDATOR");

    ASSERT_EQ(messages.size(), 1u) << "an instruction type that is the exchange's own was taken from the network";
    EXPECT_EQ(messages.front()->type, "DISTRIBUTED_WAKEUP_ALGOTRADER");
}
