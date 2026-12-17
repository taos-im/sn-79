/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <taosim/message/Message.hpp>
#include <taosim/message/ExchangeOriginated.hpp>

#include <fmt/core.h>
#include <rapidjson/document.h>

#include <exception>
#include <string>
#include <vector>

//-------------------------------------------------------------------------

namespace taosim::simulation
{

// The validator's responses sent as JSON, as messages, refused from the network by the msgpack path's rule: an
// instruction type that is the exchange's own is dropped, the response alone, with a line saying why.
[[nodiscard]] inline std::vector<Message::Ptr> messagesFromJsonResponses(
    const rapidjson::Value& responses, Timestamp now, const std::string& source)
{
    std::vector<Message::Ptr> out;
    for (const auto& response : responses.GetArray()) {
        try {
            taosim::message::refuseExchangeOriginated(response["type"].GetString());
        } catch (const std::exception& e) {
            fmt::println("[WARN] validator response refused: {}", e.what());
            continue;
        }
        out.push_back(Message::fromJsonResponse(response, now, source));
    }
    return out;
}

}  // namespace taosim::simulation

//-------------------------------------------------------------------------
