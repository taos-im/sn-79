/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#include <taosim/message/PayloadFactory.hpp>

#include <taosim/accounting/Balance.hpp>
#include "Cancellation.hpp"
#include "ClosePosition.hpp"
#include <taosim/message/MultiBookMessagePayloads.hpp>
#include "Order.hpp"
#include <taosim/serialization/msgpack/utils.hpp>

#include <fmt/core.h>

#include <vector>

//-------------------------------------------------------------------------

MessagePayload::Ptr PayloadFactory::createFromJsonMessage(const rapidjson::Value& json)
{
    static constexpr auto ctx = std::source_location::current().function_name();

    const auto& payloadJson = json["payload"];
    std::string_view type = json["type"].GetString();

    if (type == "PLACE_ORDER_MARKET") {
        return PlaceOrderMarketPayload::fromJson(payloadJson);
    }
    else if (type == "RESPONSE_PLACE_ORDER_MARKET") {
        return PlaceOrderMarketResponsePayload::fromJson(payloadJson);
    }
    else if (type == "ERROR_RESPONSE_PLACE_ORDER_MARKET") {
        return PlaceOrderMarketErrorResponsePayload::fromJson(payloadJson);
    }
    else if (type == "PLACE_ORDER_LIMIT") {
        return PlaceOrderLimitPayload::fromJson(payloadJson);
    }
    else if (type == "RESPONSE_PLACE_ORDER_LIMIT") {
        return PlaceOrderLimitResponsePayload::fromJson(payloadJson);
    }
    else if (type == "ERROR_RESPONSE_PLACE_ORDER_LIMIT") {
        return PlaceOrderLimitErrorResponsePayload::fromJson(payloadJson);
    }
    else if (type == "REPLACE_ORDER") {
        return ReplaceOrderPayload::fromJson(payloadJson);
    }
    else if (type == "ERROR_RESPONSE_REPLACE_ORDER") {
        return ReplaceOrderErrorResponsePayload::fromJson(payloadJson);
    }
    else if (type == "RETRIEVE_ORDERS") {
        return RetrieveOrdersPayload::fromJson(payloadJson);
    }
    else if (type == "CANCEL_ORDERS" || type == "EXPIRE_ORDERS") {
        return CancelOrdersPayload::fromJson(payloadJson);
    }
    else if (type == "CLOSE_POSITIONS") {
        return ClosePositionsPayload::fromJson(payloadJson);
    }
    else if (type == "RESPONSE_CANCEL_ORDERS") {
        return CancelOrdersResponsePayload::fromJson(payloadJson);
    }
    else if (type == "ERROR_RESPONSE_CANCEL_ORDERS") {
        return CancelOrdersErrorResponsePayload::fromJson(payloadJson);
    }
    else if (type == "RETRIEVE_L1") {
        return RetrieveL1Payload::fromJson(payloadJson);
    }
    else if (type == "WAKEUP"
        || type == "WAKEUP_ALGOTRADER_BOOK"
        || type == "WAKEUP_ALGOTRADER_EXECUTE"
        || type == "WAKEUP_HFT_FILL") {
        return WakeupPayload::fromJson(payloadJson);
    }
    else if (type == "WAKEUP_ALGOTRADER") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (type == "RESPONSE_RETRIEVE_L1") {
        return RetrieveL1ResponsePayload::fromJson(payloadJson);
    }
    else if (type == "RETRIEVE_L1_EXT") {
        return RetrieveL1ExtPayload::fromJson(payloadJson);
    }
    else if (type == "RESPONSE_RETRIEVE_L1_EXT") {
        return RetrieveL1ExtResponsePayload::fromJson(payloadJson);
    }
    else if (type == "RETRIEVE_BOOK") {
        return RetrieveL2Payload::fromJson(payloadJson);
    }
    else if (type == "SUBSCRIBE_EVENT_ORDER_MARKET") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (type == "SUBSCRIBE_EVENT_ORDER_LIMIT") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (type == "SUBSCRIBE_EVENT_TRADE") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (type == "SUBSCRIBE_EVENT_ORDER_TRADE") {
        return SubscribeEventTradeByOrderPayload::fromJson(payloadJson);
    }
    else if (type == "SUBSCRIBE_EVENT_TRADE_OWN") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (type == "RESET_AGENT") {
        return ResetAgentsPayload::fromJson(payloadJson);
    }
    else if (type == "RESPONSE_RESET_AGENT") {
        return ResetAgentsResponsePayload::fromJson(payloadJson);
    }
    else if (type == "ERROR_RESPONSE_RESET_AGENT") {
        return ResetAgentsErrorResponsePayload::fromJson(payloadJson);
    }
    // A trader's retirement from the venue names the trader by the instruction's agent id and carries nothing else.
    else if (type == "RETIRE_TRADER") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (type == "EVENT_SIMULATION_START" || type == "EVENT_SIMULATION_END") {
        return MessagePayload::create<EmptyPayload>();
    }

    throw std::runtime_error{fmt::format("{}: Unrecognized message type '{}'", ctx, type)};
}

//-------------------------------------------------------------------------

MessagePayload::Ptr PayloadFactory::createFromMessagePack(
    const msgpack::object& o, std::string_view type, UnknownType unknownType)
{
    using namespace std::literals::string_view_literals;

    static constexpr auto ctx = std::source_location::current().function_name();

    // A distributed message carries an agent's payload under its own name: DISTRIBUTED_<X> holds the agent's <X>,
    // and the exchange's reply RESPONSE_DISTRIBUTED_<X> (ERROR_RESPONSE_DISTRIBUTED_<X>) holds RESPONSE_<X>
    // (ERROR_RESPONSE_<X>). A reply in flight at a checkpoint is restored with its payload, so the agent's notice
    // survives the resume.
    auto distributed = [&](std::string_view innerType) {
        try {
            return MessagePayload::create<DistributedAgentResponsePayload>(
                *taosim::serialization::msgpackFindMap<AgentId>(o, "agentId"),
                createFromMessagePack(
                    *taosim::serialization::msgpackFindMapObj(o, "payload"), innerType, unknownType));
        }
        catch (const std::exception& e) {
            throw std::runtime_error{fmt::format(
                "{}: Error creating payload of type '{}': {}", ctx, type, e.what()
            )};
        }
    };
    if (auto prefix = "DISTRIBUTED_"sv; type.starts_with(prefix)) {
        return distributed(type.substr(prefix.size()));
    }
    for (auto [prefix, inner] : {
        std::pair{"RESPONSE_DISTRIBUTED_"sv, "RESPONSE_"sv},
        std::pair{"ERROR_RESPONSE_DISTRIBUTED_"sv, "ERROR_RESPONSE_"sv}}) {
        if (type.starts_with(prefix)) {
            return distributed(std::string{inner}.append(type.substr(prefix.size())));
        }
    }

    auto makePayload = [&]<std::derived_from<MessagePayload> T> {
        try {
            auto pld = std::make_shared<T>();
            o.convert(*pld);
            return pld;
        }
        catch (const std::exception& e) {
            throw std::runtime_error{fmt::format(
                "{}: Error creating payload of type '{}': {}", ctx, type, e.what())};
        }
    };

    // A margin call is the market order that closes the called loan.
    if (type == "PLACE_ORDER_MARKET" || type == "PLACE_ORDER_MARKET_MC") {
        return makePayload.operator()<PlaceOrderMarketPayload>();
    }
    else if (type == "RESPONSE_PLACE_ORDER_MARKET") {
        return makePayload.operator()<PlaceOrderMarketResponsePayload>();
    }
    else if (type == "ERROR_RESPONSE_PLACE_ORDER_MARKET") {
        return makePayload.operator()<PlaceOrderMarketErrorResponsePayload>();
    }
    else if (type == "PLACE_ORDER_LIMIT") {
        return makePayload.operator()<PlaceOrderLimitPayload>();
    }
    else if (type == "RESPONSE_PLACE_ORDER_LIMIT") {
        return makePayload.operator()<PlaceOrderLimitResponsePayload>();
    }
    else if (type == "ERROR_RESPONSE_PLACE_ORDER_LIMIT") {
        return makePayload.operator()<PlaceOrderLimitErrorResponsePayload>();
    }
    else if (type == "REPLACE_ORDER") {
        return makePayload.operator()<ReplaceOrderPayload>();
    }
    else if (type == "ERROR_RESPONSE_REPLACE_ORDER") {
        return makePayload.operator()<ReplaceOrderErrorResponsePayload>();
    }
    else if (type == "RETRIEVE_ORDERS") {
        return makePayload.operator()<RetrieveOrdersPayload>();
    }
    else if (type == "CANCEL_ORDERS" || type == "EXPIRE_ORDERS") {
        return makePayload.operator()<CancelOrdersPayload>();
    }
    else if (type == "CLOSE_POSITIONS") {
        return makePayload.operator()<ClosePositionsPayload>();
    }
    else if (type == "RESPONSE_CANCEL_ORDERS") {
        return makePayload.operator()<CancelOrdersResponsePayload>();
    }
    else if (type == "ERROR_RESPONSE_CANCEL_ORDERS") {
        return makePayload.operator()<CancelOrdersErrorResponsePayload>();
    }
    else if (type == "RESPONSE_RETRIEVE_ORDERS") {
        return makePayload.operator()<RetrieveOrdersResponsePayload>();
    }
    else if (type == "RESPONSE_CLOSE_POSITIONS") {
        return makePayload.operator()<ClosePositionsResponsePayload>();
    }
    else if (type == "ERROR_RESPONSE_CLOSE_POSITIONS") {
        return makePayload.operator()<ClosePositionsErrorResponsePayload>();
    }
    else if (type == "EVENT_ORDER_MARKET") {
        return makePayload.operator()<EventOrderMarketPayload>();
    }
    else if (type == "EVENT_ORDER_LIMIT") {
        return makePayload.operator()<EventOrderLimitPayload>();
    }
    // A trade goes to a local subscriber as itself and to the distributed proxy inside the agent's envelope,
    // under the same type; the envelope is the map with exactly an agentId and a payload.
    else if (type == "EVENT_TRADE") {
        const bool enveloped = o.type == msgpack::type::MAP && o.via.map.size == 2
            && taosim::serialization::msgpackFindMapObj(o, "agentId").has_value()
            && taosim::serialization::msgpackFindMapObj(o, "payload").has_value();
        if (enveloped) {
            return distributed(type);
        }
        return makePayload.operator()<EventTradePayload>();
    }
    else if (type == "RETRIEVE_L1") {
        return makePayload.operator()<RetrieveL1Payload>();
    }
    else if (type == "WAKEUP"
        || type == "WAKEUP_ALGOTRADER_BOOK"
        || type == "WAKEUP_ALGOTRADER_EXECUTE"
        || type == "WAKEUP_HFT_FILL") {
        // A NIL HERE IS AN OLD CHECKPOINT, NOT A CORRUPT ONE, AND MUST STILL LOAD.
        //
        // packMessagePayload had no WakeupPayload branch, so every checkpoint written before that
        // was fixed stored its WAKEUPs as nil. Casting nil to WakeupPayload throws std::bad_cast and
        // the engine crash-loops on its own checkpoint. The writer is fixed, but the checkpoints
        // already on disk are not, and a validator resumes `-c latest` -- so refusing them turns the
        // first restart after this ships into exactly the outage the fix was meant to remove.
        //
        // Book 0 is the honest default: the book id was never written, so it cannot be recovered,
        // and every wakeup handler reads bookId to pick a book. A wakeup that fires against book 0
        // once, on the first restore after an upgrade, is a far smaller thing than an engine that
        // cannot start. New checkpoints carry the real id.
        if (o.is_nil()) {
            return MessagePayload::create<WakeupPayload>(BookId{});
        }
        return makePayload.operator()<WakeupPayload>();
    }
    // Carries no payload; without a branch here a checkpoint holding one in the queue
    // cannot be restored, since an unrecognized type throws.
    else if (type == "WAKEUP_ALGOTRADER") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (type == "RESPONSE_RETRIEVE_L1") {
        return makePayload.operator()<RetrieveL1ResponsePayload>();
    }
    else if (type == "RETRIEVE_L1_EXT") {
        return makePayload.operator()<RetrieveL1ExtPayload>();
    }
    else if (type == "RESPONSE_RETRIEVE_L1_EXT") {
        return makePayload.operator()<RetrieveL1ExtResponsePayload>();
    }
    else if (type == "RETRIEVE_L2") {
        return makePayload.operator()<RetrieveL2Payload>();
    }
    else if (type == "RESPONSE_RETRIEVE_L2") {
        return makePayload.operator()<RetrieveL2ResponsePayload>();
    }
    else if (type == "RETRIEVE_BOOK") {
        return makePayload.operator()<RetrieveL2Payload>();
    }
    else if (type == "SUBSCRIBE_EVENT_ORDER_MARKET") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (type == "SUBSCRIBE_EVENT_ORDER_LIMIT") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (type == "SUBSCRIBE_EVENT_TRADE") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (type == "SUBSCRIBE_EVENT_ORDER_TRADE") {
        return makePayload.operator()<SubscribeEventTradeByOrderPayload>();
    }
    else if (type == "SUBSCRIBE_EVENT_TRADE_OWN") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (type == "RESET_AGENT") {
        return makePayload.operator()<ResetAgentsPayload>();
    }
    else if (type == "RESPONSE_RESET_AGENT") {
        return makePayload.operator()<ResetAgentsResponsePayload>();
    }
    else if (type == "ERROR_RESPONSE_RESET_AGENT") {
        return makePayload.operator()<ResetAgentsErrorResponsePayload>();
    }
    else if (type == "RETIRE_TRADER") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (type == "EVENT_SIMULATION_START" || type == "EVENT_SIMULATION_END") {
        return MessagePayload::create<EmptyPayload>();
    }
    else if (unknownType == UnknownType::EMPTY_PAYLOAD) {
        return MessagePayload::create<EmptyPayload>();
    }

    throw std::runtime_error{fmt::format("{}: Unrecognized message type '{}'", ctx, type)};
}

//-------------------------------------------------------------------------