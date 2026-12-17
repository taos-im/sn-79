/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <taosim/message/ExchangeAgentMessagePayloads.hpp>
#include <taosim/message/Message.hpp>
#include <taosim/message/MessagePayload.hpp>
#include <taosim/message/PayloadFactory.hpp>
#include <taosim/message/serialization/DistributedAgentResponsePayload.hpp>
#include <taosim/message/serialization/helpers.hpp>
#include <taosim/serialization/msgpack/common.hpp>
#include <taosim/serialization/msgpack/utils.hpp>

#include <optional>

//-------------------------------------------------------------------------

namespace msgpack
{

MSGPACK_API_VERSION_NAMESPACE(MSGPACK_DEFAULT_API_NS)
{

namespace adaptor
{

template<>
struct convert<Message>
{
    const msgpack::object& operator()(const msgpack::object& o, Message& v)
    {
        if (o.type != msgpack::type::MAP) {
            throw taosim::serialization::MsgPackError{};
        }

        const auto type = taosim::serialization::msgpackFindMap<std::string_view>(o, "type");
        if (!type) {
            throw taosim::serialization::MsgPackError{};
        }
        v.type = *type;

        std::optional<Timestamp> late;
        for (const auto& [k, val] : o.via.map) {
            auto key = k.as<std::string_view>();

            if (key == "occurrence") {
                v.occurrence = val.as<Timestamp>();
            }
            else if (key == "arrival") {
                v.arrival = val.as<Timestamp>();
            }
            else if (key == "source") {
                v.source = val.as<std::string>();
            }
            else if (key == "target") {
                v.targets = val.as<std::vector<std::string>>();
            }
            else if (key == "payload") {
                v.payload = PayloadFactory::createFromMessagePack(
                    val, *type, PayloadFactory::UnknownType::EMPTY_PAYLOAD);
            }
            else if (key == "late") {
                late = val.as<Timestamp>();
            }
        }
        // After the loop, so the instruction is read whatever the order of the pairs.
        if (const auto envelope = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(v.payload)) {
            envelope->lateState = late;
        }

        return o;
    }
};

template<>
struct pack<Message>
{
    template<typename Stream>
    msgpack::packer<Stream>& operator()(msgpack::packer<Stream>& o, const Message& v) const
    {
        // A late answer's instruction in flight keeps the state it names as a seventh pair; every other
        // message packs its six as before.
        const auto envelope = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(v.payload);
        const auto late = envelope != nullptr ? envelope->lateState : std::nullopt;
        o.pack_map(late ? 7 : 6);

        o.pack("occurrence");
        o.pack(v.occurrence);
    
        o.pack("arrival");
        o.pack(v.arrival);

        o.pack("source");
        o.pack(v.source);

        o.pack("target");
        o.pack(v.targets);

        o.pack("type");
        o.pack(v.type);

        o.pack("payload");
        taosim::message::serialization::packMessagePayload(o, v.payload);

        if (late) {
            o.pack("late");
            o.pack(*late);
        }

        return o;
    }
};

}  // namespace adaptor

}  // MSGPACK_API_VERSION_NAMESPACE

}  // namespace msgpack

//-------------------------------------------------------------------------