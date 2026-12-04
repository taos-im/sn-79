/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#include <taosim/message/MessageQueue.hpp>

//-------------------------------------------------------------------------

namespace taosim::message
{

//-------------------------------------------------------------------------

MessageQueue::MessageQueue(std::vector<PrioritizedMessageWithId> messages) noexcept
    : m_queue{CompareQueueMessages{}, std::move(messages)}
{}

//-------------------------------------------------------------------------

bool MessageQueue::CompareQueueMessages::isExpiry(const Message& msg) noexcept
{
    return msg.type == "EXPIRE_ORDERS" || msg.type == "DISTRIBUTED_EXPIRE_ORDERS";
}

//-------------------------------------------------------------------------

bool MessageQueue::CompareQueueMessages::operator()(
    const PrioritizedMessageWithId& lhs, const PrioritizedMessageWithId& rhs)
{
    if (lhs.pmsg.marginCallId != rhs.pmsg.marginCallId) [[unlikely]] {
        return lhs.pmsg.marginCallId > rhs.pmsg.marginCallId;
    }
    if (lhs.pmsg.msg->arrival != rhs.pmsg.msg->arrival) [[likely]] {
        return lhs.pmsg.msg->arrival > rhs.pmsg.msg->arrival;
    }
    // A GTT order lives until its period elapses, so at an equal arrival its expiry runs before any other message,
    // even one queued earlier, which could otherwise fill the order at its deadline.
    const bool lhsExpiry = isExpiry(*lhs.pmsg.msg), rhsExpiry = isExpiry(*rhs.pmsg.msg);
    if (lhsExpiry != rhsExpiry) {
        return rhsExpiry;
    }
    return lhs.id > rhs.id;
}

//-------------------------------------------------------------------------

}  // namespace taosim::message

//-------------------------------------------------------------------------
