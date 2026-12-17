/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <taosim/message/MultiBookMessagePayloads.hpp>
#include "Agent.hpp"
#include <common.hpp>

#include <algorithm>
#include <concepts>
#include <optional>
#include <string>
#include <vector>

//-------------------------------------------------------------------------

namespace taosim::agent
{

//-------------------------------------------------------------------------

// Terminal order rejection surfaced to the exchange-service response so the
// validator can mark the originating external order REJECTED instead of
// leaving it acknowledged-but-dead. clientOrderId echoes the numeric token the
// validator stamps on external orders, giving exact order attribution even
// when an agent has several in-flight orders on one (book, side).
struct OrderReject
{
    AgentId agentId;
    BookId bookId;
    OrderDirection direction;
    std::string reason;
    std::optional<ClientOrderID> clientOrderId;
    // The miner needs to identify WHICH of its orders was refused, and clientOrderId is optional. Every
    // site that records a refusal fills the order's size, in the order's own units, and a limit's price;
    // left at zero, a rejection notice would have to claim a volume of zero, which is worse than not
    // reporting one.
    taosim::decimal_t volume{};
    std::optional<taosim::decimal_t> price;  // absent for a market order, which has no limit
    // Refused by the book's matching path rather than another route. Not sent.
    bool book{};
};

class DistributedProxyAgent : public Agent
{
public:
    DistributedProxyAgent(Simulation* simulation);

    [[nodiscard]] std::span<Message::Ptr> messages() noexcept { return m_messages; }
    [[nodiscard]] bool exchangeServiceMode() const noexcept { return m_exchangeServiceMode; }
    [[nodiscard]] auto& tradeSignal() noexcept { return m_tradeSignal; }
    [[nodiscard]] std::span<const OrderReject> orderRejects() const noexcept
    {
        return m_orderRejects;
    }

    void clearMessages() noexcept { m_messages.clear(); };
    void clearOrderRejects() noexcept { m_orderRejects.clear(); }
    void addOrderReject(OrderReject reject) { m_orderRejects.push_back(std::move(reject)); }
    // Removes the rejects from `from` on that `owned` matches, in place and keeping the others in order, and returns
    // the first one removed: a refusal reads its own without copying the batch's whole list.
    template<std::predicate<const OrderReject&> Owned>
    std::optional<OrderReject> takeOrderRejects(size_t from, Owned owned)
    {
        if (from >= m_orderRejects.size()) return std::nullopt;
        const auto begin = m_orderRejects.begin() + static_cast<std::ptrdiff_t>(from);
        const auto first = std::find_if(begin, m_orderRejects.end(), owned);
        if (first == m_orderRejects.end()) return std::nullopt;
        std::optional<OrderReject> taken{*first};
        m_orderRejects.erase(std::remove_if(first, m_orderRejects.end(), owned), m_orderRejects.end());
        return taken;
    }

    // DIRECT DELIVERY, for a notice raised from inside order matching.
    //
    // dispatchMessage QUEUES at the current simulation timestamp, and the exchange-service batch
    // handler never drains that queue after matching -- so a message raised from deep inside
    // Book::preventSelfTrade is dispatched and NEVER delivered: it produces no proxy receipt at all,
    // while cancel responses raised at batch boundaries arrive normally. EVENT_TRADE already sidesteps this
    // the same way, through tradeSignal() rather than the queue.
    //
    // Same buffer the queued path feeds, so the notice is packed and cleared exactly like any other.
    void pushNotice(Message::Ptr msg) { m_messages.push_back(std::move(msg)); }

    virtual void receiveMessage(Message::Ptr msg) override;
    virtual void configure(const pugi::xml_node& node) override;

private:
    void handleMessageForExchangeService(Message::Ptr msg);

    std::vector<Message::Ptr> m_messages;
    bool m_exchangeServiceMode{};
    UnsyncSignal<void(EventTradePayload::Ptr)> m_tradeSignal;
    std::vector<OrderReject> m_orderRejects;
};

//-------------------------------------------------------------------------

}  // namespace taosim::agent

//-------------------------------------------------------------------------
