/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <taosim/accounting/Account.hpp>
#include "Order.hpp"

#include <fmt/core.h>

#include <optional>

//-------------------------------------------------------------------------

namespace taosim::accounting
{

//-------------------------------------------------------------------------

// The order a replace names, counted free while its replacement is checked: its reservations
// and its place among its agent's open orders are lifted, and put back exactly, by the amounts they held, unless the
// replace went through. The order itself stays where it rests on its book.
//
// restore() puts it all back, for a replacement refused. release() keeps it lifted, for a replacement taken: the old
// order is then cancelled, and its cancel finds no reservation left to free. Neither called, the destructor restores.
class LiftedOrder
{
public:
    LiftedOrder(Account& account, BookId bookId, LimitOrder::Ptr order)
        : m_balances{account.at(bookId)},
          m_active{account.activeOrders().at(bookId)},
          m_order{std::move(order)},
          m_bookId{bookId}
    {
        const auto id = m_order->id();
        m_base = m_balances.base.getReservation(id);
        m_quote = m_balances.quote->getReservation(id);
        if (m_base) m_balances.base.freeReservation(id, m_bookId, *m_base);
        if (m_quote) m_balances.quote->freeReservation(id, m_bookId, *m_quote);
        m_wasActive = m_active.erase(m_order) > 0;
    }

    LiftedOrder(const LiftedOrder&) = delete;
    LiftedOrder& operator=(const LiftedOrder&) = delete;

    void restore()
    {
        if (m_settled) return;
        m_settled = true;
        const auto id = m_order->id();
        if (m_wasActive) m_active.insert(m_order);
        if (m_quote) m_balances.quote->makeReservation(id, *m_quote, m_bookId);
        if (m_base) m_balances.base.makeReservation(id, *m_base, m_bookId);
    }

    void release() noexcept { m_settled = true; }

    ~LiftedOrder()
    {
        try {
            restore();
        }
        catch (const std::exception& e) {
            fmt::println("EXCHANGE : COULD NOT PUT BACK ORDER #{}'s RESERVATION AFTER ITS REPLACE : {}",
                m_order->id(), e.what());
        }
    }

private:
    Balances& m_balances;
    Account::ActiveOrders::value_type& m_active;
    LimitOrder::Ptr m_order;
    BookId m_bookId;
    std::optional<decimal_t> m_base;
    std::optional<decimal_t> m_quote;
    bool m_wasActive{};
    bool m_settled{};
};

//-------------------------------------------------------------------------

}  // namespace taosim::accounting

//-------------------------------------------------------------------------
