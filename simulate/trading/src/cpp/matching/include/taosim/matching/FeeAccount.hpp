/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "Order.hpp"
#include "common.hpp"
#include <taosim/decimal/decimal.hpp>
#include <taosim/matching/Fees.hpp>
#include <taosim/matching/Settlement.hpp>

#include <msgpack.hpp>

#include <map>

//-------------------------------------------------------------------------

namespace taosim::matching
{

//-------------------------------------------------------------------------
// The exchange's own account of fees, book by book, held in the asset each fee was taken in. Every fee
// a fill charges is credited here, and every rebate (a negative fee) and every refund of a base fee's
// rounding is paid from here, so an unleveraged fill leaves the agents' balances plus this account
// unchanged in each asset. A leveraged fill does not: the part of it the exchange lends is new balance,
// owed back to the exchange. And where each round's balances are taken from the chain, as the exchange
// service takes them, it holds within a round only.

struct FeeHoldings
{
    decimal_t base{};
    decimal_t quote{};

    MSGPACK_DEFINE_MAP(base, quote);
};

class FeeAccount
{
public:
    // Books the fee legs of one fill as the clearing manager settled them. `direction` is the
    // aggressor's: on a BUY the taker is the buyer and the maker the seller, on a SELL the reverse.
    // The seller's fee is in quote. The buyer's is taken in base with its refund paid in quote, or,
    // when it is a rebate, paid in quote.
    void collect(BookId bookId, OrderDirection direction, const Fees& fees, const Settlement& settlement);

    [[nodiscard]] FeeHoldings at(BookId bookId) const noexcept;

    [[nodiscard]] auto&& holdings(this auto&& self) noexcept { return self.m_holdings; }

private:
    std::map<BookId, FeeHoldings> m_holdings;
};

//-------------------------------------------------------------------------

}  // namespace taosim::matching

//-------------------------------------------------------------------------
