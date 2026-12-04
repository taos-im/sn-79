/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#include <taosim/matching/FeeAccount.hpp>

//-------------------------------------------------------------------------

using namespace taosim::literals;

//-------------------------------------------------------------------------

namespace taosim::matching
{

//-------------------------------------------------------------------------

void FeeAccount::collect(BookId bookId, OrderDirection direction, const Fees& fees, const Settlement& settlement)
{
    const bool takerBought = direction == OrderDirection::BUY;
    const decimal_t buyerFee = takerBought ? fees.taker : fees.maker;
    const decimal_t sellerFee = takerBought ? fees.maker : fees.taker;
    const decimal_t buyerFeeBase = takerBought ? settlement.takerFeeBase : settlement.makerFeeBase;
    const decimal_t buyerRefund = takerBought ? settlement.takerRefund : settlement.makerRefund;

    auto& held = m_holdings[bookId];
    held.base += buyerFeeBase;
    held.quote += sellerFee - buyerRefund;
    // A buyer's rebate is paid in quote; a fee it pays is the base leg above.
    if (buyerFee < 0_dec) {
        held.quote += buyerFee;
    }
}

//-------------------------------------------------------------------------

FeeHoldings FeeAccount::at(BookId bookId) const noexcept
{
    auto it = m_holdings.find(bookId);
    return it != m_holdings.end() ? it->second : FeeHoldings{};
}

//-------------------------------------------------------------------------

}  // namespace taosim::matching

//-------------------------------------------------------------------------
