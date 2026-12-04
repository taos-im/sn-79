/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <taosim/decimal/decimal.hpp>
#include <taosim/matching/Fees.hpp>

#include <msgpack.hpp>

//-------------------------------------------------------------------------

namespace taosim::matching
{

//-------------------------------------------------------------------------
// The legs of a fill as the clearing manager settled them. Fees are computed in
// quote, but a buyer has no quote left to charge once its reservation is consumed,
// so its fee is docked in base, rounded UP to the base grid, with the overshoot
// returned in quote as its refund. A refund is not a rebate: a rebate is a negative
// fee, paid in quote, and leaves the base and refund legs at zero. quoteSettled is
// the gross quote credited to the seller before
// its fee -- the buyer's notional, funded from collateral plus loan under leverage;
// on a full fill it is the committed reservation rather than price * volume. Zero
// where a leg did not occur.

struct Settlement
{
    decimal_t makerFeeBase{};
    decimal_t makerRefund{};
    decimal_t takerFeeBase{};
    decimal_t takerRefund{};
    decimal_t quoteSettled{};

    MSGPACK_DEFINE_MAP(makerFeeBase, makerRefund, takerFeeBase, takerRefund, quoteSettled);
};

//-------------------------------------------------------------------------

struct TradeSettlement
{
    Fees fees;
    Settlement settlement;
};

//-------------------------------------------------------------------------

}  // namespace taosim::matching

//-------------------------------------------------------------------------
