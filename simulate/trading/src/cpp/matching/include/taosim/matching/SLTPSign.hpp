/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "Order.hpp"
#include <taosim/decimal/decimal.hpp>

#include <optional>

//-------------------------------------------------------------------------

namespace taosim::matching
{

//-------------------------------------------------------------------------

// A trigger sits at the fill price times (1 + value) on both sides (SLTPContainer::onOrderTrade), so the value's sign
// says which side of the entry it lands on. A buy's stop-loss is below its entry and its take-profit above; a sell's the
// reverse. A value on the wrong side, or at 0, would fire at once.
[[nodiscard]] inline bool sltpOnItsSide(
    OrderDirection side,
    const std::optional<decimal_t>& stopLoss,
    const std::optional<decimal_t>& takeProfit) noexcept
{
    const bool buy = side == OrderDirection::BUY;
    const decimal_t zero{0};
    if (stopLoss && (buy ? *stopLoss >= zero : *stopLoss <= zero)) return false;
    if (takeProfit && (buy ? *takeProfit <= zero : *takeProfit >= zero)) return false;
    return true;
}

//-------------------------------------------------------------------------

}  // namespace taosim::matching

//-------------------------------------------------------------------------
