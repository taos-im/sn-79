/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <fmt/format.h>

#include <stdexcept>
#include <string_view>

//-------------------------------------------------------------------------

namespace taosim::message
{

//-------------------------------------------------------------------------

// The instruction types only the exchange originates: the expiry it schedules for a resting GTT order,
// which cancels with no notice of failure, and the margin call it places on a called position, which passes the
// volume cap. Taken from the network, either would act with the exchange's own standing, so every entry point that
// reads instructions from the network refuses them, the instruction alone.
[[nodiscard]] constexpr bool exchangeOriginatedOnly(std::string_view type) noexcept
{
    return type == "EXPIRE_ORDERS" || type == "PLACE_ORDER_MARKET_MC";
}

// Throws for an instruction type only the exchange originates, with the reason its refusal carries.
inline void refuseExchangeOriginated(std::string_view type)
{
    if (exchangeOriginatedOnly(type)) {
        throw std::invalid_argument{fmt::format(
            "instruction type '{}' is the exchange's own and is not taken from the network", type)};
    }
}

//-------------------------------------------------------------------------

}  // namespace taosim::message

//-------------------------------------------------------------------------
