/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "Order.hpp"
#include "Trade.hpp"
#include "AgentReset.hpp"
#include "Cancellation.hpp"
#include "InstructionLogger.hpp"

#include <cstdint>
#include <optional>
#include <variant>

//-------------------------------------------------------------------------

namespace taosim
{

//-------------------------------------------------------------------------

struct L3LogEvent
{
    std::variant<
        InstructionLogContext,
        OrderWithLogContext,
        TradeWithLogContext,
        CancellationWithLogContext,
        AgentResetLogContext> item;
    // Same width as ExchangeSignals::eventCounter, which mints it.
    uint64_t id;
    // The state a late validator answer was computed on, on the instruction, order and cancel records written for
    // its agent while the exchange handled that answer's instruction; none on every other record.
    std::optional<Timestamp> lateState{};
};

//-------------------------------------------------------------------------

}  // namespace taosim

//-------------------------------------------------------------------------