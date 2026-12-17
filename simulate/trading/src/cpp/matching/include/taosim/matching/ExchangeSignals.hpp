/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "FeeLogEvent.hpp"
#include "L3LogEvent.hpp"

#include <optional>

//-------------------------------------------------------------------------

namespace taosim::matching
{

//-------------------------------------------------------------------------

class FeePolicyWrapper;

//-------------------------------------------------------------------------

// A late validator answer's instruction while the exchange handles it: its agent, and the state the answer was
// computed on.
struct LateAnswer
{
    AgentId agentId{};
    Timestamp state{};
};

//-------------------------------------------------------------------------

struct ExchangeSignals
{
    UnsyncSignal<void(InstructionLogContext)> instructionLog;
    UnsyncSignal<void(OrderWithLogContext)> orderLog;
    UnsyncSignal<void(TradeWithLogContext)> tradeLog;
    UnsyncSignal<void(CancellationWithLogContext)> cancelLog;
    UnsyncSignal<void(AgentResetLogContext)> resetLog;
    UnsyncSignal<void(taosim::L3LogEvent)> L3;
    UnsyncSignal<void(const FeePolicyWrapper*, taosim::FeeLogEvent)> feeLog;
    // uint64 to match TradeID, which was widened while this was missed. It is the identity of every L3
    // record (the "k" field), so it belongs in the same width as the other engine ids. The checkpoint
    // format is unaffected: it packs as a positive integer and converts back into either width.
    uint64_t eventCounter{};
    // Order, trade and cancel records only: the events a state publishes per book ('e'). Packed as the book's 'k'
    // with tradeRemaining, so a reader checks k_prev + len(e) == k; instruction and reset records stay out.
    // Checkpointed with tradeRemaining ("publishedEvents"), so a resume continues it.
    uint64_t publishedEvents{};
    // THE LATE ANSWER IN HAND, the exchange's (MultiBookExchangeAgent::lateAnswer): the relays name its state on the
    // instruction, order and cancel records written for its agent, which are the records its instruction writes for
    // that agent; trade and reset records, and every other agent's, are left as they are. Not checkpointed: nothing is
    // in hand between steps, and the signals are restored in place.
    const std::optional<LateAnswer>* lateAnswer{};

    ExchangeSignals() noexcept;

    // The state of the late answer in hand when it is `agentId`'s; none otherwise.
    [[nodiscard]] std::optional<Timestamp> lateStateOf(AgentId agentId) const noexcept
    {
        if (lateAnswer == nullptr || !*lateAnswer || (*lateAnswer)->agentId != agentId) return std::nullopt;
        return (*lateAnswer)->state;
    }
};

//-------------------------------------------------------------------------

}  // namespace taosim::matching

//-------------------------------------------------------------------------