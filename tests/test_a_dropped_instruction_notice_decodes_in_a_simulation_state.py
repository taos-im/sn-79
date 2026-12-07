# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""A simulation state that tells a miner one of its instructions was dropped still decodes.

The validator tells the owner of an instruction it dropped at admission (a late answer past the delay bound, the
volume cap, a book the run has not) with an 'EDA' notice, InstructionDroppedEvent, on the next state update. The
event class existed, but the simulation's notice union did not list it, so the miner's decode of the whole state
failed on it ("Input tag 'EDA' ... does not match any of the expected tags") and the agent's update then raised on
the notices it never got: a late answer cost the miner the round after it as well."""
from pydantic import TypeAdapter

from taos.im.protocol import FinanceNotice, MarketSimulationStateUpdate
from taos.im.protocol.events import InstructionDroppedEvent

DROP = {"y": "EDA", "t": 1_700_000_000_000_000_000, "a": 4, "b": 1, "k": "PLACE_ORDER_LIMIT", "m": "delay_bound",
        "n": 1, "r": 7}


def test_the_notice_union_takes_a_dropped_instruction():
    notice = TypeAdapter(FinanceNotice).validate_python(DROP)
    assert isinstance(notice, InstructionDroppedEvent)
    assert (notice.bookId, notice.m, notice.n, notice.r) == (1, "delay_bound", 1, 7)


def test_a_state_carrying_a_dropped_instruction_validates_with_its_notices():
    state = MarketSimulationStateUpdate.model_validate({"timestamp": DROP["t"], "notices": {4: [DROP]}})
    assert isinstance(state.notices[4][0], InstructionDroppedEvent)
