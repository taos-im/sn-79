# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""A batch carrying late answers names the state each one answered, for the engine's record.

With the late-answer queue on (neuron.query_window) an answer that arrived after its window is delivered with a later
round's batch, whose "answers" names that round's state. So the engine's record can say which state a late answer was
decided on, the batch carries a top-level "late" map, agent id to the timestamp of the state that agent's answer
answered, beside "answers". It is set from the round's own late answers every round, so it never carries over, and a
batch without late answers carries no such key (the engine ignores a key it does not read). A round that returns before
its query clears it, so it cannot send the map of the round before. The map is keyed by agent id, so the orders the
validator adds for the UI and the API under a miner's uid are marked external, and the engine does not read them as
that miner's late answer.
"""
import asyncio
import inspect
from types import SimpleNamespace

from taos.im.neurons import validator as validator_module
from taos.im.protocol.simulator import with_external, with_late
from taos.im.validator import forward

S = 10 ** 9


def test_a_batch_with_late_answers_names_their_states():
    batch = {"responses": [1, 2], "answers": 30 * S}
    assert with_late(batch, {4: 29 * S, 9: 28 * S}) == {"responses": [1, 2], "answers": 30 * S,
                                                         "late": {4: 29 * S, 9: 28 * S}}


def test_a_batch_without_late_answers_carries_no_key():
    batch = {"responses": [1]}
    assert with_late(batch, {}) is batch
    assert with_late(batch, None) is batch


def test_the_rounds_late_states_come_from_its_own_late_answers():
    result = {"late": {4: {"state": 29 * S, "process_time": 2.1, "window": 1.5, "cap": 4.0},
                       "9": {"state": 28 * S, "process_time": 3.0, "window": 1.5, "cap": 4.0},
                       7: {"process_time": 2.0}}}
    assert forward.late_states(result) == {4: 29 * S, 9: 28 * S}, "keyed by int uid; an entry without a state skipped"
    assert forward.late_states({}) == {} and forward.late_states({"late": None}) == {}


def test_the_validator_sets_them_every_round_and_attaches_them_to_the_batch():
    src = inspect.getsource(forward.forward)
    assert "self._late_states = late_states(result)" in src, "set from each round's result, so none carries over"
    vsrc = inspect.getsource(validator_module)
    assert "with_late(" in vsrc and "getattr(self, '_late_states', None)" in vsrc


def test_a_round_that_returns_before_its_query_sends_no_earlier_rounds_map():
    self = SimpleNamespace(config=SimpleNamespace(neuron=SimpleNamespace(observe=True)), _late_states={4: 29 * S})
    assert asyncio.run(forward.forward(self, None)) == []
    assert self._late_states == {}


def test_the_orders_added_for_the_ui_and_the_api_are_marked_external():
    placed = {"agentId": 4, "type": "PLACE_ORDER_LIMIT"}
    batch = {"responses": [placed], "late": {4: 29 * S}}
    ext = [{"agentId": 4, "type": "PLACE_ORDER_MARKET"}]
    out = with_external(batch, ext)
    assert out["responses"] == [placed, {"agentId": 4, "type": "PLACE_ORDER_MARKET", "external": True}]
    assert out["late"] == {4: 29 * S}
    assert ext == [{"agentId": 4, "type": "PLACE_ORDER_MARKET"}], "the engine's buffer is left as it was"
    assert with_external(batch, []) is batch and with_external(batch, None) is batch


def test_the_validator_adds_them_through_the_marking_after_the_late_map():
    vsrc = inspect.getsource(validator_module)
    assert "response['responses'].extend(_ext)" not in vsrc, "an unmarked external order reads as the miner's own"
    assert vsrc.index("with_late(") < vsrc.index("with_external(")
