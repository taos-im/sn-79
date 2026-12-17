# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""A late answer (one kept open past --neuron.query_window and taken in a later round) lands in the step it is
delivered with, on its own slope: the curve from the minimum to the maximum delay over the span from the window to the
hard cap, by how far past the window the answer came. Just past the window it lands at the minimum delay, at the cap at
the maximum, and in between it rises with its lateness. An answer taken in the round that asked it keeps today's
delay, and with no late answers set_delays is unchanged. A late answer's process time is its real one: the latency
profile, which stands in a configured time for an on-time answer, is not applied to it and is never written."""
import inspect
import json
from types import SimpleNamespace

from taos.im.protocol import instructions as I
from taos.im.protocol.models import OrderDirection
from taos.im.protocol.response import FinanceAgentResponse
from taos.im.validator import delays as D
from taos.im.validator import forward
from taos.im.validator.forward import delay_settings
from taos.im.validator.query import QueryService

TIMEOUT, MIN, MAX = 3.0, 10_000_000, 1_000_000_000
MIN_I, MAX_I = 5_000_000, 25_000_000
W, CAP = 2.0, 4.0


def _validator(**scoring):
    dials = dict(min_delay=MIN, max_delay=MAX, min_instruction_delay=MIN_I, max_instruction_delay=MAX_I)
    dials.update(scoring)
    return SimpleNamespace(config=SimpleNamespace(neuron=SimpleNamespace(timeout=TIMEOUT),
                                                  scoring=SimpleNamespace(**dials)))


def _limit(uid, book=0):
    return I.PlaceLimitOrderInstruction(agentId=uid, bookId=book, direction=OrderDirection.BUY, quantity=1.0,
                                        price=100.0, clientOrderId=None, delay=0)


def _synapses(times):
    return {uid: SimpleNamespace(response=FinanceAgentResponse(agent_id=uid, instructions=[_limit(uid)]),
                                 dendrite=SimpleNamespace(process_time=t))
            for uid, t in times.items()}


def _late(state, p_time):
    return {"state": state, "process_time": p_time, "window": W, "cap": CAP}


def _first_delays(out):
    return {r.agent_id: r.instructions[0].delay for r in out}


def test_just_past_the_window_lands_at_the_minimum_and_at_the_cap_at_the_maximum():
    assert D.late_delay(W + 1e-9, W, CAP, MIN, MAX) == MIN
    assert D.late_delay(W, W, CAP, MIN, MAX) == MIN
    assert D.late_delay(CAP, W, CAP, MIN, MAX) == MAX


def test_the_slope_rises_with_the_lateness_and_holds_at_its_ends():
    times = [W + (CAP - W) * i / 40 for i in range(41)]
    delays = [D.late_delay(t, W, CAP, MIN, MAX) for t in times]
    assert delays == sorted(delays), "monotone in the lateness"
    assert delays[0] == MIN and delays[-1] == MAX
    assert MIN < delays[20] < MAX
    assert D.late_delay(W - 0.5, W, CAP, MIN, MAX) == MIN, "a time under the window counts as no lateness"
    assert D.late_delay(CAP + 3.0, W, CAP, MIN, MAX) == MAX, "a time past the cap counts as the cap"


def test_the_slope_is_the_curve_over_the_span_from_the_window_to_the_cap():
    for lateness in (0.0, 0.1, 0.5, 1.0, 1.7, 2.0):
        assert D.late_delay(W + lateness, W, CAP, MIN, MAX) == D._curve_delay(lateness, CAP - W, MIN, MAX)


def test_set_delays_puts_a_late_answer_on_the_slope_and_leaves_the_on_time_ones_as_today():
    times = {1: 0.4, 2: 2.6, 3: 3.9}
    late = {2: _late(100, 2.6), 3: _late(100, 3.9)}
    out = _first_delays(D.set_delays(_validator(), _synapses(times), late))
    assert out[1] == D.base_delay(0.4, TIMEOUT, MIN, MAX), "an on-time answer is delayed as today"
    assert out[2] == D.late_delay(2.6, W, CAP, MIN, MAX)
    assert out[3] == D.late_delay(3.9, W, CAP, MIN, MAX)
    assert out[2] < out[3] <= MAX


def test_without_late_answers_set_delays_is_unchanged():
    times = {1: 0.4, 2: 1.9, 3: 2.95}
    today = _first_delays(D.set_delays(_validator(), _synapses(times)))
    for late in (None, {}):
        assert _first_delays(D.set_delays(_validator(), _synapses(times), late)) == today
    assert today == {uid: D.base_delay(t, TIMEOUT, MIN, MAX) for uid, t in times.items()}


def test_a_late_answer_keeps_its_real_time_and_the_profile_is_neither_applied_to_it_nor_written(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"1": 0.1, "2": 0.1}))
    v = _validator(latency_profile=str(path))
    profile_before = dict(D.latency_profile(v))
    out = _first_delays(D.set_delays(v, _synapses({1: 1.5, 2: 3.1}), {2: _late(100, 3.1)}))
    assert out[1] == D.base_delay(0.1, TIMEOUT, MIN, MAX), "the on-time answer still takes the profile's time"
    assert out[2] == D.late_delay(3.1, W, CAP, MIN, MAX), "the late answer is placed by its real time"
    assert D.latency_profile(v) == profile_before == {1: 0.1, 2: 0.1}


def test_the_query_process_applies_the_same_slope_when_it_packs_the_orders(monkeypatch):
    import taos.im.validator.query as q

    v = _validator()
    v.simulation = SimpleNamespace(time_unit="ns")
    late = {2: _late(100, 3.0)}
    main = _first_delays(D.set_delays(delay_settings(v), _synapses({1: 0.4, 2: 3.0}), late))
    seen = {}

    def spy(settings, synapses, late=None):
        seen["late"] = late
        seen["delays"] = _first_delays(D.set_delays(settings, synapses, late))
        return []

    monkeypatch.setattr(q, "set_delays", spy)
    QueryService._pack_orders(None, _synapses({1: 0.4, 2: 3.0}), delay_settings(v), late)
    assert seen["late"] == late
    assert seen["delays"] == main
    assert main[2] == D.late_delay(3.0, W, CAP, MIN, MAX)
    packed = QueryService._pack_orders(None, _synapses({1: 0.4}), delay_settings(v))
    assert seen["late"] is None and packed["pack_drops"] == 0, "without late answers the packing is as today"


def test_the_main_process_hands_the_rounds_late_answers_to_set_delays():
    src = inspect.getsource(forward.forward)
    assert "set_delays(self, synapse_responses, result.get('late'))" in src
