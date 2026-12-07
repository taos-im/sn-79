# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""A dropped instruction is told to its owner with the next state update (the notice half).

The record half keeps each admission drop with its reason and round; the owner was still told nothing. Now each
drop becomes a notice of its own kind, 'EDA' (InstructionDroppedEvent: book, instruction type, reason, count,
round), merged into the next state update's notices for that uid, so a miner learns why an instruction never
reached the engine, with the state it answers next. A miner on an older protocol keeps the notice as a dict and its
dispatcher passes over it; the agent base class gains onInstructionDropped, a no-op by default.
"""
import pathlib
from types import SimpleNamespace

from taos.im.protocol.events import FinanceEvent, parse_notices
from taos.im.validator import forward

WIRE = {"y": "EDA", "t": 54_000_000_000_000, "a": 7, "b": 3, "k": "PLACE_ORDER_LIMIT", "m": "volume_cap", "n": 1,
        "r": 4471}


def test_the_protocol_parses_a_drop_into_its_own_event():
    from taos.im.protocol.events import InstructionDroppedEvent
    ev = FinanceEvent.from_json(dict(WIRE))
    assert isinstance(ev, InstructionDroppedEvent)
    assert (ev.type, ev.bookId, ev.instructionType, ev.reason, ev.count, ev.round) == (
        "EDA", 3, "PLACE_ORDER_LIMIT", "volume_cap", 1, 4471)
    assert (ev.agentId, ev.timestamp) == (7, 54_000_000_000_000)
    assert "DROPPED" in str(ev) and "volume_cap" in str(ev)
    void = FinanceEvent.from_json({**WIRE, "b": None, "k": None, "m": "agent_id", "n": 3})
    assert void.count == 3 and "RESPONSE" in str(void)


def test_parse_notices_keeps_the_kind_as_a_dict_where_it_is_unknown(monkeypatch):
    import taos.im.protocol.events as events
    monkeypatch.setattr(events, "_NOTICE_FACTORY_LIST", lambda: [lambda e: None])
    out = parse_notices({"7": [dict(WIRE)]})
    assert out[7] == [dict(WIRE)], "an older parser passes the notice through as a dict, it does not lose it"


def _dispatcher(events):
    from taos.im.agents import FinanceAgent as Agent
    seen = []

    class _A:
        _dispatch_notice_handlers = Agent._dispatch_notice_handlers
        _notice_log_line = Agent._notice_log_line
        uid = 7

        def onInstructionDropped(self, event):
            seen.append(event)

    a = _A()
    a.events = events
    return a, seen


def test_the_agent_dispatches_a_drop_to_on_instruction_dropped_and_its_default_does_nothing():
    from taos.im.agents import FinanceAgentBase
    assert "onInstructionDropped" in FinanceAgentBase.__dict__
    a, seen = _dispatcher([FinanceEvent.from_json(dict(WIRE))])
    a._dispatch_notice_handlers(SimpleNamespace(dendrite=SimpleNamespace(hotkey="h")))
    assert len(seen) == 1 and seen[0].reason == "volume_cap"


def test_the_rounds_drops_become_notices_on_the_next_state_update():
    v = SimpleNamespace(miner_stats={}, step=4471, last_state=SimpleNamespace(timestamp=54_000_000_000_000),
                        config=SimpleNamespace(neuron=SimpleNamespace(drop_notices=1)))
    drops = [{"uid": 1, "book": 0, "type": "PLACE_ORDER_LIMIT", "reason": "delay_bound"},
             {"uid": 5, "book": None, "type": None, "reason": "agent_id", "count": 2}]
    forward.update_dropped_stats(v, {"validation_stats": {"drops": drops}})
    synapse = SimpleNamespace(notices={1: [{"y": "RDPOL", "o": 9}], 2: []}, timestamp=54_000_060_000_000_000)
    forward.inject_admission_drop_notices(v, synapse)
    assert synapse.notices[1][0]["y"] == "RDPOL" and synapse.notices[1][1]["y"] == "EDA"
    n1, n5 = synapse.notices[1][1], synapse.notices[5][0]
    assert (n1["a"], n1["b"], n1["k"], n1["m"], n1["n"], n1["r"]) == (1, 0, "PLACE_ORDER_LIMIT", "delay_bound", 1, 4471)
    assert (n5["b"], n5["k"], n5["m"], n5["n"]) == (None, None, "agent_id", 2)
    assert n1["t"] == 54_000_060_000_000_000, "the notice is stamped with the state it rides on"
    assert synapse.notices[2] == []
    forward.inject_admission_drop_notices(v, synapse)
    assert len(synapse.notices[1]) == 2 and len(synapse.notices[5]) == 1, "told once"


def test_a_state_without_notices_gets_them_and_a_round_without_drops_adds_nothing():
    v = SimpleNamespace(miner_stats={}, step=1, config=SimpleNamespace(neuron=SimpleNamespace(drop_notices=1)))
    synapse = SimpleNamespace(notices=None, timestamp=5)
    forward.inject_admission_drop_notices(v, synapse)
    assert synapse.notices is None
    forward.update_dropped_stats(v, {"validation_stats": {"drops": [{"uid": 3, "book": 1, "type": "PLACE_ORDER_MARKET",
                                                                       "reason": "per_book_cap"}]}})
    forward.inject_admission_drop_notices(v, synapse)
    assert synapse.notices == {3: [{"y": "EDA", "t": 5, "a": 3, "b": 1, "k": "PLACE_ORDER_MARKET", "m": "per_book_cap",
                                    "n": 1, "r": 1}]}


def test_the_forward_injects_the_notices_before_the_query():
    src = pathlib.Path(__file__).resolve().parents[1] / "taos" / "im" / "validator" / "forward.py"
    text = src.read_text()
    assert text.index("inject_admission_drop_notices(self, synapse)") < text.index("'notices': synapse.notices,"), \
        "the drops are merged into the state after it was handed to the query"
