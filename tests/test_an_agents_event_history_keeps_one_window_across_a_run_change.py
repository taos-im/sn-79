# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""AN AGENT'S EVENT HISTORY KEEPS ONE RETENTION WINDOW ACROSS A SIMULATION RUN CHANGE.

`AgentEventHistory.append` trims its timestamp-keyed events from the front against `end`, the latest time it
holds. A new simulation run starts its clock again, so after a run change every new event is earlier than the old
run's `end` minus the window: the trim stopped at the old run's last hour and every event of the new run was kept
for the life of the miner, so an agent that places many orders grew without bound after its first run change.

The history now moves onto the new run's clock as the validator moves its own histories: an event at t in the old
run, whose last state was at old_ts, is held at new_ts - (old_ts - t). The run change is read from the state's
simulation_id; a clock going backwards is the signal only when a state carries no id.
"""

import tempfile
import types

from taos.im.agents import FinanceAgentBase
from taos.im.protocol.events import AgentEventHistory

MIN = 60_000_000_000
WINDOW_MIN = 60
PER_MIN = 5


class _Ev:
    """The shape AgentEventHistory.append and FinanceAgentBase.update read off a notice."""

    def __init__(self, timestamp):
        self.type = "RDPOL"
        self.timestamp = timestamp

    def __repr__(self):
        return f"<RDPOL@{self.timestamp}>"


class _Agent(FinanceAgentBase):
    def initialize(self, *args, **kwargs):
        pass

    def onOrderAccepted(self, event):
        pass

    def log_order_event(self, event, state):
        pass


def _agent():
    a = object.__new__(_Agent)
    a.uid = 1
    a.history_len = 0
    a.history = []
    a.output_dir = tempfile.mkdtemp()
    a.config = types.SimpleNamespace(lazy_load=True, event_lookback_minutes=WINDOW_MIN, params=types.SimpleNamespace())
    a.event_lookback_minutes = WINDOW_MIN
    # The history exists from the run the miner started in, as load_event_history leaves it.
    a.event_history = {
        "hk": AgentEventHistory(uid=1, start=0, end=0, events=[], publish_interval=MIN, retention_mins=WINDOW_MIN)
    }
    return a


def _state(sim_id, minute):
    ts = minute * MIN
    return types.SimpleNamespace(
        config=types.SimpleNamespace(simulation_id=sim_id, book_ids=[]),
        accounts={1: {}},
        # A state's notices happened before it was published, and arrive oldest first.
        notices={1: [_Ev(ts - (PER_MIN - k) * 1_000_000) for k in range(PER_MIN)]},
        books={},
        dendrite=types.SimpleNamespace(hotkey="hk"),
        timestamp=ts,
    )


def _run(agent, sim_id, minutes):
    for m in minutes:
        agent.update(_state(sim_id, m))


def _held(agent):
    return agent.event_history["hk"].events


# A run's first state comes some simulated minutes after its start.
RUN = range(10, 190)


def test_one_run_holds_its_last_hour():
    """The premise: within one run the window bounds the history."""
    a = _agent()
    _run(a, "A", RUN)
    assert len(_held(a)) <= (WINDOW_MIN + 1) * PER_MIN


def test_a_new_simulation_id_keeps_the_history_to_its_window():
    a = _agent()
    _run(a, "A", RUN)
    _run(a, "B", RUN)
    held = _held(a)
    assert len(held) <= (WINDOW_MIN + 1) * PER_MIN, (
        f"{len(held)} events held three hours into the second run, against a window of about "
        f"{WINDOW_MIN * PER_MIN}: the history is still trimmed on the first run's clock"
    )
    assert min(held) >= max(held) - WINDOW_MIN * MIN, "an event older than the window is still held"


def test_the_old_runs_last_hour_is_carried_before_the_new_runs_start():
    """Thirty minutes into the new run, the window holds the old run's last thirty minutes, moved before it."""
    a = _agent()
    _run(a, "A", RUN)
    _run(a, "B", range(10, 41))
    keys = sorted(_held(a))
    carried = [k for k in keys if k < 10 * MIN]
    assert carried, "nothing of the old run was carried across the boundary"
    # The old run's last state was at minute 189 and the new run's first at minute 10: the old run's last
    # event, at 189 min - 1 ms, is held at 10 min - 1 ms, just before the new run's first state.
    assert carried[-1] == 10 * MIN - 1_000_000
    assert max(keys) == 40 * MIN - 1_000_000
    assert min(keys) >= max(keys) - WINDOW_MIN * MIN, "the carried part reaches past the window"


def test_without_an_id_a_clock_going_back_is_the_run_change():
    a = _agent()
    _run(a, None, RUN)
    _run(a, None, RUN)
    assert len(_held(a)) <= (WINDOW_MIN + 1) * PER_MIN


def test_the_same_run_moves_nothing():
    a = _agent()
    _run(a, "A", range(10, 100))
    before = set(_held(a))
    _run(a, "A", [100])
    after = set(_held(a))
    assert before - after == {k for k in before if k < max(after) - WINDOW_MIN * MIN}, (
        "a state of the same run moved or dropped more than the window's trim"
    )


def test_the_history_moves_as_the_validators_histories_do():
    """new_ts - (old_ts - t), the mapping of taos/im/validator/trade.py's _shift_inventory_history."""
    h = AgentEventHistory(uid=1, start=0, end=0, events=[], publish_interval=MIN, retention_mins=WINDOW_MIN)
    h.events = {100 * MIN: "x", 110 * MIN: "y"}
    h.start, h.end = 100 * MIN, 110 * MIN
    h.carry_into_new_run(old_ts=120 * MIN, new_ts=5 * MIN)
    assert list(h.events) == [-15 * MIN, -5 * MIN]
    assert (h.start, h.end) == (-15 * MIN, -5 * MIN)
