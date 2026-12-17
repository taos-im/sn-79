# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The gauge of histories stamped ahead of the clock reads every history, the scoring service's legs included.

The gauge read one structure, main's per-book inventory history, on the ground that a run change shifts every
history at once. The per-entry legs the scoring service alone runs take another path: a re-INIT sets them aside and an
INIT puts them back, so they can sit on the previous run's clock while main's histories are clean, and the gauge read
zero while every windowed sum of those legs counted the previous run's last window. The service now reads every
history of its replica, the legs among them, and ships the reading with its scores; main's gauge is the larger of its
own reading and the service's.
"""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_scoring_shadow as tss  # noqa: E402
import test_the_scoring_service_alone_runs_the_per_entry_legs as tlegs  # noqa: E402

import taos.im.validator.scoring_shadow as ss  # noqa: E402
import taos.im.validator.trade as trade  # noqa: E402

S = tss._S
TS = [1003 * S, 1004 * S, 1005 * S]
FILLS = [[(1, 2, 0, 3.0, 100.0, 0)], [(2, 1, 1, 1.5, 101.0, 1)], [(1, 3, 1, 2.0, 56.0, 1)]]
AHEAD = 7200 * S


def _traded_main():
    main = tss._fresh_main()
    for ts, fills in zip(TS, FILLS):
        st, _raw = tlegs._round(ts, fills)
        trade.update_trade_volumes(main, st)
    main.simulation_timestamp = TS[-1]
    return main


def _leaf(value):
    """The first dict keyed by stamps inside a structure, or None."""
    if not isinstance(value, dict) or not value:
        return None
    first = next(iter(value))
    if isinstance(first, int) and first > 10**11:
        return value
    for inner in value.values():
        found = _leaf(inner)
        if found is not None:
            return found
    return None


def _histories(holder):
    return sorted(n for n, v in vars(holder).items() if _leaf(v) is not None)


def test_a_traded_state_on_its_clock_reads_nothing_ahead():
    main = _traded_main()
    assert len(_histories(main)) >= 20, "the fixture fills the histories the reading must cover"
    assert trade.stamps_ahead_of_clock(main) == {"ahead_ns": 0, "history": ""}


@pytest.mark.parametrize("name", _histories(_traded_main()))
def test_a_stamp_ahead_in_any_one_history_is_read_and_named(name):
    main = _traded_main()
    _leaf(getattr(main, name))[TS[-1] + AHEAD] = 1.0
    assert trade.stamps_ahead_of_clock(main) == {"ahead_ns": AHEAD, "history": name}


def test_the_legs_are_read_where_the_old_gauge_was_blind():
    main = _traded_main()
    for name in ("debeta_at_best_hist", "debeta_conj_hist", "debeta_conj_farm_hist"):
        setattr(main, name, {0: {1: {TS[-1] + AHEAD: 1.0}}} if name != "debeta_conj_farm_hist"
                else {0: {TS[-1] + AHEAD: 1.0}})
        assert trade.stamps_ahead_of_clock(main)["history"] == name
        setattr(main, name, {})
    main.inventory_history[1][TS[-1] + AHEAD] = 1.0
    assert trade.history_clock_health(main)["history_stamp_ahead_ns"] == 0, "the old gauge read the legs as clean"
    assert trade.stamps_ahead_of_clock(main) == {"ahead_ns": AHEAD, "history": "inventory_history"}


def test_main_gauge_takes_the_service_reading_while_the_service_runs():
    v = SimpleNamespace(simulation_timestamp=TS[-1], debeta_invn_hist={0: {TS[-1]: 1.0}})
    assert trade.history_clock_health(v)["history_stamp_ahead_ns"] == 0
    v._scoring_shadow = object()
    v.service_clock = {"ahead_ns": AHEAD, "history": "debeta_at_best_hist"}
    assert trade.history_clock_health(v)["history_stamp_ahead_ns"] == AHEAD
    v.debeta_invn_hist = {0: {TS[-1] + 2 * AHEAD: 1.0}}
    assert trade.history_clock_health(v)["history_stamp_ahead_ns"] == 2 * AHEAD, "main's own reading still counts"
    v.debeta_invn_hist = {0: {TS[-1]: 1.0}}
    v._scoring_shadow = None
    assert trade.history_clock_health(v)["history_stamp_ahead_ns"] == 0, "a stopped service's last reading is not read"


def test_main_logs_the_service_reading_when_it_turns_not_at_every_score():
    v, lines = SimpleNamespace(), []
    clean = {"ahead_ns": 0, "history": ""}
    at_best = {"ahead_ns": AHEAD, "history": "debeta_at_best_hist"}
    inventory = {"ahead_ns": AHEAD, "history": "inventory_history"}
    for reading in (clean, None, at_best, at_best, inventory, inventory, clean, clean):
        trade.note_service_clock(v, reading, lines.append)
    assert v.service_clock == clean
    assert len(lines) == 3, lines
    assert "debeta_at_best_hist" in lines[0] and "7200 s ahead" in lines[0]
    assert "inventory_history" in lines[1]
    assert "back on the clock" in lines[2]


def test_the_service_ships_the_reading_of_its_replica_with_its_scores():
    main = tss._fresh_main()
    main.legs_elsewhere = True
    st, _raw = tlegs._round(TS[0], FILLS[0])
    trade.update_trade_volumes(main, st)
    main._shadow_applied_ts = TS[0]
    # a leg on the previous run's clock in what the service is given: a fresh replica keeps main's legs
    main.inventory_history[1][TS[0] + AHEAD] = 1.0
    shadow = ss.ScoringShadow(parity_ns=5 * S)
    shadow.start()
    try:
        shadow.send_init(main).result(timeout=60)
        for ts, fills in zip(TS[1:], FILLS[1:]):
            st, raw = tlegs._round(ts, fills)
            trade.update_trade_volumes(main, st)
            shadow.tee(raw, ts)
        result = shadow.request_scores(TS[-1], TS[-1], [], {}, {}, timeout=60)
        assert result is not None
        assert result["clock"] == {"ahead_ns": TS[0] + AHEAD - TS[-1], "history": "inventory_history"}
    finally:
        shadow.stop()
