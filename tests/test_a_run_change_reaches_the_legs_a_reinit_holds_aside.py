# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The per-entry legs a scoring service holds aside across a re-INIT take the run change that arrives meanwhile.

While the service alone runs the per-entry legs (the inventory's value, at-best and the conjunction), a re-INIT sets
its legs aside and installs them over main's copies at the next INIT, since main's are not current. A run change that
reaches the service between the two found no state to shift, so the legs it held went back in on the previous run's
clock and book ids: every windowed sum of them counted the previous run's last window, and no prune ever reached
entries stamped ahead of the clock, until a restart's load guard moved them. A layout change requests a re-INIT as the
new run opens, so it always took this path. The service now applies the run change to the legs it holds aside, the
same shift main applies to its own, and a layout change's book map with it.
"""
import copy
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_scoring_shadow as tss  # noqa: E402
import test_shadow_snapshot_completeness as tsc  # noqa: E402
import test_the_scoring_service_alone_runs_the_per_entry_legs as tlegs  # noqa: E402

import taos.im.validator.scoring_shadow as ss  # noqa: E402
import taos.im.validator.trade as trade  # noqa: E402

S = tss._S
OLD = [1001 * S, 1002 * S, 1003 * S, 1004 * S, 1005 * S]
OLD_END = OLD[-1]
NEW = [1 * S, 2 * S]


def _shift(holder, old_ts, new_ts, changes=None):
    if not hasattr(holder.config.scoring, "debeta"):
        holder.config.scoring.debeta = SimpleNamespace(making_fee_weight=0.0, centered_window=15)
    trade.shift_simulation_histories(
        holder, old_ts=old_ts, new_ts=new_ts, book_count=tss._BOOKS, volume_decimals=4, lookback=10800 * S,
        volume_assessment_period=3600 * S, miner_wealth=50000.0, effective_max_uids=tss._UIDS,
        book_ids=list(range(tss._BOOKS)), book_changes=changes)


def _stamps(value):
    out = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if isinstance(k, int) and abs(k) >= S:
                    out.append(k)
                walk(v)
    walk(value)
    return out


def _legs_ahead(legs, clock):
    return {name: max(ts) for name, value in legs.items() if name in trade.LEGS_OWN and not name.endswith("_clock")
            for ts in [_stamps(value)] if ts and max(ts) > clock}


def test_the_service_shifts_the_legs_it_holds_aside_when_the_run_changes_before_its_init():
    main = tss._fresh_main()
    main.legs_elsewhere = True
    st, _raw = tlegs._round(OLD[0], [(1, 2, 0, 3.0, 100.0, 0)])
    trade.update_trade_volumes(main, st)
    main._shadow_applied_ts = OLD[0]
    shadow = ss.ScoringShadow(parity_ns=5 * S)
    shadow.start()
    try:
        shadow.send_init(main).result(timeout=60)
        for ts, fills in zip(OLD[1:], [[(2, 1, 0, 1.5, 101.0, 1)], [], [], [(1, 3, 1, 2.0, 56.0, 1)]]):
            st, raw = tlegs._round(ts, fills)
            trade.update_trade_volumes(main, st)
            shadow.tee(raw, ts)
        result = shadow.request_scores(OLD_END, OLD_END, [], {}, {}, timeout=60)
        assert result is not None and result["legs"]["ts"] == OLD_END, "the service's legs ran on the old clock"
        held = shadow.request_legs(timeout=60)
        assert _legs_ahead(held, 0), "the fixture's legs hold entries on the old clock"

        # the new run opens: a re-INIT first (a layout change asks for one as it adopts the new run), then the run
        # change, which main applies to its own histories before it re-initialises the service
        shadow.request_reinit(storm=False)
        shadow.emit_sim_start(OLD_END, 0)
        _shift(main, OLD_END, 0)
        main._shadow_applied_ts = 0
        deadline = time.monotonic() + 30
        while not shadow.initialized and time.monotonic() < deadline:
            time.sleep(0.1)
            shadow.send_init(main).result(timeout=60)
        assert shadow.initialized
        for ts in NEW:
            st, raw = tlegs._round(ts, [])
            trade.update_trade_volumes(main, st)
            shadow.tee(raw, ts)
        legs = shadow.request_legs(timeout=60)
        assert _legs_ahead(legs, NEW[-1]) == {}, "a leg holds the previous run's entries ahead of the new clock"
    finally:
        shadow.stop()


def test_the_legs_held_aside_take_the_run_change_main_applies_to_its_own():
    """The service's own shift of the legs it holds aside, against main's full shift of the same legs: one
    transition, so the legs end where main's would."""
    main = tss._fresh_main()
    main.legs_elsewhere = False
    for ts, fills in zip(OLD, [[(1, 2, 0, 3.0, 100.0, 0)], [(2, 1, 0, 1.5, 101.0, 1)], [], [],
                               [(1, 3, 1, 2.0, 56.0, 1)]]):
        st, _raw = tlegs._round(ts, fills)
        trade.update_trade_volumes(main, st)
    held = {name: copy.deepcopy(getattr(main, name)) for name in trade.LEGS_OWN if hasattr(main, name)}
    assert _legs_ahead(held, 0), "main ran the legs on the old clock"
    _shift(main, OLD_END, 0)
    shifted = trade.shift_kept_legs(
        held, OLD_END, 0, lookback=10800 * S, effective_max_uids=tss._UIDS, book_changes=None)
    for name in trade.LEGS_OWN:
        if name.endswith("_clock") or not hasattr(main, name):
            continue
        assert tsc._plain(shifted.get(name)) == tsc._plain(getattr(main, name)), name
    assert shifted["legs_clock"] == {}, "the legs' clock restarts with the run, as main's does"


def test_a_layout_change_moves_and_clears_the_held_legs_books_as_main_does():
    two = {"classes": [{"name": "A", "books": [0], "market": "a"}, {"name": "B", "books": [1], "market": "b"}]}
    moved = {"classes": [{"name": "A", "books": [1], "market": "a"}, {"name": "B", "books": [0], "market": "b2"}]}
    from taos.im.validator.book_layout import book_changes
    changes = book_changes(two, moved)
    main = tss._fresh_main()
    main.legs_elsewhere = False
    for ts, fills in zip(OLD, [[(1, 2, 0, 3.0, 100.0, 0)], [(2, 1, 1, 1.5, 101.0, 1)], [], [],
                               [(1, 3, 1, 2.0, 56.0, 1)]]):
        st, _raw = tlegs._round(ts, fills)
        trade.update_trade_volumes(main, st)
    held = {name: copy.deepcopy(getattr(main, name)) for name in trade.LEGS_OWN if hasattr(main, name)}
    _shift(main, OLD_END, 0, changes)
    shifted = trade.shift_kept_legs(
        held, OLD_END, 0, lookback=10800 * S, effective_max_uids=tss._UIDS, book_changes=changes)
    for name in trade.LEGS_OWN:
        if name.endswith("_clock") or not hasattr(main, name):
            continue
        assert tsc._plain(shifted.get(name)) == tsc._plain(getattr(main, name)), name
