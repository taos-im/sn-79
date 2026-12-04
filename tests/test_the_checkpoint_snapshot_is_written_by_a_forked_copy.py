# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The checkpoint snapshot is written by a forked copy, so the reward lock is held for the fork, not the pickle.

Each engine checkpoint held the reward lock for the whole pickle, which grows with the state, and the next round
waited that long for scoring. The copy's memory is the structures at the fork, whatever main changes afterwards, so
the snapshot stays the checkpoint's while main goes on; without fork the records are pickled on the loop as before.
"""
import asyncio
import os
import time
from types import SimpleNamespace

import test_scoring_shadow as tss
import test_shadow_snapshot_completeness as tsc
import test_a_resume_to_a_checkpoint_reloads_the_scoring_snapshot as trs
import taos.im.validator.checkpoint_snapshot as cs
import taos.im.validator.scoring_shadow as ss
from taos.im.validator.scoring_shadow import _STRUCT_NAMES, _rebuild_structs
from taos.im.validator.trade import update_trade_volumes

_S = tss._S
T = 6 * _S


def _checkpointed(tmp_path):
    m = trs._main(tmp_path)
    for st in tsc._debeta_rounds(1, 6):
        st.logDir = m.simulation.logDir
        update_trade_volumes(m, st)
    m.simulation_timestamp = T
    trs._engine_checkpoint(m, T)
    m._reward_lock = asyncio.Lock()
    nxt = SimpleNamespace(timestamp=T + _S, logDir=m.simulation.logDir)
    assert cs.mark_if_checkpointed(m, nxt, T, trs.RUN)
    m.simulation_timestamp = T + _S
    return m, nxt


def test_the_lock_is_held_for_the_fork_and_the_copy_holds_the_checkpoints_structures(tmp_path, monkeypatch):
    m, nxt = _checkpointed(tmp_path)
    at_t = {name: tsc._plain(getattr(m, name, {})) for name in _STRUCT_NAMES}
    monkeypatch.setattr(ss, "_SAVE_TEST_DELAY_S", 1.5)   # the copy sleeps before it writes; main does not

    async def _reward():
        async with m._reward_lock:
            t0 = time.monotonic()
            fut = await cs.take_due_snapshot(m, nxt)
            return fut, time.monotonic() - t0

    fut, held = asyncio.run(_reward())
    assert fut is not None, "the snapshot was not started"
    assert held < 1.0, f"the reward lock was held {held:.2f}s: the pickle, not the fork"
    path = cs.snapshot_path(m, trs.RUN, T)
    assert not os.path.exists(path), "the snapshot was written under the lock, not by the copy"
    # main changes a structure right after: the copy must not see it
    uid = 3
    m.kappa_values.setdefault(uid, {})["after_the_fork"] = 1
    t1 = time.monotonic()
    fut.result(timeout=60)
    assert time.monotonic() - t1 >= 1.0, "the copy's delay was not waited for: no copy wrote"
    assert os.path.exists(path)
    snap = cs.load_snapshot(cs.snapshot_path(m, trs.RUN, T))
    rebuilt = _rebuild_structs(snap["parts"])
    for name in _STRUCT_NAMES:
        assert tsc._plain(rebuilt[name]) == at_t[name], f"{name} in the snapshot is not the checkpoint's"
    assert "after_the_fork" not in (rebuilt["kappa_values"].get(uid) or {})


def test_without_fork_the_records_are_pickled_on_the_loop_as_before(tmp_path, monkeypatch):
    m, nxt = _checkpointed(tmp_path)
    monkeypatch.setattr(ss.ForkedWriter, "start", lambda self, tag, write: False)
    threads = []
    import threading

    class _Traced(cs._PlainPickler):
        def dump(self, obj):
            threads.append(threading.current_thread())
            return super().dump(obj)

    monkeypatch.setattr(cs, "_PlainPickler", _Traced)

    async def _reward():
        async with m._reward_lock:
            return threading.current_thread(), await cs.take_due_snapshot(m, nxt)

    loop_thread, fut = asyncio.run(_reward())
    assert fut is not None
    fut.result(timeout=60)
    assert threads and all(t is loop_thread for t in threads), "without fork, every record is pickled on the loop"
    assert cs.load_snapshot(cs.snapshot_path(m, trs.RUN, T))["meta"]["ts"] == T
