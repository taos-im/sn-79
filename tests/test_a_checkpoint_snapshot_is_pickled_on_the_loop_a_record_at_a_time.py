# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""Without fork, a checkpoint snapshot is pickled on the event loop, one record at a time.

The write ran in a thread while the loop went on with the next state's query, and an entry the loop changed in the
middle of its pickle raised "dictionary changed size during iteration": the checkpoint was left without a snapshot.
On the loop each record is pickled whole before any other coroutine runs, and the writer yields between records,
so the loop stays responsive through a write of hundreds of megabytes.
"""
import asyncio
import threading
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


def test_every_record_is_pickled_on_the_loop_while_the_loop_keeps_running(tmp_path, monkeypatch):
    # the on-loop writer is the path without fork (a forked copy writes the snapshot where fork exists)
    monkeypatch.setattr(ss.ForkedWriter, "start", lambda self, tag, write: False)
    m, nxt = _checkpointed(tmp_path)
    at_t = {name: tsc._plain(getattr(m, name, {})) for name in _STRUCT_NAMES}
    threads, progress = [], []

    class _Traced(cs._PlainPickler):
        def dump(self, obj):
            threads.append(threading.current_thread())
            return super().dump(obj)

    monkeypatch.setattr(cs, "_PlainPickler", _Traced)
    uid = 3
    live = m.kappa_values.setdefault(uid, {})

    async def _main():
        done = asyncio.Event()

        async def _query_side():
            # the next state's responses, growing an entry of a structure the snapshot pickles
            n = 0
            while not done.is_set():
                progress.append(len(threads))
                live[f"q{n}"] = n
                n += 1
                await asyncio.sleep(0)
            return n

        async def _reward():
            async with m._reward_lock:
                return await cs.take_due_snapshot(m, nxt)

        side = asyncio.create_task(_query_side())
        fut = await _reward()
        done.set()
        await side
        return threading.current_thread(), fut

    loop_thread, fut = asyncio.run(_main())
    assert fut is not None, "the snapshot was not written"
    fut.result(timeout=60)
    assert threads and all(t is loop_thread for t in threads), "a record was pickled off the loop"
    assert len(set(progress)) > 2, "the loop did not run between the records"
    snap = cs.load_snapshot(cs.snapshot_path(m, trs.RUN, T))
    rebuilt = _rebuild_structs(snap["parts"])
    for name in _STRUCT_NAMES:
        if name != "kappa_values":
            assert tsc._plain(rebuilt[name]) == at_t[name], f"{name} in the snapshot is not the checkpoint's"
