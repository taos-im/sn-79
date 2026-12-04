# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The scoring child's INIT needs the validator's structures frozen only while it pickles them; the send that follows
waits on the child draining its socket and is most of the INIT's time. send_init pickles every structure, the kept
accounts and the knobs first and resolves its `pickled` future, then sends them on the same executor task, so the
reward path holds the reward lock only until `pickled` resolves, what the child receives is the structures as they
were then, and a frame submitted after it still reaches the child after the whole INIT."""
import inspect
import pickle
import threading
from pathlib import Path

from taos.im.validator import scoring_shadow as ss


def _main():
    from test_scoring_shadow import _S, _fresh_main, _state
    from taos.im.validator.trade import update_trade_volumes

    main = _fresh_main()
    update_trade_volumes(main, _state(1 * _S, [(1, 2, 0, 3.0, 100.0, 0)]))
    main._shadow_applied_ts = 1 * _S
    return main


def _held_sends(monkeypatch):
    """Every frame the INIT sends is recorded, and none goes until the gate opens."""
    sent, gate = [], threading.Event()

    def send(sock, obj):
        gate.wait(30)
        sent.append(obj)

    monkeypatch.setattr(ss, "_send_frame", send)
    return sent, gate


def _shadow():
    from test_scoring_shadow import _S

    return ss.ScoringShadow(parity_ns=5 * _S)


def test_the_structures_are_pickled_before_any_frame_is_sent(monkeypatch):
    main = _main()
    sent, gate = _held_sends(monkeypatch)
    shadow = _shadow()
    try:
        fut = shadow.send_init(main)
        fut.pickled.result(timeout=60)
        assert sent == [] and not fut.done(), "pickling must not wait for the send"
        gate.set()
        fut.result(timeout=60)
    finally:
        gate.set()
        shadow._executor.shutdown(wait=True)
    kinds = [f[0] for f in sent]
    assert kinds.count("init_part") == len(ss._STRUCT_NAMES) and kinds[-1] == "init_done"


def test_the_child_receives_the_structures_and_knobs_as_they_were_when_pickled(monkeypatch):
    main = _main()
    sent, gate = _held_sends(monkeypatch)
    shadow = _shadow()
    step = main.step
    try:
        fut = shadow.send_init(main)
        fut.pickled.result(timeout=60)
        main.trade_volumes["__after_the_lock__"] = {}
        main.step = step + 1000
        gate.set()
        fut.result(timeout=60)
    finally:
        gate.set()
        shadow._executor.shutdown(wait=True)
    parts = {f[1][0]: f[1][1] for f in sent if f[0] == "init_part"}
    assert "__after_the_lock__" not in pickle.loads(parts["trade_volumes"])
    knobs = [f[1][1] for f in sent if f[0] == "init_done"][0]
    assert knobs["step"] == step


def test_a_frame_submitted_after_the_pickling_reaches_the_child_after_the_whole_init(monkeypatch):
    main = _main()
    sent, gate = _held_sends(monkeypatch)
    shadow = _shadow()
    try:
        fut = shadow.send_init(main)
        fut.pickled.result(timeout=60)
        later = shadow._executor.submit(lambda: sent.append(("a_later_state",)))
        gate.set()
        later.result(timeout=60)
    finally:
        gate.set()
        shadow._executor.shutdown(wait=True)
    kinds = [f[0] for f in sent]
    assert kinds.index("a_later_state") == len(kinds) - 1 and "init_done" in kinds


def test_a_failed_pickling_still_releases_the_lock_holder_and_sends_nothing(monkeypatch):
    main = _main()
    sent, gate = _held_sends(monkeypatch)
    gate.set()

    def boom(obj):
        raise RuntimeError("unpicklable")

    monkeypatch.setattr(ss, "dump_plain", boom)
    shadow = _shadow()
    try:
        fut = shadow.send_init(main)
        fut.pickled.result(timeout=60)
        fut.result(timeout=60)
    finally:
        shadow._executor.shutdown(wait=True)
    assert sent == []


def test_an_init_that_is_skipped_resolves_both_futures():
    main = _main()
    shadow = _shadow()
    shadow.cutover_suspended = True
    try:
        fut = shadow.send_init(main)
        assert fut.pickled.done() and fut.done()
    finally:
        shadow._executor.shutdown(wait=True)


def test_the_reward_path_waits_only_for_the_pickling():
    src = (Path(__file__).resolve().parents[1] / "taos" / "im" / "neurons" / "validator.py").read_text()
    call = src[src.index("_shadow.send_init(self)") - 300: src.index("_shadow.send_init(self)") + 200]
    assert ".pickled" in call and "send_init(self).result()" not in call
    assert "pickled" in inspect.getsource(ss.ScoringShadow.send_init)
