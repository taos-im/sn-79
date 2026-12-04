# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The scoring service writes the validator's save from a forked copy of itself, so the write leaves its frame loop:
the service goes on applying states and scoring boundaries while the copy pickles and writes, and reports save_done
when the copy exits, polled at the loop's bottom. The copy sees the replica as it was at the fork (copy-on-write), so
the file is the snapshot point whatever the service applies after it. A failed write reports save_err; a save that
comes due while a write runs waits for it; where fork is not available the service writes in its loop as before."""
import os
import time

import pytest

from taos.im.validator import scoring_shadow as ss

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="the forked writer needs os.fork")


def _wait(writer, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        done = writer.poll()
        if done is not None:
            return done
        time.sleep(0.01)
    raise AssertionError("the writer never finished")


def test_the_writer_returns_at_once_and_reports_the_bytes_when_the_copy_exits(tmp_path):
    writer = ss.ForkedWriter()
    path = tmp_path / "save.bin"

    def slow_write():
        time.sleep(0.5)
        path.write_bytes(b"x" * 1234)
        return 1234

    t0 = time.monotonic()
    assert writer.start(7, slow_write)
    assert time.monotonic() - t0 < 0.3, "start must not wait for the write"
    assert writer.busy and writer.poll() is None
    tag, ok, nbytes, secs = _wait(writer)
    assert (tag, ok, nbytes) == (7, True, 1234) and secs >= 0.4
    assert path.read_bytes() == b"x" * 1234 and not writer.busy


def test_the_copy_writes_the_state_as_it_was_at_the_fork(tmp_path):
    writer = ss.ForkedWriter()
    state = {"applied": [1, 2, 3]}
    path = tmp_path / "save.txt"

    def write():
        time.sleep(0.3)
        path.write_text(repr(state["applied"]))
        return 1

    assert writer.start(1, write)
    state["applied"].append(4)
    _wait(writer)
    assert path.read_text() == "[1, 2, 3]"


def test_a_failed_write_is_reported_with_its_reason_and_a_second_start_waits():
    writer = ss.ForkedWriter()

    def fail():
        time.sleep(0.2)
        raise OSError("disk full")

    assert writer.start(3, fail)
    assert not writer.start(4, lambda: 0), "one write at a time"
    tag, ok, message, _ = _wait(writer)
    assert tag == 3 and not ok and "disk full" in message


def test_without_fork_the_writer_declines_and_the_caller_writes_in_its_loop(monkeypatch):
    monkeypatch.delattr(os, "fork")
    writer = ss.ForkedWriter()
    assert not writer.start(1, lambda: 0) and not writer.busy


def test_the_child_scores_a_boundary_while_its_save_is_written(tmp_path, monkeypatch):
    """The real service: a save of the state before a boundary is asked, so the write starts at once, and the
    boundary's score reaches main before the save's done."""
    from test_scoring_shadow import _S, _fresh_main, _light_fields, _raw_state, _state

    from taos.im.validator.scoring_shadow import ScoringShadow
    from taos.im.validator.trade import update_trade_volumes

    monkeypatch.setenv("SHADOW_SAVE_TEST_DELAY_S", "2.0")
    main = _fresh_main()
    update_trade_volumes(main, _state(1 * _S, [(1, 2, 0, 3.0, 100.0, 0)]))
    main._shadow_applied_ts = 1 * _S
    shadow = ScoringShadow(parity_ns=5 * _S)
    shadow.start()
    try:
        shadow.send_init(main).result(timeout=60)
        for ts, trades in [(2 * _S, [(2, 1, 0, 1.5, 101.0, 1)]), (3 * _S, []), (4 * _S, [])]:
            update_trade_volumes(main, _state(ts, trades))
            shadow.tee(_raw_state(ts, trades), ts)
        req = shadow.request_save(str(tmp_path / "validator_state.mp"), dict(_light_fields(), simulation_timestamp=4 * _S))
        assert req is not None
        expect_ts, fut = req
        boundary = (5 * _S, [(1, 3, 1, 2.0, 56.0, 1)])
        update_trade_volumes(main, _state(*boundary))
        shadow.tee(_raw_state(*boundary), 5 * _S)
        shadow.tee_score_inputs(5 * _S, 5 * _S, [], {}, {})
        scored = None
        deadline = time.monotonic() + 30
        while scored is None and time.monotonic() < deadline:
            scored = shadow.request_scores(5 * _S, 5 * _S, [], eager=True, timeout=1)
        assert scored is not None
        assert not fut.done(), "the boundary was scored while the save was still being written"
        result = fut.result(timeout=60)
        assert result is not None and result[0] == (tmp_path / "validator_state.mp").stat().st_size
    finally:
        shadow.stop()
