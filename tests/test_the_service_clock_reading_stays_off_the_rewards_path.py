"""The scoring service's reading of its histories against the clock is taken off the reward's path.

The reading walks every stamp-keyed dict of the replica, so its cost grows with the history rather than the book
count; read with every score it delayed each reward by seconds. A score now ships the last reading, the walk runs
after the scores are sent and at most once per interval, and the first score after a start, a re-INIT or a run
change reads at once, since that is where a history can land on the wrong clock.
"""

from taos.im.validator import scoring_shadow as ss


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _reader(readings):
    calls = []

    def read():
        calls.append(len(calls))
        return readings[min(len(calls) - 1, len(readings) - 1)]

    return read, calls


def test_the_first_score_reads_at_once_and_the_next_ones_ship_the_last_reading():
    clock = FakeClock()
    read, calls = _reader([{"ahead_ns": 0, "history": ""}])
    sc = ss.ServiceClock(read, every_s=60.0, clock=clock)
    assert sc.for_score() == {"ahead_ns": 0, "history": ""}
    assert len(calls) == 1
    sc.after_send()
    for _ in range(5):
        clock.now += 10.0
        assert sc.for_score() == {"ahead_ns": 0, "history": ""}
    assert len(calls) == 1, "no score inside the interval walks the histories"


def test_the_walk_runs_after_the_send_once_the_interval_has_passed():
    clock = FakeClock()
    ahead = {"ahead_ns": 7_200_000_000_000, "history": "inventory_history"}
    read, calls = _reader([{"ahead_ns": 0, "history": ""}, ahead])
    sc = ss.ServiceClock(read, every_s=60.0, clock=clock)
    sc.for_score()
    clock.now += 59.0
    sc.after_send()
    assert len(calls) == 1
    clock.now += 1.0
    assert sc.for_score() == {"ahead_ns": 0, "history": ""}, "the score before the walk ships the last reading"
    assert len(calls) == 1
    sc.after_send()
    assert len(calls) == 2
    assert sc.for_score() == ahead, "the next score ships what the walk found"


def test_a_start_a_reinit_or_a_run_change_reads_at_the_next_score():
    clock = FakeClock()
    ahead = {"ahead_ns": 7_200_000_000_000, "history": "debeta_at_best_hist"}
    read, calls = _reader([{"ahead_ns": 0, "history": ""}, ahead])
    sc = ss.ServiceClock(read, every_s=60.0, clock=clock)
    sc.for_score()
    clock.now += 5.0
    sc.reset()
    assert sc.for_score() == ahead
    assert len(calls) == 2


def test_a_failed_reading_is_not_retried_at_every_score():
    clock = FakeClock()
    read, calls = _reader([None])
    sc = ss.ServiceClock(read, every_s=60.0, clock=clock)
    assert sc.for_score() is None
    for _ in range(3):
        clock.now += 10.0
        sc.after_send()
        assert sc.for_score() is None
    assert len(calls) == 1


def test_the_service_child_uses_it_and_resets_it_where_the_clock_can_move():
    import inspect

    src = inspect.getsource(ss)
    assert "ServiceClock(" in src
    assert '_read_clock()' not in src.split("def _score_and_send", 1)[1].split("def _read_clock", 1)[0], (
        "the score no longer walks the histories before it is sent"
    )
    assert src.count("service_clock.reset()") >= 2, "reset at the INIT and at a run change"
