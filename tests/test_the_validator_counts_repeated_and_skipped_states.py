"""The validator counts the states it is handed twice and the simulated seconds it never sees, and publishes both
as gauges that show a validator answering one state behind the engine (a round past the engine's reply timeout:
the engine sends the state again, the validator answers both, and from then on, by a race on each round, it is handed
a state twice and never sees the next). A repeat is still accounted once. Only a forward gap inside a run counts as
skipped: the first state, a run change (the clock falls) and a jump of a minute of states or more do not."""
import inspect
from types import SimpleNamespace

from taos.im.validator import report
from taos.im.validator.trade import history_clock_health, note_state_order

S = 1_000_000_000


def _v(interval=S):
    return SimpleNamespace(simulation=SimpleNamespace(publish_interval=interval))


def _feed(v, seconds):
    return [note_state_order(v, t * S) for t in seconds]


def test_a_repeat_is_counted_and_not_accounted_again():
    v = _v()
    assert _feed(v, [100, 101, 101, 102]) == [True, True, False, True]
    assert v._states_repeated == 1
    assert v._states_skipped == 0


def test_the_seconds_between_two_states_are_counted_as_skipped():
    v = _v()
    _feed(v, [100, 101, 103, 106])
    assert v._states_skipped == 1 + 2
    assert v._states_repeated == 0


def test_the_first_state_a_run_change_and_a_long_jump_count_nothing():
    v = _v()
    _feed(v, [5000, 0, 1, 61, 62])
    assert v._states_skipped == 0
    assert v._states_repeated == 0


def test_with_no_publish_interval_nothing_is_counted_as_skipped():
    v = _v(interval=0)
    _feed(v, [100, 101, 105])
    assert v._states_skipped == 0


def test_the_counters_are_in_the_published_history_clock():
    v = SimpleNamespace(simulation_timestamp=0, _states_repeated=3, _states_skipped=7)
    health = history_clock_health(v)
    assert health["states_repeated"] == 3
    assert health["states_skipped"] == 7
    assert history_clock_health(SimpleNamespace(simulation_timestamp=0))["states_repeated"] == 0


def test_the_report_publishes_both_as_validator_gauges():
    src = inspect.getsource(report)
    block = src[src.index('for _gauge in ("history_stamp_ahead_ns"'):]
    block = block[:block.index(":")]
    assert '"states_repeated"' in block and '"states_skipped"' in block


def test_the_accounting_asks_note_state_order_before_it_counts_a_fill():
    from taos.im.validator import trade

    src = inspect.getsource(trade.update_trade_volumes)
    assert "note_state_order(self, timestamp)" in src
    first_fill_read = src.index("volume_decimals = self.simulation.volumeDecimals")
    assert src.index("note_state_order(self, timestamp)") < first_fill_read
