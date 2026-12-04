"""The live history prune runs when the state clock crosses a minute, the same state for every process that reads the
stream, so main and the scoring child trim at the same moment and a parity read between them never sees a trim. Before,
each process pruned sixty seconds after its own last prune, so two processes with different anchors (a child INITed
or re-anchored at another moment) trimmed at different states and every history read as diverged in between (every
structure for every uid, no pay effect, a full re-INIT)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from test_scoring_shadow import _S, _fresh_main, _state  # noqa: E402
from taos.im.validator.scoring_shadow import compute_parity_components  # noqa: E402
from taos.im.validator.trade import update_trade_volumes  # noqa: E402

MIN = 60 * _S


def _pair_with_anchors(a_ns, b_ns):
    a, b = _fresh_main(), _fresh_main()
    a._last_prune_timestamp, b._last_prune_timestamp = a_ns, b_ns
    return a, b


def test_two_processes_with_different_anchors_prune_at_the_same_minute_crossing():
    a, b = _pair_with_anchors(10 * _S, 40 * _S)
    state = _state(70 * _S, [(1, 2, 0, 3.0, 100.0, 0)])
    update_trade_volumes(a, state)
    update_trade_volumes(b, state)
    assert a._last_prune_timestamp == b._last_prune_timestamp == 70 * _S, "both prune at the first state past the minute"
    assert compute_parity_components(a)["prune"] == compute_parity_components(b)["prune"]


def test_a_state_inside_the_same_minute_prunes_on_neither_side():
    a, b = _pair_with_anchors(10 * _S, 40 * _S)
    state = _state(50 * _S, [(1, 2, 0, 3.0, 100.0, 0)])
    update_trade_volumes(a, state)
    update_trade_volumes(b, state)
    assert a._last_prune_timestamp == 10 * _S and b._last_prune_timestamp == 40 * _S


def test_a_fresh_process_prunes_at_its_first_state_and_then_on_the_minute():
    a = _fresh_main()
    update_trade_volumes(a, _state(130 * _S, [(1, 2, 0, 3.0, 100.0, 0)]))
    assert a._last_prune_timestamp == 130 * _S, "the first state always prunes"
    update_trade_volumes(a, _state(175 * _S, []))
    assert a._last_prune_timestamp == 130 * _S, "the same minute (120 to 180 s) prunes no more"
    update_trade_volumes(a, _state(181 * _S, []))
    assert a._last_prune_timestamp == 181 * _S, "the next minute's first state prunes"


def test_the_histories_match_after_the_shared_prune_whatever_the_anchors():
    a, b = _pair_with_anchors(10 * _S, 40 * _S)
    for ts in (45 * _S, 50 * _S, 70 * _S, 80 * _S):
        state = _state(ts, [(1, 2, 0, 3.0, 100.0, 0), (2, 1, 1, 1.0, 50.0, 1)])
        update_trade_volumes(a, state)
        update_trade_volumes(b, state)
        if ts >= MIN:
            ca, cb = compute_parity_components(a), compute_parity_components(b)
            assert ca == cb, f"parity at {ts // _S} s: {[k for k in ca if ca[k] != cb[k]]}"
