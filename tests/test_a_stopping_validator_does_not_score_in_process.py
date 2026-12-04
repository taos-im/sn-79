"""A stopping validator does not fall back to scoring in process (0.6.9, the stop path's second half).

When the scoring service gives no score for an interval, the reward computes it in process under the reward lock,
which is slow at a large state. During a stop that holds the lock the stop save needs, and the stop save's budget runs
out. With the scoring service living through a stop this is the rare case of a service that fails right at the stop;
when it happens, the stopping validator skips that interval's in-process scoring (its scores carry to the restart,
which scores the next interval) and the lock goes to the stop save. Outside a stop nothing changes."""
import inspect

from taos.im.neurons.validator import Validator


def _reward_source():
    return inspect.getsource(Validator._reward)


def test_the_skip_sits_after_the_adoption_and_before_the_in_process_compute():
    src = _reward_source()
    adopt = src.index("_shadow.request_scores(")
    skip = src.index("if adopted is None and getattr(self, '_cleanup_done', False):")
    compute = src.index("if adopted is None or _verify:")
    assert adopt < skip < compute


def test_the_skip_returns_and_says_so():
    src = _reward_source()
    block = src[src.index("if adopted is None and getattr(self, '_cleanup_done', False):"):]
    block = block[:block.index("if adopted is None or _verify:")]
    assert "return" in block
    assert "during the stop" in block, "the log says why this interval was not scored"


def test_outside_a_stop_the_fallback_is_unchanged():
    src = _reward_source()
    compute = src[src.index("if adopted is None or _verify:"):]
    assert "get_rewards(self, pinned_inputs=_pin)" in compute[:2000]
