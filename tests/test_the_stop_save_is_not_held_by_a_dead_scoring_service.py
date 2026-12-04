"""A validator's stop writes its stop save within its budget (0.6.9).

pm2 stops a validator with SIGINT to its whole process tree. The scoring service, a child process, took the interrupt
and died, while the scoring-interval reward that had just started waited up to SCORING_PROC_TIMEOUT (45 s) for its
score, holding the reward lock the stop save needs, so the stop save could miss its budget and pm2's kill could come
before any stop save was written. Now the scoring service ignores SIGINT, so it answers through the stop and the
validator stops it in order after the save; a wait for a score ends once the service has exited, not at the timeout;
and a shadow marked closing at the stop is not restarted."""
import inspect
import signal
import threading
import time

from taos.im.validator import cleanup
from taos.im.validator import scoring_shadow as ss


def test_the_scoring_service_ignores_an_interrupt():
    old = signal.getsignal(signal.SIGINT)
    try:
        ss._ignore_interrupt()
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, old)


def test_the_child_ignores_it_before_anything_else():
    src = inspect.getsource(ss._shadow_child_main)
    doc_end = src.index('"""', src.index('"""') + 3) + 3
    first = next(line.strip() for line in src[doc_end:].splitlines()
                 if line.strip() and not line.strip().startswith("#"))
    assert first == "_ignore_interrupt()", first


class _Proc:
    def __init__(self, dies_after):
        self.t0 = time.monotonic()
        self.dies_after = dies_after

    def is_alive(self):
        return time.monotonic() - self.t0 < self.dies_after


def _shadow(dies_after):
    sh = ss.ScoringShadow(child_fn=lambda *a: None)
    sh.initialized = True
    sh._proc = _Proc(dies_after)
    return sh


def test_a_wait_for_a_score_ends_once_the_service_has_exited():
    sh = _shadow(dies_after=0.3)
    t = time.monotonic()
    assert sh.request_scores(5, 5, [], timeout=45.0, eager=True) is None
    assert time.monotonic() - t < 2.0, "an exited service is not waited on for the whole timeout"


def test_a_live_service_still_answers_within_the_timeout():
    sh = _shadow(dies_after=60.0)

    def answer():
        time.sleep(0.4)
        sh._score_futures[5].set_result({"trading": [1.0]})

    threading.Thread(target=answer, daemon=True).start()
    assert sh.request_scores(5, 5, [], timeout=10.0, eager=True) == {"trading": [1.0]}


def test_a_closing_shadow_is_not_restarted():
    sh = _shadow(dies_after=0.0)
    started = []
    sh.start = lambda: started.append(1)
    sh.closing = True
    assert sh.request_scores(5, 5, []) is None
    assert started == [], "a stopping validator does not start a new scoring service"


def test_the_cleanup_marks_the_shadow_closing_before_the_stop_save():
    src = inspect.getsource(cleanup.cleanup)
    assert "closing = True" in src and src.index("closing = True") < src.index("save_on_stop(self)")
