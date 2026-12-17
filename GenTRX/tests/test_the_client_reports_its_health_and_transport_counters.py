"""The validator's GenTRX client reports its own side for the validator's gauges: the gradient server's health as
last checked and the checks that failed, the state transport's sends, drops and retries, and the age of the last
scores received. Before this, a stopped or unreachable gradient server left only log lines behind."""
import asyncio

from GenTRX.src.service import GenTRXService
from GenTRX.src.state_packager import StatePackager

DEAD = "http://127.0.0.1:9/gentrx"


def _service():
    return GenTRXService(packager=StatePackager(), gradient_server_url=DEAD)


def _stop(s):
    s._tx_stop.set()
    s._tx_thread.join(timeout=2.0)


def test_the_counters_start_at_zero_with_the_health_unchecked_and_no_scores():
    s = _service()
    try:
        st = s.get_client_stats()
        assert st["health_ok"] == -1 and st["health_failures_total"] == 0
        assert st["tx_sends_total"] == 0 and st["tx_drops"] == 0 and st["tx_retries_total"] == 0
        assert st["tx_queue"] == 0 and st["scores_age_s"] == -1 and st["last_score_round_seen"] == -1
    finally:
        _stop(s)


def test_a_failed_health_check_counts_and_reads_as_failed():
    s = _service()
    try:
        s._last_health_check = 0.0
        asyncio.run(s._check_health())
        st = s.get_client_stats()
        assert st["health_ok"] == 0 and st["health_failures_total"] == 1
        s._last_health_check = 0.0
        asyncio.run(s._check_health())
        assert s.get_client_stats()["health_failures_total"] == 2
    finally:
        _stop(s)


def test_received_scores_date_the_stats():
    s = _service()
    try:
        s.receive_scores({"round": 5, "scores": {"3": {"score": 0.4, "accepted": True}}, "aggregation": {"round": 5}})
        st = s.get_client_stats()
        assert 0 <= st["scores_age_s"] < 5
        assert s.get_training_stats()["round"] == 5
    finally:
        _stop(s)
