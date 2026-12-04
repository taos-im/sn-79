"""A validator whose chain is unreachable at start retries, then runs on its saved metagraph.

A start that died on the first refused connection left pm2 restarting the validator, without a page, for as long as
its node was down. The rule: retry a few times, then page once and run with syncing disabled on the metagraph saved
after the last sync (taos/common/neurons/chain_start.py); each sync retries the chain, and the first that reaches it
resumes weight setting and resolves the page. Only a simulation validator runs this way.
"""

import os
import pickle
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import bittensor as bt
import pytest

import taos.common.neurons as neurons_mod
from taos.common.neurons import BaseNeuron
from taos.common.neurons.chain_start import connect_with_retries, load_chain_cache, save_chain_cache
from taos.common.neurons.validator import BaseValidatorNeuron

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------------------------------
# chain_start: the connection with retries and the cache.


def test_the_first_connection_that_answers_is_returned():
    calls, sleeps = [], []

    def make():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("[Errno 111] Connection refused")
        return "subtensor"

    got = connect_with_retries(make, attempts=5, first_delay=10.0, max_delay=60.0, sleep=sleeps.append)
    assert got == "subtensor"
    assert len(calls) == 3
    assert sleeps == [10.0, 20.0]


def test_every_attempt_failing_returns_none_after_capped_backoff():
    sleeps = []

    def make():
        raise ConnectionError("[Errno 110] Connection timed out")

    assert connect_with_retries(make, attempts=5, first_delay=10.0, max_delay=30.0, sleep=sleeps.append) is None
    assert sleeps == [10.0, 20.0, 30.0, 30.0], "no sleep after the last attempt, each delay capped"


def test_an_attempt_that_never_answers_is_cut_at_its_timeout():
    def hang():
        time.sleep(2.0)
        return "late"

    t0 = time.time()
    assert connect_with_retries(hang, attempts=2, sleep=lambda s: None, attempt_timeout=0.2) is None
    assert time.time() - t0 < 1.5, "each attempt is bounded, not held for the call's own retries"


def test_the_cache_round_trips_the_metagraph_hyperparameters_block_and_size(tmp_path):
    path = str(tmp_path / "chain_cache.pkl")
    mg = SimpleNamespace(hotkeys=["5A", "5B"], axons=[("1.2.3.4", 8091), ("5.6.7.8", 8091)], n=2)
    save_chain_cache(path, metagraph=mg, hyperparams={"tempo": 360}, block=9607063, max_uids=256)
    got = load_chain_cache(path)
    assert got["metagraph"].hotkeys == ["5A", "5B"]
    assert got["metagraph"].axons[1] == ("5.6.7.8", 8091)
    assert got["hyperparams"] == {"tempo": 360}
    assert got["block"] == 9607063
    assert got["max_uids"] == 256
    assert not os.path.exists(path + ".tmp"), "the write is atomic: no partial file left beside it"


def test_a_synced_metagraph_holding_its_live_subtensor_is_cached(tmp_path):
    path = str(tmp_path / "chain_cache.pkl")
    mg = bt.Metagraph(netuid=79, network="finney", lite=True, sync=False)
    mg.subtensor = threading.Lock()  # a live connection's websocket lock: it cannot be pickled
    save_chain_cache(path, metagraph=mg, hyperparams=None, block=1)
    got = load_chain_cache(path)
    assert got is not None, "the synced metagraph was not written"
    assert getattr(got["metagraph"], "subtensor", None) is None
    assert isinstance(mg.subtensor, type(threading.Lock())), "the live metagraph keeps its subtensor"
    assert not os.path.exists(path + ".tmp")


def test_a_failed_write_leaves_no_partial_file(tmp_path):
    path = str(tmp_path / "chain_cache.pkl")

    class Unpicklable:
        def __reduce__(self):
            raise TypeError("cannot pickle")

    with pytest.raises(TypeError):
        save_chain_cache(path, metagraph=SimpleNamespace(x=Unpicklable()), hyperparams=None, block=1)
    assert not os.path.exists(path + ".tmp")
    assert not os.path.exists(path)


def test_a_missing_or_unreadable_cache_reads_as_none(tmp_path):
    assert load_chain_cache(str(tmp_path / "absent.pkl")) is None
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(b"not a pickle")
    assert load_chain_cache(str(bad)) is None
    wrong = tmp_path / "wrong.pkl"
    wrong.write_bytes(pickle.dumps(["not", "a", "cache"]))
    assert load_chain_cache(str(wrong)) is None


# ---------------------------------------------------------------------------------------------------------------------
# BaseNeuron: the start without its chain, and the sync that brings it back.


class _Neuron(BaseNeuron):
    neuron_type = "ValidatorNeuron"

    def run(self):
        pass

    def resync_metagraph(self):
        self.resynced = True


def _neuron(tmp_path, engine="simulation", cls=_Neuron):
    n = object.__new__(cls)
    n.config = SimpleNamespace(
        engine=engine,
        netuid=79,
        subtensor=SimpleNamespace(chain_endpoint="ws://subtensor.example:9944"),
        neuron=SimpleNamespace(full_path=str(tmp_path), axon_off=False, observe=False),
        alerting=SimpleNamespace(pagerduty=SimpleNamespace(integration_key=None)),
        wallet=SimpleNamespace(name="taos", hotkey="validator"),
    )
    n.wallet = SimpleNamespace(hotkey=SimpleNamespace(ss58_address="5V"))
    n.chain_offline = False
    n.alerts, n.resolved, n.saved, n.restored = [], [], [], []
    n.pagerduty_alert = lambda text, **kw: n.alerts.append((text, kw))
    n.resolve_chain_page = lambda key=None: n.resolved.append(key)
    n.save_state = lambda: n.saved.append(True)
    n._on_chain_restored = lambda: n.restored.append(True)
    n._patch_blocks_since_last_update = lambda st: None
    n._subtensor_lock = threading.Lock()
    return n


def _save_cache(n, hotkeys=("5A", "5V")):
    mg = SimpleNamespace(hotkeys=list(hotkeys), n=len(hotkeys), axons=[("1.2.3.4", 8091)] * len(hotkeys))
    save_chain_cache(n.chain_cache_path(), metagraph=mg, hyperparams={"tempo": 360}, block=9607063, max_uids=256)


def test_a_start_without_the_chain_runs_on_the_saved_metagraph_and_pages_once(tmp_path):
    n = _neuron(tmp_path)
    _save_cache(n)
    n._start_offline()
    assert n.chain_offline is True
    assert n.metagraph.hotkeys == ["5A", "5V"]
    assert n.current_block == 9607063
    assert n.cached_max_uids == 256
    assert len(n.alerts) == 1
    assert n.alerts[0][1]["dedup_key"] == n._chain_dedup_key()
    assert "syncing disabled" in n.alerts[0][0]


def test_a_start_without_the_chain_or_a_saved_metagraph_pages_critical_and_stops(tmp_path):
    n = _neuron(tmp_path)
    with pytest.raises(ConnectionError):
        n._start_offline()
    assert len(n.alerts) == 1 and n.alerts[0][1]["severity"] == "critical"


def test_an_exchange_validator_does_not_run_without_its_chain(tmp_path):
    n = _neuron(tmp_path, engine="exchange")
    _save_cache(n)
    with pytest.raises(ConnectionError):
        n._start_offline()
    assert n.chain_offline is False


def test_a_miner_does_not_run_without_its_chain(tmp_path):
    class _Miner(_Neuron):
        neuron_type = "MinerNeuron"

    n = _neuron(tmp_path, cls=_Miner)
    _save_cache(n)
    with pytest.raises(ConnectionError):
        n._start_offline()
    assert n.chain_offline is False


def test_offline_the_chain_reads_are_skipped(tmp_path, monkeypatch):
    n = _neuron(tmp_path)
    _save_cache(n)
    n._start_offline()
    n.subtensor = None
    monkeypatch.setattr(neurons_mod, "get_subnet_hyperparameters", lambda *a: pytest.fail("read the chain offline"))
    n.check_registered()
    assert n.update_block() is False
    n.update_hyperparams()
    assert n.hyperparams == {"tempo": 360}


def test_an_offline_start_whose_state_lists_other_hotkeys_pages_critical_and_stops(tmp_path):
    n = _neuron(tmp_path)
    _save_cache(n, hotkeys=("5A", "5V"))
    n._start_offline()
    n.verify_offline_hotkeys(["5A", "5V"])
    with pytest.raises(RuntimeError):
        n.verify_offline_hotkeys(["5B", "5V"])
    assert n.alerts[-1][1]["severity"] == "critical"


def test_the_state_load_checks_the_hotkeys_of_an_offline_start():
    src = (REPO / "taos/im/validator/persistence.py").read_text()
    i = src.index('self.hotkeys = validator_state["hotkeys"]')
    assert "verify_offline_hotkeys(self.hotkeys)" in src[i:i + 400]


def test_an_offline_sync_whose_reconnect_fails_saves_state_and_touches_no_chain(tmp_path):
    n = _neuron(tmp_path)
    _save_cache(n)
    n._start_offline()
    n.subtensor = None

    def refuse():
        raise ConnectionError("[Errno 111] Connection refused")

    n._make_subtensor = refuse
    n.sync(save_state=True)
    assert n.chain_offline is True
    assert n.saved == [True]
    assert n.resolved == []


def test_an_offline_sync_whose_reconnect_succeeds_resumes_and_resolves_the_page(tmp_path, monkeypatch):
    n = _neuron(tmp_path)
    _save_cache(n)
    n._start_offline()
    n.subtensor = None
    chain = SimpleNamespace(chain_endpoint="ws://subtensor.example:9944", block=9607100,
                            is_hotkey_registered=lambda **kw: True)
    n._make_subtensor = lambda: chain
    monkeypatch.setattr(neurons_mod, "get_subnet_hyperparameters", lambda st, netuid: {"tempo": 361})
    n.should_sync_metagraph = lambda: True
    n.should_set_weights = lambda: False
    n.sync(save_state=False)
    assert n.chain_offline is False
    assert n.subtensor is chain
    assert n.resolved == [None]
    assert n.restored == [True], "what the start could not do (the axon) is redone"
    assert getattr(n, "resynced", False)
    assert n.current_block == 9607100
    assert load_chain_cache(n.chain_cache_path())["block"] == 9607100, "the sync wrote a fresh cache"


def test_a_flapping_chain_stays_offline_until_every_connection_answers(tmp_path):
    n = _neuron(tmp_path)
    _save_cache(n)
    n._start_offline()
    n.subtensor = None
    primary = SimpleNamespace(chain_endpoint="ws://subtensor.example:9944")
    n._make_subtensor = lambda: primary

    def refuse():
        raise ConnectionError("refused")

    assert n.reconnect_chain(make_extra=refuse) == (False, None)
    assert n.chain_offline is True and n.subtensor is None and n.resolved == []
    maintenance = SimpleNamespace(chain_endpoint="ws://subtensor.example:9944")
    assert n.reconnect_chain(make_extra=lambda: maintenance) == (True, maintenance)
    assert n.chain_offline is False and n.subtensor is primary and n.resolved == [None]


def test_offline_past_its_bound_it_pages_critical_once(tmp_path):
    n = _neuron(tmp_path)
    _save_cache(n)
    n._start_offline()
    n.chain_offline_since = time.time() - n.CHAIN_OFFLINE_MAX_S - 60
    n._make_subtensor = lambda: (_ for _ in ()).throw(ConnectionError("refused"))
    n.reconnect_chain()
    n.reconnect_chain()
    stale = [a for a in n.alerts if a[1].get("dedup_key", "").endswith(":stale")]
    assert len(stale) == 1 and stale[0][1]["severity"] == "critical"


def test_the_page_keys_name_the_engine_and_netuid_and_a_failed_sync_has_its_own(tmp_path):
    sim = _neuron(tmp_path)
    xch = _neuron(tmp_path, engine="exchange")
    assert sim._chain_dedup_key() != xch._chain_dedup_key()
    assert ":simulation:79:" in sim._chain_dedup_key()
    assert sim._sync_dedup_key() != sim._chain_dedup_key()


def test_a_background_call_does_not_hold_the_caller(tmp_path):
    n = _neuron(tmp_path)
    done = threading.Event()

    def slow():
        time.sleep(0.5)
        done.set()

    t0 = time.time()
    n._in_background(slow)
    assert time.time() - t0 < 0.2
    assert done.wait(2.0)


def test_the_cache_carries_the_subnets_size(tmp_path):
    n = _neuron(tmp_path)
    n.metagraph = SimpleNamespace(hotkeys=["5A"], n=1)
    n.subnet_info = SimpleNamespace(max_uids=256)
    n.save_chain_cache()
    assert load_chain_cache(n.chain_cache_path())["max_uids"] == 256


# ---------------------------------------------------------------------------------------------------------------------
# BaseValidatorNeuron and the im validator.


class _Validator(BaseValidatorNeuron):
    def run(self):
        pass

    def resync_metagraph(self):
        pass

    def handle_deregistration(self, uid):
        pass


def test_the_start_line_reads_no_stake_offline():
    v = object.__new__(_Validator)
    v.subtensor = None
    assert v._alpha_stake_text() == "unknown (chain offline)"


def test_the_axon_is_served_once_the_chain_answers_again():
    v = object.__new__(_Validator)
    v.config = SimpleNamespace(neuron=SimpleNamespace(axon_off=False, observe=False))
    served = []
    v.serve_axon = lambda: served.append(True)
    v._on_chain_restored()
    assert served == [True]


def test_the_metagraph_worker_takes_the_configured_endpoint():
    src = (REPO / "taos/im/neurons/validator.py").read_text()
    i = src.index("self._mg_worker = MetagraphSyncWorker(")
    assert "self.config.subtensor.chain_endpoint" in src[i:i + 200]
    assert "self.subtensor.chain_endpoint" not in src[i:i + 200]


# ---------------------------------------------------------------------------------------------------------------------
# Follow-ups: the stale page resolved, miners as before, the cache only where it is used, the bound a setting.


def test_a_reconnect_after_the_stale_page_resolves_it_too(tmp_path):
    n = _neuron(tmp_path)
    _save_cache(n)
    n._start_offline()
    n.chain_offline_since = time.time() - n.CHAIN_OFFLINE_MAX_S - 60
    n._make_subtensor = lambda: (_ for _ in ()).throw(ConnectionError("refused"))
    n.reconnect_chain()
    n._make_subtensor = lambda: SimpleNamespace(chain_endpoint="ws://subtensor.example:9944")
    assert n.reconnect_chain()[0] is True
    assert None in n.resolved, "the start's page"
    assert n._chain_dedup_key() + ":stale" in n.resolved, "the stale page"


def test_a_miner_makes_one_attempt_at_start_as_before(tmp_path):
    class _Miner(_Neuron):
        neuron_type = "MinerNeuron"

    assert _neuron(tmp_path, cls=_Miner)._chain_connect_attempts() == 1
    assert _neuron(tmp_path)._chain_connect_attempts() == _Neuron.CHAIN_CONNECT_ATTEMPTS
    assert _neuron(tmp_path, engine="exchange")._chain_connect_attempts() == _Neuron.CHAIN_CONNECT_ATTEMPTS


def test_only_a_neuron_that_can_run_offline_writes_the_cache(tmp_path):
    class _Miner(_Neuron):
        neuron_type = "MinerNeuron"

    m = _neuron(tmp_path, cls=_Miner)
    m.metagraph = SimpleNamespace(hotkeys=["5A"], n=1)
    m.save_chain_cache()
    assert not os.path.exists(m.chain_cache_path())


def test_the_attempt_bound_is_a_setting(monkeypatch):
    import importlib

    monkeypatch.setenv("CHAIN_CONNECT_ATTEMPT_TIMEOUT_S", "45")
    mod = importlib.reload(neurons_mod)
    try:
        assert mod.BaseNeuron.CHAIN_CONNECT_ATTEMPT_TIMEOUT == 45.0
    finally:
        monkeypatch.delenv("CHAIN_CONNECT_ATTEMPT_TIMEOUT_S")
        importlib.reload(neurons_mod)


def test_an_online_sync_rebuilds_a_missing_maintenance_connection():
    src = (REPO / "taos/im/neurons/validator.py").read_text()
    i = src.index("def _sync_and_check(")
    body = src[i:i + 3000]
    assert "if do_sync and self.maintenance_subtensor is None:" in body
    assert body.index("self.maintenance_subtensor is None") < body.index("primary, self.subtensor = self.subtensor")


def test_the_sync_page_is_resolved_off_the_event_loop():
    src = (REPO / "taos/im/neurons/validator.py").read_text()
    i = src.index("async def _maintain(")
    body = src[i:i + 4000]
    assert "run_in_executor(\n                            self.maintenance_executor, self.resolve_chain_page, self._sync_dedup_key())" in body
