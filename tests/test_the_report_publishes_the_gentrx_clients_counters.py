# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The reporting service publishes the GenTRX client's own side as client_* gauges of the gentrx_gauges family: the
gradient server's health, the failed checks, the transport's sends, drops and retries, and the age of the last scores.
The validator passes them beside the training stats; a stopped or unreachable gradient server is then readable from
the registry, not only from the client's log."""
import os
import types

from prometheus_client import CollectorRegistry, Gauge, generate_latest

from taos.im.validator import report as rp

_TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = ['wallet', 'netuid', 'sim_id']


def _service(client):
    r = object.__new__(rp.ReportingService)
    reg = CollectorRegistry()
    r.registry_gentrx = reg
    r.prometheus_gentrx_gauges = Gauge('gentrx_gauges', 'x', L + ['gentrx_gauge_name'], registry=reg)
    r.prometheus_gentrx_miner_scores = Gauge('gentrx_miner_scores', 'x', L + ['uid'], registry=reg)
    r.prometheus_gentrx_training = Gauge('gentrx_training', 'x', L + ['stat'], registry=reg)
    for n in ('score_own', 'score_held', 'score', 'accepted', 'overfitting', 'rollback_winner', 'grad_norm'):
        setattr(r, f'prometheus_gentrx_miner_{n}', Gauge(f'gentrx_miner_{n}', 'x', L + ['uid'], registry=reg))
    r.wallet = types.SimpleNamespace(hotkey=types.SimpleNamespace(ss58_address='5E'))
    r.config = types.SimpleNamespace(netuid=79)
    r.simulation = types.SimpleNamespace(simulation_id='20261210_1600')
    r.validator_config = {'scoring': {'gentrx_simulation_share': 0.05}}
    r.gentrx_scores, r.gentrx_enabled, r.gentrx_training, r.gentrx_scores_detailed, r.gentrx_config = {}, True, {}, {}, {}
    r.gentrx_client = client
    return r, reg


def _gauges(reg):
    out = {}
    for line in generate_latest(reg).decode().splitlines():
        if line.startswith('gentrx_gauges{'):
            name = line.split('gentrx_gauge_name="', 1)[1].split('"', 1)[0]
            out[name] = float(line.rsplit(' ', 1)[1])
    return out


def test_the_clients_counters_are_published_as_client_gauges_beside_the_pools():
    r, reg = _service({"health_ok": 0, "health_failures_total": 3, "tx_sends_total": 120, "tx_drops": 0,
                       "tx_retries_total": 2, "tx_queue": 1, "scores_age_s": 540.5, "last_score_round_seen": 383904})
    rp.publish_gentrx_gauges(r)
    g = _gauges(reg)
    assert g["enabled"] == 1.0 and g["simulation_share"] == 0.05
    assert g["client_health_ok"] == 0.0 and g["client_health_failures_total"] == 3.0
    assert g["client_tx_sends_total"] == 120.0 and g["client_tx_drops"] == 0.0 and g["client_tx_retries_total"] == 2.0
    assert g["client_scores_age_s"] == 540.5 and g["client_last_score_round_seen"] == 383904.0


def test_no_client_and_a_none_value_publish_nothing_of_theirs():
    r, reg = _service({})
    rp.publish_gentrx_gauges(r)
    assert not [k for k in _gauges(reg) if k.startswith("client_")]
    r, reg = _service({"health_ok": None, "tx_drops": 4})
    rp.publish_gentrx_gauges(r)
    g = _gauges(reg)
    assert "client_health_ok" not in g and g["client_tx_drops"] == 4.0


def test_the_validator_passes_the_clients_stats_and_the_report_reads_them():
    v = open(os.path.join(_TREE, "taos", "im", "neurons", "validator.py")).read()
    assert "'gentrx_client': self._gentrx.get_client_stats() if self._gentrx is not None else {}," in v
    s = open(os.path.join(_TREE, "taos", "im", "validator", "report.py")).read()
    assert "self.gentrx_client = data.get('gentrx_client', {})" in s
