"""One mechanism for the simulation and the venues: the simulation validator, which sets the weights,
blends its own trading scores with the exchange validator's per-uid venue scores, final = (1 - s) x simulation +
s x venue per uid, renormalised, with s a published share that defaults to 0 (nothing changes); the venue vector is
read from the exchange validator's metrics with its round, block and time, and when it is missing or older than a
bound the validator falls back to its own weights with a flag, so a stopped exchange validator neither zeroes nor
freezes the venue's miners."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from types import SimpleNamespace

import pytest
import torch

os.environ.setdefault("BT_NO_PARSE_CLI_ARGS", "false")

from taos.im.validator import venue_combine as vc  # noqa: E402

SIM = torch.tensor([4.0, 0.0, 1.0, 3.0, 2.0])
VENUE = {"uids": {0: 0.0, 1: 0.5, 2: 0.5}, "round": 42, "block": 1000, "ts": 1_700_000_000.0}


def _blend(share, venue=VENUE, now=1_700_000_100.0, max_age_s=900.0):
    return vc.combine_trading_scores(SIM, venue, share=share, now=now, max_age_s=max_age_s)


def test_a_zero_share_leaves_the_simulation_scores_untouched():
    out, info = _blend(0.0)
    assert torch.equal(out, SIM) and info["share"] == 0.0 and info["fallback"] is False and info["used"] is False


def test_the_blend_is_the_two_halves_normalised_each_then_scaled_back_to_the_simulations_sum():
    out, info = _blend(0.4)
    sim_n = SIM / SIM.sum()
    venue_n = torch.tensor([0.0, 0.5, 0.5, 0.0, 0.0])
    expected = (0.6 * sim_n + 0.4 * venue_n) * SIM.sum()
    assert torch.allclose(out, expected) and info["used"] is True and info["fallback"] is False
    assert abs(float(out.sum()) - float(SIM.sum())) < 1e-6, "the vector keeps the simulation's mass"
    assert float(out[1]) > 0, "a uid the venue pays and the simulation does not is paid the venue's share"


def test_a_missing_venue_vector_falls_back_to_the_simulation_with_the_flag():
    out, info = _blend(0.4, venue=None)
    assert torch.equal(out, SIM) and info["fallback"] is True and info["reason"] == "missing"


def test_a_stale_venue_vector_falls_back_with_its_age_in_the_flag():
    out, info = _blend(0.4, now=1_700_000_000.0 + 901.0)
    assert torch.equal(out, SIM) and info["fallback"] is True and info["reason"] == "stale" and info["age_s"] == 901.0


def test_an_empty_or_unnormalisable_venue_vector_falls_back():
    out, info = _blend(0.4, venue={"uids": {0: 0.0, 1: 0.0}, "round": 1, "block": 1, "ts": 1_700_000_000.0})
    assert torch.equal(out, SIM) and info["fallback"] is True and info["reason"] == "empty"


def test_uids_beyond_the_metagraph_are_dropped_and_absent_ones_read_zero():
    out, _ = _blend(1.0, venue={"uids": {2: 1.0, 9: 5.0}, "round": 1, "block": 1, "ts": 1_700_000_000.0})
    assert torch.allclose(out, torch.tensor([0.0, 0.0, float(SIM.sum()), 0.0, 0.0]))


def test_the_share_is_clamped_to_the_unit_interval():
    out_hi, info_hi = _blend(1.5)
    out_lo, _ = _blend(-0.2)
    assert info_hi["share"] == 1.0 and torch.equal(out_lo, SIM)
    assert torch.allclose(out_hi, torch.tensor([0.0, 0.5, 0.5, 0.0, 0.0]) * SIM.sum())


L = 'wallet="w",netuid="79",sim_id="s"'
METRICS = f"""# HELP miner_gauges Gauge summaries for miner-related metrics.
miner_gauges{{{L},agent_id="0",miner_gauge_name="venue_score"}} 0.0
miner_gauges{{{L},agent_id="1",miner_gauge_name="venue_score"}} 0.5
miner_gauges{{{L},agent_id="2",miner_gauge_name="venue_score"}} 0.5
miner_gauges{{{L},agent_id="7",miner_gauge_name="something_else"}} 9
# HELP validator_gauges Gauge summaries for validator-related metrics.
validator_gauges{{{L},validator_gauge_name="venue_score_round"}} 42
validator_gauges{{{L},validator_gauge_name="venue_score_block"}} 1000
validator_gauges{{{L},validator_gauge_name="venue_score_ts"}} 1700000000
validator_gauges{{{L},validator_gauge_name="other"}} 1
"""


def test_the_reader_parses_the_exchange_validators_series():
    v = vc.parse_venue_scores(METRICS)
    assert v == {"uids": {0: 0.0, 1: 0.5, 2: 0.5}, "round": 42, "block": 1000, "ts": 1_700_000_000.0}


def test_the_reader_returns_none_when_the_series_is_absent():
    assert vc.parse_venue_scores("# nothing here\nother_metric 1\n") is None
    assert vc.parse_venue_scores(METRICS.replace('validator_gauge_name="venue_score_ts"', 'validator_gauge_name="x"')) is None, "no stamp, no vector"


def _validator(share, venue, now=1_700_000_100.0):
    scoring = SimpleNamespace(venue_share=share, venue_max_age_s=900.0, venue_scores_url="http://x/metrics")
    return SimpleNamespace(config=SimpleNamespace(scoring=scoring), _venue_scores=venue, _venue_now=lambda: now)


def test_the_weight_path_applies_the_blend_and_records_the_info_for_the_gauges():
    v = _validator(0.4, VENUE)
    out = vc.apply_to_trading_scores(v, SIM)
    assert float(out[1]) > 0 and v.venue_combine_info["used"] is True and v.venue_combine_info["share"] == 0.4
    v0 = _validator(0.0, VENUE)
    assert torch.equal(vc.apply_to_trading_scores(v0, SIM), SIM) and v0.venue_combine_info["used"] is False


def test_the_weight_path_without_a_url_reads_nothing_and_changes_nothing():
    v = _validator(0.4, VENUE)
    v.config.scoring.venue_scores_url = ""
    assert torch.equal(vc.apply_to_trading_scores(v, SIM), SIM) and v.venue_combine_info["fallback"] is False


@pytest.mark.parametrize("dial, default", [("venue_share", 0.0), ("venue_max_age_s", 900.0), ("venue_scores_url", "")])
def test_the_dials_ship_with_the_share_at_zero(dial, default):
    import argparse
    from taos.im.config import add_im_validator_args
    parser = argparse.ArgumentParser()
    add_im_validator_args(None, parser)
    assert parser.get_default(f"scoring.{dial}") == default


def test_set_weights_refreshes_the_venue_vector_before_preparing_the_weights(monkeypatch):
    from taos.common.neurons.validator import BaseValidatorNeuron
    calls = []
    monkeypatch.setattr(vc, "refresh_venue_scores", lambda v: calls.append("refresh"))
    me = SimpleNamespace(
        config=SimpleNamespace(neuron=SimpleNamespace(observe=False), netuid=79, engine="simulation",
                               scoring=SimpleNamespace(venue_share=0.4, venue_scores_url="http://x/metrics", venue_max_age_s=900.0)),
        hyperparams=SimpleNamespace(commit_reveal_weights_enabled=False), wallet=object(), spec_version=50,
        subtensor=SimpleNamespace(set_weights=lambda **kw: (True, "ok")),
        prepare_weights=lambda: (calls.append("prepare") or ([0, 1], [0.5, 0.5])),
    )
    BaseValidatorNeuron.set_weights(me)
    assert calls == ["refresh", "prepare"], "the vector is read before the weights are built from it"


def test_the_venue_gauges_name_the_share_the_use_the_fallback_and_the_age():
    from taos.im.validator.report import publish_venue_gauges
    coll = object()
    me = SimpleNamespace(prometheus_validator_gauges=coll,
                         venue_combine_info={"share": 0.4, "used": True, "fallback": False, "reason": None, "age_s": 12.5, "round": 42, "block": 1000})
    updates = []
    publish_venue_gauges(me, updates, "wallet", 79, "sim")
    rows = {u[5]: u[1] for u in updates}
    assert all(u[0] is coll and u[2:5] == ("wallet", 79, "sim") for u in updates)
    assert rows == {"venue_share": 0.4, "venue_used": 1.0, "venue_fallback": 0.0, "venue_age_s": 12.5, "venue_round": 42.0}
    me.venue_combine_info = {"share": 0.4, "used": False, "fallback": True, "reason": "stale", "age_s": 1200.0, "round": 41, "block": 999}
    updates = []
    publish_venue_gauges(me, updates, "wallet", 79, "sim")
    rows = {u[5]: u[1] for u in updates}
    assert rows["venue_fallback"] == 1.0 and rows["venue_used"] == 0.0 and rows["venue_age_s"] == 1200.0
    me.venue_combine_info = None
    updates = []
    publish_venue_gauges(me, updates, "wallet", 79, "sim")
    assert {u[5]: u[1] for u in updates} == {"venue_share": 0.0, "venue_used": 0.0, "venue_fallback": 0.0}, "before any weight cycle: the share alone, at its default"


def test_the_published_scoring_dials_name_the_venue_share():
    from test_the_neuron_info_series_stays_under_the_store_label_cap import _scoring_keys
    assert "venue_share" in set(_scoring_keys())
