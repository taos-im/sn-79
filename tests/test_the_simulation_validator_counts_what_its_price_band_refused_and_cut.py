# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The simulation's price band is counted on the notices the validator forwards.

The simulation engine refuses a miner's crossing limit whose every opposite level lies beyond the price band with the
reason PRICE_BAND on its placement answer, and cancels a band-cut leftover with a cancellation notice carrying the same
message. The validator counts both as each batch of notices arrives, from the first batch, so a 0.6.9 validator
publishes zeros measured rather than 'not measured': price_band_sim_refusals and price_band_sim_cuts, beside the
exchange's totals, which a simulation engine never sends. Both sets are published as gauges."""
import os
from types import SimpleNamespace

from taos.im.validator import price_band as pb

DEV = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _notice(event):
    return SimpleNamespace(event=event)


def _placement(kind="ERDPOL", message="PRICE_BAND"):
    return {"y": kind, "a": 7, "b": 3, "m": message}


def _cancels(*messages):
    return {"y": "RDCO", "b": 3, "c": [{"y": "RDCO1", "o": i, "u": True, "m": m} for i, m in enumerate(messages)]}


def test_a_band_refusal_and_a_band_cut_cancel_are_counted_from_the_forwarded_notices():
    engine = SimpleNamespace()
    pb.count_notices(engine, [_notice(_placement()), _notice(_placement("ERDPOM")),
                              _notice(_placement(message="INSUFFICIENT_BALANCE")), _notice(_placement("RDPOL")),
                              _notice(_cancels("PRICE_BAND", "", "PRICE_BAND")), _notice(_cancels(""))])
    assert pb.health(engine) == {"sim_refusals": 2, "sim_cuts": 2}
    pb.count_notices(engine, [_notice(_placement())])
    assert pb.health(engine) == {"sim_refusals": 3, "sim_cuts": 2}, "the totals run on; reading resets none"


def test_the_first_batch_of_notices_starts_the_totals_at_zero_measured():
    engine = SimpleNamespace()
    pb.count_notices(engine, [])
    assert pb.health(engine) == {"sim_refusals": 0, "sim_cuts": 0}
    assert pb.health(SimpleNamespace()) is None, "a validator that forwarded no notices yet has nothing to publish"
    assert pb.gauge_name("sim_refusals") == "price_band_sim_refusals"
    assert pb.gauge_name("sim_cuts") == "price_band_sim_cuts"


def test_event_models_and_wire_dicts_count_alike_and_a_malformed_notice_costs_that_notice_only():
    engine = SimpleNamespace()
    model = SimpleNamespace(y="ERDPOL", m="PRICE_BAND")
    cancel_model = SimpleNamespace(y="ERDCO", c=[SimpleNamespace(m="PRICE_BAND"), None])
    pb.count_notices(engine, [model, _notice(cancel_model), None, "x", _notice({"y": "ET"}), _notice({"y": "RDCO", "c": None})])
    assert pb.health(engine) == {"sim_refusals": 1, "sim_cuts": 1}
    pb.count_notices(None, [model])


def test_both_sets_publish_side_by_side_when_an_engine_sends_both():
    engine = SimpleNamespace()
    pb.count(engine, {"band": [{"k": "close"}], "rejects": [{"m": "PRICE_BAND"}]})
    pb.count_notices(engine, [_notice(_placement())])
    assert pb.health(engine) == {"cuts": 1, "cut_closes": 1, "refusals": 1, "sim_refusals": 1, "sim_cuts": 0}


def test_the_validator_counts_the_notices_it_forwards_before_sending_them():
    validator = open(os.path.join(DEV, "taos/im/neurons/validator.py")).read()
    hook = validator.index("price_band.count_notices(")
    assert hook < validator.index("await notify(self, notices)", hook) < hook + 600, "counted right before the forward"
