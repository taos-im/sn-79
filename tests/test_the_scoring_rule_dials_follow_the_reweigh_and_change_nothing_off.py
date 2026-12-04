# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""Candidate scoring rules as de-beta dials. Three ship on: the markout-quality floor at 0.15, the t gate at two
standard errors and the self-normalising shrink the gate reads from; the other five ship off.

On the making half, a uid's making credit in a class can be reduced by its negative inventory alpha there
(making_alpha_offset, optionally only in named classes), by its negative mark-to-market (making_pnl_penalty), and can
be withheld below a markout-quality floor (making_quality_floor). On the skill half, a uid's positive net alpha can be
shrunk by its estimation noise (skill_shrink, empirical Bayes or self-normalising, to a power), withheld below a
t-statistic (skill_min_t), or withheld unless its alpha was positive at the end of each of the previous windows
(skill_persist_windows). Every rule reads one uid at a time; none reads an owner. With every dial off, the scores and
the paid shares are the ones the validator paid before the dials existed, to the last digit.
"""
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_both_shrinkage_forms_are_published_beside_the_present_skill import _validator  # noqa: E402
from taos.im.config import debeta_defaults  # noqa: E402
from taos.im.validator import reward  # noqa: E402

DIALS_OFF = {
    "making_alpha_offset": 0.0,
    "making_alpha_offset_classes": "",
    "making_pnl_penalty": 0.0,
    "making_quality_floor": 0.0,
    "skill_shrink": "off",
    "skill_shrink_power": 1.0,
    "skill_min_t": 0.0,
    "skill_persist_windows": 0,
}

SHIPPED = dict(DIALS_OFF, making_quality_floor=0.15, skill_shrink="self", skill_min_t=2.0)

# the scores and the paid shares of the shrinkage fixture before the dials existed, every float as it printed
GOLDEN = {
    "flat": {
        "scores": {"1": "0.075", "2": "0.075", "3": "0.075", "4": "0.0", "5": "0.075"},
        "making_share": {"1": "0.24", "2": "0.24", "3": "0.24", "4": "0.04", "5": "0.24"},
        "skill_share": {"1": "0.0", "2": "0.0", "3": "0.0", "4": "0.0", "5": "0.0"},
    },
    "classes": {
        "scores": {"1": "0.075", "2": "0.075", "3": "0.075", "4": "0.0", "5": "0.075"},
        "class_shares": [
            {"1": "0.24019607843137253", "2": "0.24019607843137253", "3": "0.24019607843137253",
             "4": "0.0392156862745098", "5": "0.24019607843137253"},
            {"1": "0.5714285714285714", "2": "0.2857142857142857", "3": "0.0", "4": "0.0",
             "5": "0.14285714285714285"},
        ],
    },
}


def _repr(d):
    return {str(k): repr(float(v)) for k, v in sorted(d.items())}


# ---- the shipped defaults ----------------------------------------------------------------------------------------

def test_three_dials_ship_on_and_five_off():
    defaults = debeta_defaults()
    for name, value in SHIPPED.items():
        assert defaults[name] == value, name


def _all_off(v):
    for name, off in DIALS_OFF.items():
        setattr(v.config.scoring.debeta, name, off)
    return v


def test_off_the_scores_and_paid_shares_are_the_ones_paid_before_the_dials_to_the_last_digit():
    v = _all_off(_validator())
    assert _repr(reward.compute_debeta_scores(v)) == GOLDEN["flat"]["scores"]
    uids = sorted(v.debeta_detail)
    _l, _t, ms = reward.making_pool_inputs(v.debeta_detail, uids, {u: 0.5 for u in uids}, 1.0, 0.3)
    assert _repr(ms) == GOLDEN["flat"]["making_share"]
    assert _repr(reward.skill_pool_share(v.debeta_detail, uids, 1)) == GOLDEN["flat"]["skill_share"]
    assert not any(k in d for d in v.debeta_detail.values() for k in ("making_paid", "skill_factor"))

    v = _all_off(_validator(class_weights="books"))
    assert _repr(reward.compute_debeta_scores(v)) == GOLDEN["classes"]["scores"]
    assert [_repr(s) for s in v._debeta_class_shares] == GOLDEN["classes"]["class_shares"]
    assert not any(k in d for cd in v._debeta_class_details.values() for d in cd.values()
                   for k in ("making_paid", "skill_factor"))
    assert not getattr(v, "_debeta_rule_history", None), "no window history is kept while persistence is off"


# ---- the making half --------------------------------------------------------------------------------------------
# one uid of one replayed window: making credit 69.5435, net alpha -1050.0379; the offset is
# max(0, credit + w * min(0, alpha))

def test_the_offset_takes_the_weighted_negative_alpha_off_the_credit():
    assert reward.making_rule_credit(69.5435, -1050.0379, 0.0, 1.0, offset=0.05) == pytest.approx(69.5435 - 52.501895)
    assert reward.making_rule_credit(69.5435, -1050.0379, 0.0, 1.0, offset=0.25) == 0.0
    assert reward.making_rule_credit(69.5435, 2522.58, 0.0, 1.0, offset=1.0) == 69.5435, "positive alpha: untouched"
    assert reward.making_rule_credit(69.5435, -1050.0379, 0.0, 1.0) == 69.5435, "off"


def test_the_pnl_penalty_takes_the_weighted_negative_mark_to_market_off_the_credit():
    assert reward.making_rule_credit(69.5435, 0.0, -120.0, 1.0, pnl_penalty=0.25) == pytest.approx(39.5435)
    assert reward.making_rule_credit(69.5435, 0.0, -1000.0, 1.0, pnl_penalty=0.25) == 0.0
    assert reward.making_rule_credit(69.5435, 0.0, 500.0, 1.0, pnl_penalty=1.0) == 69.5435


def test_the_quality_floor_withholds_the_credit_under_it():
    # uid 1 of the same round: realized 18.025 over captured 381.5481, quality 0.047; uid 4: 43.7175 over 110.5476
    assert reward.making_rule_credit(18.025, 0.0, 0.0, 18.025 / 381.5481, quality_floor=0.15) == 0.0
    assert reward.making_rule_credit(43.5891, 0.0, 0.0, 43.7175 / 110.5476, quality_floor=0.20) == 43.5891
    assert reward.making_rule_credit(43.5891, 0.0, 0.0, 0.19, quality_floor=0.20) == 0.0


def test_the_offset_can_be_scoped_to_named_classes():
    v = _validator(class_weights="books")
    v.config.scoring.debeta.making_alpha_offset = 1.0
    v.config.scoring.debeta.making_alpha_offset_classes = "simulation_1"
    v.simulation_config["class_names"] = ["simulation_0", "simulation_1"]
    reward.compute_debeta_scores(v)
    d0, d1 = v._debeta_class_details[0], v._debeta_class_details[1]
    assert all("making_paid" not in d for d in d0.values()), "simulation_0 is not named"
    # uid 3 carries negative alpha in simulation_1 (books 4 and 5 at -4 and -6): its credit there is gone
    assert d1[3]["making_paid"] == 0.0 and d1[1]["making_paid"] == d1[1]["making_raw"]


# ---- the skill half ---------------------------------------------------------------------------------------------
# uid 2 of the same round: net alpha 296.0123 on 123 books, self-shrunk 1.1041, empirical Bayes 2.2019

M2 = 296.0123 / 123


def test_the_shrink_factor_is_the_shrunk_mean_over_the_mean_clamped_to_one():
    assert reward.skill_rule_factor(296.0123, 123, 1.1041, 2.2019, shrink="self") == pytest.approx(1.1041 / M2)
    assert reward.skill_rule_factor(296.0123, 123, 1.1041, 2.2019, shrink="eb") == pytest.approx(2.2019 / M2)
    got = reward.skill_rule_factor(296.0123, 123, 1.1041, 2.2019, shrink="eb", power=2.0)
    assert got == pytest.approx((2.2019 / M2) ** 2)
    assert reward.skill_rule_factor(296.0123, 123, 1.1041, 9.0, shrink="eb") == 1.0, "clamped to one"
    assert reward.skill_rule_factor(-50.0, 10, -1.0, -1.0, shrink="self") == 0.0, "a non-positive mean pays nothing"
    assert reward.skill_rule_factor(296.0123, 123, 1.1041, 2.2019) == 1.0, "off"


def test_the_t_threshold_reads_t_from_the_self_shrunk_mean():
    # shrunk = m^3 / (m^2 + se^2), so se^2 = m^3 / shrunk - m^2 and t = m / se
    se2 = M2 ** 3 / 1.1041 - M2 * M2
    t = M2 / math.sqrt(se2)
    assert reward.skill_t_stat(296.0123, 123, 1.1041) == pytest.approx(t)
    assert t > 0.9 and t < 1.0
    assert reward.skill_rule_factor(296.0123, 123, 1.1041, 2.2019, min_t=1.0) == 0.0
    assert reward.skill_rule_factor(296.0123, 123, 1.1041, 2.2019, min_t=0.9) == 1.0
    assert reward.skill_t_stat(296.0123, 123, 0.0) == 0.0


def test_persistence_asks_for_positive_alpha_at_the_end_of_each_previous_window():
    hist = {}
    reward.note_window_alpha(hist, 7, 10, 5.0)
    reward.note_window_alpha(hist, 7, 11, -1.0)
    reward.note_window_alpha(hist, 7, 11, 2.0)          # the window's last state is what counts
    assert reward.skill_persist_ok(hist, 7, 12, 3)
    assert not reward.skill_persist_ok(hist, 7, 13, 3), "window 12 has no record"
    reward.note_window_alpha(hist, 7, 12, -0.5)
    assert not reward.skill_persist_ok(hist, 7, 13, 2), "window 12 ended negative"
    assert not reward.skill_persist_ok(hist, 8, 12, 2), "no history: a newcomer waits"
    assert reward.skill_persist_ok(hist, 8, 12, 1) and reward.skill_persist_ok(hist, 8, 12, 0), "off"


def test_the_skill_factor_scales_a_uids_pool_weight_and_nothing_else():
    detail = {1: {"skill_raw": 1.0, "skill_net_alpha": 100.0, "skill_books": 10, "skill_p11_factor": 1.0},
              2: {"skill_raw": 1.0, "skill_net_alpha": 100.0, "skill_books": 10, "skill_p11_factor": 1.0}}
    assert reward.skill_pool_share(detail, [1, 2], 4) == {1: 0.5, 2: 0.5}
    detail[2]["skill_factor"] = 0.25
    got = reward.skill_pool_share(detail, [1, 2], 4)
    assert got[1] == pytest.approx(0.8) and got[2] == pytest.approx(0.2)


def test_the_shrink_turned_on_changes_only_the_skill_shares():
    off = _validator(class_weights="books")
    reward.compute_debeta_scores(off)
    on = _validator(class_weights="books")
    on.config.scoring.debeta.skill_shrink = "self"
    reward.compute_debeta_scores(on)
    assert on._debeta_class_shares[0] == off._debeta_class_shares[0], "the making half is untouched"
    assert on._debeta_class_shares[1] != off._debeta_class_shares[1]
    # uid 2's per-book alphas swing sign: its self-shrunk mean is a small part of its mean, so it loses share
    assert on._debeta_class_shares[1][2] < off._debeta_class_shares[1][2]


def test_the_help_text_carries_no_internal_prose():
    import argparse
    from taos.im.config import add_im_validator_args
    p = argparse.ArgumentParser(add_help=False)
    add_im_validator_args(None, p)
    helps = {o: a.help for a in p._actions for o in a.option_strings if o[len("--scoring.debeta."):] in DIALS_OFF}
    assert len(helps) == len(DIALS_OFF)
    for name, text in helps.items():
        assert "row " not in text and "2026" not in text and "runbooks" not in text, name


def test_the_golden_values_are_valid_json_shapes():
    assert json.loads(json.dumps(GOLDEN))["classes"]["class_shares"][1]["1"] == "0.5714285714285714"


def test_persistence_on_pays_no_skill_until_a_uid_has_a_window_of_history():
    v = _validator(class_weights="books")
    v.config.scoring.debeta.skill_persist_windows = 2
    v.simulation_timestamp = 5 * reward.RULE_WINDOW_NS + 7
    reward.compute_debeta_scores(v)
    assert all(d["skill_factor"] == 0.0 for cd in v._debeta_class_details.values() for d in cd.values())
    assert v._debeta_rule_history["class:0"][1] == {5: v._debeta_class_details[0][1]["skill_net_alpha"]}
    v.simulation_timestamp = 6 * reward.RULE_WINDOW_NS + 7
    reward.compute_debeta_scores(v)
    d0 = v._debeta_class_details[0]
    assert d0[1]["skill_factor"] == 1.0 and d0[3]["skill_factor"] == 0.0, "uid 1 ended window 5 positive, uid 3 not"
