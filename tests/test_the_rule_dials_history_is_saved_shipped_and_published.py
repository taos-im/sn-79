# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The scoring-rule dials' state and readings.

skill_persist_windows keeps each uid's net alpha at the end of each simulated hour, per class ('class:<name>') and on
the flat pool ('flat'). That history is saved with the validator's state and loaded on a restart, and it is one of the
structures main sends the scoring child, so after a restart or a reload main and the child decide the same.

When a dial pays, each uid's paid making credit (making_paid) and skill factor (skill_factor) are published: per uid
as debeta_making_paid and debeta_skill_factor, and per class as making_paid and skill_factor. With every dial off
neither exists, so no series is published.
"""
import copy
import inspect
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_both_shrinkage_forms_are_published_beside_the_present_skill import _validator  # noqa: E402
from taos.im.validator import persistence, report, reward, scoring_shadow  # noqa: E402

HIST = {"flat": {3: {5: 1.5}}, "class:simulation_2": {7: {4: -2.0, 5: 3.0}}}


def test_the_history_is_saved_with_string_keys_and_loaded_with_int_ones():
    saved = persistence.build_debeta_state(SimpleNamespace(_debeta_rule_history=copy.deepcopy(HIST)))
    raw = saved["debeta_rule_history"]
    assert raw == {"flat": {"3": {"5": 1.5}}, "class:simulation_2": {"7": {"4": -2.0, "5": 3.0}}}
    assert persistence.load_rule_history(raw) == HIST
    assert persistence.load_rule_history(None) == {}
    assert "self._debeta_rule_history = load_rule_history(" in inspect.getsource(persistence)


def test_the_history_is_one_of_the_structures_the_child_receives():
    assert "_debeta_rule_history" in scoring_shadow._DEBETA_PLAIN


def test_the_history_is_keyed_by_class_name_so_a_layout_change_cannot_misfile_it():
    v = _validator(class_weights="books")
    v.simulation_config["class_names"] = ["simulation_0", "simulation_1"]
    v.config.scoring.debeta.skill_persist_windows = 2
    v.simulation_timestamp = 5 * reward.RULE_WINDOW_NS
    reward.compute_debeta_scores(v)
    assert set(v._debeta_rule_history) == {"flat", "class:simulation_0", "class:simulation_1"}


def _scored(v, window):
    v.simulation_timestamp = window * reward.RULE_WINDOW_NS + 11
    reward.compute_debeta_scores(v)
    return {c: {u: d["skill_factor"] for u, d in cd.items()} for c, cd in v._debeta_class_details.items()}


def test_main_and_the_child_decide_the_same_after_a_restart_and_a_reload():
    main = _validator(class_weights="books")
    main.config.scoring.debeta.skill_persist_windows = 2
    _scored(main, 5)
    # a restart: main's history goes to its state file and comes back
    saved = persistence.build_debeta_state(main)["debeta_rule_history"]
    restarted = _validator(class_weights="books")
    restarted.config.scoring.debeta.skill_persist_windows = 2
    restarted._debeta_rule_history = persistence.load_rule_history(saved)
    # the child receives main's structures at its start
    child = _validator(class_weights="books")
    child.config.scoring.debeta.skill_persist_windows = 2
    child._debeta_rule_history = copy.deepcopy(restarted._debeta_rule_history)
    a, b = _scored(restarted, 6), _scored(child, 6)
    assert a == b
    assert any(f == 1.0 for cls in a.values() for f in cls.values()), "a uid positive at window 5's end is paid"
    fresh = _validator(class_weights="books")
    fresh.config.scoring.debeta.skill_persist_windows = 2
    assert all(f == 0.0 for cls in _scored(fresh, 6).values() for f in cls.values()), "without the history, none"


def test_each_class_publishes_the_paid_credit_and_the_skill_factor_only_when_set():
    assert ("making_paid", "making_paid") in report.CLASS_DETAIL_GAUGES
    assert ("skill_factor", "skill_factor") in report.CLASS_DETAIL_GAUGES
    v = SimpleNamespace(simulation=None, prometheus_agent_class_gauges="AC",
                        debeta_class_details={0: {1: {"making_raw": 2.0, "making_paid": 0.5, "skill_factor": 0.25},
                                                  2: {"making_raw": 3.0}}})
    updates = []
    report.publish_agent_class_gauges(v, updates, "w", 79, "s")
    got = {(u[6], u[7]): u[1] for u in updates}
    assert got[(1, "making_paid")] == 0.5 and got[(1, "skill_factor")] == 0.25
    assert (2, "making_paid") not in got and (2, "skill_factor") not in got, "off: no series"


def test_each_uid_publishes_them_as_miner_gauges_when_set():
    src = inspect.getsource(report)
    assert "('making_paid', 'debeta_making_paid')" in src and "('skill_factor', 'debeta_skill_factor')" in src
    row = inspect.getsource(reward.score_uid)
    assert "'making_paid'" in row and "'skill_factor'" in row
