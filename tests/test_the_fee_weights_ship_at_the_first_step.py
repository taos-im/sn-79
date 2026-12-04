# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The two fee weights are held at their earlier values while the class files' fee rates differ by class: the making
weight nets a two-hundredth of the maker's venue fee from its making credit, the skill weight books none of the
taker's net fee. The weights and the rates are one lever on each side: at class 2's maker rate of 0.015 the
maker's netting at the policy's extreme is three quarters of a basis point, under the basis point the making half
tolerates, and at the step's rate of 0.001 in the other classes it is a twentieth of one. The first step of the
fee's path into the pay (0.05 and 0.3, sized to rates of 0.001 in every class) returns with the class files at
that rate; the report publishes both weights beside the other scoring dials either way.
"""
import argparse

from taos.im.config import add_im_validator_args

STEP_RATE = 0.001
CLASS_2_RATE = 0.015
ONE_BASIS_POINT = 0.0001


def _defaults():
    p = argparse.ArgumentParser(add_help=False)
    add_im_validator_args(None, p)
    return p.get_default("scoring.debeta.making_fee_weight"), p.get_default("scoring.debeta.skill_fee_weight")


def test_the_weights_are_held_while_the_rates_differ_by_class():
    making, skill = _defaults()
    assert making == 0.005 and skill == 0.0


def test_the_making_weight_is_sized_to_the_highest_class_rate():
    making, skill = _defaults()
    assert abs(CLASS_2_RATE * making - 0.75 * ONE_BASIS_POINT) < 1e-12, "the maker's netting at class 2's extreme"
    assert CLASS_2_RATE * making < ONE_BASIS_POINT and STEP_RATE * making < ONE_BASIS_POINT, "the making half's bound"
    assert skill == 0.0, "no taker credit while the rates differ by class"


def test_the_report_publishes_both_weights():
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1] / "taos" / "im" / "neurons" / "validator.py").read_text()
    assert "'debeta_making_fee_weight': float(debeta_dial(_dcfg, 'making_fee_weight'))" in src
    assert "'debeta_skill_fee_weight': float(debeta_dial(_dcfg, 'skill_fee_weight'))" in src
