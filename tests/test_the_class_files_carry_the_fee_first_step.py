"""The dynamic fee of classes 0, 1 and 3 runs at the first step toward its target ratio; class 2 keeps its rates.

The dynamic part of the fee charges a maker, and rebates a taker, in proportion to how far a book's passive share sits
above the target ratio. At the old rates (0.015 at a ratio of 1.0) the scoring's own making credit outweighed the fee
on every book, so the fee paid takers on almost every trade and never moved the ratio. The first step takes the rates
to 0.001 (10 bp at a ratio of 1.0), keeps the target at 0.4 and keeps the base taker fee.

Class 2 keeps 0.015 for now; it follows the other classes at a later step. The validator's fee weights are one
setting for every book, so while class 2 keeps 0.015 they stay at the values sized for that rate.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

CONFIG = Path(__file__).resolve().parents[1] / "simulate" / "trading" / "run" / "config"
CLASS_FILES = [f"simulation_{i}.xml" for i in range(4)]
FIRST_STEP_FILES = ["simulation_0.xml", "simulation_1.xml", "simulation_3.xml"]
KEPT_RATE_FILES = ["simulation_2.xml"]


def _fee_policy(name):
    root = ET.parse(CONFIG / name).getroot()
    policies = list(root.iter("FeePolicy"))
    assert len(policies) == 1, f"{name}: expected one FeePolicy, found {len(policies)}"
    return policies[0].attrib


@pytest.mark.parametrize("name", FIRST_STEP_FILES)
def test_classes_0_1_and_3_run_the_first_step(name):
    fee = _fee_policy(name)
    assert fee.get("type") == "dynamic", f"{name}: the fee policy is not dynamic"
    assert float(fee["maxMakerRate"]) == pytest.approx(0.001), f"{name}: the maker rate is not the first step's"
    assert float(fee["maxTakerRate"]) == pytest.approx(0.001), f"{name}: the taker rate is not the first step's"


@pytest.mark.parametrize("name", KEPT_RATE_FILES)
def test_class_2_keeps_its_rates(name):
    fee = _fee_policy(name)
    assert fee.get("type") == "dynamic", f"{name}: the fee policy is not dynamic"
    assert float(fee["maxMakerRate"]) == pytest.approx(0.015), f"{name}: the maker rate left 0.015"
    assert float(fee["maxTakerRate"]) == pytest.approx(0.015), f"{name}: the taker rate left 0.015"


@pytest.mark.parametrize("name", CLASS_FILES)
def test_the_target_and_the_base_fees_are_unchanged(name):
    fee = _fee_policy(name)
    assert float(fee["targetMTR"]) == pytest.approx(0.4)
    assert float(fee["takerFee"]) == pytest.approx(0.00023)
    assert float(fee["makerFee"]) == pytest.approx(0.0)
    assert fee["shapeMakerFee"] == "2" and fee["shapeMakerRebate"] == "2"
