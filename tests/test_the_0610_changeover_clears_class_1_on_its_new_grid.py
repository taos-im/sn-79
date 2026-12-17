# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The layout half of class 1's move from a two-decimal price grid to a three-decimal one, read through the
validator's functions from the tree's own published layout with simulation_1's file set to two decimals and a
three-tick quote floor (the earlier grid) and to three decimals with the same three-tick floor (the new one, a tenth
of the floor in price), so the two sides differ in the grid alone. A book's market includes its grid, so at the first
run boundary on the new file class 1 changes market: its 96 books start fresh and its pool
restarts with its standing carried over one lookback, while classes 0, 2 and 3 keep their books, ids and pools. The
grids still run coarsest first, so an older agent reading the first class's grid quotes prices every book accepts. A
run resumed from a checkpoint reads the class files it started on, so the new grid takes effect only at a fresh run.
Skipped until the four class files are in the tree.
"""
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

import taos.im.validator.trade as trade
from taos.im.protocol.config import MultiAssetSimulationConfig
from taos.im.validator.book_layout import book_changes, layout_of, rekey_books

CONFIGS = Path(__file__).resolve().parents[1] / "simulate" / "trading" / "run" / "config"
PUBLISHED = "multiasset_simulation_0.xml"
NAMES = ["simulation_0", "simulation_1", "simulation_2", "simulation_3"]
pytestmark = pytest.mark.skipif(
    not all((CONFIGS / n).exists() for n in (PUBLISHED, *(f"{c}.xml" for c in NAMES))),
    reason="the published layout or its four class files are not in the tree")


OLD = (2, 3)    # priceDecimals and the quoting agent's minSpreadTicks: a 0.01 tick, a 0.03 quote floor
NEW = (3, 3)    # a 0.001 tick, a 0.003 quote floor


def _only(root, attr):
    found = [el for el in root.iter() if el.get(attr) is not None]
    assert len(found) == 1, f"class 1's file sets {attr} once"
    return found[0]


def _class_1_file(tmp_path, grid):
    tree = ET.parse(CONFIGS / "simulation_1.xml")
    _only(tree.getroot(), "priceDecimals").set("priceDecimals", str(grid[0]))
    _only(tree.getroot(), "minSpreadTicks").set("minSpreadTicks", str(grid[1]))
    path = tmp_path / f"simulation_1_{grid[0]}_{grid[1]}.xml"
    tree.write(path)
    return path


def _parse(tmp_path, grid):
    root = ET.parse(CONFIGS / PUBLISHED).getroot()
    backgrounds = [el for el in root.iter("Background") if el.get("name") == "simulation_1"]
    assert len(backgrounds) == 1
    backgrounds[0].set("path", str(_class_1_file(tmp_path, grid)))
    return MultiAssetSimulationConfig.from_multiasset_xml(root, CONFIGS)


def _change(tmp_path):
    return book_changes(layout_of(_parse(tmp_path, OLD)), layout_of(_parse(tmp_path, NEW)))


def test_the_published_class_1_is_on_the_three_decimal_grid_with_a_three_tick_quote_floor():
    root = ET.parse(CONFIGS / "simulation_1.xml").getroot()
    grid = (int(_only(root, "priceDecimals").get("priceDecimals")),
            int(_only(root, "minSpreadTicks").get("minSpreadTicks")))
    assert grid == NEW,"a two-decimal grid at 29.57 is a 3.4 bp tick: a one-tick spread and a mid that does not move"


def test_the_grids_still_run_coarsest_first_with_class_1_between_its_neighbours():
    cfg = MultiAssetSimulationConfig.from_multiasset_xml(ET.parse(CONFIGS / PUBLISHED).getroot(), CONFIGS)
    decimals = [c.config.priceDecimals for c in cfg.asset_classes()]
    assert [c.name for c in cfg.asset_classes()] == NAMES
    assert decimals == sorted(decimals), "the coarsest grid comes first and no class is coarser than one before it"
    assert decimals[0] == 2, "class 0's grid is the one an older agent reads for every book"


def test_only_class_1_changes_market_and_no_book_moves(tmp_path):
    old, new = _parse(tmp_path, OLD), _parse(tmp_path, NEW)
    assert [(c.name, c.books[0], c.books[-1]) for c in new.asset_classes()] == [
        (n, 96 * k, 96 * k + 95) for k, n in enumerate(NAMES)]
    a, b = layout_of(old), layout_of(new)
    same = [x["market"] == y["market"] for x, y in zip(a["classes"], b["classes"])]
    assert same == [True, False, True, True], "the grid is part of class 1's market, and only of class 1's"


def test_class_1s_books_start_fresh_and_the_other_classes_keep_theirs(tmp_path):
    ch = _change(tmp_path)
    assert ch["names_old"] == NAMES and ch["names_new"] == NAMES
    assert ch["classes"] == [1], "class 1's pool restarts"
    assert ch["shrunk"] == []
    books, dest = ch["books"], ch["dest"]
    assert {b for b, d in books.items() if d == "clear"} == set(range(96, 192))
    assert all(books[b] == "keep" and dest[b] == b for k in (0, 2, 3) for b in range(96 * k, 96 * k + 96))
    assert not [b for b, d in books.items() if d in ("new", "drop", "move")], "no book is added, dropped or moved"


def test_class_1s_records_go_and_the_others_stay(tmp_path):
    ch = _change(tmp_path)
    holder = SimpleNamespace(
        recent_trades={0: ["s0"], 96: ["s1"], 191: ["s1 last"], 192: ["s2"], 383: ["s3"]},
        trade_volumes={7: {95: 1.0, 100: 2.0, 300: 3.0}},
        debeta_cpc={0: {7: {8: 1.0}}, 1: {7: {9: 2.0}}, 2: {7: {10: 3.0}}, 3: {7: {11: 4.0}}},
    )
    rekey_books(holder, ch["dest"], ch["class_sources"], ch["classes"], keep_unmapped=False)
    assert holder.recent_trades == {0: ["s0"], 192: ["s2"], 383: ["s3"]}
    assert holder.trade_volumes == {7: {95: 1.0, 300: 3.0}}
    assert holder.debeta_cpc == {0: {7: {8: 1.0}}, 1: {}, 2: {7: {10: 3.0}}, 3: {7: {11: 4.0}}}, (
        "class 1's pool restarts and the others keep theirs")


def test_class_1s_standing_is_carried_over_one_lookback_and_its_books_count_as_young(tmp_path):
    ch = _change(tmp_path)
    vectors = {n: {"making": {1: 0.5, 2: 0.5}, "skill": {3: 1.0}} for n in NAMES}
    holder = SimpleNamespace(_debeta_class_vectors=vectors)
    span = 3600 * 10**9
    trade.begin_class_handover(holder, ch, 10**12, span)
    h = holder._debeta_handover
    assert h["start"] == 10**12 and h["span"] == span and h["new"] == []
    assert set(h["carried"]) == {"simulation_1"}, "only the class whose market changed carries its standing"
    assert h["carried"]["simulation_1"] == {"making": {1: 0.5, 2: 0.5}, "skill": {3: 1.0}}
    trade.note_young_books(holder, ch, 10**12, span)
    assert sorted(holder._debeta_young_books["since"]) == list(range(96, 192))
