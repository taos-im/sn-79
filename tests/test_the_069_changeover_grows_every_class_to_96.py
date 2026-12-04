# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The layout half of the changeover from four classes of 64 books to four classes of 96 (six realizations of 16 in
place of four), read through the validator's functions from the tree's own published layout with every class's
instanceCount set to four (0.6.8's) and to six (0.6.9's, as published), so the two sides differ in their books alone and every market is the same. Every class
grows and none changes market, so each keeps its first 64 books' records in order (its ids shift with the classes
before it), its added 32 books start empty, no pool restarts, no standing is carried and no class ramps in; the added
books count toward the skill bar by their age; and the bar, a share of the class's books, is 15 at 96 against 10 at
64. Skipped until the four class files are in the tree.
"""
import copy
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

import taos.im.validator.trade as trade
from taos.im.protocol.config import MultiAssetSimulationConfig
from taos.im.validator.book_layout import book_changes, layout_of, rekey_books
from taos.im.validator.reward import resolve_skill_min_books

CONFIGS = Path(__file__).resolve().parents[1] / "simulate" / "trading" / "run" / "config"
PUBLISHED = "multiasset_simulation_0.xml"
NAMES = ["simulation_0", "simulation_1", "simulation_2", "simulation_3"]
SHARE = 0.15625   # the skill bar's share of a class's books, 20 of 128 at the 0.6.2 launch
pytestmark = pytest.mark.skipif(
    not all((CONFIGS / n).exists() for n in (PUBLISHED, *(f"{c}.xml" for c in NAMES))),
    reason="the published layout or its four class files are not in the tree")


def _parse(instances=None):
    root = ET.parse(CONFIGS / PUBLISHED).getroot()
    if instances is not None:
        for el in root.iter():
            if el.get("instanceCount") is not None:
                el.set("instanceCount", str(instances))
    return MultiAssetSimulationConfig.from_multiasset_xml(root, CONFIGS)


def _change():
    return book_changes(layout_of(_parse(4)), layout_of(_parse(6)))


def test_the_published_layout_is_four_classes_of_64_and_six_realizations_make_them_96():
    old, new = _parse(4), _parse(6)
    assert [(c.name, c.books[0], c.books[-1]) for c in old.asset_classes()] == [
        (n, 64 * k, 64 * k + 63) for k, n in enumerate(NAMES)]
    assert [(c.name, c.books[0], c.books[-1]) for c in new.asset_classes()] == [
        (n, 96 * k, 96 * k + 95) for k, n in enumerate(NAMES)]
    a, b = layout_of(old), layout_of(new)
    assert [c["market"] for c in a["classes"]] == [c["market"] for c in b["classes"]], "the same class files"


def test_every_class_keeps_its_first_64_books_in_order_and_its_added_32_start_empty():
    ch = _change()
    assert ch["names_old"] == NAMES and ch["names_new"] == NAMES
    assert ch["classes"] == [], "no market changes, so no pool restarts"
    assert ch["shrunk"] == [], "no class loses books"
    assert ch["class_sources"] == {k: k for k in range(4)}
    dest, books = ch["dest"], ch["books"]
    for k in range(4):
        assert {dest[64 * k + j] for j in range(64)} == {96 * k + j for j in range(64)}, f"class {k}'s records move"
        assert all(dest[64 * k + j] == 96 * k + j for j in range(64)), f"class {k}'s books keep their order"
        assert all(books[96 * k + j] == "new" for j in range(64, 96)), f"class {k}'s added books start empty"
    assert {b: books[b] for b in range(64)} == {b: "keep" for b in range(64)}, "simulation_0 keeps its ids"
    assert all(books[96 * k + j] == "move" for k in range(1, 4) for j in range(64)), "the others shift up"
    assert sorted(b for b, a in books.items() if a == "new") == [96 * k + j for k in range(4) for j in range(64, 96)]
    assert not [b for b, a in books.items() if a in ("clear", "drop")], "no book starts fresh and none is dropped"
    assert all(dest[b] is not None for b in range(256)), "every old book has a destination"


def test_the_records_follow_the_map_and_the_class_pools_stay():
    ch = _change()
    holder = SimpleNamespace(
        recent_trades={0: ["s0"], 64: ["s1"], 128: ["s2"], 255: ["s3"]},
        trade_volumes={7: {63: 1.0, 191: 2.0}},
        kappa_values={7: {"books": {64: 0.5}}},
        debeta_cpc=[{"a": 1}, {"b": 2}, {"c": 3}, {"d": 4}],
    )
    before = copy.deepcopy(holder.debeta_cpc)
    rekey_books(holder, ch["dest"], ch["class_sources"], ch["classes"], keep_unmapped=False)
    assert holder.recent_trades == {0: ["s0"], 96: ["s1"], 192: ["s2"], 351: ["s3"]}
    assert holder.trade_volumes == {7: {63: 1.0, 255: 2.0}}, "191 is simulation_2's last, now 255"
    assert holder.debeta_cpc == before, "every class keeps its pool"


def test_no_standing_is_carried_and_no_class_ramps_in_while_the_added_books_are_young():
    ch = _change()
    vectors = {n: {"making": {1: 0.5, 2: 0.5}, "skill": {3: 1.0}} for n in NAMES}
    holder = SimpleNamespace(_debeta_class_vectors=vectors)
    span = 3600 * 10**9
    trade.begin_class_handover(holder, ch, 10**12, span)
    assert holder._debeta_handover == {}, "a change that only adds books carries nothing and opens no class"
    trade.note_young_books(holder, ch, 10**12, span)
    young = holder._debeta_young_books
    assert young["span"] == span
    assert sorted(young["since"]) == [96 * k + j for k in range(4) for j in range(64, 96)]
    assert set(young["since"].values()) == {10**12}


def test_the_skill_bar_is_a_share_of_the_class_so_it_reads_15_at_96_books():
    assert resolve_skill_min_books(0, SHARE, 64) == 10
    assert resolve_skill_min_books(0, SHARE, 96) == 15
    assert resolve_skill_min_books(0, SHARE, 384) == 60, "the whole layout, were a bar ever set on it"
    assert resolve_skill_min_books(12, SHARE, 96) == 12, "an explicit count still overrides the share"
