# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""scoring.debeta.mark_floor_k: under mark_mode mid, each book's mark is the mid of the first bid level and the first
ask level at which the side's cumulative size reaches k minimum order sizes, so the mark reads the price at which the
book holds k minimum orders on each side. The minimum is the book's own class's minOrderSize. A side whose levels
never reach k minimum orders is floored at its deepest level; a book whose minimum is unknown keeps its raw mid. 0,
the default, is the raw mid as before.
"""
import math
import random
from types import SimpleNamespace

import pytest

from taos.im.config import debeta_defaults
from taos.im.validator import trade

def _book(bids, asks):
    return {"b": [{"p": p, "q": q} for p, q in bids], "a": [{"p": p, "q": q} for p, q in asks]}


# one minimum order (size 1) at the best bid, depth behind it; the ask is deep at its best
THIN_BID = _book([(100.0, 1.0), (99.0, 20.0)], [(101.0, 15.0), (102.0, 5.0)])


def test_the_dial_ships_off():
    assert debeta_defaults()["mark_floor_k"] == 0.0


def test_a_thin_touch_is_floored_at_the_level_holding_k_minimum_orders():
    assert trade.book_mid(THIN_BID) == 100.5, "the raw mid: one minimum order sets the bid"
    assert trade.book_mid_floored(THIN_BID, 10.0) == 100.0, "bid floored at 99 (1 + 20 >= 10), ask stays at 101"
    assert trade.book_mid_floored(THIN_BID, 1.0) == 100.5, "a floor of one minimum order is the raw mid"


def test_a_side_too_shallow_for_k_minimum_orders_is_floored_at_its_deepest_level():
    book = _book([(100.0, 1.0), (99.0, 2.0), (98.0, 3.0)], [(101.0, 50.0)])
    assert trade.book_mid_floored(book, 10.0) == 99.5, "the bid never reaches 10: its deepest level, 98"


def test_off_no_minimum_or_no_book_keep_the_raw_mid():
    v = SimpleNamespace(simulation=SimpleNamespace(config_for_book=lambda b: SimpleNamespace(min_order_size=0.0)))
    assert trade.mark_mid(v, THIN_BID, 0, 0.0) == trade.book_mid(THIN_BID)
    assert trade.mark_mid(v, THIN_BID, 0, 10.0) == trade.book_mid(THIN_BID), "an unknown minimum floors nothing"
    v.simulation.config_for_book = lambda b: SimpleNamespace(min_order_size=1.0)
    assert trade.mark_mid(v, THIN_BID, 0, 10.0) == 100.0
    assert trade.book_mid_floored(_book([], [(101.0, 1.0)]), 10.0) is None
    assert trade.book_mid_floored(_book([(101.0, 1.0)], [(100.0, 1.0)]), 10.0) is None, "crossed: no mark"


def test_off_the_mark_is_the_raw_mid_on_every_book_to_the_last_digit():
    rng = random.Random(7)
    v = SimpleNamespace(simulation=SimpleNamespace(config_for_book=lambda b: SimpleNamespace(min_order_size=0.5)))
    for _ in range(500):
        bb = round(rng.uniform(10, 500), 4)
        bids = [(round(bb - i * rng.uniform(0.01, 1), 4), round(rng.uniform(0.1, 30), 4))
                for i in range(rng.randint(1, 21))]
        asks = [(round(bb + 0.01 + i * rng.uniform(0.01, 1), 4), round(rng.uniform(0.1, 30), 4))
                for i in range(rng.randint(1, 21))]
        book = _book(bids, asks)
        got, want = trade.mark_mid(v, book, 3, 0.0), trade.book_mid(book)
        assert (got is None and want is None) or (math.isclose(got, want, rel_tol=0, abs_tol=0) and got == want)
