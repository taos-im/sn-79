# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""A bound trader (an agent id above the trader base, ranges.is_bound_trader) trades on the exchange but is never
scored or paid. Its fills reach the de-beta accumulators through et_book_batches, which hands them on with the
trader's side as None, the shape of a pool fill's side the accumulators already skip, and the trader's id kept
beside it (Mt, Tt); so no capture, mark-to-market, maker-notional or counterparty row is ever made for a trader.
As a miner's counterparty a trader keeps its own key in the maker's counterparty rows rather than joining the
diverse market's bucket, so a miner trading against its own bound wallet reads as concentration. The placement
counts skip a trader's notices, and a restore drops any trader-keyed row an older state file may carry.
"""
from collections import defaultdict
from types import SimpleNamespace

from taos.im.validator import debeta, persistence
from taos.im.validator.forward import update_placement_stats
from taos.im.validator.ranges import TRADER_BASE

TRADER = TRADER_BASE + 1


def _notice(tid, book, ma, ta, p=300.0, q=1.0, s=0):
    return {"y": "ET", "i": tid, "b": book, "p": p, "q": q, "s": s, "Ma": ma, "Ta": ta, "Mf": 0.3, "Tf": -0.2}


def test_et_book_batches_hands_a_traders_side_on_as_none_and_keeps_its_id():
    notices = {7: [_notice(1, 0, ma=7, ta=TRADER)], TRADER: [_notice(1, 0, ma=7, ta=TRADER), _notice(2, 0, ma=TRADER, ta=5)],
               5: [_notice(2, 0, ma=TRADER, ta=5)]}
    out = debeta.et_book_batches(notices, {}, 1)
    assert [t["i"] for t in out[0]] == [1, 2]
    first, second = out[0]
    assert first["Ma"] == 7 and first["Ta"] is None and first["Tt"] == TRADER and first.get("Mt") is None
    assert second["Ma"] is None and second["Mt"] == TRADER and second["Ta"] == 5 and second.get("Tt") is None
    assert first["Mf"] == 0.3 and first["Tf"] == -0.2, "the fees still ride with the fill"


def test_a_trader_side_books_no_capture_or_mark_to_market_row():
    t = {"p": 300.0, "q": 1.0, "s": 0, "Ma": 7, "Ta": None, "Tt": TRADER, "Mf": 0.0, "Tf": -0.8}
    buy, sell = defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(float))
    debeta._attribute_capture(buy, sell, 0, t, 300.5, None, None, 1, fee_weight=1.0)
    assert set(buy) | set(sell) == {7}, "the miner's side alone"
    mtm, invsum, invn, inv, pf, pl = (defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(float)), {},
                                      defaultdict(lambda: defaultdict(float)), {}, {})
    debeta.accumulate_book_mtm(mtm, invsum, invn, inv, pf, pl, 0, [t], drift={}, mark_mode="mid", mark_state={}, ts=1,
                               fill_charge="taker", charge_ref="mark", mark_mid=300.0)
    assert TRADER not in mtm and TRADER not in inv, "no row for the trader"


def test_a_trader_counterparty_keeps_its_own_key_and_a_trader_maker_makes_no_row():
    cp = {}
    trades = [{"p": 300.0, "q": 2.0, "s": 0, "Ma": 7, "Ta": None, "Tt": TRADER},
              {"p": 300.0, "q": 1.0, "s": 0, "Ma": 7, "Ta": None},
              {"p": 300.0, "q": 5.0, "s": 1, "Ma": None, "Mt": TRADER, "Ta": 5}]
    debeta.accumulate_counterparties(cp, 0, trades)
    assert cp[7] == {TRADER: 2.0, debeta.MARKET_FLOW: 1.0}, "the trader's own key, the pool side the market's"
    assert TRADER not in cp, "a trader maker is not a maker the pool pays"


def test_the_placement_counts_skip_a_traders_notices():
    stub = SimpleNamespace(engine=SimpleNamespace(mode="exchange"), miner_stats={})
    notices = {7: [{"y": "RDPOL", "b": 0}], TRADER: [{"y": "RDPOL", "b": 0}, {"y": "ET", "i": 9, "b": 0}]}
    update_placement_stats(stub, notices, ts=5_000_000_000)
    assert 7 in stub.miner_stats and TRADER not in stub.miner_stats
    assert TRADER not in (getattr(stub, "debeta_msg_hist", {}) or {})


def test_a_restore_drops_trader_keyed_rows():
    state = {"debeta_capbuy_hist": {"7": {"0": {"1": 1.0}}, str(TRADER): {"0": {"1": 2.0}}},
             "volume_sums": {"7": {"0": 1.0}, str(TRADER): {"0": 3.0}}}
    assert set(persistence.without_bound_traders(state["debeta_capbuy_hist"])) == {"7"}
    assert set(persistence.without_bound_traders(state["volume_sums"])) == {"7"}
    assert persistence.without_bound_traders({7: 1, "x": 2}) == {7: 1, "x": 2}, "a non-numeric key passes"
    src = __import__("inspect").getsource(persistence)
    assert "volume_data = without_bound_traders(data[name])" in src
    assert src.count("without_bound_traders(validator_state.get(name) or {})") == 2, "both history loaders"


def test_the_parity_record_skips_a_none_side_as_every_accumulator_does():
    """A bound trader's fill against the pool reaches fills_applied with both sides None, its own fill against a miner
    with one side None (int(None) failed the exchange validator's reward every cycle after the first such fill). The record names the miner's side alone and nothing for a pool fill."""
    trades = [{"p": 10.0, "q": 0.9995, "s": 0, "Ma": None, "Ta": None, "Tt": TRADER},
              {"p": 10.0, "q": 1.0, "s": 1, "Ma": 7, "Ta": None, "Tt": TRADER},
              {"p": 10.0, "q": 2.0, "s": 0, "Ma": -1, "Ta": 5}]
    assert debeta.fills_applied(trades) == {7: [1, 1.0], 5: [1, 2.0]}
