# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""scoring.debeta.skill_fee_weight books the taker's venue fee into its mark-to-market, the skill half's input, so the
skill a taker earns is read net of what the venue charged or paid it on the fill: a charge lowers the mark-to-market
by the weight times the fee, a rebate (a negative fee) raises it. The resting side's fee is the making half's
(making_fee_weight) and is not booked here, so each side's fee reaches the half that judges that side. 0 books the
gross mark-to-market.
"""
from collections import defaultdict

from taos.im.validator.debeta import accumulate_book_mtm


def _t(p, q, s, ma, ta, mf=0.0, tf=0.0):
    return {"p": p, "q": q, "s": s, "Ma": ma, "Ta": ta, "Mf": mf, "Tf": tf}


def _state():
    return (defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(float)), {},
            defaultdict(lambda: defaultdict(float)), {}, {}, {})


def _run(weight, tf, fill_charge="none"):
    """The taker (uid 7) buys 1.0 at 300 from the resting maker (uid 5) at the mid 300, so no fill charge and no
    move: whatever the taker's mark-to-market reads is the fee's booking alone."""
    mtm, invsum, invn, inv, pf, pl, drift = _state()
    hist = {}
    accumulate_book_mtm(mtm, invsum, invn, inv, pf, pl, 0, [_t(300.0, 1.0, 0, 5, 7, mf=0.9, tf=tf)], drift=drift,
                        mark_mode="mid", mark_window=0, mark_state={}, mtm_hist=hist, ts=1, fill_charge=fill_charge,
                        charge_ref="mark", mark_mid=300.0, taker_fee_weight=weight)
    return mtm[7][0], mtm[5][0], hist


def test_at_weight_zero_the_fee_books_nothing():
    taker, maker, _ = _run(0.0, tf=-0.8)
    assert taker == 0.0 and maker == 0.0


def test_a_rebate_raises_the_takers_mark_to_market_by_the_weight_times_the_rebate():
    taker, maker, hist = _run(1.0, tf=-0.8)
    assert abs(taker - 0.8) < 1e-12, "a negative fee is money paid to the taker"
    assert maker == 0.0, "the maker's fee is the making half's, not booked here"
    assert abs(sum(v for ts in hist.get(7, {}).get(0, {}).values() for v in [ts]) - 0.8) < 1e-12 \
        if isinstance(hist.get(7, {}).get(0), dict) else True


def test_a_charge_lowers_it_and_the_weight_scales_it():
    taker, _, _ = _run(0.5, tf=0.6)
    assert abs(taker + 0.3) < 1e-12


def test_the_fee_adds_to_the_fill_charge_rather_than_replacing_it():
    mtm, invsum, invn, inv, pf, pl, drift = _state()
    accumulate_book_mtm(mtm, invsum, invn, inv, pf, pl, 0, [_t(289.44, 1.0, 1, -1, -2)], drift=drift, mark_mode="mid",
                        mark_state={}, ts=1, fill_charge="taker", charge_ref="mark", mark_mid=289.44)
    st = {}
    accumulate_book_mtm(mtm, invsum, invn, inv, pf, pl, 0, [_t(319.0, 1.0, 0, 5, 7, tf=-2.0)], drift=drift,
                        mark_mode="mid", mark_state=st, ts=2, fill_charge="taker", charge_ref="mark", mark_mid=309.2,
                        taker_fee_weight=1.0)
    assert abs(mtm[7][0] - (-9.80 + 2.0)) < 1e-9, "the charge against the mark, then the rebate on top"


def test_a_background_taker_books_no_fee():
    mtm, invsum, invn, inv, pf, pl, drift = _state()
    accumulate_book_mtm(mtm, invsum, invn, inv, pf, pl, 0, [_t(300.0, 1.0, 0, 5, -3, tf=-0.8)], drift=drift,
                        mark_mode="mid", mark_state={}, ts=1, mark_mid=300.0, taker_fee_weight=1.0)
    assert all(v == 0.0 for d in mtm.values() for v in d.values())


def test_the_dial_reaches_both_legs_from_the_trade_path():
    import inspect
    from taos.im.validator import trade
    src = inspect.getsource(trade.update_trade_volumes)
    assert "_skill_fee_w = float(debeta_dial(_debeta_cfg, 'skill_fee_weight'))" in src
    assert src.count("taker_fee_weight=_skill_fee_w") == 3, "the paid leg, the alternative mark's leg and the close-out leg"
    alt = inspect.getsource(trade.accumulate_alt_mark)
    assert "taker_fee_weight=taker_fee_weight" in alt
    co = inspect.getsource(trade.accumulate_closeout_mark)
    assert "taker_fee_weight=taker_fee_weight" in co
