# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""A third mark leg beside the paid and the alternative marks, published and never paid in 0.6.9, in which each
position is valued at its close-out against the book's published levels (book_closeout_price). The leg carries the
paid mid's own path on its own accumulators (as the alternative leg does) plus a per-uid adjustment series: at every
batch each uid's liquidity adjustment, its inventory times the close-out price less the mid, is brought to its
current value, so a mid that moves on a thin touch revalues a large holder by what the book would pay and not by the
touch's move. scoring.debeta.mark_closeout: publish (default) or off. The scorer derives the leg's skill with the
paid leg's floor rule and bar, the report publishes debeta_skill_mark_closeout and debeta_skill_net_alpha_mark_closeout
per uid; pay reads the paid mark alone."""
import inspect
from types import SimpleNamespace

from taos.im.config import debeta_defaults
from taos.im.validator import trade, report, reward


def _t(p, q, s, ma, ta):
    return {"p": p, "q": q, "s": s, "Ma": ma, "Ta": ta}


THIN = {"b": [{"p": 100.0, "q": 1.0}, {"p": 90.0, "q": 50.0}], "a": [{"p": 100.2, "q": 1.0}, {"p": 110.0, "q": 50.0}]}


def test_the_dial_defaults_to_publish_and_the_leg_names_are_classified():
    assert debeta_defaults()["mark_closeout"] == "publish"
    for n in ("debeta_mtm_co", "debeta_invsum_co", "debeta_invn_co", "debeta_drift_co", "debeta_inv_co", "debeta_adj_co",
              "debeta_pfirst_co", "debeta_plast_co", "debeta_mark_state_co",
              "debeta_mtm_co_hist", "debeta_invsum_co_hist", "debeta_invn_co_hist", "debeta_drift_co_hist"):
        assert n in trade.CO_MARK_STATE, n


def test_a_long_on_a_thin_book_is_marked_down_by_its_own_close_out_and_the_discount_unwinds_when_it_closes():
    v = SimpleNamespace()
    trade.init_closeout_mark_state(v)
    # uid 5 buys 10 at the bid from the background: the mid is 100.1, the close-out of 10 walks 1 at 100 and 9 at 90
    trade.accumulate_closeout_mark(v, 0, [_t(100.0, 10.0, 1, 5, -1)], THIN, 0.0, ts=1)
    closeout = trade.book_closeout_price(THIN, 10.0)
    assert closeout == (1.0 * 100.0 + 9.0 * 90.0) / 10.0
    assert v.debeta_inv_co[0][5] == 10.0
    assert v.debeta_adj_co[5][0] == 10.0 * (closeout - 100.1)
    assert v.debeta_mtm_co[5][0] == 10.0 * (closeout - 100.1), "the paid path books nothing on a still mid; the discount is the whole move"
    assert v.debeta_mtm_co_hist[5][0][1] == v.debeta_mtm_co[5][0]
    # the same book again: the adjustment stands, nothing more is booked
    trade.accumulate_closeout_mark(v, 0, [_t(100.2, 1.0, 0, -1, 7)], THIN, 0.0, ts=2)
    assert v.debeta_mtm_co[5][0] == 10.0 * (closeout - 100.1)
    # uid 5 sells the 10 back at the bid: the inventory is flat and the discount unwinds to zero
    trade.accumulate_closeout_mark(v, 0, [_t(100.0, 10.0, 1, -1, 5)], THIN, 0.0, ts=3)   # uid 5 as the taker sells
    assert v.debeta_inv_co[0][5] == 0.0 and v.debeta_adj_co[5][0] == 0.0
    assert abs(v.debeta_mtm_co[5][0]) < 1e-9


def test_a_pushed_mid_revalues_a_large_holder_by_the_book_not_the_push():
    v = SimpleNamespace()
    trade.init_closeout_mark_state(v)
    trade.accumulate_closeout_mark(v, 0, [_t(100.0, 10.0, 1, 5, -1)], THIN, 0.0, ts=1)
    before = v.debeta_mtm_co[5][0]
    # the touch moves up 5 bp with one thin order on each side; the depth behind it is unchanged
    pushed = {"b": [{"p": 100.5, "q": 0.1}, {"p": 90.0, "q": 50.0}], "a": [{"p": 100.7, "q": 0.1}, {"p": 110.0, "q": 50.0}]}
    trade.accumulate_closeout_mark(v, 0, [_t(100.7, 0.1, 0, -1, 7)], pushed, 0.0, ts=2)
    paid_move = 10.0 * (100.6 - 100.1)                    # the move between the two mid marks
    co_move = v.debeta_mtm_co[5][0] - before               # what the close-out mark pays
    expected = 10.0 * (trade.book_closeout_price(pushed, 10.0) - trade.book_closeout_price(THIN, 10.0))
    assert abs(co_move - expected) < 1e-9
    assert co_move < 0.2 * paid_move, "a thin touch's move revalues the holder by the touch's share of its size, not the whole"


def test_the_call_site_runs_the_leg_under_the_dial_and_the_leg_is_pruned_shifted_reset_and_persisted():
    src = inspect.getsource(trade.update_trade_volumes)
    assert "_mark_closeout = str(debeta_dial(_debeta_cfg, 'mark_closeout'))" in src
    assert "if _mark_closeout != 'off':" in src and "accumulate_closeout_mark(self, bookId, de_trades, book, _mark_floor_k" in src
    tsrc = inspect.getsource(trade)
    for name in ("debeta_mtm_co_hist", "debeta_invsum_co_hist", "debeta_invn_co_hist", "debeta_drift_co_hist"):
        assert tsrc.count(name) >= 4, f"{name}: init, prune, shift and restore"
    assert "self.debeta_mark_state_co = {}" in tsrc and "'debeta_mtm_co'" in inspect.getsource(trade.reset_agent_histories)
    assert "'debeta_adj_co'" in inspect.getsource(trade.reset_agent_histories)
    from taos.im.validator import persistence, scoring_shadow
    assert "debeta_mtm_co_hist" in persistence._DEBETA_HIST3 and "debeta_drift_co_hist" in persistence._DEBETA_HIST2
    psrc = inspect.getsource(persistence)
    assert 'out["debeta_inv_co"]' in psrc and 'out["debeta_adj_co"]' in psrc and 'out["debeta_plast_co"]' in psrc
    assert "debeta_mtm_co" in scoring_shadow._DEBETA_DD2 and "debeta_adj_co" in scoring_shadow._DEBETA_DD2
    assert "debeta_mark_state_co" in scoring_shadow._DEBETA_PLAIN


def test_the_scorer_publishes_the_close_out_skill_per_uid():
    import importlib.util
    import pathlib
    spec = importlib.util.spec_from_file_location("pg", pathlib.Path(__file__).with_name("test_debeta_presence_gate.py"))
    pg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pg)
    v = pg._fake_validator()
    trade.init_closeout_mark_state(v)
    for b in range(6):
        for k in range(1, 6):
            book = {"b": [{"p": 99.9 + 0.5 * k, "q": 1}], "a": [{"p": 100.1 + 0.5 * k, "q": 1}]}
            trade.accumulate_closeout_mark(v, b, [_t(100.0 + 0.5 * k, 1.0, 0, -1, 1), _t(100.0 + 0.5 * k, 1.0, 1, 2, -1)], book, 0.0, ts=k)
    scores = reward.compute_debeta_scores(v)
    assert scores
    d = v._debeta_last["detail"] if isinstance(getattr(v, "_debeta_last", None), dict) and "detail" in v._debeta_last else v.debeta_detail
    assert any("skill_mark_closeout" in dd for dd in d.values())
    assert all("skill_net_alpha_mark_closeout" in dd for dd in d.values() if "skill_mark_closeout" in dd)
    rsrc = inspect.getsource(report)
    assert "('skill_mark_closeout', 'debeta_skill_mark_closeout')" in rsrc
    assert "('skill_net_alpha_mark_closeout', 'debeta_skill_net_alpha_mark_closeout')" in rsrc
