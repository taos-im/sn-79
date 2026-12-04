# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""A shadow-parity mismatch names the fills each side applied on the last state.

A report that named only the structures and the uids could not place a divergence of the scoring child's
mark-to-market from main's. Both sides record, per state, the fills they applied per uid and book (count and signed
quantity), ship them with the parity vectors, and a debeta_mtm mismatch lists the books where the two sides'
last-state fills differ, or says they were equal, so the divergence is placed in that state or before it.
"""
import test_scoring_shadow as tss
import test_shadow_snapshot_completeness as tsc
import taos.im.validator.scoring_shadow as ss
from taos.im.validator.debeta import fills_applied
from taos.im.validator.trade import update_trade_volumes

_S = tss._S


def test_fills_applied_gives_each_uid_its_signed_quantity_per_book():
    # s == 0: the taker buys and the maker sells; s == 1: the maker buys and the taker sells; background uids are skipped
    trades = [{"Ta": 1, "Ma": 2, "s": 0, "q": 3.0, "p": 100.0}, {"Ta": 1, "Ma": 2, "s": 1, "q": 1.0, "p": 100.0},
              {"Ta": -5, "Ma": 2, "s": 0, "q": 2.0, "p": 100.0}]
    out = fills_applied(trades)
    assert out[1] == [2, 2.0] and out[2] == [3, -4.0] and -5 not in out


def test_both_sides_carry_the_same_last_state_fills_in_their_parity_vectors():
    main = tss._fresh_main()
    rounds = tsc._debeta_rounds(1, 4)
    for st in rounds[:2]:
        update_trade_volumes(main, st)
    shadow = tss._snapshot_to_shadow(main)
    for st in rounds[2:]:
        update_trade_volumes(main, st)
        update_trade_volumes(shadow, st)
    mine, theirs = ss.parity_vectors(main)["fills_last"], ss.parity_vectors(shadow)["fills_last"]
    assert mine and mine == theirs
    # only the last state's fills: the third round's are gone
    last_books = {b for bk in mine.values() for b in bk}
    assert last_books, "the last state's fills name their books"


def test_the_diff_names_the_books_where_the_sides_applied_different_fills():
    mine = {7: {0: [2, 5.0], 1: [1, -1.0]}, 8: {0: [1, 1.0]}}
    theirs = {7: {0: [2, -5.0], 1: [1, -1.0]}, 8: {0: [1, 1.0]}}
    d = ss.fills_last_diff(mine, theirs, 7)
    assert d == {0: ([2, 5.0], [2, -5.0])}
    assert ss.fills_last_diff(mine, theirs, 8) == {}
    assert ss.fills_last_diff(mine, {}, 7) == {0: ([2, 5.0], None), 1: ([1, -1.0], None)}


def test_a_side_handed_on_as_none_is_left_out_not_an_error():
    """A pool fill's side and a bound trader's side (debeta._scored_sides) reach the accounting as None; the fill
    counts for whichever side is a scored uid, and a fill with no scored side counts for nobody (a bound
    trader's fill against the pool failed the exchange validator's reward with int(None))."""
    from taos.im.validator.debeta import fills_applied
    trades = [
        {"q": 2.0, "s": 0, "Ta": None, "Ma": None},   # a trader buys from the pool
        {"q": 1.0, "s": 0, "Ta": 5, "Ma": None},      # a miner buys from the pool
        {"q": 3.0, "s": 1, "Ta": None, "Ma": 7},      # a trader sells into a miner's resting bid
    ]
    assert fills_applied(trades) == {5: [1, 1.0], 7: [1, 3.0]}
