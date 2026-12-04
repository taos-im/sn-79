"""The capture mid weighs its voters by size, each print's weight capped at the floor reference's median print.

The capture reference of a fill is the mean of its print and the W nearest prints a side that clear its dust floor,
each voter weighted by its size up to the median background print the floor is taken from (the floor over
DUST_FLOOR_FRAC): a small print moves the reference by its size and a print of any larger size counts as one median
print. The floor and the reach are unchanged.
"""
from taos.im.validator import debeta as m

W, REACH = 15, 120


def _mid(prices, sizes, floor, i, market=False, bgs=None):
    floors = [floor] * len(prices)
    return m._floored_mean_at(prices, sizes, floors, bgs or [True] * len(prices), i, W, REACH, market)


def test_small_prints_just_over_the_floor_move_the_reference_by_their_size():
    # 11 prints of 1,000 at 100.00 and 20 of 110 at 100.05, the floor 100 (median 1,000)
    prices = [100.0] * 11 + [100.05] * 20
    sizes = [1000.0] * 11 + [110.0] * 20
    mid = _mid(prices, sizes, 100.0, 15)
    assert 100.005 < mid < 100.012, mid     # the unweighted mean of the same prints is 100.032


def test_a_print_larger_than_the_median_counts_as_one_median_print():
    prices = [100.0] * 15 + [101.0] + [100.0] * 15
    big = _mid(prices, [1000.0] * 15 + [100000.0] + [1000.0] * 15, 100.0, 15)
    one = _mid(prices, [1000.0] * 15 + [1000.0] + [1000.0] * 15, 100.0, 15)
    assert abs(big - one) < 1e-9, (big, one)
    assert abs(one - (100.0 + 1.0 / 31)) < 1e-9


def test_equal_sizes_give_the_plain_mean_and_the_cap_is_per_print():
    prices = [100.0] * 10 + [100.1] * 11 + [100.0] * 10
    assert abs(_mid(prices, [500.0] * 31, 100.0, 15) - (100.0 + 1.1 / 31)) < 1e-9
    # one 5,000 print at 100.1 counts as one median print (the floor 50 names a median of 500); ten prints of 500
    # at 100.1 count ten: each print's vote is its size, capped at the median print
    whole = _mid([100.0] * 15 + [100.1] + [100.0] * 15, [500.0] * 15 + [5000.0] + [500.0] * 15, 50.0, 15)
    split = _mid([100.0] * 15 + [100.1] * 10 + [100.0] * 15, [500.0] * 15 + [500.0] * 10 + [500.0] * 15, 50.0, 20)
    assert abs(whole - (100.0 + 0.1 / 31)) < 1e-9 and split > whole, (whole, split)


def test_the_floor_and_the_reach_are_unchanged_and_market_votes_still_select_the_voters():
    prices = [100.0] * 31
    sizes = [5.0] * 31   # every print under a floor of 100: nothing votes, no reference
    assert _mid(prices, sizes, 100.0, 15) is None
    bgs = [False] * 31
    bgs[15] = True
    assert _mid(prices, [1000.0] * 31, 100.0, 15, market=True, bgs=bgs) == 100.0


def test_the_centered_mids_and_the_live_window_read_the_same_weighted_reference():
    prices = [100.0] * 11 + [100.05] * 20
    sizes = [1000.0] * 11 + [110.0] * 20
    floors = m.running_floors(sizes, [True] * 31, 0.0)
    mids = m.centered_mid_floored(prices, sizes, floors, W)
    st = {"prices": prices, "sizes": sizes, "floors": floors, "bgs": [True] * 31, "base": 0, "market": False}
    assert abs(mids[15] - m._floored_mid_at(st, 15, W)) < 1e-12
