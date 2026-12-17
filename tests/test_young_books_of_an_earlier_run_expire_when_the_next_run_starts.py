"""Books noted young at a boundary stay young for one lookback of that run's clock, and follow the change map
meanwhile. The next run's clock starts at zero again, so a boundary there must not keep them: by then they have
existed for a whole run, and the skill bar would otherwise count a class's kept books as new at every run's first
lookback."""
from types import SimpleNamespace

from taos.im.validator import trade

SPAN = 3600 * 10**9


def _boundary(holder, new_books, start, dest=None):
    ch = {"books": {b: "new" for b in new_books}, "dest": dest}
    trade.note_young_books(holder, ch, start, SPAN)
    return holder._debeta_young_books


def test_young_books_of_an_earlier_run_are_forgotten_when_the_next_run_starts_at_zero():
    holder = SimpleNamespace()
    assert _boundary(holder, [10, 11], 0)["since"] == {10: 0, 11: 0}
    # the next run: its clock starts at zero again, the layout keeps every book, nothing starts empty
    young = _boundary(holder, [], 0, dest={10: 10, 11: 11})
    assert young == {}, "a book young for a whole run is not young in the next"


def test_young_books_follow_the_map_within_one_run_and_age_out_after_a_lookback():
    holder = SimpleNamespace()
    _boundary(holder, [10], 0)
    # a second boundary of the same run half a lookback later moves book 10 to 20 and adds 30
    young = _boundary(holder, [30], SPAN // 2, dest={10: 20})
    assert young["since"] == {20: 0, 30: SPAN // 2}
    # just over a lookback after the first boundary, book 20 has aged out and book 30 has not
    young = _boundary(holder, [], SPAN + 1, dest={20: 20, 30: 30})
    assert young["since"] == {30: SPAN // 2}
