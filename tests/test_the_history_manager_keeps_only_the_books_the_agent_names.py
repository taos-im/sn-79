# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The example miner's history manager keeps history for the books the agent names, and its rebuild workers go with
the miner.

At 256 books the ImbalanceAgent's StateHistoryManager rebuilt every book's history every round in worker processes,
whose memory grew with the book count, and the workers could outlive a miner removed from pm2. The manager now takes
the books to keep (a count, the first so many of each state, or the ids), the agent trades those same books, idle
workers exit, and the executor is shut down with the process.
"""
import inspect
from types import SimpleNamespace

import taos.im.utils.history as hist
from taos.im.agents import StateHistoryManager, parse_history_books


def _manager(books=None):
    m = StateHistoryManager.__new__(StateHistoryManager)
    m.books = StateHistoryManager.normalise_books(books)
    return m


def test_the_books_kept_are_the_count_the_ids_or_all():
    state_books = {b: SimpleNamespace(id=b) for b in (3, 0, 7, 1)}
    assert sorted(_manager(None).kept(state_books)) == [0, 1, 3, 7]
    assert sorted(_manager(2).kept(state_books)) == [0, 1], "a count keeps the first so many ids in order"
    assert sorted(_manager({7, 3, 99}).kept(state_books)) == [3, 7], "ids keep those present"


def test_the_agents_parameter_reads_a_count_or_a_list_of_ids():
    assert parse_history_books(None) is None
    assert parse_history_books("") is None
    assert parse_history_books("8") == 8
    assert parse_history_books(" 3, 5 ,8") == {3, 5, 8}
    assert parse_history_books(16) == 16


def test_the_update_rebuilds_the_kept_books_only():
    src = inspect.getsource(StateHistoryManager.update)
    assert "books = self.kept(state.books)" in src
    assert "book_batches(list(books.keys()), self.parallel_workers)" in src
    assert "for book_id, book in state.books.items():" not in src, "every loop of the update reads the kept books"


def test_idle_rebuild_workers_exit_and_the_executor_is_shut_down_with_the_process():
    src = inspect.getsource(hist.batch_history)
    assert "get_reusable_executor(max_workers=len(batches), timeout=" in src, "idle workers must time out"
    assert "atexit" in inspect.getsource(hist), "the executor is shut down with the process"
