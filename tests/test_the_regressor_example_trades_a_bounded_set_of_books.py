# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The regressor example trades a bounded set of books by default: its work per book on every state is tens of
milliseconds, so over every book of a 384-book layout a response outlasts the validator's round and the requests behind
it arrive too old to verify. `books` takes a count (the first so many ids of each state), ids ("3,5,8"), or 0 for every
book, as ImbalanceAgent's history_books does."""
import ast
import pathlib

from taos.im.agents import parse_history_books

AGENT = pathlib.Path(__file__).resolve().parents[1] / "agents" / "SimpleRegressorAgent.py"


def _respond(tree):
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "respond")


def test_the_books_setting_defaults_to_sixteen():
    src = AGENT.read_text()
    assert "self.books = parse_history_books(getattr(self.config, 'books', 16))" in src


def test_respond_walks_the_selected_books_not_every_book_of_the_state():
    respond = _respond(ast.parse(AGENT.read_text()))
    loops = [n for n in ast.walk(respond) if isinstance(n, ast.For)]
    outer = loops[0]
    assert isinstance(outer.iter, ast.Name) and outer.iter.id == "book_ids", (
        "respond's book loop runs over every book of the state again")


def test_a_count_ids_or_zero_select_as_the_history_manager_does():
    assert parse_history_books(16) == 16
    assert parse_history_books("0") is None and parse_history_books(0) is None
    assert parse_history_books("3,5,8") == {3, 5, 8}
