# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""A lazily decoded state survives a deep copy and a pickle.

With --agent.params lazy_load=1 the miner hands its agent LazyBook objects built without pydantic's __init__. An agent
that copies the state for its history (ImbalanceAgent: state.model_copy(deep=True)) got a copy rebuilt without the
model's slots, and its next read raised AttributeError on __pydantic_extra__. A copy of a lazy book is a lazy book over a copy of its wire dict, and a pickle carries the same.
"""
import copy
import pickle

from taos import __spec_version__
from taos.im.protocol import MarketSimulationStateUpdate
from taos.im.protocol.lazy import LazyBook, LazyBooks
from taos.im.utils.compress import compress

RAW = {"i": 0, "r": 0.4, "b": [{"p": 300.0, "q": 1.5, "o": None}], "a": [{"p": 300.5, "q": 2.0, "o": None}], "e": []}


def _lazy_state():
    books = {0: dict(RAW), 1: dict(RAW, i=1, r=0.25)}
    synapse = MarketSimulationStateUpdate.parse_dict({"timestamp": 1, "books": books})
    object.__setattr__(synapse, "accounts", {5: {}})
    object.__setattr__(synapse, "notices", {5: []})
    object.__setattr__(synapse, "config", None)
    synapse.version = __spec_version__
    wire = synapse.compress(level=1, engine="lz4",
                            compressed_books=compress(books, level=1, engine="lz4", version=__spec_version__))
    received = MarketSimulationStateUpdate(**wire.model_dump())
    received.decompress(lazy=True)
    return received


def test_a_deep_copy_of_a_lazy_book_reads_as_the_original():
    book = LazyBooks({0: RAW})[0]
    assert book.bids[0].price == 300.0
    twin = copy.deepcopy(book)
    assert isinstance(twin, LazyBook)
    assert twin.id == 0 and twin.MTR == 0.4 and twin.bids[0].price == 300.0 and twin.asks[0].quantity == 2.0
    twin._raw["r"] = 0.9
    assert book.MTR == 0.4, "the copy's wire dict is its own"


def test_an_agent_copying_a_lazily_decoded_state_keeps_reading_it():
    received = _lazy_state()
    assert received.books[0].MTR == 0.4
    kept = received.model_copy(deep=True)
    assert {b: kept.books[b].MTR for b in (0, 1)} == {0: 0.4, 1: 0.25}
    assert kept.books[1].bids[0].price == 300.0 and kept.books[1].id == 1


def test_a_lazy_book_pickles_and_unpickles_as_itself():
    book = LazyBooks({0: RAW})[0]
    back = pickle.loads(pickle.dumps(book))
    assert isinstance(back, LazyBook) and back.MTR == 0.4 and back.asks[0].price == 300.5


def test_a_state_whose_books_and_accounts_were_already_read_still_deep_copies():
    received = _lazy_state()
    for b in (0, 1):
        book = received.books[b]
        _ = book.bids[0].price, book.asks[0].quantity, list(book.events)
    _ = received.accounts[5].data if hasattr(received.accounts[5], "data") else received.accounts[5]
    kept = received.model_copy(deep=True)
    assert kept.books[0].bids[0].price == 300.0 and kept.books[1].MTR == 0.25
    assert copy.deepcopy(received.books[1]).asks[0].price == 300.5
