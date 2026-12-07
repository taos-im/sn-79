# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""RandomMakerAgent makes a market on the exchange as well as in the simulation.

On the exchange a book with no resting orders shows no levels: the price is the subnet's pool, which the agent
base class keeps in self._pools. The example skipped every such book, so on an exchange where nobody rests orders
it quoted nothing at all. It also quoted every book of the state on every round, which at 256 books needs over
2 GB per miner, and never stopped stacking orders on a book until their expiry, so a small balance ran out
within a few rounds.

`books` takes a count (the first so many ids), ids ("3,5,8") or nothing for every book, as the other examples'
book settings do. `max_open_per_side` caps the agent's own resting orders on each side of a book (0, the
default, does not cap). `min_quote_size` and `max_quote_size` size an order in quote (TAO) instead of base, so
one setting suits books whose prices differ a hundredfold. Unset, the agent behaves as before."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

AGENT = Path(__file__).resolve().parents[1] / "agents" / "RandomMakerAgent.py"


def _load():
    spec = importlib.util.spec_from_file_location("_probe_random_maker", AGENT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_probe_random_maker"] = mod
    spec.loader.exec_module(mod)
    return mod


class _Bal:
    def __init__(self, free):
        self.free = free
        self.total = free


class _Order:
    def __init__(self, side, price):
        self.side = side
        self.price = price
        self.id = 7


class _Acct:
    def __init__(self, quote=100.0, base=100.0, orders=()):
        self.quote_balance = _Bal(quote)
        self.base_balance = _Bal(base)
        self.quote_loan = self.base_loan = 0.0
        self.quote_collateral = self.base_collateral = 0.0
        self.fees = SimpleNamespace(maker_fee_rate=0.0)
        self.orders = list(orders)


class _Level:
    def __init__(self, price):
        self.price = price


class _Book:
    def __init__(self, bids=(), asks=()):
        self.bids = [_Level(p) for p in bids]
        self.asks = [_Level(p) for p in asks]


class _Books(dict):
    """A state's books that records which were read; iterating them all is what a lazy state cannot afford."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.read = []

    def __getitem__(self, key):
        self.read.append(key)
        return super().__getitem__(key)

    def items(self):
        raise AssertionError("the agent built every book of the state instead of its own slice")

    def values(self):
        raise AssertionError("the agent built every book of the state instead of its own slice")


class _Resp:
    def __init__(self, exchange_mode):
        self.exchange_mode = exchange_mode
        self.orders = []
        self.cancels = []

    def limit_order(self, **kw):
        self.orders.append(kw)

    def cancel_order(self, book_id, order_id):
        self.cancels.append((book_id, order_id))


def _agent(monkeypatch, exchange, **params):
    mod = _load()
    monkeypatch.setattr(mod.GenTRXAgent, "initialize", lambda self: None)
    cls = mod.RandomMakerAgent
    agent = cls.__new__(cls)
    base = dict(min_quantity=1.0, max_quantity=1.0, expiry_period=60_000_000_000, max_fee_rate=0.01,
                min_leverage=0.0, max_leverage=0.0)
    base.update(params)
    agent.config = SimpleNamespace(**base)
    agent.initialize()
    agent.simulation_config = SimpleNamespace(priceDecimals=8, volumeDecimals=8)
    agent.min_order_size = lambda book_id: 0.0
    agent._pools = {}
    resp = _Resp(exchange)
    agent.make_response = lambda *a, **k: resp
    return mod, agent, resp


def _sides(resp, book_id):
    return sorted(o["direction"].name for o in resp.orders if o["book_id"] == book_id)


def test_unset_the_agent_quotes_every_book_of_the_state_as_before(monkeypatch):
    mod, agent, resp = _agent(monkeypatch, exchange=False)
    agent.accounts = {b: _Acct() for b in (0, 1, 2)}
    books = {b: _Book(bids=[99.0], asks=[101.0]) for b in (0, 1, 2)}
    agent.respond_simulation(SimpleNamespace(books=books))
    assert {o["book_id"] for o in resp.orders} == {0, 1, 2}


def test_books_ids_quote_only_those_books_and_build_no_other(monkeypatch):
    mod, agent, resp = _agent(monkeypatch, exchange=False, books="2,3")
    agent.accounts = {b: _Acct() for b in range(6)}
    books = _Books({b: _Book(bids=[99.0], asks=[101.0]) for b in range(6)})
    agent.respond_simulation(SimpleNamespace(books=books))
    assert {o["book_id"] for o in resp.orders} == {2, 3}
    assert sorted(set(books.read)) == [2, 3], f"books built outside the slice: {sorted(set(books.read))}"


def test_books_count_takes_the_first_ids(monkeypatch):
    mod, agent, resp = _agent(monkeypatch, exchange=False, books=2)
    agent.accounts = {b: _Acct() for b in range(5)}
    books = _Books({b: _Book(bids=[99.0], asks=[101.0]) for b in (4, 0, 3, 1, 2)})
    agent.respond_simulation(SimpleNamespace(books=books))
    assert {o["book_id"] for o in resp.orders} == {0, 1}


def test_a_count_from_the_launcher_arrives_as_a_float_and_still_counts(monkeypatch):
    # the miner's --agent.params turns every value it can into a float (taos/common/config ParseKwargs)
    mod, agent, resp = _agent(monkeypatch, exchange=False, books=2.0, max_open_per_side=1.0)
    agent.accounts = {b: _Acct() for b in range(4)}
    agent.respond_simulation(SimpleNamespace(books={b: _Book(bids=[99.0], asks=[101.0]) for b in range(4)}))
    assert {o["book_id"] for o in resp.orders} == {0, 1}


def test_an_empty_exchange_book_is_quoted_around_its_pool_price(monkeypatch):
    mod, agent, resp = _agent(monkeypatch, exchange=True, spread=0.02)
    agent.accounts = {7: _Acct(quote=10.0, base=10.0)}
    agent._pools = {7: {"price": 0.05}}
    agent.respond_simulation(SimpleNamespace(books={7: _Book()}))
    by_side = {o["direction"].name: o["price"] for o in resp.orders}
    assert by_side == {"BUY": pytest.approx(0.049), "SELL": pytest.approx(0.051)}, by_side


def test_an_empty_simulation_book_is_still_skipped(monkeypatch):
    mod, agent, resp = _agent(monkeypatch, exchange=False)
    agent.accounts = {7: _Acct()}
    agent._pools = {7: {"price": 0.05}}
    agent.respond_simulation(SimpleNamespace(books={7: _Book()}))
    assert resp.orders == []


def test_the_root_network_is_not_quoted_on_the_exchange(monkeypatch):
    mod, agent, resp = _agent(monkeypatch, exchange=True)
    agent.accounts = {0: _Acct(), 1: _Acct()}
    agent._pools = {0: {"price": 1.0}, 1: {"price": 0.05}}
    agent.respond_simulation(SimpleNamespace(books={0: _Book(), 1: _Book()}))
    assert {o["book_id"] for o in resp.orders} == {1}


def test_the_open_order_cap_holds_each_side_at_its_count(monkeypatch):
    mod, agent, resp = _agent(monkeypatch, exchange=False, max_open_per_side=2)
    D = mod.OrderDirection
    agent.accounts = {1: _Acct(orders=[_Order(D.BUY, 98.0), _Order(D.BUY, 97.0), _Order(D.SELL, 103.0)])}
    agent.respond_simulation(SimpleNamespace(books={1: _Book(bids=[99.0], asks=[101.0])}))
    assert _sides(resp, 1) == ["SELL"], "a side at its cap took another order, or the side under it took none"


def test_quote_sizing_spends_its_quote_whatever_the_price(monkeypatch):
    mod, agent, resp = _agent(monkeypatch, exchange=True, min_quote_size=0.2, max_quote_size=0.2)
    agent.accounts = {1: _Acct(quote=10.0, base=1000.0), 2: _Acct(quote=10.0, base=1000.0)}
    agent._pools = {1: {"price": 0.004}, 2: {"price": 0.4}}
    agent.respond_simulation(SimpleNamespace(books={1: _Book(), 2: _Book()}))
    for o in resp.orders:
        assert o["quantity"] * o["price"] == pytest.approx(0.2, rel=0.03), o
