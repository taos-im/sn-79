# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""neuron.query_binary against a real bittensor axon (its FastAPI app and middleware, in process, no socket).

A binary request (taos.im.protocol.wire) carries the frames of the miner's JSON request, so it passes the axon's own
blacklist, signature and nonce checks, and its agent sees the state the JSON route delivers, lazily and eagerly; its
reply is read as it arrives. A request with a wrong signature or a replayed nonce is refused before its body is read. A
miner says it reads the wire in its replies and gets binary requests from the next round; one that answers 404 (no
binary route) gets the same request as JSON in the same round and JSON from then on.
"""
import asyncio
import dataclasses
import time
from types import SimpleNamespace

import bittensor as bt
import httpx
from bittensor_wallet import Keypair

from taos.im.protocol import FinanceAgentResponse, MarketSimulationStateUpdate, wire
from taos.im.protocol.models import OrderDirection
from taos.im.utils.compress import decompress, reply_bounds
from taos.im.validator.query import QueryService, build_axon_synapses

VALIDATOR = Keypair.create_from_uri("//Alice")
MINERS = {1: Keypair.create_from_uri("//Bob"), 2: Keypair.create_from_uri("//Charlie")}
BOOKS = 3


def _state():
    """A decoded state as the validator hands it to the query: each book's fundamental `f` where the engine gave one,
    and each account's traded volume `v`."""
    books = {b: {"i": b, "r": 0.5, "fs": {"mk": 0.0001, "tk": 0.0002},
                 "e": [{"y": "t", "i": 5, "t": 98, "s": 1, "p": 300.0, "q": 0.5, "Ma": 1, "Ta": 2, "Mi": 3, "Ti": 4,
                        "Mf": 0.0, "Tf": 0.0}],
                 "b": [{"p": 299.99, "q": 2.0, "o": [{"y": "o", "i": 9, "c": None, "t": 90, "q": 2.0, "s": 0,
                                                       "p": 299.99, "l": 0.0}]}],
                 "a": [{"p": 300.01, "q": 1.0, "o": None}]} for b in range(BOOKS)}
    books[0]["f"] = 101.5
    accounts = {a: {b: {"i": a, "b": b, "bb": {"c": "BASE", "t": 3.5, "f": 3.0, "r": 0.5, "i": 3.0},
                        "qb": {"c": "QUOTE", "t": 1000.0, "f": 990.0, "r": 10.0, "i": 1000.0}, "bl": 0.0, "ql": 0.0,
                        "bc": 0.0, "qc": 0.0, "o": [], "l": {}, "f": {"v": None, "m": 0.0001, "t": 0.0002},
                        "v": 2.5 if (a, b) == (1, 0) else 0.0}
                    for b in range(BOOKS)} for a in range(3)}
    notices = {a: [{"y": "RDPOL", "t": 97, "a": a, "b": 0, "o": 11, "c": None, "s": 0, "q": 1.0, "u": True, "m": "",
                    "l": 0.0, "f": 0, "p": 300.0}] for a in range(3)}
    return {"engine_mode": "simulation", "timestamp": 3_600_000_000_000, "version": 64, "config": None,
            "books": books, "accounts": accounts, "notices": notices}


def _built(uids=(1, 2)):
    """Each miner's JSON request, as the query process builds it for the round."""
    return build_axon_synapses(_state(), list(uids), 1, "lz4", 0)[1]


def _seen(state):
    """What an agent reads from a state update, lazy or not."""
    def dump(x):
        return x.parse().model_dump() if hasattr(x, "parse") else x.model_dump()
    return {"books": {b: dump(book) for b, book in state.books.items()},
            "accounts": {u: {b: dump(a) for b, a in accounts.items()} for u, accounts in state.accounts.items()},
            "notices": {u: [n.model_dump() for n in ns] for u, ns in state.notices.items()},
            "config": state.config, "timestamp": state.timestamp, "version": state.version,
            "validator": state.dendrite.hotkey}


def _axon(uid, port, binary=True, lazy=True):
    """A miner's axon as the stock miner sets it up: the JSON route, and the binary route unless binary is False."""
    keypair = MINERS[uid]
    axon = bt.Axon(wallet=SimpleNamespace(hotkey=keypair, coldkeypub=keypair), ip="127.0.0.1", port=port,
                   external_ip="127.0.0.1", external_port=port)
    axon.seen = {}

    def respond(state, route):
        axon.seen[route] = _seen(state)
        response = FinanceAgentResponse(agent_id=uid)
        response.limit_order(book_id=1, direction=OrderDirection.BUY, quantity=1.0, price=299.0)
        return response

    async def forward(synapse: MarketSimulationStateUpdate) -> MarketSimulationStateUpdate:
        synapse.decompress(lazy=lazy)
        synapse.response = respond(synapse, "json")
        if binary:
            synapse.response.wire = wire.VERSION
        return synapse.clear_inputs().compress()

    axon.attach(forward_fn=forward)
    if binary:
        wire.serve(axon, lambda state: respond(state, "binary"), lazy=lazy)
    return axon


class _Response:
    def __init__(self, response):
        self.r, self.status, self.headers = response, response.status_code, response.headers
        self.content_type = response.headers.get("content-type", "").split(";")[0]
        self.content_length = int(response.headers["content-length"]) if "content-length" in response.headers else None
        body = response.content

        class _Content:
            async def iter_any(self):
                yield body
        self.content = _Content()

    async def json(self):
        return self.r.json()


class _Post:
    def __init__(self, request):
        self.request = request

    async def __aenter__(self):
        return _Response(await self.request)

    async def __aexit__(self, *a):
        return False


class _Session:
    """aiohttp's post, delivered to each axon's app in process."""
    closed = False

    def __init__(self, axons):
        self.clients = {a.port: httpx.AsyncClient(transport=httpx.ASGITransport(app=a.app)) for a in axons}
        self.sent = []

    def post(self, url, headers, data, timeout):
        port = int(url.split(":")[2].split("/")[0])
        self.sent.append(SimpleNamespace(url=url, headers=dict(headers), body=data))
        return _Post(self.clients[port].post(url, headers=headers, content=data))


def _service(axons, said=None):
    dendrite = bt.Dendrite(wallet=VALIDATOR)
    session = dendrite._session = _Session(axons)
    svc = QueryService.__new__(QueryService)
    svc.dendrite, svc.wallet = dendrite, None
    svc.metagraph = SimpleNamespace(axons=[a.info() for a in axons], uids=list(range(1, len(axons) + 1)))
    svc.config = SimpleNamespace(neuron=SimpleNamespace(timeout=3.0, global_query_timeout=4.0, query_prebuilt=True,
                                                        query_binary=True))
    svc._binary_uids = dict(said or {})
    return svc, session


def _round(svc):
    """One prebuilt round as query_miners runs it: send, read, check, note who reads the wire."""
    uids = svc.metagraph.uids
    binary = svc._binary_round(uids)
    responses, _ = asyncio.run(QueryService._query_prebuilt(svc, _built(uids), uids, set(), time.time(), 3.0,
                                                            binary=binary, bounds=reply_bounds(BOOKS, 100)))
    request = {"version": 64, "books": {}, "book_count": BOOKS, "book_ids": list(range(BOOKS)), "volume_sums": {}}
    QueryService.validate_responses(svc, responses, request, set())
    svc._note_wire(responses)
    return binary, responses


def test_the_binary_body_carries_the_json_requests_own_frames():
    synapse = _built([1])[1]
    fields, state = wire.read_request(wire.request_of(synapse))
    assert (fields.timestamp, fields.version, fields.engine) == (3_600_000_000_000, 64, "lz4")
    assert state == decompress(synapse.compressed, "lz4", 64)


def test_the_binary_route_delivers_the_json_routes_state():
    for lazy in (True, False):
        axon = _axon(1, 9101, lazy=lazy)
        svc, _ = _service([axon])
        assert _round(svc)[0] == set()  # JSON: uid 1 has not said it reads the wire yet
        assert _round(svc)[0] == {1}  # binary: the same state, built again
        assert set(axon.seen) == {"json", "binary"}
        assert axon.seen["binary"] == axon.seen["json"]
        seen = axon.seen["binary"]
        assert seen["books"][0]["f"] == 101.5 and seen["books"][1]["f"] is None
        assert seen["accounts"][1][0]["v"] == 2.5 and seen["accounts"][1][1]["v"] == 0.0
        assert len(seen["books"]) == BOOKS and list(seen["notices"]) == [1]
        assert seen["timestamp"] == 3_600_000_000_000 and seen["version"] == 64
        assert seen["validator"] == VALIDATOR.ss58_address


def test_a_binary_reply_is_read_as_it_arrives_and_checked_as_a_json_one():
    axons = [_axon(1, 9111), _axon(2, 9112)]
    svc, session = _service(axons, said={1: MINERS[1].ss58_address})
    _, responses = _round(svc)
    binary = [s for s in session.sent if s.url.endswith(wire.ROUTE)]
    assert len(binary) == 1 and binary[0].headers["Content-Type"] == wire.CONTENT_TYPE
    for uid in (1, 2):
        assert str(responses[uid].dendrite.status_code) == "200"
        assert len(responses[uid].response.instructions) == 1
        assert responses[uid].response.instructions[0].agentId == uid
        assert float(responses[uid].dendrite.process_time) >= 0
    assert responses[1].compressed is None  # read at arrival, nothing left for validate_responses to decompress


def test_a_miner_gets_binary_requests_from_the_round_after_it_says_it_reads_them():
    axons = [_axon(1, 9121), _axon(2, 9122, binary=False)]
    svc, _ = _service(axons)
    first, _ = _round(svc)
    assert first == set() and svc._binary_uids == {1: MINERS[1].ss58_address}
    second, _ = _round(svc)
    assert second == {1}
    # a new hotkey on the uid starts again on JSON
    svc.metagraph.axons[0] = dataclasses.replace(svc.metagraph.axons[0], hotkey=MINERS[2].ss58_address)
    assert svc._binary_round(svc.metagraph.uids) == set()


def test_a_miner_without_the_binary_route_gets_json_in_the_same_round():
    axons = [_axon(1, 9131, binary=False)]
    svc, session = _service(axons, said={1: MINERS[1].ss58_address})  # said so before, then went back a release
    binary, responses = _round(svc)
    assert binary == {1}
    assert [s.url.rsplit("/", 1)[1] for s in session.sent] == [wire.ROUTE, "MarketSimulationStateUpdate"]
    assert str(responses[1].dendrite.status_code) == "200" and len(responses[1].response.instructions) == 1
    assert svc._binary_uids == {}
    assert set(axons[0].seen) == {"json"}
    assert axons[0].seen["json"]["books"][0]["f"] == 101.5  # the JSON request it got carries the round's state
    assert _round(svc)[0] == set()


def test_a_miner_on_the_released_protocol_never_gets_a_binary_request():
    """A miner whose replies carry no `wire` field (a release without the binary route) is queried on JSON every
    round, the validator's switch on."""
    axons = [_axon(1, 9161, binary=False), _axon(2, 9162, binary=False)]
    svc, session = _service(axons)
    for _ in range(3):
        binary, responses = _round(svc)
        assert binary == set() and all(len(responses[u].response.instructions) == 1 for u in (1, 2))
    assert svc._binary_uids == {}
    assert not [s for s in session.sent if s.url.endswith(wire.ROUTE)]


class _Captured(_Session):
    """Records each request and delivers none, so a request's nonce is still unseen when the test posts it."""

    def post(self, url, headers, data, timeout):
        self.sent.append(SimpleNamespace(url=url, headers=dict(headers), body=data))

        async def refused():
            return httpx.Response(500, json={"message": "not delivered"})
        return _Post(refused())


def _signed_binary(axon, uid=1):
    """The binary request _query_prebuilt would send to uid, signed and not yet delivered."""
    svc, _ = _service([axon])
    svc.dendrite._session = _Captured([axon])
    asyncio.run(QueryService._query_prebuilt(svc, _built([uid]), [uid], set(), time.time(), 3.0, binary={uid},
                                             bounds=reply_bounds(BOOKS, 100)))
    return svc.dendrite._session.sent[-1]


def _post(axon, sent, headers=None, body=None):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=axon.app)) as client:
            return await client.post(sent.url, headers={**sent.headers, **(headers or {})},
                                     content=sent.body if body is None else body)
    return asyncio.run(go())


def test_a_binary_request_with_a_wrong_signature_or_an_old_nonce_is_refused_unread():
    axon = _axon(1, 9141)
    sent = _signed_binary(axon)
    assert sent.url.endswith(wire.ROUTE)
    assert _post(axon, sent).status_code == 200 and set(axon.seen) == {"binary"}
    axon.seen.clear()
    assert _post(axon, sent).status_code == 401 and axon.seen == {}  # the same nonce again
    fresh = _signed_binary(axon)
    forged = f"0x{MINERS[2].sign('not the message').hex()}"
    assert _post(axon, fresh, {"bt_header_dendrite_signature": forged}).status_code == 401 and axon.seen == {}


def test_a_signed_request_whose_body_does_not_decode_is_answered_400():
    axon = _axon(1, 9151)
    reply = _post(axon, _signed_binary(axon), body=b"\x93not a request")
    assert reply.status_code == 400 and "does not decode" in reply.json()["message"] and axon.seen == {}


def test_read_lazily_a_book_stays_msgpack_until_the_agent_reads_it():
    import msgspec
    from taos.im.protocol.lazy import LazyBooks
    body = wire.request_of(_built([1])[1])
    _, state = wire.read_request(body, raw_books=True)
    assert all(isinstance(book, msgspec.Raw) for book in state["books"].values())
    books = LazyBooks(state["books"])
    assert books[2].MTR == 0.5 and isinstance(books._raw_books[2], dict)
    assert all(isinstance(books._raw_books[b], msgspec.Raw) for b in (0, 1))
    _, eager = wire.read_request(body)
    assert books.parse() == LazyBooks(eager["books"]).parse()


def test_volumes_sent_beside_the_accounts_are_written_into_them():
    """A payload may carry each account's volume by book beside the accounts ("volumes"); the miner reads the same
    accounts as from a payload that carries them written in."""
    import msgspec
    from taos.im.utils.compress import compressors
    state = _state()
    accounts = {1: {b: {k: v for k, v in account.items() if k != "v"} for b, account in state["accounts"][1].items()}}
    payload = {"pools": None, "accounts": accounts, "notices": {1: []}, "config": None, "response": None,
               "volumes": {0: 2.5}}
    books = compressors["lz4"](msgspec.msgpack.encode(state["books"]), 1)
    body = wire.request_body(1, 64, "lz4", books, compressors["lz4"](msgspec.msgpack.encode(payload), 1))
    _, read = wire.read_request(body)
    assert "volumes" not in read
    assert read["accounts"][1] == state["accounts"][1]
