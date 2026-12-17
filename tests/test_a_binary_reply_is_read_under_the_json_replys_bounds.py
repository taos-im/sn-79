# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""A binary reply (taos.im.protocol.wire) is read under the bounds of a JSON one, and to the same response.

The body is the compressed payload a JSON reply carries in base64, so it reads to the same response, and is refused
where the JSON reply is: past the decompressed byte cap, past the instruction cap (from the array header, before any
model is built), or when it does not decode. The body itself is read no further than the longest compressed form of the
byte cap, whatever length it declares, and a reply the validator refuses leaves the miner answered with no response,
as a refused JSON reply does.
"""
import asyncio

import msgspec
import pytest

from taos.im.protocol import MarketSimulationStateUpdate, wire
from taos.im.protocol.models import OrderDirection
from taos.im.protocol.response import FinanceAgentResponse
from taos.im.utils import compress as cmod
from taos.im.validator.query import _read_capped

ENGINES = ("lz4", "zlib", "zstd")
MAX_BYTES = 1 << 20
MAX_INSTRUCTIONS = 1_000


def _response(n_books=3):
    response = FinanceAgentResponse(agent_id=7)
    for b in range(n_books):
        response.limit_order(book_id=b, direction=OrderDirection.BUY, quantity=1.5, price=299.5)
        response.market_order(book_id=b, direction=OrderDirection.SELL, quantity=2.0)
    return response


def _read(body, engine, max_bytes=MAX_BYTES, max_instructions=MAX_INSTRUCTIONS):
    return cmod.decode_reply_bytes(body, engine=engine, max_bytes=max_bytes, max_instructions=max_instructions)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_binary_reply_reads_to_the_json_replys_response(engine):
    json_reply = MarketSimulationStateUpdate(timestamp=1, version=64, compression_engine=engine)
    json_reply.response = _response()
    json_reply = json_reply.clear_inputs().compress()
    from_json = cmod.decode_reply(json_reply.compressed, engine=engine, version=64, max_bytes=MAX_BYTES,
                                  max_instructions=MAX_INSTRUCTIONS)
    assert _read(wire.reply_body(_response(), engine), engine) == from_json
    assert _read(wire.reply_body(None, engine), engine) is None


@pytest.mark.parametrize("engine", ENGINES)
def test_a_binary_reply_past_the_byte_cap_is_refused(engine):
    padded = cmod.compressors[engine](msgspec.msgpack.encode(
        {"response": {"agent_id": 7, "instructions": []}, "pad": b"\0" * (4 << 20)}), 1)
    with pytest.raises(cmod.ReplyRefused, match="decompresses past"):
        _read(padded, engine)
    with pytest.raises(cmod.ReplyRefused, match="passes its bound"):
        _read(b"\0" * (cmod.frame_cap(MAX_BYTES) + 1), engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_binary_reply_past_the_instruction_cap_is_refused_from_its_header(engine):
    with pytest.raises(cmod.ReplyRefused, match="instructions refused at a cap of 5"):
        _read(wire.reply_body(_response(n_books=3), engine), engine, max_instructions=5)


def test_a_binary_reply_that_does_not_decode_or_names_no_engine_is_refused():
    with pytest.raises(cmod.ReplyRefused):
        _read(b"not compressed", "lz4")
    with pytest.raises(cmod.ReplyRefused, match="does not decode"):
        _read(cmod.compressors["lz4"](b"\xc1\xc1", 1), "lz4")
    with pytest.raises(cmod.ReplyRefused, match="unknown compression engine"):
        _read(wire.reply_body(_response(), "lz4"), "brotli")


class _Body:
    """An aiohttp response's length and stream, with every chunk it yields counted."""

    def __init__(self, chunks, declared=None):
        self.content_length, self.chunks, self.read = declared, chunks, 0
        body = self

        class _Content:
            async def iter_any(self):
                for chunk in body.chunks:
                    body.read += 1
                    yield chunk
        self.content = _Content()


def test_a_reply_body_is_read_no_further_than_its_cap():
    assert asyncio.run(_read_capped(_Body([b"ab", b"cd"], declared=4), 4)) == b"abcd"
    declared = _Body([b"x" * 10], declared=10 ** 9)
    with pytest.raises(cmod.ReplyRefused, match="declares"):
        asyncio.run(_read_capped(declared, 1024))
    assert declared.read == 0
    streamed = _Body([b"x" * 600, b"x" * 600, b"x" * 600])
    with pytest.raises(cmod.ReplyRefused, match="passes its bound"):
        asyncio.run(_read_capped(streamed, 1024))
    assert streamed.read == 2


class _Answer:
    """A miner's answer to a binary request: status, content type, length and body, as aiohttp gives them."""

    def __init__(self, body, status=200, declared=None):
        self.status, self.headers, self.content_type = status, {}, wire.CONTENT_TYPE
        self.content_length = len(body) if declared is None else declared
        chunks = [body]

        class _Content:
            async def iter_any(self):
                for chunk in chunks:
                    yield chunk
        self.content = _Content()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


def _binary_round(answer, books=1):
    import time
    from types import SimpleNamespace
    import bittensor as bt
    from bittensor_wallet import Keypair
    from taos.im.validator.query import QueryService, build_axon_synapses

    class _Session:
        closed = False

        def post(self, url, headers, data, timeout):
            return answer

    request = {"timestamp": 1, "version": 64, "config": None, "books": {0: {"i": 0}},
               "accounts": {1: {0: {"i": 1, "b": 0, "v": 0.0}}}, "notices": {1: []}}
    _, synapses = build_axon_synapses(request, [1], 1, "lz4", 0)
    dendrite = bt.Dendrite(wallet=Keypair.create_from_uri("//Alice"))
    dendrite._session = _Session()
    svc = SimpleNamespace(dendrite=dendrite, config=SimpleNamespace(neuron=SimpleNamespace(
                              timeout=1.0, global_query_timeout=2.0, query_prebuilt=True, query_binary=True)),
                          metagraph=SimpleNamespace(axons=[bt.AxonInfo(version=1, ip="127.0.0.1", port=8091, ip_type=4,
                                                                       hotkey="5Miner", coldkey="ck")], uids=[1]))
    responses, _ = asyncio.run(QueryService._query_prebuilt(
        svc, synapses, [1], set(), time.time(), 1.5, binary={1}, bounds=cmod.reply_bounds(books, 100)))
    return responses[1]


def test_a_refused_binary_reply_leaves_its_miner_answered_with_no_response():
    max_instructions, max_bytes = cmod.reply_bounds(1, 100)
    for answer in (_Answer(b"", declared=cmod.frame_cap(max_bytes) + 1),  # declares more than the bound
                   _Answer(b"no frame"),  # no frame of the engine
                   _Answer(wire.reply_body(_response(n_books=100), "lz4"))):  # 200 orders, past 1 book's cap of 164
        synapse = _binary_round(answer)
        assert str(synapse.dendrite.status_code) == "200" and synapse.response is None
        assert synapse.compressed is None  # nothing left for validate_responses to read as a JSON reply
    synapse = _binary_round(_Answer(wire.reply_body(_response(n_books=1), "lz4")))
    assert len(synapse.response.instructions) == 2 and float(synapse.dendrite.process_time) >= 0


def test_a_full_reply_is_read_at_the_rounds_own_bounds():
    """Every book at its instruction cap on 128 books: far more bytes than instructions, so the caps cannot be
    swapped."""
    response = FinanceAgentResponse(agent_id=7)
    for b in range(128):
        for _ in range(50):
            response.limit_order(book_id=b, direction=OrderDirection.BUY, quantity=1.5, price=299.5)
    synapse = _binary_round(_Answer(wire.reply_body(response, "lz4")), books=128)
    assert synapse.response is not None and len(synapse.response.instructions) == 128 * 50
