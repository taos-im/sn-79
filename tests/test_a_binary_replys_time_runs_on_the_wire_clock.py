# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""A binary reply's recorded time runs on the same wire clock as a JSON reply's: from the request written to the
answer read, so neither the time before the request is on the wire nor the validator's decode of the reply is in the
miner's time.

The session's trace stamps an answer read only inside aiohttp's response.read(), which the binary route's capped read
does not call; the route stamps the read itself, or its time would fall back to a clock started before the post.
Checked against a local server that answers a binary request after a known delay, with the request held back before it
is written and the reply's decode slowed down.
"""
import asyncio
import time
import types

import bittensor as bt
import pytest
from aiohttp import web
from bittensor.core.chain_data import AxonInfo

from taos.im.protocol import wire
from taos.im.protocol.models import OrderDirection
from taos.im.protocol.response import FinanceAgentResponse
from taos.im.utils import compress as cmod
from taos.im.validator import query

ANSWER_S = 0.2
DECODE_S = 0.3
HELD_S = 0.3


@pytest.fixture(autouse=True)
def _no_external_ip(monkeypatch):
    import bittensor.core.dendrite as dendrite_module
    monkeypatch.setattr(dendrite_module.networking, "get_external_ip", lambda: "127.0.0.1")


def _reply():
    response = FinanceAgentResponse(agent_id=0)
    response.limit_order(book_id=0, direction=OrderDirection.BUY, quantity=1.5, price=299.5)
    return wire.reply_body(response, "lz4")


async def _server(answer_s, routes):
    async def handle(request):
        routes.append(request.match_info["name"])
        await request.read()
        await asyncio.sleep(answer_s)
        return web.Response(body=_reply(), content_type=wire.CONTENT_TYPE,
                            headers={"bt_header_axon_status_code": "200", "bt_header_axon_status_message": "Success"})
    app = web.Application()
    app.router.add_post("/{name}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, site._server.sockets[0].getsockname()[1]


async def _binary_round(routes):
    keypair = bt.Keypair.create_from_uri("//Alice")
    runner, port = await _server(ANSWER_S, routes)
    try:
        request = {"timestamp": 1, "version": 64, "config": None, "books": {0: {"i": 0}},
                   "accounts": {0: {0: {"i": 0, "b": 0, "v": 0.0}}}, "notices": {0: []}}
        _, synapses = query.build_axon_synapses(request, [0], 1, "lz4", 0)
        svc = object.__new__(query.QueryService)
        svc.config = types.SimpleNamespace(neuron=types.SimpleNamespace(
            timeout=3.0, global_query_timeout=5.0, query_prebuilt=True, query_binary=True))
        svc.wallet = keypair
        svc.metagraph = types.SimpleNamespace(axons=[AxonInfo(version=1, ip="127.0.0.1", port=port, ip_type=4,
                                                              hotkey=keypair.ss58_address,
                                                              coldkey=keypair.ss58_address)], uids=[0])
        svc.dendrite = bt.Dendrite(wallet=keypair)
        query.DendriteManager.configure_session(svc)
        responses, _ = await svc._query_prebuilt(synapses, [0], set(), time.time(), 4.0, binary={0},
                                                 bounds=cmod.reply_bounds(1, 100))
        await query.DendriteManager.close_session(svc.dendrite)
        return responses[0]
    finally:
        await runner.cleanup()


def _held_before_written(monkeypatch):
    """Each request waits HELD_S after its post starts and before it is written, as a slow upload would."""
    original = query.wire_trace_config

    def traced():
        trace = original()

        async def hold(session, ctx, params):
            await asyncio.sleep(HELD_S)
        trace.on_request_start.append(hold)
        return trace
    monkeypatch.setattr(query, "wire_trace_config", traced)


def test_only_the_miners_part_of_a_binary_round_trip_is_its_time(monkeypatch):
    _held_before_written(monkeypatch)
    original = query.decode_reply_bytes

    def slow_decode(*args, **kwargs):
        time.sleep(DECODE_S)
        return original(*args, **kwargs)
    monkeypatch.setattr(query, "decode_reply_bytes", slow_decode)
    routes = []
    synapse = asyncio.run(_binary_round(routes))
    assert routes == [wire.ROUTE]
    assert synapse.dendrite.status_code == 200 and synapse.response is not None
    assert len(synapse.response.instructions) == 1
    assert ANSWER_S <= float(synapse.dendrite.process_time) < ANSWER_S + min(DECODE_S, HELD_S) / 2, \
        synapse.dendrite.process_time
