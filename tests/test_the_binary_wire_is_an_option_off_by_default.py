# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""neuron.query_binary: the validator's binary wire to miners is an option, off by default.

Off, no miner gets a binary request, whatever its replies say, and the query process records no miner as reading the
wire: every request is the JSON route's, as before. On, it needs neuron.query_prebuilt (the sender that posts the binary
body), and it applies in simulation mode only. The switch is never read from the environment, and the query process
receives it from the validator. A miner serves the binary route unless started with --neuron.no_binary_wire, and only
then do its replies say it reads the wire.
"""
import argparse
import asyncio
import inspect
from types import SimpleNamespace

import bittensor as bt
import pytest
from bittensor_wallet import Keypair

import taos.im.validator.query as q
from taos.im.protocol import MarketSimulationStateUpdate, wire
from taos.im.protocol.models import OrderDirection
from taos.im.protocol.response import FinanceAgentResponse
from taos.im.utils.compress import decode_reply

HOTKEY = "5Ebq3nnVj2YAyznQsFDJJSmyoYGV7sx5boXqXv9go4rNrT3G"


def _neuron(**switches):
    return SimpleNamespace(config=SimpleNamespace(neuron=SimpleNamespace(**switches)))


def test_the_binary_wire_needs_its_switch_and_the_prebuilt_sender(monkeypatch):
    monkeypatch.setenv("QUERY_BINARY", "1")  # not read: only the options count
    monkeypatch.setenv("QUERY_PREBUILT", "1")
    assert not q._binary(_neuron())
    assert not q._binary(_neuron(query_binary=True))
    assert not q._binary(_neuron(query_prebuilt=True))
    assert q._binary(_neuron(query_binary=True, query_prebuilt=True))


def _sent_routes(**switches):
    """The routes one prebuilt round posts to, for a uid named as reading the wire."""
    sent = []

    class _Session:
        closed = False

        def post(self, url, headers, data, timeout):
            sent.append(url)
            raise RuntimeError("not sent")

    dendrite = bt.Dendrite(wallet=Keypair.create_from_uri("//Alice"))
    dendrite._session = _Session()
    svc = SimpleNamespace(
        dendrite=dendrite,
        metagraph=SimpleNamespace(axons=[bt.AxonInfo(version=1, ip="127.0.0.1", port=8091, ip_type=4,
                                                     hotkey=HOTKEY, coldkey="ck")], uids=[1]),
        config=SimpleNamespace(neuron=SimpleNamespace(timeout=1.0, global_query_timeout=2.0, **switches)),
    )
    request = {"timestamp": 1, "version": 64, "config": None, "books": {0: {"i": 0}},
               "accounts": {1: {0: {"i": 1, "b": 0, "v": 0.0}}}, "notices": {1: []}}
    _, synapses = q.build_axon_synapses(request, [1], 1, "lz4", 0)
    asyncio.run(q.QueryService._query_prebuilt(svc, synapses, [1], set(), 0.0, 1.0, binary={1}))
    return [url.rsplit("/", 1)[1] for url in sent]


def test_with_the_switch_off_a_miner_that_reads_the_wire_still_gets_json():
    assert _sent_routes(query_prebuilt=True) == ["MarketSimulationStateUpdate"]
    assert _sent_routes(query_prebuilt=True, query_binary=False) == ["MarketSimulationStateUpdate"]
    assert _sent_routes(query_prebuilt=True, query_binary=True) == [wire.ROUTE]


def _said_service(**switches):
    svc = SimpleNamespace(config=SimpleNamespace(neuron=SimpleNamespace(**switches)),
                          metagraph=SimpleNamespace(axons=[SimpleNamespace(hotkey=HOTKEY)], uids=[1]),
                          _binary_uids={1: HOTKEY})
    return svc


def test_the_round_names_no_binary_miner_with_the_switch_off_or_in_exchange_mode():
    on = _said_service(query_prebuilt=True, query_binary=True)
    assert q.QueryService._binary_round(on, [1]) == {1}
    assert q.QueryService._binary_round(on, [1], {"engine_mode": "simulation"}) == {1}
    assert q.QueryService._binary_round(on, [1], {"engine_mode": "exchange"}) == set()
    assert q.QueryService._binary_round(_said_service(query_prebuilt=True), [1]) == set()


def _reply(uid, says):
    synapse = MarketSimulationStateUpdate(timestamp=1, version=64)
    synapse.response = FinanceAgentResponse(agent_id=uid)
    if says:
        synapse.response.wire = wire.VERSION
    return synapse


def test_with_the_switch_off_no_miner_is_recorded_as_reading_the_wire():
    svc = SimpleNamespace(config=SimpleNamespace(neuron=SimpleNamespace(query_prebuilt=True)),
                          metagraph=SimpleNamespace(axons=[SimpleNamespace(hotkey=HOTKEY)], uids=[1]))
    q.QueryService._note_wire(svc, {1: _reply(1, True)})
    assert not getattr(svc, "_binary_uids", None)
    svc.config.neuron.query_binary = True
    q.QueryService._note_wire(svc, {1: _reply(1, False)})
    assert not svc._binary_uids
    q.QueryService._note_wire(svc, {1: _reply(1, True)})
    assert svc._binary_uids == {1: HOTKEY}


def test_a_reply_that_says_another_wire_version_or_another_agent_is_not_recorded():
    svc = SimpleNamespace(config=SimpleNamespace(neuron=SimpleNamespace(query_prebuilt=True, query_binary=True)),
                          metagraph=SimpleNamespace(axons=[SimpleNamespace(hotkey=HOTKEY)], uids=[1]))
    other = _reply(1, True)
    other.response.wire = wire.VERSION + 1
    q.QueryService._note_wire(svc, {1: other, 2: _reply(2, True)})
    assert not svc._binary_uids
    q.QueryService._note_wire(svc, {1: _reply(2, True)})
    assert not svc._binary_uids


def test_the_switch_is_an_option_off_by_default_with_its_own_on_and_off():
    from taos.im.config import add_im_validator_args

    def parse(*args):
        parser = argparse.ArgumentParser()
        add_im_validator_args(None, parser)
        return getattr(parser.parse_args(list(args)), "neuron.query_binary")

    assert parse() is False
    assert parse("--neuron.query_binary") is True
    assert parse("--neuron.query_binary", "--neuron.no_query_binary") is False


def test_the_query_process_receives_the_switch_from_the_validator():
    from taos.im.neurons import validator
    src = inspect.getsource(validator)
    launch = src[src.index("cmd.append('--neuron.query_prebuilt')"):src.index("self.query_process = subprocess.Popen")]
    assert "if getattr(self.config.neuron, 'query_binary', False):" in launch
    assert "cmd.append('--neuron.query_binary')" in launch
    assert bt.Config(q.service_parser(), args=["--neuron.query_binary"]).neuron.query_binary is True
    assert bt.Config(q.service_parser(), args=[]).neuron.query_binary is False


def test_no_environment_variable_carries_the_switches():
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parents[1]
    names = "QUERY_BINARY|MINER_BINARY_WIRE"
    read = re.compile(rf"os\.environ(\.get)?\s*[\[(]\s*['\"]({names})['\"]|getenv\(\s*['\"]({names})['\"]")
    hits = [f"{p.relative_to(root)}:{n}" for p in sorted((root / "taos").rglob("*.py"))
            for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if read.search(line)]
    assert not hits, f"a switch is read from the environment: {hits}"


def test_the_miner_serves_the_binary_route_unless_told_not_to():
    from taos.common.config import add_miner_args
    parser = argparse.ArgumentParser()
    add_miner_args(None, parser)
    assert getattr(parser.parse_args([]), "neuron.no_binary_wire") is False
    assert getattr(parser.parse_args(["--neuron.no_binary_wire"]), "neuron.no_binary_wire") is True
    import taos.im.neurons.miner as m
    init = inspect.getsource(m.Miner.__init__)
    assert "no_binary_wire" in init and "wire.serve(self.axon, self.handle_binary" in init


@pytest.mark.parametrize("serves", (True, False))
def test_a_miners_json_reply_says_it_reads_the_wire_only_when_it_serves_the_route(serves):
    import taos.im.neurons.miner as m

    def handle(state):
        response = FinanceAgentResponse(agent_id=3)
        response.limit_order(book_id=0, direction=OrderDirection.BUY, quantity=1.0, price=299.0)
        return response

    miner = SimpleNamespace(binary_wire=serves, agent=SimpleNamespace(handle=handle),
                            config=SimpleNamespace(agent=SimpleNamespace(params=SimpleNamespace(lazy_load=False))))
    request = {"timestamp": 1, "version": 64, "config": None, "books": {0: {"i": 0}},
               "accounts": {3: {0: {"i": 3, "b": 0, "v": 0.0}}}, "notices": {3: []}}
    _, synapses = q.build_axon_synapses(request, [3], 1, "lz4", 0)
    reply = asyncio.run(m.Miner.forward(miner, synapses[3]))
    read = decode_reply(reply.compressed, engine="lz4", version=64, max_bytes=1 << 20, max_instructions=100)
    assert read["wire"] == (wire.VERSION if serves else None)
    assert len(read["instructions"]) == 1
    assert len(m.Miner.handle_binary(miner, synapses[3]).instructions) == 1
