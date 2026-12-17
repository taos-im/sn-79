# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""--neuron.query_window: the round's wait ends once every miner has answered or used its own window, and a call still
pending then is kept open, not cancelled.

With the window W > 0 (fan-out path, simulation mode) each call is sent with the dendrite timeout raised to
--neuron.query_hard_cap and each miner's window runs from its own request's start. A call still pending when the
round's wait ends is kept in the query service as an open call, tagged with the timestamp of the state it answers, and
its uid gets no request in the next round. At that round an open call that has completed is taken as a late answer and
returned with the round's results, tagged with its state, its real process time, the window and the cap; one that
reached the cap without an answer is a miss (a timeout, counted); one whose uid changed hotkey or was deregistered is
dropped. Each round logs one [QUERY-QUEUE] line with its counts, which travel to the validator's metrics as five
gauges. With the window at 0, the default, nothing changes: the slow call is cancelled at the global timeout and
stubbed as a timeout, as before.
"""
import argparse
import asyncio
import inspect
import time
from types import SimpleNamespace

import bittensor as bt
from prometheus_client import CollectorRegistry, Gauge, generate_latest

import taos.im.validator.query as q
from taos.im.config import add_im_validator_args
from taos.im.neurons import validator
from taos.im.validator import forward, report
from taos.im.validator.query import QueryService

OWN = "5Validator"


class _Session:
    def __init__(self):
        self.closed = False

    async def close(self):
        self.closed = True


class _Synapse:
    def __init__(self, uid):
        self.uid = uid
        self.dendrite = SimpleNamespace(status_code=None, process_time=None, hotkey=None, status_message="")
        self.response = None

    @property
    def is_timeout(self):
        return self.dendrite.status_code == 408


class _Net:
    """The miners: each uid answers after its delay, or not before the call's timeout; every call is recorded."""

    def __init__(self, delays):
        self.delays = dict(delays)
        self.round = 1
        self.calls = []
        self.sessions = []

    def dendrite(self, wallet=None):
        d = _Dendrite(self)
        self.sessions.append(d._session)
        return d


class _Dendrite:
    def __init__(self, net):
        self.net = net
        self._session = _Session()
        self.synapse_history = []

    async def call(self, axon, synapse, timeout, deserialize):
        uid = axon.port - 9000
        self.net.calls.append((self.net.round, uid, timeout))
        started = time.monotonic()
        try:
            await asyncio.wait_for(asyncio.sleep(self.net.delays[uid]), timeout)
        except asyncio.TimeoutError:
            synapse.dendrite.status_code = 408
            return synapse
        synapse.dendrite.status_code = 200
        synapse.dendrite.process_time = time.monotonic() - started
        synapse.response = SimpleNamespace(agent_id=uid, instructions=[])
        return synapse


def _service(monkeypatch, delays, **neuron):
    net = _Net(delays)
    monkeypatch.setattr(q.bt, "Dendrite", net.dendrite)
    monkeypatch.setattr(q, "_query_fanout_enabled", lambda: True)
    monkeypatch.setattr(q, "build_axon_synapses",
                        lambda request_data, uid_list, *a: (b"", {u: _Synapse(u) for u in uid_list}))
    lines = []
    monkeypatch.setattr(q.bt.logging, "info", lambda msg, *a, **k: lines.append(str(msg)))
    svc = QueryService.__new__(QueryService)
    svc.config = SimpleNamespace(
        neuron=SimpleNamespace(timeout=0.3, global_query_timeout=0.4, **neuron),
        compression=SimpleNamespace(level=1, engine="zlib", parallel_workers=0))
    svc.wallet = SimpleNamespace(hotkey=SimpleNamespace(ss58_address=OWN))
    svc.dendrite = net.dendrite()
    svc.validate_responses = lambda synapses, request_data, deregistered: (0, 0, 0, 0, 0)
    return net, svc, lines


def _request(net, ts, hotkeys=None, deregistered=()):
    """The state's request: uid 0 is this validator, the net's uids are served miners."""
    hotkeys = hotkeys or {}
    axons = [{"hotkey": OWN if uid == 0 else hotkeys.get(uid, f"5Miner{uid}"), "coldkey": "ck",
              "ip": "203.0.113.1" if uid in net.delays else "0.0.0.0", "port": 9000 + uid, "ip_type": 4,
              "protocol": 4} for uid in range(max(net.delays) + 1)]
    return {"metagraph_axons": axons, "deregistered_uids": list(deregistered), "uid": 0, "timestamp": ts,
            "engine_mode": "simulation", "books": {}}


def _called(net, rnd):
    return sorted(uid for r, uid, _t in net.calls if r == rnd)


def _queue_lines(lines):
    return [line for line in lines if line.startswith("[QUERY-QUEUE]")]


# ── on by default at 2.5 s ────────────────────────────────────────────────────────────────────────────────────────

def test_the_window_is_on_by_default_and_the_validator_passes_it_only_when_on():
    """The validator's default is 2.5 s under the 4 s cap; 0 turns it off. The query process reads 0 unless told, so the
    validator passes both switches with the window on and neither with it off."""
    parser = argparse.ArgumentParser()
    add_im_validator_args(None, parser)
    ns = parser.parse_args([])
    assert getattr(ns, "neuron.query_window") == 2.5
    assert getattr(ns, "neuron.query_hard_cap") == 4.0
    off = parser.parse_args(["--neuron.query_window", "0"])
    assert getattr(off, "neuron.query_window") == 0.0
    on = parser.parse_args(["--neuron.query_window", "2.5", "--neuron.query_hard_cap", "4.5"])
    assert getattr(on, "neuron.query_window") == 2.5 and getattr(on, "neuron.query_hard_cap") == 4.5
    child = bt.Config(q.service_parser(), args=[])
    assert child.neuron.query_window == 0.0 and child.neuron.query_hard_cap == 4.0
    passed = bt.Config(q.service_parser(), args=["--neuron.query_window", "2.5", "--neuron.query_hard_cap", "4.5"])
    assert passed.neuron.query_window == 2.5 and passed.neuron.query_hard_cap == 4.5
    src = inspect.getsource(validator)
    launch = src[src.index("Starting query service from"):src.index("self.query_process = subprocess.Popen")]
    assert "if float(getattr(self.config.neuron, 'query_window', 0.0) or 0.0) > 0:" in launch
    assert "'--neuron.query_window', str(self.config.neuron.query_window)" in launch
    assert "'--neuron.query_hard_cap', str(self.config.neuron.query_hard_cap)" in launch
    assert q._window(SimpleNamespace(config=SimpleNamespace(neuron=SimpleNamespace()))) == 0.0


def test_with_the_window_off_the_round_is_as_today(monkeypatch):
    net, svc, lines = _service(monkeypatch, {1: 0.02, 2: 1.0})

    async def go():
        result = await svc.query_miners(_request(net, 100))
        await svc._post_query_cleanup()
        return result

    result = asyncio.run(go())
    assert set(result["responses"]) == {1, 2}
    assert result["responses"][1].dendrite.status_code == 200
    assert result["responses"][2].dendrite.status_code == 408, "cut at the dendrite timeout: a timeout, as before"
    assert "late" not in result
    assert "queue" not in result["validation_stats"]
    assert not getattr(svc, "_open_calls", None)
    assert {t for _r, _u, t in net.calls} == {0.3}, "each call carries the dendrite timeout"
    assert 0.25 < result["validation_stats"]["wait"] < 0.5
    assert _queue_lines(lines) == []
    assert all(s.closed for s in net.sessions), "every round's session is closed as before"
    assert q.receive_timeout(svc) == 1.0


# ── the window on ────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_call_past_the_window_is_kept_open_and_answers_late_in_the_next_round(monkeypatch):
    net, svc, lines = _service(monkeypatch, {1: 0.02, 2: 0.25, 3: 0.03}, query_window=0.1, query_hard_cap=0.6)
    seen = {}

    async def go():
        r1 = await svc.query_miners(_request(net, 100))
        held = svc.dendrite._session
        await svc._post_query_cleanup()
        task = svc._open_calls[2].task
        seen["after_round"] = (task.done(), task.cancelled(), held.closed, q.receive_timeout(svc))
        await asyncio.sleep(0.3)
        net.round = 2
        r2 = await svc.query_miners(_request(net, 200))
        await svc._post_query_cleanup()
        seen["held_closed"] = held.closed
        net.round = 3
        net.delays[2] = 0.02
        r3 = await svc.query_miners(_request(net, 300))
        return r1, r2, r3

    r1, r2, r3 = asyncio.run(go())

    assert set(r1["responses"]) == {1, 3}, "the open call has no entry in the round that asked it"
    assert 0.1 <= r1["validation_stats"]["wait"] < 0.24, "the wait ends at the window, not at the slow answer"
    assert {t for r, _u, t in net.calls if r == 1} == {0.6}, "each call is sent with the hard cap"
    assert seen["after_round"] == (False, False, False, 0.0), (
        "the call is neither cancelled nor cut by the round's cleanup, and the idle loop keeps serving it")
    assert r1["late"] == {}
    assert r1["validation_stats"]["queue"] == {"window": 0.1, "on_time": 2, "late_taken": 0, "missed_at_cap": 0,
                                               "open": 1, "excluded": 0}

    assert _called(net, 2) == [1, 3], "the uid with an open call gets no request in the next round"
    late = r2["responses"][2]
    assert late.dendrite.status_code == 200 and late.response.agent_id == 2
    tag = r2["late"][2]
    assert tag["state"] == 100 and tag["window"] == 0.1 and tag["cap"] == 0.6
    assert 0.2 < tag["process_time"] < 0.5, "its real process time, past the window"
    assert set(r2["late"]) == {2}
    assert r2["validation_stats"]["queue"] == {"window": 0.1, "on_time": 2, "late_taken": 1, "missed_at_cap": 0,
                                               "open": 0, "excluded": 1}
    assert seen["held_closed"] is True, "the session that carried the open call closes once it is settled"

    assert _called(net, 3) == [1, 2, 3], "the uid is asked again once its answer is in"
    assert r3["late"] == {}
    assert _queue_lines(lines) == [
        "[QUERY-QUEUE] window=0.1 on_time=2 late_taken=0 missed_at_cap=0 open=1 excluded=0",
        "[QUERY-QUEUE] window=0.1 on_time=2 late_taken=1 missed_at_cap=0 open=0 excluded=1",
        "[QUERY-QUEUE] window=0.1 on_time=3 late_taken=0 missed_at_cap=0 open=0 excluded=0",
    ]


def test_each_miners_window_runs_from_its_own_request():
    """Two calls that answer 0.17 s after the round began, with a 0.15 s window: the one whose request started 0.05 s
    late is inside its own window and on time, the one that started with the round is past it and stays pending."""

    async def go(late_start):
        t0 = time.time()
        tasks = [asyncio.create_task(asyncio.sleep(0.02)), asyncio.create_task(asyncio.sleep(0.17))]
        starts = {1: t0, 2: t0 + late_start}
        done, pending = await q._wait_windows(tasks, [1, 2], starts, 0.15)
        waited = time.time() - t0
        for task in pending:
            task.cancel()
        return tasks, done, pending, waited

    tasks, done, pending, waited = asyncio.run(go(0.05))
    assert done == set(tasks) and not pending and 0.16 < waited < 0.2
    tasks, done, pending, waited = asyncio.run(go(0.0))
    assert done == {tasks[0]} and pending == {tasks[1]} and 0.14 < waited < 0.17


def test_a_call_at_the_hard_cap_is_a_miss(monkeypatch):
    net, svc, _lines = _service(monkeypatch, {1: 0.02, 2: 5.0}, query_window=0.1, query_hard_cap=0.3)

    async def go():
        r1 = await svc.query_miners(_request(net, 100))
        await svc._post_query_cleanup()
        await asyncio.sleep(0.35)
        net.round = 2
        return r1, await svc.query_miners(_request(net, 200))

    r1, r2 = asyncio.run(go())
    assert 2 not in r1["responses"]
    assert _called(net, 2) == [1]
    assert r2["responses"][2].dendrite.status_code == 408, "a miss is the uid's timeout"
    assert r2["late"] == {}
    assert r2["validation_stats"]["queue"] == {"window": 0.1, "on_time": 1, "late_taken": 0, "missed_at_cap": 1,
                                               "open": 0, "excluded": 1}


def test_an_open_call_not_done_at_the_cap_is_a_miss_and_is_cancelled():
    class _Task:
        def __init__(self, done=False, result=None):
            self._done, self._result, self.cancelled_ = done, result, False

        def done(self):
            return self._done

        def result(self):
            return self._result

        def cancel(self):
            self.cancelled_ = True

    now = 1000.0
    slow, fresh = _Task(), _Task()
    calls = {
        2: q.OpenCall(2, slow, _Synapse(2), 100, "5Miner2", now - 0.7, 0.1, 0.6),
        3: q.OpenCall(3, fresh, _Synapse(3), 100, "5Miner3", now - 0.2, 0.1, 0.6),
    }
    settled, still_open = q.settle_open_calls(calls, {2: "5Miner2", 3: "5Miner3"}, set(), now)
    assert slow.cancelled_ and not fresh.cancelled_
    assert settled["responses"][2].dendrite.status_code == 408
    assert settled["missed_at_cap"] == 1 and settled["late_taken"] == 0
    assert set(still_open) == {3} and settled["excluded"] == {2, 3}


def test_an_open_call_to_a_uid_that_changed_hotkey_or_was_deregistered_is_dropped(monkeypatch):
    net, svc, _lines = _service(monkeypatch, {1: 0.02, 2: 0.25, 3: 0.25}, query_window=0.1, query_hard_cap=0.6)
    seen = {}

    async def go():
        await svc.query_miners(_request(net, 100))
        await svc._post_query_cleanup()
        seen["tasks"] = {uid: svc._open_calls[uid].task for uid in (2, 3)}
        net.round = 2
        r2 = await svc.query_miners(_request(net, 200, hotkeys={2: "5NewMiner2"}, deregistered=[3]))
        await asyncio.sleep(0)
        return r2

    r2 = asyncio.run(go())
    assert all(t.cancelled() for t in seen["tasks"].values())
    assert r2["late"] == {}
    assert _called(net, 2) == [1, 2], "the slot's new hotkey is asked at once; the deregistered uid is not"
    assert 2 not in r2["responses"] and svc._open_calls[2].state == 200 and svc._open_calls[2].hotkey == "5NewMiner2"
    assert 3 not in r2["responses"] and 3 not in svc._open_calls
    assert r2["validation_stats"]["queue"]["excluded"] == 0


def test_the_window_on_another_path_warns_once_and_is_off(monkeypatch):
    warned = []
    monkeypatch.setattr(q.bt.logging, "warning", lambda msg, *a, **k: warned.append(str(msg)))
    sim = {"engine_mode": "simulation"}

    def svc(**neuron):
        return SimpleNamespace(config=SimpleNamespace(neuron=SimpleNamespace(**neuron)))

    monkeypatch.setattr(q, "_query_fanout_enabled", lambda: True)
    assert QueryService._round_window(svc(query_window=2.0, query_hard_cap=4.0), sim) == 2.0
    assert QueryService._round_window(svc(query_window=6.0, query_hard_cap=4.0), sim) == 4.0, "at most the cap"
    assert QueryService._round_window(svc(), sim) == 0.0
    assert warned == []
    prebuilt = svc(query_window=2.0, query_hard_cap=4.0, query_prebuilt=True)
    assert QueryService._round_window(prebuilt, sim) == 0.0
    assert QueryService._round_window(prebuilt, sim) == 0.0
    assert len(warned) == 1 and "query_window" in warned[0]
    exchange = svc(query_window=2.0, query_hard_cap=4.0)
    assert QueryService._round_window(exchange, {"engine_mode": "exchange"}) == 0.0
    monkeypatch.setattr(q, "_query_fanout_enabled", lambda: False)
    threaded = svc(query_window=2.0, query_hard_cap=4.0)
    assert QueryService._round_window(threaded, sim) == 0.0
    assert len(warned) == 3, "one warning per service"


def test_the_counts_line():
    counts = {"on_time": 180, "late_taken": 12, "missed_at_cap": 3, "open": 9, "excluded": 15}
    assert q.query_queue_line(2.5, counts) == (
        "[QUERY-QUEUE] window=2.5 on_time=180 late_taken=12 missed_at_cap=3 open=9 excluded=15")


# ── the counts on the validator's metrics ──────────────────────────────────────────────────────────────────────────

def _gauge_service(queue):
    registry = CollectorRegistry()
    gauges = Gauge("validator_gauges", "Gauge summaries for validator-related metrics.",
                   ["wallet", "netuid", "sim_id", "validator_gauge_name"], registry=registry)
    return registry, SimpleNamespace(query_queue=queue, prometheus_validator_gauges=gauges,
                                     wallet=SimpleNamespace(hotkey=SimpleNamespace(ss58_address="5x")),
                                     config=SimpleNamespace(netuid=79), simulation=SimpleNamespace(simulation_id="r"))


def _published(registry):
    out = {}
    for line in generate_latest(registry).decode().splitlines():
        if line.startswith("validator_gauges{") and 'validator_gauge_name="query_queue_' in line:
            name = line.split('validator_gauge_name="', 1)[1].split('"', 1)[0]
            out[name] = float(line.rsplit(" ", 1)[1])
    return out


def test_the_five_counts_appear_on_the_metrics_after_a_round_with_late_answers(monkeypatch):
    net, svc, _lines = _service(monkeypatch, {1: 0.02, 2: 0.25, 3: 5.0}, query_window=0.1, query_hard_cap=0.4)

    async def go():
        await svc.query_miners(_request(net, 100))
        await svc._post_query_cleanup()
        await asyncio.sleep(0.45)
        net.round = 2
        return await svc.query_miners(_request(net, 200))

    result = asyncio.run(go())
    main = SimpleNamespace()
    forward.update_query_queue(main, result)
    assert main.query_queue == {"on_time": 1, "late_taken": 1, "missed_at_cap": 1, "open": 0, "excluded": 2}
    registry, reporter = _gauge_service(dict(main.query_queue))
    report.publish_query_queue_gauges(reporter)
    assert _published(registry) == {"query_queue_on_time": 1.0, "query_queue_late_taken": 1.0,
                                    "query_queue_missed_at_cap": 1.0, "query_queue_open": 0.0,
                                    "query_queue_excluded": 2.0}


def test_with_the_window_off_no_queue_gauge_is_published():
    main = SimpleNamespace()
    forward.update_query_queue(main, {"validation_stats": {"wait": 1.0}})
    assert getattr(main, "query_queue", None) is None
    registry, reporter = _gauge_service(None)
    report.publish_query_queue_gauges(reporter)
    assert _published(registry) == {}


def test_the_counts_travel_from_the_forward_to_the_report():
    assert "update_query_queue(self, result)" in inspect.getsource(forward.forward)
    vsrc = inspect.getsource(validator)
    assert "'query_queue': dict(getattr(self, 'query_queue', None) or {})" in vsrc
    rsrc = inspect.getsource(report)
    assert "self.query_queue = data.get('query_queue')" in rsrc
    publish = rsrc.split("def publish_validator_gauges")[1].split("\ndef ")[0]
    assert "publish_query_queue_gauges(self)" in publish
