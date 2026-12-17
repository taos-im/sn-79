# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""Every tenth round the query service logs each miner's call time beside the state it answered.

The round's [QUERY-PROFILE] line gives only the spread of the calls. A window that closes the round before the
slowest miner (the queue) is set from who would land late, so each miner's call is kept with its uid: from its request
leaving to its answer read, with the miner's own process time and the state's timestamp, on one [CALL-TIMES] line
every CALL_TIMES_EVERY rounds.
"""
import asyncio
import time
from types import SimpleNamespace

import taos.im.validator.query as q
from taos.im.validator.query import QueryService


def _synapse(uid, process_time=None):
    return SimpleNamespace(uid=uid, dendrite=SimpleNamespace(status_code=None, process_time=process_time))


def _fake_self(axons, neuron_timeout=0.15, global_timeout=0.30):
    async def _call(axon, synapse, timeout, deserialize):
        await asyncio.sleep(axon["delay"])
        synapse.dendrite.status_code = 200
        synapse.dendrite.process_time = str(axon["delay"] / 2)
        return synapse

    return SimpleNamespace(
        dendrite=SimpleNamespace(call=_call),
        metagraph=SimpleNamespace(axons=axons),
        config=SimpleNamespace(
            neuron=SimpleNamespace(timeout=neuron_timeout, global_query_timeout=global_timeout)
        ),
    )


async def _fanout(self_, uids):
    return await QueryService._query_fanout(
        self_,
        axon_synapses={u: _synapse(u) for u in uids},
        uid_list=uids,
        deregistered_uids=set(),
        query_start=asyncio.get_running_loop().time(),
        per_task_timeout=0.25,
    )


def test_the_fanout_keeps_each_miners_call_time_with_its_uid():
    axons = [{"delay": 0.02}, {"delay": 0.08}, {"delay": 0.04}]
    self_ = _fake_self(axons)
    asyncio.run(_fanout(self_, [0, 1, 2]))
    times = self_._call_times
    assert set(times) == {0, 1, 2}
    assert times[1] > times[2] > times[0]
    assert 0.07 < times[1] < 0.2


def test_a_cancelled_call_keeps_its_time_to_the_cancel():
    axons = [{"delay": 0.02}, {"delay": 1.0}]
    self_ = _fake_self(axons, global_timeout=0.10)
    asyncio.run(_fanout(self_, [0, 1]))
    assert 0 < self_._call_times[1] < 0.5


def test_a_call_that_starts_late_keeps_its_time_to_the_cancel():
    """The wait's deadline starts before the calls first run, and each call is timed from its own start: on a loaded
    host a call can start tens of milliseconds after the deadline did, and its time to the cancel is that much less
    than the timeout. A task that holds the loop for 50 ms in between stands for the load."""
    axons = [{"delay": 0.02}, {"delay": 1.0}]
    self_ = _fake_self(axons, global_timeout=0.10)

    async def loaded():
        async def hold_the_loop():
            time.sleep(0.05)

        holder = asyncio.get_running_loop().create_task(hold_the_loop())
        await _fanout(self_, [0, 1])
        await holder

    asyncio.run(loaded())
    assert 0 < self_._call_times[1] < 0.5


def test_the_line_names_the_state_and_every_miners_call():
    responses = {3: _synapse(3, "0.2"), 7: _synapse(7, None), 1: _synapse(1, "bad")}
    line = q.call_times_line(54_281_000_000_000, {3: 1.0914, 7: 3.25, 1: 0.5}, responses)
    assert line.startswith("[CALL-TIMES] ts=54281000000000 n=3 ")
    assert line.split()[3:] == ["1:0.500:-", "3:1.091:0.200", "7:3.250:-"]


def test_no_line_without_call_times():
    assert q.call_times_line(1, {}, {}) is None


def test_the_line_is_due_every_tenth_round():
    holder = SimpleNamespace()
    due = [q.call_times_due(holder) for _ in range(30)]
    assert q.CALL_TIMES_EVERY == 10
    assert [i for i, d in enumerate(due) if d] == [9, 19, 29]
