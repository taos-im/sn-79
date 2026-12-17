# SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""
Standalone query service using POSIX IPC for communication.
"""

import random
import time
import asyncio
import concurrent.futures
import bittensor as bt
import bittensor.utils.networking as _bt_net
import posix_ipc
import mmap
import struct
import gc
import pickle
import os
import argparse
import contextvars
import traceback
from typing import Dict, Any
from collections import defaultdict
import aiohttp
import msgpack
import pybase64
from taos.im.protocol.simulator import PackedOrders
from taos.im.validator.block_stats import sent_counts
from taos.im.validator.delays import QUERY_QUEUE_COUNTS, set_delays
from taos.im.validator import offmain_build
from taos.im.protocol.instructions import PlaceOrderInstruction
from taos.im.protocol import MarketSimulationStateUpdate, wire
from taos.im.utils.compress import ReplyRefused, decode_reply_bytes, frame_cap, reply_bounds
# Optional component; not part of this tree. Import is guarded, and the parse_dict branch below that uses
# ExchangeStateUpdate is gated on exchange-mode requests.
try:
    from taos.im.protocol.exchange import ExchangeStateUpdate
    _HAS_PROTOCOL_EXCHANGE = True
except ImportError:
    _HAS_PROTOCOL_EXCHANGE = False
    ExchangeStateUpdate = None  # type: ignore[assignment,misc]


def _query_fanout_enabled():
    """True if the single-loop fan-out path should be used this round.

    Fan-out is the DEFAULT: it eliminates the ~1s thread-dispatch stagger
    (query wait 4.0s -> 3.4s) with full response parity.
    Fall back to the legacy thread-per-call path only to disable it:
      - drop a `.query_threaded` sentinel at the repo root — checked every round,
        so it's a live kill-switch with no env-file relaunch or restart; or
      - set QUERY_FANOUT=0 in the env.
    The sentinel wins over the env so it always works as an emergency revert.
    """
    try:
        _sentinel = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".query_threaded"
        )
        if os.path.exists(_sentinel):
            return False
    except Exception:
        pass
    return os.environ.get("QUERY_FANOUT", "1") != "0"


def _prebuilt(service):
    """neuron.query_prebuilt: each round's requests are built and signed before the first is sent (_query_prebuilt)."""
    return bool(getattr(getattr(getattr(service, "config", None), "neuron", None), "query_prebuilt", False))


def _binary(service):
    """neuron.query_binary, with neuron.query_prebuilt: a miner whose replies say it reads the binary wire
    (taos.im.protocol.wire) gets its request as one msgpack body and answers with the compressed response, instead of
    base64 inside JSON. Off by default; off, every miner gets the JSON route's request."""
    neuron = getattr(getattr(service, "config", None), "neuron", None)
    return bool(getattr(neuron, "query_binary", False)) and _prebuilt(service)


def _window(service):
    """neuron.query_window: the seconds each miner's call is waited for in its own round, from its own request's start;
    a call still pending then is kept open for a later round. 0, the default, is off."""
    neuron = getattr(getattr(service, "config", None), "neuron", None)
    try:
        return max(float(getattr(neuron, "query_window", 0.0) or 0.0), 0.0)
    except (TypeError, ValueError):
        return 0.0


def _hard_cap(service):
    """neuron.query_hard_cap: with the window on, the timeout each call is sent with; a call that reaches it without an
    answer is a miss."""
    neuron = getattr(getattr(service, "config", None), "neuron", None)
    try:
        return float(getattr(neuron, "query_hard_cap", 4.0) or 4.0)
    except (TypeError, ValueError):
        return 4.0


def receive_timeout(service):
    """How long the idle loop blocks on the request queue: 1 s, or not at all while a call kept open is still running,
    so its answer is read (and timed) as it arrives."""
    calls = getattr(service, "_open_calls", None) or {}
    return 0.0 if any(not call.task.done() for call in calls.values()) else 1.0


class OpenCall:
    """A call kept past its window (neuron.query_window): the task still answering, the request it carries, the
    timestamp of the state it answers, the hotkey it was sent to, its request's start (time.time()), the window and
    cap it was sent under, and the dendrite whose session carries it."""
    __slots__ = ("uid", "task", "synapse", "state", "hotkey", "start", "window", "cap", "dendrite")

    def __init__(self, uid, task, synapse, state, hotkey, start, window, cap, dendrite=None):
        self.uid, self.task, self.synapse, self.state, self.hotkey = uid, task, synapse, state, hotkey
        self.start, self.window, self.cap, self.dendrite = start, window, cap, dendrite


def _process_time(synapse):
    try:
        return float(synapse.dendrite.process_time)
    except (AttributeError, TypeError, ValueError):
        return None


def settle_open_calls(open_calls, hotkeys, deregistered, now):
    """Settles the calls kept open since the last round, before this round's requests go out.

    A call to a uid that was deregistered or whose hotkey changed is dropped (cancelled). A call that completed is
    taken: a timeout (it reached the cap) is a miss, any other answer a late answer, tagged with the state it answered,
    its process time, the window and the cap. A call still pending past its cap is a miss and is cancelled. The rest
    stay open. Every uid that kept its call into this round (taken, missed or still open) is excluded from this round's
    requests, so a uid never has two answers in one round. Returns (settled, still_open): settled holds 'responses'
    ({uid: synapse}, the late answers and the misses as timeouts), 'late' ({uid: tag}), 'excluded' (a set) and the
    counts 'late_taken', 'missed_at_cap' and 'dropped'."""
    responses, late, excluded, still_open = {}, {}, set(), {}
    taken = missed = dropped = 0
    for uid, call in open_calls.items():
        if uid in deregistered or hotkeys.get(uid) != call.hotkey:
            if not call.task.done():
                call.task.cancel()
            dropped += 1
            continue
        excluded.add(uid)
        if call.task.done():
            try:
                _uid, synapse = call.task.result()
            except (asyncio.CancelledError, Exception):
                synapse = None
            if synapse is None or getattr(synapse, "is_timeout", False):
                synapse = synapse if synapse is not None else call.synapse
                synapse.dendrite.status_code = 408
                responses[uid] = synapse
                missed += 1
            else:
                responses[uid] = synapse
                late[uid] = {"state": call.state, "process_time": _process_time(synapse), "window": call.window,
                             "cap": call.cap}
                taken += 1
        elif now - call.start >= call.cap:
            call.task.cancel()
            call.synapse.dendrite.status_code = 408
            responses[uid] = call.synapse
            missed += 1
        else:
            still_open[uid] = call
    return {"responses": responses, "late": late, "excluded": excluded, "late_taken": taken,
            "missed_at_cap": missed, "dropped": dropped}, still_open


def query_queue_line(window, counts):
    """[QUERY-QUEUE] window=<W> on_time=<n> late_taken=<n> missed_at_cap=<n> open=<n> excluded=<n>: the round's late-
    answer queue (neuron.query_window), one line per round for the monitors."""
    return f"[QUERY-QUEUE] window={window} " + " ".join(f"{name}={int(counts.get(name, 0))}"
                                                        for name in QUERY_QUEUE_COUNTS)


async def _wait_windows(tasks, uids, starts, window):
    """Waits until every call has answered or used its own window, each window running from that call's own start
    (starts: uid -> time.time() its request started; a call not started yet is waited for). Returns (done, pending)."""
    uid_of = dict(zip(tasks, uids))
    while True:
        pending = [t for t in tasks if not t.done()]
        if not pending:
            break
        started = [starts.get(uid_of[t]) for t in pending]
        if any(s is None for s in started):
            wait_s = window
        else:
            wait_s = max(started) + window - time.time()
            if wait_s <= 0:
                break
        await asyncio.wait(pending, timeout=wait_s, return_when=asyncio.ALL_COMPLETED)
    done = {t for t in tasks if t.done()}
    return done, {t for t in tasks if t not in done}


class _NoRoute(Exception):
    """A binary request answered 404: the miner does not serve the binary route."""


async def _read_capped(response, cap: int) -> bytes:
    """A reply body, read no further than cap bytes."""
    declared = response.content_length
    if declared is not None and declared > cap:
        raise ReplyRefused(f"declares {declared} bytes, past its bound of {cap}")
    chunks, size = [], 0
    async for chunk in response.content.iter_any():
        size += len(chunk)
        if size > cap:
            raise ReplyRefused(f"passes its bound of {cap} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


KEEP_ALIVE_S = 120  # an idle kept connection's life, as the stock miner keeps its side
RETRY_MIN_S = 0.1  # the least of a request's deadline worth a new connection for a retry


def _reusing(service):
    """neuron.reuse_connections (0.6.5): one session kept across rounds. With it an idle connection lives
    KEEP_ALIVE_S, as the stock miner keeps its side, a connection the miner closed between rounds is tried once
    more on a new one, and each round counts the connections it opened ([QUERY-CONN])."""
    return bool(getattr(getattr(getattr(service, "config", None), "neuron", None), "reuse_connections", False))


def _connection_counter(counts):
    """aiohttp trace: counts the connections a session opens (with neuron.reuse_connections, read per round)."""
    trace = aiohttp.TraceConfig()

    async def opened(session, context, params):
        counts["new"] += 1

    trace.on_connection_create_end.append(opened)
    return trace


def _queryable_axons(metagraph_axons, own_uid, own_hotkey):
    """(uid, axon_data) for every published axon (non-zero IP) except this validator's own.

    The validator's own uid is published at its external IP but nothing serves it,
    so a query there can reach whatever listens on that port. Same rule as the
    GenTRX delivery filter (hotkey != my_hotkey), in both engine modes.
    """
    return [
        (uid, axon_data)
        for uid, axon_data in enumerate(metagraph_axons)
        if axon_data['ip'] != "0.0.0.0"
        and uid != own_uid
        and axon_data['hotkey'] != own_hotkey
    ]


def _log_query_profile(tag, offsets, durations):
    """[QUERY-PROFILE] dispatch stagger vs per-call duration for a query round.

    Wide dispatch spread => the fan-out can't start calls together (thread
    pool / GIL). Tight dispatch but wide call-dur => the stagger is inside the
    call (prep + network). Shared by the threaded and fan-out query paths.
    """
    if not offsets:
        return

    def _pctl(vals, p):
        s = sorted(vals)
        return s[min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))]

    bt.logging.info(
        f"[QUERY-PROFILE{tag}] n={len(offsets)} "
        f"dispatch p50={_pctl(offsets, 50):.3f}s p95={_pctl(offsets, 95):.3f}s "
        f"max={max(offsets):.3f}s | call-dur n={len(durations)} "
        f"p50={_pctl(durations, 50):.3f}s p95={_pctl(durations, 95):.3f}s "
        f"max={max(durations, default=0.0):.3f}s"
    )


CALL_TIMES_EVERY = 10  # rounds between [CALL-TIMES] lines: a window ending the round is set from who would land late


def call_times_due(service):
    """True on every CALL_TIMES_EVERY-th round, counted on the service."""
    service._call_times_round = getattr(service, "_call_times_round", 0) + 1
    return service._call_times_round % CALL_TIMES_EVERY == 0


def call_times_line(timestamp, call_times, responses):
    """[CALL-TIMES] ts=<the state's timestamp> n=<miners> then uid:call:process per miner, in uid order: the call
    from its request leaving to its answer read (or to the cancel at the global timeout), the process time the
    response carries ('-' when it has none). None when the round recorded no call times."""
    if not call_times:
        return None

    def _process(uid):
        try:
            return f"{float(responses[uid].dendrite.process_time):.3f}"
        except (KeyError, AttributeError, TypeError, ValueError):
            return "-"

    cells = " ".join(f"{uid}:{call_times[uid]:.3f}:{_process(uid)}" for uid in sorted(call_times))
    return f"[CALL-TIMES] ts={timestamp} n={len(call_times)} {cells}"


def round_order(uid_list, rng=None):
    """The order a round's requests are dispatched in: a fresh permutation of (index, uid) each round, so the
    time a miner is recorded with does not follow its uid (requests are prepared one after another on one loop,
    and a request prepared early is recorded while the later ones are still being prepared)."""
    order = list(enumerate(uid_list))
    (rng or random).shuffle(order)
    return order

_WIRE_CLOCK = contextvars.ContextVar("query_wire_clock", default=None)


async def _on_request_chunk_sent(session, ctx, params):
    clock = _WIRE_CLOCK.get()
    if clock is not None:
        clock["sent"] = time.monotonic()


async def _on_response_read(session, ctx, params):
    clock = _WIRE_CLOCK.get()
    if clock is not None:
        clock["read"] = time.monotonic()


class RedirectRefused(aiohttp.ClientError):
    """A miner answered with a redirect, which the validator does not follow."""


async def _on_request_redirect(session, ctx, params):
    params.response.close()
    raise RedirectRefused(f"redirect ({params.response.status}) refused")


def wire_trace_config() -> aiohttp.TraceConfig:
    """Stamps a call's request written (its last body chunk) and its answer read, on the monotonic clock so a step of
    the host's wall clock is not in a miner's time, into the clock the calling task set: bittensor's Dendrite.call
    starts its own clock before signing and serialising the request, so its time holds the validator's preparation as
    well as the miner's. A redirect is refused here, on every session that queries miners, since bittensor's
    Dendrite.call posts with aiohttp's default of following one: the answer is the one to the request the validator
    sent."""
    trace = aiohttp.TraceConfig()
    trace.on_request_chunk_sent.append(_on_request_chunk_sent)
    trace.on_response_chunk_received.append(_on_response_read)
    trace.on_request_redirect.append(_on_request_redirect)
    return trace


async def call_on_wire_clock(call):
    """Awaits one dendrite call and records the miner's time from the request written to the answer read; a call
    that never reached both keeps the time (or the error) bittensor gave it."""
    clock = {}
    _WIRE_CLOCK.set(clock)
    synapse = await call
    sent, read = clock.get("sent"), clock.get("read")
    if sent is not None and read is not None and read >= sent:
        dendrite = getattr(synapse, "dendrite", None)
        if dendrite is not None and dendrite.process_time is not None:
            dendrite.process_time = read - sent
    return synapse


class DendriteManager:
    """Owns the dendrite pool used to query miners, recycling connections as they age."""
    @staticmethod
    def configure_session(validator):
        """
        Ensures the validator's dendrite client session is properly configured.

        Creates a new aiohttp session if none exists or the previous one is closed.
        Reuses an existing session if available.
        """
        if not validator.dendrite._session or validator.dendrite._session.closed:
            keep = _reusing(validator)
            connector = aiohttp.TCPConnector(
                ssl=False,
                limit=0,
                limit_per_host=0,
                ttl_dns_cache=300,
                enable_cleanup_closed=True,
                **({'keepalive_timeout': KEEP_ALIVE_S} if keep else {}),
            )
            timeout = aiohttp.ClientTimeout(
                total=validator.config.neuron.timeout,
                connect=1.0,
                sock_read=validator.config.neuron.timeout,
                sock_connect=1.0,
            )
            if keep and not hasattr(validator, '_connections'):
                validator._connections = {"new": 0}
            validator.dendrite._session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                skip_auto_headers={'User-Agent'},
                trace_configs=[wire_trace_config()] + ([_connection_counter(validator._connections)] if keep else []),
            )
            bt.logging.debug("Created new aiohttp session")
        else:
            bt.logging.debug("Reusing existing aiohttp session")

    @staticmethod
    async def close_session(dendrite):
        """Properly await-close a dendrite's session and null it out."""
        session = getattr(dendrite, '_session', None)
        if session and not session.closed:
            await session.close()
        dendrite._session = None

# The answer for a round that queries no miner, as query_miners gives it when none is reachable.
_NOT_QUERIED = {"success": True, "responses": {}, "validation_stats": {
    "total_responses": 0, "total_instructions": 0, "success": 0, "timeouts": 0, "failures": 0}}


def build_axon_synapses(request_data, uid_list, level, engine, parallel_workers):
    """Compress the books once, then build and compress each queried miner's synapse: in the query process, or in the
    main process with neuron.query_prepayload. Returns (compressed_books, axon_synapses)."""
    from taos.im.utils.compress import compress, batch_compress
    import multiprocessing

    compress_start = time.time()
    compressed_books = compress(
        request_data['books'],
        level=level,
        engine=engine,
        version=request_data['version'],
    )
    bt.logging.info(f"Compressed books ({time.time()-compress_start:.4f}s).")

    def create_axon_synapse(uid):
        if request_data.get('engine_mode') == 'exchange':
            if not _HAS_PROTOCOL_EXCHANGE:
                raise RuntimeError(
                    "Exchange engine mode is not supported in this build "
                    "(taos.im.protocol.exchange is not available)."
                )
            synapse = ExchangeStateUpdate.parse_dict(request_data)
            accounts = synapse.accounts or {}
            notices = synapse.notices or {}
            object.__setattr__(synapse, "accounts", {uid: accounts[uid]} if uid in accounts else {uid: {}})
            object.__setattr__(synapse, "notices",  {uid: notices[uid]} if uid in notices else {uid: []})
        else:
            synapse = MarketSimulationStateUpdate.parse_dict(request_data)
            # Benchmark miners (UIDs >= metagraph.n) are not simulation agents,
            # so the simulator never sends account/notice data for them.
            accounts = synapse.accounts or {}
            notices = synapse.notices or {}
            object.__setattr__(synapse, "accounts", {uid: accounts[uid]} if uid in accounts else {})
            object.__setattr__(synapse, "notices",  {uid: notices[uid]} if uid in notices else {uid: []})
        object.__setattr__(synapse, "config", request_data['config'])
        synapse.version = request_data['version']
        return synapse

    create_start = time.time()
    axon_synapses = {uid: create_axon_synapse(uid) for uid in uid_list}
    bt.logging.info(f"Created axon synapses ({time.time()-create_start:.4f}s)")

    synapse_start = time.time()
    if parallel_workers == 0:
        def compress_axon_synapse(synapse):
            return synapse.compress(
                level=level,
                engine=engine,
                compressed_books=compressed_books,  # noqa: F821  (closure over compressed_books bound earlier in enclosing scope)
            )
        axon_synapses = {uid: compress_axon_synapse(axon_synapses[uid]) for uid in uid_list}
    else:
        num_processes = parallel_workers if parallel_workers > 0 else multiprocessing.cpu_count() // 2
        num_axons = len(uid_list)
        batch_size = max(1, int(num_axons / num_processes))
        batches = [uid_list[i:i+batch_size] for i in range(0, num_axons, batch_size)]
        axon_synapses = batch_compress(
            axon_synapses,
            compressed_books,
            batches,
            level=level,
            engine=engine,
            version=request_data['version']
        )
    bt.logging.info(f"Compressed synapses ({time.time()-synapse_start:.4f}s).")
    return compressed_books, axon_synapses


def prebuild_request(request_data, own_hotkey, level, engine, parallel_workers):
    """neuron.query_prepayload, simulation mode: build every queried miner's compressed synapse in the main process
    with the query process's own function, and hand over those instead of the decoded books, accounts and notices.
    Pickle stores the shared books blob once, so the query process unpickles strings, not the whole state."""
    uids = [uid for uid, _ in _queryable_axons(request_data['metagraph_axons'], request_data.get('uid'), own_hotkey)]
    books, synapses = build_axon_synapses(request_data, uids, level, engine, parallel_workers)
    return {**request_data, 'books': {}, 'accounts': None, 'notices': None,
            'books_blob': books, 'axon_synapses': synapses}


def _drop_event(uid, instruction, reason: str, hotkey=None) -> dict:
    """An instruction dropped at admission, as the record and the miner's notice carry it: the
    uid, its signing hotkey, the book, the instruction's type and client order id, the order as sent (the
    instruction's wire payload) and the reason."""
    try:
        sent = instruction.payload()
    except Exception:
        sent = None
    return {'uid': uid, 'hotkey': hotkey, 'book': getattr(instruction, 'bookId', None),
            'type': getattr(instruction, 'type', None), 'client_order_id': getattr(instruction, 'clientOrderId', None),
            'sent': sent, 'reason': reason}


class QueryService:
    """Out-of-process miner querying: fans a synapse out to axons and returns the responses.

    Runs as its own process so a slow miner cannot block the validator's step loop.
    """
    def __init__(self, config):
        """
        Initialize the standalone validator-side query service.

        This sets up:
        - Wallet and dendrite client for querying miners
        - Service configuration
        - IPC resource placeholders
        - Notification pipe
        - Internal running state

        Args:
            config (bt.Config): The validator configuration object.

        Returns:
            None
        """
        self.config = config
        self.wallet = bt.Wallet(
            path=self.config.wallet.path,
            name=self.config.wallet.name,
            hotkey=self.config.wallet.hotkey
        )
        self.dendrite = bt.Dendrite(wallet=self.wallet)
        # Cache the external IP so subsequent bt.Dendrite() calls in query_miners
        # don't make synchronous HTTP requests to AWS/ipinfo/ifconfig.me.
        _cached_ip = self.dendrite.external_ip
        _bt_net.get_external_ip = lambda: _cached_ip
        self.running = True
        self.request_queue = None
        self.response_queue = None
        self.request_shm = None
        self.response_shm = None
        self.notify_fd = config.notify_fd if hasattr(config, 'notify_fd') else None
        # lever offmain_build: created on the first state main announces, so with the lever off it never exists
        self._offmain = None
        self._offmain_status = None

    def setup_ipc(self):
        """
        Sets up POSIX IPC message queues and shared memory buffers for
        communication between the validator and the standalone query process.

        Creates:
        - Request message queue
        - Response message queue
        - Shared memory segments for request + response payloads
        - Memory maps for reading/writing SHM

        Raises:
            posix_ipc.Error: If IPC creation fails.

        Returns:
            None
        """
        queue_name = f"/{getattr(self.config, 'ipc_prefix', 'validator')}_query_{self.config.wallet.hotkey}"

        # Unlink any stale IPC resources left behind by a previous crash
        for _name in (f"{queue_name}_req_shm", f"{queue_name}_res_shm", offmain_build.status_path(queue_name)):
            try:
                posix_ipc.unlink_shared_memory(_name)
                bt.logging.info(f"Unlinked stale shared memory: {_name}")
            except posix_ipc.ExistentialError:
                pass
        for _name in (f"{queue_name}_req", f"{queue_name}_res"):
            try:
                posix_ipc.MessageQueue(_name).unlink()
                bt.logging.info(f"Unlinked stale message queue: {_name}")
            except posix_ipc.ExistentialError:
                pass

        self.request_queue = posix_ipc.MessageQueue(
            f"{queue_name}_req",
            flags=posix_ipc.O_CREAT,
            max_messages=10,
            max_message_size=1024
        )

        self.response_queue = posix_ipc.MessageQueue(
            f"{queue_name}_res",
            flags=posix_ipc.O_CREAT,
            max_messages=10,
            max_message_size=1024
        )

        self.request_shm = posix_ipc.SharedMemory(
            f"{queue_name}_req_shm",
            flags=posix_ipc.O_CREAT,
            size=500 * 1024 * 1024
        )

        self.response_shm = posix_ipc.SharedMemory(
            f"{queue_name}_res_shm",
            flags=posix_ipc.O_CREAT,
            size=500 * 1024 * 1024
        )

        self.request_mem = mmap.mmap(self.request_shm.fd, self.request_shm.size)
        self.response_mem = mmap.mmap(self.response_shm.fd, self.response_shm.size)

        self._offmain_status = offmain_build.status_path(queue_name)
        bt.logging.info(f"IPC setup complete: {queue_name}")

    async def initialize(self):
        """
        Initializes the query service runtime components.

        This includes:
        - Setting up POSIX IPC
        - Ensuring a valid dendrite session is active
        - Sending ready signal via pipe

        Returns:
            None
        """
        self.setup_ipc()
        DendriteManager.configure_session(self)
        if self.notify_fd is not None:
            try:
                os.write(self.notify_fd, b'R')
                bt.logging.info("Query service sent ready signal")
            except Exception as e:
                bt.logging.error(f"Query service failed to send ready signal: {e}\n{traceback.format_exc()}")
        bt.logging.info("Query service initialized")

    def validate_responses(self, synapses: dict, request_data: dict, deregistered_uids: set) -> dict:
        """
        Validates miner responses received through dendrite.

        The validation enforces:
        - Matching agent_id
        - Instruction limits per book
        - Trade volume caps
        - Decompression integrity
        - Instruction structure and field correctness

        Aggregates:
        - Response count
        - Instruction totals
        - Success / timeout / failure counts

        Args:
            synapses (dict[int, MarketSimulationStateUpdate]):
                Raw synapse responses from miners.
            request_data (dict): Original request payload sent to miners.
            deregistered_uids (set[int]): Miners excluded from validation.

        Returns:
            tuple:
                (
                    total_valid_responses (int),
                    total_instructions (int),
                    success_count (int),
                    timeout_count (int),
                    failure_count (int)
                )
        """
        gc.disable()
        try:
            total_responses = 0
            total_instructions = 0
            success = 0
            timeouts = 0
            failures = 0

            miner_wealth = request_data.get('miner_wealth', 1000000)
            volume_decimals = request_data.get('volume_decimals', 2)
            book_count = request_data.get('book_count', len(request_data['books']))
            capital_turnover_cap = request_data.get('capital_turnover_cap', 10.0)
            dropped = {}
            drops = []   # each drop as an event: uid, book, instruction type and reason
            if self is not None:   # the method is also called unbound, with no service, by the book-id and skip tests
                self._dropped_instructions = dropped   # per uid, the instructions the caps drop this round
                self._dropped_detail = drops
            max_instructions_per_book = request_data.get('max_instructions_per_book', 100)
            max_reply_instructions, max_reply_bytes = reply_bounds(book_count, max_instructions_per_book)

            book_ids = request_data.get('book_ids')
            engine_mode = request_data.get('engine_mode', 'simulation')
            # The id set is the authority in every mode: a run whose books are not 0..book_count-1 (exchange
            # netuids, or a multi-book layout with gaps) would otherwise refuse real books and forward phantom ids.
            if book_ids is not None:
                valid_book_ids = set(book_ids)
                def book_id_valid(bid): return bid in valid_book_ids
            else:
                def book_id_valid(bid): return bid < book_count

            if engine_mode == 'exchange':
                volume_cap = request_data.get('exchange_volume_cap', 50000.0)
            else:
                volume_cap = round(capital_turnover_cap * miner_wealth, volume_decimals)
            volume_sums = request_data.get('volume_sums', {})

            effective_book_ids = book_ids if book_ids is not None else range(book_count)
            all_miner_volumes = {}
            for uid in synapses.keys():
                if uid not in deregistered_uids:
                    all_miner_volumes[uid] = {
                        book_id: volume_sums.get(uid, {}).get(book_id, 0.0)
                        for book_id in effective_book_ids
                    }

            # the pairs at or over the cap at this round's snapshot: the engine refuses their non-cancel placements
            # when they arrive at the exchange, delayed or not, which a check at acceptance here cannot do
            capped = sorted(
                [int(uid), int(book_id)] for uid, volumes in all_miner_volumes.items()
                for book_id, volume in volumes.items() if volume_cap > 0 and volume >= volume_cap)
            if self is not None:
                self._capped_pairs = capped
            max_delay_ns = int(request_data.get('max_instruction_delay_ns') or 600 * 1_000_000_000)
            checked = set()
            for uid, synapse in synapses.items():
                if uid in deregistered_uids:
                    continue
                if synapse.is_timeout:
                    timeouts += 1
                    continue
                elif synapse.is_failure:
                    failures += 1
                    continue
                elif not synapse.is_success:
                    failures += 1
                    bt.logging.warning(f"UID {uid} invalid state: {synapse.dendrite.status_message}")
                    continue
                
                success += 1
                
                if synapse.compressed:
                    refused = synapse.decompress_reply(
                        version=request_data['version'], max_bytes=max_reply_bytes,
                        max_instructions=max_reply_instructions)
                    if refused:
                        bt.logging.warning(f"Reply from UID {uid} dropped: {refused}")
                        continue
                if not synapse.response:
                    bt.logging.debug(f"UID {uid} failed to respond: {synapse.dendrite.status_message}")
                    continue
                
                if synapse.response.agent_id != uid:
                    bt.logging.warning(f"Invalid response submitted by agent {uid} (Mismatched Agent Ids)")
                    continue

                miner_volumes = all_miner_volumes[uid]
                
                valid_instructions = []
                instructions_per_book = defaultdict(int)
                invalid_agent_id = False
                void_reason = None
                _hotkey = getattr(getattr(synapse, 'dendrite', None), 'hotkey', None)
                volume_cap_logged = False
                delay_logged = False
                uid_cap = volume_cap
                
                for instruction in synapse.response.instructions:
                    try:
                        if instruction.agentId != uid or instruction.type == 'RESET_AGENT':
                            bt.logging.warning(f"Invalid instruction submitted by agent {uid} (Mismatched Agent Ids)")
                            invalid_agent_id = True
                            void_reason = 'reset' if instruction.type == 'RESET_AGENT' else 'agent_id'
                            break
                        
                        if not book_id_valid(instruction.bookId):
                            bt.logging.warning(f"Invalid instruction submitted by agent {uid} (Invalid Book Id {instruction.bookId})")
                            drops.append(_drop_event(uid, instruction, 'invalid_book', _hotkey))
                            dropped[uid] = dropped.get(uid, 0) + 1
                            continue

                        if int(getattr(instruction, 'delay', 0) or 0) > max_delay_ns:
                            if not delay_logged:
                                bt.logging.info(
                                    f"Agent {uid} asked a delay beyond the bound: delay={instruction.delay / 1e9:,.1f}s "
                                    f"> max_instruction_delay={max_delay_ns / 1e9:,.1f}s; instruction DROPPED")
                                delay_logged = True
                            drops.append(_drop_event(uid, instruction, 'delay_bound', _hotkey))
                            dropped[uid] = dropped.get(uid, 0) + 1
                            continue

                        if volume_cap > 0 and miner_volumes[instruction.bookId] >= uid_cap and instruction.type != "CANCEL_ORDERS":
                            if not volume_cap_logged:
                                # SAY WHAT THE CAP AND THE VOLUME ACTUALLY ARE. "hit volume cap on one
                                # or more books" names neither the book, the accumulated volume, nor
                                # the limit -- so an agent silently restricted for the rest of the run
                                # looks identical to one that simply is not trading.
                                bt.logging.info(
                                    f"Agent {uid} hit volume cap: book={instruction.bookId} "
                                    f"volume={miner_volumes[instruction.bookId]:,.2f} >= cap={uid_cap:,.2f} "
                                    f"(capital_turnover_cap x miner_wealth"
                                    f"{', accrued for a new uid' if uid_cap != volume_cap else ''}); instruction DROPPED")
                                volume_cap_logged = True
                            drops.append(_drop_event(uid, instruction, 'volume_cap', _hotkey))
                            dropped[uid] = dropped.get(uid, 0) + 1
                            continue

                        # delegate exists only on placements (stake moves); cancels/closes have no
                        # such field and pydantic raises on assignment, which the except below turned
                        # into silently DROPPING every miner cancel.
                        if engine_mode != 'exchange' and isinstance(instruction, PlaceOrderInstruction):
                            instruction.delegate = synapse.dendrite.hotkey

                        instructions_per_book[instruction.bookId] += 1

                        if instructions_per_book[instruction.bookId] <= max_instructions_per_book:
                            valid_instructions.append(instruction)
                        else:
                            drops.append(_drop_event(uid, instruction, 'per_book_cap', _hotkey))
                            dropped[uid] = dropped.get(uid, 0) + 1
                            
                    except Exception as ex:
                        bt.logging.warning(f"Error processing instruction by agent {uid}: {ex}\n{instruction}\n{traceback.format_exc()}")
                
                if invalid_agent_id:
                    # the whole response is voided: one event, counted for every instruction it carried
                    _voided = len(synapse.response.instructions)
                    drops.append({'uid': uid, 'hotkey': _hotkey, 'book': None, 'type': None, 'client_order_id': None,
                                  'sent': None, 'reason': void_reason or 'agent_id', 'count': _voided})
                    dropped[uid] = dropped.get(uid, 0) + _voided
                    valid_instructions = []
                
                total_submitted = sum(instructions_per_book.values())
                
                if len(valid_instructions) < total_submitted:
                    bt.logging.warning(
                        f"Agent {uid} sent {total_submitted} instructions "
                        f"(Avg. {total_submitted / len(instructions_per_book):.2f} / book), "
                        f"with more than {max_instructions_per_book} instructions on some books - "
                        f"excess instructions dropped. Final count: {len(valid_instructions)}"
                    )
                
                synapse.response.instructions = valid_instructions
                checked.add(uid)
                if valid_instructions:
                    total_responses += 1
                    total_instructions += len(valid_instructions)

            # Instructions reach the engine only through the checks above.
            for uid, synapse in synapses.items():
                if uid not in checked and getattr(synapse, 'response', None) is not None:
                    synapse.response.instructions = []

            return total_responses, total_instructions, success, timeouts, failures
        finally:
            gc.enable()

    async def _query_threaded(self, axon_synapses, uid_list, deregistered_uids, query_start, per_task_timeout):
        """Thread-per-call fan-out (default). Each miner call runs in its own OS
        thread with its own event loop so bittensor's synchronous dendrite prep
        (request signing + JSON serialisation) doesn't block the main loop's
        asyncio timers. A dedicated executor sized to the task count starts all
        threads without queuing. Returns (synapse_responses, completed_count).
        """
        synapse_responses = {}
        wallet = self.wallet
        neuron_timeout = self.config.neuron.timeout
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(len(uid_list), 1))

        # [QUERY-PROFILE] dispatch offset = when a thread first runs, vs
        # query_start; call-dur = full time in the thread (prep + network).
        _prof_thread_offsets = []
        _prof_call_durations = []

        async def query_uid(uid, axon, synapse):
            """Send the synapse to one axon and await its response.

            Args:
                uid: The miner uid, for attribution.
                axon: The axon to dial.
                synapse: The synapse to send.
            """
            loop = asyncio.get_running_loop()

            def run_in_thread():
                """Run one query on the worker thread's event loop."""
                _t_thread = time.time()
                _prof_thread_offsets.append(_t_thread - query_start)
                thread_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(thread_loop)

                async def _call():
                    async with bt.Dendrite(wallet=wallet) as d:
                        d._session = aiohttp.ClientSession(trace_configs=[wire_trace_config()])
                        try:
                            return await asyncio.wait_for(
                                call_on_wire_clock(d(
                                    axons=axon,
                                    synapse=synapse,
                                    timeout=neuron_timeout,
                                    deserialize=False,
                                )),
                                timeout=per_task_timeout,
                            )
                        except asyncio.TimeoutError:
                            synapse.dendrite.status_code = 408
                            return synapse

                try:
                    return thread_loop.run_until_complete(_call())
                finally:
                    _prof_call_durations.append(time.time() - _t_thread)
                    thread_loop.close()
                    asyncio.set_event_loop(None)

            try:
                response = await loop.run_in_executor(executor, run_in_thread)
                return uid, response
            except asyncio.CancelledError:
                synapse.dendrite.status_code = 408
                return uid, synapse
            except Exception as e:
                bt.logging.debug(f"Error querying UID {uid}: {e}\n{traceback.format_exc()}")
                synapse.dendrite.status_code = 500
                return uid, synapse

        query_tasks = [
            asyncio.create_task(query_uid(uid, self.metagraph.axons[index], axon_synapses[uid]))
            for index, uid in round_order(uid_list)
            if uid not in deregistered_uids
        ]

        bt.logging.info(
            f"Created {len(query_tasks)} query tasks, "
            f"starting wait with {self.config.neuron.global_query_timeout}s timeout"
        )

        done, pending = await asyncio.wait(
            query_tasks,
            timeout=self.config.neuron.global_query_timeout,
            return_when=asyncio.ALL_COMPLETED,
        )

        elapsed = time.time() - query_start
        self._last_wait_s = elapsed
        bt.logging.info(f"Wait completed: {len(done)} done, {len(pending)} pending in {elapsed:.4f}s")

        if pending:
            bt.logging.warning(
                f"Global timeout ({self.config.neuron.global_query_timeout}s) reached with "
                f"{len(pending)} tasks still pending — cancelling"
            )
            for task in pending:
                task.cancel()
            # Drain the cancellations so each task's CancelledError handler runs
            # (query_uid returns status-408 synapses) before the closure unbinds.
            await asyncio.gather(*pending, return_exceptions=True)
            pending = set()

        completed_count = 0
        for task in (*done, *pending):
            try:
                uid, response = task.result()
                synapse_responses[uid] = response
                completed_count += 1
            except Exception as e:
                bt.logging.debug(f"Task failed: {e}\n{traceback.format_exc()}")

        _log_query_profile("", _prof_thread_offsets, _prof_call_durations)
        executor.shutdown(wait=False)
        return synapse_responses, completed_count

    async def _query_fanout(self, axon_synapses, uid_list, deregistered_uids, query_start, per_task_timeout,
                            window=0.0, state=None):
        """Single-event-loop fan-out (QUERY_FANOUT=1). No per-call threads: reuses
        bt.Dendrite.call on the shared pooled session, so request signing and
        process_server_response are byte-for-byte bittensor's own — only the
        concurrency model changes vs the threaded path. Step 1 leaves the
        sign/serialise prep inline (dispatch stays staggered at high miner count);
        Step 2 will move that prep to the compression process pool to kill the
        stagger. Returns (synapse_responses, completed_count).

        With a window (neuron.query_window, `window` > 0) each call is sent with the hard cap as its timeout, the wait
        ends once every miner has answered or used its own window from its own request's start, and the calls still
        pending are kept open in self._open_calls, tagged with `state` (the timestamp of the state they answer),
        instead of cancelled.
        """
        synapse_responses = {}
        neuron_timeout = self.config.neuron.timeout
        if window > 0:
            neuron_timeout = per_task_timeout = _hard_cap(self)
        _prof_offsets = []
        _prof_durations = []
        _call_times = self._call_times = {}
        _starts = {}

        async def fire_uid(uid, axon, synapse):
            """Send without awaiting a response body (fire-and-forget notification).

            Args:
                uid: The miner uid, for attribution.
                axon: The axon to dial.
                synapse: The notification to send.
            """
            _t = time.time()
            _starts[uid] = _t
            _prof_offsets.append(_t - query_start)
            try:
                response = await asyncio.wait_for(
                    call_on_wire_clock(self.dendrite.call(axon, synapse, timeout=neuron_timeout, deserialize=False)),
                    timeout=per_task_timeout,
                )
                return uid, response
            except asyncio.TimeoutError:
                synapse.dendrite.status_code = 408
                return uid, synapse
            except Exception as e:
                bt.logging.debug(f"Error querying UID {uid}: {e}\n{traceback.format_exc()}")
                synapse.dendrite.status_code = 500
                return uid, synapse
            finally:
                _prof_durations.append(time.time() - _t)
                _call_times[uid] = time.time() - _t

        fired = [(index, uid) for index, uid in round_order(uid_list) if uid not in deregistered_uids]
        query_tasks = [
            asyncio.create_task(fire_uid(uid, self.metagraph.axons[index], axon_synapses[uid]))
            for index, uid in fired
        ]

        bt.logging.info(
            f"Created {len(query_tasks)} fanout query tasks, "
            + (f"starting wait with a {window}s window per miner (cap {neuron_timeout}s)" if window > 0 else
               f"starting wait with {self.config.neuron.global_query_timeout}s timeout")
        )

        if window > 0:
            done, pending = await _wait_windows(query_tasks, [uid for _index, uid in fired], _starts, window)
        else:
            done, pending = await asyncio.wait(
                query_tasks,
                timeout=self.config.neuron.global_query_timeout,
                return_when=asyncio.ALL_COMPLETED,
            )

        elapsed = time.time() - query_start
        self._last_wait_s = elapsed
        bt.logging.info(f"Wait completed (fanout): {len(done)} done, {len(pending)} pending in {elapsed:.4f}s")

        if pending and window > 0:
            # kept open, not cancelled: each is settled at a later round (settle_open_calls)
            open_calls = getattr(self, "_open_calls", None)
            if open_calls is None:
                open_calls = self._open_calls = {}
            for task, (index, uid) in zip(query_tasks, fired):
                if task in pending:
                    hotkey = getattr(self.metagraph.axons[index], "hotkey", None)
                    open_calls[uid] = OpenCall(uid, task, axon_synapses[uid], state, hotkey,
                                               _starts.get(uid, time.time()), window, neuron_timeout, self.dendrite)
            pending = set()
        elif pending:
            bt.logging.warning(
                f"Global timeout ({self.config.neuron.global_query_timeout}s) reached with "
                f"{len(pending)} tasks still pending — cancelling"
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        # Only `done` tasks carry a (uid, response); cancelled ones fall through
        # to the missing-UID 408 stub in query_miners, matching the threaded path.
        completed_count = 0
        for task in done:
            try:
                uid, response = task.result()
                synapse_responses[uid] = response
                completed_count += 1
            except asyncio.CancelledError:
                pass
            except Exception as e:
                bt.logging.debug(f"Fanout task failed: {e}\n{traceback.format_exc()}")

        _log_query_profile(" fanout", _prof_offsets, _prof_durations)
        return synapse_responses, completed_count

    async def _query_prebuilt(self, axon_synapses, uid_list, deregistered_uids, query_start, per_task_timeout,
                              binary=frozenset(), bounds=None):
        """The fan-out's requests, prepared once per round (neuron.query_prebuilt).

        The same body bytes, headers and reply handling as Dendrite.call, with one nonce and header set per round and
        each distinct books blob JSON-encoded once; per miner only the axon fields, the signature and its own payload
        change. Every request is built and signed before the first is sent, so nothing is prepared while replies
        arrive: a miner's process_time and timeout run from when its own request leaves. Each round's nonce is above
        the previous round's, so a kept dendrite's nonces still increase after the clock steps back. Falls back to the
        fan-out when the synapse declares hashed fields, whose body hash differs per miner.

        neuron.query_binary: a uid in `binary` gets the frames of its JSON request as one msgpack body on wire.ROUTE
        (wire.request_of), with the same headers and signature, and its reply (the compressed response) is read as it
        arrives, under `bounds` (reply_bounds: the instruction and byte caps validate_responses applies to a JSON
        reply). A 404 there is sent again as JSON inside the same deadline, and the uid gets JSON until its replies say
        it reads the wire again. With the option off every uid gets JSON, whatever `binary` names.
        Returns (synapse_responses, completed_count).
        """
        import json
        from bittensor.core.synapse import TerminalInfo

        live = [(index, uid) for index, uid in round_order(uid_list)
                if uid not in deregistered_uids and axon_synapses.get(uid) is not None]
        if not live:
            return {}, 0
        if not _binary(self):
            binary = frozenset()
        first = axon_synapses[live[0][1]]
        if type(first).required_hash_fields:
            return await self._query_fanout(axon_synapses, uid_list, deregistered_uids, query_start, per_task_timeout)
        d = self.dendrite
        neuron_timeout = self.config.neuron.timeout
        d.preprocess_synapse_for_request(self.metagraph.axons[live[0][0]], first, neuron_timeout)
        first.dendrite.nonce = self._last_nonce = max(first.dendrite.nonce, getattr(self, "_last_nonce", 0) + 1)
        shared = first.dendrite.model_dump()
        body_hash = first.body_hash
        base_headers = first.model_copy().to_headers()  # to_headers() stores a size on the synapse it reads
        base_headers["Content-Type"] = "application/json"
        marker = json.dumps("\x00books\x00")
        encoded, decoded, json_requests = {}, {}, {}

        def signed(index, synapse):
            """The synapse's terminals and signature for this round, and its headers less the body's size."""
            axon = self.metagraph.axons[index]
            synapse.timeout = neuron_timeout
            synapse.dendrite = TerminalInfo(**shared)
            synapse.axon = TerminalInfo(ip=axon.ip, port=axon.port, hotkey=axon.hotkey)
            message = f"{shared['nonce']}.{shared['hotkey']}.{axon.hotkey}.{shared['uuid']}.{body_hash}"
            synapse.dendrite.signature = f"0x{d.keypair.sign(message).hex()}"
            headers = dict(base_headers)
            headers.update({
                "bt_header_axon_ip": str(axon.ip), "bt_header_axon_port": str(axon.port),
                "bt_header_axon_hotkey": str(axon.hotkey), "bt_header_dendrite_signature": synapse.dendrite.signature,
            })
            return axon, headers

        def prepare(index, uid, synapse):
            axon, headers = signed(index, synapse)
            headers["total_size"] = str(synapse.get_total_size())  # per miner, into the body too, as to_headers() does
            body = synapse.model_dump()
            books = synapse.compressed.get("books") if isinstance(synapse.compressed, dict) else None
            if books is None:
                body = json.dumps(body)
            else:
                if id(books) not in encoded:
                    encoded[id(books)] = json.dumps(books)
                body["compressed"] = dict(body["compressed"], books="\x00books\x00")
                body = json.dumps(body).replace(marker, encoded[id(books)], 1)
            return (uid, d._get_endpoint_url(axon, request_name=synapse.__class__.__name__), headers, body.encode(),
                    synapse, False)

        def prepare_binary(index, uid, synapse):
            """uid's request on the binary route, or on the JSON route when it carries no frames to send there."""
            if not isinstance(synapse, MarketSimulationStateUpdate):
                return prepare(index, uid, synapse)
            compressed = synapse.compressed
            text = compressed.get("books") if isinstance(compressed, dict) else None
            books = None
            if isinstance(text, str):
                books = decoded.get(id(text))
                if books is None:
                    books = decoded[id(text)] = pybase64.b64decode(text)
            body = wire.request_of(synapse, books)
            if body is None:
                return prepare(index, uid, synapse)
            axon, headers = signed(index, synapse)
            headers.update({"total_size": str(len(body)), "Content-Type": wire.CONTENT_TYPE})
            # kept for a resend as JSON; off the synapse, which carries only the reply, read at its arrival
            json_requests[uid], synapse.compressed = compressed, None
            return (uid, d._get_endpoint_url(axon, request_name=wire.ROUTE), headers, body, synapse, True)

        prepared = [prepare_binary(index, uid, axon_synapses[uid]) if uid in binary
                    else prepare(index, uid, axon_synapses[uid]) for index, uid in live]
        index_of = {uid: index for index, uid in live}

        session = await d.session
        offsets, durations = [], []
        call_times = self._call_times = {}
        keep, retried, fell_back = _reusing(self), [0], []
        opened_before = getattr(self, '_connections', {}).get("new", 0)
        max_instructions, max_bytes = bounds or (0, 0)  # reply_bounds: the instruction cap, then the byte cap

        async def read_binary(uid, response, synapse):
            """A binary reply's body, with the reply's status on the synapse: the body on a 200, None on an error
            answer or a body past its bound. Raises _NoRoute on a 404, a miner without the binary route."""
            if response.status == 200 and response.content_type == wire.CONTENT_TYPE:
                message = response.headers.get("bt_header_axon_status_message", "Success")
                synapse.axon.status_code = synapse.dendrite.status_code = 200
                synapse.axon.status_message = synapse.dendrite.status_message = message
                try:
                    return await _read_capped(response, frame_cap(max_bytes))
                except ReplyRefused as ex:
                    bt.logging.warning(f"Reply from UID {uid} dropped: {ex}")
                    return None
            if response.status == 404:
                raise _NoRoute()
            try:
                message = json.loads(await _read_capped(response, 64 * 1024)).get("message")
            except Exception:
                message = None
            synapse.axon.status_code = synapse.dendrite.status_code = response.status
            synapse.axon.status_message = synapse.dendrite.status_message = message
            return None

        def take_binary(uid, synapse, body):
            """A binary reply's response into the synapse, read under the bounds of a JSON one."""
            try:
                reply = decode_reply_bytes(body, engine=synapse.compression_engine, max_bytes=max_bytes,
                                           max_instructions=max_instructions)
            except ReplyRefused as ex:
                bt.logging.warning(f"Reply from UID {uid} dropped: {ex}")
                return
            if reply is not None:
                try:
                    synapse.response = reply
                except Exception as ex:
                    bt.logging.warning(f"Reply from UID {uid} dropped: response does not validate: {str(ex)[:300]}")

        async def post(uid, url, headers, body, synapse, is_binary):
            first = time.time()
            offsets.append(first - query_start)
            first_m = time.monotonic()
            resent = retried_once = False
            while True:
                sent = time.monotonic()
                clock = {}
                _WIRE_CLOCK.set(clock)  # the session's trace stamps this attempt's request written and answer read
                # a resend runs inside the first attempt's deadline, never on a fresh one
                total = synapse.timeout - (sent - first_m) if resent else synapse.timeout
                try:
                    reply = None
                    async with session.post(url=url, headers=headers, data=body,
                                            timeout=aiohttp.ClientTimeout(total=total)) as response:
                        if is_binary:
                            reply = await read_binary(uid, response, synapse)
                            # the trace stamps an answer read only inside response.read(), which a capped read skips
                            clock["read"] = time.monotonic()
                        else:
                            d.process_server_response(response, await response.json(), synapse)
                    wire_sent, wire_read = clock.get("sent"), clock.get("read")
                    if wire_sent is not None and wire_read is not None and wire_read >= wire_sent:
                        synapse.dendrite.process_time = str(wire_read - wire_sent)
                    else:
                        synapse.dendrite.process_time = str(time.monotonic() - sent)
                    if reply is not None:
                        take_binary(uid, synapse, reply)  # after the clock: decoding is not the miner's time
                except _NoRoute:
                    # a miner back on a release without the binary route: the same request as JSON, now
                    fell_back.append(uid)
                    said = getattr(self, '_binary_uids', None)
                    if said:
                        said.pop(uid, None)
                    synapse.compressed = json_requests.pop(uid)
                    _, url, headers, body, synapse, is_binary = prepare(index_of[uid], uid, synapse)
                    resent = True
                    continue
                except (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError) as e:
                    # a kept connection the miner closed between rounds: once, on a new one, with time left for it; a
                    # connect that failed is not retried, since no connection reaches that miner
                    if (keep and not retried_once and not isinstance(e, aiohttp.ClientConnectorError)
                            and synapse.timeout - (time.monotonic() - first_m) > RETRY_MIN_S):
                        retried[0] += 1
                        resent = retried_once = True
                        continue
                    synapse = d.process_error_message(synapse, synapse.__class__.__name__, e)
                except Exception as e:
                    synapse = d.process_error_message(synapse, synapse.__class__.__name__, e)
                break
            durations.append(time.monotonic() - first_m)
            return uid, synapse

        async def fire(args):
            started = time.monotonic()
            try:
                return await asyncio.wait_for(post(*args), timeout=per_task_timeout)
            except asyncio.TimeoutError:
                args[4].dendrite.status_code = 408
                return args[0], args[4]
            finally:
                call_times[args[0]] = time.monotonic() - started

        tasks = [asyncio.create_task(fire(p)) for p in prepared]
        # The fan-out's own two lines, at the same moments: the round instruments time the wait between them.
        bt.logging.info(f"Created {len(tasks)} fanout query tasks, "
                        f"starting wait with {self.config.neuron.global_query_timeout}s timeout")
        done, pending = await asyncio.wait(tasks, timeout=self.config.neuron.global_query_timeout,
                                           return_when=asyncio.ALL_COMPLETED)
        elapsed = time.time() - query_start
        self._last_wait_s = elapsed  # the round's query wait, as the fan-out records it for the report
        bt.logging.info(f"Wait completed (fanout): {len(done)} done, {len(pending)} pending in {elapsed:.4f}s")
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        synapse_responses = {}
        for task in done:
            try:
                uid, response = task.result()
                synapse_responses[uid] = response
            except Exception as e:
                bt.logging.debug(f"Prebuilt task failed: {e}")
        _log_query_profile(" prebuilt", offsets, durations)
        if keep:
            opened = getattr(self, '_connections', {}).get("new", 0) - opened_before
            bt.logging.info(f"[QUERY-CONN] sent={len(prepared)} new_connections={opened} retried={retried[0]}")
        if _binary(self):
            sizes = sorted(len(p[3]) for p in prepared)
            on_binary = sum(p[5] for p in prepared)
            bt.logging.info(f"[QUERY-WIRE] binary={on_binary} json={len(prepared) - on_binary} "
                            f"fell_back={len(fell_back)} body_kib_median={sizes[len(sizes) // 2] / 1024:.1f}")
        return synapse_responses, len(synapse_responses)

    async def query_miners(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Issues parallel dendrite requests to all miners and collects results.

        Performs:
        - Reconstruction of metagraph axons
        - Compression of books and synapses
        - Parallel async dendrite calls with global timeout
        - Graceful fallback for timed-out or failed miners
        - Response serialization for IPC transport
        - Delegation to response validation

        Args:
            request_data (dict): A fully prepared simulation state update
                containing books, accounts, notices, metagraph data, settings,
                and compression metadata.

        Returns:
            dict: Structured result object:
                {
                    'success': bool,
                    'responses': dict,
                    'error': str (optional),
                    'traceback': str (optional)
                }
        """
        gc_was_enabled = gc.isenabled()
        _old_dendrite = None
        try:
            gc.disable()
            
            _old_dendrite = self.dendrite  # the reference held until the round's dendrite is in place
            await self._round_dendrite()
            
            class MinimalMetagraph:
                def __init__(self, axons, uids):
                    self.axons = axons
                    self.uids = uids

            axon_list = []
            uid_list = []  # Track actual UIDs, not just sequential indices
            version_split = bt.__version__.split(".")
            _version_info = tuple(int(part) for part in version_split)
            _version_int_base = 1000
            version_as_int: int = sum(
                e * (_version_int_base**i) for i, e in enumerate(reversed(_version_info))
            )

            own_hotkey = self.wallet.hotkey.ss58_address
            for uid, axon_data in _queryable_axons(
                request_data['metagraph_axons'], request_data.get('uid'), own_hotkey
            ):
                axon = bt.AxonInfo(
                    version=version_as_int,
                    hotkey=axon_data['hotkey'],
                    coldkey=axon_data['coldkey'],
                    ip=axon_data['ip'],
                    port=axon_data['port'],
                    ip_type=axon_data['ip_type'],
                    protocol=axon_data['protocol'],
                    placeholder1=0,
                    placeholder2=0,
                )
                axon_list.append(axon)
                uid_list.append(uid)

            self.metagraph = MinimalMetagraph(axon_list, uid_list)
            deregistered_uids = set(request_data['deregistered_uids'])

            # neuron.query_window: the calls kept open since the last round are settled first, and their uids get no
            # request this round
            window = self._round_window(request_data) if _window(self) > 0 else 0.0
            queue = None
            if window > 0 or getattr(self, '_open_calls', None):
                queue = self._settle_open_calls(request_data, deregistered_uids)
                kept = [(axon, uid) for axon, uid in zip(axon_list, uid_list) if uid not in queue['excluded']]
                axon_list, uid_list = [axon for axon, _ in kept], [uid for _, uid in kept]
                self.metagraph = MinimalMetagraph(axon_list, uid_list)

            if not uid_list and queue is None:
                bt.logging.warning(
                    "No miners with reachable axons in metagraph — "
                    "skipping forward (will retry next tick)"
                )
                return {
                    'success': True,
                    'responses': {},
                    'validation_stats': {
                        "total_responses": 0,
                        "total_instructions": 0,
                        "success": 0,
                        "timeouts": 0,
                        "failures": 0,
                    },
                }

            bt.logging.info(
                f"Querying {len(self.metagraph.axons)} miners "
                + (f"(UIDs: {min(uid_list)}-{max(uid_list)})" if uid_list else "(each one's call still open)")
            )

            DendriteManager.configure_session(self)

            prebuilt = request_data.get('axon_synapses')
            if not uid_list:
                compressed_books, axon_synapses = None, {}
            elif prebuilt is not None and set(uid_list) <= set(prebuilt):  # neuron.query_prepayload: built in main
                compressed_books, axon_synapses = request_data['books_blob'], prebuilt
            else:
                compressed_books, axon_synapses = build_axon_synapses(
                    request_data, uid_list, self.config.compression.level, self.config.compression.engine,
                    self.config.compression.parallel_workers)

            query_start = time.time()
            synapse_responses = {}
            # Hard asyncio cap per task — must not exceed the global ceiling.
            # NOTE: neuron.timeout+1.0 is intentionally lenient — it matches the
            # historical effective deadline (calls collected up to ~4.0s from
            # issue). Tightening to +0.25 to enforce the 3.0s budget strictly
            # drops ~12 responses/round (miners at 3.25-4.0s round-trip) and is a
            # deliberate scoring change, not a perf tweak — do it separately.
            per_task_timeout = min(
                self.config.neuron.timeout + 1.0,
                self.config.neuron.global_query_timeout,
            )

            # Single-event-loop fan-out is the default query path (see
            # _query_fanout_enabled); drop a .query_threaded sentinel or set
            # QUERY_FANOUT=0 to fall back to the legacy thread-per-call path.
            # Both build the same synapse_responses dict + completed_count; the
            # missing-UID stub and validation below are shared.
            self._call_times = {}  # the fan-out paths fill it per uid; the threaded path leaves it empty
            if not uid_list:
                synapse_responses, completed_count = {}, 0
            elif window > 0:
                synapse_responses, completed_count = await self._query_fanout(
                    axon_synapses, uid_list, deregistered_uids, query_start, per_task_timeout,
                    window=window, state=request_data.get('timestamp'),
                )
            elif _prebuilt(self):
                # neuron.query_binary: the miners whose replies said they read the binary wire, under the reply bounds
                # validate_responses applies; with it off, none
                binary, bounds = frozenset(), None
                if _binary(self):
                    binary = self._binary_round(uid_list, request_data)
                    bounds = reply_bounds(request_data.get('book_count', len(request_data['books'])),
                                          request_data.get('max_instructions_per_book', 100))
                synapse_responses, completed_count = await self._query_prebuilt(
                    axon_synapses, uid_list, deregistered_uids, query_start, per_task_timeout,
                    binary=binary, bounds=bounds,
                )
            elif _query_fanout_enabled():
                synapse_responses, completed_count = await self._query_fanout(
                    axon_synapses, uid_list, deregistered_uids, query_start, per_task_timeout
                )
            else:
                synapse_responses, completed_count = await self._query_threaded(
                    axon_synapses, uid_list, deregistered_uids, query_start, per_task_timeout
                )

            # Stub out any UID that never made it into synapse_responses (a call kept open answers at a later round).
            open_now = getattr(self, '_open_calls', None) or {}
            missing_count = 0
            for uid in uid_list:
                if uid not in deregistered_uids and uid not in synapse_responses and uid not in open_now:
                    stub = axon_synapses[uid]
                    stub.dendrite.status_code = 408
                    synapse_responses[uid] = stub
                    missing_count += 1

            if missing_count > 0:
                bt.logging.info(f"Filled in {missing_count} missing responses as timeouts")

            counts = None
            if queue is not None:
                # the late answers and the misses fill the slots of the uids left out of this round's requests
                synapse_responses.update(queue['responses'])
                counts = {'on_time': completed_count, 'late_taken': queue['late_taken'],
                          'missed_at_cap': queue['missed_at_cap'], 'open': len(open_now),
                          'excluded': len(queue['excluded'])}
                bt.logging.info(query_queue_line(window, counts))

            bt.logging.info(f"Collected {completed_count} Responses")
            if call_times_due(self):
                line = call_times_line(request_data.get('timestamp'), self._call_times, synapse_responses)
                if line:
                    bt.logging.info(line)

            bt.logging.info(
                f"Dendrite call completed ({time.time()-query_start:.4f}s | "
                f"Timeout {self.config.neuron.timeout}s / {self.config.neuron.global_query_timeout}s). "
                f"Total responses collected: {len(synapse_responses)}"
            )

            validate_start = time.time()
            total_responses, total_instructions, success, timeouts, failures = self.validate_responses(
                synapse_responses,
                request_data,
                deregistered_uids
            )
            bt.logging.info(f"Validated Responses ({time.time()-validate_start:.4f}s).")
            if _binary(self):
                self._note_wire(synapse_responses, request_data)
            late = queue['late'] if queue is not None else None
            packed = (self._pack_orders(synapse_responses, request_data['delays'], late)
                      if 'delays' in request_data else {})

            # Heavy cleanup (dealloc of ~255 request synapses + compressed books,
            # aiohttp session teardown) is DEFERRED to after the response is
            # written + the main loop notified (run() calls _post_query_cleanup) —
            # it contributed ~0.1-0.3s to the pre-notify gap and the main loop
            # doesn't need to wait for it. The subprocess idles after notify, so
            # cleanup there is free.
            self._cleanup_refs = (compressed_books, axon_synapses)

            return {
                'success': True,
                'responses': synapse_responses,
                'capped': getattr(self, '_capped_pairs', None),
                **packed,
                # neuron.query_window: per late uid, the state it answered, its process time, the window and the cap
                **({'late': late} if queue is not None else {}),
                'validation_stats': {
                    "total_responses": total_responses,
                    "total_instructions": total_instructions,
                    "success": success,
                    "timeouts": timeouts,
                    "failures": failures,
                    "wait": getattr(self, "_last_wait_s", None),
                    "dropped": dict(getattr(self, "_dropped_instructions", None) or {}),
                    "drops": list(getattr(self, "_dropped_detail", None) or []),
                    **({"queue": {"window": window, **counts}} if counts is not None else {}),
                }
            }

        except Exception as e:
            bt.logging.error(f"Error in query_miners: {e}\n{traceback.format_exc()}")
            return {
                'success': False,
                'error': str(e),
                'traceback': traceback.format_exc()
            }
        finally:
            if gc_was_enabled:
                gc.enable()

    def _round_window(self, request_data):
        """The window this round runs with (neuron.query_window, at most the hard cap): the fan-out path in simulation
        mode only. With the window on and another path selected (prebuilt, threaded) or the exchange engine, one
        warning and 0: the round runs as it does without the window."""
        window = _window(self)
        if window <= 0:
            return 0.0
        other = None
        if (request_data or {}).get('engine_mode') == 'exchange':
            other = "the exchange engine"
        elif _prebuilt(self):
            other = "the prebuilt path (neuron.query_prebuilt)"
        elif not _query_fanout_enabled():
            other = "the threaded path"
        if other is not None:
            if not getattr(self, '_window_warned', False):
                self._window_warned = True
                bt.logging.warning(f"neuron.query_window={window} is for the fan-out path in simulation mode; "
                                   f"{other} is selected, so the window is off and every round runs as without it")
            return 0.0
        return min(window, _hard_cap(self))

    def _settle_open_calls(self, request_data, deregistered_uids):
        """The calls kept open since the last round, settled against this state's metagraph (settle_open_calls); the
        ones still pending stay open."""
        hotkeys = {uid: axon.get('hotkey') for uid, axon in enumerate(request_data.get('metagraph_axons') or [])}
        settled, self._open_calls = settle_open_calls(getattr(self, '_open_calls', None) or {}, hotkeys,
                                                      deregistered_uids, time.time())
        if settled['dropped']:
            bt.logging.info(f"Dropped {settled['dropped']} open call(s) to a uid deregistered or under a new hotkey")
        return settled

    def _carries_open_calls(self, dendrite):
        """True while a call kept open (neuron.query_window) still runs on this dendrite's session."""
        return any(call.dendrite is dendrite and not call.task.done()
                   for call in (getattr(self, '_open_calls', None) or {}).values())

    async def _release_held(self):
        """Closes the sessions of earlier rounds' dendrites once no open call runs on them."""
        held = getattr(self, '_held_dendrites', None) or []
        keep = []
        for d in held:
            if self._carries_open_calls(d):
                keep.append(d)
            else:
                await DendriteManager.close_session(d)
        self._held_dendrites = keep

    def _binary_round(self, uid_list, request_data=None):
        """The uids this round's binary requests go to (neuron.query_binary, simulation mode): those whose replies said
        they read the binary wire, while the hotkey they said it with still holds the uid. None with the option off."""
        if not _binary(self) or (request_data or {}).get('engine_mode') == 'exchange':
            return frozenset()
        said = getattr(self, '_binary_uids', None) or {}
        return frozenset(uid for uid, axon in zip(uid_list, self.metagraph.axons) if said.get(uid) == axon.hotkey)

    def _note_wire(self, synapse_responses, request_data=None):
        """Record the miners whose replies say they read the binary wire (this wire's VERSION, from the uid's own
        agent), with their hotkey. Nothing with the option off."""
        if not _binary(self) or (request_data or {}).get('engine_mode') == 'exchange':
            return
        said = getattr(self, '_binary_uids', None)
        if said is None:
            said = self._binary_uids = {}
        hotkeys = dict(zip(self.metagraph.uids, (axon.hotkey for axon in self.metagraph.axons)))
        for uid, synapse in synapse_responses.items():
            response = getattr(synapse, 'response', None)
            if (response is not None and getattr(response, 'wire', None) == wire.VERSION
                    and response.agent_id == uid and uid in hotkeys):
                said[uid] = hotkeys[uid]

    async def _round_dendrite(self):
        """The dendrite for this round. A new one every round by default, closing the old session first (otherwise
        bittensor's Dendrite.__del__ closes it without an event loop and warns that ClientSession.close was never
        awaited). With neuron.reuse_connections, the same one while its session is open, so the connections it keeps
        alive carry over, with its synapse history cleared so it does not grow with every round."""
        d = self.dendrite
        reuse = bool(getattr(self.config.neuron, 'reuse_connections', False))
        if reuse and d is not None and getattr(d, '_session', None) is not None and not d._session.closed:
            d.synapse_history.clear()
            return d
        if getattr(self, '_open_calls', None) and self._carries_open_calls(d):
            # a call kept open (neuron.query_window) still runs on its session: closed once that call is settled
            held = getattr(self, '_held_dendrites', None)
            if held is None:
                held = self._held_dendrites = []
            held.append(d)
        else:
            await DendriteManager.close_session(d)
        self.dendrite = bt.Dendrite(wallet=self.wallet)
        return self.dendrite

    def _pack_orders(self, synapse_responses, delays, late=None):
        """neuron.orders_packed: delay the checked orders here, as the main process would (set_delays with its settings,
        `delays`, and the round's late answers, `late`), and return them encoded for the simulator; the replies go back
        without their orders. An order the wire cannot encode is left out and counted, as SimulationEngine.respond
        does. What is sent is counted here, with the orders the cancels name, as forward.update_sent_stats counts it,
        since main never sees these orders."""
        pack = msgpack.Packer(use_bin_type=True).pack
        parts, dropped = [], []
        delayed = set_delays(delays, synapse_responses, late)
        sent, named = sent_counts(delayed)
        for response in delayed:
            for instruction in response.instructions:
                item = instruction.serialize()
                try:
                    parts.append(pack(item))
                except (OverflowError, ValueError, TypeError):
                    dropped.append(item["agentId"])
            response.instructions = []
        if dropped:
            bt.logging.error(f"[ORDERS-PACKED] dropped {len(dropped)} instruction(s) the wire cannot encode from "
                             f"agent(s) {sorted(set(dropped))}")
        return {'orders': PackedOrders(len(parts), b"".join(parts)), 'pack_drops': len(dropped), 'sent': sent,
                'cancel_named': named}

    async def _post_query_cleanup(self):
        """Deferred query cleanup, run AFTER the response is written and the main
        loop notified: drop the big request-synapse/compressed-book refs and tear
        down the per-query aiohttp session. Tolerant of the error path (stash may
        be absent) and never raises — a cleanup failure must not kill the loop.
        """
        _t = time.time()
        try:
            refs = getattr(self, '_cleanup_refs', None)
            self._cleanup_refs = None
            del refs
            if hasattr(self, 'metagraph'):
                del self.metagraph
            if getattr(self, 'dendrite', None) is not None and not getattr(self.config.neuron, 'reuse_connections', False):
                if not (getattr(self, '_open_calls', None) and self._carries_open_calls(self.dendrite)):
                    await DendriteManager.close_session(self.dendrite)
            if getattr(self, '_held_dendrites', None):
                await self._release_held()
        except Exception as e:
            bt.logging.warning(f"_post_query_cleanup: {e}")
        bt.logging.info(f"[QPOST-PROFILE] deferred_cleanup={time.time()-_t:.3f}s")


    async def deliver_gentrx_miners(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """Deliver GenTRX assignments to miners via parallel raw HTTP posts.

        Mirrors query_miners pattern: all expensive CPU work (header signing,
        JSON serialization) is done synchronously before any tasks are created
        so that tasks contain only async I/O and never block the event loop.

        Args:
            request_data (dict): Contains 'round' and 'deliveries' (list of
                {uid, axon_data, assignment} dicts).

        Returns:
            dict: {'success': bool, 'ok': int, 'fail': int}
        """
        import json as _json
        import aiohttp as _aio
        from taos.im.protocol.gentrx import GenTRXAssignment

        deliveries = request_data.get('deliveries', [])
        round_id = request_data.get('round', '?')

        if not deliveries:
            return {'success': True, 'ok': 0, 'fail': 0}

        gc_was_enabled = gc.isenabled()
        old_dendrite = self.dendrite
        send_ok = 0
        send_fail = 0

        try:
            gc.disable()

            self.dendrite = bt.Dendrite(wallet=self.wallet)
            DendriteManager.configure_session(self)

            version_as_int: int = sum(
                int(p) * (1000 ** i)
                for i, p in enumerate(reversed(bt.__version__.split(".")))
            )

            # Phase 1 (sync, before task creation): build body + headers.
            # The axon's verify fn uses message=nonce.dendrite_key.MINER_KEY.uuid.body_hash
            # so each miner needs its own signature.  We call preprocess once to get
            # a valid nonce/uuid/body_hash/base-headers, then for each miner do only
            # keypair.sign(per_miner_message) — no pydantic model construction, no
            # to_headers(), no model_dump() — dropping per-miner cost to raw crypto.
            prep_start = time.time()
            first_d = deliveries[0]
            first_adat = first_d['axon_data']
            first_axon = bt.AxonInfo(
                version=version_as_int,
                hotkey=first_adat['hotkey'], coldkey=first_adat['coldkey'],
                ip=first_adat['ip'], port=first_adat['port'],
                ip_type=first_adat['ip_type'], protocol=first_adat['protocol'],
                placeholder1=0, placeholder2=0,
            )
            base_synapse = GenTRXAssignment(**first_d['assignment'])
            base_synapse = self.dendrite.preprocess_synapse_for_request(
                first_axon, base_synapse, 5.0
            )
            base_headers = base_synapse.to_headers()
            base_headers['Content-Type'] = 'application/json'
            base_body = _json.dumps(base_synapse.model_dump()).encode('utf-8')
            synapse_name = base_synapse.name

            # Extract signing inputs from the preprocessed synapse. uuid and
            # body_hash are constant across miners, the nonce is per request.
            dendrite_nonce  = base_synapse.dendrite.nonce
            dendrite_uuid   = base_synapse.dendrite.uuid
            dendrite_hotkey = base_synapse.dendrite.hotkey
            body_hash       = base_synapse.body_hash  # property, matches what preprocess signs with
            bt.logging.info(
                f"[GTX] deliver round={round_id} base prep done in "
                f"{time.time()-prep_start:.3f}s — signing {len(deliveries)} miners"
            )

            t_sign_start = time.time()
            prepared = []
            # The axon rejects a nonce not newer than the last one it accepted for
            # this hotkey:uuid, so every request gets its own nonce, as bittensor's
            # dendrite stamps time.time_ns() per call. Forced strictly increasing.
            last_nonce = dendrite_nonce
            for d in deliveries:
                uid = d['uid']
                adat = d['axon_data']
                miner_hotkey = adat['hotkey']
                nonce = max(time.time_ns(), last_nonce + 1)
                last_nonce = nonce
                # Sign only — skips pydantic overhead that made per-miner cost ~86ms
                message = (
                    f"{nonce}.{dendrite_hotkey}."
                    f"{miner_hotkey}.{dendrite_uuid}.{body_hash}"
                )
                sig = f"0x{self.wallet.hotkey.sign(message).hex()}"
                headers = dict(base_headers)
                headers['bt_header_dendrite_nonce']     = str(nonce)
                headers['bt_header_axon_ip']           = adat['ip']
                headers['bt_header_axon_port']         = str(adat['port'])
                headers['bt_header_axon_hotkey']       = miner_hotkey
                headers['bt_header_dendrite_signature'] = sig
                url = f"http://{adat['ip']}:{adat['port']}/{synapse_name}"
                prepared.append((uid, adat['ip'], adat['port'], url, headers, base_body))
            bt.logging.info(
                f"[GTX] deliver round={round_id} signed {len(prepared)} miners in "
                f"{time.time()-t_sign_start:.3f}s "
                f"(total prep {time.time()-prep_start:.3f}s)"
            )

            # Phase 2 (async): fire all requests concurrently.  Tasks contain
            # only a single session.post() yield — no bittensor overhead inside.
            session = await self.dendrite.session
            per_req_timeout = _aio.ClientTimeout(total=5, sock_connect=1.0)

            ok_lats = []  # latencies of successful deliveries, for timeout review

            async def _fire_one(uid, ip, port, url, headers, body):
                nonlocal send_ok, send_fail
                t0 = time.time()
                try:
                    err_body = ""
                    async with session.post(
                        url, headers=headers, data=body,
                        timeout=per_req_timeout,
                    ) as resp:
                        status = resp.status
                        if status != 200:
                            try:
                                err_body = (await resp.text())[:300]
                            except Exception:
                                pass
                    elapsed = time.time() - t0
                    if status == 200:
                        ok_lats.append(elapsed)
                        # Every delivery logs its latency so per-miner timing is
                        # reviewable from the standard logs (timeout tuning).
                        bt.logging.info(
                            f"[GTX] deliver round={round_id} uid={uid} "
                            f"{ip}:{port} status={status} t={elapsed:.2f}s"
                        )
                        send_ok += 1
                    else:
                        bt.logging.info(
                            f"[GTX] deliver round={round_id} uid={uid} "
                            f"{ip}:{port} status={status} t={elapsed:.2f}s"
                            + (f" err={err_body!r}" if err_body else "")
                        )
                        send_fail += 1
                except asyncio.CancelledError:
                    bt.logging.warning(
                        f"[GTX] deliver round={round_id} uid={uid} "
                        f"cancelled after {time.time()-t0:.2f}s"
                    )
                    send_fail += 1
                    raise
                except Exception as exc:
                    bt.logging.info(
                        f"[GTX] deliver round={round_id} uid={uid} "
                        f"{ip}:{port} {type(exc).__name__}: {exc} t={time.time()-t0:.2f}s"
                    )
                    send_fail += 1

            tasks = [
                asyncio.create_task(_fire_one(uid, ip, port, url, headers, body))
                for uid, ip, port, url, headers, body in prepared
            ]

            t_start = time.time()
            _, pending = await asyncio.wait(tasks, timeout=30)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            t_total = time.time() - t_start
            if ok_lats:
                s = sorted(ok_lats)
                lat_summary = (
                    f" ok_lat[med/p90/max]={s[len(s)//2]:.2f}/"
                    f"{s[int(len(s)*0.9)]:.2f}/{s[-1]:.2f}s"
                    f" ok>2.5s={sum(x > 2.5 for x in s)}"
                )
            else:
                lat_summary = ""
            bt.logging.info(
                f"[GTX] deliver round={round_id} n={len(deliveries)} "
                f"ok={send_ok} fail={send_fail} t={t_total:.2f}s{lat_summary}"
            )
            return {'success': True, 'ok': send_ok, 'fail': send_fail}

        except Exception as e:
            bt.logging.error(f"[GTX] deliver_gentrx_miners error: {e}\n{traceback.format_exc()}")
            return {'success': False, 'error': str(e), 'ok': send_ok, 'fail': send_fail}
        finally:
            if gc_was_enabled:
                gc.enable()
            # the delivery's own session closes on this loop, and the query's dendrite, with the connections it keeps,
            # is put back: dropped, its open session was closed by garbage collection with no loop to await it
            if self.dendrite is not old_dendrite:
                await DendriteManager.close_session(self.dendrite)
                self.dendrite = old_dendrite

    def _offmain_complete(self, request_data):
        """Main's hand-over (lever offmain_build) made whole with this process's parse of the same state and built here
        with main's own function. None when this process does not hold that state (it should, since main hands over
        only a state whose status says so): the round then queries no miner, as when none is reachable."""
        start = time.time()
        compression = self.config.compression
        try:
            if self._offmain is None:
                raise offmain_build.NotParsed("no state has been announced to this process")
            built = self._offmain.complete(request_data, self.wallet.hotkey.ss58_address, compression.level,
                                           compression.engine, compression.parallel_workers)
        except offmain_build.NotParsed as exc:
            bt.logging.error(f"[OFFMAIN] cannot build the hand-over, no miner queried this round: {exc}")
            return None
        bt.logging.info(f"[OFFMAIN] built the miners' requests ({time.time()-start:.4f}s).")
        return built

    async def run(self):
        """
        Main event loop for the standalone query service.

        Responsibilities:
        - Wait for commands from the validator via IPC
        - Read inbound requests from shared memory
        - Execute miner queries and GenTRX deliveries
        - Write results to response shared memory
        - Send acknowledgement signaling readiness
        - Handle shutdown command gracefully

        Returns:
            None
        """
        await self.initialize()

        bt.logging.info("Query service ready, waiting for requests...")
        while True:
            try:
                self.request_queue.receive(timeout=0.0)
                bt.logging.warning("Drained stale message from query request queue")
            except posix_ipc.BusyError:
                break

        while self.running:
            try:
                message, _ = self.request_queue.receive(timeout=receive_timeout(self))
                receive_time = time.time()
                bt.logging.info(f"Received message at {receive_time}")
                command = message.decode('utf-8')

                if command.startswith(offmain_build.COMMAND):
                    # a state main has just read (lever offmain_build): parse it now, beside main; no notification
                    seq, size = offmain_build.parse_message(command)
                    if self._offmain is None:
                        self._offmain = offmain_build.Builder(self._offmain_status)
                    parse_start = time.time()
                    ready = self._offmain.on_state(seq, size)
                    bt.logging.info(f"[OFFMAIN] state {seq} read and parsed ({time.time()-parse_start:.4f}s), "
                                    f"{'ready' if ready else 'not complete: main builds it'}")
                elif command == 'query':
                    read_start = time.time()
                    bt.logging.info(f"Starting read, {read_start - receive_time:.4f}s after receive")                    
                    self.request_mem.seek(0)
                    seek_time = time.time()
                    bt.logging.info(f"Seek completed in {seek_time - read_start:.4f}s")                    
                    size_bytes = self.request_mem.read(8)
                    size_read_time = time.time()
                    bt.logging.info(f"Read size in {size_read_time - seek_time:.4f}s")                    
                    data_size = struct.unpack('Q', size_bytes)[0]
                    request_bytes = self.request_mem.read(data_size)
                    data_read_time = time.time()
                    bt.logging.info(f"Read {data_size} bytes in {data_read_time - size_read_time:.4f}s")
                    
                    request_data = pickle.loads(request_bytes)
                    bt.logging.info(f"Read Query request data ({time.time()-read_start:.4f}s).")
                    if request_data.get(offmain_build.KEY) is not None:
                        request_data = self._offmain_complete(request_data)

                    result = await self.query_miners(request_data) if request_data is not None else _NOT_QUERIED
                    del request_data

                    write_start = time.time()
                    result_bytes = pickle.dumps(result, protocol=5)
                    _q2_dumps_s = time.time() - write_start
                    del result
                    _q2_shmw = time.time()
                    self.response_mem.seek(0)
                    self.response_mem.write(struct.pack('Q', len(result_bytes)))
                    self.response_mem.write(result_bytes)
                    self.response_mem.flush()
                    _q2_resp_mb = len(result_bytes) / 1048576
                    del result_bytes
                    # [Q2-PROFILE] subprocess side of the forward IPC gap: how much
                    # of it is the response pickle.dumps vs the shm write, and how
                    # big the pickled payload is (drives both dumps here and loads
                    # on the main loop). Pairs with the [Q2-PROFILE main] line.
                    bt.logging.info(
                        f"[Q2-PROFILE subproc] resp_dumps={_q2_dumps_s:.3f}s "
                        f"shm_write={time.time()-_q2_shmw:.3f}s resp={_q2_resp_mb:.1f}MB"
                    )
                    bt.logging.info(f"Wrote Query response data ({time.time()-write_start:.4f}s).")
                    
                    if self.notify_fd is not None:
                        try:
                            os.write(self.notify_fd, b'1')
                            bt.logging.info("Sent query completion notification")
                        except Exception as e:
                            bt.logging.error(f"Failed to send notification: {e}\n{traceback.format_exc()}")
                    else:
                        bt.logging.error("Cannot send notification - notify_fd is None!")

                    # Main loop already has the result — heavy dealloc + session
                    # teardown deferred to here (was ~0.1-0.3s pre-notify).
                    await self._post_query_cleanup()

                    gc_start = time.time()
                    gc.collect(generation=2)
                    bt.logging.info(f"Query GC completed in {time.time()-gc_start:.4f}s")
                elif command == 'deliver_gentrx':
                    read_start = time.time()
                    self.request_mem.seek(0)
                    size_bytes = self.request_mem.read(8)
                    data_size = struct.unpack('Q', size_bytes)[0]
                    request_bytes = self.request_mem.read(data_size)
                    request_data = pickle.loads(request_bytes)
                    bt.logging.info(
                        f"[GTX] deliver_gentrx: read {data_size} bytes "
                        f"({time.time()-read_start:.4f}s)"
                    )

                    result = await self.deliver_gentrx_miners(request_data)
                    del request_data

                    write_start = time.time()
                    result_bytes = pickle.dumps(result, protocol=5)
                    del result
                    self.response_mem.seek(0)
                    self.response_mem.write(struct.pack('Q', len(result_bytes)))
                    self.response_mem.write(result_bytes)
                    self.response_mem.flush()
                    del result_bytes
                    bt.logging.info(
                        f"[GTX] deliver_gentrx: wrote response ({time.time()-write_start:.4f}s)"
                    )

                    if self.notify_fd is not None:
                        try:
                            os.write(self.notify_fd, b'G')
                            bt.logging.info("[GTX] Sent deliver_gentrx completion notification")
                        except Exception as e:
                            bt.logging.error(
                                f"[GTX] Failed to send delivery notification: {e}\n"
                                f"{traceback.format_exc()}"
                            )
                    else:
                        bt.logging.error("[GTX] Cannot send notification - notify_fd is None!")

                    gc.collect(generation=2)
                elif command == 'shutdown':
                    bt.logging.info("Shutdown command received")
                    self.running = False

            except posix_ipc.BusyError:
                await asyncio.sleep(0.01)
            except Exception as e:
                bt.logging.error(f"Error in main loop: {e}\n{traceback.format_exc()}")
                bt.logging.error(traceback.format_exc())

        for call in (getattr(self, '_open_calls', None) or {}).values():
            call.task.cancel()
        self.cleanup()

    def cleanup(self):
        """
        Cleans up all POSIX IPC resources used by the query service.

        Actions:
        - Close mmap buffers
        - Close and unlink shared memory segments
        - Close and unlink message queues

        Safe to call multiple times.

        Returns:
            None
        """
        try:
            if self.request_mem:
                self.request_mem.close()
            if self.response_mem:
                self.response_mem.close()
            if self.request_shm:
                self.request_shm.close_fd()
                self.request_shm.unlink()
            if self.response_shm:
                self.response_shm.close_fd()
                self.response_shm.unlink()
            if self.request_queue:
                self.request_queue.close()
                self.request_queue.unlink()
            if self.response_queue:
                self.response_queue.close()
                self.response_queue.unlink()
        except Exception as e:
            bt.logging.error(f"Error cleaning up IPC: {e}\n{traceback.format_exc()}")


def service_parser():
    """The query process's own arguments: the validator starts it with the subset it needs (neurons/validator.py)."""
    parser = argparse.ArgumentParser()
    bt.Wallet.add_args(parser)
    bt.Subtensor.add_args(parser)
    bt.logging.add_args(parser)
    bt.Axon.add_args(parser)

    parser.add_argument('--netuid', type=int, default=1)
    parser.add_argument('--logging.level', type=str, default="info")
    parser.add_argument('--neuron.timeout', type=float, default=3.0)
    parser.add_argument('--neuron.global_query_timeout', type=float, default=4.0)
    parser.add_argument('--compression.level', type=int, default=1)
    parser.add_argument('--compression.engine', type=str, default='zlib')
    parser.add_argument('--compression.parallel_workers', type=int, default=0)
    parser.add_argument('--cpu-cores', type=str, default=None)
    parser.add_argument('--notify-fd', type=int, default=None)
    parser.add_argument('--ipc-prefix', type=str, default='validator',
                        help='Prefix for POSIX IPC resource names — "validator" for simulation, "exchange" for exchange mode')
    # The dendrite lives here, so 0.6.5's kept connections are read here: the validator passes the switch on.
    parser.add_argument('--neuron.reuse_connections', action='store_true', default=False)
    # The requests are built here, so the prebuilt switch is read here too: the validator passes it on.
    parser.add_argument('--neuron.query_prebuilt', action='store_true', default=False)
    # The requests are sent from here, so the binary wire's switch is read here too: the validator passes it on.
    parser.add_argument('--neuron.query_binary', action='store_true', default=False)
    # The calls are held here, so the late-answer queue's window and cap are read here: the validator passes them on.
    parser.add_argument('--neuron.query_window', type=float, default=0.0)
    parser.add_argument('--neuron.query_hard_cap', type=float, default=4.0)
    return parser


if __name__ == '__main__':
    parser = service_parser()
    bt.logging.set_info()
    config = bt.Config(parser)
    bt.logging(config=config)

    if config.cpu_cores:
        cores = [int(c) for c in config.cpu_cores.split(',')]
        os.sched_setaffinity(0, set(cores))
        bt.logging.info(f"Query service assigned to cores: {cores}")

    service = QueryService(config)

    try:
        asyncio.run(service.run())
    except KeyboardInterrupt:
        bt.logging.info("Query service interrupted")
    except Exception as e:
        bt.logging.error(f"Query service crashed: {e}\n{traceback.format_exc()}")
        bt.logging.error(traceback.format_exc())