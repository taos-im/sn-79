"""
validator/engines/simulation.py

SimulationEngine — owns every simulation-specific operation.

This class is populated by moving code that currently lives directly in
validator.py.  The validator is left with only mode-agnostic logic.

Methods and their source locations in the original validator.py:

    start()              ← __init__: load_simulation_config() call +
                           socket-open calls + _start_seed_service() call
    stop()               ← cleanup_ipc(): close _sim_req / _sim_res sockets
    receive()            ← _listen() / orderbook(): socket recv + msgpack
                           unpack + parse_dict + system notice dispatch
    _normalize()         ← handle_state(): field unpack from raw state object
    execute()            ← (no-op; simulator handles instructions internally)
    respond()            ← _listen() finally block: msgpack.packb + socket send
    on_start()           ← onStart(): simulation_id update + timestamp shift +
                           initial_balance reset + open_positions clear + save
    on_end()             ← onEnd(): clear simulation_id + save + update_repo
    collect_resets()     ← process_resets(): scan notices for RDRA/ERDRA

Nothing else moves.  The validator's IPC sockets for /taosim-req and
/taosim-res transfer to this class and are opened in start().
The validator's cleanup_ipc() calls self.engine.stop() to close them.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import logging
import os
import shutil
import sys
import time
import traceback
import zipfile
from collections import defaultdict, deque
from datetime import datetime, timedelta
from pathlib import Path
from threading import Thread
import threading
from typing import TYPE_CHECKING, Any, Optional

import msgpack
import psutil
import torch

from taos import __spec_version__
from taos.im.validator.engines import (
    MarketEngine,
    NormalizedState,
    NormalizedTradeEvent,
)

from taos.im.protocol import MarketSimulationStateUpdate
from taos.im.protocol.simulator import PackedOrders, pack_batch
from taos.im.validator.fundamental import stamp as stamp_fundamental
from taos.im.validator.kept_accounts import fill_accounts
from taos.im.validator import engine_handshake
from taos.im.validator import levers
from taos.im.validator import queued_orders
from taos.im.validator import receipts
from taos.im.validator.multiasset_state import flatten_multiasset_state

if TYPE_CHECKING:
    from taos.im.neurons.validator import Validator

logger = logging.getLogger(__name__)

# Fresh-episode clock floor (ns). A SIMULATION_START whose clock is at/below
# max(grace_period, this) is a genuine new episode → re-derive simulation_id
# from the new logDir. Above it, the start is a mid-run resume/reconnect and the
# locked simulation_id is preserved, so the data service does not treat the
# still-running run as new and prune its history. Floored well above the
# per-run start (clock ~0) yet far below any multi-hour run.
_FRESH_EPISODE_FLOOR_NS = 30 * 60 * 1_000_000_000  # 30 sim-minutes
# How long a restart owed at the run end may wait for the new run to open before the next state update takes it.
_DEFERRED_RESTART_CEILING_S = 3600.0
# How long the run's end waits for its state save before proceeding to the run-end update anyway.
_END_SAVE_TIMEOUT_S = 30.0


def _ipc_name(base: str) -> str:
    """Name of an engine IPC object, with TAOSIM_IPC_SUFFIX appended as the engine and the proxy do."""
    return f"/{base}{os.environ.get('TAOSIM_IPC_SUFFIX', '')}"


def _network_label(network: str) -> str:
    """Map subtensor network name to a filesystem-safe label."""
    _map = {'local': 'localnet', 'test': 'testnet', 'finney': 'mainnet', 'mainnet': 'mainnet'}
    return _map.get(str(network).lower(), str(network).lower().replace('/', '_'))


def _read_first_and_last_nonempty(path: str, tail_chunk: int = 131072) -> tuple[str, Optional[str]]:
    """Return (first line incl. newline, last non-empty line) of a file, reading
    only the head plus a bounded tail.

    Replaces full readlines() scans that only need these two lines: the
    fundamental CSVs grow unboundedly with sim runtime, and reading them whole
    made load_fundamental O(file) — ~9s/scoring round after 20h of sim, under
    both the GIL and _reward_lock. This is O(1) in file size. Reads backwards in
    tail_chunk steps so a line truncated at a chunk boundary is completed by the
    next step; decodes strict utf-8 so corrupt bytes raise (caller catches and
    skips the block, same as the old open('r') path).
    """
    with open(path, 'rb') as f:
        first = f.readline().decode('utf-8')
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        data = b''
        while pos > 0:
            step = min(pos, tail_chunk)
            pos -= step
            f.seek(pos)
            data = f.read(step) + data
            lines = data.split(b'\n')
            for i in range(len(lines) - 1, -1, -1):
                if lines[i].strip():
                    # Complete line only if its start is within the data read so
                    # far (i > 0 ⇒ a newline precedes it; pos == 0 ⇒ file start).
                    if i > 0 or pos == 0:
                        return first, lines[i].decode('utf-8')
                    break
    return first, None


# How long one receive waits before it counts as silence, and how many consecutive silences
# mean the queue we hold is dead rather than merely quiet. 30s x 2 = re-attach after a minute:
# far longer than any normal gap between sim steps, so ordinary quiet never triggers it, and
# short enough that a restart on the engine side cannot strand this end for longer than that.
_MQ_RECV_TIMEOUT_S = 30
_MQ_REATTACH_AFTER = 2


def _run_outputs(run_dir: Path):
    """Every file a run wrote: at its root (a single-market run) and one level down, in each realization's
    <class>-<instance> directory (a multi-asset run)."""
    for entry in run_dir.iterdir():
        if entry.is_dir():
            yield from entry.iterdir()
        else:
            yield entry



def _read_segment(fd: int, size: int) -> bytes | bytearray:
    """The first size bytes of a shared-memory segment, read with pread rather than a mapping. The engine can shrink
    /state between the reader's size check and its read; a shared mapping read past the end of its object is SIGBUS,
    which kills the reading process, while pread past the end comes back short, and the unpack retry
    then reads the segment again. Read into one buffer of the announced size and returned as it is, so a large state
    is copied once, not three times."""
    buf = bytearray(size)
    got = 0
    with memoryview(buf) as view:
        while got < size:
            n = os.preadv(fd, [view[got:]], got)
            if n <= 0:
                break
            got += n
    if got < size:
        return bytes(buf[:got])
    return buf


class RunWentBackwardError(RuntimeError):
    """The engine published a state from a run older than the one this validator has locked."""


def answered_timestamp(raw_dict) -> int | None:
    """The timestamp of the state the next answer is for, sent with it as "answers" so the engine drops an answer
    that names another state (a late answer to a state it sent again); None when the state names no usable one, and
    the answer then names none, which the engine takes as before."""
    ts = raw_dict.get("timestamp") if isinstance(raw_dict, dict) else None
    if isinstance(ts, bool) or not isinstance(ts, int) or ts < 0:
        return None
    return ts


@contextlib.contextmanager
def _reward_lock_held(v):
    """Hold the validator's reward lock from the thread handling the engine's events, so a history transition
    (the shift of a run change, a snapshot's reload) never interleaves with a reward or a checkpoint snapshot in
    progress. Every reward queued before it is applied first. The main loop stays free while it is held."""
    lock, loop = getattr(v, '_reward_lock', None), getattr(v, 'main_loop', None)
    if lock is None or loop is None:
        yield
        return
    acquired, release = threading.Event(), concurrent.futures.Future()

    async def _hold():
        async with lock:
            acquired.set()
            await asyncio.wrap_future(release)

    holder = asyncio.run_coroutine_threadsafe(_hold(), loop)
    while not acquired.wait(0.5):
        if holder.done():
            holder.result()
            raise RuntimeError("the reward lock holder ended before acquiring the lock")
    try:
        yield
    finally:
        release.set_result(None)
        holder.result()


class SimulationEngine(MarketEngine):

    """The simulation-mechanism engine: drives the C++ simulator and consumes its events.

    Counterpart of the exchange engine, behind the same MarketEngine interface.
    """
    # The engine leaves unchanged account entries out (it says so with "dirtyAccountsOnly" in the state): set on the
    # first such state, and read by the validator to give the scoring process's INIT the last complete accounts.
    dirty_accounts_only = False
    # The next answer asks the engine for every account in full (a state could not be completed).
    _ask_full_accounts = False
    # Called with each state's size as soon as its bytes are read (the validator's offmain_build hook); None, nothing.
    _on_state_bytes = None
    # The timestamp of the state being answered, named in the answer ("answers"); None before a state is read.
    _answering_ts = None

    def __init__(self, config: Any, validator: "Validator") -> None:
        self.config    = config
        self.validator = validator

        self._sim_config  = None   # MarketSimulationConfig, populated in start()
        self._book_ids: list[int] = []

        # IPC sockets — opened in start(), closed in stop()
        # These replace self._sim_req / self._sim_res (or however named)
        # on the validator.  Remove those attributes from validator.__init__.
        self._req_socket = None
        self._res_socket = None

        # UI-submitted orders: fetched on a background poll task into
        # _external_buffer, drained into _external_instructions each tick (see
        # MarketEngine._external_orders_loop / _drain_external_orders).
        self._external_instructions: list[dict] = []
        self._external_buffer: list[dict] = []
        self._external_poll_task = None

        # Per-book trigger prices snapshot; populated by the optional SL/TP
        # extension when installed, and left empty otherwise.
        self._live_triggers: dict = {}
        self._sltp_changed: bool = False
        self._sltp_ext = None
        # Optional component; not part of this tree. Import is guarded.
        try:
            from taos.im.validator.engines.exetrx import SLTPInferenceExtension
            self._sltp_ext = SLTPInferenceExtension(self)
        except ImportError:
            pass

    # ─────────────────────────────────────────────────────────────────────────
    # Lifecycle
    # ─────────────────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the engine's consumers and connect to the simulator."""
        v = self.validator

        # ── 1. Load simulation XML config ─────────────────────────────────────
        self._load_config()
        # The run this process resumes keeps its own layout, which a release can change: a class added or removed
        # takes effect at the next run, which the engine starts from the start config.
        self._follow_resumed_run_layout()

        # ── 2. Benchmark agents + effective UID count ─────────────────────────
        v.benchmark_agents = []
        v.benchmark_start_uid = v.subnet_info.max_uids
        if v.config.benchmark.agents:
            self._load_benchmark_agents()
        v.effective_max_uids = v.subnet_info.max_uids + len(v.benchmark_agents)
        v.scores = torch.zeros(
            v.effective_max_uids, dtype=torch.float32, device=v.device
        )

        # ── 3. Initialize all state structures on the validator ────────────────
        self.initialize_structures()

        # ── 4. Open IPC request socket ─────────────────────────────────────────
        import posix_ipc as _posix_ipc
        self._req_socket = _posix_ipc.MessageQueue(
            _ipc_name("taosim-req"),
            flags=_posix_ipc.O_CREAT,
            max_messages=1,
            max_message_size=8,
        )
        self._res_socket = None

        # ── 5. Load persisted state ────────────────────────────────────────────
        v.load_state()
        self._settle_scored_layout()

        # ── 6. Start seed service ──────────────────────────────────────────────
        v.seed_process = None
        self._start_seed_service()

        logger.info(
            "SimulationEngine started: book_count=%d sim_id=%s",
            self._sim_config.book_count,
            getattr(self._sim_config, 'simulation_id', 'unknown'),
        )

    def stop(self) -> None:
        """
        Called from validator.cleanup_ipc().

        Move the socket-close lines from cleanup_ipc() here verbatim, e.g.:
            self._sim_req.close()
            self._sim_res.close()
            posix_ipc.unlink_message_queue(path)  ← if applicable

        Replace with:
            self.engine.stop()
        in cleanup_ipc().
        """
        self._stop_external_poller()
        for sock in (self._req_socket, self._res_socket):
            try:
                if sock is not None:
                    sock.close()
            except Exception as exc:
                logger.debug(f"SimulationEngine.stop socket close: {exc}")
        logger.info("SimulationEngine stopped")

    # ─────────────────────────────────────────────────────────────────────────
    # receive()
    #
    # Source: validator._listen() inner loop, from socket.recv() down to
    # (but not including) the call to handle_state().
    # The finally block moves to respond() below.
    # ─────────────────────────────────────────────────────────────────────────

    async def receive(self) -> tuple[Any, Optional[NormalizedState], float]:
        """
        Read one message from /taosim-req, deserialise, and return a NormalizedState.
        """
        receive_start = time.time()
        self._answering_ts = None
        self._answering_nonce = None
        raw_bytes = await self._next_state_bytes()
        _hook = self._on_state_bytes
        if _hook is not None:
            try:
                _hook(len(raw_bytes))
            except Exception:
                logger.debug("the state-bytes hook failed; main builds this state's requests", exc_info=True)
        _q4_t_recv = time.time()
        # Retry unpack: SHM data may be partially written even after the size
        # poll passes (simulator signals MQ before completing the write), or the
        # buffer may be misframed (stale-MQ / sim-restart size mismatch). A
        # misframe makes msgpack decode a dict/list where a map key is expected
        # and raise TypeError ("unhashable type"), which is NOT a ValueError — so
        # it must be caught here too, otherwise it escapes to _listen, which
        # returns an EMPTY response and silently drops that step's miner orders.
        for _attempt in range(8):
            try:
                nonce, body = engine_handshake.split(raw_bytes)
                raw_dict = msgpack.unpackb(body, raw=False, use_list=True, strict_map_key=False)
                break
            except (ValueError, TypeError, msgpack.UnpackValueError):
                if _attempt == 7:
                    raise
                await asyncio.sleep(0.005 * (2 ** _attempt))
                raw_bytes = await self._recv_bytes_shm_only(raw_bytes)
        _q4_t_unpack = time.time()
        # the state's own msgpack is what the capture and the scoring shadow read, as before the header
        raw_bytes = body
        self._answering_ts = answered_timestamp(raw_dict)
        self._answering_nonce = engine_handshake.answering_nonce(nonce, raw_dict)
        # Multi-asset runs publish a composed request; flatten it to the single-market
        # shape (canonical book ids are globally unique, so the merge is lossless) and
        # keep the per-realization metadata for log-dir-scoped consumers.
        raw_dict, instance_metas = flatten_multiasset_state(raw_dict)
        self._instance_metas = instance_metas
        if not self._complete_accounts(raw_dict):
            return raw_bytes, None, receive_start
        state = self._parse_state(raw_dict)
        _q4_t_parse = time.time()
        normalized = self._normalize(state)
        _q4_t_norm = time.time()
        normalized.logDir = raw_dict.get('logDir')
        # External orders are polled on a background task; drain the buffer with
        # no await so the data-service fetch never sits on the round path.
        self._ensure_external_poller()
        self._external_instructions = self._drain_external_orders()
        queued_orders.tally(self)
        # [Q4-PROFILE] splits recv_norm into recv (shm read), unpack
        # (msgpack.unpackb), parse (_parse_state; pydantic construction, the
        # suspected model_construct hotspot), norm (_normalize) and ext (fetch
        # external orders). Tells us whether parse_dict is fat before optimizing.
        # Emit via bt.logging (loguru): this module's stdlib `logger` is not
        # routed to the pm2 sink, so logger.info() here was silently dropped.
        import bittensor as bt
        bt.logging.info(
            f"[Q4-PROFILE] recv={_q4_t_recv - receive_start:.3f}s "
            f"unpack={_q4_t_unpack - _q4_t_recv:.3f}s "
            f"parse={_q4_t_parse - _q4_t_unpack:.3f}s "
            f"norm={_q4_t_norm - _q4_t_parse:.3f}s "
            f"ext={time.time() - _q4_t_norm:.3f}s "
            f"bytes={len(raw_bytes) / 1048576:.1f}MB"
        )
        if self._external_instructions:
            logger.info(
                "SimulationEngine.receive: %d external order(s) fetched",
                len(self._external_instructions),
            )
        return raw_bytes, normalized, receive_start

    def _normalize(self, state: Any) -> NormalizedState:
        """
        Wrap a MarketSimulationStateUpdate in NormalizedState.

        The simulation state fields (books, accounts, notices) are already in
        exactly the shape _update_trade_volumes() and friends expect — this is
        just a rename/envelope so the validator's handle_state() receives a
        type-stable object regardless of mode.

        Moved from the top of handle_state() where these lines appeared:
            self.simulation_timestamp = state.timestamp
            books    = state.books
            accounts = state.accounts
            notices  = state.notices
            ...
        """
        block_time_ns = getattr(self._sim_config, 'block_time_ns', 12_000_000_000)
        config = self._sim_config.model_copy()
        config.logDir = None  # don't expose log dir to miners

        # Build minimal pools dict from book prices for UI display
        pools: dict = {}
        for netuid_key, book in (state.books or {}).items():
            try:
                nid   = int(netuid_key)
                price = book.get('last_price') or book.get('price', 0)
                if price and price > 0:
                    pools[nid] = {'price': price}
            except Exception:
                pass

        # Cache active book IDs for external order validation (prevents C++ crash on invalid bookId)
        self._active_book_ids: set = {int(k) for k in (state.books or {}).keys()}

        return NormalizedState(
            timestamp = state.timestamp,
            block     = state.timestamp // block_time_ns,
            books     = state.books,
            accounts  = state.accounts,
            notices   = state.notices,
            pools     = pools or None,
            config    = config,
            version   = __spec_version__,
        )

    async def _fetch_external_orders(self) -> list[dict]:
        """Fetch UI-submitted pending orders from the data service and verify them.

        Requires the exchange engine for sr25519 verification and UI→LOB translation.
        The exchange engine is an optional component that is not part of this tree; when it is
        unavailable this becomes a no-op and sim runs continue without UI injection.
        """
        try:
            from taos.im.validator.engines.exchange import ExchangeEngine
        except ImportError:
            return []

        # Prefer simulation.data_service_url; fall back to exchange.data_service_url
        url = (getattr(getattr(self.config, 'simulation', None), 'data_service_url', '')
               or getattr(getattr(self.config, 'exchange', None), 'data_service_url', ''))
        if not url:
            return []
        fetch_url = f"{url.rstrip('/')}/api/v1/orders/pending"
        # the service's receipt on each order, checked before the order's _meta is read (receipts.py)
        receipt_check = receipts.check_for(self, getattr(self.config, 'simulation', None))

        try:
            import aiohttp
            timeout = aiohttp.ClientTimeout(total=3.0)
            _headers = {}
            _secret = os.environ.get("INGEST_SECRET", "")
            if _secret:
                _headers["X-Ingest-Secret"] = _secret
            async with aiohttp.ClientSession() as session:
                async with session.get(fetch_url, headers=_headers, timeout=timeout) as resp:
                    if resp.status != 200:
                        logger.debug(
                            "_fetch_external_orders: HTTP %d from %s", resp.status, fetch_url
                        )
                        return []
                    orders = await resp.json()
                if orders:
                    await receipt_check.ensure_keys(session, url, orders, time.monotonic(), timeout=timeout)
        except Exception as exc:
            logger.debug(f"_fetch_external_orders: {exc}")
            return []

        if not orders:
            return []

        valid: list[dict] = []
        v = self.validator

        bm_by_uid: dict[int, dict] = {
            bm['uid']: bm for bm in getattr(v, 'benchmark_agents', [])
        }
        now_ms = int(time.time() * 1000)

        # Each order inside its own guard: the service's read was destructive, so an exception leaving this loop would
        # lose every order of the fetch, neither placed nor refused.
        for order in orders:
            try:
                refused = receipt_check.admit(order) if isinstance(order, dict) else None
                if refused:
                    translated, reason = None, refused
                else:
                    translated, reason = self._recheck_external_order(order, ExchangeEngine, v, bm_by_uid, now_ms)
            except Exception as exc:
                translated, reason = None, f"malformed order: {exc.__class__.__name__}: {exc}"
            if translated is None:
                self._drop_external_order(order, reason)
                continue
            valid.append(translated)

        return valid

    def _recheck_external_order(self, order, xch, v, bm_by_uid, now_ms) -> tuple[dict | None, str | None]:
        """One fetched order checked again (the validator's half): the uid's owner, a benchmark agent's
        from its configuration and a miner's from the metagraph; the nonce in the queue's window and not taken before;
        the hotkey's signature. Returns the engine instruction, or None and the reason it is refused."""
        from taos.im.validator import client_order_ids, queued_recheck, signed_orders

        meta = order.pop('_meta', {})
        ids = getattr(self, '_client_id_by_uuid', None)
        if ids is None:
            ids = self._client_id_by_uuid = {}
        client_order_ids.remember(ids, order.get('_order_id'), client_order_ids.client_id_of(order))
        if not meta:
            return None, "order missing _meta"

        coldkey    = meta.get('coldkey', '')
        hotkey     = meta.get('hotkey', '')
        nonce      = meta.get('nonce', 0)
        signature  = meta.get('signature', '')
        order_hash = meta.get('order_hash', '')
        uid        = order.get('agentId')

        if uid is None or not coldkey or not hotkey or not signature:
            return None, "incomplete metadata"

        reason = queued_recheck.owner_refusal(uid, hotkey, coldkey, getattr(v, 'metagraph', None), bm_by_uid)
        if reason is None:
            reason = queued_recheck.freshness_refusal(self, meta, now_ms)
        if reason is None:
            reason = signed_orders.hash_refusal(meta)
        if reason is not None:
            return None, reason

        # Re-verify signature: hotkey signs "{nonce}.{hotkey}.{uid}.{order_hash}"
        message = f"{nonce}.{hotkey}.{uid}.{order_hash}"
        if not xch._verify_sr25519(message, signature, hotkey):
            return None, "signature verification failed"
        # the content checked before the nonce is spent, so a copy changed under the signature cannot spend it
        reason = signed_orders.content_refusal(order, meta)
        if reason is not None:
            return None, reason
        if not signed_orders.has_signed_form(meta):
            signed_orders.note_unsigned(self)
        queued_recheck.seen_nonces(self).record(meta)

        # `self=None` is deliberate and must stay positional: the translator is an instance method
        # whose only use of `self` is a step simulation has no state for. Passing None skips that
        # step explicitly; omitting the argument would bind `raw` to `self` instead.
        translated = xch._translate_ui_order(None, order)
        if translated is None:
            return None, f"unrecognised instruction type {order.get('type')}"

        # Validate bookId against the simulator's active books to prevent C++ vector out-of-range crash
        book_id = translated.get('payload', {}).get('bookId')
        active_books = getattr(self, '_active_book_ids', set())
        if book_id is not None and active_books and int(book_id) not in active_books:
            return None, f"bookId={int(book_id)} not in active books"

        # Thread the exchange-API order UUID through the C++ round trip via
        # clientOrderId (UInt32, echoed back in RDPOL/RDPOM and ET events).
        # The data service uses the UUID ('xo' on notices/fills) to drive its
        # durable order-status store. Counter starts high so it can never
        # collide with miner-assigned clientOrderIds.
        ext_oid = order.get('_order_id')
        if ext_oid and 'payload' in translated and translated.get('type') != 'CANCEL_ORDERS':
            cloid = self._next_ext_cloid()
            translated['payload']['clientOrderId'] = cloid
            self._ext_cloid_to_uuid[cloid] = str(ext_oid)

        return translated, None

    def _drop_external_order(self, order, reason) -> None:
        """A refused queued order, logged where pm2 sees it (this module's stdlib logger is not routed there) and
        counted for the drain's gauges. Simulation mode has no notice channel to the data service, so the service is
        not told."""
        import bittensor as bt

        self.queued_fetch_drops = getattr(self, 'queued_fetch_drops', 0) + 1
        uid = order.get('agentId') if isinstance(order, dict) else None
        oid = order.get('_order_id') if isinstance(order, dict) else None
        bt.logging.warning(f"_fetch_external_orders: dropping order uid={uid} oid={oid}: {reason}")

    def _drain_external_orders(self) -> list:
        """The engine's drain, with the orders refused at the fetch since the last drain in its counts, and those queued
        without a signed form."""
        from taos.im.validator import signed_orders

        instrs = super()._drain_external_orders()
        self._count_fetch_drops()
        if isinstance(getattr(self, 'queued_order_counts', None), dict):
            self.queued_order_counts['unsigned_form'] = signed_orders.take_unsigned(self)
        return instrs

    def _count_fetch_drops(self) -> None:
        """The orders refused at the fetch since the last drain, added to that drain's counts (queued_orders_dropped).
        """
        counts = getattr(self, 'queued_order_counts', None)
        if not isinstance(counts, dict):
            return
        counts['dropped'] = int(getattr(self, 'queued_fetch_drops', 0) or 0)
        self.queued_fetch_drops = 0

    def _next_ext_cloid(self) -> int:
        """Monotonic UInt32 clientOrderId for external (exchange-API) orders."""
        if not hasattr(self, '_ext_cloid_to_uuid'):
            self._ext_cloid_to_uuid: dict[int, str] = {}
            self._ext_engineoid_to_uuid: dict[int, str] = {}
        counter = getattr(self, '_ext_cloid_counter', 0) + 1
        self._ext_cloid_counter = counter
        return 3_000_000_000 + (counter % 1_000_000_000)

    # ─────────────────────────────────────────────────────────────────────────
    # execute() — no-op
    # ─────────────────────────────────────────────────────────────────────────

    async def execute(
        self,
        state: NormalizedState,
        miner_responses: list,
    ) -> list[NormalizedTradeEvent]:
        """
        No-op. The C++ simulator processes miner instructions itself and
        injects trade events into the next tick's state.notices.
        _update_trade_volumes() therefore gets pre-populated notices with no
        adapter needed.

        Args:
            state: The block's state update.
            miner_responses: The miners' responses (unused here).

        Returns:
            list: Always empty in simulation mode.
        """
        return []

    # ─────────────────────────────────────────────────────────────────────────
    # respond()
    #
    # Source: validator._listen() finally block
    # ─────────────────────────────────────────────────────────────────────────

    def respond(self, raw_message: Any, response: dict) -> None:
        """
        Serialise and write the validator response to /taosim-res via SHM.

        Args:
            raw_message: The simulator request being answered.
            response: The validator response to serialize.
        """
        try:
            self.validator.last_response = response
            deltas_off = getattr(self, "dirty_accounts_only", False) and not levers.enabled("account_deltas")
            if self._ask_full_accounts or deltas_off:
                response = {**response, "fullAccounts": True}
                self._ask_full_accounts = False
                chain = getattr(self.validator, "_accounts_chain", None)
                if chain is not None:
                    chain.ask_full()
            if self._answering_ts is not None:
                response = {**response, "answers": self._answering_ts}
            if any(isinstance(item, PackedOrders) for item in response.get("responses", ())):  # neuron.orders_packed
                packed, dropped = pack_batch(response)
                if dropped:
                    self.response_pack_drops = getattr(self, "response_pack_drops", 0) + len(dropped)
                    logger.error(f"SimulationEngine.respond: dropped {len(dropped)} instruction(s) the wire cannot "
                                 f"encode from agent(s) {sorted({str(a) for a in dropped})}")
            else:
                try:
                    packed = msgpack.packb(response, use_bin_type=True)
                except (OverflowError, ValueError, TypeError) as exc:
                    packed = self._pack_dropping_unencodable(response, exc)
            nonce = getattr(self, "_answering_nonce", None)
            if nonce is not None:
                packed = engine_handshake.header(nonce) + packed
            self._send_bytes(packed)
            self._engine_handshake().done(nonce, len(packed))
        except Exception as exc:
            logger.error(f"SimulationEngine.respond error: {exc}")

    def _pack_dropping_unencodable(self, response: dict, exc: Exception) -> bytes:
        """The step's message with only the instructions the wire can encode: one instruction that cannot be
        encoded must not cost every other miner its step. The agents whose instructions were dropped are named
        and counted (response_pack_drops), so a repeat offender is visible."""
        kept, dropped = [], []
        for item in response.get("responses", []):
            try:
                msgpack.packb(item, use_bin_type=True)
                kept.append(item)
            except (OverflowError, ValueError, TypeError):
                dropped.append(item.get("agentId") if isinstance(item, dict) else None)
        self.response_pack_drops = getattr(self, "response_pack_drops", 0) + len(dropped)
        logger.error(
            f"SimulationEngine.respond: dropped {len(dropped)} instruction(s) the wire cannot encode from agent(s) "
            f"{sorted({str(a) for a in dropped})} ({type(exc).__name__}: {exc}); {len(kept)} sent")
        return msgpack.packb({**response, "responses": kept}, use_bin_type=True)

    # ─────────────────────────────────────────────────────────────────────────
    # on_start()
    #
    # Source: validator.onStart()  — move the entire body here.
    # Delete validator.onStart() or leave it as a one-line delegation shim
    # if other code calls it directly (then remove the shim later).
    # ─────────────────────────────────────────────────────────────────────────

    def _fresh_threshold(self) -> int:
        """The clock below which a run counts as just opened: the engine's grace period or thirty sim-minutes."""
        _grace = int(getattr(self.validator.simulation, "grace_period", 0) or 0)
        return max(_grace, _FRESH_EPISODE_FLOOR_NS)

    def on_start(self, timestamp, event) -> None:
        """Handle the simulator's start event: reset per-run state.

        Args:
            timestamp: The simulator's start timestamp.
            event: The start event payload.
        """
        # A multi-asset run emits one SIMULATION_START per realization, all on the shared grid timestamp.
        # The run change must be applied ONCE per episode, so duplicates of the same start are absorbed here.
        if getattr(self, "_last_start_ts", None) == timestamp:
            logger.info(
                f"on_start: duplicate SIMULATION_START at t={timestamp} "
                "(further realization of the same episode) — already handled")
            return
        # A notice that arrives AFTER the first state update of the same run already re-opened it (the notice went
        # out while this process was coming up; the update carried the resumed clock) is that same episode.
        _last = getattr(self, "_last_start_ts", None)
        _run = os.path.basename(getattr(event, "logDir", "") or "")[:13]
        _locked = getattr(getattr(self.validator, "simulation", None), "simulation_id", None)
        if _last is not None and timestamp <= _last and _run and _run == _locked:
            logger.info(
                f"on_start: SIMULATION_START at t={timestamp} for run {_run!r}, already opened at t={_last} by its "
                "first state update — absorbed")
            return
        self._last_start_ts = timestamp
        self._open_run(self.validator.simulation_timestamp, timestamp, event.logDir, reason="start event")

    def _open_run(self, old_simulation_timestamp, new_simulation_timestamp, log_dir, *, reason: str) -> None:
        """Move the validator onto a run that has just opened. The start event's handling, and the same
        transition the first state update applies when this process never received that event (a validator
        replaced at the run boundary comes up after the new engine has already sent it).

        Args:
            old_simulation_timestamp: The clock the histories are on (the old run's end).
            new_simulation_timestamp: The new run's start (0 for a fresh episode; the checkpoint's clock on a resume).
            log_dir: The new run's output directory, from the event or the state update.
            reason: What brought us here, for the log.
        """
        v = self.validator
        # Capture the locked simulation_id BEFORE _load_config() rebuilds
        # v.simulation from XML (which resets simulation_id + logDir to None).
        # Needed to preserve it across a mid-run resume (see the reset logic below).
        _prev_sim_id = (
            getattr(v.simulation, "simulation_id", None) if getattr(v, "simulation", None) else None
        )
        _prev_label = self._layout_label()
        _prev_sim = getattr(v, "simulation", None)
        # the layout the records were scored on: a validator down across the boundary loaded the old run's records
        # onto the new run's layout, and only the saved layout says where they belong
        from taos.im.validator.book_layout import layout_of
        _prev_layout = getattr(v, "_scored_layout", None) or layout_of(_prev_sim)
        self._load_config()
        self._adopt_run_layout(log_dir, "the run opened", previous_label=_prev_label)
        volume_decimals = v.simulation.volumeDecimals
        # each class's records follow it to its books in the new layout, the books whose market changed start fresh,
        # the vanished ones are dropped
        from taos.im.validator.trade import layout_book_changes
        _book_changes = layout_book_changes(_prev_layout, v.simulation)
        # passed on only when a book changed, so a run change on the same layout keeps its shape
        if not any(d != "keep" for d in _book_changes.get("books", {}).values()):
            _book_changes = None
        else:
            # the scoring child shifts onto the NEW layout's books, classes and names, which it would otherwise learn only
            # at its next re-INIT
            from taos.im.validator.reward import class_map, class_names_by_index
            _book_changes["layout"] = {
                "book_ids": [int(b) for b in v.simulation.book_ids],
                "book_count": int(len(v.simulation.book_ids)),
                "class_of_book": {str(k): int(c) for k, c in class_map(v).items()},
                "class_names": class_names_by_index(v),
            }

        logger.info(f"Shifting timestamps for simulation restart ({reason})...")

        # Tell the shadow scoring service to run the SAME shift on its own
        # structures. FIFO with the state tee: all old-sim frames precede this,
        # all new-sim frames follow it.
        _shadow = getattr(v, '_scoring_shadow', None)
        if _shadow is not None:
            if _book_changes:
                _shadow.emit_sim_start(old_simulation_timestamp, new_simulation_timestamp, _book_changes)
            else:
                _shadow.emit_sim_start(old_simulation_timestamp, new_simulation_timestamp)

        # The full history shift lives in trade.shift_simulation_histories —
        # shared verbatim with the shadow scoring service so both sides make the
        # identical transition.
        from taos.im.validator.trade import shift_simulation_histories
        with _reward_lock_held(v):
            shift_simulation_histories(
                v, old_simulation_timestamp, new_simulation_timestamp,
                book_count=v.simulation.book_count,
                volume_decimals=volume_decimals,
                lookback=v.config.scoring.kappa.lookback,
                volume_assessment_period=v.config.scoring.activity.trade_volume_assessment_period,
                miner_wealth=v.simulation.miner_wealth,
                effective_max_uids=v.effective_max_uids,
                log=logger.info,
                book_ids=getattr(self, "_book_ids", None) or None,
                **({"book_changes": _book_changes} if _book_changes else {}),
            )
            v._scored_layout = layout_of(v.simulation)

        v.start_time = time.time()
        v.simulation_timestamp = new_simulation_timestamp
        v.start_timestamp = v.simulation_timestamp
        # A scoring-service INIT built AFTER this shift must stamp the NEW clock. When a validator
        # restore and a sim restart race the first INIT, its base_ts carries the OLD clock; the child
        # then discards every new-clock frame as pre-snapshot replay (applied=0), and each boundary
        # costs main the full child timeout plus an in-process compute, which is the
        # "Waiting for rewarding to catch up" backlog.
        if getattr(v, '_shadow_applied_ts', None) is not None:
            v._shadow_applied_ts = new_simulation_timestamp
        v.last_state_time = None
        v.step_rates = []
        # In a multi-asset run every realization's start event names ITS OWN log dir
        # (<run root>/<name>-<instance>); the config tracks the run root, from which
        # realization dirs are re-derived (realization_log_dir / load_fundamental).
        event_log_dir = log_dir
        if getattr(v.simulation, 'backgrounds', None) and event_log_dir:
            base = os.path.basename(os.path.normpath(event_log_dir))
            instance_dirs = {
                f"{name}-{instance}"
                for _flat, name, instance, _cfg in v.simulation.realizations()
            }
            if base in instance_dirs:
                event_log_dir = os.path.dirname(os.path.normpath(event_log_dir))
        if event_log_dir != v.simulation.logDir:
            logger.info(f"Simulation log directory changed: {v.simulation.logDir} -> {event_log_dir}")
            self._notify_seed_log_dir_change(event_log_dir)
            v.simulation.logDir = event_log_dir
        # simulation_id lifecycle. A genuine new episode resets the clock to ~0
        # (start="0"), so on_tick should re-derive the id from the new logDir.
        # But a restart/reconnect that resumes an in-progress run fires this same
        # event with the clock already past the grace period AND (because the
        # simulator writes a wall-clock-named output dir) a rotated logDir —
        # re-deriving there mints a NEW id for the same run, which makes the data
        # service classify it as a new simulation and prune the entire in-progress
        # run's history. So: fresh episode (or no prior id) → reset + re-derive;
        # mid-run resume → preserve the locked id, decoupling it from the logDir.
        _fresh_threshold = self._fresh_threshold()
        if not _prev_sim_id or new_simulation_timestamp <= _fresh_threshold:
            v.simulation.simulation_id = None
            logger.info(
                f"Fresh episode (t={new_simulation_timestamp} <= {_fresh_threshold}ns) — "
                "simulation_id will re-derive from logDir"
            )
        else:
            v.simulation.simulation_id = _prev_sim_id
            logger.warning(
                f"Preserving simulation_id {_prev_sim_id!r} across restart "
                f"(t={new_simulation_timestamp} > grace {_fresh_threshold}ns) — mid-run resume, "
                "not re-deriving from logDir (avoids data-service prune of the in-progress run)"
            )
        # open_positions / initial_balances / recent_trades / recent_miner_trades
        # resets are handled inside shift_simulation_histories (shared with the
        # shadow scoring service).

        self.compress_outputs(start=True)

        logger.info("-"*40)
        logger.info("SIMULATION STARTED")
        logger.info("-"*40)
        logger.info(f"START TIME: {v.start_time}")
        logger.info(f"TIMESTAMP : {v.start_timestamp}")
        logger.info(f"OUT DIR   : {v.simulation.logDir}")
        logger.info("-"*40)

        self.load_fundamental()

        asyncio.run_coroutine_threadsafe(v._save_state_sync(), v.main_loop).result()
        logger.info("Simulation restart complete")
        self._restart_if_deferred(why="the new run is open and its state is saved on the new clock")

    def _resumed_checkpoint(self, state) -> int:
        """The checkpoint a resumed engine restarted from: its first state is one step after it."""
        return int(state.timestamp) - int(getattr(self.validator.simulation, "publish_interval", 0) or 0)

    def _checkpoint_snapshot_for(self, state, run_id):
        """The scoring snapshot kept at the checkpoint this state resumes from, checked from its meta record alone
        ({'path', 'meta'}), or None."""
        from taos.im.validator import checkpoint_snapshot
        v = self.validator
        log_dir = state.logDir or getattr(v.simulation, "logDir", None)
        try:
            return checkpoint_snapshot.check_snapshot(v, run_id, self._resumed_checkpoint(state), log_dir)
        except Exception:
            logger.exception("Could not look up the scoring snapshot for the resumed run")
            return None

    def _recover_from_saved_state(self) -> None:
        """A reload that failed partway leaves some structures at the checkpoint and the rest after it. Every one is
        dropped, the structures are initialised and the saved state files read back through the validator's normal
        loader, as a restart reads them. The caller holds the reward lock."""
        from taos.im.validator.persistence import load_state
        from taos.im.validator.scoring_shadow import _STRUCT_NAMES, _rebuild_structs
        v = self.validator
        fresh = _rebuild_structs({})
        for name in _STRUCT_NAMES:
            setattr(v, name, fresh.get(name, {}))
        v._last_accounted_ts = None
        v._last_prune_timestamp = None
        self.initialize_structures()
        load_state(v)

    def _resume_from_snapshot(self, old_simulation_timestamp, state, checked) -> bool:
        """Reload the scoring state the validator kept at the engine's checkpoint, in place of re-opening the run.

        Under the reward lock, so every reward queued before the resume is applied first and the next one starts
        from the snapshot. The reload streams the snapshot one structure at a time. If it fails partway the mixed
        state is replaced by the saved state files and the run is re-opened on the resumed clock, as without a
        snapshot. Either way the scoring service's replica holds the abandoned stretch, so it is re-initialised from
        main's state; that re-INIT is not a parity failure and does not count toward its storm breaker. Returns
        whether the snapshot was reloaded."""
        from taos.im.validator.checkpoint_snapshot import restore_snapshot_from
        v = self.validator
        ckpt_ts = checked["meta"]["ts"]
        logger.warning(
            f"RESUME FROM THE ENGINE'S CHECKPOINT: the clock went from {old_simulation_timestamp} to "
            f"{state.timestamp} on run {checked['meta']['run_id']!r}; reloading the scoring state kept at the "
            f"checkpoint ({ckpt_ts}), so the replayed stretch counts once and the positions held there are kept"
        )
        failed = None
        with _reward_lock_held(v):
            try:
                restore_snapshot_from(v, checked["path"])
            except Exception as exc:
                failed = exc
                logger.exception(
                    f"The scoring snapshot at {ckpt_ts} could not be read whole; reloading the saved state in its "
                    f"place, so no structure is left at the checkpoint while the others are not")
                self._recover_from_saved_state()
            _shadow = getattr(v, '_scoring_shadow', None)
            if _shadow is not None:
                _shadow.request_reinit(storm=False)
            if failed is None and getattr(v, '_shadow_applied_ts', None) is not None:
                v._shadow_applied_ts = ckpt_ts
        if failed is not None:
            loaded = int(v.simulation_timestamp or 0)
            logger.warning(
                f"RESUME NOT RESTORED: the snapshot reload failed {failed}; every structure is replaced by the saved "
                f"state at {loaded} and the run re-opened on the resumed clock {state.timestamp}, so the replayed "
                "stretch counts twice in every window and the positions held at the checkpoint are reset"
            )
            if loaded > state.timestamp:
                self._open_run(loaded, state.timestamp, state.logDir,
                               reason="clock regression on the resumed run, after a failed snapshot reload")
            v._run_changes_recovered = getattr(v, '_run_changes_recovered', 0) + 1
            v._resumes_unrestored = getattr(v, '_resumes_unrestored', 0) + 1
            return False
        v.simulation_timestamp = ckpt_ts
        v.start_time = time.time()
        v.start_timestamp = ckpt_ts
        v.last_state_time = None
        v.step_rates = []
        v._resumes_restored = getattr(v, '_resumes_restored', 0) + 1
        if getattr(v, 'main_loop', None) is not None:
            asyncio.run_coroutine_threadsafe(v._save_state_sync(), v.main_loop).result()
        self._restart_if_deferred(why="the resumed run is restored and saved at its checkpoint")
        return True

    def _restart_if_deferred(self, *, why: str) -> None:
        """The validator restart a run-end update owes (update.update_validator with restart=False) happens
        only here, after the run change has been applied and saved: the process that handles the start event is
        the one that saves the shifted state, and the replacement loads that. Scheduled a moment later so this
        handler returns and answers the engine first."""
        v = self.validator
        if not getattr(v, '_restart_when_run_opens', None):
            return
        v._restart_when_run_opens = None
        logger.warning(f"RESTARTING THE VALIDATOR ONTO THE UPDATED CODE: {why}")
        from taos.im.validator.update import restart_validator_process
        threading.Timer(2.0, lambda: restart_validator_process(v)).start()

    # ─────────────────────────────────────────────────────────────────────────
    # on_end()
    #
    # Source: validator.onEnd() — move the entire body here.
    # ─────────────────────────────────────────────────────────────────────────

    def on_end(self) -> None:
        """Handle the simulator's end event: flush and close per-run state."""
        v = self.validator
        logger.info("SIMULATION ENDED")
        v.simulation.logDir = None
        # Clear the locked id on a clean end so a restart afterwards re-derives a
        # fresh id for the NEXT episode instead of restoring this (ended) run's id.
        v.simulation.simulation_id = None
        # Forget the episode's start timestamp, or the NEXT episode's SIMULATION_START (every
        # config starts at 0) is absorbed as "a further realization of the same episode" and the
        # restart shift, the config reload and the fundamental load never run for it.
        self._last_start_ts = None
        self._notify_seed_log_dir_change(None)
        v.fundamental_price = {bookId: None for bookId in getattr(v.simulation, 'book_ids', None) or range(v.simulation.book_count)}
        v.pending_notices = {uid: [] for uid in range(v.effective_max_uids)}
        # THE SAVE IS BOUNDED, THE RUN-END UPDATE IS NOT SKIPPED. A save past its bound would raise TimeoutError
        # here and update_repo would never run, so no fresh simulation would start; a large state saved on a
        # host short of memory can take that long. The save is left to finish on the main loop; a failed save is
        # logged. Either way the boundary proceeds.
        _save = asyncio.run_coroutine_threadsafe(v._save_state_sync(), v.main_loop)
        try:
            _save.result(timeout=_END_SAVE_TIMEOUT_S)
        except concurrent.futures.TimeoutError:
            logger.warning(
                f"Run-end state save still running after {_END_SAVE_TIMEOUT_S:.0f}s; proceeding to the run-end "
                f"update, the save completes in the background"
            )
        except Exception:
            logger.exception("Run-end state save failed; proceeding to the run-end update")
        v.update_repo(end=True)

    def on_tick(self, state: NormalizedState) -> None:
        """
        Per-tick simulation state updates — mirrors the block that lived in the
        original handle_state() between version-stamping and volume injection.

        Ordering preserved from original:
          1. Hourly update_repo check against OLD simulation_timestamp
          2. logDir change detection
          3. simulation_timestamp ← state.timestamp
          4. simulation_id ← basename(logDir)[:13]
          5. Periodic log compression
          6. Each book's latest fundamental written into the state for the miners
        """
        v = self.validator
        # A STATE FROM AN OLDER RUN IS REFUSED, NOT MERGED. A new run always has a later id, so a step back means
        # the engine resumed the wrong run directory, and merging it would save a mixed state over the backups.
        _locked = getattr(v.simulation, "simulation_id", None) if v.simulation else None
        _incoming = os.path.basename(state.logDir or "")[:13]
        if _locked and _incoming and _incoming < _locked:
            logger.critical(
                f"REFUSING a state from an older run: locked {_locked!r}, received {_incoming!r} ({state.logDir}). "
                "The engine resumed the wrong run directory; restart it on the locked run."
            )
            raise RunWentBackwardError(f"state from run {_incoming!r} is older than the locked run {_locked!r}")
        # 0. A run that opened without this process. The clock the process holds is the old run's end; the
        #    update belongs to a run that has only just opened; no start event came between. Apply the run
        #    change here, as the event would have, before anything sums the histories on the new clock.
        from taos.im.validator.trade import missed_run_change
        from taos.im.validator import checkpoint_snapshot
        _prev_ts = v.simulation_timestamp
        # A STEP BACK ON THE SAME RUN TO A CHECKPOINT THE VALIDATOR KEPT is a resume, wherever its clock lands: the
        # scoring state saved there is reloaded, so the replay counts once and the positions held there are kept.
        _run = _locked or _incoming
        _snap = None
        if state.timestamp < _prev_ts and _incoming and _incoming == _run:
            _snap = self._checkpoint_snapshot_for(state, _run)
        if _snap is not None:
            self._last_start_ts = state.timestamp
            self._resume_from_snapshot(_prev_ts, state, _snap)
        elif missed_run_change(_prev_ts, state.timestamp, fresh_threshold=self._fresh_threshold()):
            logger.warning(
                f"RUN CHANGE NOT SEEN: the clock went from {_prev_ts} to {state.timestamp} without a start event; "
                "applying the run change now, as the event would have"
            )
            self._open_run(_prev_ts, 0, state.logDir, reason="clock regression at the first state update")
            v._run_changes_recovered = getattr(v, '_run_changes_recovered', 0) + 1
        elif state.timestamp < _prev_ts:
            # THE SAME RUN, ITS CLOCK STEPPED BACK: a resume whose start notice this process never received (the
            # engine can publish it while the validator is still coming up). The
            # near-zero rule above cannot see a resumed clock, and without the re-open the histories keep the old
            # clock, so their stamps sit ahead of the run's. Re-open on the update's clock, as the
            # notice would have; a late copy of that notice is then absorbed by on_start.
            logger.warning(
                f"RESUME NOT SEEN: the clock went from {_prev_ts} to {state.timestamp} on run {_incoming!r} without "
                "a start event; re-opening the run on the resumed clock, as the event would have. There is no "
                f"scoring snapshot at the engine's checkpoint {self._resumed_checkpoint(state)}, so the replayed "
                "stretch counts twice in every window and the positions held at the checkpoint are reset"
            )
            self._last_start_ts = state.timestamp
            self._open_run(_prev_ts, state.timestamp, state.logDir, reason="clock regression on the resumed run")
            v._run_changes_recovered = getattr(v, '_run_changes_recovered', 0) + 1
            v._resumes_unrestored = getattr(v, '_resumes_unrestored', 0) + 1
        elif getattr(v, '_restart_when_run_opens', None) and \
                time.time() - v._restart_when_run_opens > _DEFERRED_RESTART_CEILING_S:
            # The run is ticking, so it opened, yet neither the start event nor the recovery consumed the
            # owed restart. Save on this clock and take it now rather than run the old code for a whole run.
            asyncio.run_coroutine_threadsafe(v._save_state_sync(), v.main_loop).result()
            self._restart_if_deferred(
                why=f"the run has been ticking for over {_DEFERRED_RESTART_CEILING_S:.0f}s with a restart owed")
        # The engine checkpointed the previous state: this state's reward keeps the validator's state there.
        checkpoint_snapshot.mark_if_checkpointed(v, state, _prev_ts, _run)
        # 1. Periodic validator-update check (uses OLD simulation_timestamp)
        if v.simulation_timestamp % 3_600_000_000_000 == 0 and v.simulation_timestamp != 0:
            v.update_repo()
        # 2. Log-directory change detection
        if v.simulation.logDir != state.logDir:
            logger.info(
                f"Simulation log directory changed: {v.simulation.logDir} -> {state.logDir}"
            )
            v.simulation.logDir = state.logDir
            self._notify_seed_log_dir_change(state.logDir)
            self._adopt_run_layout(state.logDir, "the first state of the run", previous_label=self._layout_label())
        # 3. Update simulation_timestamp
        v.simulation_timestamp = state.timestamp
        # 4. Derive simulation_id from logDir — set once and lock; mid-sim logDir
        #    blips must not change the ID or ingest.py will wipe the DB.
        if v.simulation and state.logDir and not v.simulation.simulation_id:
            v.simulation.simulation_id = os.path.basename(state.logDir)[:13]
            logger.info(f"simulation_id locked: {v.simulation.simulation_id!r}")
            # Update validator state file to the versioned path now that sim_id is known.
            # If the placeholder file was already written (e.g. on a fresh start),
            # rename it so continuity is preserved.
            network = _network_label(getattr(v.config.subtensor, 'network', 'local'))
            versioned = v.config.neuron.full_path + f"/validator.simulation.{network}.{v.simulation.simulation_id}.mp"
            placeholder = v.config.neuron.full_path + f"/validator.simulation.{network}.mp"
            if os.path.exists(placeholder) and not os.path.exists(versioned):
                try:
                    os.rename(placeholder, versioned)
                    logger.info(f"validator_state_file renamed: {versioned!r}")
                except OSError as _e:
                    logger.warning(f"Could not rename validator state file: {_e}")
            v.validator_state_file = versioned
            logger.info(f"validator_state_file set: {v.validator_state_file!r}")
        # 5. Periodic log compression
        if v.simulation_timestamp % v.simulation.log_window == v.simulation.publish_interval:
            self.compress_outputs()
        # 6. Every book in the state carries its latest fundamental to the miners
        self._carry_fundamental(state)

    def _carry_fundamental(self, state) -> None:
        """Load the latest fundamental prices and write each into its book in the state."""
        books = getattr(state, 'books', None)
        if not books:
            return
        try:
            self.load_fundamental()
            stamp_fundamental(books, getattr(self.validator, 'fundamental_price', None))
        except Exception:
            logger.exception("Could not attach the fundamental prices to the state")

    # ─────────────────────────────────────────────────────────────────────────
    # collect_resets()
    # ─────────────────────────────────────────────────────────────────────────

    def collect_resets(self, state: NormalizedState, pending: set) -> None:
        """
        Scan validator's own notices for RDRA/ERDRA and add miner UIDs to `pending`.
        Failed resets trigger a pagerduty alert.

        Args:
            state: The block's state update.
            pending: Set of uids to extend with reset targets.
        """
        v = self.validator
        from taos.im.validator.trade import collect_reset_uids
        ok, failed = collect_reset_uids(state, v.uid)
        pending.update(ok)
        for reset in failed:
            v.pagerduty_alert(
                f"Failed to Reset Agent {reset.get('a')} : {reset.get('m')}"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Simulation-specific helpers (moved from validator.py)
    # ─────────────────────────────────────────────────────────────────────────

    def _warn_fundamental_once(self, key: str, message: str) -> None:
        """The fundamental is read at every state update, so each missing or unreadable file is reported once."""
        warned = self.__dict__.setdefault('_fundamental_warned', set())
        if key not in warned:
            warned.add(key)
            logger.warning(message)

    def load_fundamental(self) -> None:
        """Load fundamental price data from simulation output files."""
        v = self.validator
        held = getattr(v, 'fundamental_price', None) or {}

        def read_into(prices: dict, file: str, what: str) -> None:
            try:
                # Only the first line (book ids) and last non-empty line
                # (latest price row) matter; tail-read them in O(1) instead
                # of readlines() over the whole ever-growing file.
                first_line, fp_line = _read_first_and_last_nonempty(file)
                if first_line == '':
                    return
                book_ids = [int(col) for col in first_line.split(',') if col != "Timestamp\n"]
                if fp_line is None or not book_ids or fp_line.strip() == first_line.strip():
                    return
                values = fp_line.strip().split(',')
                if len(values) != len(book_ids) + 1:
                    # A row still being written: its books keep the values last read.
                    prices |= {bid: held.get(bid) for bid in book_ids}
                    return
                prices |= {book_ids[i]: float(price) for i, price in enumerate(values[:-1])}
            except FileNotFoundError:
                self._warn_fundamental_once(file, f"load_fundamental: missing file {file}, skipping {what}")
            except Exception as exc:
                self._warn_fundamental_once(
                    f"{file}:{type(exc).__name__}", f"load_fundamental: error reading {what} fundamental: {exc}")

        if v.simulation.logDir and getattr(v.simulation, 'backgrounds', None):
            # Multi-asset: each realization writes its own fundamental files under
            # <run root>/<name>-<instance>/; the CSV headers carry CANONICAL book
            # ids, so glob per realization dir and let the headers do the mapping.
            prices = {}
            import glob
            # Each realization writes its fundamental files once, at the run's start, into a directory that fills
            # with every book's logs: list it once a run, and again only while it is empty, when a listed file is
            # gone, or when the run's directory changes.
            listed = self.__dict__.setdefault('_fundamental_files', {})
            if listed.get('_logdir') != v.simulation.logDir:
                listed.clear()
                listed['_logdir'] = v.simulation.logDir
            for _flat_idx, name, instance, _config in v.simulation.realizations():
                inst_dir = os.path.join(v.simulation.logDir, f"{name}-{instance}")
                files = listed.get(inst_dir)
                if not files or not all(os.path.exists(f) for f in files):
                    files = sorted(glob.glob(os.path.join(inst_dir, 'fundamental.*.csv')))
                    if files:
                        listed[inst_dir] = files
                    else:
                        listed.pop(inst_dir, None)
                if not files:
                    self._warn_fundamental_once(
                        inst_dir, f"load_fundamental: no fundamental files under {inst_dir}")
                for file in files:
                    read_into(prices, file, f"realization {name}-{instance}")
        elif v.simulation.logDir:
            prices = {}
            for block in range(v.simulation.block_count):
                block_file = os.path.join(
                    v.simulation.logDir,
                    f'fundamental.{block * v.simulation.books_per_block}-'
                    f'{v.simulation.books_per_block * (block + 1) - 1}.csv'
                )
                read_into(prices, block_file, f"block {block}")
        else:
            prices = {bookId: None for bookId in getattr(v.simulation, 'book_ids', None) or range(v.simulation.book_count)}
        v.fundamental_price = prices

    def _compress_outputs(self, start: bool = False) -> None:
        """Compress old simulator log outputs and perform disk cleanup."""
        v = self.validator
        v.compressing = True
        try:
            if v.simulation.logDir:
                log_root = Path(v.simulation.logDir).parent
                for output_dir in log_root.iterdir():
                    if output_dir.is_dir():
                        log_archives = {}
                        log_path = Path(output_dir)
                        for log_file in _run_outputs(log_path):
                            if log_file.is_file() and log_file.suffix == '.log':
                                log_period = log_file.name.split('.')[1]
                                # A NAME THAT DOES NOT CARRY A PERIOD IS SKIPPED, NOT FATAL.
                                # int('') below raised ValueError on any .log whose second
                                # dot-segment has no '-', and the exception escaped the whole
                                # loop: 'PD: Failure during output compression : invalid
                                # literal for int() with base 10'. That
                                # aborts the compression AND the disk cleanup below it, which
                                # is what keeps run/logs from filling the disk.
                                if '-' not in log_period:
                                    continue
                                # AND A NAME THAT CARRIES A PERIOD THIS PARSER CANNOT READ IS ALSO SKIPPED, NOT
                                # FATAL. The guard above only catches names with NO '-' at all. The dominant
                                # naming on disk is YYYYMMDD-HHMM-HHMM, e.g. 'L2-22.20260903-1400-1500.log',
                                # whose second dash-segment is FOUR characters, so [6:] is '' and int('') raises
                                # exactly the ValueError the guard above was written to stop.
                                # Nearly every .log file on disk carries that naming, so the first one raised
                                # and aborted compression AND the disk cleanup below it on every call -- which
                                # is how the log directory grows until the disk fills.
                                try:
                                    if len(log_period) == 13:
                                        log_end = (int(log_period.split('-')[1][:2]) * 3600 + int(log_period.split('-')[1][2:4]) * 60 + int(log_period.split('-')[1][4:])) * 1_000_000_000
                                    else:
                                        log_end = (int(log_period.split('-')[1][:2]) * 86400 + int(log_period.split('-')[1][2:4]) * 3600 + int(log_period.split('-')[1][4:6]) * 60 + int(log_period.split('-')[1][6:])) * 1_000_000_000
                                except (ValueError, IndexError):
                                    continue
                                if log_end < v.simulation_timestamp or (start and str(output_dir.resolve()) != v.simulation.logDir):
                                    log_type = log_file.name.split('-')[0]
                                    label = f"{log_type}_{log_period}"
                                    if label not in log_archives:
                                        log_archives[label] = []
                                    log_archives[label].append(log_file)
                        for label, log_files in log_archives.items():
                            archive = log_path / f"{label}.zip"
                            logger.info(f"Compressing {label} files to {archive.name}...")
                            with zipfile.ZipFile(archive, "w" if not archive.exists() else "a", compression=zipfile.ZIP_DEFLATED) as zipf:
                                # TWO EPISODES CAN OWN THE SAME FILE NAME, AND ONE WOULD BE LOST.
                                #
                                # The entry name was the basename alone while log_files is collected
                                # across episode directories, and the archive is reopened in append
                                # mode. Block ranges restart with every new simulation, so after a
                                # restart `L3-19.00010000-00020000.log` exists in two of them, both
                                # are written under one name, and os.remove deletes both sources.
                                # The zip then holds two entries a reader cannot tell apart, and
                                # fetching by name yields one -- the other is gone for good.
                                #
                                # Disambiguate ONLY on collision, so every archive that never had one
                                # keeps the exact layout its readers already expect.
                                _taken = set(zipf.namelist())
                                for log_file in log_files:
                                    try:
                                        _arc = Path(log_file).name
                                        if _arc in _taken:
                                            _arc = f"{Path(log_file).parent.name}__{_arc}"
                                            logger.warning(
                                                f"{archive.name}: {Path(log_file).name} already present from "
                                                f"another episode; storing it as {_arc} rather than overwriting"
                                            )
                                        _taken.add(_arc)
                                        zipf.write(log_file, arcname=_arc)
                                        os.remove(log_file)
                                        logger.debug(f"Added {log_file.name} to {archive.name}")
                                    except Exception as ex:
                                        logger.error(f"Failed to add {log_file.name} to {archive.name} : {ex}")
                if psutil.disk_usage('/').percent > 85:
                    min_retention_date = int((datetime.today() - timedelta(days=7)).strftime("%Y%m%d"))
                    logger.warning("Disk usage > 85% - cleaning up old outputs...")
                    for output in sorted(log_root.iterdir(), key=lambda f: f.name[:13]):
                        try:
                            archive_date = int(output.name[:8])
                        except Exception:
                            continue
                        if archive_date < min_retention_date:
                            try:
                                if output.is_file() and output.name.endswith('.zip'):
                                    output.unlink()
                                elif output.is_dir():
                                    shutil.rmtree(output)
                                disk_usage = psutil.disk_usage('/').percent
                                logger.info(f"Deleted {output.name} ({disk_usage}% disk available).")
                                if disk_usage <= 85:
                                    break
                            except Exception as ex:
                                v.pagerduty_alert(
                                    f"Failed to remove output {output.name} : {ex}",
                                    details={"trace": traceback.format_exc()}
                                )
        except Exception as ex:
            v.pagerduty_alert(
                f"Failure during output compression : {ex}",
                details={"trace": traceback.format_exc()}
            )
        finally:
            v.compressing = False

    def compress_outputs(self, start: bool = False) -> None:
        """Launch asynchronous log compression in a background thread."""
        v = self.validator
        if not v.compressing:
            Thread(
                target=self._compress_outputs,
                args=(start,),
                daemon=True,
                name=f'compress_{v.step}',
            ).start()

    # ─────────────────────────────────────────────────────────────────────────
    # Config loading (moved from validator.load_simulation_config)
    # ─────────────────────────────────────────────────────────────────────────

    def _load_config(self) -> None:
        """Load simulation XML config and set state file paths on the validator.

        Accepts either a single-market <Simulation> config or a <MultiAssetSimulation>
        wrapper; the latter yields a MultiAssetSimulationConfig whose canonical (sparse)
        book_ids drive every book-keyed structure instead of range(book_count).
        """
        v = self.validator
        import xml.etree.ElementTree as ET
        from taos.im.protocol.models import MarketSimulationConfig, MultiAssetSimulationConfig
        config_path = Path(v.config.simulation.xml_config)
        v.xml_config = ET.parse(config_path).getroot()
        if v.xml_config.tag == "MultiAssetSimulation":
            v.simulation = MultiAssetSimulationConfig.from_multiasset_xml(
                v.xml_config, config_path.resolve().parent)
        else:
            v.simulation = MarketSimulationConfig.from_xml(v.xml_config)
        v.simulator_config_file = str(config_path.resolve())
        network = _network_label(getattr(v.config.subtensor, 'network', 'local'))
        # LOB state: long parameter-list label (unchanged)
        v.simulation_state_file = v.config.neuron.full_path + f"/{v.simulation.label()}.mp"
        # Validator state: pick most recently modified versioned file if one exists;
        # otherwise use the placeholder path (will be renamed when sim_id is locked).
        full_path = Path(v.config.neuron.full_path)
        versioned_files = sorted(
            full_path.glob(f"validator.simulation.{network}.*.mp"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        placeholder = str(full_path / f"validator.simulation.{network}.mp")
        if versioned_files:
            v.validator_state_file = str(versioned_files[0])
            logger.info(f"validator_state_file (startup): {v.validator_state_file!r}")
        else:
            v.validator_state_file = placeholder
        self._sim_config = v.simulation
        # Canonical ids when the config provides them (multi-asset: sparse), else the
        # dense single-market range. Every book-keyed structure init iterates THIS.
        self._book_ids = list(
            getattr(self._sim_config, 'book_ids', None)
            or range(self._sim_config.book_count))

    def _layout_label(self):
        """The loaded layout's label, or None where the simulation config carries none (single-market stubs)."""
        label = getattr(getattr(self.validator, 'simulation', None), 'label', None)
        return label() if callable(label) else None

    def _run_layout(self, run_dir):
        """The multi-asset layout the engine wrote into a run's config.xml, as (xml root, config): read from the run
        root, or from the parent of a realization's directory. None when there is no such file to read."""
        if not run_dir:
            return None
        import xml.etree.ElementTree as ET
        from taos.im.protocol.models import MultiAssetSimulationConfig
        d = Path(run_dir)
        for cfg in (d / "config.xml", d.parent / "config.xml"):
            if not cfg.is_file():
                continue
            try:
                root = ET.parse(cfg).getroot()
                if root.tag != "MultiAssetSimulation":
                    return None
                return root, MultiAssetSimulationConfig.from_multiasset_xml(root, cfg.parent)
            except Exception:
                logger.exception(f"could not read the run's layout from {cfg}")
                return None
        return None

    def _adopt_run_layout(self, run_dir, why: str, previous_label: str | None = None) -> bool:
        """Score the run in run_dir on its own layout when the loaded one differs; True when it was replaced.

        The simulation state file is named after the layout, so it follows; the engine's next run still starts from
        the start config (simulator_config_file). A layout on other books than the loaded ones is refused: every
        book-keyed structure is built on the book ids. With previous_label, the layout scored before a run opened,
        a change across the open re-initialises the scoring service once, so it scores the same classes as main.
        """
        v = self.validator
        changed = False
        current = self._layout_label()
        if current is None:
            return False
        found = self._run_layout(run_dir)
        markets = []
        if found is not None:
            xml, sim = found
            # a run resumed on other class files than the start config's keeps its own markets until it ends
            markets = self._changed_markets(v.simulation, sim) if sim.label() == current else []
            if sim.label() != current or markets:
                if list(sim.book_ids) != list(self._book_ids):
                    # a book count that grew or shrank between runs: the layout is adopted and the book-keyed
                    # structures follow at the open (each class's records follow it to its books, added books start
                    # empty, vanished ones are dropped)
                    logger.warning(
                        f"LAYOUT ON OTHER BOOKS ({why}): the run in {run_dir} has {sim.book_count} books on "
                        f"{sim.label()}, the loaded structures {len(self._book_ids)} on {v.simulation.label()}; "
                        "the layout is adopted, the vanished books' histories are dropped at the open")
                    self._book_ids = [int(b) for b in sim.book_ids]
                if True:
                    old = v.simulation.label()
                    sim.logDir = v.simulation.logDir
                    sim.simulation_id = v.simulation.simulation_id
                    v.xml_config = xml
                    v.simulation = sim
                    self._sim_config = sim
                    v.simulation_state_file = v.config.neuron.full_path + f"/{sim.label()}.mp"
                    logger.warning(
                        f"LAYOUT FROM THE RUN ({why}): {old} -> {sim.label()}"
                        + (f", the market of {', '.join(markets)} from the run's class files" if markets else "")
                        + f"; the next run starts from {v.simulator_config_file}")
                    changed = True
        if previous_label is not None and (self._layout_label() != previous_label or markets):
            shadow = getattr(v, '_scoring_shadow', None)
            if shadow is not None:
                shadow.request_reinit()
        return changed

    @staticmethod
    def _changed_markets(loaded, run) -> list[str]:
        """The classes of the run's layout whose market is not the loaded layout's on the same books."""
        from taos.im.validator.trade import layout_book_changes
        books = layout_book_changes(loaded, run).get("books", {})
        try:
            classes = run.asset_classes()
        except Exception:
            logger.debug("the run's layout has no asset classes to compare", exc_info=True)
            return []
        return [c.name for c in classes if any(books.get(int(b), "keep") != "keep" for b in c.books)]

    def _follow_resumed_run_layout(self) -> bool:
        """At start, score the run the engine resumes on its own layout. That run is the newest run directory with a
        checkpoint (the engine's `-c latest` rule); it is followed when this process's newest saved state is that
        run's, and otherwise the run change at the first state of the other run sets the layout."""
        v = self.validator
        if not getattr(v, 'repo_path', None):
            return False
        logs = Path(v.repo_path) / 'simulate' / 'trading' / 'run' / 'logs'
        try:
            runs = sorted(d for d in logs.iterdir()
                          if d.is_dir() and any((c / 'common.ckpt').is_file() for c in (d / 'ckpt').glob('*')))
        except OSError:
            return False
        parts = Path(getattr(v, 'validator_state_file', '') or '').name.split('.')
        sim_id = parts[3] if len(parts) >= 5 else None
        if not runs or not sim_id or not runs[-1].name.startswith(sim_id):
            return False
        return self._adopt_run_layout(runs[-1], f"start on the resumed run {runs[-1].name}")

    def _settle_scored_layout(self) -> None:
        """After the load, the layout the loaded records were scored on, which the next run's open compares with its
        own: the one the state saved; for a state saved without one (an older version's), the layout in the
        config.xml of the run the state was saved in; else the loaded layout. A validator down across a boundary that
        changed the layout loads the old run's records onto the new layout, and the open moves them by this."""
        v = self.validator
        from taos.im.validator.book_layout import layout_of
        if getattr(v, '_scored_layout', None):
            return
        parts = Path(getattr(v, 'validator_state_file', '') or '').name.split('.')
        sim_id = parts[3] if len(parts) >= 5 else None
        found = None
        if sim_id and getattr(v, 'repo_path', None) and Path(getattr(v, 'validator_state_file', '')).is_file():
            logs = Path(v.repo_path) / 'simulate' / 'trading' / 'run' / 'logs'
            try:
                runs = sorted(d for d in logs.iterdir() if d.is_dir() and d.name.startswith(sim_id))
            except OSError:
                runs = []
            found = self._run_layout(runs[-1]) if runs else None
        v._scored_layout = layout_of(found[1] if found else getattr(v, 'simulation', None))
        if found and v._scored_layout != layout_of(v.simulation):
            logger.warning(f"The loaded records were scored on the layout of run {runs[-1].name}, not the loaded one; "
                           "the next run's open moves them to their classes' books")

    # ─────────────────────────────────────────────────────────────────────────
    # Benchmark agent handling (moved from validator)
    # ─────────────────────────────────────────────────────────────────────────

    def _load_benchmark_agents(self) -> None:
        """Load benchmark agent configurations from JSON file."""
        v = self.validator
        import json
        try:
            with open(v.config.benchmark.agents, 'r') as f:
                benchmark_config = json.load(f)
            import bittensor as bt
            for idx, agent in enumerate(benchmark_config['agents']):
                uid = v.benchmark_start_uid + idx
                coldkey = agent.get('coldkey', 'benchmark')
                v.benchmark_agents.append({
                    'uid': uid,
                    'name': agent['name'],
                    'ip': agent['ip'],
                    'port': agent['port'],
                    'hotkey': agent['hotkey'],
                    'coldkey': coldkey,
                    'axon': bt.AxonInfo(
                        ip=agent['ip'],
                        port=agent['port'],
                        hotkey=agent['hotkey'],
                        coldkey=coldkey,
                        version=v.metagraph.axons[0].version,
                        ip_type=v.metagraph.axons[0].ip_type,
                        protocol=v.metagraph.axons[0].protocol,
                    )
                })
                logger.info(
                    f"Loaded benchmark agent: {agent['name']} (UID {uid}) "
                    f"at {agent['ip']}:{agent['port']}"
                )
        except Exception as ex:
            logger.error(f"Failed to load benchmark agents: {ex}")
            logger.error(traceback.format_exc())
            v.benchmark_agents = []

    def get_extended_metagraph(self):
        """Return metagraph extended with benchmark agent UIDs."""
        v = self.validator
        if not v.benchmark_agents:
            return v.metagraph

        import bittensor as bt
        import torch as _torch
        extended_axons = [None] * v.effective_max_uids
        extended_hotkeys = [None] * v.effective_max_uids

        for uid, axon in enumerate(v.metagraph.axons):
            extended_axons[uid] = axon
            extended_hotkeys[uid] = v.metagraph.hotkeys[uid]

        for i, agent in enumerate(v.benchmark_agents):
            uid = v.benchmark_start_uid + i
            extended_axons[uid] = agent['axon']
            extended_hotkeys[uid] = agent['hotkey']

        placeholder_axon = bt.AxonInfo(
            version=v.metagraph.axons[0].version if v.metagraph.axons else 0,
            hotkey="",
            coldkey="",
            ip="0.0.0.0",
            port=0,
            ip_type=4,
            protocol=4,
            placeholder1=0,
            placeholder2=0,
        )
        for uid in range(v.effective_max_uids):
            if extended_axons[uid] is None:
                extended_axons[uid] = placeholder_axon
                extended_hotkeys[uid] = placeholder_axon.hotkey

        class ExtendedMetagraph:
            """Metagraph wrapper carrying the benchmark uids beyond the chain's own."""
            def __init__(self, uids, hotkeys, axons):
                self.uids = _torch.tensor(uids)
                self.hotkeys = hotkeys
                self.axons = axons

        return ExtendedMetagraph(
            list(range(v.effective_max_uids)),
            extended_hotkeys,
            extended_axons,
        )

    def on_resync_metagraph(self, old_size: int, new_size: int) -> None:
        """Update benchmark agent UIDs when metagraph size changes.

        Benchmark slots are PINNED to subnet_info.max_uids (the subnet's
        configured capacity) — NOT to the current registered-neuron count
        from `len(metagraph.hotkeys)`. Otherwise the benchmark UID slides
        with each new registration and overwrites real chain UIDs in the
        meta:agents Redis key.

        Args:
            old_size: Metagraph size before the resync.
            new_size: Metagraph size after.
        """
        v = self.validator
        old_effective_max_uids = v.effective_max_uids
        v.benchmark_start_uid = v.subnet_info.max_uids
        v.effective_max_uids = v.subnet_info.max_uids + len(v.benchmark_agents)
        if old_effective_max_uids == v.effective_max_uids:
            return

        import torch as _torch
        logger.info(
            f"Resizing scores tensor: {old_effective_max_uids} -> {v.effective_max_uids} "
            f"(network: {new_size}, benchmarks: {len(v.benchmark_agents)})"
        )
        new_scores = _torch.zeros(
            v.effective_max_uids, dtype=_torch.float32, device=v.device
        )
        min_len = min(old_effective_max_uids, v.effective_max_uids)
        new_scores[:min_len] = v.scores[:min_len]
        v.scores = new_scores

        new_gentrx = _torch.zeros(
            v.effective_max_uids, dtype=_torch.float32, device=v.device
        )
        new_gentrx[:min_len] = v.gentrx_scores[:min_len]
        v.gentrx_scores = new_gentrx

        if v.benchmark_agents:
            logger.info("Updating benchmark agent UIDs...")
            for idx, agent in enumerate(v.benchmark_agents):
                old_uid = agent['uid']
                new_uid = v.benchmark_start_uid + idx
                if old_uid == new_uid:
                    continue
                logger.info(f"Benchmark agent {agent['name']}: UID {old_uid} -> {new_uid}")
                agent['uid'] = new_uid
                for data_dict in [
                    v.miner_stats, v.initial_balances, v.activity_factors,
                    v.pnl_factors, v.kappa_values, v.unnormalized_scores,
                    v.inventory_history, v.trade_volumes, v.realized_pnl_history,
                    v.open_positions,
                ]:
                    if old_uid in data_dict:
                        data_dict[new_uid] = data_dict.pop(old_uid)
                for volume_dict in [
                    v.volume_sums, v.maker_volume_sums, v.taker_volume_sums,
                    v.self_volume_sums, v.roundtrip_volume_sums,
                ]:
                    if old_uid in volume_dict:
                        volume_dict[new_uid] = volume_dict.pop(old_uid)
                if old_uid in v.roundtrip_volumes:
                    v.roundtrip_volumes[new_uid] = v.roundtrip_volumes.pop(old_uid)
                if old_uid < len(v.scores):
                    v.scores[new_uid] = v.scores[old_uid]
                    v.scores[old_uid] = 0.0
                if old_uid < len(v.gentrx_scores):
                    v.gentrx_scores[new_uid] = v.gentrx_scores[old_uid]
                    v.gentrx_scores[old_uid] = 0.0

    # ─────────────────────────────────────────────────────────────────────────
    # Structure initialization (moved from validator._initialize_all_structures)
    # ─────────────────────────────────────────────────────────────────────────

    def initialize_structures(self) -> None:
        """Initialize all UID-indexed state structures on the validator."""
        v = self.validator
        # Canonical id set: dense range in single-market mode, sparse canonical ids in
        # multi-asset mode. Never iterate range(book_count) for book-keyed structures.
        book_ids = self._book_ids or list(range(self._sim_config.book_count))
        logger.info(
            f"Initializing structures for {v.effective_max_uids} UIDs "
            f"(network: {v.subnet_info.max_uids}, benchmarks: {len(v.benchmark_agents)}) "
            f"with {len(book_ids)} books"
        )

        v.simulation_timestamp = 0
        v.initial_balances_published = {uid: False for uid in range(v.effective_max_uids)}

        if not hasattr(v, 'activity_factors') or len(v.activity_factors) < v.effective_max_uids:
            v.activity_factors = {
                uid: {bookId: 0.0 for bookId in book_ids}
                for uid in range(v.effective_max_uids)
            }
        if not hasattr(v, 'pnl_factors') or len(v.pnl_factors) < v.effective_max_uids:
            v.pnl_factors = {
                uid: {bookId: 1.0 for bookId in book_ids}
                for uid in range(v.effective_max_uids)
            }
        if not hasattr(v, 'kappa_values') or len(v.kappa_values) < v.effective_max_uids:
            v.kappa_values = {
                uid: {
                    'books': {bookId: None for bookId in book_ids},
                    'books_weighted': {bookId: None for bookId in book_ids},
                    'total': None, 'average': None, 'median': None,
                    'normalized_average': 0.0, 'normalized_median': 0.0,
                    'normalized_total': 0.0,
                    'activity_weighted_normalized_median': 0.0,
                    'penalty': 0.0, 'score': 0.0,
                }
                for uid in range(v.effective_max_uids)
            }
        if not hasattr(v, 'unnormalized_scores') or len(v.unnormalized_scores) < v.effective_max_uids:
            v.unnormalized_scores = {uid: 0.0 for uid in range(v.effective_max_uids)}
        if not hasattr(v, 'trade_volumes') or len(v.trade_volumes) < v.effective_max_uids:
            v.trade_volumes = {
                uid: {
                    bookId: {'total': {}, 'maker': {}, 'taker': {}, 'self': {}}
                    for bookId in book_ids
                }
                for uid in range(v.effective_max_uids)
            }
        if not hasattr(v, 'initial_balances') or len(v.initial_balances) < v.effective_max_uids:
            v.initial_balances = {
                uid: {
                    bookId: {'BASE': None, 'QUOTE': None, 'WEALTH': None}
                    for bookId in book_ids
                }
                for uid in range(v.effective_max_uids)
            }
        if not hasattr(v, 'recent_miner_trades') or len(v.recent_miner_trades) < v.effective_max_uids:
            v.recent_miner_trades = {
                uid: {bookId: [] for bookId in book_ids}
                for uid in range(v.effective_max_uids)
            }
        if not hasattr(v, 'miner_stats') or len(v.miner_stats) < v.effective_max_uids:
            v.miner_stats = {
                uid: {'requests': 0, 'timeouts': 0, 'failures': 0, 'rejections': 0, 'call_time': []}
                for uid in range(v.effective_max_uids)
            }
        if not hasattr(v, 'recent_trades'):
            v.recent_trades = {bookId: [] for bookId in book_ids}
        if not hasattr(v, 'fundamental_price'):
            v.fundamental_price = {bookId: None for bookId in book_ids}

        if not hasattr(v, 'volume_sums'):
            v.volume_sums = defaultdict(lambda: defaultdict(float))
        if not hasattr(v, 'maker_volume_sums'):
            v.maker_volume_sums = defaultdict(lambda: defaultdict(float))
        if not hasattr(v, 'taker_volume_sums'):
            v.taker_volume_sums = defaultdict(lambda: defaultdict(float))
        if not hasattr(v, 'self_volume_sums'):
            v.self_volume_sums = defaultdict(lambda: defaultdict(float))
        if not hasattr(v, 'open_positions'):
            v.open_positions = defaultdict(lambda: defaultdict(lambda: {
                'longs': deque(), 'shorts': deque()
            }))
        if not hasattr(v, 'inventory_history'):
            v.inventory_history = {uid: {} for uid in range(v.effective_max_uids)}
        if not hasattr(v, 'realized_pnl_history'):
            v.realized_pnl_history = defaultdict(lambda: defaultdict(dict))
        if not hasattr(v, 'roundtrip_volumes'):
            v.roundtrip_volumes = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        if not hasattr(v, 'roundtrip_volume_sums'):
            v.roundtrip_volume_sums = defaultdict(lambda: defaultdict(float))
        if not hasattr(v, 'kappa_cache'):
            v.kappa_cache = {}
        if not hasattr(v, 'pending_notices'):
            v.pending_notices = {uid: [] for uid in range(v.effective_max_uids)}

        logger.info(f"All structures initialized for {v.effective_max_uids} UIDs")

    # ─────────────────────────────────────────────────────────────────────────
    # State persistence (moved from validator snapshot methods)
    # ─────────────────────────────────────────────────────────────────────────

    def build_simulation_state(self) -> dict:
        """Build simulation-specific state dict for persistence."""
        v = self.validator
        return {
            "start_time": v.start_time,
            "start_timestamp": v.start_timestamp,
            "step_rates": list(v.step_rates),
            "initial_balances": v.initial_balances,
            "recent_trades": {
                book_id: [t.model_dump(mode="json") for t in trades]
                for book_id, trades in v.recent_trades.items()
            },
            "recent_miner_trades": {
                uid: {
                    book_id: [[t.model_dump(mode="json"), r] for t, r in trades]
                    for book_id, trades in uid_trades.items()
                }
                for uid, uid_trades in v.recent_miner_trades.items()
            },
            "pending_notices": v.pending_notices,
            "simulation.logDir": v.simulation.logDir,
            # Persist the locked id so a process restart reloads it instead of
            # re-deriving from the (possibly rotated) logDir — which would mint a
            # new id for the same run and trigger a data-service prune.
            "simulation.simulation_id": v.simulation.simulation_id,
            # External-order UUID threading maps: resting exchange-API orders can
            # fill hours later and across restarts; losing these breaks the data
            # service's FILLED transitions (counter persists to avoid cloid reuse).
            "ext_cloid_to_uuid": dict(getattr(self, "_ext_cloid_to_uuid", {})),
            "ext_engineoid_to_uuid": dict(getattr(self, "_ext_engineoid_to_uuid", {})),
            "ext_cloid_counter": getattr(self, "_ext_cloid_counter", 0),
            # the trader's own client order id by order UUID, 'xc' on a resting order's later notices
            "ext_client_id_by_uuid": dict(getattr(self, "_client_id_by_uuid", None) or {}),
        }

    def restore_simulation_state(self, data: dict) -> None:
        """Restore simulation-specific state from disk."""
        v = self.validator
        v.start_time = data.get("start_time")
        v.start_timestamp = data.get("start_timestamp")
        v.step_rates = data.get("step_rates", [])
        v.initial_balances = data.get("initial_balances", v.initial_balances)
        if "simulation.logDir" in data and v.simulation:
            v.simulation.logDir = data["simulation.logDir"]
        # Restore the locked simulation_id (set after _load_config resets it) so
        # on_tick does not re-derive a new id from a rotated logDir on restart.
        if data.get("simulation.simulation_id") and v.simulation:
            v.simulation.simulation_id = data["simulation.simulation_id"]
            logger.info(f"Restored simulation_id: {v.simulation.simulation_id!r}")
        # External-order UUID maps (JSON round-trips stringify int keys).
        self._ext_cloid_to_uuid = {int(k): str(u) for k, u in (data.get("ext_cloid_to_uuid") or {}).items()}
        self._ext_engineoid_to_uuid = {int(k): str(u) for k, u in (data.get("ext_engineoid_to_uuid") or {}).items()}
        self._ext_cloid_counter = int(data.get("ext_cloid_counter") or 0)
        self._client_id_by_uuid = dict(data.get("ext_client_id_by_uuid") or {})
        # recent_trades and recent_miner_trades are deserialized in load_state()
        # pending_notices are deserialized in load_state()

    # ─────────────────────────────────────────────────────────────────────────
    # Deregistration handling (moved from validator)
    # ─────────────────────────────────────────────────────────────────────────

    def handle_deregistration(self, uid: int, old_coldkey: str | None = None) -> None:
        """Flag UID for reset, zero its score.

        `old_coldkey` is accepted and unused here. The validator calls every engine the same way
        (the shared call passes uid AND old_coldkey, because another engine needs the coldkey to
        retire departed-miner state), and this signature took only uid. Every
        deregistration on the simulation mechanism therefore raised
        `TypeError: handle_deregistration() takes 2 positional arguments` out of the resync, which failed
        `_sync_and_check` whole: the departed miner was never flagged for reset, its score never zeroed,
        and `self.hotkeys` never updated from the metagraph, so the same deregistration re-raised on every
        subsequent resync and the slot's new occupant inherited the old standing indefinitely.

        Simulation has no proxy wallet to retire, so the parameter is deliberately ignored rather than
        removed from the shared signature: one call site, one shape.

        Args:
            uid: The deregistered uid.
            old_coldkey: Accepted for interface parity; unused by this engine.
        """
        v = self.validator
        v.deregistered_uids.append(uid)
        v.scores[uid] = 0.0
        logger.debug(f"UID {uid} Deregistered - Scheduled for reset.")

    def apply_resets(self, pending: set) -> None:
        """Zero all scoring state for each UID in pending.

        The history/scoring zeroing lives in trade.reset_agent_histories —
        shared verbatim with the shadow scoring service (which receives a
        ("resets", uids) frame). Main-only bookkeeping stays here.
        """
        v = self.validator
        if not pending:
            return
        from taos.im.validator.trade import reset_agent_histories
        # NOTE: no frame to the scoring service — it derives the same resets
        # from the teed state (collect_reset_uids) at the same position.
        import bittensor as bt
        bt.logging.info(f"Applying agent resets: {sorted(pending)}")
        for uid in pending:
            reset_agent_histories(v, uid, self.book_ids)
            v.unnormalized_scores[uid] = 0.0
            v.initial_balances_published[uid] = False
            if uid in v.deregistered_uids:
                v.deregistered_uids.remove(uid)
            v.miner_stats[uid] = {
                'requests': 0, 'timeouts': 0, 'failures': 0,
                'rejections': 0, 'call_time': []
            }

    # ─────────────────────────────────────────────────────────────────────────
    # Seed service (moved from validator)
    # ─────────────────────────────────────────────────────────────────────────

    def _start_seed_service(self) -> None:
        """Launch the seed service subprocess."""
        v = self.validator
        logger.info("Starting seed service from: ../validator/seed.py")
        cmd = [
            sys.executable, '-u', '../validator/seed.py',
            '--seed.external.symbol.coinbase',
            v.config.simulation.seeding.external.symbol.coinbase,
            '--seed.external.symbol.binance',
            v.config.simulation.seeding.external.symbol.binance,
            '--seed.external.sampling_seconds',
            str(v.config.simulation.seeding.external.sampling_seconds),
            '--logging.level',
            'INFO' if not (v.config.logging.debug or v.config.logging.trace) else 'DEBUG',
        ]
        env = os.environ.copy()
        env['PYTHONUNBUFFERED'] = '1'
        import subprocess
        v.seed_process = subprocess.Popen(
            cmd, stdout=sys.stdout, stderr=sys.stderr, env=env
        )
        logger.info(f"Seed service PID: {v.seed_process.pid}")
        time.sleep(2.0)
        if v.seed_process.poll() is not None:
            raise RuntimeError(
                f"Seed service died with exit code {v.seed_process.returncode}"
            )
        if v.simulation.logDir:
            self._notify_seed_log_dir_change(v.simulation.logDir)

    def _notify_seed_log_dir_change(self, new_log_dir: Optional[str]) -> None:
        """Notify seed service of log directory change via file + signal."""
        v = self.validator
        try:
            log_dir_file = '/tmp/validator_log_dir.txt'
            with open(log_dir_file, 'w') as f:
                f.write(new_log_dir or '')
            if not v.seed_process:
                return
            if v.seed_process.poll() is not None:
                logger.warning(
                    f"Seed service died (exit code {v.seed_process.returncode}), "
                    "cannot notify of log dir change"
                )
                return
            import signal as _signal
            v.seed_process.send_signal(_signal.SIGUSR1)
            logger.info(f"Notified seed service of log directory change: {new_log_dir}")
        except ProcessLookupError:
            logger.warning("Seed process not found when trying to notify log dir change")
        except Exception as ex:
            logger.warning(f"Failed to notify seed service of log dir change: {ex}")
        self._notify_sltp_sim_dir(new_log_dir)

    def _notify_sltp_sim_dir(self, sim_dir: Optional[str]) -> None:
        """Delegate the sim-dir push to the optional SL/TP extension when present."""
        if self._sltp_ext is None:
            return
        self._sltp_ext.notify_sim_dir(sim_dir)

    # ─────────────────────────────────────────────────────────────────────────
    # Metadata
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def book_ids(self) -> list[int]:
        """Readable accessor for the internal field ``_book_ids``."""
        return self._book_ids

    @property
    def mode(self) -> str:
        """The engine's mechanism name: ``'simulation'``."""
        return 'simulation'

    @property
    def effective_max_uids(self) -> int:
        """Uid capacity including benchmark agents beyond the chain's registered set."""
        return getattr(self.validator, 'effective_max_uids', self.validator.subnet_info.max_uids)

    # ─────────────────────────────────────────────────────────────────────────
    # Transport helpers
    # Replace the bodies with the actual IPC calls from _listen().
    # ─────────────────────────────────────────────────────────────────────────

    def _within_grace(self) -> bool:
        """Is the engine still inside the grace period during which it publishes nothing?

        Answered from the only two facts available while it is silent.

        NOT from `validator.start_time`: that is assigned inside the state handler, so it is None for
        exactly the window this covers, and reading it made the guard unable to fire at all. Nor
        from `v.simulation.config.grace_period`: grace_period sits on `v.simulation` itself, so the
        `.config` hop yielded None and ended the guard a second time. Both were live at once --
        the 10:06 cold start logged the reattach every 60s straight through its grace.

        Grace is over the instant ANY state has arrived, whatever a clock says. Before that, the
        suppression is bounded by a COUNT rather than a clock, so it is self-limiting without a new
        dependency: a genuinely dead engine is still reattached, one grace period later than a hung
        one, which is the right way round because the reattach cannot help an engine that is merely
        warming up.
        """
        try:
            v = self.validator
            if getattr(v, "last_state", None) is not None:
                return False
            _grace_ns = getattr(getattr(v, "simulation", None), "grace_period", None)
            if not _grace_ns:
                return False
            _budget = max(1, int(float(_grace_ns) / 1e9 / max(1, _MQ_RECV_TIMEOUT_S * _MQ_REATTACH_AFTER)))
            _n = getattr(self, "_grace_suppressions", 0)
            if _n >= _budget:
                return False
            self._grace_suppressions = _n + 1
            return True
        except Exception:
            return False

    async def _recv_bytes(self) -> bytes:
        """
        Read one full state update from the simulator via Posix MQ + SHM.

        Receives the 8-byte size pointer from /taosim-req, then reads the
        msgpack payload from the /state shared-memory segment.
        """
        import posix_ipc as _posix_ipc

        loop = asyncio.get_event_loop()
        # [RECV-PROFILE] discriminates the scoring-round recv spike:
        #   mq     = sim-side: how long the simulator took to produce+signal the
        #            next state (includes sim checkpoint pauses / bandwidth slowdown)
        #   resume = validator-side: executor-thread done -> coroutine resumed on
        #            the event loop (pure GIL/event-loop starvation)
        #   poll   = SHM write-completion wait (sim write lag + poll-loop GIL churn)
        #   read   = mmap read of the payload
        _t0 = time.time()
        _mq_done = [0.0]

        def _mq_recv():
            # RE-ATTACH TO THE QUEUE WHEN THE ENGINE HAS RECREATED IT.
            #
            # The engine UNLINKS this queue when it stops (ipc/PosixMessageQueue.cpp:47) and creates a
            # fresh one on start. Our descriptor keeps the OLD queue object alive -- it still exists,
            # nothing will ever write to it again -- so an unbounded receive() here blocks forever and
            # the validator sits healthy-looking and deaf: it goes on reporting the simulator online
            # while issuing no query rounds at all, and only a validator restart clears it.
            #
            # Restarting the ENGINE cannot fix this and makes it worse: it unlinks and recreates the
            # queue again, so the stranded descriptor misses the new one too. The peer that must
            # reconnect is this one. Re-opening by name attaches to whatever queue currently owns it,
            # which is exactly the re-pairing that a validator restart was achieving by brute force.
            #
            # Bounded by consecutive silence rather than a single timeout, because a quiet interval is
            # normal between sim steps and re-opening on every lull would be churn. Re-open is
            # idempotent: O_CREAT on an existing name just opens it.
            import posix_ipc as _pi
            _misses = 0
            while True:
                try:
                    _r = self._req_socket.receive(timeout=_MQ_RECV_TIMEOUT_S)
                    _mq_done[0] = time.time()
                    return _r
                except _pi.BusyError:
                    _misses += 1
                    if _misses < _MQ_REATTACH_AFTER:
                        continue
                    _misses = 0
                    # SILENCE DURING GRACE IS EXPECTED, NOT A STALL.
                    #
                    # The engine publishes nothing at all until its grace period ends -- the publish
                    # is gated on warmingUp() -- so a freshly started simulation is deliberately
                    # quiet for gracePeriod. Reattaching there recreates the queue every minute for
                    # a condition that is working as designed, and reports it as a warning, which
                    # trains the reader to ignore the one message that would matter if the engine
                    # really had gone away.
                    #
                    # Wall clock against the sim's grace, which is close enough: the engine runs near
                    # real time, and being generous only delays a warning that has nothing to report.
                    if self._within_grace():
                        logger.debug(
                            "No state on /taosim-req, but the simulation is still inside its grace "
                            "period; not reattaching"
                        )
                        continue
                    try:
                        self._req_socket.close()
                    except Exception:
                        pass
                    try:
                        self._req_socket = _pi.MessageQueue(
                            _ipc_name("taosim-req"),
                            flags=_pi.O_CREAT,
                            max_messages=1,
                            max_message_size=8,
                        )
                        logger.warning(
                            "No state for %ss on /taosim-req: re-opened the queue in case the engine "
                            "restarted and unlinked the one we held",
                            _MQ_RECV_TIMEOUT_S * _MQ_REATTACH_AFTER,
                        )
                    except Exception as _reattach_ex:
                        logger.error("Could not re-open /taosim-req: %r", _reattach_ex)
                        raise

        msg, _ = await loop.run_in_executor(None, _mq_recv)
        _t_resume = time.time()
        byte_size = int.from_bytes(msg, byteorder="little")
        shm_req = _posix_ipc.SharedMemory(_ipc_name("state"))
        packed_data = None
        try:
            # Wait for the SHM /state write to be ready, then read it. The
            # simulator can signal via MQ slightly before the write lands, so a
            # brief poll is normal. Two ready conditions, whichever comes first:
            #   1. size reaches the announced byte_size (normal case), or
            #   2. size STABILIZES > 0 below the announced size — a stale/oversized
            #      MQ frame announced MORE than was actually written (the SHM was
            #      truncated smaller for the current, smaller state).
            # Condition 2 is essential: without it, polling `fstat >= announced`
            # can never succeed on a stale frame, and the old
            # `max(15, byte_size/100_000)` timeout (~80s for an 8 MB payload)
            # stalled the whole sim<->validator handshake ~80s before falling back
            # to the actual size. A partial write (size right, bytes not yet fully
            # copied) is caught downstream by the msgpack unpack-retry loop.
            import os as _os
            _deadline = time.monotonic() + 15.0
            _last = -1
            _stable_since = None
            _ready = None
            while time.monotonic() < _deadline:
                _sz = _os.fstat(shm_req.fd).st_size
                if _sz >= byte_size:
                    _ready = byte_size
                    break
                if _sz == _last and _sz > 0:
                    if _stable_since is None:
                        _stable_since = time.monotonic()
                    elif time.monotonic() - _stable_since >= 0.25:
                        logger.warning(
                            f"SHM /state size mismatch: announced {byte_size} B, "
                            f"actual {_sz} B — reading actual (stale MQ frame?)"
                        )
                        _ready = _sz
                        break
                else:
                    _last = _sz
                    _stable_since = None
                time.sleep(0.002)
            if _ready is None:
                _actual = _os.fstat(shm_req.fd).st_size
                if _actual <= 0:
                    raise RuntimeError(
                        f"SHM /state not ready after 15s: announced {byte_size} B, got {_actual} B"
                    )
                logger.warning(
                    f"SHM /state not ready after 15s; reading actual {_actual} B "
                    f"(announced {byte_size} B)"
                )
                _ready = _actual
            byte_size = _ready
            _t_poll = time.time()
            packed_data = _read_segment(shm_req.fd, byte_size)
            if len(packed_data) < byte_size:
                logger.warning(f"SHM /state shrank during the read: {len(packed_data)} of {byte_size} B; retried at unpack")
            import bittensor as bt
            bt.logging.info(
                f"[RECV-PROFILE] mq={_mq_done[0] - _t0:.3f}s "
                f"resume={_t_resume - _mq_done[0]:.3f}s "
                f"poll={_t_poll - _t_resume:.3f}s "
                f"read={time.time() - _t_poll:.3f}s"
            )
        finally:
            shm_req.close_fd()
        return packed_data

    async def _recv_bytes_shm_only(self, prev_bytes: bytes) -> bytes:
        """Re-read the current SHM /state payload without consuming a new MQ message.
        Used to retry after a partial-write race on the first read."""
        import posix_ipc as _posix_ipc
        import os as _os
        byte_size = len(prev_bytes)
        loop = asyncio.get_event_loop()
        def _read():
            shm = _posix_ipc.SharedMemory(_ipc_name("state"))
            try:
                # Flat cap: the old byte_size/100_000 was ~80s for an 8 MB
                # payload. The loop breaks immediately when the SHM already holds
                # >= byte_size (the common retry case), and reads the actual size
                # otherwise, so a short ceiling is safe.
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if _os.fstat(shm.fd).st_size >= byte_size:
                        break
                    time.sleep(0.002)
                # Use actual SHM size if it stabilised at a different value
                # (common on sim restart when new state is a different size).
                actual = _os.fstat(shm.fd).st_size
                read_size = actual if actual > 0 and actual != byte_size else byte_size
                if read_size != byte_size:
                    logger.warning(
                        "SHM /state retry: announced %d B, actual %d B — reading actual",
                        byte_size, read_size,
                    )
                return _read_segment(shm.fd, read_size)
            finally:
                shm.close_fd()
        return await loop.run_in_executor(None, _read)

    def _engine_handshake(self) -> "engine_handshake.Handshake":
        handshake = getattr(self, "_handshake", None)
        if handshake is None:
            handshake = self._handshake = engine_handshake.Handshake()
        return handshake

    async def _next_state_bytes(self) -> bytes:
        """The next state to answer. A state the engine sent again after its answer was written is answered at
        once by re-sending that answer's frame, and read past, so it is not queried, accounted or answered twice. One
        sent again before its answer was written (the answer failed, or was never made) is handed on again, so a failed
        answer cannot stall the run on the engine's resends."""
        handshake = self._engine_handshake()
        while True:
            raw_bytes = await self._recv_bytes()
            nonce, _ = engine_handshake.split(raw_bytes)
            verdict = handshake.classify(nonce)
            if verdict in ("new", "retry"):
                if verdict == "retry":
                    import bittensor as bt
                    handshake.retried += 1
                    bt.logging.warning(
                        f"[HANDSHAKE] state epoch={nonce[0]} seq={nonce[1]} sent again before its answer was written: "
                        f"answered afresh ({handshake.retried} so far)"
                    )
                handshake.begin(nonce)
                return raw_bytes
            import bittensor as bt
            if verdict == "repeat":
                sent = self._resend_answer(handshake.answer_size)
                handshake.reanswered += 1
                bt.logging.warning(
                    f"[HANDSHAKE] state epoch={nonce[0]} seq={nonce[1]} sent again: "
                    f"{'answered again' if sent else 'not answered again (the response queue stayed full)'} "
                    f"from the answer already written ({handshake.reanswered} so far)"
                )

    def _resend_answer(self, size: int) -> bool:
        """Signal the answer already in /responses again. Bounded at a second: the queue holds one frame, and a
        frame the engine has not read means it already has an answer."""
        import posix_ipc as _posix_ipc

        mq_res = _posix_ipc.MessageQueue(
            _ipc_name("taosim-res"), flags=_posix_ipc.O_CREAT, max_messages=1, max_message_size=8
        )
        try:
            mq_res.send(int(size).to_bytes(8, byteorder="little"), timeout=1.0)
            return True
        except _posix_ipc.BusyError:
            return False
        finally:
            mq_res.close()

    def _send_bytes(self, data: bytes) -> None:
        """
        Write the response to /responses SHM and signal via ephemeral /taosim-res MQ.
        """
        import posix_ipc as _posix_ipc
        import mmap as _mmap

        byte_size = len(data)
        mq_res = _posix_ipc.MessageQueue(
            _ipc_name("taosim-res"), flags=_posix_ipc.O_CREAT, max_messages=1, max_message_size=8
        )
        shm_res = _posix_ipc.SharedMemory(_ipc_name("responses"), flags=_posix_ipc.O_CREAT, size=byte_size)
        with _mmap.mmap(shm_res.fd, byte_size, _mmap.MAP_SHARED, _mmap.PROT_WRITE | _mmap.PROT_READ) as mm:
            shm_res.close_fd()
            mm.write(data)
        mq_res.send(byte_size.to_bytes(8, byteorder="little"))
        mq_res.close()

    def ask_full_accounts(self) -> None:
        """The engine counts any answer as delivered and stops listing what that state carried, so a state the listener
        answered without reading would leave the kept copy short of its changes for good: the next answer asks for
        every account in full. Nothing to ask of an engine that sends every account."""
        if self.dirty_accounts_only:
            self._ask_full_accounts = True

    def _complete_accounts(self, raw_dict: dict) -> bool:
        """Fill in the account entries an engine under dirtyAccountsOnly left out, from the last full copy of each
        (kept_accounts). False when some could not be filled, as for a validator that has just started: the state is
        then skipped (answered with no instructions, like any state the listener does not handle) and the answer asks
        the engine for every account in full, so the next state is complete."""
        chain = getattr(getattr(self, "validator", None), "_accounts_chain", None)
        if chain is not None:
            chain.note_state(raw_dict.get("accounts"), bool(raw_dict.get("dirtyAccountsOnly")),
                             raw_dict.get("bookFees"))
        if not raw_dict.get("dirtyAccountsOnly"):
            return True
        self.dirty_accounts_only = True
        if getattr(self, "_kept_accounts", None) is None:
            self._kept_accounts = {}
        missing = fill_accounts(self._kept_accounts, raw_dict.get("accounts") or {}, raw_dict.get("books"),
                                raw_dict.get("bookFees"))
        if missing:
            self._ask_full_accounts = True
            import bittensor as bt
            bt.logging.warning(
                f"[ACCOUNTS] {missing} account entries left out with no full copy yet: state skipped, "
                f"every account asked for in full")
            return False
        return True

    def _parse_state(self, raw_dict: dict) -> Any:
        """
        Parse deserialised dict → MarketSimulationStateUpdate.
        Verbatim from existing _listen():
            from taosim.protocol import MarketSimulationStateUpdate
            return MarketSimulationStateUpdate.parse_dict(raw_dict)
        """
        return MarketSimulationStateUpdate.parse_dict(raw_dict)

    # ─────────────────────────────────────────────────────────────────────────
    # SL/TP live trigger endpoints (called by validator HTTP server)
    # ─────────────────────────────────────────────────────────────────────────

    async def sltp_records(self, request) -> list:
        """Delegate the records POST to the optional SL/TP extension when present."""
        if self._sltp_ext is None:
            return []
        return await self._sltp_ext.handle_records(request)

    async def sltp_levels(self) -> dict:
        """Returns the latest trigger snapshot — populated by the optional extension."""
        return self._live_triggers
