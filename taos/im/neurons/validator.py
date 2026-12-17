# SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
# The MIT License (MIT)

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

if __name__ != "__mp_main__":
    import logging
    import os
    # Must precede `import bittensor` below: bittensor 10.3.2 builds its logging
    # singleton at import time and returns an empty config (disabling logging)
    # unless BT_NO_PARSE_CLI_ARGS is "false" in the env at that point. The run
    # scripts also export this, but set it here so a direct `python validator.py`
    # launch is equally safe. No-op on bittensor <10.3.2.
    os.environ.setdefault("BT_NO_PARSE_CLI_ARGS", "false")
    import json
    import signal
    import sys
    import platform
    import time
    from datetime import datetime
    import argparse
    import torch
    import traceback
    import msgspec
    import asyncio
    from types import SimpleNamespace
    import posix_ipc
    import mmap
    import msgpack
    import atexit
    import subprocess
    import struct
    import select
    import copy
    from typing import TYPE_CHECKING, Any
    from ypyjson import YpyObject

    if TYPE_CHECKING:
        from taos.im.protocol.models import MarketSimulationConfig

    import bittensor as bt


    from GenTRX.src.bt_log import gtx_log

    import uvicorn
    from fastapi import APIRouter
    from fastapi import Request
    import threading
    from threading import Thread, Lock, Event
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    from git import Repo
    from pathlib import Path

    from taos.common.neurons.validator import BaseValidatorNeuron
    from taos.im.utils import duration_from_timestamp
    from taos.im.utils.affinity import get_core_allocation

    from taos.im.config import add_im_validator_args, debeta_dial
    from taos.im.protocol.simulator import PackedOrders, response_batch, with_capped, with_external, with_late
    from taos.im.protocol import MarketSimulationStateUpdate, FinanceEventNotification
    from taos.im.protocol.events import SimulationStartEvent
    from taos.im.validator.trade import history_clock_health as _history_clock_health
    from taos.im.validator.trade import note_service_clock as _note_service_clock
    from taos.im.validator.engines import NormalizedState, NormalizedTradeEvent, SimulationEngine, RepeatedState
    from taos.im.validator import fundamental_seed
    from taos.im.validator import queued_orders
    from taos.im.validator import price_band
    from taos.im.validator import exchange_phases

    # Optional exchange-mode component; not part of this tree. Import is guarded, so a validator without
    # it starts normally and simply does not surface those notices.
    try:
        from taos.im.validator import exchange_notices as _exchange_notices
    except ImportError:
        _exchange_notices = None

    def warn_exchange_notices_missing(holder) -> bool:
        """One loud line, once per process, when EXCHANGE mode runs without the notice-delivery companion.

        A checkout without the companion degrades to a no-op by design (the public release keeps
        mechanism private), but not silently: an exchange validator on such a tree delivers placement
        acks while surfacing no fills or refusals, which reads as a miner-side bug. The message names
        the consequence, never the mechanism."""
        if getattr(holder, '_warned_exchange_notices_missing', False):
            return False
        holder._warned_exchange_notices_missing = True
        bt.logging.warning(
            "The exchange-notice companion module is NOT present in this checkout: fills, refusal and "
            "cancellation results will NOT be surfaced to exchange miners, while placement acks still "
            "flow, so miners see orders accepted but never their fills. A public tree degrades this "
            "way by design; an operated exchange validator must run from a tree that carries the "
            "companion."
        )
        return True

    # WHAT THE NOTICE CHANNEL CONSUMES RATHER THAN FORWARDS.
    #
    # The engine announces a simulation's start and end twice, to two different consumers: the
    # lifecycle HTTP post this handler receives, which exists so the VALIDATOR can run its own
    # on_start / on_end, and the proxy's notice queue, which rides the state update out to every
    # AGENT. Forwarding the HTTP copy to miners as well would deliver the same event twice -- once
    # through FinanceAgentBase.update, once through FinanceAgentBase.process -- so each agent's
    # onEnd would fire twice per simulation.
    #
    # The engine delivers both lifecycle events on the state-update route, so re-broadcasting the
    # HTTP copy would be redundant as well as duplicative.
    #
    # The channel itself stays live: an unrecognised type still falls through and is forwarded, so
    # whatever we choose to send over it next needs no change here.
    #
    # EVENT_SIMULATION_FAILED is the validator's alone: a multi-asset run that stopped on a failed
    # realization says so before it exits, so the operator is paged. No agent has a use for it.
    SIMULATION_FAILED_NOTICE = "EVENT_SIMULATION_FAILED"

    _NOTICES_CONSUMED_NOT_FORWARDED = frozenset({
        "EVENT_SIMULATION_START",
        "EVENT_SIMULATION_END",
        SIMULATION_FAILED_NOTICE,
    })

    def _notice_is_forwarded_to_miners(message_type: str) -> bool:
        """Whether a notice this validator received should also be pushed to miners."""
        return message_type not in _NOTICES_CONSUMED_NOT_FORWARDED

    def _simulator_restart_is_held(failed_at: float | None, last_state_time: float | None) -> bool:
        """Whether the simulator monitor must leave a stopped engine alone.

        After a failure notice the engine is stopped on purpose, and resuming it would only replay the
        failure: the operator relaunches it once the cause is fixed. A state received after the notice
        is that relaunch, and the monitor watches the engine again.
        """
        if failed_at is None:
            return False
        return last_state_time is None or last_state_time <= failed_at

    def _simulation_failure_page(message: dict) -> tuple[str, dict]:
        """The page text and details for an engine's failure notice; a field it lacks reads as unknown."""
        payload = message.get("payload") or {}
        details = {
            "realization": payload.get("realization"),
            "background": payload.get("background"),
            "time": payload.get("time", message.get("timestamp")),
            "error": payload.get("error"),
        }
        text = (
            f"SIMULATION FAILED: realization {details['realization']} (background {details['background']}) "
            f"failed at simulation time {details['time']}: {details['error']}. The engine has stopped the run "
            f"and is not restarted; relaunch it from the kept checkpoint once the cause is fixed."
        )
        return text, details

    def _json_bytes_as_hex(value):
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value).hex()
        raise TypeError(f"{type(value).__name__} is not JSON serializable")

    def _dump_responses(path: str, last_response: dict | None) -> None:
        """Write the last batch sent for the engine's error report: packed orders written out, so the indices match
        the engine's, and bytes (the step seed's randomness) as hex."""
        dumped = dict(last_response or {}, responses=[
            item for r in (last_response or {}).get("responses", ())
            for item in (r.unpack() if isinstance(r, PackedOrders) else [r])])
        with open(path, "w") as f:
            json.dump(dumped, f, indent=4, default=_json_bytes_as_hex)

    def _settled_ingest_books(settled_books: dict, fill_events: dict) -> dict:
        """The books an exchange ingest push publishes: the books receive() reconciled with the chain, with this
        block's settled fills appended to each book's events. The engine's post-match prediction is never
        published, so a trade the chain declines never shows on a public surface."""
        books = dict(settled_books)
        for nid, events in fill_events.items():
            book = dict(books.get(nid) or {"b": [], "a": []})
            book["e"] = list(book.get("e") or []) + list(events)
            books[nid] = book
        return books

    def _settled_fill_roles(fill: dict, trade_events_by_id: dict) -> tuple:
        """(taker, maker, stated) for one settled exchange fill: a matching trade event's roles when one exists, else
        the executed fill's own (reconcile.resolve_trade_roles, as the miner's notice reads them). stated is False for
        a fill record from before the roles were carried, and each reader keeps its old reading for it."""
        tid = fill.get('trade_id')
        te = trade_events_by_id.get(str(tid)) if tid is not None else None
        if te is not None:
            return getattr(te, 'taker_uid', None), getattr(te, 'maker_uid', None), True
        if 'taker_uid' in fill or 'maker_uid' in fill:
            return fill.get('taker_uid'), fill.get('maker_uid'), True
        return None, None, False

    def _settled_fill_side(fill: dict, taker, maker, stated: bool) -> int:
        """The taker's direction, as every reader of a trade's side takes it. The fill's direction is the settling
        agent's own, so a maker's is the opposite."""
        direction = int(fill.get('direction', 0) or 0)
        agent = fill.get('agent_id')
        return 1 - direction if stated and maker == agent and taker != agent else direction

    def _settled_fill_event(fill: dict, trade_events_by_id: dict, ts_ns: int) -> dict:
        """The book's 't' event for one settled exchange fill (GenTRX inputs, the ingest books, the recent-trades
        panel). A fill record without roles keeps the settling agent as the maker, on its own side."""
        taker, maker, stated = _settled_fill_roles(fill, trade_events_by_id)
        if not stated:
            taker, maker = None, fill.get('agent_id')
        return {
            'y': 't',
            'nid': int(fill.get('netuid')),
            'i': fill.get('trade_id'),
            'p': float(fill.get('price', 0.0) or 0.0),
            'q': float(fill.get('alpha_volume', 0.0) or 0.0),
            's': _settled_fill_side(fill, taker, maker, stated),
            'Ta': taker,
            'Ma': maker,
            't': ts_ns,
        }

    def _settled_fill_notice(fill: dict, trade_events_by_id: dict) -> tuple:
        """The settled fill's ET notice, which scoring reads from state.notices, and the uids it goes to. It names the
        roles the fill states, so a resting order the pool filled is booked as the maker's fill; a fill record
        without roles keeps the settling agent as the taker, as it was read before."""
        taker, maker, stated = _settled_fill_roles(fill, trade_events_by_id)
        if not stated:
            taker, maker = fill.get('agent_id'), None
        # Built by the canonical serializer, which is the only producer of an ET notice.
        # Consumers reach these keys by subscript, so a key absent from a notice is a
        # KeyError that costs a uid its whole volume, PnL and roundtrip for the block.
        notice = NormalizedTradeEvent(
            book_id=int(fill.get('netuid')),
            quantity=float(fill.get('alpha_volume', 0.0) or 0.0),
            price=float(fill.get('price', 0.0) or 0.0),
            side=_settled_fill_side(fill, taker, maker, stated),
            maker_uid=maker,
            taker_uid=taker,
            maker_fee=float(fill.get('maker_fee', 0.0) or 0.0),
            taker_fee=float(fill.get('taker_fee', 0.0) or 0.0),
            # The on-chain tao that moved; stated when the fill carries it, else left unknown rather than
            # fabricated as 0.
            quote_settled=float(fill['tao_volume']) if fill.get('tao_volume') is not None else None,
            trade_id=fill.get('trade_id'),
            taker_order_id=int(fill.get('taker_order_id', 0) or 0),
            maker_order_id=int(fill.get('maker_order_id', 0) or 0),
        ).to_notice_dict()
        return notice, {u for u in (taker, maker) if u is not None}

    async def _push_fill_notifications(trade_events: list, url: str) -> None:
        """Fire-and-forget: push fill notifications directly to the data service
        immediately after on-chain execution, bypassing the heavy ingest pipeline."""
        if not url or not trade_events:
            return
        _secret = os.environ.get("INGEST_SECRET", "")
        _headers = {"Content-Type": "application/json"}
        if _secret:
            _headers["x-ingest-secret"] = _secret

        async def _post_with_retry(client, endpoint: str, body: bytes, label: str) -> bool:
            """POST with up to 3 attempts on ConnectError (service restart window)."""
            _delays = [1.0, 3.0]
            for _attempt in range(3):
                try:
                    _resp = await client.post(endpoint, content=body, headers=_headers)
                    if _resp.status_code == 200:
                        bt.logging.info(f"_push_fill_notifications: {label}")
                    else:
                        bt.logging.warning(f"_push_fill_notifications: {label} HTTP {_resp.status_code}: {_resp.text[:120]}")
                    return True
                except httpx.ConnectError as _exc:
                    if _attempt < len(_delays):
                        bt.logging.warning(f"_push_fill_notifications: {label} ConnectError (attempt {_attempt+1}/3), retrying in {_delays[_attempt]}s: {_exc!r}")
                        await asyncio.sleep(_delays[_attempt])
                    else:
                        bt.logging.warning(f"_push_fill_notifications: {label} failed after 3 attempts: {_exc!r}")
                        return False
                except Exception as _exc:
                    bt.logging.warning(f"_push_fill_notifications: {label} failed: {_exc!r}")
                    return False
            return False

        try:
            import json as _json
            async with httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, write=5.0, read=5.0, pool=5.0)) as client:
                for _te in trade_events:
                    _taker_uid = getattr(_te, 'taker_uid', None)
                    _maker_uid = getattr(_te, 'maker_uid', None)
                    _nid      = getattr(_te, 'book_id', 0)
                    _p        = getattr(_te, 'price', 0.0)
                    _q        = getattr(_te, 'quantity', 0.0)
                    _side     = getattr(_te, 'side', 0)
                    _ts           = getattr(_te, 'timestamp', int(time.time() * 1e9))
                    _order_id     = getattr(_te, 'order_id', None)
                    _close_reason = getattr(_te, 'close_reason', None)
                    _linked_oid   = getattr(_te, 'linked_order_id', None)

                    # Push for taker
                    if _taker_uid is not None and _taker_uid != 0:
                        _notif = {
                            "type":         "fill",
                            "uid":          _taker_uid,
                            "netuid":       _nid,
                            "price":        _p,
                            "alpha_volume": _q,
                            "qty":          _q,
                            "direction":    _side,
                            "side":         "buy" if _side == 0 else "sell",
                            "role":         "taker",
                            "taker_uid":    _taker_uid,
                            "maker_uid":    _maker_uid,
                            "timestamp":    _ts,
                            "order_id":     _order_id,
                        }
                        if _close_reason is not None:
                            _notif["close_reason"]    = _close_reason
                        if _linked_oid is not None:
                            _notif["linked_order_id"] = _linked_oid
                        await _post_with_retry(
                            client,
                            f"{url}/api/v1/agents/{_taker_uid}/notify",
                            _json.dumps(_notif).encode('utf-8'),
                            f"taker uid={_taker_uid} netuid={_nid} side={_side} qty={_q:.4f} price={_p:.6f}",
                        )

                    # Push for maker when it's a distinct counterparty (not same as taker)
                    if _maker_uid is not None and _maker_uid != 0 and _maker_uid != _taker_uid:
                        _maker_side = 1 - _side  # maker is opposite of taker
                        _maker_notif = {
                            "type":         "fill",
                            "uid":          _maker_uid,
                            "netuid":       _nid,
                            "price":        _p,
                            "alpha_volume": _q,
                            "qty":          _q,
                            "direction":    _maker_side,
                            "side":         "buy" if _maker_side == 0 else "sell",
                            "role":         "maker",
                            "taker_uid":    _taker_uid,
                            "maker_uid":    _maker_uid,
                            "timestamp":    _ts,
                            "order_id":     _order_id,
                        }
                        if _close_reason is not None:
                            _maker_notif["close_reason"]    = _close_reason
                        if _linked_oid is not None:
                            _maker_notif["linked_order_id"] = _linked_oid
                        await _post_with_retry(
                            client,
                            f"{url}/api/v1/agents/{_maker_uid}/notify",
                            _json.dumps(_maker_notif).encode('utf-8'),
                            f"maker uid={_maker_uid} netuid={_nid} side={_maker_side} qty={_q:.4f} price={_p:.6f}",
                        )
        except Exception as _exc:
            bt.logging.warning(f"_push_fill_notifications: setup failed: {_exc!r}")

    async def _push_mvtrx(payload: dict, url: str, headers: dict | None = None):
        """Delegate to the optional data-service push module when present; the service's answer, or None."""
        try:
            from taos.im.validator.mvtrx_push import push as _push
        except ImportError:
            return None
        return await _push(payload, url, headers=headers)

    # A DETACHED PUSH THAT NOTHING HOLDS CAN BE COLLECTED BEFORE IT SENDS.
    #
    # asyncio.create_task returns the only strong reference to the task; the running loop keeps a weak
    # one. Discard the return value and an UNFINISHED task becomes eligible for garbage collection, at
    # which point the push never happens -- no exception, no log line, nothing to find afterwards. So
    # each task is held in a set until it is done (add_done_callback(set.discard)).
    #
    # The state pushes are the worst case for it. _build_sim_push_payload spends seconds in an executor
    # before anything is sent, so on every tick the task sits alive, unreferenced and collectable for
    # seconds rather than microseconds.
    #
    # A lost push shows in the data service: agent_fills holds the fill (written per notice, down a
    # different path) while trades never receives the block, so the fill reads as floating free of the
    # trade record. The signature is a loss rate that is roughly uniform across books irrespective of
    # their activity, which is what whole pushes disappearing looks like; a per-book cause would not be
    # uniform, and the ingest POSTs that DO arrive all return 200.
    _PUSH_TASKS: set = set()
    # NAMED, SO SHUTDOWN CAN TELL A BLOCK IN FLIGHT FROM A LOOP THAT SHOULD BE CANCELLED.
    # cleanup_event_loop cancels every pending task, which is correct for the query, reporting and
    # metagraph loops and wrong for a POST that is already built: nothing will send that block again.
    # A name travels with the task and needs no import, so cleanup.py stays free of a cycle back here.
    PUSH_TASK_NAME = "mvtrx-push"

    def _spawn_push(coro):
        """Schedule a detached push and hold a strong reference to it until it finishes."""
        _t = asyncio.ensure_future(coro)
        try:
            _t.set_name(PUSH_TASK_NAME)
        except AttributeError:
            pass
        _PUSH_TASKS.add(_t)
        # Discard on completion so the set cannot grow without bound, and retrieve the exception so a
        # failed push is not reported later as "Task exception was never retrieved".
        _t.add_done_callback(_PUSH_TASKS.discard)
        _t.add_done_callback(lambda f: f.cancelled() or f.exception())
        return _t

    class Validator(BaseValidatorNeuron):
        """
        Intelligent market simulation validator implementation.

        The validator is run as a FastAPI client in order to receive messages from the simulator engine for processing and forwarding to miners.
        Metagraph maintenance, weight setting, state persistence and other general bittensor routines are executed in a separate thread.
        The validator also handles publishing of metrics via Prometheus for visualization and analysis, as well as retrieval and recording of seed data for simulation price process generation.
        """

        # Instance state populated at init/load and by the delegated engine,
        # persistence, and trade modules (which operate on `self: Validator`).
        # Annotation-only declarations — no runtime effect; they document the
        # validator's state surface so static analysis resolves these attributes.
        simulation: "MarketSimulationConfig"
        roundtrip_volumes: dict
        roundtrip_volume_sums: dict
        volume_sums: dict
        maker_volume_sums: dict
        taker_volume_sums: dict
        self_volume_sums: dict
        fee_sums: dict
        inventory_history: dict
        realized_pnl_history: dict
        open_positions: dict
        pending_notices: dict
        kappa_cache: dict
        _gentrx_ema: dict
        seed_process: Any
        sltp_enabled: bool
        xml_config: str
        simulation_state_file: str
        validator_state_file: str
        simulator_config_file: str

        @classmethod
        def add_args(cls, parser: argparse.ArgumentParser) -> None:
            """
            Registers Intelligent-Markets-specific CLI configuration parameters.

            Args:
                parser (argparse.ArgumentParser): The main argument parser to extend.

            Returns:
                None
            """
            add_im_validator_args(cls, parser)

        def _setup_signal_handlers(self):
            """
            Registers OS signal handlers for graceful shutdown.

            Behavior:
                - Captures SIGINT, SIGTERM, and SIGHUP (if available).
                - Logs the received signal.
                - Triggers full validator cleanup.
                - Exits the process cleanly.

            Returns:
                None
            """
            def signal_handler(signum, frame):
                signal_name = signal.Signals(signum).name
                if getattr(self, '_cleanup_done', False) and not getattr(self, '_cleanup_finished', False) \
                        and saves_on_stop(self):
                    # Exiting here would end the stop save half written; the kill timeout still bounds the stop.
                    bt.logging.warning(f"Received {signal_name} while shutting down; letting the state save finish")
                    return
                bt.logging.info(f"Received {signal_name}, initiating graceful shutdown...")
                self.cleanup()
                sys.exit(0)
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, signal_handler)
            if hasattr(signal, 'SIGHUP'):
                signal.signal(signal.SIGHUP, signal_handler)

        def _reap_orphaned_services(self):
            """Kill service subprocesses orphaned by a previous validator instance.

            pm2's kill timeout (~1.6s default) SIGKILLs the validator long before
            its graceful cleanup reaches the child services, so query/report/seed
            processes survive with PPID=1 — and the orphaned query service poaches
            the PERSISTENT posix MQs, producing the recurring 'Query service
            notification timeout' failure. PPID==1 + our service script in the
            cmdline is provably orphaned (a live validator's children carry its
            pid as PPID), so the kill is safe even with multiple validators on
            one box. Runs once at boot, before any IPC is opened.
            """
            import psutil
            _patterns = (
                'validator/query.py', 'validator/report.py', 'validator/seed.py',
            )
            reaped = 0
            for proc in psutil.process_iter(['pid', 'ppid', 'cmdline']):
                try:
                    if proc.info['ppid'] != 1:
                        continue
                    cmd = ' '.join(proc.info.get('cmdline') or [])
                    if any(p in cmd for p in _patterns):
                        bt.logging.warning(
                            f"Reaping orphaned service (pid {proc.info['pid']}): {cmd[:120]}"
                        )
                        proc.kill()
                        reaped += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            if reaped:
                bt.logging.warning(f"Reaped {reaped} orphaned service process(es) from a previous instance")

        def _start_query_service(self):
            """
            Launches the validator's query service and initializes POSIX IPC resources.

            Responsibilities:
                - Spawns the query subprocess with correct wallet and network parameters.
                - Waits for creation of shared memory blocks and message queues.
                - Initializes memory maps for request/response communication.
                - Verifies that the query service is alive during startup.
                - Raises a RuntimeError if IPC initialization fails or service dies.

            Returns:
                None

            Raises:
                RuntimeError: If IPC endpoints are not ready within timeout
                            or if the subprocess exits unexpectedly.
            """
            import fcntl as _fcntl

            bt.logging.info("Starting query service from: ../validator/query.py")

            # Reap any existing query subprocess before spawning a new one.
            # Without this, every restart orphans the old process (reparented to
            # init); it keeps reading the shared named IPC queue, stealing
            # query/deliver messages and notifying its now-stale pipe fd — which
            # the live validator reads back as b'' / notification timeouts.
            _old_q = getattr(self, 'query_process', None)
            if _old_q is not None and _old_q.poll() is None:
                bt.logging.warning(f"Reaping existing query service (pid {_old_q.pid}) before restart")
                try:
                    _old_q.terminate()
                    try:
                        _old_q.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        _old_q.kill()
                        _old_q.wait(timeout=2.0)
                except Exception as _e:
                    bt.logging.warning(f"Failed to reap old query service: {_e}")

            # Recreate the notify pipe on every call (required on restarts because the
            # write end was closed after the previous start, and a fresh subprocess needs
            # a live write fd to pass via pass_fds).
            try:
                os.close(self.query_notify_read)
            except OSError:
                pass
            try:
                os.close(self.query_notify_write)
            except OSError:
                pass
            self.query_notify_read, self.query_notify_write = os.pipe()
            flags = _fcntl.fcntl(self.query_notify_read, _fcntl.F_GETFL)
            _fcntl.fcntl(self.query_notify_read, _fcntl.F_SETFL, flags | os.O_NONBLOCK)
            bt.logging.info(f"Notification pipe: read_fd={self.query_notify_read}, write_fd={self.query_notify_write}")

            core_allocation = get_core_allocation(
                sltp_cores_count=int(os.environ.get("SLTP_CORES_COUNT", "0")),
                grad_server_cores=int(os.environ.get("GRAD_CORES_COUNT", "0")),
                sim_cores_count=self._read_block_count(),
                os_headroom=int(os.environ.get("OS_HEADROOM_CORES", "4")),
            )
            _engine = getattr(self.config, 'engine', 'simulation')
            self._query_ipc_prefix = 'exchange' if _engine == 'exchange' else 'validator'
            cmd = [
                sys.executable,
                '-u',
                '../validator/query.py',
                '--logging.trace' if self.config.logging.trace else '--logging.debug' if self.config.logging.debug else '--logging.info',
                '--wallet.path', self.config.wallet.path,
                '--wallet.name', self.config.wallet.name,
                '--wallet.hotkey', self.config.wallet.hotkey,
                '--subtensor.network', self.config.subtensor.network,
                '--netuid', str(self.config.netuid),
                '--neuron.timeout', str(self.config.neuron.timeout),
                '--neuron.global_query_timeout', str(self.config.neuron.global_query_timeout),
                '--compression.level', str(self.config.compression.level),
                '--compression.engine', self.config.compression.engine,
                '--compression.parallel_workers', str(self.config.compression.parallel_workers),
                '--cpu-cores', ','.join(map(str, core_allocation['query'])),
                '--notify-fd', str(self.query_notify_write),
                '--ipc-prefix', self._query_ipc_prefix,
            ]
            # The query process holds the dendrite, so 0.6.5's kept connections only take effect if the switch reaches
            # it: unpassed, the child reads it unset and opens fresh connections every round.
            if getattr(self.config.neuron, 'reuse_connections', False):
                cmd.append('--neuron.reuse_connections')
            if getattr(self.config.neuron, 'query_prebuilt', False):
                cmd.append('--neuron.query_prebuilt')
            if getattr(self.config.neuron, 'query_binary', False):
                cmd.append('--neuron.query_binary')
            # The query process holds the calls kept open past the window, so the late-answer queue's two switches
            # reach it from here; with the window off neither is passed.
            if float(getattr(self.config.neuron, 'query_window', 0.0) or 0.0) > 0:
                cmd += ['--neuron.query_window', str(self.config.neuron.query_window),
                        '--neuron.query_hard_cap', str(self.config.neuron.query_hard_cap)]
            env = os.environ.copy()
            env['PYTHONUNBUFFERED'] = '1'

            self.query_process = subprocess.Popen(
                cmd,
                stderr=sys.stderr,
                env=env,
                pass_fds=(self.query_notify_write,)
            )
            bt.logging.info(f"Query service PID: {self.query_process.pid}")
            os.close(self.query_notify_write)
            self.query_notify_write = -1  # mark as closed

            queue_name = f"/{self._query_ipc_prefix}_query_{self.config.wallet.hotkey}"
            from taos.im.validator import offmain_build
            self._offmain_status = offmain_build.status_path(queue_name)
            self._offmain_sent = None

            # Wait for the ready signal BEFORE opening IPC resources.
            # The query subprocess sends b'R' only after setup_ipc() finishes — which
            # unlinks any stale queues/shm and creates fresh ones.  Connecting to IPC
            # before this signal risks grabbing resources left over from a previous
            # (still-running) query service that will be unlinked moments later.
            bt.logging.info("Waiting for query service ready signal...")
            ready = False
            for _attempt in range(150):  # 15s max (150 × 0.1s)
                if self.query_process.poll() is not None:
                    raise RuntimeError(f"Query service died with exit code {self.query_process.returncode}")
                readable, _, _ = select.select([self.query_notify_read], [], [], 0.1)
                if readable:
                    ready_signal = os.read(self.query_notify_read, 1)
                    if ready_signal == b'R':
                        bt.logging.success("Query service ready!")
                        ready = True
                        break
                    elif ready_signal != b'':
                        bt.logging.warning(f"Unexpected ready signal: {ready_signal!r}")
                        ready = True
                        break
            if not ready:
                raise RuntimeError("Query service did not send ready signal within 15s")

            # Now connect to the fresh IPC resources.
            bt.logging.info("Connecting to query service IPC resources...")
            max_retries = 30  # 30 seconds max
            for attempt in range(max_retries):
                try:
                    self.request_queue = posix_ipc.MessageQueue(f"{queue_name}_req")
                    self.response_queue = posix_ipc.MessageQueue(f"{queue_name}_res")
                    self.request_shm = posix_ipc.SharedMemory(f"{queue_name}_req_shm")
                    self.response_shm = posix_ipc.SharedMemory(f"{queue_name}_res_shm")

                    self.request_mem = mmap.mmap(self.request_shm.fd, self.request_shm.size)
                    self.response_mem = mmap.mmap(self.response_shm.fd, self.response_shm.size)

                    bt.logging.info(f"Query service IPC connected (request_shm: {self.request_shm.size / 1024 / 1024:.0f}MB, response_shm: {self.response_shm.size / 1024 / 1024:.0f}MB)")
                    return
                except posix_ipc.ExistentialError:
                    if attempt == 0:
                        bt.logging.debug("IPC resources not ready yet, waiting...")
                    time.sleep(1)
                    if self.query_process.poll() is not None:
                        raise RuntimeError(f"Query service died with exit code {self.query_process.returncode}")
            raise RuntimeError("Timeout waiting for query service IPC resources")

        def _start_reporting_service(self):
            bt.logging.info("Starting reporting service from: ../validator/report.py")

            # Reap any existing reporting subprocess before spawning a new one —
            # same orphan hazard as the query service (a stale report.py keeps
            # holding the prometheus port + shared report IPC; see _start_query_service).
            _old_r = getattr(self, 'reporting_process', None)
            if _old_r is not None and _old_r.poll() is None:
                bt.logging.warning(f"Reaping existing reporting service (pid {_old_r.pid}) before restart")
                try:
                    _old_r.terminate()
                    try:
                        _old_r.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        _old_r.kill()
                        _old_r.wait(timeout=2.0)
                except Exception as _e:
                    bt.logging.warning(f"Failed to reap old reporting service: {_e}")

            self._reporting = False
            core_allocation = get_core_allocation(
                sltp_cores_count=int(os.environ.get("SLTP_CORES_COUNT", "0")),
                grad_server_cores=int(os.environ.get("GRAD_CORES_COUNT", "0")),
                sim_cores_count=self._read_block_count(),
                os_headroom=int(os.environ.get("OS_HEADROOM_CORES", "4")),
            )
            # Use mode-specific IPC names so sim and exchange validators don't share queues.
            _engine = getattr(self.config, 'engine', 'simulation')
            self._reporting_ipc_prefix = 'exchange' if _engine == 'exchange' else 'validator'
            cmd = [
                sys.executable,
                '-u',
                '../validator/report.py',
                '--logging.trace' if self.config.logging.trace else '--logging.debug' if self.config.logging.debug else '--logging.info',
                '--wallet.path', self.config.wallet.path,
                '--wallet.name', self.config.wallet.name,
                '--wallet.hotkey', self.config.wallet.hotkey,
                '--subtensor.network', self.config.subtensor.network,
                '--netuid', str(self.config.netuid),
                '--prometheus.port', str(self.config.prometheus.port),
                '--prometheus.host', str(getattr(self.config.prometheus, 'host', None) or '0.0.0.0'),
                '--prometheus.level', str(self.config.prometheus.level),
                '--cpu-cores', ','.join(map(str, core_allocation['reporting'])),
                '--ipc-prefix', self._reporting_ipc_prefix,
            ]
            # The reporting service parses its OWN argv: scoring flags do not reach it unless
            # forwarded here. Without this the per-book de-beta gauges are silently dead in the
            # child no matter what the validator was started with (found live). Forwarded with an
            # explicit value in BOTH directions: the option defaults on, so an operator's `false`
            # must reach the child too or parent and child disagree about what is published.
            _book_gauges = bool(debeta_dial(getattr(self.config.scoring, 'debeta', None), 'publish_book_gauges'))
            cmd += ['--scoring.debeta.publish_book_gauges', 'true' if _book_gauges else 'false']
            # Same reason, and the same class of bug found live on obs-mainnet: the child
            # gated report() solely on validator_config.observe carried in each payload, so
            # a single payload arriving with observe=False ran the whole non-observe
            # reporting path on an observing validator. Forwarding the flag gives the child
            # its own static answer instead of re-deciding per payload.
            _observe = bool(getattr(getattr(self.config, 'neuron', None), 'observe', False))
            cmd += ['--neuron.observe', 'true' if _observe else 'false']
            env = os.environ.copy()
            env['PYTHONUNBUFFERED'] = '1'

            self.reporting_process = subprocess.Popen(cmd, stderr=sys.stderr, env=env)
            bt.logging.info(f"Reporting service PID: {self.reporting_process.pid}")

            _pfx = self._reporting_ipc_prefix
            bt.logging.info(f"Waiting for reporting service IPC resources (prefix={_pfx!r})...")
            max_retries = 30
            for attempt in range(max_retries):
                try:
                    self.reporting_request_queue = posix_ipc.MessageQueue(f"/{_pfx}-report-req")
                    self.reporting_response_queue = posix_ipc.MessageQueue(f"/{_pfx}-report-res")
                    self.reporting_request_shm = posix_ipc.SharedMemory(f"/{_pfx}-report-data")
                    self.reporting_response_shm = posix_ipc.SharedMemory(f"/{_pfx}-report-response-data")

                    self.reporting_request_mem = mmap.mmap(self.reporting_request_shm.fd, self.reporting_request_shm.size)
                    self.reporting_response_mem = mmap.mmap(self.reporting_response_shm.fd, self.reporting_response_shm.size)

                    bt.logging.info(f"Reporting service ready (shm: {self.reporting_request_shm.size / 1024 / 1024:.0f}MB)")
                    return

                except posix_ipc.ExistentialError:
                    if attempt == 0:
                        bt.logging.debug("IPC resources not ready yet, waiting...")
                    time.sleep(1)

                    if self.reporting_process.poll() is not None:
                        raise RuntimeError(f"Reporting service died with exit code {self.reporting_process.returncode}")

            raise RuntimeError("Timeout waiting for reporting service IPC resources")

        def monitor(self) -> None:
            """
            Periodically checks simulator health and restarts if needed with timeout protection.

            Runs in a blocking loop:
                - Sleeps 5 minutes between checks.
                - Logs simulator availability.
                - Handles and logs unexpected exceptions with timeout protection.

            Returns:
                None
            """
            last_restart_time = 0
            restart_cooldown = 60.0
            check_timeout = 30.0
            restart_timeout = 120.0
            observe = bool(getattr(getattr(self.config, 'neuron', None), 'observe', False))

            while True:
                try:
                    time.sleep(300)
                    if observe:
                        # Observe mode reads chain state via the provider — there's
                        # no local simulator/exchange (LOB) engine to health-check
                        # or restart. Skip to avoid false PagerDuty alerts and the
                        # no-op "restart" log noise. (Thread stays alive on purpose:
                        # returning would trip the post-launch is_alive() check.)
                        continue
                    if _simulator_restart_is_held(self.simulation_failed_at, self.last_state_time):
                        bt.logging.error("The simulation stopped on a failed realization; the simulator is left "
                                         "stopped until it is relaunched.")
                        continue
                    bt.logging.info("Checking simulator state...")
                    check_start = time.time()
                    try:
                        import concurrent.futures
                        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                            future = executor.submit(check_simulator, self)
                            try:
                                is_healthy = future.result(timeout=check_timeout)
                            except concurrent.futures.TimeoutError:
                                bt.logging.error(f"Simulator health check timed out after {check_timeout}s")
                                is_healthy = False
                        check_elapsed = time.time() - check_start
                        if not is_healthy:
                            time_since_restart = time.time() - last_restart_time
                            if time_since_restart < restart_cooldown:
                                bt.logging.warning(
                                    f"Simulator unhealthy but restart on cooldown "
                                    f"({time_since_restart:.1f}s < {restart_cooldown}s)"
                                )
                                continue
                            bt.logging.warning(f"Simulator unhealthy (check took {check_elapsed:.1f}s), restarting...")
                            restart_start = time.time()
                            try:
                                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                                    restart_future = executor.submit(restart_simulator, self)
                                    try:
                                        restart_future.result(timeout=restart_timeout)
                                        last_restart_time = time.time()
                                        restart_elapsed = time.time() - restart_start
                                        bt.logging.info(f"Simulator restarted successfully ({restart_elapsed:.1f}s)")
                                    except concurrent.futures.TimeoutError:
                                        bt.logging.error(f"Simulator restart timed out after {restart_timeout}s")
                                        self.pagerduty_alert(
                                            f"Simulator restart timeout after {restart_timeout}s"
                                        )
                                        last_restart_time = time.time()
                            except Exception as restart_ex:
                                bt.logging.error(f"Simulator restart failed: {restart_ex}")
                                bt.logging.error(traceback.format_exc())
                                self.pagerduty_alert(
                                    f"Simulator restart failed: {restart_ex}",
                                    details={"trace": traceback.format_exc()}
                                )
                                last_restart_time = time.time()
                        else:
                            bt.logging.info(f"Simulator online! (check took {check_elapsed:.1f}s)")

                    except Exception as check_ex:
                        bt.logging.error(f"Simulator health check failed: {check_ex}")
                        bt.logging.error(traceback.format_exc())

                except Exception:
                    bt.logging.error(f"Failure in simulator monitor : {traceback.format_exc()}")
                    time.sleep(10)

        def monitor_sltp(self) -> None:
            """Delegate to the optional SL/TP monitor loop when installed."""
            try:
                from taos.im.validator.exetrx import monitor_sltp as _monitor
            except ImportError:
                return
            _monitor(self)

        def update_repo(self, end=False) -> bool:
            """
            Checks for source or config changes in the repository and reloads components.

            Behavior:
                - Pulls latest remote changes.
                - Rebuilds simulator when C++ or Python sources change.
                - Restarts simulator on configuration changes.
                - Updates validator process when its own Python source changes.
                - Handles special behavior on simulation end.

            Args:
                end (bool): Whether the update is performed during simulation shutdown.

            Returns:
                bool: True if update steps completed successfully, False on error.
            """
            endpoint = getattr(getattr(self.config, "subtensor", None), "chain_endpoint", "") or ""
            if ("localhost" in endpoint or "127.0.0.1" in endpoint) and not os.environ.get("TAOS_AUTO_UPDATE_ON_LOCALNET"):
                # Auto-update assumes pm2 supervision; localnet runs raw python. Set
                # TAOS_AUTO_UPDATE_ON_LOCALNET=1 to exercise the run-end update path on localnet.
                return True
            try:
                # imported here: the module-level imports of the update helpers run only when this file is the
                # entry point, and the move to the verified release must happen wherever update_repo runs
                from taos.im.validator.update import pull_release
                validator_py_files_changed, simulator_config_changed, simulator_py_files_changed, simulator_cpp_files_changed = check_repo(self)
                remote = self.repo.remotes[self.config.repo.remote]

                exchange_mode = getattr(getattr(self, 'engine', None), 'mode', 'simulation') == 'exchange'

                if not end:
                    # Defer to the run end whenever the push also moves the engine or its config, so a
                    # release applies as one piece at the boundary rather than half at the hour.
                    if validator_py_files_changed and not (
                            simulator_cpp_files_changed or simulator_py_files_changed or simulator_config_changed):
                        bt.logging.warning("VALIDATOR LOGIC UPDATED - PULLING AND DEPLOYING.")
                        pull_release(self, remote)
                        update_validator(self)
                else:
                    try:
                        pull_release(self, remote)
                    except Exception as ex:
                        self.pagerduty_alert(f"Failed to pull changes from repo on simulation end : {ex}")
                    # A tree pulled by hand before the boundary reads as nothing to pull, but the process
                    # is still running the code it started on. Classify start → HEAD and act on that too.
                    _start = getattr(self, '_start_commit', None)
                    try:
                        _head = self.repo.head.commit
                        if _start and _head.hexsha != _start:
                            _mv = classify_changes(self, self.repo.commit(_start), _head)
                            if any(_mv):
                                bt.logging.warning(f"TREE MOVED UNDER THE RUNNING PROCESS ({_start[:8]} -> {_head.hexsha[:8]}): {_mv}")
                            validator_py_files_changed = validator_py_files_changed or _mv[0]
                            simulator_config_changed = simulator_config_changed or _mv[1]
                            simulator_py_files_changed = simulator_py_files_changed or _mv[2]
                            simulator_cpp_files_changed = simulator_cpp_files_changed or _mv[3]
                    except Exception as _mx:
                        bt.logging.warning(f"Could not compare the tree with the start commit: {_mx}")
                    if not exchange_mode:
                        if simulator_cpp_files_changed or simulator_py_files_changed:
                            bt.logging.warning("SIMULATOR SOURCE CHANGED")
                            rebuild_simulator(self)
                        if simulator_config_changed:
                            bt.logging.warning("SIMULATOR CONFIG CHANGED")
                        restart_simulator(self, end)
                    if validator_py_files_changed:
                        # Installed now, restarted by the engine handler once the new run has opened and its
                        # state is saved on the new clock; a restart taken here replaced the process while it
                        # was handling the new engine's start event, and the replacement never saw it.
                        update_validator(self, restart=False)
                return True
            except Exception as ex:
                self.pagerduty_alert(f"Failed to update repo : {ex}", details={"traceback" : traceback.format_exc()})
                return False

        # NB: compress_outputs / load_simulation_config now live on the simulation engine
        # (taos/im/validator/engines/simulation.py).  Retained here as a comment to make
        # the move explicit during the GenTRX merge.

        def __init__(self, config=None) -> None:
            """
            Initializes the Intelligent Markets validator node.

            Responsibilities:
                - Loads simulation configuration from XML.
                - Initializes metagraph and subnet info.
                - Sets up executors, event loops, state locks, and signal handlers.
                - Loads prior simulation/validator state if available.
                - Initializes metrics, reporting, and query service.
                - Starts IPC-backed query subprocess.

            Args:
                config: Validator configuration object.

            Raises:
                Exception: If the simulation config XML file is missing.
            """
            super(Validator, self).__init__(config=config)

            kappa_w = self.config.scoring.kappa.weight
            pnl_w = self.config.scoring.pnl.weight
            gentrx_sim_share = getattr(getattr(self.config.scoring, 'gentrx', None), 'simulation_share', 0.0) or 0.0
            burn_ratio = getattr(self.config.neuron, 'burn_ratio', 0.0) or 0.0
            tolerance = 1e-6

            debeta_w = float(debeta_dial(getattr(self.config.scoring, 'debeta', None), 'weight'))
            trading_sum = kappa_w + pnl_w + debeta_w
            if abs(trading_sum - 1.0) > tolerance:
                error_msg = (
                    f"Trading-pool weights must sum to 1.0, got "
                    f"kappa={kappa_w:.6f} + pnl={pnl_w:.6f} + debeta={debeta_w:.6f} = {trading_sum:.6f}."
                )
                bt.logging.error(error_msg)
                raise ValueError(error_msg)

            if not (0.0 <= gentrx_sim_share <= 1.0):
                error_msg = (
                    f"--scoring.gentrx.simulation_share must be in [0, 1], "
                    f"got {gentrx_sim_share:.6f}."
                )
                bt.logging.error(error_msg)
                raise ValueError(error_msg)

            bt.logging.info(
                f"Scoring weights validated: trading=(kappa={kappa_w:.4f}, pnl={pnl_w:.4f}), "
                f"gentrx.simulation_share={gentrx_sim_share:.4f}, burn_ratio={burn_ratio:.4f}"
            )

            # Initialize subnet info and other basic validator/simulation properties
            if self.chain_offline:
                # Started without the chain: the subnet's size saved with the metagraph (its n when an older cache
                # carries none, which is the size only of a full subnet).
                self.subnet_info = SimpleNamespace(
                    max_uids=int(getattr(self, "cached_max_uids", None) or self.metagraph.n))
            else:
                self.subnet_info = self.subtensor.get_metagraph_info(self.config.netuid)

            self.benchmark_agents = []
            self.benchmark_start_uid = self.subnet_info.max_uids
            if self.config.benchmark.agents:
                self._load_benchmark_agents()
            max_bm_uid = max((a['uid'] for a in self.benchmark_agents), default=self.subnet_info.max_uids - 1)
            self.effective_max_uids = max(self.subnet_info.max_uids, max_bm_uid + 1)
            self.scores = torch.zeros(
                self.effective_max_uids, dtype=torch.float32, device=self.device
            )
            self.gentrx_scores = torch.zeros(
                self.effective_max_uids, dtype=torch.float32, device=self.device
            )
            self.last_state = None
            self.last_response = None
            self.msgpack_error_counter = 0
            self.simulation_timestamp = 0
            self.start_time = None
            self.start_timestamp = None
            self.last_state_time = None
            self.simulation_failed_at = None
            self.step_rates = []
            self._last_defrag_hour = -1
            self._last_prune_timestamp = None

            self.main_loop = asyncio.new_event_loop()
            # the uid to coldkey list the synchronous-block rule reads; refreshed at every metagraph sync, shipped to
            # the scoring service in the INIT
            self.uid_coldkeys = [str(ck) for ck in getattr(getattr(self, 'metagraph', None), 'coldkeys', [])]
            fdwatch.install_close_tracer()
            fdwatch.watch_loop(self.main_loop, "main")
            fdwatch.install_loop_handler(self.main_loop, "main")
            self._main_loop_ready = Event()

            core_allocation = get_core_allocation(
                sltp_cores_count=int(os.environ.get("SLTP_CORES_COUNT", "0")),
                grad_server_cores=int(os.environ.get("GRAD_CORES_COUNT", "0")),
                sim_cores_count=self._read_block_count(),
                os_headroom=int(os.environ.get("OS_HEADROOM_CORES", "4")),
            )
            # Dedicated simulator core slice (blockCount-sized); pin the taosim
            # process to it so its worker threads don't contend with reward/save
            # on scoring rounds. Re-pinned each maintenance cycle (_sync_and_check).
            self.sim_cores = core_allocation.get('sim', [])
            if self.sim_cores:
                bt.logging.info(f"Simulator core slice: {self.sim_cores}")
                self._pin_simulator()
            ipc_cores = core_allocation['ipc']
            if len(ipc_cores) >= 2:
                mid = len(ipc_cores) // 2
                query_cores = ipc_cores[:mid]
                reporting_cores = ipc_cores[mid:]
            else:
                query_cores = ipc_cores
                reporting_cores = ipc_cores
            self.query_ipc_executor = ThreadPoolExecutor(
                max_workers=4,
                thread_name_prefix='query_ipc',
                initializer=lambda: os.sched_setaffinity(0, set(query_cores))
            )
            self.reporting_ipc_executor = ThreadPoolExecutor(
                max_workers=4,
                thread_name_prefix='reporting_ipc',
                initializer=lambda: os.sched_setaffinity(0, set(reporting_cores))
            )
            bt.logging.info(f"Query IPC executor assigned to cores: {query_cores}")
            bt.logging.info(f"Reporting IPC executor assigned to cores: {reporting_cores}")
            validator_cores = core_allocation['validator']
            os.sched_setaffinity(0, set(validator_cores))
            bt.logging.info(f"Validator assigned to cores: {validator_cores}")
            self.reward_cores = core_allocation['reward']
            self.reward_executor = ThreadPoolExecutor(max_workers=len(self.reward_cores),initializer=lambda: os.sched_setaffinity(0, set(self.reward_cores)))
            bt.logging.info(f"Reward executor assigned to cores: {self.reward_cores}")
            self.save_state_executor = ThreadPoolExecutor(max_workers=1)
            self.maintenance_executor = ThreadPoolExecutor(max_workers=1)
            # Started without the chain: the maintenance connection is made when the chain answers again.
            self.maintenance_subtensor = None
            if not self.chain_offline:
                self.maintenance_subtensor = bt.Subtensor(self.config.subtensor.chain_endpoint)
                # sync() (hence should_set_weights + set_weights) runs against
                # maintenance_subtensor, so its rate-limit read must be mechid-aware too.
                self._patch_blocks_since_last_update(self.maintenance_subtensor)

            # Metagraph sync worker: the resync's substrate scale-decode is a
            # 3-5s GIL burst that stalls whichever round it overlaps — do the
            # fetch+decode in a subprocess and ship back the pickled metagraph
            # (resync_metagraph swaps it in; falls back to in-process sync when
            # the worker is unavailable). Pinned to the unallocated OS-headroom
            # cores. METAGRAPH_WORKER=0 disables (legacy in-process sync).
            _allocated = {c for v in core_allocation.values() for c in v}
            _leftover = sorted(set(range(os.cpu_count() or 1)) - _allocated)
            self._mg_worker = None
            if os.environ.get("METAGRAPH_WORKER", "1") != "0" and not self.config.mock:
                try:
                    from taos.im.validator.metagraph_worker import MetagraphSyncWorker
                    self._mg_worker = MetagraphSyncWorker(
                        self.config.subtensor.chain_endpoint, self.config.netuid, cores=_leftover,
                        mechid=getattr(self.metagraph, "mechid", 0),
                    )
                    self._mg_worker.start()
                    bt.logging.info(
                        f"Metagraph sync worker started (cores: {_leftover or 'unpinned'})"
                    )
                except Exception as e:
                    self._mg_worker = None
                    bt.logging.warning(f"Metagraph sync worker unavailable, syncing in-process: {e}")

            # Shadow scoring service (Q3 Stage A): replicates the history
            # accounting in a subprocess from teed state bytes and reports
            # parity digests — groundwork (and proof) for moving reward/save/
            # report prep off the main process. Default OFF; observation only.
            self._scoring_shadow = None
            self._shadow_applied_ts = 0
            self._scoring_proc_cutover = False
            # 0.6.8 D3: with the cutover service up, it alone runs the per-entry legs (inventory, at-best, the
            # conjunction; none paid) and main takes what the report reads of them from its scores
            self.legs_elsewhere = False
            self._scoring_proc_n = 0
            self._scoring_proc_verify_sched = None
            if getattr(self.config, 'engine', 'simulation') != 'exchange' and not self.config.mock:
                try:
                    from taos.im.validator.scoring_shadow import (
                        ScoringShadow, compute_parity_components, cutover_enabled, shadow_enabled,
                    )
                    self._scoring_proc_cutover = cutover_enabled()
                    if self._scoring_proc_cutover or shadow_enabled():
                        self._shadow_digest_fn = compute_parity_components
                        from taos.im.validator.scoring_shadow import parity_vectors as _plv
                        self._shadow_pnl_vec_fn = _plv
                        # Cutover: the child scores authoritatively — give it the
                        # reward core slice (main's loky only runs on fallback/
                        # verify, which tolerates sharing). Shadow-only: leftover.
                        _shadow_cores = self.reward_cores if self._scoring_proc_cutover else _leftover
                        self._scoring_shadow = ScoringShadow(cores=_shadow_cores)
                        self._scoring_shadow.start()
                        self.legs_elsewhere = bool(self._scoring_proc_cutover)
                        bt.logging.info(
                            f"Scoring service started (mode: "
                            f"{'CUTOVER' if self._scoring_proc_cutover else 'shadow'}, "
                            f"cores: {_shadow_cores or 'unpinned'}, "
                            f"parity every {self._scoring_shadow.parity_ns/1e9:.0f} sim-s)"
                        )
                except Exception as e:
                    self._scoring_shadow = None
                    self._scoring_proc_cutover = False
                    self.legs_elsewhere = False
                    bt.logging.warning(f"Scoring service unavailable: {e}")

            self.maintaining = False
            self.compressing = False
            self.querying = False
            # Mutual exclusion between the miner state-update query (forward)
            # and GTX assignment delivery (deliver_gentrx): they share the IPC
            # request queue/notify pipe and the miner network, so they must
            # never run concurrently. asyncio.Lock — both run on the Listen loop.
            self.miner_net_lock = asyncio.Lock()
            # Background GTX round-check/delivery task (single-flight).
            self._gentrx_task = None
            self._rewarding = False
            self._pending_reward_tasks = 0
            # round timing for the report: wall seconds between states, the query service's wait per
            # round and the waits for the reward lock; the last thousand of each
            self.round_gaps = []
            self.query_waits = []
            self.reward_gate_waits = []
            # the run change on the new clock (de-beta's seam): none until a run rolls
            self.debeta_seam_ts = None
            # each state's accounting, main's and the scoring service's: (wall, thread CPU[, legs ran]) seconds
            self.accounting_times = []
            self.service_accounting_times = []
            self._round_clock = None
            self._saving = False
            self._reporting = False
            self._rewarding_lock = Lock()
            self._saving_lock = Lock()
            self._reporting_lock = Lock()
            self._reward_lock = asyncio.Lock()
            # Dedicated executor for MVTRX data-service push construction so it
            # doesn't contend with reporting on reporting_ipc_executor
            # (max_workers=4, already used by reporting's prep/serialize).
            # Small pool because payload build is CPU-bound and GIL-limited —
            # more workers don't help throughput, just headroom for backpressure.
            self._mvtrx_push_executor = ThreadPoolExecutor(
                max_workers=2, thread_name_prefix='mvtrx_push'
            )
            self._setup_signal_handlers()
            self._cleanup_done = False
            atexit.register(self.cleanup)


            self.router = APIRouter()
            self.router.add_api_route("/orderbook", self.orderbook, methods=["GET"])
            self.router.add_api_route("/account", self.account, methods=["GET"])
            self.router.add_api_route("/sltp", self.sltp_records, methods=["POST", "GET"])
            self.router.add_api_route("/sltp/levels", self.sltp_levels, methods=["GET"])

            # ---- GenTRX distributed training (optional) ----
            # Log via the `gtx_log` shim (imported at module top) — forwards
            # to bt.logging with the `[GTX]` prefix baked in, so every record
            # surfaces through the same stream the rest of the validator uses.
            self._gentrx = None
            _gentrx_enabled = getattr(getattr(self.config, "gentrx", None), "enabled", False)
            gtx_log.info(f"init: enabled={_gentrx_enabled}")
            if _gentrx_enabled:
                try:
                    from GenTRX.src.service import GenTRXService
                    # Miner UIDs are computed dynamically — metagraph changes
                    # over time as miners register/dereg, and miners may not be
                    # registered yet at validator init.
                    my_hotkey = self.wallet.hotkey.ss58_address

                    def _current_miner_uids():
                        uids = [
                            uid for uid in range(self.metagraph.n)
                            if self.metagraph.axons[uid].hotkey != my_hotkey
                            and self.metagraph.axons[uid].ip != "0.0.0.0"
                            and self.metagraph.axons[uid].port != 0
                        ]
                        # Include benchmark agents that have active axons (scored,
                        # not rewarded — same pattern as trading benchmarks).
                        for i, agent in enumerate(self.benchmark_agents):
                            axon = agent['axon']
                            if axon.ip != "0.0.0.0" and axon.port != 0:
                                uids.append(self.benchmark_start_uid + i)
                        return uids

                    gtx_log.info(f"init: server_url={self.config.gentrx.gradient_server_url}, current miner_uids={_current_miner_uids()}")

                    def _get_current_block():
                        try:
                            with self._subtensor_lock:
                                return self.subtensor.get_current_block()
                        except Exception:
                            return 0

                    self._gentrx = GenTRXService.from_config(
                        self.config,
                        deliver_fn=self._deliver_gentrx_assignments,
                        miner_uids_fn=_current_miner_uids,
                        get_block_fn=_get_current_block,
                        validator_uid=self.uid,
                    )
                    if self._gentrx:
                        if self._gentrx.is_healthy():
                            gtx_log.info(f"init: gradient server healthy at {self.config.gentrx.gradient_server_url}")
                        else:
                            gtx_log.warning(f"init: gradient server unreachable at {self.config.gentrx.gradient_server_url} — will retry on each tick")
                        # Commit validator bucket read credentials to chain.
                        # Miners and the aggregator use this to discover the bucket
                        # (data, scores, checkpoints) without pre-configured env vars.
                        try:
                            from GenTRX.src.chain import BucketInfo, GenTRXChain
                            val_bucket = BucketInfo.from_validator_env()
                            if val_bucket:
                                gtx_chain = GenTRXChain(self.subtensor, self.config.netuid, self.metagraph)
                                gtx_chain.commit_bucket(self.wallet, val_bucket)
                                gtx_log.info("validator bucket committed to chain")
                            else:
                                gtx_log.debug("GENTRX_VALIDATOR_S3_* not set — skipping chain commitment")
                        except Exception as exc:
                            import traceback
                            gtx_log.warning(f"validator chain commit failed: {exc}")
                            gtx_log.warning(traceback.format_exc())
                        # Register benchmark miner buckets with the gradient server.
                        # These miners can't commit to chain (not registered), so the
                        # validator injects their bucket info via the REST API.
                        for bm in self.benchmark_agents:
                            bkt = bm.get('gentrx_bucket')
                            if bkt:
                                ok = self._gentrx.register_benchmark_bucket(bm['uid'], bkt)
                                if ok:
                                    gtx_log.info(f"registered benchmark bucket: uid={bm['uid']} bucket={bkt.get('bucket_name')}")
                                else:
                                    gtx_log.warning(f"failed to register benchmark bucket: uid={bm['uid']}")
                    else:
                        gtx_log.warning("init: from_config returned None — check that --gentrx.gradient_server_url is set")
                except ImportError as exc:
                    gtx_log.warning(f"init: import failed — {exc}")
                except Exception as exc:
                    gtx_log.error(f"init: failed — {exc}")
                    import traceback
                    gtx_log.error(traceback.format_exc())
            gtx_log.info(f"init: {'ACTIVE' if self._gentrx else 'DISABLED'}")

            self.repo_path = Path(os.path.dirname(os.path.realpath(__file__))).parent.parent.parent
            self.repo = Repo(self.repo_path)
            # The commit this process started on: update_repo compares HEAD against it at a run end, so a
            # tree pulled by hand under a running validator still restarts it (see update_repo).
            try:
                self._start_commit = self.repo.head.commit.hexsha
            except Exception:
                self._start_commit = None
            self.update_repo()

            self._reap_orphaned_services()
            self.query_process = None
            self.query_notify_read = -1
            self.query_notify_write = -1
            if not getattr(getattr(self.config, 'neuron', None), 'observe', False):
                self._start_query_service()
            else:
                bt.logging.info("Observe mode — skipping query service")
            self.report_process = None
            self._start_reporting_service()
            engine_mode = getattr(self.config, 'engine', 'simulation')
            if engine_mode == 'exchange':
                bt.logging.info("Starting validator in EXCHANGE engine mode")
                try:
                    from taos.im.validator.engines.exchange import ExchangeEngine
                except ImportError as _exc:
                    # Optional component; not part of this tree. Raised as a clear RuntimeError so
                    # --engine exchange does not fail on a raw ImportError with no hint that the mode
                    # itself is the problem.
                    raise RuntimeError(
                        "engine=exchange requires the exchange engine module, which this "
                        "distribution does not include; run with engine=simulation"
                    ) from _exc
                self.engine = ExchangeEngine(self.config, self)
                self.engine._push_fill_notify = _push_fill_notifications
            else:
                self.engine = SimulationEngine(self.config, self)
                # lever offmain_build (off unless named on): each state's size goes to the query process as it is read
                from taos.im.validator import offmain_build
                self.engine._on_state_bytes = lambda size: offmain_build.on_state_bytes(self, size)
            self.engine.start()

        def _load_benchmark_agents(self):
            """Load benchmark agent configurations"""
            try:
                with open(self.config.benchmark.agents, 'r') as f:
                    benchmark_config = json.load(f)                
                for idx, agent in enumerate(benchmark_config['agents']):
                    uid = agent.get('uid', self.benchmark_start_uid + idx)
                    entry = {
                        'uid': uid,
                        'name': agent['name'],
                        'ip': agent['ip'],
                        'port': agent['port'],
                        'hotkey': agent['hotkey'],
                        'axon': bt.AxonInfo(
                            ip=agent['ip'],
                            port=agent['port'],
                            hotkey=agent['hotkey'],
                            coldkey='benchmark',
                            version=self.metagraph.axons[0].version,
                            ip_type=self.metagraph.axons[0].ip_type,
                            protocol=self.metagraph.axons[0].protocol,
                        )
                    }
                    if 'gentrx_bucket' in agent:
                        entry['gentrx_bucket'] = agent['gentrx_bucket']
                    self.benchmark_agents.append(entry)
                    bt.logging.info(f"Loaded benchmark agent: {agent['name']} (UID {uid}) at {agent['ip']}:{agent['port']}")            
            except Exception as ex:
                bt.logging.error(f"Failed to load benchmark agents: {ex}")
                bt.logging.error(traceback.format_exc())
                self.benchmark_agents = []
                
        def _initialize_all_structures(self):
            """
            Initialize all UID-indexed structures to effective_max_uids.
            """
            bt.logging.info(
                f"Initializing structures for {self.effective_max_uids} UIDs "
                f"(network: {self.subnet_info.max_uids}, benchmarks: {len(self.benchmark_agents)}) "
                f"with {self.simulation.book_count} books"
            )
            book_count = self.simulation.book_count
            # Engine's actual traded book-id set (root excluded on the mainnet-fork
            # -> [1..128]); fall back to 0-based range before the engine is assigned.
            # NOTE: this method is currently dead (structure init moved to the sim
            # engine) but kept book-id-correct to avoid a latent 0-based landmine.
            _bids = (self.engine.book_ids
                     if getattr(self, 'engine', None) is not None
                     else list(range(book_count)))
            if not hasattr(self, 'activity_factors') or len(self.activity_factors) < self.effective_max_uids:
                self.activity_factors = {
                    uid: {bookId: 0.0 for bookId in _bids}
                    for uid in range(self.effective_max_uids)
                }
            if not hasattr(self, 'pnl_factors') or len(self.pnl_factors) < self.effective_max_uids:
                self.pnl_factors = {
                    uid: {bookId: 1.0 for bookId in _bids}
                    for uid in range(self.effective_max_uids)
                }
            if not hasattr(self, 'kappa_values') or len(self.kappa_values) < self.effective_max_uids:
                self.kappa_values = {
                    uid: {
                        'books': {bookId: None for bookId in _bids},
                        'books_weighted': {bookId: None for bookId in _bids},
                        'total': None,
                        'average': None,
                        'median': None,
                        'normalized_average': 0.0,
                        'normalized_median': 0.0,
                        'normalized_total': 0.0,
                        'activity_weighted_normalized_median': 0.0,
                        'penalty': 0.0,
                        'score': 0.0,
                    }
                    for uid in range(self.effective_max_uids)
                }
            if not hasattr(self, 'unnormalized_scores') or len(self.unnormalized_scores) < self.effective_max_uids:
                self.unnormalized_scores = {uid: 0.0 for uid in range(self.effective_max_uids)}
            if not hasattr(self, 'trade_volumes') or len(self.trade_volumes) < self.effective_max_uids:
                self.trade_volumes = {
                    uid: {
                        bookId: {'total': {}, 'maker': {}, 'taker': {}, 'self': {}}
                        for bookId in _bids
                    }
                    for uid in range(self.effective_max_uids)
                }
            if not hasattr(self, 'initial_balances') or len(self.initial_balances) < self.effective_max_uids:
                self.initial_balances = {
                    uid: {
                        bookId: {'BASE': None, 'QUOTE': None, 'WEALTH': None}
                        for bookId in _bids
                    }
                    for uid in range(self.effective_max_uids)
                }
            if not hasattr(self, 'recent_miner_trades') or len(self.recent_miner_trades) < self.effective_max_uids:
                self.recent_miner_trades = {
                    uid: {bookId: [] for bookId in _bids}
                    for uid in range(self.effective_max_uids)
                }
            if not hasattr(self, 'miner_stats') or len(self.miner_stats) < self.effective_max_uids:
                self.miner_stats = {
                    uid: {'requests': 0, 'timeouts': 0, 'failures': 0, 'rejections': 0, 'call_time': []}
                    for uid in range(self.effective_max_uids)
                }
            if not hasattr(self, 'recent_trades'):
                self.recent_trades = {bookId: [] for bookId in _bids}
            if not hasattr(self, 'fundamental_price'):
                self.fundamental_price = {bookId: None for bookId in _bids}
            
            bt.logging.success(f"All structures initialized for {self.effective_max_uids} UIDs")

        def get_extended_metagraph(self):
            return self.engine.get_extended_metagraph()

        def __enter__(self):
            """
            Enables use of Validator as a context manager.

            Returns:
                Validator: The active validator instance.
            """
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            """
            Ensures cleanup is triggered when exiting a context manager block.

            Args:
                exc_type: Exception type, if any.
                exc_val: Exception instance, if any.
                exc_tb: Traceback, if any.

            Returns:
                bool: False to propagate exceptions.
            """
            self.cleanup()
            return False

        @property
        def shared_state_rewarding(self):
            with self._rewarding_lock:
                return self._rewarding

        @shared_state_rewarding.setter
        def shared_state_rewarding(self, value):
            with self._rewarding_lock:
                self._rewarding = value

        @property
        def shared_state_saving(self):
            with self._saving_lock:
                return self._saving

        @shared_state_saving.setter
        def shared_state_saving(self, value):
            with self._saving_lock:
                self._saving = value

        @property
        def shared_state_reporting(self):
            with self._reporting_lock:
                return self._reporting

        @shared_state_reporting.setter
        def shared_state_reporting(self, value):
            with self._reporting_lock:
                self._reporting = value

        async def wait_for(self, check_fn: callable, message: str, interval: float = 0.01):
            """
            Asynchronously waits for a condition to become False.

            Behavior:
                - Logs a message once per second while waiting.
                - Returns immediately if condition is already False.
                - Provides debug timing on completion.

            Args:
                check_fn (callable): Function returning a boolean condition.
                message (str): Log message describing the wait condition.
                interval (float): Interval between checks in seconds.

            Returns:
                None
            """
            if not check_fn():
                return

            start_time = time.time()
            last_log_time = start_time

            bt.logging.info(message)

            while check_fn():
                await asyncio.sleep(interval)

                current_time = time.time()
                elapsed = current_time - start_time

                if current_time - last_log_time >= 1.0:
                    bt.logging.info(f"{message} (waited {elapsed:.1f}s)")
                    last_log_time = current_time

            total_wait = time.time() - start_time
            bt.logging.debug(f"Wait completed after {total_wait:.1f}s")

        async def wait_for_event(self, event: asyncio.Event, wait_process: str, run_process: str):
            """
            Waits for an asyncio.Event to be set before continuing execution.

            Provides periodic logging while waiting, and measures the total wait
            duration for operational visibility.

            Args:
                event (asyncio.Event): The event that must be completed.
                wait_process (str): Name of the process being waited on.
                run_process (str): Name of the process to run afterward.

            Returns:
                None
            """
            if not event.is_set():
                bt.logging.debug(f"Waiting for {wait_process} to complete before {run_process}...")
                start_wait = time.time()
                while not event.is_set():
                    try:
                        await asyncio.wait_for(event.wait(), timeout=1.0)
                        break
                    except asyncio.TimeoutError:
                        await asyncio.sleep(0)
                        elapsed = time.time() - start_wait
                        if int(elapsed) % 5 == 0 and elapsed > 0:
                            bt.logging.debug(f"Still waiting for {wait_process}... ({elapsed:.1f}s)")
                total_wait = time.time() - start_wait
                bt.logging.debug(f"Waited {total_wait:.1f}s for {wait_process}")

        async def _write_ipc_nonblocking(self, mem, queue, data_bytes, operation="IPC", executor=None):
            """
            Write to shared memory in executor thread.
            """
            if executor is None:
                executor = self.query_ipc_executor
            write_timeout = 10.0

            def write_worker():
                try:
                    mem.seek(0)
                    mem.write(struct.pack('Q', len(data_bytes)))
                    mem.write(data_bytes)
                    return True
                except Exception as e:
                    self.pagerduty_alert(f"{operation} write failed: {e}")
                    return False

            try:
                result = await asyncio.wait_for(
                    asyncio.get_event_loop().run_in_executor(
                        executor,
                        write_worker
                    ),
                    timeout=write_timeout
                )
                return result
            except asyncio.TimeoutError:
                self.pagerduty_alert(f"{operation} write timeout after {write_timeout}s")
                return False

        def onStart(self, timestamp, event : SimulationStartEvent) -> None:
            self.engine.on_start(timestamp, event)

        def onEnd(self) -> None:
            self.engine.on_end()


        def _build_validator_state(
            self,
            inventory_snapshot,
            realized_pnl_snapshot,
            volume_sums_snapshots,
            trade_volumes_snapshot,
            roundtrip_volumes_snapshot,
            open_positions_snapshot
        ):
            """Assemble validator state dict from all snapshots."""
            return build_validator_state(
                self, inventory_snapshot, realized_pnl_snapshot, volume_sums_snapshots,
                trade_volumes_snapshot, roundtrip_volumes_snapshot, open_positions_snapshot
            )


        def _snapshot_inventory_history(self):
            return snapshot_inventory_history(self)


        def _snapshot_realized_pnl_history(self):
            return snapshot_realized_pnl_history(self)


        def _snapshot_2_level_dict(self, source_dict):
            return snapshot_2_level_dict(self, source_dict)


        def _snapshot_volume_sums(self):
            return snapshot_volume_sums(self)


        def _snapshot_trade_volumes(self):
            return snapshot_trade_volumes(self)


        def _snapshot_roundtrip_volumes(self):
            return snapshot_roundtrip_volumes(self)


        def _snapshot_open_positions(self):
            return snapshot_open_positions(self)


        def _construct_save_data_sync(self):
            """Synchronously build all state data for saving."""
            return construct_save_data_sync(self)


        def _defragment_histories(self):
            """Rebuild history dicts to eliminate memory fragmentation."""
            defragment_histories(self)


        def save_state(self) -> None:
            """Schedules the asynchronous state-saving coroutine on the main event loop."""
            schedule_save(self)

        async def _save_state_sync(self):
            """Save validator state synchronously from an async context."""
            await save_state_sync(self)

        def migrate_sampling_interval(self, old_interval: int, new_interval: int):
            """Re-align trade volumes from old sampling interval to new interval.

            Args:
                old_interval: The interval the stored volumes were sampled at.
                new_interval: The configured interval to re-align onto.
            """
            migrate_sampling_interval(self, old_interval, new_interval)


        def load_state(self) -> None:
            """Loads validator and simulation state from msgpack or legacy PyTorch files."""
            load_state(self)


        def get_n_target_miners(self) -> int:
            """
            Count registered miner UIDs in the metagraph (validators excluded).

            Used by `prepare_weights` to size the GenTRX pool's participation
            denominator. A miner is identified by having a reachable axon
            endpoint and not being the running validator itself.
            """
            try:
                my_hotkey = self.wallet.hotkey.ss58_address
            except Exception:
                my_hotkey = None
            count = 0
            for uid in range(self.metagraph.n):
                axon = self.metagraph.axons[uid]
                if my_hotkey is not None and axon.hotkey == my_hotkey:
                    continue
                if axon.ip == "0.0.0.0" or axon.port == 0:
                    continue
                count += 1
            return count

        def handle_deregistration(self, uid, old_coldkey=None) -> None:
            """Engine handles primary deregistration; we also reset GenTRX state here.

            Args:
                uid: The deregistered uid.
                old_coldkey: The coldkey that held the slot.
            """
            self.engine.handle_deregistration(uid, old_coldkey)
            # Reset GenTRX EMA + service score cache so a new miner at the
            # same UID slot doesn't inherit the old miner's score history.
            if hasattr(self, 'gentrx_scores'):
                self.gentrx_scores[uid] = 0.0
            if hasattr(self, '_gentrx_ema') and self._gentrx_ema:
                self._gentrx_ema.pop(uid, None)
            # New occupant of the slot starts its track record fresh (seeds at its own
            # first score in get_rewards), not with the departed miner's standing.
            if hasattr(self, '_trading_score_ema') and self._trading_score_ema:
                self._trading_score_ema.pop(uid, None)
            if hasattr(self, '_trading_score_ema_n') and self._trading_score_ema_n:
                self._trading_score_ema_n.pop(uid, None)
            # The proportional pool smooths the making term and share with the same EMA; without this the new
            # occupant is paid the departed miner's smoothed making share until it makes something itself.
            for _pool_state in (getattr(self, '_debeta_pool_ema', None) or {}).values():
                if isinstance(_pool_state, dict):
                    _pool_state.pop(uid, None)
            # The track-record rollback snapshot holds the same per-uid entries; a rollback after the reset
            # would otherwise restore the departed miner's.
            for _pre in (getattr(self, '_trading_score_ema_pre', None) or ()):
                if isinstance(_pre, dict):
                    _pre.pop(uid, None)
            # Query outcomes feed the presence gate. They were the departed hotkey's, so the new occupant
            # starts with an empty window, as a new uid does.
            if getattr(self, 'miner_presence', None):
                self.miner_presence.pop(uid, None)
            if getattr(self, '_gentrx', None) is not None:
                self._gentrx._scores.pop(uid, None)

        def process_resets(self, state: NormalizedState) -> None:
            """
            Collects reset notices delivered by the simulator and stashes them on
            the state. APPLICATION happens in _reward, immediately AFTER that
            round's update_trade_volumes — the same position the scoring service
            applies them (it derives the same set from the teed state), so the
            reset transition is deterministic on both sides. Applying here (before
            the queued volume update) left main one round ahead of the service on
            the reset uid's history — the recurring n_pnl parity mismatch.
            """
            pending = set()
            self.engine.collect_resets(state, pending)
            state._pending_resets = pending


        def _sync_metagraph_with_retry(self, attempts: int = 5):
            """In-process metagraph sync with bounded retry/backoff.

            The initial boot sync (super().__init__ -> sync) runs BEFORE the
            metagraph worker exists, so it always takes this in-process path. A
            transient chain-RPC hiccup here (e.g. a websocket keepalive-ping
            timeout) otherwise propagates straight out of __init__ and pm2's
            short kill-timeout SIGKILLs the half-booted validator, leaving it
            stopped. Retry with exponential backoff, refreshing the subtensor
            connection between tries so a dead websocket doesn't doom every
            attempt. Re-raises only if the chain is unreachable for the whole
            window (preserving the original fail-hard as a last resort)."""
            attempts = max(1, int(os.environ.get("METAGRAPH_SYNC_RETRIES", str(attempts))))
            delay = 2.0
            for attempt in range(1, attempts + 1):
                try:
                    self.metagraph.sync(subtensor=self.subtensor)
                    self.uid_coldkeys = [str(ck) for ck in getattr(self.metagraph, 'coldkeys', [])]
                    if attempt > 1:
                        bt.logging.success(f"Metagraph sync succeeded on attempt {attempt}/{attempts}")
                    return
                except Exception as ex:
                    if attempt >= attempts:
                        bt.logging.error(f"Metagraph sync failed after {attempts} attempts: {ex}")
                        raise
                    bt.logging.warning(
                        f"Metagraph sync attempt {attempt}/{attempts} failed ({ex}); "
                        f"refreshing subtensor and retrying in {delay:.0f}s"
                    )
                    try:
                        self.subtensor = bt.Subtensor(self.config.subtensor.chain_endpoint)
                    except Exception as re:
                        bt.logging.warning(f"Subtensor refresh failed (will retry with existing): {re}")
                    time.sleep(delay)
                    delay = min(delay * 2, 30.0)

        def resync_metagraph(self):
            """Resyncs the metagraph and updates hotkeys and scores."""
            bt.logging.trace("resync_metagraph()")
            # Preferred path: fetch+decode in the metagraph sync worker process
            # and swap the returned object in (replace-don't-mutate also makes
            # `previous_metagraph` a free reference instead of a deepcopy).
            # Any worker failure falls back to the legacy in-process sync.
            _new_mg = None
            _worker = getattr(self, '_mg_worker', None)
            if _worker is not None:
                _new_mg = _worker.sync()
                if _new_mg is None:
                    bt.logging.warning("Metagraph worker sync failed — falling back to in-process sync")
            if _new_mg is not None:
                previous_metagraph = self.metagraph
                # Worker ships the metagraph with .subtensor stripped (websocket
                # is unpicklable) — reattach ours so the object is functionally
                # identical to an in-process-synced one.
                try:
                    _new_mg.subtensor = self.subtensor
                except Exception:
                    pass
                self.metagraph = _new_mg
                self.uid_coldkeys = [str(ck) for ck in getattr(self.metagraph, 'coldkeys', [])]
            else:
                previous_metagraph = copy.deepcopy(self.metagraph)
                bt.logging.debug("Syncing metagraph...")
                self._sync_metagraph_with_retry()
            # Compare the FULL hotkey list, not just its length. A burned_register
            # SWAP (a UID deregistered + a new miner taking its slot) keeps the count
            # at max_uids and, if the incoming miner hasn't served its axon yet, leaves
            # axons unchanged too — so a length+axons check early-returns and SKIPS the
            # deregistration path below (handle_deregistration → refund old proxy + pop;
            # ensure_wallets → create the new owner's proxy; register_wallet → link/load
            # signer). That left a reused-slot's new owner with no proxy (settlements
            # failed with "no loaded signer"). Detect any hotkey change so the proxy is
            # rotated on every dereg, incl. slot swaps.
            if previous_metagraph.axons == self.metagraph.axons and list(self.hotkeys) == list(self.metagraph.hotkeys):
                bt.logging.debug("No axon or hotkey changes!")
                # Re-register benchmark buckets even when the metagraph is unchanged,
                # so a gradient server restart self-heals within one resync cycle.
                _gtx = getattr(self, '_gentrx', None)
                if _gtx is not None:
                    for bm in self.benchmark_agents:
                        bkt = bm.get('gentrx_bucket')
                        if bkt:
                            ok = _gtx.register_benchmark_bucket(bm['uid'], bkt)
                            if ok:
                                gtx_log.debug("re-registered benchmark bucket: uid=%d", bm['uid'])
                            else:
                                gtx_log.warning("failed to re-register benchmark bucket: uid=%d", bm['uid'])
                return

            bt.logging.info(
                "Metagraph updated, re-syncing hotkeys, dendrite pool and moving averages"
            )
            for uid, hotkey in enumerate(self.hotkeys):
                if uid < len(self.metagraph.hotkeys) and hotkey != self.metagraph.hotkeys[uid]:
                    # Pass the departing miner's coldkey (pre-sync metagraph) so the
                    # proxy refund can find an on-disk proxy that isn't in the live
                    # runtime maps (not persisted across restarts).
                    _old_ck = (
                        previous_metagraph.coldkeys[uid]
                        if uid < len(previous_metagraph.coldkeys)
                        else None
                    )
                    self.handle_deregistration(uid, _old_ck)

            old_metagraph_size = len(self.hotkeys)
            new_metagraph_size = len(self.metagraph.hotkeys)
            if old_metagraph_size != new_metagraph_size:
                bt.logging.info(f"Metagraph size changed: {old_metagraph_size} -> {new_metagraph_size}")
                # `super().__init__` calls sync() → resync_metagraph() before `self.engine`
                # gets assigned in the subclass init body. During that first pass there is
                # nothing for the engine to resize yet, so skip the engine hook safely.
                if hasattr(self, 'engine'):
                    self.engine.on_resync_metagraph(old_metagraph_size, new_metagraph_size)

                # Expand per-UID dicts to cover any UIDs not yet present (new network
                # registrations, or holes left after benchmark shifting above).
                _bc = self.simulation.book_count
                # Engine's actual traded book-id set (root excluded -> [1..128]) so
                # new UIDs key identically to the engine's own structure init. The
                # first resync (super().__init__ -> sync() before self.engine exists)
                # falls back to 0-based range; those defaults are overwritten once the
                # engine initializes structures from its real book_ids.
                _bids = (self.engine.book_ids
                         if getattr(self, 'engine', None) is not None
                         else list(range(self.simulation.book_count)))
                _kappa_default = {
                    'books': {b: None for b in _bids},
                    'books_weighted': {b: None for b in _bids},
                    'total': None, 'average': None, 'median': None,
                    'normalized_average': 0.0, 'normalized_median': 0.0,
                    'normalized_total': 0.0,
                    'activity_weighted_normalized_median': 0.0,
                    'penalty': 0.0, 'score': 0.0,
                }
                for _uid in range(self.effective_max_uids):
                    if _uid not in self.miner_stats:
                        self.miner_stats[_uid] = {
                            'requests': 0, 'timeouts': 0, 'failures': 0,
                            'rejections': 0, 'call_time': [],
                        }
                    if _uid not in self.activity_factors:
                        self.activity_factors[_uid] = {b: 0.0 for b in _bids}
                    if _uid not in self.pnl_factors:
                        self.pnl_factors[_uid] = {b: 1.0 for b in _bids}
                    if _uid not in self.kappa_values:
                        self.kappa_values[_uid] = dict(_kappa_default)
                        self.kappa_values[_uid]['books'] = {b: None for b in _bids}
                        self.kappa_values[_uid]['books_weighted'] = {b: None for b in _bids}
                    if _uid not in self.unnormalized_scores:
                        self.unnormalized_scores[_uid] = 0.0
                    if _uid not in self.initial_balances:
                        self.initial_balances[_uid] = {
                            b: {'BASE': None, 'QUOTE': None, 'WEALTH': None}
                            for b in _bids
                        }
                    if _uid not in self.initial_balances_published:
                        self.initial_balances_published[_uid] = False
                    if _uid not in self.inventory_history:
                        self.inventory_history[_uid] = {}
                    if _uid not in self.recent_miner_trades:
                        self.recent_miner_trades[_uid] = {b: [] for b in _bids}

            self.hotkeys = copy.deepcopy(self.metagraph.hotkeys)
            bt.logging.success(f"Metagraph resync complete: {len(self.hotkeys)} network hotkeys")
            # Create proxy wallets for any newly registered UIDs and refresh
            # executor uid→coldkey maps.  Must run after hotkeys is updated.
            if hasattr(self.engine, 'on_metagraph_synced'):
                self.engine.on_metagraph_synced(self.metagraph)

            # Re-register benchmark buckets after every resync so that a gradient
            # server restart self-heals without requiring a validator restart.
            _gtx = getattr(self, '_gentrx', None)
            if _gtx is not None:
                for bm in self.benchmark_agents:
                    bkt = bm.get('gentrx_bucket')
                    if bkt:
                        _gtx.register_benchmark_bucket(bm['uid'], bkt)

            # Re-register benchmark buckets after every resync so that a gradient
            # server restart self-heals without requiring a validator restart.
            _gtx = getattr(self, '_gentrx', None)
            if _gtx is not None:
                for bm in self.benchmark_agents:
                    bkt = bm.get('gentrx_bucket')
                    if bkt:
                        _gtx.register_benchmark_bucket(bm['uid'], bkt)

        async def _maintain(self) -> None:
            """
            Executes metagraph sync and maintenance operations asynchronously.

            Actions:
                - Marks the validator as in maintenance mode.
                - Runs synchronous maintenance work in an executor thread.
                - Logs timing and reports issues via PagerDuty.

            Returns:
                None
            """
            try:
                self.maintaining = True
                # Full chain sync (metagraph resync + set_weights check) only every
                # METAGRAPH_SYNC_EVERY-th firing: the metagraph scale-decode is a
                # 3-4s GIL burst that lands on some round's receive every interval,
                # and 26s freshness buys nothing (weights_rate_limit is ~72min,
                # dereg/axon changes tolerate ~2min). Simulator health check +
                # core re-pin still run EVERY firing (sim-death detection stays
                # at interval latency).
                self._maintain_count = getattr(self, '_maintain_count', 0) + 1
                _sync_every = max(1, int(os.environ.get("METAGRAPH_SYNC_EVERY", "4")))
                do_sync = (self._maintain_count % _sync_every) == 1 or _sync_every == 1
                if do_sync:
                    bt.logging.info(f"Synchronizing at Step {self.step}...")
                else:
                    bt.logging.debug(
                        f"Maintenance health check at Step {self.step} "
                        f"(sync {self._maintain_count % _sync_every}/{_sync_every})"
                    )
                start = time.time()
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(
                    self.maintenance_executor,
                    self._sync_and_check,
                    do_sync
                )
                if do_sync:
                    bt.logging.info(f"Synchronized ({time.time()-start:.4f}s)")
                    if getattr(self, "_sync_failing", False) and not self.chain_offline:
                        self._sync_failing = False
                        # The resolve is a blocking HTTP call: off the event loop.
                        await loop.run_in_executor(
                            self.maintenance_executor, self.resolve_chain_page, self._sync_dedup_key())

            except Exception as ex:
                # One incident per run of failed syncs: each failure updates it, the first sync after them resolves it.
                self._sync_failing = True
                self.pagerduty_alert(f"Failed to sync: {ex}", details={"trace": traceback.format_exc()},
                                     dedup_key=self._sync_dedup_key())
            finally:
                self.maintaining = False

        async def _deliver_gentrx_assignments(self, assignments: dict) -> None:
            """Build delivery list from assignments and call deliver_gentrx."""
            try:
                from taos.im.protocol.gentrx import GenTRXAssignment

                my_hotkey = self.wallet.hotkey.ss58_address
                try:
                    my_uid = self.metagraph.hotkeys.index(my_hotkey)
                except ValueError:
                    my_uid = -1
                deliveries = []
                for uid, assignment in assignments.items():
                    if uid >= len(self.metagraph.axons):
                        bm_idx = uid - self.benchmark_start_uid
                        if bm_idx < 0 or bm_idx >= len(self.benchmark_agents):
                            continue
                        axon = self.benchmark_agents[bm_idx]['axon']
                    else:
                        axon = self.metagraph.axons[uid]
                    if axon.hotkey == my_hotkey:
                        continue
                    if axon.ip == "0.0.0.0" or axon.port == 0:
                        continue
                    try:
                        deliveries.append((
                            uid,
                            axon,
                            GenTRXAssignment(
                                round=assignment.get("round", 0),
                                model_version=assignment.get("model_version", 0),
                                books=assignment.get("books", []),
                                ts_start=assignment.get("ts_start", 0),
                                ts_end=assignment.get("ts_end", 0),
                                data=assignment.get("data", []),
                                data_source=assignment.get("data_source", "s3"),
                                bucket_prefix=assignment.get("bucket_prefix", ""),
                                data_endpoint=assignment.get("data_endpoint", ""),
                                data_bucket=assignment.get("data_bucket", ""),
                                data_access_key=assignment.get("data_access_key", ""),
                                data_secret_key=assignment.get("data_secret_key", ""),
                                validator_uid=my_uid,
                                advice=assignment.get("advice", {}),
                            ),
                        ))
                    except Exception as exc:
                        import traceback
                        gtx_log.warning(f"build assignment for uid {uid} failed: {exc}")
                        gtx_log.warning(traceback.format_exc())

                if not deliveries:
                    return

                round_id = next(iter(assignments.values())).get("round", "?")
                gtx_log.info(f"round={round_id}: delivering to uids={[u for u,_,_ in deliveries]}")
                # One atomic send to ALL miners (never chunked), but never
                # overlapping a state-update query: the lock is held by
                # forward() for its query window and by us for the delivery.
                async with self.miner_net_lock:
                    await deliver_gentrx(self, deliveries)
            except Exception as exc:
                gtx_log.error(f"delivery failed: {exc}")
                import traceback
                gtx_log.error(traceback.format_exc())

        def _read_block_count(self) -> int:
            """Parse the simulation blockCount from the XML config (root attribute).

            Read straight from the XML, not self.simulation, because core allocation
            runs before the engine loads the config. Sizing the sim core slice to
            blockCount means bumping blockCount in the XML scales the pin automatically.
            Returns 0 on any error or when SIM_CORE_PIN=0 (→ no pinning; sim floats).
            """
            if os.environ.get("SIM_CORE_PIN", "1") == "0":
                return 0
            # Observe / exchange mode has no simulation config → nothing to pin.
            # Bail silently instead of warning (config.simulation is None there).
            sim_cfg = getattr(self.config, "simulation", None)
            xml_path = getattr(sim_cfg, "xml_config", None) if sim_cfg else None
            if not xml_path:
                return 0
            try:
                import xml.etree.ElementTree as ET

                root = ET.parse(xml_path).getroot()
                return int(root.attrib["blockCount"])
            except Exception as ex:
                bt.logging.warning(f"_read_block_count: could not read blockCount ({ex}); sim will not be pinned")
                return 0

        def _pin_simulator(self) -> None:
            """Pin the C++ simulator process to its dedicated core slice.

            The simulator is a separate pm2 process launched with no affinity, so its
            worker threads otherwise float across the reward/save cores and starve the
            next-state handshake on scoring rounds. Bind it to self.sim_cores (disjoint
            from reward+save) to fix that. Best-effort + idempotent: re-run each
            maintenance cycle to catch simulator restarts.
            """
            sim_cores = getattr(self, "sim_cores", None)
            if not sim_cores:
                return
            try:
                import psutil

                target = set(sim_cores)
                for proc in psutil.process_iter(["pid", "name", "cmdline"]):
                    try:
                        # Match the actual simulator binary only — NOT `htop -f taosim`
                        # (the run_validator monitor) or anything else that merely
                        # references taosim in its args.
                        name = proc.info.get("name") or ""
                        cmdline = proc.info.get("cmdline") or []
                        exe = cmdline[0] if cmdline else ""
                        if name != "taosim" and os.path.basename(exe) != "taosim":
                            continue
                        if set(proc.cpu_affinity()) == target:
                            continue
                        proc.cpu_affinity(sim_cores)
                        bt.logging.info(f"Pinned simulator (pid {proc.info['pid']}) to cores: {sim_cores}")
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
            except Exception as ex:
                bt.logging.warning(f"_pin_simulator: {ex}")

        def _sync_and_check(self, do_sync: bool = True):
            """
            Performs synchronous metagraph maintenance and simulator health checks.

            Steps:
                - Runs Bittensor sync (without saving state) when do_sync is True.
                - Verifies simulator health.
                - Restarts simulator if unhealthy.

            Returns:
                None
            """
            if do_sync and self.chain_offline:
                # Offline since the start: one attempt at both connections; online only when both answer, so a
                # flapping chain cannot leave the maintenance connection missing.
                ok, maintenance = self.reconnect_chain(
                    make_extra=lambda: bt.Subtensor(self.config.subtensor.chain_endpoint))
                if ok:
                    self.maintenance_subtensor = maintenance
                    self._patch_blocks_since_last_update(maintenance)
                else:
                    do_sync = False
            if do_sync and self.maintenance_subtensor is None:
                # Lost since: rebuilt here, and a failure surfaces as a failed sync.
                self.maintenance_subtensor = bt.Subtensor(self.config.subtensor.chain_endpoint)
                self._patch_blocks_since_last_update(self.maintenance_subtensor)
            if do_sync:
                # Use a dedicated subtensor connection so this thread doesn't
                # share a websocket with the chain data provider running concurrently.
                primary, self.subtensor = self.subtensor, self.maintenance_subtensor
                try:
                    self.sync(save_state=False)
                finally:
                    self.subtensor = primary
            if _simulator_restart_is_held(self.simulation_failed_at, self.last_state_time):
                bt.logging.error("The simulation stopped on a failed realization; the simulator is left stopped "
                                 "until it is relaunched.")
            elif not check_simulator(self):
                restart_simulator(self)
            # Re-pin the simulator each cycle (also re-applies after a restart above).
            self._pin_simulator()

        def maintain(self) -> None:
            """
            Schedules asynchronous maintenance work from the maintenance thread.

            Behavior:
                - Ensures maintenance is not already running.
                - Triggers only at specific simulation timestamps.
                - Sends a coroutine to the main event loop thread-safely.

            Returns:
                None
            """
            # Offset +3e9 (was +2e9): reward fires at +0 and completes ~2 rounds
            # later, releasing _reward_lock — reporting serialize, save queueing
            # and the mvtrx push all burst right then. +2 put the metagraph
            # scale-decode inside that same post-reward herd; +3 is the free slot
            # between the herd and the +4 save trigger. Same 1-interval cadence.
            if not self.maintaining and self.last_state and self.last_state.timestamp % self.config.scoring.interval == 3_000_000_000:
                bt.logging.debug(f"[MAINT] Scheduling from thread: {threading.current_thread().name}")
                bt.logging.debug(f"[MAINT] Main loop ID: {id(self.main_loop)}, Current loop ID: {id(asyncio.get_event_loop())}")
                self.main_loop.call_soon_threadsafe(lambda: self.main_loop.create_task(self._maintain()))

        def _prepare_reporting_data(self):
            from taos.im.validator.debeta import capture_floor_stats, capture_settle_by_class, capture_settle_counts
            from taos.im.validator.reward import class_map
            from taos.im.validator.fundamental import reported as reported_fundamental
            from taos.im.validator.recent_trades import newest_per_uid
            from taos.im.validator import levers
            start = time.time()
            # The fundamental the metrics publish is the one the reported state carried to miners.
            fundamental_price = reported_fundamental(
                getattr(self.last_state, 'books', None), self.fundamental_price)

            book_count = self.simulation.book_count
            bt.logging.debug("Computing realized P&L totals...")
            pnl_start = time.time()
            total_realized_pnl = {}
            realized_pnl_by_book = {}

            # Read from the incrementally-maintained running totals instead of
            # re-summing realized_pnl_history[uid][ts][book_id] every call. The
            # sum is O(N*T*B) (uids x timestamps x books) and
            # this function runs under _reward_lock, blocking every subsequent
            # _reward for its duration. The running totals are kept in sync by
            # trade.py:_apply_pnl_delta on write/delete/prune and rebuilt on
            # startup + sim-restart by persistence.bootstrap_pnl_totals — so
            # this is byte-identical to the full sum but constant-time per UID.
            _pnl_by_book = self.agent_pnl_by_book
            _pnl_total = self.agent_pnl_total
            for uid in self.realized_pnl_history.keys():
                book_totals_dict = _pnl_by_book.get(uid, {})
                realized_pnl_by_book[uid] = {
                    book_id: book_totals_dict.get(book_id, 0.0) for book_id in self.engine.book_ids
                }
                total_realized_pnl[uid] = _pnl_total.get(uid, 0.0)

            bt.logging.debug(f"Computed realized P&L totals ({time.time()-pnl_start:.4f}s)")

            bt.logging.debug("Building minimal inventory...")
            inv_start = time.time()
            minimal_inventory = report_inventory(self)
            bt.logging.debug(f"Built minimal inventory ({time.time()-inv_start:.4f}s)")

            bt.logging.debug("Serializing volume sums...")
            serialize_start = time.time()

            # Send nested {uid: {book_id: vol}} directly. msgpack packs int keys
            # and the reporting side unpacks with strict_map_key=False, so the
            # previous flatten to "uid:book_id" strings here (6 dicts x ~N*B
            # f-string builds) and matching split() back in the report subprocess
            # was pure round-trip overhead on the reward-lock-held prep path.
            # The two-level copy snapshots the live defaultdicts for thread-safe
            # msgpack packing (same concurrency profile as the old flatten).
            def _nested_snapshot(d):
                return {uid: dict(books) for uid, books in d.items()}

            volume_sums_flat = _nested_snapshot(self.volume_sums)
            maker_volume_sums_flat = _nested_snapshot(self.maker_volume_sums)
            taker_volume_sums_flat = _nested_snapshot(self.taker_volume_sums)
            self_volume_sums_flat = _nested_snapshot(self.self_volume_sums)
            fee_sums_flat = _nested_snapshot(getattr(self, 'fee_sums', {}))
            roundtrip_volume_sums_flat = _nested_snapshot(self.roundtrip_volume_sums)

            # De-beta (P8) trading score for the reporting snapshot as a compact {uid: score} map: the one the scoring
            # of this boundary paid, recomputed here only when main did not adopt it. {} when disabled/warming.
            debeta_scores_flat, _class_summary, _class_details = debeta_for_report(self, self.last_state.timestamp)

            bt.logging.debug(f"Serialized volume sums ({time.time()-serialize_start:.4f}s)")

            bt.logging.debug("Building metagraph data...")
            meta_start = time.time()
            metagraph_data = {
                'hotkeys': [str(hk) for hk in self.metagraph.hotkeys],
                'coldkeys': [str(ck) for ck in self.metagraph.coldkeys] if hasattr(self.metagraph, 'coldkeys') else [],
                'stake': self.metagraph.stake.tolist(),
                'trust': self.metagraph.trust.tolist() if hasattr(self.metagraph, 'trust') else [],
                'consensus': self.metagraph.consensus.tolist(),
                'incentive': self.metagraph.incentive.tolist(),
                'emission': self.metagraph.emission.tolist(),
                'validator_trust': self.metagraph.validator_trust.tolist(),
                'validator_permit': self.metagraph.validator_permit.tolist() if hasattr(self.metagraph, 'validator_permit') else [],
                'dividends': self.metagraph.dividends.tolist(),
                'active': self.metagraph.active.tolist(),
                'last_update': self.metagraph.last_update.tolist(),
                'axon_ips': [str(getattr(ax, 'ip', '')) for ax in self.metagraph.axons] if hasattr(self.metagraph, 'axons') else [],
                'axon_ports': [int(getattr(ax, 'port', 0)) for ax in self.metagraph.axons] if hasattr(self.metagraph, 'axons') else [],
            }
            bt.logging.debug(f"Built metagraph data ({time.time()-meta_start:.4f}s)")

            bt.logging.debug("Building recent trades...")
            trades_start = time.time()
            recent_trades = {
                bookId: [t.model_dump() for t in trades[-25:]]
                for bookId, trades in self.recent_trades.items()
            }

            # each miner's newest trades across its books for the dashboard's table, and every book's newest fee rates
            recent_miner_trades, recent_fee_rates = newest_per_uid(self.recent_miner_trades)
            bt.logging.debug(f"Built minimal recent trades ({time.time()-trades_start:.4f}s)")

            def _cap_notices_per_book(notices, per_book=20):
                _NOTICE_TYPES = frozenset({
                    'EVENT_TRADE', 'ET',
                    'RDPOL', 'ERDPOL', 'RESPONSE_DISTRIBUTED_PLACE_ORDER_LIMIT', 'ERROR_RESPONSE_DISTRIBUTED_PLACE_ORDER_LIMIT',
                    'RDPOM', 'ERDPOM', 'RESPONSE_DISTRIBUTED_PLACE_ORDER_MARKET', 'ERROR_RESPONSE_DISTRIBUTED_PLACE_ORDER_MARKET',
                    'RDCO', 'ERDCO', 'RESPONSE_DISTRIBUTED_CANCEL_ORDERS', 'ERROR_RESPONSE_DISTRIBUTED_CANCEL_ORDERS',
                    'ERDRO', 'ERROR_RESPONSE_DISTRIBUTED_REPLACE_ORDER',
                })
                by_book: dict = {}
                for n in notices:
                    if n.get('y') not in _NOTICE_TYPES:
                        continue
                    bk = n.get('b') or n.get('bookId') or 0
                    by_book.setdefault(bk, []).append(n)
                return [n for ns in by_book.values() for n in ns[-per_book:]]

            bt.logging.debug("Building minimal state...")
            state_start = time.time()
            minimal_state = {
                'accounts': self.last_state.accounts,
                'pools': self.last_state.pools,
                'books': {
                    bookId: {
                        'b': book['b'][:5] if book['b'] else [],
                        'a': book['a'][:5] if book['a'] else [],
                        # Include all event types (orders, fills, cancels, chain events)
                        # not just fills — required for the full L3 stream in the data service.
                        'e': (book.get('e') or [])[-50:],
                        'r': book.get('r', book.get('mtr', 0.0))
                    }
                    for bookId, book in self.last_state.books.items()
                },
                'notices': {
                    uid: _cap_notices_per_book(notices)
                    for uid, notices in self.last_state.notices.items()
                }
            }
            bt.logging.debug(f"Built minimal state ({time.time()-state_start:.4f}s)")

            bt.logging.debug("Building position summary...")
            pos_start = time.time()
            open_positions = {
                uid: {
                    book_id: {
                        'longs_count': len(pos['longs']),
                        'shorts_count': len(pos['shorts'])
                    }
                    for book_id, pos in books.items()
                }
                for uid, books in self.open_positions.items()
            }
            bt.logging.debug(f"Built position summary ({time.time()-pos_start:.4f}s)")

            bt.logging.debug("Assembling final data structure...")
            final_start = time.time()

            from taos.im.validator.forward import admission_drops_payload
            _dcfg = getattr(self.config.scoring, 'debeta', None)
            data = {
                'metagraph_data': metagraph_data,
                # Per-book de-beta accumulators for the opt-in book gauges: the reporting child has
                # no access to validator state, so absent these keys its gauge block reads None
                # forever and evicts every series.
                'debeta_capture_buy_sums': getattr(self, 'capture_buy_sums', {}) or {},
                'debeta_capture_sell_sums': getattr(self, 'capture_sell_sums', {}) or {},
                'debeta_alphas_by_book': getattr(self, 'debeta_alphas_by_book', {}) or {},
                # Scoring-service health (parity matches/mismatches, re-INITs, tee drops, suspension) for
                # the validator gauges: a re-INIT storm truncates the de-beta window, and these show it.
                'scoring_shadow': (
                    {**self._scoring_shadow.health(), **legs_health(self)}
                    if getattr(self, '_scoring_shadow', None) is not None else None
                ),
                # A run change that was not applied leaves stamps ahead of the clock; the gauge says so.
                'history_clock': _history_clock_health(self),
                # The queued (interface or API) orders drained, as totals of every drain.
                'queued_orders': queued_orders.health(getattr(self, 'engine', None)),
                # What the price band cut and refused, as totals.
                'price_band': price_band.health(getattr(self, 'engine', None)),
                # The exchange engine's round timed by phase, per chain block.
                'exchange_phases': exchange_phases.health(getattr(self, 'engine', None)),
                # Exchange settlement counters for the validator gauges.
                'exchange_settlement': (
                    self.engine.settlement_health()
                    if callable(getattr(getattr(self, 'engine', None), 'settlement_health', None)) else None
                ),
                'simulation': self.simulation.model_dump(),
                'last_state': minimal_state,
                'simulation_timestamp': self.simulation_timestamp,
                'step': self.step,
                # this round's instructions dropped at admission, with their reasons
                'admission_drops': admission_drops_payload(self),
                'step_rates': list(self.step_rates[-100:]),
                'round_gaps': list(self.round_gaps[-100:]),
                'query_waits': list(self.query_waits[-100:]),
                # the late-answer queue's last round (neuron.query_window); empty with the window off
                'query_queue': dict(getattr(self, 'query_queue', None) or {}),
                'reward_gate_waits': list(self.reward_gate_waits[-100:]),
                'accounting_times': list(self.accounting_times[-100:]),
                'service_accounting_times': list(self.service_accounting_times[-100:]),
                'fundamental_seed_sources': dict(getattr(self, 'fundamental_seed_sources', None) or {}),
                **fundamental_seed.report_fields(self),
                'pending_reward_tasks': self._pending_reward_tasks,
                'volume_sums': volume_sums_flat,
                'maker_volume_sums': maker_volume_sums_flat,
                'taker_volume_sums': taker_volume_sums_flat,
                'self_volume_sums': self_volume_sums_flat,
                'fee_sums': fee_sums_flat,
                'roundtrip_volume_sums': roundtrip_volume_sums_flat,
                'inventory_history': minimal_inventory,
                # The shared quote at each kept timestamp, on the exchange only (trade.py); the report counts it once.
                'inventory_quote': {uid: {ts: q for ts, q in rec.items() if ts in minimal_inventory.get(uid, {})}
                                    for uid, rec in (getattr(self, 'inventory_quote', None) or {}).items()},
                'total_realized_pnl': total_realized_pnl,
                'realized_pnl_by_book': realized_pnl_by_book,
                'book_count': book_count,
                'activity_factors': self.activity_factors,
                'debeta_class_summary': _class_summary,
                'debeta_class_details': _class_details,
                'debeta_carry': carry_for_report(self, self.last_state.timestamp),
                'capture_floor_stats': capture_floor_stats(getattr(self, 'debeta_capture_mid', None)),
                'capture_settle_by_class': capture_settle_by_class(
                    capture_settle_counts(getattr(self, 'debeta_capture_mid', None)), class_map(self)),
                'pnl_factors': self.pnl_factors,
                'kappa_values': self.kappa_values,
                'unnormalized_scores': self.unnormalized_scores,
                # Track-record EMA standing (post-smoothing trading score that actually drives
                # reward). Reported in place of raw kappa_score/combined_score so the dashboard
                # shows the smoothed standing, not the pre-EMA per-window value.
                'trading_score_ema': dict(getattr(self, '_trading_score_ema', {}) or {}),
                'debeta_scores': debeta_scores_flat,
                'scores': {i: score.item() for i, score in enumerate(self.scores)},
                'gentrx_scores': {i: score.item() for i, score in enumerate(self.gentrx_scores)},
                'gentrx_enabled': self._gentrx is not None,
                'gentrx_training': self._gentrx.get_training_stats() if self._gentrx is not None else {},
                'gentrx_client': self._gentrx.get_client_stats() if self._gentrx is not None else {},
                'gentrx_scores_detailed': self._gentrx.get_scores() if self._gentrx is not None else {},
                'gentrx_config': self._gentrx.get_config() if self._gentrx is not None else {},
                'miner_stats': self.miner_stats,
                'initial_balances': self.initial_balances,
                'initial_balances_published': self.initial_balances_published,
                'recent_trades': recent_trades,
                'recent_miner_trades': recent_miner_trades,
                'recent_fee_rates': recent_fee_rates,
                'open_positions': open_positions,
                'fundamental_price': fundamental_price,
                'shared_state_rewarding': self.shared_state_rewarding,
                'current_block': self.current_block,
                'uid': self.uid,
                'levers': levers.states() | levers.opt_in_states(),
                'reconciliation': dict(getattr(getattr(self, 'engine', None), '_pending_reconciliation', None) or {}),
                # Exchange engine: include chain-level events and delegates for the data service.
                # block_events feeds the L3 stream (StakeAdded/StakeRemoved etc.).
                # delegates feeds the Redis cache used for order-placement delegate defaults.
                'block_events': list((getattr(getattr(self, 'engine', None), '_last_chain_state', None) or {}).get('block_events', [])),
                'delegates':    dict((getattr(getattr(self, 'engine', None), '_last_chain_state', None) or {}).get('delegates', {})),
                'validator_config' : {
                    'observe': bool(getattr(getattr(self.config, 'neuron', None), 'observe', False)),
                    'scoring': {
                        'interval': self.config.scoring.interval,
                        'max_instructions_per_book': self.config.scoring.max_instructions_per_book,
                        'min_delay': self.config.scoring.min_delay,
                        'max_delay': self.config.scoring.max_delay,
                        'min_instruction_delay': self.config.scoring.min_instruction_delay,
                        'max_instruction_delay': self.config.scoring.max_instruction_delay,
                        'kappa_weight': self.config.scoring.kappa.weight,
                        'kappa_lookback': self.config.scoring.kappa.lookback,
                        'kappa_min_lookback': self.config.scoring.kappa.min_lookback,
                        'kappa_tau': self.config.scoring.kappa.tau,
                        'kappa_min_realized_observations': self.config.scoring.kappa.min_realized_observations,
                        'kappa_normalization_min': self.config.scoring.kappa.normalization_min,
                        'kappa_normalization_max': self.config.scoring.kappa.normalization_max,
                        'kappa_pnl_impact': self.config.scoring.kappa.pnl.impact,
                        'pnl_weight': self.config.scoring.pnl.weight,
                        'pnl_lookback': getattr(self.config.scoring.pnl, 'lookback', self.config.scoring.kappa.lookback),
                        'gentrx_simulation_share': getattr(getattr(self.config.scoring, 'gentrx', None), 'simulation_share', 0.0) or 0.0,
                        'pnl_normalization_min_daily_return': self.config.scoring.pnl.normalization.min_daily_return,
                        'pnl_normalization_max_daily_return': self.config.scoring.pnl.normalization.max_daily_return,
                        'activity_impact': self.config.scoring.activity.impact,
                        'activity_trade_volume_sampling_interval': self.config.scoring.activity.trade_volume_sampling_interval,
                        'activity_trade_volume_assessment_period': self.config.scoring.activity.trade_volume_assessment_period,
                        'activity_decay_grace_period': self.config.scoring.activity.decay_grace_period,
                        'activity_decay_rate': self.config.scoring.activity.decay_rate,
                        'activity_capital_turnover_cap': self.config.scoring.activity.capital_turnover_cap,
                        'activity_max_volume': self.config.scoring.activity.capital_turnover_cap * self.simulation.miner_wealth,
                        # De-beta (P8): the whitelist above predates it, so none of these reached the
                        # neuron_info labels and the dashboards' Scoring Config table could not show
                        # the parameters that will actually drive emissions under 0.6.1.
                        'debeta_weight': float(debeta_dial(_dcfg, 'weight')),
                        'debeta_w_make': debeta_dial(_dcfg, 'w_make'),
                        'debeta_floor_scale': debeta_dial(_dcfg, 'floor_scale'),
                        'debeta_p11_strength': debeta_dial(_dcfg, 'p11_strength'),
                        'debeta_min_books': debeta_dial(_dcfg, 'min_books'),
                        'debeta_centered_window': debeta_dial(_dcfg, 'centered_window'),
                        # 0.6.3: the dials that decide pay on this release, so the Scoring Config table can show them
                        'debeta_making_basis': str(debeta_dial(_dcfg, 'making_basis')),
                        'debeta_making_horizon_s': debeta_dial(_dcfg, 'making_horizon_s'),
                        'debeta_s3_k': debeta_dial(_dcfg, 's3_k'),
                        'debeta_class_weights': str(debeta_dial(_dcfg, 'class_weights')),
                        'debeta_skill_min_books_share': debeta_dial(_dcfg, 'skill_min_books_share'),
                        'debeta_skill_hurdle_bps': debeta_dial(_dcfg, 'skill_hurdle_bps'),
                        'debeta_making_fee_weight': float(debeta_dial(_dcfg, 'making_fee_weight')),
                        'debeta_skill_fee_weight': float(debeta_dial(_dcfg, 'skill_fee_weight')),
                        'debeta_capture_market_votes': int(debeta_dial(_dcfg, 'capture_market_votes')),
                        'debeta_skill_share_ema': int(debeta_dial(_dcfg, 'skill_share_ema')),
                        # 0.6.6: the skill leg's mark and the alternative published beside it
                        'debeta_mark_mode': str(debeta_dial(_dcfg, 'mark_mode')),
                        'debeta_making_otr_threshold': float(debeta_dial(_dcfg, 'making_otr_threshold')),
                        'debeta_making_otr_power': float(debeta_dial(_dcfg, 'making_otr_power')),
                        'debeta_mark_mode_alt': str(debeta_dial(_dcfg, 'mark_mode_alt')),
                        'debeta_fill_charge': str(debeta_dial(_dcfg, 'fill_charge')),
                        'debeta_seam_split': int(debeta_dial(_dcfg, 'seam_split')),
                        'debeta_charge_ref': str(debeta_dial(_dcfg, 'charge_ref')),
                        # the scoring rules that switch on with the four classes of 96 books, the block rule's window
                        # and netting, and the two marks published beside the paid one, so the Scoring Config table
                        # and the release watches read the dials that pay
                        'debeta_making_quality_floor': float(debeta_dial(_dcfg, 'making_quality_floor')),
                        'debeta_skill_min_t': float(debeta_dial(_dcfg, 'skill_min_t')),
                        'debeta_skill_shrink': str(debeta_dial(_dcfg, 'skill_shrink')),
                        'debeta_block_window_s': float(debeta_dial(_dcfg, 'block_window_s') or 0.0),
                        'debeta_block_netting': str(debeta_dial(_dcfg, 'block_netting')),
                        'debeta_mark_closeout': str(debeta_dial(_dcfg, 'mark_closeout')),
                        'debeta_mark_floor_k': float(debeta_dial(_dcfg, 'mark_floor_k') or 0.0),
                        # the synchronous-block rule's bar and window, published as gauges
                        'debeta_block_min_uids': int(debeta_dial(_dcfg, 'block_min_uids') or 0),
                        'debeta_block_min_notional': float(debeta_dial(_dcfg, 'block_min_notional') or 0.0),
                        'debeta_block_impact_window_s': float(debeta_dial(_dcfg, 'block_impact_window_s') or 0.0),
                        'venue_share': float(getattr(self.config.scoring, 'venue_share', 0.0) or 0.0),
                        # 0.6.6: the conjunction's band per class and its size gate
                        'debeta_conjunction_bounds': str(debeta_dial(_dcfg, 'conjunction_bounds')),
                        'debeta_conjunction_min_size_frac': float(debeta_dial(_dcfg, 'conjunction_min_size_frac')),
                    }
                }
            }

            bt.logging.debug(f"Assembled final structure ({time.time()-final_start:.4f}s)")

            # One-line prep breakdown at INFO (sections run sequentially, so each
            # duration is next_start - this_start) so the dominant contributor to
            # prep is visible without enabling DEBUG. Cheap; ~1 line per report.
            bt.logging.info(
                "Reporting prep breakdown (s): "
                f"fund={pnl_start-start:.2f} "
                f"pnl={inv_start-pnl_start:.2f} inv={serialize_start-inv_start:.2f} "
                f"volser={meta_start-serialize_start:.2f} meta={trades_start-meta_start:.2f} "
                f"trades={state_start-trades_start:.2f} state={pos_start-state_start:.2f} "
                f"pos={final_start-pos_start:.2f} final={time.time()-final_start:.2f}"
            )

            return data

        async def _report(self):
            if self._reporting:
                bt.logging.warning(f"Previous reporting still in progress, skipping step {self.step}")
                return

            if self.reporting_process.poll() is not None:
                bt.logging.error(f"Reporting service died with exit code {self.reporting_process.returncode}")
                bt.logging.error("Attempting to restart reporting service...")
                self._start_reporting_service()
                if self.reporting_process.poll() is not None:
                    self.pagerduty_alert("Failed to restart reporting service")
                    return

            self._reporting = True
            reporting_step = self.step
            bt.logging.info(f"Starting Reporting at step {reporting_step}...")
            start = time.time()
            try:
                drain_start = time.time()
                drained = 0
                while True:
                    try:
                        await asyncio.wait_for(
                            asyncio.get_event_loop().run_in_executor(
                                self.reporting_ipc_executor,
                                lambda: self.reporting_response_queue.receive(timeout=0.001)
                            ),
                            timeout=0.05
                        )
                        drained += 1
                    except (posix_ipc.BusyError, asyncio.TimeoutError):
                        break

                if drained > 0:
                    bt.logging.warning(f"Drained {drained} stale messages from reporting response queue ({time.time()-drain_start:.4f}s)")

                prep_start = time.time()
                async with self._reward_lock:
                    loop = asyncio.get_event_loop()
                    data = await loop.run_in_executor(
                        self.reporting_ipc_executor,
                        self._prepare_reporting_data
                    )
                prep_time = time.time() - prep_start
                published_step = data.get('step') if isinstance(data, dict) else None
                bt.logging.info(f"Prepared reporting data ({prep_time:.4f}s)")

                serialize_start = time.time()

                def _pack_report_chunked():
                    # Byte-identical to msgpack.packb(data, use_bin_type=True), sliced into per-subtree pack() calls
                    # (persistence._stream_pack) so packing the report can't hold the GIL solid against the event
                    # loop; the parts built for this report, and in simulation mode the state, go without a copy.
                    from taos.im.validator import levers
                    from taos.im.validator.persistence import REPORT_UNSHARED, pack_report
                    _exchange = getattr(self.engine, 'mode', None) == 'exchange'
                    _state = frozenset() if _exchange else frozenset({'last_state'})
                    # turned off at runtime (levers.py), every part is copied
                    unshared = (REPORT_UNSHARED | _state) if levers.enabled('pack_shared') else frozenset()
                    return pack_report(data, unshared)

                data_bytes = await asyncio.get_event_loop().run_in_executor(
                    self.reporting_ipc_executor,
                    _pack_report_chunked
                )
                serialize_time = time.time() - serialize_start
                data_mb = len(data_bytes) / 1024 / 1024
                bt.logging.info(f"Reporting data: {data_mb:.2f} MB (prep={prep_time:.4f}s, serialize={serialize_time:.4f}s)")

                write_start = time.time()
                write_success = await self._write_ipc_nonblocking(
                    self.reporting_request_mem,
                    self.reporting_request_queue,
                    data_bytes,
                    "Reporting",
                    self.reporting_ipc_executor
                )

                if not write_success:
                    self.pagerduty_alert("Failed to write reporting data")
                    return

                bt.logging.info(f"Wrote reporting data ({time.time()-write_start:.4f}s)")

                await asyncio.get_event_loop().run_in_executor(
                    self.reporting_ipc_executor,
                    self.reporting_request_queue.send,
                    b'publish'
                )

                receive_start = time.time()
                max_wait = 120.0
                elapsed = 0
                message = None
                poll_count = 0
                loop = asyncio.get_event_loop()
                while elapsed < max_wait:
                    poll_count += 1
                    try:
                        # Offload the blocking queue receive to the reporting IPC
                        # executor so the main event loop stays free while the
                        # (separate) reporting process applies its metric updates.
                        # A synchronous receive() on the loop blocks every other
                        # coroutine — including handle_state for incoming simulator
                        # ticks — for the full 30-60s a report takes, inflating
                        # "State update handled" time and causing miner-query
                        # timeouts. The prior form yielded only ~0.001s every 10
                        # polls, leaving the loop ~99% starved for the report's
                        # duration.
                        message, _ = await loop.run_in_executor(
                            self.reporting_ipc_executor,
                            lambda: self.reporting_response_queue.receive(timeout=0.5)
                        )
                        bt.logging.info(f"Received reporting response after {poll_count} polls ({time.time()-receive_start:.4f}s)")
                        break
                    except posix_ipc.BusyError:
                        elapsed = time.time() - receive_start
                        if poll_count % 20 == 0:
                            bt.logging.debug(f"Still polling for reporting response ({elapsed:.1f}s, {poll_count} polls)")
                        continue
                else:
                    self.pagerduty_alert(f"Reporting response timeout after {max_wait}s")
                    return
                if message is None:
                    self.pagerduty_alert(f"Reporting response timeout after {max_wait}s")
                    return

                read_start = time.time()
                self.reporting_response_mem.seek(0)
                size_bytes = self.reporting_response_mem.read(8)
                data_size = struct.unpack('Q', size_bytes)[0]
                result_bytes = self.reporting_response_mem.read(data_size)
                result_mb = len(result_bytes) / 1024 / 1024
                time.time()
                result = msgpack.unpackb(result_bytes, raw=False, strict_map_key=False)
                bt.logging.info(f"Read reporting response data ({time.time()-read_start:.4f}s | {result_mb:.2f}MB)")
                # Reject a stale/mismatched response: under backlog the validator can
                # pick up a prior cycle's signal and read the wrong cycle's result from
                # shared memory. The subprocess echoes the step it processed; if it does
                # not match the step we published, discard rather than ingest stale stats.
                _resp_step = result.get('step') if isinstance(result, dict) else None
                if _resp_step is not None and published_step is not None and _resp_step != published_step:
                    bt.logging.warning(
                        f"Discarding stale reporting response: got step {_resp_step}, "
                        f"expected {published_step} (desync — not ingesting stale stats)"
                    )
                    return
                self.initial_balances_published = result['initial_balances_published']
                self.miner_stats = result['miner_stats']

            except Exception as e:
                # A report cut off by the validator's own shutdown is a stop, not a failure: cleanup() sets
                # _cleanup_done and closes the executors, and run_in_executor then raises this (as the listener).
                if getattr(self, '_cleanup_done', False) or "cannot schedule new futures after shutdown" in str(e):
                    bt.logging.info(f"Reporting at step {reporting_step} stopped by the shutdown ({e}).")
                else:
                    self.pagerduty_alert(f"Error sending to reporting service: {e}",
                                         details={"trace": traceback.format_exc()})
            finally:
                self._reporting = False
                bt.logging.info(f"Completed reporting for step {reporting_step} ({time.time() - start:.4f}s)")

        def report(self) -> None:
            if self.config.reporting.disabled or not self.last_state or self.last_state.timestamp % self.config.scoring.interval != 0:
                return
            if self._reporting:
                bt.logging.warning(f"Skipping reporting at step {self.step} — previous report still running.")
                return
            bt.logging.debug(f"[REPORT] Scheduling from thread: {threading.current_thread().name}")
            self.main_loop.call_soon_threadsafe(lambda: self.main_loop.create_task(self._report()))

        def _match_trade_fifo(self, uid: int, book_id: int, is_buy: bool, quantity: float,
                            price: float, fee: float, timestamp: int) -> tuple[float, float]:
            """FIFO matching including fee accounting."""
            return match_trade_fifo(self, uid, book_id, is_buy, quantity, price, fee, timestamp)


        def _update_trade_volumes(self, state: MarketSimulationStateUpdate):
            """Updates and maintains all trade volume tracking and position accounting structures."""
            update_trade_volumes(self, state)


        def should_block_queries(self) -> bool:
            """Block queries if reward is lagging."""
            if self._pending_reward_tasks >= 5:
                return True
            return False

        async def _reward(self, state: MarketSimulationStateUpdate):
            """
            Asynchronously perform the full reward computation pipeline.
            """
            with self._rewarding_lock:
                self._pending_reward_tasks += 1

            start_wait = time.time()
            rewarding_step = self.step
            try:
                async with self._reward_lock:
                    waited = time.time() - start_wait
                    self.reward_gate_waits.append(waited)
                    del self.reward_gate_waits[:-1000]
                    if waited > 0:
                        bt.logging.debug(f"Acquired reward lock after waiting {waited:.3f}s")

                    self.shared_state_rewarding = True

                    timestamp = state.timestamp
                    duration = duration_from_timestamp(timestamp)
                    bt.logging.info(f"Starting reward calculation for step {rewarding_step}...")
                    start = time.time()

                    try:
                        # The engine checkpointed the state before this one, which every structure is still at:
                        # keep the scoring state there for a resume to that checkpoint.
                        from taos.im.validator.checkpoint_snapshot import take_due_snapshot
                        await take_due_snapshot(self, state)
                        # Sync mutation on _reward's coroutine — atomic against
                        # other coroutines (no awaits inside update_trade_volumes)
                        # and against the MVTRX push builder via the two-step
                        # atomic-snapshot pattern in _build_sim_push_payload.
                        self._update_trade_volumes(state)
                        _aprof = getattr(self, 'accounting_profile', None)
                        if _aprof:
                            bt.logging.info(accounting_profile_line(_aprof))
                            self.accounting_times.append((round(_aprof['wall'], 4), round(_aprof['cpu'], 4)))
                            del self.accounting_times[:-1000]
                        if getattr(self.engine, "dirty_accounts_only", False):
                            # This state's accounts, complete (the engine module filled them in): what a scoring
                            # INIT ships, so the child fills the entries left out of later states from the same
                            # point main applied. Nothing writes into them after this state's handling.
                            self.kept_accounts = state.accounts
                        _pending_resets = getattr(state, '_pending_resets', None)
                        if _pending_resets:
                            self.engine.apply_resets(_pending_resets)
                        _shadow = self._scoring_shadow
                        if _shadow is not None:
                            # Applied-ts + one-time INIT (under the held _reward_lock,
                            # structures frozen) + own parity digest at the same
                            # deterministic timestamps the shadow uses.
                            self._shadow_applied_ts = timestamp
                            if _shadow.cutover_suspended:
                                # Storm breaker tripped: no INIT, no digest. Main scores and saves
                                # in-process until restart (see ScoringShadow.suspend).
                                pass
                            elif not _shadow.initialized:
                                # the lock is held only while the INIT pickles the structures; their send follows
                                # on the shadow's executor, ahead of every later state's frames
                                await asyncio.wrap_future(_shadow.send_init(self).pickled)
                            elif timestamp % _shadow.parity_ns == 0:
                                _shadow.record_main_digest(timestamp, (self._shadow_digest_fn(self), self._shadow_pnl_vec_fn(self)))
                        if timestamp % self.config.scoring.interval != 0:
                            bt.logging.info(f"Agent Scores Data Updated for {duration} ({time.time()-start:.4f}s)")
                            return
                        await self._forward_done_wait(state)
                        bt.logging.info("Starting reward calculation...")
                        calc_start = time.time()
                        loop = asyncio.get_event_loop()

                        # ── Cutover: the scoring service computes; main adopts ──
                        # Falls back to the in-process get_rewards on ANY failure
                        # (dead child, timeout, uid-count drift). Every
                        # SCORING_PROC_VERIFY_EVERY-th interval main ALSO computes
                        # and cross-checks (prefer main + re-INIT child on mismatch).
                        adopted = None
                        if _shadow is not None and self._scoring_proc_cutover and not _shadow.cutover_suspended:
                            _eager = _shadow.eager_inputs_for(timestamp)
                            if _eager is not None:
                                # inputs were shipped at tee time — the child is
                                # already computing (or done); collect only.
                                _sim_ts = _eager['simulation_timestamp']
                                _deregs = _eager['deregistered_uids']
                                _gtx_scores = _eager['gentrx_scores']
                                _gtx_ema = _eager['gentrx_ema']
                                _t_ema = _eager.get('trading_ema', {})
                                _t_ema_n = _eager.get('trading_ema_n', {})
                                _t_ema_ts = _eager.get('trading_ema_ts')
                                _p_ema = _eager.get('debeta_pool_ema')
                                _absent = _eager.get('absent')
                                # Pinned alongside 'absent' at tee time (ScoringShadow.tee_score_inputs
                                # stashes both). Without this the eager path leaves _presence unbound
                                # and every eagerly dispatched boundary dies in the lambda below.
                                _presence = _eager.get('presence')
                            else:
                                _sim_ts = self.simulation_timestamp
                                _deregs = list(self.deregistered_uids)
                                _gtx_scores = (
                                    self._gentrx.get_scores()
                                    if hasattr(self, '_gentrx') and self._gentrx is not None else {}
                                )
                                _gtx_ema = getattr(self, '_gentrx_ema', {})
                                _t_ema = dict(getattr(self, '_trading_score_ema', {}) or {})
                                _t_ema_n = dict(getattr(self, '_trading_score_ema_n', {}) or {})
                                _t_ema_ts = getattr(self, '_trading_score_ema_ts', None)
                                _p_ema = {k: dict(v or {}) for k, v in
                                          (getattr(self, '_debeta_pool_ema', {}) or {}).items()}
                                from taos.im.validator.debeta import absent_now, presence_shares_now
                                _absent = absent_now(self)
                                _presence = presence_shares_now(self)
                            adopted = await loop.run_in_executor(
                                None,
                                lambda: _shadow.request_scores(
                                    timestamp, _sim_ts, _deregs, _gtx_scores, _gtx_ema,
                                    timeout=float(os.environ.get("SCORING_PROC_TIMEOUT", "45")),
                                    eager=_eager is not None,
                                    trading_ema=_t_ema, trading_ema_n=_t_ema_n,
                                    trading_ema_ts=_t_ema_ts, absent=_absent, presence=_presence,
                                    debeta_pool_ema=_p_ema,
                                ),
                            )
                            if adopted is not None and len(adopted['trading']) != self.effective_max_uids:
                                bt.logging.warning(
                                    f"[SCORING-PROC] uid-count drift (child {len(adopted['trading'])} "
                                    f"vs {self.effective_max_uids}) — falling back + re-INIT"
                                )
                                _shadow.request_reinit()
                                adopted = None
                            if adopted is not None and adopted.get('legs') is not None:
                                # the service alone runs the per-entry legs: what the report reads of them
                                self.service_legs = adopted['legs']
                                self.service_accounting_times.extend(adopted['legs'].get('accounting') or ())
                                del self.service_accounting_times[:-1000]
                            if adopted is not None:
                                _note_service_clock(self, adopted.get('clock'), bt.logging.warning)
                            if adopted is None and _shadow.initialized:
                                bt.logging.warning("[SCORING-PROC] child scoring unavailable — in-process fallback")
                                # Self-heal beyond parity: a child that is alive+initialized but
                                # never delivers (wedged apply loop, stale INIT base_ts after a
                                # sim-restart race) costs the full timeout + an in-process compute
                                # EVERY boundary and never recovers on its own. Two consecutive
                                # misses cannot be one slow compute; re-INIT with a fresh snapshot.
                                self._scoring_proc_consec_unavail = getattr(self, '_scoring_proc_consec_unavail', 0) + 1
                                if self._scoring_proc_consec_unavail >= 2:
                                    bt.logging.warning(
                                        f"[SCORING-PROC] {self._scoring_proc_consec_unavail} consecutive misses — re-INIT self-heal")
                                    _shadow.request_reinit()
                                    self._scoring_proc_consec_unavail = 0
                            elif adopted is not None:
                                self._scoring_proc_consec_unavail = 0

                        self._scoring_proc_n += 1
                        # The in-process VERIFY is a second full compute under the reward lock (~30 s on
                        # testnet on top of the ~15 s adoption wait). Rounds queue behind it, pending
                        # crosses the query-blocking threshold and miners go unqueried for the rest of
                        # it: one blackout of 25 to 33 s per VERIFY in practice. The scheduler runs a
                        # due check while the reward queue is short and otherwise skips the whole due
                        # period, forcing one after enough skips (scoring_shadow.VerifyScheduler).
                        _verify = False
                        if adopted is not None:
                            _sched = self._scoring_proc_verify_sched
                            if _sched is None:
                                from taos.im.validator.scoring_shadow import (
                                    VerifyScheduler, SCORING_PROC_VERIFY_EVERY,
                                )
                                _sched = self._scoring_proc_verify_sched = VerifyScheduler(SCORING_PROC_VERIFY_EVERY)
                            _verify = _sched.boundary(self._scoring_proc_n, self._pending_reward_tasks)
                            if _sched.last == "deferred":
                                bt.logging.info(
                                    f"[SCORING-PROC] VERIFY deferred at ts={timestamp}: "
                                    f"{self._pending_reward_tasks} reward tasks pending "
                                    f"(skipped period {_sched.deferrals}; runs regardless after "
                                    f"{_sched.skips_before_force} more skip(s))"
                                )

                        if adopted is None and getattr(self, '_cleanup_done', False):
                            # Scoring in process takes tens of seconds at a large state, under the lock the stop save needs
                            # within its budget: a stopping validator leaves this interval to the restart.
                            bt.logging.warning(
                                f"[SCORING-PROC] no score at ts={timestamp} during the stop: not scored in process; "
                                f"the scores carry to the restart")
                            return

                        if adopted is None or _verify:
                            # Verify must compute with EXACTLY the inputs the child
                            # was given — simulation_timestamp advances during the
                            # adoption wait and shifts decay windows, producing
                            # false MISMATCHes (and spurious 15s re-INITs) against
                            # a live-read compute.
                            _pin = {
                                'simulation_timestamp': _sim_ts,
                                'deregistered_uids': _deregs,
                                'gentrx_scores': _gtx_scores,
                                'gentrx_ema': _gtx_ema,
                                'trading_ema': _t_ema,
                                'debeta_pool_ema': _p_ema,
                                'trading_ema_n': _t_ema_n,
                                'trading_ema_ts': _t_ema_ts,
                                # the presence gate's inputs as shipped with the boundary: the query windows
                                # keep moving while the verify waits for and runs its compute
                                'absent': _absent,
                                'presence': _presence,
                            } if _verify else None
                            trading_rewards, gentrx_rewards, updated_data, all_uids = await loop.run_in_executor(
                                self.reward_executor,
                                lambda: get_rewards(self, pinned_inputs=_pin)
                            )
                            if _verify:
                                _mine = [float(x) for x in trading_rewards.tolist()]
                                _theirs = [float(x) for x in (adopted['trading'] or [])]
                                # NaN never equals itself, so a plain list equality can never
                                # MATCH once one uid scores NaN, and the re-INITs that follow
                                # cannot heal it: the third one suspends the shadow scorer for
                                # the rest of the process. Two NaNs at one uid are agreement.
                                _n = min(len(_mine), len(_theirs))
                                _bad = [
                                    (i, a, b) for i, (a, b) in enumerate(zip(_mine[:_n], _theirs[:_n]))
                                    if not (a == b or (a != a and b != b))
                                ]
                                if len(_mine) != len(_theirs):
                                    _bad.extend(
                                        (i, _mine[i] if i < len(_mine) else None,
                                         _theirs[i] if i < len(_theirs) else None)
                                        for i in range(_n, max(len(_mine), len(_theirs)))
                                    )
                                if not _bad:
                                    bt.logging.info(
                                        f"[SCORING-PROC] VERIFY ts={timestamp} MATCH (n={len(_mine)})"
                                    )
                                else:
                                    _shown = ", ".join(
                                        f"uid={i} main={a} child={b}" for i, a, b in _bad[:8]
                                    )
                                    bt.logging.error(
                                        f"[SCORING-PROC] VERIFY ts={timestamp} MISMATCH "
                                        f"(diff_uids={len(_bad)} n_main={len(_mine)} n_child={len(_theirs)}) "
                                        f"{_shown} — preferring main + re-INIT child"
                                    )
                                    _shadow.request_reinit()
                                # verify path keeps main's outputs (already bound)
                        else:
                            trading_rewards = torch.tensor(
                                adopted['trading'], dtype=torch.float32, device=self.device
                            )
                            gentrx_rewards = torch.tensor(
                                adopted['gentrx'], dtype=torch.float32, device=self.device
                            )
                            updated_data = adopted['factors']
                            all_uids = list(range(len(adopted['trading'])))
                            self._gentrx_ema = adopted['gentrx_ema']
                            if 'trading_ema' in adopted:
                                self._trading_score_ema = {int(k): float(v) for k, v in
                                                           (adopted['trading_ema'] or {}).items()}
                                self._trading_score_ema_n = {int(k): int(v) for k, v in
                                                             (adopted.get('trading_ema_n') or {}).items()}
                                self._trading_score_ema_ts = adopted.get('trading_ema_ts')
                                self._debeta_pool_ema = {str(k): {int(u): float(x) for u, x in (v or {}).items()}
                                                         for k, v in (adopted.get('debeta_pool_ema') or {}).items()}
                        # a VERIFY boundary pays main's own result, so its report reads main's computation, unless
                        # the service alone runs the per-entry legs, whose published figures main no longer has
                        if adopted is not None and (not _verify or getattr(self, 'legs_elsewhere', False)) \
                                and adopted.get('debeta_scores') is not None:
                            self._scored_debeta = {
                                'ts': timestamp,
                                'scores': {int(u): float(s) for u, s in adopted['debeta_scores'].items()},
                                'class_summary': adopted.get('debeta_class_summary') or {},
                                'class_details': adopted.get('debeta_class_details') or {},
                                'carry': adopted.get('debeta_carry') or {},
                            }
                            # main runs no de-beta compute on this boundary: the per-book alpha gauges read the
                            # service's alphas
                            if adopted.get('debeta_alphas_by_book') is not None:
                                self.debeta_alphas_by_book = adopted['debeta_alphas_by_book']

                        bt.logging.info(
                            f"Reward calculation completed ({time.time()-calc_start:.4f}s"
                            f"{', adopted from scoring service' if adopted is not None and not _verify else ''})"
                        )

                        if _shadow is not None and not self._scoring_proc_cutover and _shadow.initialized:
                            # Shadow-only mode: release the child's held boundary
                            # with the exact inputs this reward used + record
                            # main's trading scores for the [SHADOW-SCORES] compare.
                            _pre = getattr(self, '_trading_score_ema_pre', None) or ({}, {}, None)
                            _shadow.on_main_scored(
                                timestamp,
                                updated_data['sim_ts_used'],
                                updated_data['deregs_used'],
                                [float(x) for x in trading_rewards.tolist()],
                                trading_ema=_pre[0], trading_ema_n=_pre[1],
                                trading_ema_ts=_pre[2],
                            )

                        self.kappa_values = updated_data['kappa_values']
                        self.activity_factors = updated_data['activity_factors']
                        self.pnl_factors = updated_data['pnl_factors']

                        bt.logging.debug(
                            f"Agent Rewards Recalculated for {duration} ({time.time()-start:.4f}s):\n"
                            f"trading={trading_rewards}\ngentrx={gentrx_rewards}"
                        )
                        self.update_scores(trading_rewards, all_uids, gentrx_rewards=gentrx_rewards)
                        bt.logging.info(f"Agent Scores Updated for {duration} ({time.time()-start:.4f}s)")
                        self._last_rewarded_sim_timestamp = timestamp

                    except Exception as ex:
                        self.pagerduty_alert(f"Rewarding failed: {ex}", details={"trace": traceback.format_exc()})
                    finally:
                        self.shared_state_rewarding = False
                        bt.logging.debug(f"Completed rewarding (TOTAL {time.time()-start_wait:.4f}s).")
            finally:
                with self._rewarding_lock:
                    self._pending_reward_tasks -= 1

        def reward(self, state : MarketSimulationStateUpdate) -> None:
            """
            Schedule asynchronous reward calculation on the validator's main event loop.
            Offloads work to `_reward()` to ensure that:

            • Reward computation always occurs in the correct asyncio event loop
            • CPU-intensive work does not block the calling thread
            • Reward logic executes with proper async locking

            Args:
                state (MarketSimulationStateUpdate):
                    Simulation state for the current tick, forwarded to `_reward`.
            """
            if getattr(getattr(self.config, 'neuron', None), 'observe', False):
                return
            bt.logging.debug(f"[REWARD] Scheduling from thread: {threading.current_thread().name}")
            bt.logging.debug(f"[REWARD] Main loop ID: {id(self.main_loop)}, Current loop ID: {id(asyncio.get_event_loop())}")
            self.main_loop.call_soon_threadsafe(lambda: self.main_loop.create_task(self._reward(state)))

        def _build_agent_scoring_maps(self) -> dict:
            """Per-agent scoring maps (scores, kappa, de-beta decomposition, volume, pnl, fees) for the
            data-service snapshot, computed from the incrementally-maintained accumulators.

            Both the simulation and exchange ingest payloads carry these so the agent_snapshots row is
            populated identically in both modes; only what feeds the accumulators differs (the exchange
            folds the RECONCILED state, so its maps reflect settled activity only). One builder for both
            paths and for the reporting child: taos.im.validator.ingest_payload.agent_scoring_maps.
            """
            return agent_scoring_maps(self)

        def _build_sim_push_payload(self, state) -> dict:
            """Build the MVTRX data-service push payload for a simulation state update.

            Runs in _mvtrx_push_executor via _push_sim_state_bg. The former
            hot loop (agent_pnl_book re-summing realized_pnl_history O(N*T*B)
            per push) was the last remaining Python-CPU spike per state cycle
            in 0.5.x. It's been eliminated by maintaining agent_pnl_by_book /
            agent_pnl_total as incremental running totals in trade.py, which
            reduces the pnl aggregation portion of the push builder from
            ~5-7s to a direct dict read.

            The remaining volatile-dict reads (volume_sums, fee_sums, etc.)
            are already O(N*B) — tiny compared to what was replaced. They use
            a two-step atomic dict.copy() pattern to stay race-safe against
            trade.py's concurrent mutations (single C-level PyDict_Copy holds
            the GIL throughout, so no interleaving).
            """
            _sim_fills: list = []
            _sim_rejects: list = []
            _seen_trade_ids: set = set()
            # External-order UUID threading (exchange-API orders): RDPOL/RDPOM
            # placement events echo the clientOrderId minted in
            # _fetch_external_orders; capture engine-orderId → UUID (ET fills
            # reference engine ids) and stamp the UUID on the placement notice
            # ('xo') so the data service can flip its order store to OPEN.
            # NB 'o' on RDPOL/RDPOM is the ENGINE orderId (protocol alias) —
            # never overload it; the UUID always travels as 'xo'.
            from taos.im.validator import client_order_ids

            _cloid_map = getattr(self.engine, '_ext_cloid_to_uuid', None) or {}
            _engoid_map = getattr(self.engine, '_ext_engineoid_to_uuid', None)
            _client_ids = getattr(self.engine, '_client_id_by_uuid', None) or {}
            if _cloid_map and _engoid_map is not None:
                for _uid_str, _evs in (getattr(state, 'notices', {}) or {}).items():
                    for _ev in (_evs or []):
                        if not isinstance(_ev, dict):
                            continue
                        _ev_y = _ev.get("y") or _ev.get("type")
                        if _ev_y in ("ERDPOL", "ERDPOM", "ERDRO"):
                            # a refused interface or API order names the trader's own id
                            try:
                                _cid = client_order_ids.lookup(_client_ids, _cloid_map.get(int(_ev.get("c") or 0)))
                            except (TypeError, ValueError):
                                _cid = None
                            if _cid is not None:
                                _ev["xc"] = _cid
                            continue
                        if _ev_y in ("RDCO", "ERDCO"):
                            # a cancel names its orders by engine id: an interface order's entries carry its UUID and
                            # the trader's own id, as in exchange mode
                            for _ent in (_ev.get("c") or []):
                                if not isinstance(_ent, dict):
                                    continue
                                try:
                                    _ent_xo = _engoid_map.get(int(_ent.get("o")))
                                except (TypeError, ValueError):
                                    _ent_xo = None
                                if _ent_xo:
                                    _ent["xo"] = _ent_xo
                                    client_order_ids.stamp(_ent, _client_ids)
                            continue
                        if _ev_y not in ("RDPOL", "RDPOM"):
                            continue
                        try:
                            _uuid = _cloid_map.get(int(_ev.get("c") or 0))
                            if not _uuid:
                                continue
                            _ev["xo"] = _uuid
                            client_order_ids.stamp(_ev, _client_ids)
                            _eng_oid = _ev.get("o")
                            if _eng_oid is not None:
                                _engoid_map[int(_eng_oid)] = _uuid
                        except (TypeError, ValueError):
                            continue
            for _uid_str, _evs in (getattr(state, 'notices', {}) or {}).items():
                for _ev in (_evs or []):
                    if not isinstance(_ev, dict):
                        continue
                    _ev_type = _ev.get("y") or _ev.get("type")
                    if _ev_type in ("ET", "EVENT_TRADE"):
                        _tid = _ev.get("i") if _ev.get("i") is not None else _ev.get("tradeId")
                        if _tid is None:
                            continue
                        _book_id = _ev.get("b") if _ev.get("b") is not None else _ev.get("bookId")
                        _price   = float(_ev.get("p") or _ev.get("price") or 0)
                        _qty     = float(_ev.get("q") or _ev.get("quantity") or 0)
                        _side    = int(_ev.get("s") if _ev.get("s") is not None else _ev.get("side", 0))
                        _taker   = _ev.get("Ta") if _ev.get("Ta") is not None else _ev.get("takerAgentId")
                        _maker   = _ev.get("Ma") if _ev.get("Ma") is not None else _ev.get("makerAgentId")
                        _ti      = _ev.get("Ti")
                        _mi      = _ev.get("Mi")
                        _cr_raw  = _ev.get("cr", 0) or 0
                        _cr      = "SL" if _cr_raw == 1 else ("TP" if _cr_raw == 2 else None)
                        _toi     = _ev.get("Toi") or None
                        for _agent_uid, _is_taker in ((_taker, True), (_maker, False)):
                            if _agent_uid is None:
                                continue
                            _key = (_tid, int(_agent_uid))
                            if _key in _seen_trade_ids:
                                continue
                            _seen_trade_ids.add(_key)
                            _dir  = _side if _is_taker else (1 - _side)
                            _oid  = _ti if _is_taker else _mi
                            _fill_cr  = _cr if _is_taker else None
                            _fill_toi = _toi if (_is_taker and _cr) else None
                            # Exchange-API order UUID for this side's engine
                            # order id, when the order came in via the REST rail.
                            _xo = None
                            if _engoid_map and _oid is not None:
                                try:
                                    _xo = _engoid_map.get(int(_oid))
                                except (TypeError, ValueError):
                                    _xo = None
                            _sim_fills.append({
                                "uid":              int(_agent_uid),
                                "netuid":           int(_book_id) if _book_id is not None else 0,
                                "price":            _price,
                                "qty":              _qty,
                                "alpha_volume":     _qty,
                                "tao_volume":       round(_price * _qty, 9),
                                "direction":        _dir,
                                "side":             "buy" if _dir == 0 else "sell",
                                "role":             "taker" if _is_taker else "maker",
                                "trade_id":         _tid,
                                "order_id":         int(_oid) if _oid is not None else None,
                                "close_reason":     _fill_cr,
                                "linked_order_id":  int(_fill_toi) if _fill_toi is not None else None,
                                "maker_uid":        int(_maker) if _maker is not None else None,
                                "is_partial":       False,
                                "timestamp":        state.timestamp,
                                "xo":               _xo,
                                # the engine's charge, so the service keeps it instead of scheduling a fee
                                # the trade would have cost; a stated zero stays zero
                                "taker_fee":        _ev.get("Tf"),
                                "maker_fee":        _ev.get("Mf"),
                            })
                            _fill_xc = client_order_ids.lookup(_client_ids, _xo)
                            if _fill_xc is not None:
                                _sim_fills[-1]["xc"] = _fill_xc
                    elif _ev_type in ("ERDPOL", "ERDPOM", "ERDRO"):
                        _agent_uid = _ev.get("a") if _ev.get("a") is not None else _ev.get("agentId")
                        if _agent_uid is None:
                            continue
                        _seen_rej = (_ev_type, int(_agent_uid))
                        if _seen_rej in _seen_trade_ids:
                            continue
                        _seen_trade_ids.add(_seen_rej)
                        _sim_rejects.append({
                            "uid":    int(_agent_uid),
                            "netuid": int(_ev.get("b") if _ev.get("b") is not None else (_ev.get("bookId") or 0)),
                            "reason": _ev.get("m") or _ev.get("message") or "rejected",
                            "side":   int(_ev.get("s") if _ev.get("s") is not None else _ev.get("side", 0)),
                            "qty":    float(_ev.get("q") or _ev.get("quantity") or 0),
                            "price":  float(_ev.get("p") or _ev.get("price") or 0),
                            **({"xc": _ev["xc"]} if _ev.get("xc") is not None else {}),
                        })
            _sim_open_orders: dict = {}
            _sim_orders_detail: dict = {}
            for _uid_str, _uid_data in (getattr(state, 'accounts', {}) or {}).items():
                try:
                    _uid = int(_uid_str)
                    if not isinstance(_uid_data, dict):
                        continue
                    for _nid_str, _acct in _uid_data.items():
                        if not isinstance(_acct, dict):
                            continue
                        for _o in (_acct.get('o') or []):
                            if not isinstance(_o, dict):
                                continue
                            _sim_open_orders[_uid] = _sim_open_orders.get(_uid, 0) + 1
                            _sim_orders_detail.setdefault(_uid, []).append({
                                "order_id":  _o.get('i') or _o.get('id'),
                                "netuid":    int(_nid_str),
                                "side":      int(_o.get('s', _o.get('side', 0))),
                                "price":     float(_o.get('p', _o.get('price', 0))),
                                "quantity":  float(_o.get('q', _o.get('quantity', 0))),
                                "placed_at": int(_o.get('t') or 0) // 1_000_000,
                            })
                except Exception:
                    continue
            # Two-step atomic snapshot — no lock. Each dict(some_dict) call is a
            # single C-level PyDict_Copy that holds the GIL for the whole copy,
            # so mutations from other Python threads (trade.py inside _reward,
            # etc.) cannot preempt during it. Step A snapshots the OUTER level
            # atomically. Step B iterates the STABLE snapshot to produce inner
            # copies — safe because the snapshot's key set is fixed, and each
            # dict(v) inside the comprehension is itself atomic.
            #
            # A single-step comprehension `{u: dict(h) for u, h in self.X.items()}`
            # is NOT safe: the outer for-loop is multiple bytecodes and a
            # concurrent add to self.X during iteration raises
            # `RuntimeError: dictionary changed size during iteration`.
            # Splitting into two atomic steps eliminates that window.
            _vs_outer  = dict(getattr(self, 'volume_sums', {}))
            _snap_vs   = {u: dict(b) for u, b in _vs_outer.items()}
            # The per-agent scoring maps come from the one shared builder (see _build_agent_scoring_maps).
            _scoring_maps = self._build_agent_scoring_maps()
            _book_vol: dict = {}
            for _uid_bk, _bk_dict in _snap_vs.items():
                for _bid, _bvol in _bk_dict.items():
                    _book_vol[int(_bid)] = _book_vol.get(int(_bid), 0.0) + float(_bvol)
            _sim_pools: dict = dict(state.pools or {})
            for _bid, _bvol in _book_vol.items():
                _bk = _sim_pools.get(_bid) or _sim_pools.get(str(_bid))
                if _bk is not None:
                    _bk['volume_24h'] = round(_bvol, 4)
            _sim_live_triggers = dict(getattr(getattr(self, 'engine', None), '_live_triggers', {}))
            if hasattr(self.engine, '_sltp_changed'):
                self.engine._sltp_changed = False
            _sim_network = getattr(getattr(self.config, 'simulation', None), 'network', None)
            from taos.im.validator.book_layout import push_layout
            _sim_layout = push_layout(getattr(self, 'simulation', None))
            return {
                "mode":                "simulation",
                "simulation_id":       getattr(self.simulation, 'simulation_id', None),
                # The run's asset classes and their books, on every push (the terminal's class selector); none
                # where the config has no classes.
                **({"layout": _sim_layout} if _sim_layout else {}),
                # The network is declared only when --simulation.network is set, as the launcher's
                # NETWORK; unset, the payload carries no network key.
                **({"network": _sim_network} if _sim_network else {}),
                # The data service attributes lifecycle events per validator by this key.
                "validator_hotkey":    self.wallet.hotkey.ss58_address if getattr(self, 'wallet', None) else None,
                "timestamp":           state.timestamp,
                "block":               state.block,
                "books":               state.books or {},
                "accounts":            state.accounts or {},
                "pools":               _sim_pools,
                "benchmark_agents":    [{"uid": _ba["uid"], "coldkey": _ba.get("coldkey", ""), "hotkey": _ba.get("hotkey", ""), "name": _ba.get("name", "")} for _ba in getattr(self, 'benchmark_agents', [])],
                "proxy_wallets":       getattr(self, 'proxy_wallets_published', {}) or {},
                # Separate key from proxy_wallets on purpose: the swap proxy is address-keyed and
                # permanent, the exchange proxy is uid-keyed and evicted on deregistration. One
                # key for both would let the service serve a swap wallet as an exchange proxy.
                "swap_wallets":        getattr(self, 'swap_wallets_published', {}) or {},
                "reconciliation":      {"fills": _sim_fills, "rejections": _sim_rejects},
                "notices":             {str(k): list(v) for k, v in (state.notices or {}).items()},
                "agent_open_orders":   _sim_open_orders,
                "agent_orders_detail": _sim_orders_detail,
                "validator_uid":       getattr(self, 'uid', None),
                "chain_block":         getattr(self, 'current_block', None),
                "metagraph":           (lambda _m: {
                    "hotkeys":         [str(hk) for hk in _m.hotkeys],
                    "coldkeys":        [str(ck) for ck in _m.coldkeys] if hasattr(_m, 'coldkeys') else [],
                    "stake":           _m.stake.tolist(),
                    "emission":        _m.emission.tolist(),
                    "incentive":       _m.incentive.tolist(),
                    "validator_trust": _m.validator_trust.tolist(),
                    "validator_permit":[bool(v) for v in _m.validator_permit] if hasattr(_m, 'validator_permit') else [],
                    "dividends":       _m.dividends.tolist() if hasattr(_m, 'dividends') else [],
                    "last_update":     _m.last_update.tolist() if hasattr(_m, 'last_update') else [],
                } if _m is not None else {})(getattr(self, 'metagraph', None)),
                **_scoring_maps,
                "fee_policy":              ({"fee_type": self.simulation.fee_policy.fee_type,
                                            **{k: float(v) for k, v in self.simulation.fee_policy.params.items()
                                               if k in ("targetMTR", "makerFee", "takerFee", "maxMakerRate", "maxTakerRate")}}
                                           if getattr(self.simulation, 'fee_policy', None) else None),
                "exchange_constraints":    ({"min_order_size":     float(getattr(self.simulation, 'min_order_size', 0.0)),
                                             "max_open_orders":    int(getattr(self.simulation, 'max_open_orders', 0) or 0),
                                             "max_leverage":       float(getattr(self.simulation, 'max_leverage', 0)),
                                             "max_loan":           float(getattr(self.simulation, 'max_loan', 0)),
                                             "maintenance_margin": float(getattr(self.simulation, 'maintenance_margin', 0)),
                                             "price_decimals":     int(getattr(self.simulation, 'priceDecimals', 4)),
                                             "volume_decimals":    int(getattr(self.simulation, 'volumeDecimals', 4)),
                                             "init_price":         float(getattr(self.simulation, 'init_price', 0)),
                                             "time_unit":          str(getattr(self.simulation, 'time_unit', 'ns')),
                                             "grace_period":       int(getattr(self.simulation, 'grace_period', 0)),
                                            }
                                           if getattr(self, 'simulation', None) else None),
                "sltp_triggers": _sim_live_triggers,
            }

        def _sim_push_url(self) -> str:
            return (getattr(getattr(self.config, 'simulation', None), 'data_service_url', '')
                    or getattr(getattr(self.config, 'exchange', None), 'data_service_url', ''))

        def on_query_sent(self, state) -> None:
            """Start this state's data-service push once its query is with the query process, so the payload build
            and the encode run while the miners answer instead of in the next round. The push reads the state and the
            validator's maps, nothing of the answers."""
            from taos.im.validator import levers
            if getattr(self.engine, 'mode', None) == 'exchange':
                return
            # each turned off at runtime (levers.py) takes its old path: the push starts after the forward, the
            # pre-request work runs after it
            if levers.enabled('push_in_wait'):
                url = self._sim_push_url()
                if url:
                    self._sim_push_ts = state.timestamp
                    _spawn_push(self._push_sim_state_bg(state, url))
            if levers.enabled('prereq_in_wait'):
                # the work writes the accounting's structures (the reset stash, the placement counts, the
                # order-to-trade histories) that _reward prunes and reads on the main loop, so it runs there too,
                # handed over from this thread: the loop is idle during the miners' wait, the work still overlaps
                # it, and one thread touches each dict. The accounting, when it runs in the wait as well, starts
                # from the same callback once the work is done: it reads the state and the accumulators, nothing
                # of the answers; a boundary state's scoring waits for the forward's end (_forward_done_wait); a
                # failed work leaves the reward to its place after the forward.
                def _prereq_on_loop(state=state):
                    try:
                        self._pre_request_work(state)
                        state._pre_request_ok = True
                    except Exception:
                        bt.logging.exception("pre-request work in the miners' wait failed")
                        return
                    if levers.enabled('reward_in_wait'):
                        state._forward_done = asyncio.Event()
                        self.reward(state)
                try:
                    self.main_loop.call_soon_threadsafe(_prereq_on_loop)
                except Exception:
                    # on_query_sent runs between the query's send and the wait for the answers: nothing raises
                    # into the forward from here; a hand-over that fails leaves the work to its place after it
                    bt.logging.exception("pre-request work in the miners' wait failed")

        # How long a boundary state's scoring waits for its forward's end past the query timeout before it scores
        # without it; reached only when nothing signalled the end (a path that left handle_state unseen).
        FORWARD_DONE_GRACE_S = 60.0

        async def _forward_done_wait(self, state) -> None:
            """A state whose reward started in the miners' wait: its boundary scoring reads that round's answers
            (miner_presence), so it waits for the forward's end, which handle_state signals where it spawned the
            reward before, and the listener whatever handle_state's exit was. Returns at once for any other state."""
            done = getattr(state, '_forward_done', None)
            if done is None or done.is_set():
                return
            limit = float(self.config.neuron.global_query_timeout) + float(self.FORWARD_DONE_GRACE_S)
            try:
                await asyncio.wait_for(done.wait(), timeout=limit)
            except asyncio.TimeoutError:
                bt.logging.error(f"The forward's end at {state.timestamp} was never signalled ({limit:.0f}s): "
                                 "its boundary scoring goes on without it")

        async def _pre_request_on_main_loop(self, state) -> None:
            """The pre-request work for this state, run on the main loop and awaited from the listener's loop: the
            work writes the accounting's structures the reward prunes and reads on the main loop, so it runs there
            whatever loop asks for it (on_query_sent hands it over in the wait; handle_state here for a state whose
            query was not sent, and before the exchange engine's forward). The done flag is written on the main loop
            alone, so the work runs once per state and on one thread; a work that raises raises here."""
            if getattr(state, '_pre_request_done', False):
                return
            import concurrent.futures
            fut = concurrent.futures.Future()

            def _run(state=state):
                try:
                    self._pre_request_work(state)
                except BaseException as e:
                    fut.set_exception(e)
                else:
                    fut.set_result(True)
            self.main_loop.call_soon_threadsafe(_run)
            await asyncio.wrap_future(fut)

        def _pre_request_work(self, state) -> None:
            """The pre-request work that feeds nothing the miners' request carries: the reset notices stashed for
            _reward, the placement counts and, in simulation, the GenTRX push. Once per state: from on_query_sent in
            simulation, in the miners' wait; after the forward when the query was not sent, before the reward is
            scheduled; before the forward for the exchange engine, whose settled fills join the notices there."""
            # a debug line per state, before the once-per-state gate, so a state the counting never reads can be
            # named against the query's own lines
            bt.logging.debug(f"[PRE-REQUEST] ts={getattr(state, 'timestamp', None)} "
                             f"done={bool(getattr(state, '_pre_request_done', False))} "
                             f"uids={len(getattr(state, 'notices', None) or {})}")
            if getattr(state, '_pre_request_done', False):
                return
            state._pre_request_done = True
            from taos.im.validator.forward import update_placement_stats
            self.process_resets(state)
            update_placement_stats(self, state.notices, ts=state.timestamp)

            # GenTRX: enqueue the raw state for the background packager.
            # As of PR-1 of the GenTRX isolation plan, push_state() does
            # NO extract_state / msgpack work synchronously — it just
            # appends a state-object reference to a bounded queue (drop-
            # oldest on overflow), which is sub-millisecond. The heavy
            # extract + pack runs on `GenTRX-pack` worker thread, the
            # HTTP POST on `GenTRX-tx` worker thread. Neither sits on
            # the validator's hot path.
            # SIMULATION ONLY HERE. The simulator has already matched by the time this state
            # arrives, so book['e'] is populated and this is the right moment to push.
            #
            # EXCHANGE MUST NOT PUSH HERE. Nothing has matched yet: orders go to the LOB and settle
            # in self.engine.execute(state, miner_responses) further down, and the authoritative 't'
            # events are only then injected into state.books[nid]['e'] from the reconciliation's
            # executed_fills. Pushing here handed the exchange aggregator books with EMPTY event
            # lists on every tick -- measured with both agents trading:
            # "ingest: 8 tick(s), 80 book-slot(s), 0 event(s)". No events means no rows, no parquet
            # page, one book in /data-status, and the val split then consumed that one book so every
            # round was skipped. The exchange mechanism could never train.
            if self._gentrx is not None and getattr(self.engine, "mode", None) != "exchange":
                try:
                    self._gentrx.push_state(state)
                except Exception as _gex:
                    bt.logging.warning(f"[GTX] handle_state push_state error: {_gex}")

        async def _push_sim_state_bg(self, state, url: str) -> None:
            """Async wrapper: build the MVTRX push payload in a dedicated
            executor pool (_mvtrx_push_executor), then POST it. Introduced to
            move ~7-11s of Python payload construction off the main event loop;
            the main loop was falling ~6x behind the 5s scoring interval
            because agent_pnl_book iterates realized_pnl_history for every UID
            (259 UIDs × ~2000 timestamps × 128 books).

            Race handling: no lock. _build_sim_push_payload uses a two-step
            atomic-snapshot pattern (outer dict.copy() first, then inner
            copies over the stable snapshot) — safe against trade.py mutations
            in _reward because each dict() call is a single C-level
            PyDict_Copy that holds the GIL. Removes lock contention that was
            blocking _reward and causing "waiting for rewarding to catch up"
            (5+ pending tasks blocking queries).
            """
            # THE ACCOUNT CHAIN, BEHIND THE push_deltas LEVER (delta_push.py). The ticket and the entries changed
            # since the last push are taken here, before the build, in the order the states arrived, so the pushes
            # go out in that order; off, the chain is dropped and every push carries every account.
            from taos.im.validator import levers, delta_push
            chain = order = ticket = None
            if levers.enabled("push_deltas"):
                if getattr(self, '_accounts_chain', None) is None:
                    self._accounts_chain = delta_push.AccountsChain()
                    self._push_order = delta_push.PushOrder()
                chain, order = self._accounts_chain, self._push_order
                ticket = order.ticket()
                keys = chain.take_keys()
            else:
                self._accounts_chain = None
            try:
                loop = asyncio.get_event_loop()
                payload = await loop.run_in_executor(
                    self._mvtrx_push_executor,
                    self._build_sim_push_payload,
                    state,
                )
                if chain is None:
                    await _push_mvtrx(payload, url=url)
                else:
                    _ticket, ticket = ticket, None
                    await delta_push.push_in_order(
                        chain, order, _ticket, keys, payload, url, _push_mvtrx,
                        deregistered=set(getattr(self, 'deregistered_uids', ()) or ()))
            except Exception as _exc:
                bt.logging.warning(f"_push_sim_state_bg failed: {_exc}")
            finally:
                if ticket is not None:
                    order.done(ticket)

        async def handle_state(self, state: NormalizedState, receive_start: float) -> dict:
            """
            Handle a full simulator state update, enrich it with validator data, compute responses,
            update internal validator state, and return instructions back to the simulator.


            This method is the central processing loop for each simulation step. It performs:
            - Periodic validator configuration reloads.
            - Per‑account volume injection.
            - Simulation metadata updates and logging.
            - State forwarding to miners and response aggregation.
            - Reward calculation, scoring, persistence, and metric publication.


            Args:
            state (NormalizedState): Canonical state envelope from the engine.
            receive_start (float): time.time() when the message arrived, used for latency metrics.


            Returns:
            dict: Serialized response batch to be returned to the simulator.
            """
            # [ROUND-PROFILE] phase timers — split the "State update handled"
            # time into recv_norm/pre/forward/post/sched to locate the tail.
            _rp_entry = time.time()

            # Per-tick simulation-specific updates (logDir, simulation_timestamp,
            # simulation_id, periodic compression/update_repo).
            self.engine.on_tick(state)

            start = time.time()
            for uid, accounts in state.accounts.items():
                for book_id in accounts:
                    # volume_sums IS NESTED BY UID, NOT KEYED BY A TUPLE.
                    #
                    # This read a 2-tuple key out of a {uid: {book_id: float}} defaultdict, so it
                    # missed on every call and wrote 0.0 for every miner. Silent twice over: .get()
                    # with a default raises nothing, and .get() on a defaultdict does not invoke
                    # default_factory, so no entry was created to hint at the miss. Every writer uses
                    # the nested shape (trade.py, persistence.py, both engines) and report.py consumes
                    # it nested. Verified working: the nested lookup reaches the
                    # state dict and the wire.
                    state.accounts[uid][book_id]['v'] = self.volume_sums.get(uid, {}).get(book_id, 0.0)
            bt.logging.info(f"Volumes added to state ({time.time()-start:.4f}s).")

            # Update variables
            if not self.start_time:
                self.start_time = time.time()
                self.start_timestamp = state.timestamp

            _now = time.time()
            if self._round_clock is not None:
                self.round_gaps.append(_now - self._round_clock)
                del self.round_gaps[:-1000]
            self._round_clock = _now
            self.step_rates.append((state.timestamp - (self.last_state.timestamp if self.last_state else self.start_timestamp)) / (time.time() - (self.last_state_time if self.last_state_time else self.start_time)))
            self.last_state = state
            self.step += 1

            # Log received state data
            # exchange/observe mode: state.timestamp is the engine BLOCK clock
            # (block x BLOCK_TIME_NS), not a real-world time. Report the engine's
            # batch-processing time instead: the chain state fetched for this batch
            # is stamped with a unix-SECONDS timestamp (chain_state['timestamp']),
            # which is the exchange engine's real-world batch clock. Format
            # dd/mm/yyyy HH:MM:SS.nnnnnnnnn (seconds source -> .000000000 nanos).
            # Simulation mode keeps the sim-elapsed duration format unchanged.
            if self.engine.mode == 'exchange':
                _cs = getattr(self.engine, '_last_chain_state', None) or {}
                _batch_ts = _cs.get('timestamp')
                if _batch_ts:
                    _t_disp = datetime.fromtimestamp(_batch_ts).strftime('%d/%m/%Y %H:%M:%S') + '.000000000'
                else:
                    # no chain state yet (pre-first-batch); fall back to wall clock
                    _now = datetime.now()
                    _t_disp = _now.strftime('%d/%m/%Y %H:%M:%S') + f".{_now.microsecond * 1000:09d}"
            else:
                _t_disp = duration_from_timestamp(state.timestamp)
            bt.logging.info(f"STATE UPDATE RECEIVED | VALIDATOR STEP : {self.step} | TIME : {_t_disp} (T={state.timestamp})")
            if self.config.logging.debug or self.config.logging.trace:
                debug_text = ''
                for bookId, book in state.books.items():
                    debug_text += '-' * 50 + "\n"
                    debug_text += f"BOOK {bookId}" + "\n"
                    if book['b'] and book['a']:
                        debug_text += ' | '.join([f"{level['q']:.4f}@{level['p']}" for level in reversed(book['b'][:5])]) + '||' + ' | '.join([f"{level['q']:.4f}@{level['p']}" for level in book['a'][:5]]) + "\n"
                    else:
                        debug_text += "EMPTY" + "\n"
                bt.logging.debug("\n" + debug_text.strip("\n"))

            # The reset notices, the placement counts and the GenTRX push feed nothing the miners' request carries: in
            # simulation they run from on_query_sent, in the miners' wait (_pre_request_work). The exchange engine merges
            # its settled fills into the notices below, so there they keep their place before it.
            if self.engine.mode == 'exchange':
                await self._pre_request_on_main_loop(state)

            # Surface settled fills to miners before the synapse goes out.
            #
            # Miners received placement and cancel notices but never a fill notice in
            # only the ingest push consumed them, so a miner could not tell which of its
            # orders had traded. Merging here: the same consume-once point, just earlier
            #: puts them on the synapse as well. The id carried is the engine's own
            # integer, matching TradeEvent.i and what simulation miners already see; the
            # data service book-qualifies it later for its own surfaces.
            if self.engine.mode == 'exchange':
                # Settled fills, refusals and fill notices reach the miner from an optional companion
                # module that is not part of this tree; without it the validator does not surface them.
                # Order matters: fills, then refusals, then fill notices, as a miner reading them in
                # sequence expects.
                if _exchange_notices is not None:
                    # One call, one accounting line covering all four kinds. Four separate calls each
                    # logged only when they had something, so a kind that stopped being delivered was
                    # silent -- which is how acknowledgements went missing for every miner while fills
                    # kept flowing and every surface still looked healthy.
                    _exchange_notices.merge_all(self.engine, state, self.config)
                else:
                    warn_exchange_notices_missing(self)


            # Forward state synapse to miners and collect responses
            start = time.time()
            _rp_fwd0 = start
            miner_responses = await forward(self, state)
            _rp_fwd1 = time.time()
            bt.logging.debug(f"Gathered Response Batch ({time.time()-start}s)")
            # a state whose query was not sent (observing, a failed hand-over) runs it here, before the reward reads
            # it: on the main loop, awaited, as every path runs it
            await self._pre_request_on_main_loop(state)

            # Exchange: send instructions to LOB, execute on-chain, inject trade events
            if self.engine.mode == 'exchange':
                start = time.time()
                _trade_events: list = []  # preserved for nexus book event injection
                # The ingest push publishes this settled state; execute() leaves the engine holding its prediction.
                _settled_books = dict(getattr(state, 'books', {}) or {})
                _settled_accounts = getattr(state, 'accounts', {}) or {}
                _settled_fill_events: dict = {}
                try:
                    trade_events = await self.engine.execute(state, miner_responses)
                    if trade_events:
                        _trade_events = trade_events
                        for event in trade_events:
                            _notice = event.to_notice_dict() if hasattr(event, 'to_notice_dict') else event.__dict__
                            for _uid in filter(None, {
                                getattr(event, 'taker_uid', None),
                                getattr(event, 'maker_uid', None),
                            }):
                                state.notices.setdefault(_uid, []).append(_notice)
                        bt.logging.info(
                            f"ExchangeEngine.execute: {len(trade_events)} trade events "
                            f"injected into state ({time.time()-start:.4f}s)"
                        )
                        # NOTE: the pre-settlement fast-path fill notify is intentionally
                        # disabled. trade_events here are the engine's LOB match BEFORE
                        # on-chain settlement — they carry predicted quantities and no
                        # tao_volume, so reporting them announces a fill that has not yet
                        # (and may not exactly) settle. Fills are reported from a single
                        # authoritative source: the reconciled executed_fills carried by
                        # the per-block ingest push (neurons/validator.py exchange payload
                        # → ingest.py executed_fills → push_agent_fill), which reflect the
                        # actual on-chain-settled amounts. Restore a fast-notify only if
                        # it is driven from reconciled results, not from this pre-settle
                        # match.
                except Exception as _exc:
                    bt.logging.error(f"ExchangeEngine.execute failed: {_exc}")
                # state.books/accounts from the post-execute LOB state, for GenTRX and the reward path below.
                # The ingest push does not read them: it publishes the settled snapshot taken before execute().
                try:
                    _cs = getattr(self.engine, '_last_chain_state', None)
                    if _cs is not None and hasattr(self.engine, '_normalize'):
                        _post = self.engine._normalize(_cs)
                        state.books    = _post.books
                        state.accounts = _post.accounts
                except Exception:
                    pass
                # Inject the SINGLE authoritative fill event into state.books['e'] for
                # the nexus L3 stream. Post-reconcile, the surfaced fill is the reconciled
                # executed_fill: on-chain-SETTLED quantity + agent attribution + trade_id.
                # The predicted LOB match and the raw chain 't' are stripped in _normalize
                # (that pre-settlement view is deliberately surfaced only in the engine's
                # first-prediction-step output, never on this post-reconcile payload).
                # execute()'s trade_events are empty in the async-settlement flow, so the
                # event is built from the reconciliation (self._pending_ingest_reconciliation,
                # set post-settlement, consumed at the ingest push below).
                # The book event's roles and side: see _settled_fill_event.
                try:
                    _fill_ts_ns = int(time.time() * 1e9)
                    _te_by_tid = {}
                    for _te in (_trade_events or []):
                        _tid_k = getattr(_te, 'trade_id', None)
                        if _tid_k is not None:
                            _te_by_tid[str(_tid_k)] = _te
                    _recon_now = getattr(self.engine, '_pending_ingest_reconciliation', None) or {}
                    for _ef in _recon_now.get('executed_fills', []):
                        _nid = _ef.get('netuid')
                        if _nid is None:
                            continue
                        _tid = _ef.get('trade_id')
                        _ev = _settled_fill_event(_ef, _te_by_tid, _fill_ts_ns)
                        _settled_fill_events.setdefault(int(_nid), []).append(_ev)
                        _bk = state.books.get(_nid)
                        if _bk is None:
                            state.books[_nid] = {'b': [], 'a': [], 'e': [_ev]}
                        else:
                            _bk = dict(_bk)
                            _bk['e'] = list(_bk.get('e') or []) + [_ev]
                            state.books[_nid] = _bk
                        # Scoring parity: the reward path
                        # (trade.update_trade_volumes -> _process_uid_notices)
                        # accumulates per-UID volume/PnL/fees from state.notices, NOT
                        # from book['e']. In the async-settlement flow execute() returns
                        # no trade_events, so notices were empty and settled fills never
                        # reached scoring (snapshot score/volume = 0 despite rows landing
                        # in `trades`). Surface the SAME reconciled fill as a settled
                        # trade notice ('ET') keyed by the settling UID so snapshots
                        # reflect on-chain-settled activity, with the roles the fill states
                        # (_settled_fill_notice).
                        _notice, _notice_uids = _settled_fill_notice(_ef, _te_by_tid)
                        # One ET notice per fill per uid. Two sources describe the same
                        # fill: this reconciliation-derived one, and the trade-event one
                        # surfaced to miners before forward(). state.notices feeds BOTH
                        # the miner synapse and scoring (trade.update_trade_volumes reads
                        # it), so a second copy would double-count that fill's volume.
                        # They now share the engine's trade id, so it identifies the
                        # duplicate.
                        for _nuid in _notice_uids:
                            _existing = state.notices.setdefault(_nuid, [])
                            if _tid is not None and any(
                                isinstance(_e, dict)
                                and (_e.get('y') or _e.get('type')) in ('ET', 'EVENT_TRADE')
                                and _e.get('i') == _tid
                                for _e in _existing
                            ):
                                continue
                            _existing.append(_notice)
                except Exception:
                    pass

                # EXCHANGE: push to GenTRX now, with the settled fills present in book['e'].
                # See the simulation-only push earlier in this function for why it cannot go there.
                if self._gentrx is not None and getattr(self.engine, "mode", None) == "exchange":
                    try:
                        self._gentrx.push_state(state)
                    except Exception as _gex:
                        bt.logging.warning(f"[GTX] push_state error (exchange): {_gex}")

                # Push the settled state to the MVTRX data service on every block. Open-order detail comes from
                # the settled accounts ([uid][nid]['o']), which the C++ engine's packAccounts() fills every block.
                _agent_open_orders: dict = {}
                _agent_orders_detail: dict = {}
                _ext_detail = getattr(getattr(self, 'engine', None), '_external_order_detail', {}) or {}
                for _uid_str, _uid_data in (_settled_accounts or {}).items():
                    try:
                        _uid = int(_uid_str)
                        if not isinstance(_uid_data, dict):
                            continue
                        # Seed every uid with an empty list. Without it a uid appears in the payload
                        # only when it HAS orders, so consumers cannot distinguish "no orders" from
                        # "no news" and a just-cancelled order lingers as open in stale downstream state.
                        _agent_orders_detail.setdefault(_uid, [])
                        for _nid_str, _acct in _uid_data.items():
                            if not isinstance(_acct, dict):
                                continue
                            for _o in (_acct.get('o') or []):
                                if not isinstance(_o, dict):
                                    continue
                                _o_side = int(_o.get('s', _o.get('side', 0)))
                                _o_placed_at = int(_o.get('t') or 0) // 1_000_000
                                if _o_placed_at == 0:
                                    _ext_info = _ext_detail.get((_uid, int(_nid_str), _o_side))
                                    if _ext_info:
                                        _o_placed_at = _ext_info.get("placed_at", 0)
                                _agent_open_orders[_uid] = _agent_open_orders.get(_uid, 0) + 1
                                _agent_orders_detail.setdefault(_uid, []).append({
                                    "order_id":  _o.get('i') or _o.get('id'),
                                    "netuid":    int(_nid_str),
                                    "side":      _o_side,
                                    "price":     float(_o.get('p', _o.get('price', 0))),
                                    "quantity":  float(_o.get('q', _o.get('quantity', 0))),
                                    "placed_at": _o_placed_at,
                                })
                    except Exception:
                        continue
                # Augment from engine's external-order registry (UI-submitted orders)
                # since the C++ LOB doesn't include open orders in account IPC responses.
                try:
                    for (_eod_uid, _eod_nid, _eod_dir), _eod_info in _ext_detail.items():
                        if _eod_uid not in _agent_orders_detail or not any(
                            o.get('netuid') == _eod_nid and o.get('side') == _eod_dir
                            for o in _agent_orders_detail.get(_eod_uid, [])
                        ):
                            _agent_open_orders[_eod_uid] = _agent_open_orders.get(_eod_uid, 0) + 1
                            _agent_orders_detail.setdefault(_eod_uid, []).append({
                                "order_id":  None,
                                "netuid":    _eod_nid,
                                "side":      _eod_dir,
                                "price":     _eod_info.get("price", 0.0),
                                "quantity":  _eod_info.get("quantity", 0.0),
                                "placed_at": _eod_info.get("placed_at", 0),
                            })
                except Exception:
                    pass
                _meta = {}
                try:
                    _meta = {
                        "hotkeys":         [str(hk) for hk in self.metagraph.hotkeys],
                        "coldkeys":        [str(ck) for ck in self.metagraph.coldkeys] if hasattr(self.metagraph, 'coldkeys') else [],
                        "stake":           self.metagraph.stake.tolist(),
                        "emission":        self.metagraph.emission.tolist(),
                        "incentive":       self.metagraph.incentive.tolist(),
                        "validator_trust": self.metagraph.validator_trust.tolist(),
                        "validator_permit": self.metagraph.validator_permit.tolist() if hasattr(self.metagraph, 'validator_permit') else [],
                        "dividends":       self.metagraph.dividends.tolist() if hasattr(self.metagraph, 'dividends') else [],
                        "last_update":     self.metagraph.last_update.tolist() if hasattr(self.metagraph, 'last_update') else [],
                    }
                except Exception:
                    pass
                _ingest_url = getattr(getattr(self.config, 'exchange', None), 'data_service_url', '') or ''
                _ingest_block = getattr(state, 'block', self.current_block)
                _ingest_books = len(getattr(state, 'books', {}) or {})
                bt.logging.info(f"Scheduling ingest push: block={_ingest_block} books={_ingest_books} url={_ingest_url}")
                # Exchange constraints for the data service (/exchangeInfo filters +
                # order-API LOT_SIZE/PRICE_FILTER enforcement). The C++ engine owns
                # these (exchange_0.xml); the env overrides exist for hosts whose
                # engine XML differs from the defaults. Cached after first build.
                _exch_constraints = getattr(self, '_exchange_constraints_cache', None)
                if _exch_constraints is None:
                    _exch_constraints = {
                        "min_order_size":  float(os.environ.get("EXCHANGE_MIN_ORDER_SIZE", "0.0001") or 0.0001),
                        "price_decimals":  int(os.environ.get("EXCHANGE_PRICE_DECIMALS", "4") or 4),
                        "volume_decimals": int(os.environ.get("EXCHANGE_VOLUME_DECIMALS", "4") or 4),
                        "max_open_orders": int(os.environ.get("EXCHANGE_MAX_OPEN_ORDERS", "100") or 100),
                    }
                    self._exchange_constraints_cache = _exch_constraints
                _sltp_changed = getattr(getattr(self, 'engine', None), '_sltp_changed', False)
                _live_triggers = dict(getattr(getattr(self, 'engine', None), '_live_triggers', {}))
                if hasattr(self.engine, '_sltp_changed'):
                    self.engine._sltp_changed = False
                # Merge ET fill notices from the previous block's settlement into the
                # current ingest push. The companion drains the same buffer the synapse merge used,
                # on-chain execution completes; by the time the next block arrives it is
                # ready.  Pattern mirrors _pending_reconciliation.
                _pending_et = (_exchange_notices.drain_pending_for_ingest(self.engine)
                               if _exchange_notices is not None else {})
                _state_notices = {str(k): list(v) for k, v in (getattr(state, 'notices', None) or {}).items()}
                for _et_uid, _et_evs in _pending_et.items():
                    _key = str(_et_uid)
                    if _key in _state_notices:
                        _state_notices[_key] = _state_notices[_key] + list(_et_evs)
                    else:
                        _state_notices[_key] = list(_et_evs)
                # Reconciliation for the DB trades write: consume the dedicated ingest
                # snapshot (_send_to_lob already cleared _pending_reconciliation before
                # this push). Same consume-at-push pattern.
                _pending_recon = dict(getattr(self.engine, '_pending_ingest_reconciliation', None) or {})
                if _pending_recon:
                    self.engine._pending_ingest_reconciliation = {}
                _spawn_push(_push_mvtrx({
                    "mode":                "exchange",
                    "network":             getattr(getattr(self.config, 'exchange', None), 'network', '') or '',
                    "timestamp":           int(time.time() * 1e9),
                    "block":               _ingest_block,
                    "books":               _settled_ingest_books(_settled_books, _settled_fill_events),
                    "accounts":            _settled_accounts,
                    # Pools carry whether the subnet can settle at all. Without it the UI
                    # cannot mark a staking-disabled subnet or stop a miner trading one, and the
                    # only feedback is a failed settlement reporting SubtokenDisabled after the
                    # fact. A subnet the chain could not be asked about is left ABSENT rather
                    # than defaulted to enabled.
                    "pools":               _pools_with_subtoken(self, getattr(state, 'pools', None)),
                    "block_events":        list((getattr(self.engine, '_last_chain_state', None) or {}).get('block_events', [])),
                    "delegates":           dict((getattr(self.engine, '_last_chain_state', None) or {}).get('delegates', {})),
                    "chain_balances":      dict((getattr(self.engine, '_last_chain_state', None) or {}).get('balances', {})),
                    "offex_balances":      dict((getattr(self.engine, '_last_chain_state', None) or {}).get('offex_balances', {})),
                    "reconciliation":      _pending_recon,
                    "notices":             _state_notices,
                    "agent_open_orders":   _agent_open_orders,
                    "agent_orders_detail": _agent_orders_detail,
                    "metagraph":           _meta,
                    "validator_uid":       self.uid,
                    "benchmark_agents":    [{"uid": _ba["uid"], "coldkey": _ba.get("coldkey", ""), "hotkey": _ba.get("hotkey", ""), "name": _ba.get("name", "")} for _ba in getattr(self, 'benchmark_agents', [])],
                "proxy_wallets":       getattr(self, 'proxy_wallets_published', {}) or {},
                # Separate key from proxy_wallets on purpose: the swap proxy is address-keyed and
                # permanent, the exchange proxy is uid-keyed and evicted on deregistration. One
                # key for both would let the service serve a swap wallet as an exchange proxy.
                "swap_wallets":        getattr(self, 'swap_wallets_published', {}) or {},
                    "sltp_triggers":       _live_triggers,
                    "exchange_constraints": _exch_constraints,
                    # the per-uid shares of this exchange validator's own weights with their round, block and
                    # time, for the simulation validator's combine; None in observe mode
                    "venue_scores":        venue_payload_for(self),
                    # Per-agent scoring maps (score, kappa, volume, pnl, per-book
                    # vol/fee/pnl) so the exchange agent_snapshots row is populated
                    # like the sim one — from RECONCILED accumulators (see helper).
                    # Without these the exchange snapshot stores score/vol/pnl=0 and
                    # per_book carries only balances → portfolio charts read 0.
                    **self._build_agent_scoring_maps(),
                }, url=_ingest_url))
                # Yield once so the HTTP POST starts sending while the remaining
                # synchronous work (maintain/reward/save scheduling) runs.
                await asyncio.sleep(0)
                response = {"responses": []}
            else:
                start = time.time()
                response = with_capped(response_batch(miner_responses), getattr(self, '_capped_pairs', None))
                bt.logging.debug(f"Serialized Response Batch ({time.time()-start}s)")
                # timed apart: at a seed boundary the attach waits for its drand round
                start = time.time()
                response = await fundamental_seed.attach(self, response, state.timestamp, closed_at=_rp_fwd1)
                response = with_late(response, getattr(self, '_late_states', None))
                bt.logging.debug(f"Step seed attach ({time.time()-start}s)")
                # Inject UI-submitted external orders
                _ext = getattr(self.engine, '_external_instructions', [])
                if _ext:
                    response = with_external(response, _ext)
                    self.engine._external_instructions = []
                    bt.logging.info(f"Injected {len(_ext)} external order(s) into simulation response")
                # Push simulation state to MVTRX data service each tick, built in an executor by _push_sim_state_bg.
                # A state whose query went out was pushed from on_query_sent, in the miners' wait; this push is for a
                # state that sent none (an observing validator, a failed hand-off). Skip when the URL isn't
                # configured so we don't spawn no-op tasks every tick.
                _push_url = self._sim_push_url()
                if _push_url and getattr(self, '_sim_push_ts', None) != state.timestamp:
                    _spawn_push(self._push_sim_state_bg(state, _push_url))

            # GenTRX: poll for round advance and deliver assignments after the
            # mining query completes. Round-check stays triggered per state
            # update (no wall-clock polling) but runs as a BACKGROUND task so
            # the grad-server HTTP (data-status / push_round / health check)
            # and the miner delivery never block the round. Exclusion with the
            # state-update query is enforced by miner_net_lock (held by
            # forward() for its query window, and by _deliver_gentrx_assignments
            # around the one atomic deliver to ALL miners) — so queries and
            # deliveries still never overlap, on the IPC channel or the wire.
            if self._gentrx is not None:
                if self._gentrx_task is not None and not self._gentrx_task.done():
                    # Single-flight: one deliver (~4-6s) per ~5-min round means a
                    # previous task still running at the NEXT state update is a
                    # sign something is genuinely stuck — surface it loudly.
                    gtx_log.warning(
                        "previous poll_and_deliver still running at next state "
                        "update — skipping this cycle (investigate if recurring)")
                else:
                    async def _run_gtx_background():
                        try:
                            # Generous hard bound purely as a stuck-task backstop;
                            # nothing in the round awaits this.
                            await asyncio.wait_for(
                                self._gentrx.poll_and_deliver(), timeout=120.0)
                        except asyncio.TimeoutError:
                            gtx_log.warning(
                                "background poll_and_deliver exceeded 120s — abandoned")
                        except Exception as _gex:
                            bt.logging.warning(
                                f"[GTX] background poll_and_deliver error: {_gex}")
                    self._gentrx_task = asyncio.create_task(_run_gtx_background())
            # Log response data, start state serialization and reporting threads, and return miner instructions to the simulator
            if len(response['responses']) > 0:
                bt.logging.trace(f"RESPONSE : {response}")
            bt.logging.info(f"RATE : {(self.step_rates[-1] if self.step_rates != [] else 0) / 1e9:.2f} STEPS/s | AVG : {(sum(self.step_rates) / len(self.step_rates) / 1e9 if self.step_rates != [] else 0):.2f}  STEPS/s")
            self.step_rates = self.step_rates[-10000:]
            self.last_state_time = time.time()

            # Calculate latest rewards, update miner scores, save state and publish metrics
            _rp_sched0 = time.time()
            self.maintain()
            _forward_done = getattr(state, '_forward_done', None)
            if _forward_done is not None:
                # this state's reward started in the miners' wait; its boundary scoring reads the answers from here
                _forward_done.set()
            else:
                self.reward(state)
            self.save_state()
            self.report()
            _rp_end = time.time()
            bt.logging.info(
                f"[ROUND-PROFILE] recv_norm={_rp_entry - receive_start:.3f}s "
                f"pre={_rp_fwd0 - _rp_entry:.3f}s forward={_rp_fwd1 - _rp_fwd0:.3f}s "
                f"post={_rp_sched0 - _rp_fwd1:.3f}s sched={_rp_end - _rp_sched0:.3f}s "
                f"total={_rp_end - receive_start:.3f}s"
            )
            bt.logging.info(f"State update handled ({time.time()-receive_start}s)")

            return response

        async def _listen(self):
            """
            Thin event loop: delegates IPC receive/respond to the engine.
            """
            fdwatch.watch_loop(asyncio.get_running_loop(), "listener")
            fdwatch.install_loop_handler(asyncio.get_running_loop(), "listener")
            # Startup push — fetch full exchange state (chain + LOB) and push to
            # the data service immediately, before waiting for the first block.
            if self.engine.mode == 'exchange':
                try:
                    bt.logging.info("MVTRX startup push: fetching chain + LOB state...")
                    _t0 = time.time()
                    _cs = await self.engine._fetch_chain_state()
                    if _cs:
                        # Mirror receive()'s auto-discovery so _normalize() has book_ids
                        if not self.engine._book_ids and _cs.get('pools'):
                            self.engine._book_ids = sorted(_cs['pools'].keys())
                            self.engine._update_exchange_config()
                        # Query LOB for current books/accounts/open orders (empty reconciliation
                        # payload triggers a state-only round-trip without on-chain execution).
                        loop = asyncio.get_event_loop()
                        _lob = await loop.run_in_executor(
                            None,
                            lambda: self.engine._send_to_lob(_cs, reconciliation={})
                        )
                        if _lob is not None:
                            _exc_state = _lob.get('state', _lob)
                            if _exc_state:
                                self.engine._last_exchange_state = {
                                    **_exc_state,
                                    'books':    _lob.get('books', {}),
                                    'accounts': _lob.get('accounts', {}),
                                }
                        _ss = self.engine._normalize(_cs)
                        _sm: dict = {}
                        try:
                            _sm = {
                                "hotkeys":         [str(hk) for hk in self.metagraph.hotkeys],
                                "coldkeys":        [str(ck) for ck in self.metagraph.coldkeys] if hasattr(self.metagraph, 'coldkeys') else [],
                                "stake":           self.metagraph.stake.tolist(),
                                "emission":        self.metagraph.emission.tolist(),
                                "incentive":       self.metagraph.incentive.tolist(),
                                "validator_trust": self.metagraph.validator_trust.tolist(),
                                "validator_permit": self.metagraph.validator_permit.tolist() if hasattr(self.metagraph, 'validator_permit') else [],
                            }
                        except Exception:
                            pass
                        # Build open-order detail from the LOB accounts in the startup state
                        _soo: dict = {}
                        _sod: dict = {}
                        for _uid_str, _uid_data in (getattr(_ss, 'accounts', {}) or {}).items():
                            try:
                                _uid = int(_uid_str)
                                if not isinstance(_uid_data, dict):
                                    continue
                                for _nid_str, _acct in _uid_data.items():
                                    if not isinstance(_acct, dict):
                                        continue
                                    for _o in (_acct.get('o') or []):
                                        if not isinstance(_o, dict):
                                            continue
                                        _soo[_uid] = _soo.get(_uid, 0) + 1
                                        _sod.setdefault(_uid, []).append({
                                            "order_id":  _o.get('i') or _o.get('id'),
                                            "netuid":    int(_nid_str),
                                            "side":      int(_o.get('s', _o.get('side', 0))),
                                            "price":     float(_o.get('p', _o.get('price', 0))),
                                            "quantity":  float(_o.get('q', _o.get('quantity', 0))),
                                            "placed_at": int(_o.get('t') or 0) // 1_000_000,
                                        })
                            except Exception:
                                continue
                        bt.logging.info(
                            f"MVTRX startup push: block={_cs.get('block')} "
                            f"books={len(getattr(_ss,'books',{}))} "
                            f"accounts={len(getattr(_ss,'accounts',{}))} "
                            f"pools={len(getattr(_ss,'pools',{}) or {})} "
                            f"open_orders={sum(_soo.values())} "
                            f"({time.time()-_t0:.2f}s)"
                        )
                        _spawn_push(_push_mvtrx({
                            "mode":                "exchange",
                            "network":             getattr(getattr(self.config, 'exchange', None), 'network', '') or '',
                            "timestamp":           int(time.time() * 1e9),
                            "block":               _cs.get('block', self.current_block),
                            "books":               getattr(_ss, 'books', {}) or {},
                            "accounts":            getattr(_ss, 'accounts', {}) or {},
                            "pools":               getattr(_ss, 'pools', None),
                            "reconciliation":      {},
                            "agent_open_orders":   _soo,
                            "agent_orders_detail": _sod,
                            # The scoring maps too: the service builds an agent_snapshots row from
                            # this push for every uid, so a push with accounts and no scoring would
                            # write a whole board of score, volume and PnL zeros between real rows.
                            # load_state() has already run in engine.start(), so these are the
                            # restored values, not warm-up zeros.
                            **self._build_agent_scoring_maps(),
                            "metagraph":           _sm,
                            "validator_uid":       self.uid,
                            "benchmark_agents":    [{"uid": _ba["uid"], "coldkey": _ba.get("coldkey", ""), "hotkey": _ba.get("hotkey", ""), "name": _ba.get("name", "")} for _ba in getattr(self, 'benchmark_agents', [])],
                "proxy_wallets":       getattr(self, 'proxy_wallets_published', {}) or {},
                # Separate key from proxy_wallets on purpose: the swap proxy is address-keyed and
                # permanent, the exchange proxy is uid-keyed and evicted on deregistration. One
                # key for both would let the service serve a swap wallet as an exchange proxy.
                "swap_wallets":        getattr(self, 'swap_wallets_published', {}) or {},
                        }, url=getattr(getattr(self.config, 'exchange', None), 'data_service_url', '')))
                except Exception as _exc:
                    bt.logging.warning(f"MVTRX startup push failed: {_exc}")
            bt.logging.info("Listener loop starting — awaiting engine.receive()...")

            # Liveness probe: if these stop, the event loop is blocked/starved
            # (sync native call on the loop, GIL monopolised, etc.) — if they
            # continue while receive() makes no progress, a specific await hangs.
            async def _listen_heartbeat():
                n = 0
                while True:
                    await asyncio.sleep(30)
                    n += 1
                    bt.logging.debug(f"[hb] listener event loop alive #{n}")
                    if n % 2 == 0:
                        # Dump every task's full await chain (get_stack only reports
                        # one frame for suspended coroutines) down to the awaited
                        # object — pinpoints exactly which await is parked.
                        for t in asyncio.all_tasks():
                            if t is asyncio.current_task():
                                continue
                            try:
                                coro = t.get_coro()
                                chain = []
                                while coro is not None and len(chain) < 12:
                                    fr = getattr(coro, 'cr_frame', None) or getattr(coro, 'gi_frame', None)
                                    if fr is not None:
                                        chain.append(
                                            f"{fr.f_code.co_name}@{fr.f_code.co_filename.rsplit('/', 1)[-1]}:{fr.f_lineno}"
                                        )
                                    nxt = getattr(coro, 'cr_await', None)
                                    if nxt is None:
                                        nxt = getattr(coro, 'gi_yieldfrom', None)
                                    if nxt is None or nxt is coro:
                                        break
                                    if not hasattr(nxt, 'cr_frame') and not hasattr(nxt, 'gi_frame'):
                                        chain.append(f"awaiting {repr(nxt)[:160]}")
                                        break
                                    coro = nxt
                                desc = ' <- '.join(chain)
                            except Exception as _e:
                                desc = f"<chain error: {_e}>"
                            bt.logging.debug(f"[hb] task {t.get_name()}: {desc or '<no frames>'}")
            _hb_task = asyncio.ensure_future(_listen_heartbeat())  # noqa: F841 — keep ref
            import gc
            if getattr(self.config.neuron, "gc_freeze", False):
                gc.collect()
                gc.freeze()
                bt.logging.info(f"[GC] froze {gc.get_freeze_count()} objects")
            if getattr(self.config.neuron, "gc_threshold", ""):
                gc.set_threshold(*(int(x) for x in self.config.neuron.gc_threshold.split(",")))
                bt.logging.info(f"[GC] thresholds {gc.get_threshold()}")
            repeats = RepeatedState()
            skip_repeats = bool(getattr(self.config.neuron, "skip_repeated_state", False))

            # A stop waits on these for the state the engine checkpoints at (cleanup.await_last_state).
            self._listener_thread = threading.current_thread()
            self._listener_stopped = threading.Event()
            try:
                while True:
                    # Shutdown guard: cleanup() sets _cleanup_done and tears down
                    # the executors. Without this break the loop would keep
                    # calling engine.receive() -> run_in_executor on dead
                    # executors, catch "cannot schedule new futures after
                    # shutdown", and spin a tight PD-alert loop (the shutdown
                    # crash-loop). Exit cleanly instead.
                    if getattr(self, '_cleanup_done', False):
                        bt.logging.info("Shutdown in progress — exiting listener loop.")
                        break
                    response = {"responses": []}
                    raw_message = None
                    normalized_state = None
                    answer = True
                    try:
                        raw_message, normalized_state, receive_start = await self.engine.receive()
                        if normalized_state is not None and getattr(self, '_listener_closed', False):
                            bt.logging.warning(
                                f"State at {normalized_state.timestamp} arrived after the stop save began; "
                                "it is not accounted")
                            break
                        if normalized_state is not None and skip_repeats and repeats.skip(normalized_state.timestamp):
                            bt.logging.warning(f"[REPEAT-STATE] state {normalized_state.timestamp} received again "
                                               f"after a late answer: skipped, not answered")
                            answer = False
                            continue
                        if normalized_state is not None:
                            if isinstance(raw_message, (bytes, bytearray)):
                                # opt-in record of the stream, for replaying it offline (STATE_CAPTURE_DIR);
                                # queued for a writer thread, so the loop never waits on the compress and write
                                submit_capture(raw_message, normalized_state.timestamp)
                            if self._scoring_shadow is not None and isinstance(raw_message, (bytes, bytearray)):
                                self._scoring_shadow.tee(raw_message, normalized_state.timestamp)
                                if self._scoring_proc_cutover and \
                                        normalized_state.timestamp % self.config.scoring.interval == 0:
                                    # Eager scoring: ship the boundary's inputs NOW so
                                    # the child computes during the lock-queue delay
                                    # instead of after _reward finally asks. sim_ts is
                                    # the boundary's own timestamp — deterministic and
                                    # main-defined (verify pins to the same values).
                                    from taos.im.validator.debeta import absent_now, presence_shares_now
                                    self._scoring_shadow.tee_score_inputs(
                                        normalized_state.timestamp,
                                        normalized_state.timestamp,
                                        list(self.deregistered_uids),
                                        (self._gentrx.get_scores()
                                         if hasattr(self, '_gentrx') and self._gentrx is not None else {}),
                                        getattr(self, '_gentrx_ema', {}),
                                        trading_ema=dict(getattr(self, '_trading_score_ema', {}) or {}),
                                        trading_ema_n=dict(getattr(self, '_trading_score_ema_n', {}) or {}),
                                        trading_ema_ts=getattr(self, '_trading_score_ema_ts', None),
                                        absent=absent_now(self),
                                        presence=presence_shares_now(self),
                                        debeta_pool_ema={k: dict(v or {}) for k, v in
                                                         (getattr(self, '_debeta_pool_ema', {}) or {}).items()},
                                    )
                            response = await self.handle_state(normalized_state, receive_start)
                    except Exception as ex:
                        # Terminal teardown error: once the executors are gone,
                        # run_in_executor raises "cannot schedule new futures
                        # after shutdown". Retrying can never recover — break.
                        if getattr(self, '_cleanup_done', False) or \
                                "cannot schedule new futures after shutdown" in str(ex):
                            bt.logging.info("Executors shut down — exiting listener loop.")
                            break
                        traceback.print_exc()
                        self.pagerduty_alert(
                            f"Exception in listener loop: {ex}",
                            details={"trace": traceback.format_exc()}
                        )
                        # The answer below still counts as delivered at the engine.
                        self.engine.ask_full_accounts()
                    finally:
                        # Don't attempt to respond during teardown — respond()
                        # also hits run_in_executor/IPC on torn-down resources.
                        if answer and not getattr(self, '_cleanup_done', False):
                            self.engine.respond(raw_message, response)
                        # a reward started in the miners' wait: its scoring waits for this, whatever handle_state's exit
                        _forward_done = getattr(normalized_state, '_forward_done', None)
                        if _forward_done is not None:
                            _forward_done.set()
            finally:
                self._listener_stopped.set()

        def listen(self):
            """
            Synchronous wrapper for the asynchronous `_listen` method.
            """
            try:
                os.nice(-10)
            except PermissionError:
                bt.logging.warning("Cannot set process priority (need sudo for negative nice values)")
            try:
                asyncio.run(self._listen())
            except KeyboardInterrupt:
                print("Listening stopped by user.")

        async def orderbook(self, request : Request) -> dict:
            """
            HTTP route endpoint that receives a complete simulator state update over HTTP,
            parses it, and forwards it to `handle_state`.


            This is the HTTP equivalent of the IPC listener used when running a
            distributed or containerized simulator. It performs:
            - Streaming request‑body read.
            - Basic JSON‑structure validation.
            - Construction of a Ypy‑backed state object.
            - Conversion into a typed MarketSimulationStateUpdate model.
            - Delegation to the main validator processing pipeline.


            Args:
            request (Request): Incoming HTTP request containing a JSON‑encoded simulation state update.


            Returns:
            dict: Serialized simulation response batch.
            """
            bt.logging.info("Received state update from simulator.")
            global_start = time.time()
            start = time.time()
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
            bt.logging.info(f"Retrieved request body ({time.time()-start:.4f}s).")
            if not body:
                return {}
            if body[-3:].decode() != "]}}":
                raise Exception("Incomplete JSON!")
            message = YpyObject(body, 1)
            bt.logging.info(f"Constructed YpyObject ({time.time()-start:.4f}s).")
            state = MarketSimulationStateUpdate.from_ypy(message)
            bt.logging.info(f"Synapse populated ({time.time()-start:.4f}s).")
            del body

            normalized = self.engine._normalize(state)
            normalized.logDir = message['logDir']
            response = await self.handle_state(normalized, global_start)

            bt.logging.info(f"State update processed ({time.time()-global_start}s)")
            return response

        async def account(self, request : Request) -> None:
            """
            HTTP route endpoint for receiving event‑level notifications from the simulator
            (e.g., simulation start, simulation end, error reports, market notices).


            Responsibilities:
            - Immediately forward simulation‑start events to miners.
            - Handle simulation‑end markers.
            - Page the operator on a simulation-failure notice, which ends nothing and reaches no miner.
            - Record and persist error‑report batches.
            - Forward all other event notifications to miners.
            - Trigger alerting for msgpack or simulation integrity errors.

            Args:
            request (Request): HTTP request containing a batch of simulator event messages.

            Returns:
            None | dict: `{"continue": True/False}` when error‑report limits are reached.
            Otherwise returns `None`.
            """
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
            batch = msgspec.json.decode(body)
            bt.logging.info(f"NOTICE : {batch}")
            notices = []
            ended = False
            for message in batch['messages']:
                if message['type'] == 'EVENT_SIMULATION_START':
                    self.simulation_failed_at = None
                    self.engine.on_start(message['timestamp'], FinanceEventNotification.from_json(message).event)
                elif message['type'] == 'EVENT_SIMULATION_END':
                    ended = True
                elif message['type'] == SIMULATION_FAILED_NOTICE:
                    # Not a run end: no on_end, no repository update, no new simulation.
                    self.on_simulation_failed(message)
                elif message['type'] == 'RESPONSES_ERROR_REPORT':
                    dump_file = self.config.neuron.full_path + f"/{self.last_state.config.simulation_id}.{message['timestamp']}.responses.json"
                    _dump_responses(dump_file, self.last_response)
                    error_file = self.config.neuron.full_path + f"/{self.last_state.config.simulation_id}.{message['timestamp']}.error.json"
                    with open(error_file, "w") as f:
                        json.dump(message, f, indent=4)
                    self.msgpack_error_counter += len(message) - 3
                    if self.msgpack_error_counter < 10:
                        self.pagerduty_alert(f"{self.msgpack_error_counter} msgpack deserialization errors encountered in simulator - continuing.", details=message)
                        return { "continue": True }
                    else:
                        self.pagerduty_alert(f"{self.msgpack_error_counter} msgpack deserialization errors encountered in simulator - terminating simulation.", details=message)
                        return { "continue": False }
                # ONE PLACE DECIDES WHAT REACHES MINERS, so the start and the end event answer the
                # same question the same way.
                if not _notice_is_forwarded_to_miners(message['type']):
                    continue
                notice = FinanceEventNotification.from_json(message)
                if not notice:
                    bt.logging.error(f"Unrecognized notification : {message}")
                else:
                    notices.append(notice)
            # the simulation's price band, counted on what reaches miners; never in the forward's way
            try:
                price_band.count_notices(getattr(self, 'engine', None), notices)
            except Exception:
                bt.logging.debug("price band notice count failed", exc_info=True)
            await notify(self, notices)
            if ended:
                self.engine.on_end()

        def on_simulation_failed(self, message: dict) -> None:
            """Page the operator for a run the engine stopped on a failed realization, and hold the
            simulator monitor so the stopped engine stays stopped until it is relaunched."""
            text, details = _simulation_failure_page(message)
            self.simulation_failed_at = time.time()
            bt.logging.error(text)
            self.pagerduty_alert(
                text,
                method="simulation",
                dedup_key=f"simulation-failed:{details['background']}:{details['realization']}:{details['time']}",
                details=details,
                event_class="simulator",
                severity="critical",
            )

        async def sltp_records(self, request: Request):
            """Delegate to the active engine; return [] when no extension installed."""
            if hasattr(self, 'engine') and hasattr(self.engine, 'sltp_records'):
                try:
                    return await self.engine.sltp_records(request)
                except Exception:
                    pass
            return []

        async def sltp_levels(self):
            """Return the engine's trigger snapshot if available, else {}."""
            if hasattr(self, 'engine') and hasattr(self.engine, '_live_triggers'):
                return self.engine._live_triggers
            return {}

        def cleanup_ipc(self):
            """
            Shuts down the query service and releases all POSIX IPC resources.
            """
            cleanup_ipc(self)

        def cleanup_executors(self):
            """
            Shuts down thread and process executors used by the validator.
            """
            cleanup_executors(self)

        def cleanup_event_loop(self):
            """
            Gracefully shuts down the main event loop and any pending tasks.
            """
            cleanup_event_loop(self)

        def cleanup(self):
            """
            Performs full resource cleanup for the validator during shutdown.
            """
            cleanup(self)

    from taos.im.validator.trade import (
        accounting_profile_line, legs_health, match_trade_fifo, report_inventory, update_trade_volumes,
    )
    from taos.im.validator.state_capture import submit_capture
    from taos.im.validator.cleanup import (
        cleanup_ipc, cleanup_executors, cleanup_event_loop, cleanup
    )
    from taos.im.validator.ingest_payload import agent_scoring_maps
    from taos.im.validator.venue_scores import venue_payload_for
from taos.im.validator.persistence import (
        load_state, build_validator_state,
        snapshot_inventory_history, snapshot_realized_pnl_history,
        snapshot_2_level_dict, snapshot_volume_sums, snapshot_trade_volumes,
        snapshot_roundtrip_volumes, snapshot_open_positions,
        construct_save_data_sync, defragment_histories, schedule_save,
        save_state_sync, migrate_sampling_interval, saves_on_stop,
    )
from taos.im.validator import fdwatch

if __name__ == "__main__":
    # Make an unlocatable warning locatable.
    #
    # A Pydantic serializer warning carries no stack, so when one fires there is nothing to point at.
    # This prints the full traceback for the first such warning of a run, once, and then restores the
    # default handler.
    import traceback
    import warnings as _warnings

    _seen_ser_warn = [False]
    _orig_showwarning = _warnings.showwarning

    def _showwarning_with_stack(message, category, filename, lineno, file=None, line=None):
        text = str(message)
        if "Pydantic serializer warnings" in text or "UnexpectedValue" in text:
            if not _seen_ser_warn[0]:
                _seen_ser_warn[0] = True
                try:
                    bt.logging.warning(
                        "PYDANTIC-SER-WARN (first occurrence, stack follows): "
                        + text[:300].replace("\n", " ")
                    )
                    for _ln in "".join(traceback.format_stack()).splitlines()[-24:]:
                        bt.logging.warning("PYDANTIC-SER-WARN | " + _ln.strip()[:200])
                except Exception:
                    pass
        return _orig_showwarning(message, category, filename, lineno, file, line)

    _warnings.showwarning = _showwarning_with_stack

    from taos.im.validator.update import check_repo, classify_changes, update_validator, check_simulator, rebuild_simulator, restart_simulator
    from taos.im.validator.forward import forward, notify, deliver_gentrx
    from taos.im.validator.reward import get_rewards, debeta_for_report, carry_for_report

    if float(platform.freedesktop_os_release()['VERSION_ID']) < 22.04:
        raise Exception("taos validator requires Ubuntu >= 22.04!")

    def _pools_with_subtoken(validator, pools):
        """Attach subtoken_enabled to each pool, cheaply and without ever failing the payload.

        Cached for ten minutes in taos.im.validator.subtoken: a subnet owner toggling staking is
        a rare administrative act, and querying every subnet each block would cost far more than
        the flag is worth. Any failure returns the pools untouched, because losing the whole
        ingest payload over an advisory flag would be a poor trade.
        """
        try:
            from taos.im.validator.subtoken import merge_subtoken_flags, subtoken_flags
            _sub = getattr(getattr(validator, 'subtensor', None), 'substrate', None)
            # cached_only: this runs inside async handle_state, where a synchronous websocket
            # round-trip per subnet (~128 of them) stalls the event loop and everything queued
            # behind it. Serve the cached answer and let the refresh happen on its own thread.
            _flags = subtoken_flags(_sub, [int(k) for k in (pools or {})], cached_only=True)
            return merge_subtoken_flags(pools, _flags)
        except Exception:
            bt.logging.debug("subtoken flag merge skipped", exc_info=True)
            return pools or {}

    class _BittensorLogHandler(logging.Handler):
        """Forward stdlib logging records into bt.logging.

        The validator's engine, chain and reconcile modules log through
        logging.getLogger(__name__): 242 call sites across 8 modules. bittensor installs
        its own logging stack and those records reach none of it, so every one of those
        diagnostics was discarded. build_reconciliation logs unconditionally at INFO on
        every reconciliation cycle, and none of those lines reach the process logs at all.

        That silence costs twice: it hides the state of a running validator, and it makes
        paths like the partial-fill remainder restore unobservable exactly when they need
        checking. Bridging once here fixes all 242 sites without touching a call site, and
        keeps the %s-style formatting they already use.
        """

        # bt.logging emits THROUGH a stdlib logger named "bittensor". Without this guard the
        # bridge is a feedback loop: bt.logging -> stdlib "bittensor" -> this handler ->
        # bt.logging -> ... Each pass prepended another "[bittensor]", and a single
        # "Sent query request" line reached 1776 bytes with ~40 nested prefixes before the
        # filter existed.
        _SKIP_PREFIXES = ("bittensor", "btlogging", "substrateinterface", "websockets")
        _local = threading.local()

        def emit(self, record) -> None:
            name = record.name or ""
            if name.split(".")[0] in self._SKIP_PREFIXES:
                return
            # Reentrancy: anything logged while we are inside bt.logging would come straight
            # back here. One flag per thread, because bt.logging is called from several.
            if getattr(self._local, "busy", False):
                return
            try:
                msg = f"[{record.name}] {record.getMessage()}"
                if record.exc_info:
                    msg += "\n" + logging.Formatter().formatException(record.exc_info)
            except Exception:
                return
            try:
                self._local.busy = True
                if record.levelno >= logging.ERROR:
                    bt.logging.error(msg)
                elif record.levelno >= logging.WARNING:
                    bt.logging.warning(msg)
                elif record.levelno >= logging.INFO:
                    bt.logging.info(msg)
                else:
                    bt.logging.debug(msg)
            except Exception:
                pass
            finally:
                self._local.busy = False

    def _bridge_stdlib_logging_to_bittensor() -> None:
        """Install the bridge on the root logger, once.

        Defaults to INFO rather than DEBUG: several bridged modules log per order at debug
        level, and this box has filled its disk with engine logs before. Raise it with
        TAOS_STDLIB_LOG_LEVEL=DEBUG when investigating.
        """
        root = logging.getLogger()
        if any(isinstance(h, _BittensorLogHandler) for h in root.handlers):
            return
        name = os.environ.get("TAOS_STDLIB_LOG_LEVEL", "INFO").upper()
        level = getattr(logging, name, logging.INFO)
        handler = _BittensorLogHandler()
        handler.setLevel(level)
        root.addHandler(handler)
        # The root logger defaults to WARNING, which would drop INFO records before any
        # handler sees them, so the handler level alone is not enough.
        if root.level == logging.NOTSET or root.level > level:
            root.setLevel(level)
        bt.logging.info(
            f"stdlib logging bridged into bt.logging at {name} "
            f"({len(root.handlers)} root handler(s)); "
            f"set TAOS_STDLIB_LOG_LEVEL to change")

    # Apply logging config before any bt.logging calls — bt.logging starts in
    # Default/WARNING state at import time and never auto-applies CLI flags.
    # Use direct set_* calls (same pattern as BaseNeuron.__init__ and subprocesses)
    # because bt.logging(config=...) can silently fall through to enable_default()
    # if _extract_logging_config returns the wrong object.
    _cfg_lc = getattr(Validator.config(), 'logging', None)
    if getattr(_cfg_lc, 'trace', False):
        bt.logging.set_trace()
    elif getattr(_cfg_lc, 'debug', False):
        bt.logging.set_debug()
    else:
        bt.logging.set_info()
    _bridge_stdlib_logging_to_bittensor()
    bt.logging.info("Initializing validator...")
    from taos.im.validator.http_surface import api_server_options, make_app
    app = make_app()

    # STATE-INGEST ROUTES ARE LOCAL-ONLY. /orderbook and /account accept simulator state and notices,
    # so only the simulator on this host may reach them. Miners are unaffected (the validator queries
    # them outbound), and only these two paths are restricted, so /metrics and /sltp are untouched.
    from taos.im.validator.net_guard import install_state_ingest_guard
    install_state_ingest_guard(app, log=bt.logging.warning)
    validator = Validator()
    try:
        app.include_router(validator.router)

        bt.logging.info("Starting background threads...")
        threads = []
        engine_mode = getattr(validator.config, 'engine', 'simulation')

        # For exchange mode the block-monitoring loop drives everything;
        # for simulation mode uvicorn drives everything (simulator pushes state).
        # Build the background thread list accordingly.
        background_targets = [('Monitor', validator.monitor)]
        try:
            from taos.im.validator.exetrx import setup_attrs as _setup_sltp_attrs
            _setup_sltp_attrs(validator, engine_mode)
        except ImportError:
            validator.sltp_enabled = False
        # Observe-mode validators don't run agents and never launch the SL/TP
        # service, so don't monitor (and pointlessly try to PM2-restart) a
        # process that doesn't exist — it just spams ERROR logs.
        if bool(getattr(getattr(validator.config, 'neuron', None), 'observe', False)):
            validator.sltp_enabled = False
        if getattr(validator, 'sltp_enabled', False):
            background_targets.append(('SLTPMonitor', validator.monitor_sltp))
        if engine_mode == 'exchange':
            # Absorb POST /MarketSimulationStateUpdate from simulation validators that
            # query this axon. Return 404 (not 200) so the dendrite skips synapse
            # body-parsing and won't raise a ValidationError for missing fields.
            from fastapi.responses import JSONResponse as _JSONResponse
            @app.post("/MarketSimulationStateUpdate")
            async def _sim_stub():
                return _JSONResponse(status_code=404, content={"message": "exchange mode"})

            import logging as _logging
            class _SuppressSimStateLog(_logging.Filter):
                def filter(self, record):
                    return "MarketSimulationStateUpdate" not in record.getMessage()
            _logging.getLogger("uvicorn.access").addFilter(_SuppressSimStateLog())

            # Listen runs in the main thread below; uvicorn is a background thread.
            background_targets.append(('API', lambda: uvicorn.run(app, **api_server_options(validator.config))))
        else:
            # Simulation mode: Listen is a background thread; uvicorn runs below.
            background_targets.append(('Listen', validator.listen))

        for name, target in background_targets:
            try:
                bt.logging.info(f"Starting {name} thread...")
                thread = Thread(target=target, daemon=True, name=name)
                thread.start()
                threads.append(thread)
            except Exception as ex:
                validator.pagerduty_alert(f"Exception starting {name} thread: {ex}")
                raise

        time.sleep(1)
        for thread in threads:
            if not thread.is_alive():
                validator.pagerduty_alert(f"Failed to start {thread.name} thread!")
                raise RuntimeError(f"Thread '{thread.name}' failed to start")

        bt.logging.info("All threads running. Starting FastAPI server and main event loop...")

        def run_main_loop():
            """Run the pre-created main event loop."""
            async def keep_alive():
                bt.logging.info("Main event loop started for background tasks")
                bt.logging.debug(f"[MAINLOOP] Thread: {threading.current_thread().name}")
                bt.logging.debug(f"[MAINLOOP] Loop: {id(validator.main_loop)}")
                try:
                    while True:
                        await asyncio.sleep(1)
                except KeyboardInterrupt:
                    bt.logging.info("Main event loop stopping...")
            loop = validator.main_loop
            asyncio.set_event_loop(loop)
            validator._main_loop_ready.set()
            bt.logging.debug(f"[MAINLOOP] Running loop: {id(loop)}")
            try:
                loop.run_until_complete(keep_alive())
            finally:
                loop.close()

        main_loop_thread = Thread(target=run_main_loop, daemon=True, name='main')
        main_loop_thread.start()
        threads.append(main_loop_thread)
        time.sleep(0.5)

        if engine_mode == 'exchange':
            bt.logging.info("Exchange mode: running block monitoring loop in main thread...")
            validator.listen()   # blocks; errors are visible and process dies on crash
        else:
            _api = api_server_options(validator.config)
            bt.logging.info(f"Starting FastAPI server on {_api['host']}:{_api['port']}...")
            uvicorn.run(app, **api_server_options(validator.config))
    except KeyboardInterrupt:
        bt.logging.info("Keyboard interrupt received")
    except Exception as ex:
        bt.logging.error(f"Fatal error: {ex}")
        bt.logging.debug(traceback.format_exc())
        sys.exit(1)