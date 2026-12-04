# SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
from __future__ import annotations

import os
import gc
import math
import time
import shutil
import asyncio
import traceback
import msgpack
import aiofiles
import aiofiles.os
import torch

from collections import defaultdict, deque
from pathlib import Path
from datetime import datetime
from typing import TYPE_CHECKING

import bittensor as bt

from taos.im.utils.save import save_state_worker
from taos.im.protocol.models import TradeInfo
from taos.im.validator.debeta import sum_hist_2level, sum_hist_1level
from taos.im.validator import fundamental_seed
from taos.im.protocol.events import trade_event_from_wire

if TYPE_CHECKING:
    from taos.im.neurons.validator import Validator


def sanitize_recent_trades(book_trades) -> tuple[list, int]:
    """Drop restored trades whose id is not the engine's integer id.

    A trade id must be the raw engine integer: it goes back into the engine as `ExecutedFill`, where
    `tradeId` is `std::optional<uint64_t>`, and a string there throws `std::bad_cast` and drops the
    whole batch. `TradeInfo.model_construct` skips validation (hot path), so a bad id passes silently
    on load and only bites later at `model_dump`, in a different module, as a serializer warning.

    Such an id cannot be repaired: an id of the synthetic `x:<extrinsic>:<agent>:<direction>:<p|f>` shape
    names no recorded trade, so there is nothing to join it to, and guessing one would split the trade's
    identity.

    A missing or null id is KEPT: a pre-settlement trade legitimately has no id yet, and dropping
    those would lose real trades, which is worse than the warning.
    """
    kept: list = []
    dropped = 0
    for t in book_trades:
        tid = t.get("i") if isinstance(t, dict) else None
        if tid is None:
            kept.append(t)
            continue
        if isinstance(tid, bool) or isinstance(tid, float):
            dropped += 1
            continue
        if isinstance(tid, int):
            if tid < 0:
                dropped += 1
                continue
            kept.append(t)
            continue
        # A msgpack round-trip can stringify a number; that id IS joinable, so coerce rather than drop.
        try:
            coerced = int(str(tid).strip())
        except (TypeError, ValueError):
            dropped += 1
            continue
        if coerced < 0:
            dropped += 1
            continue
        fixed = dict(t)
        fixed["i"] = coerced
        kept.append(fixed)
    return kept, dropped


def sanitize_miner_trades(book_trades) -> tuple[list, int]:
    """Drop restored miner trades that cannot answer the questions their consumers ask of them.

    `recent_miner_trades` holds [notice_dict, role] pairs and is restored with
    `TradeEvent.model_construct(**t)`, which skips validation. `takerFee` is a property returning
    `self.Tf`, so an entry persisted without the fee fields comes back as an object with no such
    attribute and metrics publishing dies on it: 'TradeEvent' object has no attribute 'Tf', four times
    in the 40 minutes after the producer was fixed, because the buffer keeps five entries per uid per
    book and the old ones survive until fresh trades displace them.

    Not repaired, dropped. A fee cannot be reconstructed after the fact, and substituting zero would
    understate cost wherever fees are real, which is worse than losing one historical slot from a
    rolling five-entry buffer.
    """
    kept: list = []
    dropped = 0
    for entry in book_trades or []:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            dropped += 1
            continue
        notice = entry[0]
        if not isinstance(notice, dict) or "Mf" not in notice or "Tf" not in notice:
            dropped += 1
            continue
        # The id must satisfy the SAME rule as sanitize_recent_trades, through the same function.
        #
        # These two sanitisers drifted: this one validated fees and ignored the id, the other validated
        # the id and ignored fees. An entry with good fees and a synthetic
        # x:0x<extrinsic>:<uid>:<direction>:<p|f> id therefore passed both, and the stack capture caught
        # it still tripping the serializer at validator.py:1894 (_prepare_reporting_data) four minutes
        # after this sanitiser had run. Two implementations of one criterion is the defect; sharing the
        # implementation is the fix.
        id_ok, id_dropped = sanitize_recent_trades([notice])
        if id_dropped or not id_ok:
            dropped += 1
            continue
        kept.append([id_ok[0], entry[1]])
    return kept, dropped


def _snap_hist3(h):
    """Deep-copy a {k1:{k2:{ts:val}}} de-beta history for persistence (tolerate concurrent mutation)."""
    return {k1: {k2: dict(tsd) for k2, tsd in d2.items()} for k1, d2 in (h or {}).items()}


def _snap_hist2(h):
    """Deep-copy a {k:{ts:val}} de-beta history for persistence."""
    return {k: dict(tsd) for k, tsd in (h or {}).items()}


_DEBETA_HIST3 = ("debeta_capbuy_hist", "debeta_capsell_hist", "debeta_realbuy_hist", "debeta_realsell_hist", "debeta_mtm_hist", "debeta_invsum_hist", "debeta_cp_hist",
                 "debeta_heldn_hist", "debeta_heldinv_hist", "debeta_helddrift_hist", "debeta_notional_hist",
                 "debeta_mtm_alt_hist", "debeta_invsum_alt_hist", "debeta_mtm_co_hist", "debeta_invsum_co_hist",
                 "debeta_maker_buy_notional_hist", "debeta_maker_sell_notional_hist", "debeta_at_best_hist", "debeta_best_size_hist",
                 "debeta_conj_hist", "debeta_captkbuy_hist", "debeta_captksell_hist")
_DEBETA_HIST2 = ("debeta_invn_hist", "debeta_drift_hist", "debeta_invn_alt_hist", "debeta_drift_alt_hist", "debeta_conj_farm_hist",
                 "debeta_invn_co_hist", "debeta_drift_co_hist",
                 "debeta_msg_hist", "debeta_fill_hist", "debeta_dusttake_hist", "debeta_dustmake_hist")


def _load_class_vectors(raw) -> dict:
    """``{class name: {'making': {uid: share}, 'skill': {uid: share}}}`` from a saved state, uids as ints."""
    out = {}
    for name, v in (raw or {}).items():
        out[str(name)] = {leg: {int(u): float(x) for u, x in ((v or {}).get(leg) or {}).items()}
                          for leg in ("making", "skill")}
    return out


def load_young_books(raw) -> dict:
    """A saved ``debeta_young_books`` as trade.note_young_books keeps it, its keys and times as ints; {} for none."""
    raw = raw or {}
    since = {int(b): int(t) for b, t in (raw.get("since") or {}).items()}
    return {"span": int(raw.get("span") or 0), "since": since} if since else {}


def load_rule_history(raw) -> dict:
    """A saved ``debeta_rule_history`` as reward.apply_rule_dials keeps it: {key: {uid: {window: alpha}}}, the uid and
    the window as ints; {} for none."""
    return {str(k): {int(u): {int(w): float(a) for w, a in (ws or {}).items()} for u, ws in (us or {}).items()}
            for k, us in (raw or {}).items()}


def build_debeta_state(self) -> dict:
    """The de-beta block of the validator-state file: the TIMESTAMPED HISTORIES (making window + skill
    window) plus the reconstruction STATE (per-book inventory + last price). The running sums are rebuilt
    from the histories on load, so running == sum(history within window) holds by construction.

    One function for both writers. Main's save and the scoring child's save offload (scoring_shadow
    .child_save_validator_state, the file that is actually written while the cutover service runs) each
    spelled their own block, and the child's had none of these keys: every restart with the shadow on
    started the 24-hour making window from zero. Duck-typed: `self` is the Validator or the ShadowState."""
    out = {name: _snap_hist3(getattr(self, name, {})) for name in _DEBETA_HIST3}
    out["debeta_cpc_hist"] = {int(c): _snap_hist3(h) for c, h in (getattr(self, "debeta_cpc_hist", {}) or {}).items()}
    out.update({name: _snap_hist2(getattr(self, name, {})) for name in _DEBETA_HIST2})
    out["debeta_inv"] = {b: dict(u) for b, u in (getattr(self, 'debeta_inv', {}) or {}).items()}
    out["debeta_pending_inv"] = {int(b): [[int(r), int(u), float(q)] for r, u, q in rows]
                                 for b, rows in (getattr(self, 'debeta_pending_inv', {}) or {}).items() if rows}
    out["debeta_block_hist"] = {str(k): [[int(c), [int(u) for u in us], float(n)] for c, us, n in rows]
                                for k, rows in (getattr(self, 'debeta_block_hist', {}) or {}).items() if rows}
    out["debeta_plast"] = dict(getattr(self, 'debeta_plast', {}) or {})
    # the alternative mark's leg (0.6.5): its own inventory and last mark, so its path continues after a restart
    out["debeta_inv_alt"] = {b: dict(u) for b, u in (getattr(self, 'debeta_inv_alt', {}) or {}).items()}
    out["debeta_plast_alt"] = dict(getattr(self, 'debeta_plast_alt', {}) or {})
    # the close-out mark's leg: its own inventory, last mark and each uid's standing adjustment
    out["debeta_inv_co"] = {b: dict(u) for b, u in (getattr(self, 'debeta_inv_co', {}) or {}).items()}
    out["debeta_plast_co"] = dict(getattr(self, 'debeta_plast_co', {}) or {})
    out["debeta_adj_co"] = {u: dict(b) for u, b in (getattr(self, 'debeta_adj_co', {}) or {}).items() if b}
    # the conjunction's per-book references and the previous state's time (0.6.6), so a resume or a restart goes on
    # from them instead of warming again
    out["debeta_conj_ref"] = {int(b): [r[0], r[1]] for b, r in (getattr(self, 'debeta_conj_ref', {}) or {}).items()}
    out["debeta_conj_clock"] = dict(getattr(self, 'debeta_conj_clock', None) or {})
    # the run-boundary handover (0.6.6): the classes' last paid vectors and a handover in progress, so a restart
    # inside the lookback resumes it
    out["debeta_class_vectors"] = dict(getattr(self, '_debeta_class_vectors', None) or {})
    out["debeta_handover"] = dict(getattr(self, '_debeta_handover', None) or {})
    # the books a layout change added and when (0.6.7), so a restart inside the lookback keeps the bar where it was
    out["debeta_young_books"] = dict(getattr(self, '_debeta_young_books', None) or {})
    # the skill persistence history (scoring.debeta.skill_persist_windows), so a restart keeps the windows behind it
    out["debeta_rule_history"] = {str(k): {str(u): {str(w): float(a) for w, a in (ws or {}).items()}
                                           for u, ws in (us or {}).items()}
                                  for k, us in (getattr(self, '_debeta_rule_history', None) or {}).items()}
    return out


def build_validator_state(
    self: Validator,
    inventory_snapshot,
    realized_pnl_snapshot,
    volume_sums_snapshots,
    trade_volumes_snapshot,
    roundtrip_volumes_snapshot,
    open_positions_snapshot
):
    """Assemble validator state dict from all snapshots.

    This method is shared by both sync and async construction paths
    to ensure consistency and maintainability.

    Args:
        inventory_snapshot (dict): Snapshot of inventory_history.
        realized_pnl_snapshot (dict): Snapshot of realized_pnl_history.
        volume_sums_snapshots (dict): Dictionary containing all volume sum snapshots.
        trade_volumes_snapshot (dict): Snapshot of trade_volumes.
        roundtrip_volumes_snapshot (dict): Snapshot of roundtrip_volumes.
        open_positions_snapshot (dict): Snapshot of open_positions.

    Returns:
        dict: Complete validator state containing step, simulation_timestamp, hotkeys,
            scores, activity_factors, pnl_factors, and all snapshot data.
    """
    return {
        "step": self.step,
        "simulation_timestamp": self.simulation_timestamp,
        "hotkeys": self.hotkeys,
        "scores": [score.item() for score in self.scores],
        "gentrx_scores": [score.item() for score in self.gentrx_scores],
        "activity_factors": self.activity_factors,
        "pnl_factors": self.pnl_factors,
        "trading_score_ema": dict(getattr(self, '_trading_score_ema', {}) or {}),
        "trading_score_ema_ts": getattr(self, '_trading_score_ema_ts', None),
        "trading_score_ema_n": dict(getattr(self, '_trading_score_ema_n', {}) or {}),
        # the proportional making pool's smoothed term and share; empty under the rank default
        "debeta_pool_ema": {k: dict(v or {}) for k, v in (getattr(self, '_debeta_pool_ema', {}) or {}).items()},
        "inventory_history": inventory_snapshot,
        "kappa_values": self.kappa_values,
        # the step seed's secret for the run, its commitment and the ended run's reveal, and the clock-skew samples, so
        # a restart mid-run keeps seeding under the committed secret
        **fundamental_seed.state_to_save(self),
        # the run change on the new clock, so a restart inside the window still strips each run on its own
        "debeta_seam_ts": getattr(self, 'debeta_seam_ts', None),
        "realized_pnl_history": realized_pnl_snapshot,
        "open_positions": open_positions_snapshot,
        "unnormalized_scores": self.unnormalized_scores,
        "deregistered_uids": self.deregistered_uids,
        "trade_volumes": trade_volumes_snapshot,
        "roundtrip_volumes": roundtrip_volumes_snapshot,
        "volume_sums": volume_sums_snapshots['volume_sums'],
        "maker_volume_sums": volume_sums_snapshots['maker_volume_sums'],
        "taker_volume_sums": volume_sums_snapshots['taker_volume_sums'],
        "self_volume_sums": volume_sums_snapshots['self_volume_sums'],
        "roundtrip_volume_sums": volume_sums_snapshots['roundtrip_volume_sums'],
        # De-beta (P8/E5/P11) fill-stream accumulators, windowed exactly like trade_volumes. Shared with
        # the scoring child's save offload so the two writers cannot drift (see build_debeta_state).
        **build_debeta_state(self),
        # Persist the rolling request/timeout accumulators so a restart doesn't
        # reset them and force a fresh ~100-request (~12 min) blackout before the
        # miner_gauges requests/timeouts/call_time series reappear in Grafana.
        # Per-uid dict + call_time list are copied to tolerate concurrent
        # update_stats() mutation on the main loop (no await between here).
        "miner_stats": snapshot_miner_stats(self),
        "miner_presence": snapshot_miner_presence(self),
        "layout": scored_layout(self),
    }


def scored_layout(self) -> dict | None:
    """The layout the saved records are scored on (book_layout.layout_of), so a load onto another layout knows where
    each class's records belong."""
    from taos.im.validator.book_layout import layout_of
    return getattr(self, '_scored_layout', None) or layout_of(getattr(self, 'simulation', None))


def snapshot_miner_stats(self: Validator):
    """Serialize per-miner statistics for the saved-state file."""
    return {
        uid: {
            "requests": s.get("requests", 0),
            "timeouts": s.get("timeouts", 0),
            "failures": s.get("failures", 0),
            "rejections": s.get("rejections", 0),
            "call_time": list(s.get("call_time", [])),
        }
        for uid, s in dict(getattr(self, "miner_stats", {})).items()
        if isinstance(s, dict)
    }


def snapshot_miner_presence(self: Validator):
    """Serialize the per-miner query-outcome windows the de-beta presence gate reads (forward.update_stats
    keeps them as bounded deques of HTTP-200 outcomes). Persisted so a restart does not presume every
    miner present until the window refills: during that refill a miner that went dark before the restart
    is scored on its in-window fills as if it were still answering."""
    out = {}
    for uid, outcomes in dict(getattr(self, "miner_presence", {}) or {}).items():
        try:
            out[int(uid)] = [1 if o else 0 for o in list(outcomes)]
        except (TypeError, ValueError):
            continue
    return out


def restore_miner_presence(self: Validator, loaded, window: int) -> int:
    """Rebuild the presence deques from a saved snapshot; returns the number of uids restored. The deque
    keeps the last `window` outcomes, so a saved window longer than the configured one is trimmed from the
    left, and a shorter one stays partial (present until full, as a fresh validator treats it)."""
    from collections import deque
    if not isinstance(loaded, dict):
        return 0
    presence = getattr(self, "miner_presence", None)
    if not isinstance(presence, dict):
        presence = self.miner_presence = {}
    n = max(int(window or 50), 1)
    restored = 0
    for uid_key, outcomes in loaded.items():
        try:
            uid = int(uid_key)
        except (TypeError, ValueError):
            continue
        if uid < 0 or uid >= self.effective_max_uids:
            continue
        if not isinstance(outcomes, (list, tuple)):
            continue
        presence[uid] = deque((bool(o) for o in outcomes), maxlen=n)
        restored += 1
    return restored


def build_save_light_fields(self: Validator) -> dict:
    """The main-only fields of the validator save file, shipped to the scoring
    service when it writes the file from its replica (save offload). Cheap
    copies, built on the main loop so they are atomic wrt round handling."""
    return {
        "step": self.step,
        "simulation_timestamp": self.simulation_timestamp,
        "hotkeys": list(self.hotkeys),
        "scores": [score.item() for score in self.scores],
        "gentrx_scores": [score.item() for score in self.gentrx_scores],
        "unnormalized_scores": dict(self.unnormalized_scores),
        "deregistered_uids": list(self.deregistered_uids),
        "trading_score_ema": dict(getattr(self, '_trading_score_ema', {}) or {}),
        "trading_score_ema_ts": getattr(self, '_trading_score_ema_ts', None),
        "trading_score_ema_n": dict(getattr(self, '_trading_score_ema_n', {}) or {}),
        # the proportional making pool's smoothed term and share; empty under the rank default
        "debeta_pool_ema": {k: dict(v or {}) for k, v in (getattr(self, '_debeta_pool_ema', {}) or {}).items()},
        "miner_stats": snapshot_miner_stats(self),
        "miner_presence": snapshot_miner_presence(self),
        "layout": scored_layout(self),
    }


def snapshot_inventory_history(self: Validator):
    """Serialize the inventory history for the saved-state file."""
    result = {}
    for uid in range(self.effective_max_uids):
        if uid in self.inventory_history and self.inventory_history[uid]:
            result[uid] = {ts: dict(books) for ts, books in self.inventory_history[uid].items()}
    return result


def snapshot_realized_pnl_history(self: Validator):
    """Serialize the realized-PnL history for the saved-state file."""
    result = {}
    for uid in range(self.effective_max_uids):
        if uid in self.realized_pnl_history:
            result[uid] = {ts: dict(books) for ts, books in self.realized_pnl_history[uid].items()}
    return result


def snapshot_2_level_dict(self: Validator, source_dict):
    """Serialize a ``{uid: {book: value}}`` mapping for the saved-state file.

    Args:
        source_dict: The two-level mapping to serialize.
    """
    result = {}
    for uid in range(self.effective_max_uids):
        if uid in source_dict:
            result[uid] = dict(source_dict[uid])
    return result


def snapshot_volume_sums(self: Validator):
    """Serialize per-miner volume sums for the saved-state file."""
    return {
        'volume_sums':           snapshot_2_level_dict(self, self.volume_sums),
        'maker_volume_sums':     snapshot_2_level_dict(self, self.maker_volume_sums),
        'taker_volume_sums':     snapshot_2_level_dict(self, self.taker_volume_sums),
        'self_volume_sums':      snapshot_2_level_dict(self, self.self_volume_sums),
        'roundtrip_volume_sums': snapshot_2_level_dict(self, self.roundtrip_volume_sums),
    }


def snapshot_trade_volumes(self: Validator):
    """Serialize per-miner trade-volume windows for the saved-state file."""
    result = {}
    for uid in range(self.effective_max_uids):
        if uid not in self.trade_volumes:
            continue
        result[uid] = {
            book_id: {role: dict(volumes) for role, volumes in roles.items()}
            for book_id, roles in self.trade_volumes[uid].items()
        }
    return result


def snapshot_roundtrip_volumes(self: Validator):
    """Serialize per-miner roundtrip volumes for the saved-state file."""
    result = {}
    for uid in range(self.effective_max_uids):
        if uid not in self.roundtrip_volumes:
            continue
        result[uid] = {book_id: dict(volumes) for book_id, volumes in self.roundtrip_volumes[uid].items()}
    return result


def snapshot_open_positions(self: Validator):
    """Serialize per-miner open positions for the saved-state file."""
    result = {}
    for uid in range(self.effective_max_uids):
        if uid not in self.open_positions:
            continue
        result[uid] = {
            book_id: {
                'longs':  list(pos.get('longs',  [])),
                'shorts': list(pos.get('shorts', [])),
            }
            for book_id, pos in self.open_positions[uid].items()
        }
    return result


def construct_save_data_sync(self: Validator):
    """Synchronously build all state data for saving.

    Constructs both simulation and validator state by calling each step method
    directly in sequence. This is the synchronous alternative to the async
    construction path.

    Returns:
        tuple: Three-element tuple containing:
            - simulation_state_data (dict): Simulation state dictionary.
            - validator_state_data (dict): Validator state dictionary.
            - prep_time (float): Total time spent preparing the data in seconds.
    """
    start = time.time()
    bt.logging.debug("Preparing state for saving (sync)...")

    simulation_state_data = self.engine.build_simulation_state()

    bt.logging.debug("Creating snapshots...")
    snapshot_start = time.time()

    inventory_snapshot = snapshot_inventory_history(self)
    realized_pnl_snapshot = snapshot_realized_pnl_history(self)
    volume_sums_snapshots = snapshot_volume_sums(self)
    trade_volumes_snapshot = snapshot_trade_volumes(self)
    roundtrip_volumes_snapshot = snapshot_roundtrip_volumes(self)
    open_positions_snapshot = snapshot_open_positions(self)

    bt.logging.debug(f"Created snapshots ({time.time()-snapshot_start:.4f}s)")

    validator_state_data = build_validator_state(
        self,
        inventory_snapshot,
        realized_pnl_snapshot,
        volume_sums_snapshots,
        trade_volumes_snapshot,
        roundtrip_volumes_snapshot,
        open_positions_snapshot
    )

    prep_time = time.time() - start
    bt.logging.info(f"Prepared save data sync ({prep_time:.4f}s)")
    return simulation_state_data, validator_state_data, prep_time


async def construct_save_data_async(self: Validator):
    """Asynchronously build all state data for saving.

    Constructs both simulation and validator state by running each step method
    in an executor thread pool and yielding control between steps. This allows
    other async operations to continue while state preparation is in progress.

    Returns:
        tuple: Three-element tuple containing:
            - simulation_state_data (dict): Simulation state dictionary.
            - validator_state_data (dict): Validator state dictionary.
            - prep_time (float): Total time spent preparing the data in seconds.
    """
    start = time.time()
    bt.logging.debug("Preparing state for saving (async)...")
    loop = asyncio.get_event_loop()

    simulation_state_data = await loop.run_in_executor(
        self.save_state_executor,
        self.engine.build_simulation_state
    )
    await asyncio.sleep(0)

    validator_state_data = await construct_validator_state_async(self)

    prep_time = time.time() - start
    bt.logging.info(f"Prepared save data async ({prep_time:.4f}s)")
    return simulation_state_data, validator_state_data, prep_time


async def construct_validator_state_async(self: Validator):
    """Build only the validator-state dict (snapshot hops on the save executor,
    yielding between steps). Split out of construct_save_data_async so the
    save-offload fallback can construct it without re-building simulation state."""
    loop = asyncio.get_event_loop()

    bt.logging.debug("Creating snapshots...")
    snapshot_start = time.time()

    inventory_snapshot = await loop.run_in_executor(
        self.save_state_executor,
        lambda: snapshot_inventory_history(self)
    )
    await asyncio.sleep(0)

    realized_pnl_snapshot = await loop.run_in_executor(
        self.save_state_executor,
        lambda: snapshot_realized_pnl_history(self)
    )
    await asyncio.sleep(0)

    volume_sums_snapshots = await loop.run_in_executor(
        self.save_state_executor,
        lambda: snapshot_volume_sums(self)
    )
    await asyncio.sleep(0)

    trade_volumes_snapshot = await loop.run_in_executor(
        self.save_state_executor,
        lambda: snapshot_trade_volumes(self)
    )
    await asyncio.sleep(0)

    roundtrip_volumes_snapshot = await loop.run_in_executor(
        self.save_state_executor,
        lambda: snapshot_roundtrip_volumes(self)
    )
    await asyncio.sleep(0)

    open_positions_snapshot = await loop.run_in_executor(
        self.save_state_executor,
        lambda: snapshot_open_positions(self)
    )
    await asyncio.sleep(0)

    bt.logging.debug(f"Created snapshots ({time.time()-snapshot_start:.4f}s)")

    return build_validator_state(
        self,
        inventory_snapshot,
        realized_pnl_snapshot,
        volume_sums_snapshots,
        trade_volumes_snapshot,
        roundtrip_volumes_snapshot,
        open_positions_snapshot
    )


def defragment_histories(self: Validator):
    """Rebuild history dicts to eliminate memory fragmentation.

    Reconstructs all major history and volume tracking dictionaries to reduce
    memory fragmentation that accumulates over time from repeated insertions
    and deletions. This helps maintain consistent memory usage patterns.

    The following structures are defragmented:
        - inventory_history
        - realized_pnl_history
        - trade_volumes
        - roundtrip_volumes
        - volume_sums (all variants)

    Side Effects:
        Triggers garbage collection after rebuilding all structures.
    """
    start = time.time()
    bt.logging.info("Defragmenting history structures...")

    # Rebuild inventory_history
    new_inv = {}
    for uid, hist in self.inventory_history.items():
        if hist:
            new_inv[uid] = {ts: dict(books) for ts, books in hist.items()}
    self.inventory_history = new_inv

    # Rebuild realized_pnl_history
    new_pnl = defaultdict(lambda: defaultdict(dict))
    for uid, timestamps in self.realized_pnl_history.items():
        for ts, books in timestamps.items():
            new_pnl[uid][ts] = dict(books)
    self.realized_pnl_history = new_pnl

    # Rebuild trade_volumes
    new_volumes = {}
    for uid, books in self.trade_volumes.items():
        new_volumes[uid] = {}
        for book_id, roles in books.items():
            new_volumes[uid][book_id] = {
                role: dict(volumes) for role, volumes in roles.items()
            }
    self.trade_volumes = new_volumes

    # Rebuild roundtrip_volumes
    new_rt = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for uid, books in self.roundtrip_volumes.items():
        for book_id, volumes in books.items():
            for ts, vol in volumes.items():
                new_rt[uid][book_id][ts] = vol
    self.roundtrip_volumes = new_rt

    # Rebuild volume sums (convert defaultdict to regular dict then back)
    self.volume_sums = defaultdict(lambda: defaultdict(float), {
        uid: dict(books) for uid, books in self.volume_sums.items()
    })
    self.maker_volume_sums = defaultdict(lambda: defaultdict(float), {
        uid: dict(books) for uid, books in self.maker_volume_sums.items()
    })
    self.taker_volume_sums = defaultdict(lambda: defaultdict(float), {
        uid: dict(books) for uid, books in self.taker_volume_sums.items()
    })
    self.self_volume_sums = defaultdict(lambda: defaultdict(float), {
        uid: dict(books) for uid, books in self.self_volume_sums.items()
    })
    self.fee_sums = defaultdict(lambda: defaultdict(float), {
        uid: dict(books) for uid, books in getattr(self, 'fee_sums', {}).items()
    })
    self.roundtrip_volume_sums = defaultdict(lambda: defaultdict(float), {
        uid: dict(books) for uid, books in self.roundtrip_volume_sums.items()
    })

    gc.collect()
    bt.logging.info(f"Defragmentation complete ({time.time()-start:.4f}s)")


# How many levels _stream_pack recurses before packing a value whole. 2 =>
# top-level map + one level into each value (per-UID for the {uid: {...}} state
# dicts), so a huge value like realized_pnl_history is packed as ~N per-UID
# calls (~10-30ms each) instead of one multi-second call that holds the GIL
# solid and freezes the event loop for the whole save.
_SAVE_STREAM_DEPTH = 2

# Save every Nth scoring interval (default 12 = once a simulated minute at the 5s scoring interval). A save is written
# by the scoring service while main waits under the reward lock, so a frequent cadence keeps rewards locked for a large
# share of the time. Trade-off: a crash loses up to N intervals of scoring history (a minute of a three-hour lookback);
# an engine resume reads the checkpoint's scoring snapshot instead. Override via env.
_SAVE_EVERY_INTERVALS = max(1, int(os.environ.get("SAVE_EVERY_INTERVALS", "12")))


def save_every_intervals(config) -> int:
    """Scoring intervals between two saves: `neuron.save_every_intervals` when set above 0, else the environment's
    SAVE_EVERY_INTERVALS (12 by default); never under one."""
    try:
        n = int(getattr(getattr(config, "neuron", None), "save_every_intervals", 0) or 0)
    except (TypeError, ValueError):
        n = 0
    return max(1, n) if n > 0 else _SAVE_EVERY_INTERVALS


def save_period(self) -> int:
    """The save period the newest state falls in: its timestamp over the save span, the dial's intervals times the
    scoring interval. The period is crossed rather than matched, so a state stepping in 12 s blocks saves once a
    period too."""
    return int(self.last_state.timestamp) // (save_every_intervals(self.config) * int(self.config.scoring.interval))


def largest_structures_line(sizes: dict, total: int, top: int = 8) -> str:
    """`<total> MB: <key> <MB>, ...` for the `top` largest entries of a save's per-structure byte counts."""
    mb = lambda b: f"{b / 1e6:.1f} MB"  # noqa: E731
    biggest = sorted(sizes.items(), key=lambda kv: -kv[1])[:top]
    return f"{mb(total)}: " + ", ".join(f"{k} {mb(v)}" for k, v in biggest)


def saves_on_stop(self: Validator) -> bool:
    """The save on stop is simulation mode's. The exchange validator stops as it did: no wait for a last state and no
    save of its own. Before the engine exists nothing is loaded or accounted, so there is nothing to save."""
    engine = getattr(self, 'engine', None)
    return engine is not None and getattr(engine, 'mode', 'simulation') != 'exchange'


def _accounted_key(self: Validator):
    """What the fills in a save depend on: the last state accounted, the clock and the step. None where the engine
    does not stamp its accounting (the exchange dedupes by trade id), so a stop there always saves."""
    accounted = getattr(self, '_last_accounted_ts', None)
    if accounted is None:
        return None
    return (accounted, self.simulation_timestamp, self.step)


class _Superseded(Exception):
    """The stop save began while this save was writing: the stop save's files are the newer ones."""


async def _replace_unless_superseded(self: Validator, tmp: str, path: str) -> None:
    if getattr(self, '_stop_save_begun', False):
        raise _Superseded(path)
    await aiofiles.os.replace(tmp, path)


def _snapshot(obj):
    """A container-only copy of `obj`: every dict, list or tuple is copied in one C-level step (no GIL switch
    inside), so a worker thread packs a consistent document while the event loop keeps writing the live one.
    Scalars are shared. Packs to the same bytes as the original would, since msgpack writes a tuple as an array
    and a dict subclass as a map."""
    if isinstance(obj, dict):
        return {k: _snapshot(v) for k, v in dict(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [_snapshot(v) for v in list(obj)]
    return obj


def _stream_pack(packer, write, obj, depth, snapshot=True, sizes=None):
    """Write msgpack bytes for `obj` via `write(bytes)`, BYTE-IDENTICAL to
    packer.pack(obj) / msgpack.packb(obj, use_bin_type=True).

    For a dict/list at depth>0, emit the map/array header then stream each
    element (recursing with depth-1) instead of packing the container in one
    call. A msgpack map/array is exactly its header followed by its packed
    elements in iteration order, so the concatenated stream is identical to a
    single pack() — but it splits one huge C-level pack() (which holds the GIL
    for its entire duration) into many small ones with GIL-switch points
    between, so a large state value can't monopolise the GIL during a save.
    At depth 0, or for scalars, packs the object whole, through a _snapshot copy unless `snapshot` is False (an
    object nothing else writes needs none). With `sizes` a dict and `obj` a map, each top-level key's bytes (the
    key's own and its value's) are recorded in it, so a save's log can name what the file is made of. Returns bytes
    written.
    """
    total = 0
    if depth > 0 and isinstance(obj, dict):
        # dict(obj) copies in one C-level step: the event loop may be writing the live dict while a worker
        # thread packs the report, and an iteration over the live object would raise or miscount the header.
        items = list(dict(obj).items())
        chunk = packer.pack_map_header(len(items))
        write(chunk)
        total += len(chunk)
        for k, v in items:
            chunk = packer.pack(k)
            write(chunk)
            n = len(chunk) + _stream_pack(packer, write, v, depth - 1, snapshot)
            total += n
            if sizes is not None:
                sizes[k] = n
    elif depth > 0 and isinstance(obj, (list, tuple)):
        seq = list(obj)
        chunk = packer.pack_array_header(len(seq))
        write(chunk)
        total += len(chunk)
        for v in seq:
            total += _stream_pack(packer, write, v, depth - 1, snapshot)
    else:
        chunk = packer.pack(_snapshot(obj) if snapshot else obj)
        write(chunk)
        total += len(chunk)
    return total


# The report payload's parts the preparation builds for the report itself, which nothing else holds or writes, so the
# pack needs no copy of them. The state the report reads (last_state) joins them in simulation mode, where its accounts
# are written only by the volume pass at the state's start.
REPORT_UNSHARED = frozenset({
    'metagraph_data', 'simulation', 'step_rates', 'round_gaps', 'query_waits', 'reward_gate_waits',
    'volume_sums', 'maker_volume_sums', 'taker_volume_sums', 'self_volume_sums', 'fee_sums', 'roundtrip_volume_sums',
    'total_realized_pnl', 'realized_pnl_by_book', 'scores', 'gentrx_scores',
    'recent_trades', 'recent_miner_trades', 'recent_fee_rates', 'open_positions',
})


def pack_report(data, unshared=frozenset(), depth=None):
    """The report payload's msgpack bytes, BYTE-IDENTICAL to msgpack.packb(data, use_bin_type=True), streamed as
    _stream_pack streams them: the parts named in `unshared` are packed as they are, the others through a copy."""
    import io
    depth = _SAVE_STREAM_DEPTH if depth is None else depth
    packer = msgpack.Packer(use_bin_type=True)
    buf = io.BytesIO()
    items = list(dict(data).items())
    buf.write(packer.pack_map_header(len(items)))
    for k, v in items:
        buf.write(packer.pack(k))
        _stream_pack(packer, buf.write, v, depth - 1, snapshot=k not in unshared)
    return buf.getvalue()


_STATE_PREFIX = "validator.simulation."
_TMP_LEFTOVER_AGE_S = 86400


def prune_other_run_states(current, now: float | None = None) -> list[Path]:
    """Remove every other run's simulation validator state but the newest, and old interrupted saves.

    Each run's state is its own file, validator.simulation.<network>.<run>.mp, with its backups beside it
    (<file>.<marker>), and nothing removed a finished run's files, which accumulate over many runs. The
    current run's files stay, and so do the newest other run's, the fallback a cold start loads (the startup pick is
    the most recently modified versioned file). Leftovers of interrupted saves (<file>.tmp) older than a day go.
    Anything that is not a simulation validator state of the current file's network is left alone: the LOB state,
    the exchange states, another network's runs, the placeholder name used before a run's id is known.
    Returns the paths removed.
    """
    current = Path(current)
    if not (current.name.startswith(_STATE_PREFIX) and current.name.endswith(".mp")):
        return []
    network = current.name[len(_STATE_PREFIX):].split(".", 1)[0]
    head = f"{_STATE_PREFIX}{network}."
    now = time.time() if now is None else now
    runs: dict[str, list[Path]] = defaultdict(list)
    stale_tmp: list[Path] = []
    for path in current.parent.glob(f"{head}*"):
        name = path.name
        if name.endswith(".mp.tmp"):
            try:
                if now - path.stat().st_mtime > _TMP_LEFTOVER_AGE_S:
                    stale_tmp.append(path)
            except OSError:
                pass
            continue
        base, _, marker = name.rpartition(".")
        if not name.endswith(".mp"):
            if not (marker.isdigit() and base.endswith(".mp")):
                continue
            name = base
        run = name[len(head):-len(".mp")]
        if not run or name == current.name:
            continue
        runs[name].append(path)

    def newest(paths: list[Path]) -> float:
        times = []
        for p in paths:
            try:
                times.append(p.stat().st_mtime)
            except OSError:
                pass
        return max(times, default=0.0)

    ordered = sorted(runs, key=lambda n: newest(runs[n]), reverse=True)
    doomed = [p for n in ordered[1:] for p in runs[n]] + stale_tmp
    removed = []
    for path in doomed:
        try:
            path.unlink()
            removed.append(path)
        except FileNotFoundError:
            pass
        except OSError as ex:
            bt.logging.warning(f"Could not remove {path.name}: {ex}")
    return removed


async def save_state_async(self: Validator) -> bool:
    """
    Saves simulation and validator state asynchronously via executor workers.
    Uses atomic file writes (temp + rename) to prevent corruption.
    Backups are organized by simulation ID and timestamp.

    Returns:
        bool: True if state saved successfully, False otherwise.
    """
    if self.shared_state_saving:
        bt.logging.warning(f"Skipping save at step {self.step} — previous save still running.")
        return False

    self.shared_state_saving = True
    if not hasattr(self, '_reward_lock'):
        self._reward_lock = asyncio.Lock()

    try:
        bt.logging.info(f"Starting state saving for step {self.step}...")
        total_start = time.time()

        save_step = self.step
        save_timestamp = self.simulation_timestamp
        sim_id = self.simulation.simulation_id
        # Backup marker: simulation timestamp (ns) for sim mode, block number for exchange
        _is_exchange_mode = (sim_id == "exchange")
        backup_marker = getattr(self, 'current_block', self.step) if _is_exchange_mode else save_timestamp

        # Defragment at the start of each simulation hour
        simulation_hour = save_timestamp // 3600_000_000_000
        last_defrag_hour = getattr(self, '_last_defrag_hour', -1)

        if simulation_hour != last_defrag_hour:
            bt.logging.info(f"Simulation hour {simulation_hour} - triggering defragmentation")
            async with self._reward_lock:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(
                    self.save_state_executor,
                    lambda: defragment_histories(self)
                )
            self._last_defrag_hour = simulation_hour

        # Save offload (Stage B v2): when the cutover scoring service is live,
        # the child writes the heavy validator-state file from its parity-
        # verified replica — main ships only the light main-only fields and
        # skips the multi-second snapshot+pack GIL hold entirely. Any failure
        # (child dead, uninitialized, timeout, write error) falls back to the
        # in-process path below. SAVE_OFFLOAD=0 disables.
        _shadow = getattr(self, '_scoring_shadow', None)
        _offload_req = None
        if (
            getattr(self, '_scoring_proc_cutover', False)
            and _shadow is not None
            and not _is_exchange_mode
            and os.environ.get("SAVE_OFFLOAD", "1") != "0"
        ):
            _offload_req = _shadow.request_save(self.validator_state_file, build_save_light_fields(self))

        validator_state_data = None
        _saved_key = None
        if _offload_req is not None:
            bt.logging.info(f"[SAVE-OFFLOAD] validator state delegated to scoring service (ts={_offload_req[0]})")
            prep_start = time.time()
            async with self._reward_lock:
                simulation_state_data = await asyncio.get_event_loop().run_in_executor(
                    self.save_state_executor,
                    self.engine.build_simulation_state
                )
            prep_time = time.time() - prep_start
        else:
            async with self._reward_lock:
                total_inv_entries = sum(len(hist) for hist in self.inventory_history.values())
                total_pnl_entries = sum(len(hist) for hist in self.realized_pnl_history.values())
                total_vol_entries = sum(
                    sum(len(roles.get('total', {})) for roles in books.values())
                    for books in self.trade_volumes.values()
                )

                bt.logging.info(
                    f"Save prep: {total_inv_entries} inventory entries, "
                    f"{total_pnl_entries} P&L entries, {total_vol_entries} volume entries"
                )

                await pull_service_legs(self)
                simulation_state_data, validator_state_data, prep_time = await construct_save_data_async(self)
                _saved_key = _accounted_key(self)

        async def wait_for_query_and_receive(process):
            """
            Wait for the miner query to complete before continuing.
            This prevents IO contention between the query and msgpack serialization.
            """
            wait_start = time.time()
            waited = False
            while self.querying:
                if not waited:
                    bt.logging.debug(f"Waiting for query to complete before {process}...")
                    waited = True
                await asyncio.sleep(0.05)
            wait_time = time.time() - wait_start
            if wait_time > 0.01:
                bt.logging.info(f"Waited {wait_time:.4f}s for query/reception to complete before {process}")
            await asyncio.sleep(0)

        async def async_save_worker():
            """Non-blocking async file I/O with atomic writes."""
            try:
                loop = asyncio.get_event_loop()

                def _pack_stream_fsync(path, obj, sizes=None):
                    """Stream-pack `obj` straight into `path` (via _stream_pack)
                    and fsync; `sizes` (a dict) takes the bytes per top-level structure.

                    Byte-identical to writing msgpack.packb(obj, use_bin_type=True)
                    — see _stream_pack. Streaming avoids materialising the full
                    multi-hundred-MB intermediate buffer, overlaps serialization
                    with the file write, and (via _stream_pack's recursion) keeps
                    any single C-level pack() call small so it can't hold the GIL
                    solid and freeze the event loop mid-save. fsync BEFORE the
                    atomic os.replace guarantees the temp file's bytes are durable
                    before it takes the state file's place — without it, a power
                    loss right after the rename could leave a truncated state with
                    the previous good file gone. Returns bytes written.
                    """
                    packer = msgpack.Packer(use_bin_type=True)
                    with open(path, 'wb', buffering=1024 * 1024) as f:
                        total = _stream_pack(packer, f.write, obj, _SAVE_STREAM_DEPTH, sizes=sizes)
                        f.flush()
                        os.fsync(f.fileno())
                    return total

                await wait_for_query_and_receive('serializing simulation state')
                sim_start = time.time()
                sim_temp = f"{self.simulation_state_file}.tmp.{save_timestamp}"
                try:
                    sim_total = await loop.run_in_executor(
                        self.save_state_executor,
                        _pack_stream_fsync, sim_temp, simulation_state_data)
                    await _replace_unless_superseded(self, sim_temp, self.simulation_state_file)
                except Exception as ex:
                    if os.path.exists(sim_temp):
                        try:
                            await aiofiles.os.remove(sim_temp)
                        except Exception:
                            pass
                    raise ex
                sim_time = time.time() - sim_start

                _val_data = validator_state_data
                _child_result = None
                if _offload_req is not None:
                    val_start = time.time()

                    def _wait_child(fut=_offload_req[1]):
                        try:
                            return fut.result(timeout=180.0)
                        except Exception:
                            return None

                    _child_result = await loop.run_in_executor(self.save_state_executor, _wait_child)
                    if _child_result is not None:
                        val_total, _child_io = _child_result
                        val_time = time.time() - val_start
                        bt.logging.info(
                            f"[SAVE-OFFLOAD] validator state written by scoring service "
                            f"({val_total/1024/1024:.2f}MB, child io={_child_io:.2f}s, waited {val_time:.2f}s)"
                        )
                    elif getattr(self, '_stop_save_begun', False):
                        raise _Superseded(self.validator_state_file)
                    else:
                        bt.logging.warning(
                            "[SAVE-OFFLOAD] scoring service save failed — in-process fallback"
                        )
                        async with self._reward_lock:
                            await pull_service_legs(self)
                            _val_data = await construct_validator_state_async(self)

                if _child_result is None:
                    await wait_for_query_and_receive('serializing validator state')
                    val_start = time.time()
                    val_temp = f"{self.validator_state_file}.tmp.{save_timestamp}"
                    _val_sizes = {}
                    try:
                        val_total = await loop.run_in_executor(
                            self.save_state_executor,
                            _pack_stream_fsync, val_temp, _val_data, _val_sizes)
                        await _replace_unless_superseded(self, val_temp, self.validator_state_file)
                        bt.logging.info(f"[SAVE] validator state {largest_structures_line(_val_sizes, val_total)}")
                    except Exception as ex:
                        if os.path.exists(val_temp):
                            try:
                                await aiofiles.os.remove(val_temp)
                            except Exception:
                                pass
                        raise ex
                    val_time = time.time() - val_start

                sim_mb = sim_total / 1024 / 1024
                val_mb = val_total / 1024 / 1024
                bt.logging.info(
                    f"Serialized: sim={sim_mb:.2f}MB, val={val_mb:.2f}MB "
                    f"({sim_time + val_time:.4f}s, streamed)"
                )

                return {
                    'success': True,
                    'simulation_save_time': sim_time,
                    'validator_save_time': val_time,
                    'io_time': sim_time + val_time,
                    'sim_size_mb': sim_mb,
                    'val_size_mb': val_mb
                }
            except Exception as ex:
                return {
                    'success': False,
                    'superseded': isinstance(ex, _Superseded),
                    'error': str(ex),
                    'traceback': traceback.format_exc()
                }

        result = await async_save_worker()
        total_time = time.time() - total_start
        if not result.get('superseded'):
            # Only a save main wrote from its own snapshot, taken under the reward lock, lets a stop skip its save.
            self._last_saved_key = _saved_key if result['success'] and _offload_req is None else None

        if result.get('superseded'):
            bt.logging.info(f"Save for step {save_step} superseded by the stop save; its files were not put in place")
        elif result['success']:
            bt.logging.success(
                f"State saved: simulation ({result['simulation_save_time']:.4f}s, {result['sim_size_mb']:.2f}MB), "
                f"validator ({result['validator_save_time']:.4f}s, {result['val_size_mb']:.2f}MB), "
                f"total ({total_time:.4f}s, prep={prep_time:.4f}s, io={result['io_time']:.4f}s)"
            )

            await wait_for_query_and_receive('creating state backups')
            max_backups = 5
            for state_file in [self.simulation_state_file, self.validator_state_file]:
                if os.path.exists(state_file):
                    backup = f"{state_file}.{backup_marker}"
                    try:
                        # Hardlink instead of a byte copy: saves never modify the
                        # state file in place (always tmp + os.replace, i.e. a
                        # fresh inode each save), so a linked backup keeps the
                        # old bytes immutably. This avoids re-reading + re-
                        # writing the full state (~2x file size of I/O) after
                        # every save. os.link is a metadata-only syscall.
                        os.link(state_file, backup)
                        bt.logging.debug(f"Created backup (hardlink): {backup}")
                    except FileExistsError:
                        bt.logging.debug(f"Backup already exists: {backup}")
                    except OSError as ex:
                        # Filesystem without hardlink support — fall back to a
                        # full copy so backups never silently stop.
                        bt.logging.warning(
                            f"Hardlink backup failed ({ex}); falling back to copy")
                        try:
                            async with aiofiles.open(state_file, 'rb') as src:
                                content = await src.read()
                            async with aiofiles.open(backup, 'wb') as dst:
                                await dst.write(content)
                            bt.logging.debug(f"Created backup (copy): {backup}")
                        except Exception as ex2:
                            bt.logging.warning(
                                f"Failed to create backup {backup}: {ex2}")
                    state_path = Path(state_file)
                    try:
                        all_backups = []
                        for backup_file in state_path.parent.glob(f"{state_path.name}.*"):
                            try:
                                marker = int(backup_file.name.split('.')[-1])
                                all_backups.append((backup_file, marker))
                            except (ValueError, IndexError):
                                continue
                        all_backups.sort(key=lambda x: x[1], reverse=True)
                        for old_backup, _ in all_backups[max_backups:]:
                            try:
                                await aiofiles.os.remove(old_backup)
                                bt.logging.debug(f"Removed old backup: {old_backup.name}")
                            except Exception as ex:
                                bt.logging.warning(f"Failed to remove {old_backup.name}: {ex}")
                    except Exception as ex:
                        bt.logging.warning(f"Failed to clean old backups: {ex}")
            try:
                removed = await asyncio.to_thread(prune_other_run_states, self.validator_state_file)
                if removed:
                    bt.logging.info(
                        f"Removed {len(removed)} file(s) of finished runs' states and old interrupted saves")
            except Exception as ex:
                bt.logging.warning(f"Failed to prune finished runs' states: {ex}")
        else:
            self.pagerduty_alert(
                f"Failed to save state for step {save_step}: {result['error']}",
                details={"trace": result.get('traceback')}
            )
        return result['success']

    except Exception as ex:
        self.pagerduty_alert(
            f"Failed to prepare state for save: {ex}",
            details={"trace": traceback.format_exc()}
        )
        return False
    finally:
        self.shared_state_saving = False
        bt.logging.debug(f"Released save lock for step {save_step}")


def seam_ts_or_none(value):
    """The saved seam as an integer timestamp, or None: a state written by a validator that started with no seam
    carries an empty map where the scalar should be, and loads as no seam."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def without_bound_traders(mapping: dict) -> dict:
    """The uid-keyed mapping without any bound trader's row (ranges.is_bound_trader): a trader is never scored, so a
    state file that carried one is read without it."""
    from taos.im.validator.ranges import is_bound_trader
    out = {}
    for k, v in (mapping or {}).items():
        try:
            if is_bound_trader(int(k)):
                continue
        except (TypeError, ValueError):
            pass
        out[k] = v
    return out


def schedule_save(self: Validator) -> None:
    """
    Schedules the asynchronous state-saving coroutine on the main event loop.

    Behavior:
        - Executes only at specific scoring intervals.
        - Ensures no previous save task is still running.
        - Dispatches `save_state_async()` thread-safely from the maintenance thread.

    Returns:
        None
    """
    if not self.last_state:
        return
    # the first state of each save period, a scoring boundary for a state stepping each second: the boundary's state
    # and score inputs are teed on receipt, before this asks for the save, so the scoring service scores the boundary
    # and then writes, and the save's snapshot is the boundary the light fields describe (asked on the state before a
    # boundary, the boundary's score would wait the whole write). The period is crossed rather than matched, so 12 s
    # blocks save once a period too; the first state after a start only records its period
    period = save_period(self)
    last = getattr(self, '_last_save_period', None)
    if last is None or period < last:
        self._last_save_period = period
        return
    if period == last:
        return
    if getattr(self, '_cleanup_done', False) and saves_on_stop(self):
        return
    if self.shared_state_saving:
        bt.logging.warning(f"Skipping save at step {self.step} — previous save still running.")
        return
    if self.querying:
        bt.logging.warning(f"Skipping save at step {self.step} — query in progress")
        return
    self._last_save_period = period
    import threading
    bt.logging.debug(f"[SAVE] Scheduling from thread: {threading.current_thread().name}")
    bt.logging.debug(f"[SAVE] Main loop ID: {id(self.main_loop)}, Current loop ID: {id(asyncio.get_event_loop())}")
    self.main_loop.call_soon_threadsafe(lambda: self.main_loop.create_task(save_state_async(self)))


async def pull_service_legs(self: Validator) -> bool:
    """While the scoring service alone runs the per-entry legs (0.6.8 D3), a save main writes itself first takes the
    service's copies, or it would write the ones main last loaded. Call under the reward lock. Returns whether main
    holds the service's legs."""
    if not getattr(self, 'legs_elsewhere', False):
        return False
    shadow = getattr(self, '_scoring_shadow', None)
    if shadow is None:
        return False
    from taos.im.validator.scoring_shadow import install_pulled_legs
    legs = await asyncio.get_running_loop().run_in_executor(None, lambda: shadow.request_legs(timeout=60.0))
    if install_pulled_legs(self, legs):
        return True
    bt.logging.warning("[SAVE] the scoring service's per-entry legs could not be pulled: the save writes main's "
                       "last loaded copies of the inventory, at-best and conjunction histories")
    return False


async def save_state_sync(self: Validator):
    """Save validator state synchronously from an async context.

    The method performs the following steps:
        1. Constructs simulation and validator state data synchronously
        2. Writes both state files to disk via save_state_worker
        3. Sends PagerDuty alert if save operation fails

    Raises:
        Exception: If state construction or save operation fails. Exceptions
            are caught, logged, and trigger PagerDuty alerts.

    Side Effects:
        - Writes simulation_state_file and validator_state_file to disk
        - Sends PagerDuty alerts on failure
        - Logs save operation status and timing
    """
    self._last_saved_key = None
    try:
        bt.logging.info("Saving state (sync)...")
        _lock = getattr(self, '_reward_lock', None)
        # A reward holding the lock has accounted its state and not yet applied its scores.
        _key = None if _lock is not None and _lock.locked() else _accounted_key(self)
        simulation_state_data, validator_state_data, prep_time = construct_save_data_sync(self)
        result = save_state_worker(
            simulation_state_data,
            validator_state_data,
            self.simulation_state_file,
            self.validator_state_file
        )
        if result['success']:
            self._last_saved_key = _key
            bt.logging.success("State saved directly!")
        else:
            self.pagerduty_alert(f"Direct save failed: {result['error']}")
    except Exception as ex:
        self.pagerduty_alert(f"Error in direct save: {ex}", details={"trace": traceback.format_exc()})


async def save_state_on_stop(self: Validator) -> bool:
    """Save the state a stopping validator holds, so its restart loads every fill it accounted.

    Runs on the main loop once the listener has handed over its last state. Under the reward lock, so every reward
    queued before the stop is applied first and none can start during the save. A periodic save still writing gives
    way: from here on it puts no file in place. The scoring service writes the validator file too, so it is stopped
    before this write and nothing of its own can land after it. Both files are then built and written in one step
    with no await, through the same atomic writer as the run-start save (temp file, fsync, rename), so a kill
    mid-write leaves the last complete files in place. Skipped when nothing has been accounted since a save main
    wrote itself. Returns whether the files hold the state at the end."""
    loop = asyncio.get_running_loop()
    lock = getattr(self, '_reward_lock', None)
    if lock is None:
        lock = self._reward_lock = asyncio.Lock()
    async with lock:
        key = _accounted_key(self)
        if key is not None and key == getattr(self, '_last_saved_key', None) \
                and not getattr(self, 'shared_state_saving', False):
            bt.logging.info(f"Stop save skipped: nothing accounted since the last save (state at {key[0]})")
            return True
        self._stop_save_begun = True
        shadow = getattr(self, '_scoring_shadow', None)
        if shadow is not None:
            await pull_service_legs(self)
            await loop.run_in_executor(None, shadow.stop)
            self._scoring_shadow = None
        accounted = getattr(self, '_last_accounted_ts', None)
        if accounted is not None and accounted != self.simulation_timestamp:
            bt.logging.warning(
                f"Stop save: the clock is at {self.simulation_timestamp} but the last state accounted is at "
                f"{accounted}; the save holds the fills up to {accounted}")
        start = time.time()
        simulation_state_data, validator_state_data, prep_time = construct_save_data_sync(self)
        result = save_state_worker(
            simulation_state_data, validator_state_data, self.simulation_state_file, self.validator_state_file)
        if not result['success']:
            self.pagerduty_alert(f"Stop save failed: {result['error']}", details={"trace": result.get('traceback')})
            return False
        self._last_saved_key = key
        bt.logging.success(
            f"Stop save at step {self.step}, state at {accounted}: prep {prep_time:.2f}s, "
            f"simulation {result['simulation_save_time']:.2f}s, validator {result['validator_save_time']:.2f}s, "
            f"total {time.time() - start:.2f}s")
        return True


def migrate_sampling_interval(self: Validator, old_interval: int, new_interval: int):
    """
    Re-align trade volumes from old sampling interval to new interval.

    Uses floor bucketing: trades are assigned to the start of their interval bucket.

    Args:
        old_interval: Previous sampling interval (e.g., 600_000_000_000 for 10 min)
        new_interval: New sampling interval (e.g., 3600_000_000_000 for 1 hour)
    """
    bt.logging.info(
        f"Migrating sampling intervals: "
        f"{old_interval}ns ({old_interval / 1e9:.0f}s) → "
        f"{new_interval}ns ({new_interval / 1e9:.0f}s)"
    )

    start_time = time.time()
    volume_decimals = self.simulation.volumeDecimals

    migrated_trade_entries = 0
    migrated_rt_entries = 0

    bt.logging.info("Migrating trade_volumes...")
    for uid in range(self.effective_max_uids):
        if uid not in self.trade_volumes:
            continue
        for book_id in list(self.trade_volumes[uid].keys()):
            for role in ['total', 'maker', 'taker', 'self']:
                old_volumes = self.trade_volumes[uid][book_id][role]
                if not old_volumes:
                    continue
                new_volumes = {}
                for old_ts, volume in old_volumes.items():
                    new_ts = (old_ts // new_interval) * new_interval
                    if new_ts not in new_volumes:
                        new_volumes[new_ts] = 0.0
                    new_volumes[new_ts] += volume
                    migrated_trade_entries += 1
                for ts in new_volumes:
                    new_volumes[ts] = round(new_volumes[ts], volume_decimals)
                self.trade_volumes[uid][book_id][role] = new_volumes
    bt.logging.info(f"Migrated {migrated_trade_entries} trade_volume entries")

    bt.logging.info("Migrating roundtrip_volumes...")
    new_roundtrip_volumes = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for uid in range(self.effective_max_uids):
        if uid not in self.roundtrip_volumes:
            continue
        for book_id in list(self.roundtrip_volumes[uid].keys()):
            old_rt_volumes = self.roundtrip_volumes[uid][book_id]
            if not old_rt_volumes:
                continue
            new_rt_volumes = {}
            for old_ts, volume in old_rt_volumes.items():
                new_ts = (old_ts // new_interval) * new_interval
                if new_ts not in new_rt_volumes:
                    new_rt_volumes[new_ts] = 0.0
                new_rt_volumes[new_ts] += volume
                migrated_rt_entries += 1
            for ts in new_rt_volumes:
                new_rt_volumes[ts] = round(new_rt_volumes[ts], volume_decimals)
            for ts, vol in new_rt_volumes.items():
                new_roundtrip_volumes[uid][book_id][ts] = vol

    self.roundtrip_volumes = new_roundtrip_volumes
    bt.logging.info(f"Migrated {migrated_rt_entries} roundtrip_volume entries")

    elapsed = time.time() - start_time
    bt.logging.success(
        f"Sampling interval migration complete ({elapsed:.4f}s): "
        f"{migrated_trade_entries + migrated_rt_entries} total entries migrated"
    )




def _try_load_state_file(filepath, file_type="simulation"):
    """
    Attempt to load a state file, trying backups if the primary fails.
    Backups are organized by simulation ID and timestamp.
    Format: <filename>.<sim_id>.<timestamp>

    Args:
        filepath: Path to the primary state file
        file_type: "simulation" or "validator" for logging

    Returns:
        Unpacked state dict or None if all attempts fail
    """
    if os.path.exists(filepath):
        try:
            bt.logging.info(f"Loading {file_type} state from {filepath}...")
            with open(filepath, 'rb') as file:
                byte_data = file.read()
            use_list = (file_type == "simulation")
            state = msgpack.unpackb(byte_data, use_list=use_list, strict_map_key=False)
            bt.logging.success(f"Loaded {file_type} state from primary file")
            return state
        except Exception as ex:
            bt.logging.error(f"Failed to load {file_type} state from {filepath}: {ex}")
            bt.logging.warning("Attempting to load from backups...")
    state_path = Path(filepath)
    # Collect both new-format (single marker suffix) and legacy (two-part) backups
    candidate_files = set(state_path.parent.glob(f"{state_path.name}.*"))

    parsed_backups = []
    for backup_file in candidate_files:
        try:
            suffix = backup_file.name[len(state_path.name) + 1:]  # strip "basename."
            if not suffix:
                continue
            parts = suffix.split('.')
            # New format: <marker> — numeric timestamp or block number
            if len(parts) == 1 and parts[0].isdigit():
                parsed_backups.append({'path': backup_file, 'marker': int(parts[0])})
            # Legacy format: <sim_id>.<timestamp> — keep compatible
            elif len(parts) == 2 and parts[1].isdigit():
                parsed_backups.append({'path': backup_file, 'marker': int(parts[1])})
        except Exception:
            bt.logging.debug(f"Skipping malformed backup filename: {backup_file.name}")
            continue

    if not parsed_backups:
        bt.logging.warning(f"No backup files found for {filepath}")
        return None

    sorted_backups = sorted(parsed_backups, key=lambda x: x['marker'], reverse=True)
    bt.logging.info(f"Found {len(sorted_backups)} valid backups, trying most recent first…")

    for backup_info in sorted_backups:
        backup_file = backup_info['path']
        try:
            bt.logging.info(f"Attempting backup: {backup_file.name} (marker={backup_info['marker']})")
            with open(backup_file, 'rb') as file:
                byte_data = file.read()
            use_list = (file_type == "simulation")
            state = msgpack.unpackb(byte_data, use_list=use_list, strict_map_key=False)
            bt.logging.success(f"Successfully loaded from backup: {backup_file.name}")

            if os.path.exists(filepath):
                corrupted_backup = f"{filepath}.{datetime.now().strftime('%Y%m%d_%H%M%S')}.corrupted"
                try:
                    shutil.copy2(filepath, corrupted_backup)
                    bt.logging.info(f"Saved corrupted primary file as: {corrupted_backup}")
                except Exception as ex:
                    bt.logging.warning(f"Failed to backup corrupted file: {ex}")
            bt.logging.info(f"Restoring {backup_file.name} as primary state file…")
            shutil.copy2(backup_file, filepath)
            bt.logging.success(f"Restored backup to {filepath}")
            return state
        except Exception as ex:
            bt.logging.warning(f"Backup {backup_file.name} failed: {ex}")
            continue
    bt.logging.error(f"All {len(sorted_backups)} backups failed for {file_type} state")
    return None





def _restore_trade_volumes(self, validator_state, book_ids, book_ids_set):
    """Reconstruct trade_volumes and per-role volume sums from saved validator
    state, migrate the sampling interval when it changed, and downsample
    inventory_history. Pure extraction from _load_validator_state; logic unchanged.
    """
    bt.logging.info("Processing trade volumes...")
    loaded_trade_vols = validator_state.get("trade_volumes", {})
    self.trade_volumes = {
        uid: {bookId: {'total': {}, 'maker': {}, 'taker': {}, 'self': {}}
            for bookId in book_ids}
        for uid in range(self.effective_max_uids)
    }
    for uid, books in loaded_trade_vols.items():
        if uid < self.effective_max_uids:
            self.trade_volumes[uid] = books
        else:
            bt.logging.debug(f"Skipping trade_volumes for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")

    bt.logging.info("Processing trade volume histories...")
    reorg = False
    for uid in range(self.effective_max_uids):
        if uid not in self.trade_volumes:
            self.trade_volumes[uid] = {
                bookId: {'total': {}, 'maker': {}, 'taker': {}, 'self': {}}
                for bookId in book_ids
            }

        for bookId in list(self.trade_volumes[uid].keys()):
            if 'total' not in self.trade_volumes[uid][bookId]:
                if not reorg:
                    bt.logging.info("Optimizing miner volume history structures...")
                    reorg = True
                volumes = {'total': {}, 'maker': {}, 'taker': {}, 'self': {}}
                for time_key, role_volume in self.trade_volumes[uid][bookId].items():
                    sampled_time = math.ceil(time_key / self.config.scoring.activity.trade_volume_sampling_interval) * self.config.scoring.activity.trade_volume_sampling_interval
                    for role, volume in role_volume.items():
                        if sampled_time not in volumes[role]:
                            volumes[role][sampled_time] = 0.0
                        volumes[role][sampled_time] += volume
                self.trade_volumes[uid][bookId] = {
                    role: {time_key: round(volumes[role][time_key], self.simulation.volumeDecimals) for time_key in volumes[role]}
                    for role in volumes
                }

        for bookId in book_ids:
            if bookId not in self.trade_volumes[uid]:
                self.trade_volumes[uid][bookId] = {'total': {}, 'maker': {}, 'taker': {}, 'self': {}}
        self.trade_volumes[uid] = {k: v for k, v in self.trade_volumes[uid].items() if k in book_ids_set}

        if uid not in self.activity_factors:
            self.activity_factors[uid] = {bookId: 0.0 for bookId in book_ids}
        for bookId in book_ids:
            if bookId not in self.activity_factors[uid]:
                self.activity_factors[uid][bookId] = 0.0
        self.activity_factors[uid] = {k: v for k, v in self.activity_factors[uid].items() if k in book_ids_set}

        if uid not in self.pnl_factors:
            self.pnl_factors[uid] = {bookId: 1.0 for bookId in book_ids}
        for bookId in book_ids:
            if bookId not in self.pnl_factors[uid]:
                self.pnl_factors[uid][bookId] = 1.0
        self.pnl_factors[uid] = {k: v for k, v in self.pnl_factors[uid].items() if k in book_ids_set}

    def load_volume_sums(data, name, valid_ids):
        """Load volume sums and prune books not in valid_ids.

        Args:
            data: The saved-state payload.
            name: The field to load.
            valid_ids: Book ids to keep; others are pruned.
        """
        result = defaultdict(lambda: defaultdict(float))

        if name not in data:
            bt.logging.info(f"No {name} in saved state, initializing empty")
            return result

        volume_data = without_bound_traders(data[name])

        if volume_data:
            first_key = next(iter(volume_data.keys()))

            if isinstance(first_key, (tuple, list)) and len(first_key) == 2:
                bt.logging.info(f"Converting {name} from old tuple-key format to nested dict...")
                for key, vol in volume_data.items():
                    uid, book_id = key
                    if book_id in valid_ids and uid < self.effective_max_uids:
                        result[uid][book_id] = vol
                bt.logging.debug(f"Converted {len(volume_data)} entries in {name}")

            elif isinstance(first_key, int):
                first_value = volume_data[first_key]

                if isinstance(first_value, dict):
                    bt.logging.debug(f"Loading {name} in nested dict format...")
                    for uid, books in volume_data.items():
                        if uid < self.effective_max_uids:
                            for book_id, vol in books.items():
                                if book_id in valid_ids:
                                    result[uid][book_id] = vol
                        else:
                            bt.logging.debug(f"Skipping {name} for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")
                else:
                    bt.logging.warning(f"Unexpected format for {name}: single-level dict")
                    if valid_ids and first_key < self.effective_max_uids:
                        result[first_key][next(iter(valid_ids))] = first_value
            else:
                bt.logging.warning(f"Unknown format for {name}, initializing empty")

        return result

    bt.logging.info("Processing volume sums...")
    self.volume_sums = load_volume_sums(validator_state, "volume_sums", book_ids_set)
    self.maker_volume_sums = load_volume_sums(validator_state, "maker_volume_sums", book_ids_set)
    self.taker_volume_sums = load_volume_sums(validator_state, "taker_volume_sums", book_ids_set)
    self.self_volume_sums = load_volume_sums(validator_state, "self_volume_sums", book_ids_set)
    self.fee_sums = load_volume_sums(validator_state, "fee_sums", book_ids_set)
    self.roundtrip_volume_sums = load_volume_sums(validator_state, "roundtrip_volume_sums", book_ids_set)
    # De-beta fill-stream accumulators — restore the TIMESTAMPED HISTORIES so a restart continues the
    # windowed making/skill/counterparty assessment instead of zeroing it (empty when de-beta was off;
    # harmless). Running sums are rebuilt from the histories (running == sum(history within window)), so a
    # restart cannot desync them. The reconstruction STATE (per-book inventory + last price) is restored
    # directly so the MTM path continues correctly.
    def _load_hist3(name):
        return {int(k1): {int(k2): {int(ts): float(v) for ts, v in (tsd or {}).items()}
                          for k2, tsd in (d2 or {}).items()}
                for k1, d2 in without_bound_traders(validator_state.get(name) or {}).items()}

    def _load_hist2(name):
        return {int(k): {int(ts): float(v) for ts, v in (tsd or {}).items()}
                for k, tsd in without_bound_traders(validator_state.get(name) or {}).items()}

    def _dd2(sums):
        return defaultdict(lambda: defaultdict(float),
                           {u: defaultdict(float, b) for u, b in sums.items()})

    self.debeta_capbuy_hist = _load_hist3("debeta_capbuy_hist")
    self.debeta_capsell_hist = _load_hist3("debeta_capsell_hist")
    # realized spread; absent from an older snapshot, so it warms from empty
    self.debeta_realbuy_hist = _load_hist3("debeta_realbuy_hist")
    self.debeta_realsell_hist = _load_hist3("debeta_realsell_hist")
    # the captured pair's taker legs (0.6.6); absent from a snapshot written before it, so the old taker legs stay in
    # the captured pair and age out of the lookback while the new ones are taken back out
    self.debeta_captkbuy_hist = _load_hist3("debeta_captkbuy_hist")
    self.debeta_captksell_hist = _load_hist3("debeta_captksell_hist")
    self.debeta_mtm_hist = _load_hist3("debeta_mtm_hist")
    self.debeta_invsum_hist = _load_hist3("debeta_invsum_hist")
    # the alternative mark's leg (0.6.5); absent from an older snapshot, so it warms from empty
    self.debeta_mtm_alt_hist = _load_hist3("debeta_mtm_alt_hist")
    self.debeta_invsum_alt_hist = _load_hist3("debeta_invsum_alt_hist")
    # the close-out mark's leg; absent from an older snapshot, so it warms from empty
    self.debeta_mtm_co_hist = _load_hist3("debeta_mtm_co_hist")
    self.debeta_invsum_co_hist = _load_hist3("debeta_invsum_co_hist")
    # the liquidity a maker provides (0.6.5); absent from an older snapshot, so it warms from empty
    self.debeta_maker_buy_notional_hist = _load_hist3("debeta_maker_buy_notional_hist")
    self.debeta_maker_sell_notional_hist = _load_hist3("debeta_maker_sell_notional_hist")
    self.debeta_at_best_hist = _load_hist3("debeta_at_best_hist")
    self.debeta_best_size_hist = _load_hist3("debeta_best_size_hist")
    # the conjunction (0.6.6); absent from an older snapshot, so it warms from empty
    self.debeta_conj_hist = _load_hist3("debeta_conj_hist")
    self.debeta_cp_hist = _load_hist3("debeta_cp_hist")
    self.debeta_cpc_hist, self.debeta_cpc = load_class_counterparty_rows(validator_state)
    # 0.6.2 skill-leg histories; absent from a snapshot written before them, so they warm from empty.
    self.debeta_heldn_hist = _load_hist3("debeta_heldn_hist")
    self.debeta_heldinv_hist = _load_hist3("debeta_heldinv_hist")
    self.debeta_helddrift_hist = _load_hist3("debeta_helddrift_hist")
    self.debeta_notional_hist = _load_hist3("debeta_notional_hist")
    self.debeta_invn_hist = _load_hist2("debeta_invn_hist")
    self.debeta_drift_hist = _load_hist2("debeta_drift_hist")
    self.debeta_invn_alt_hist = _load_hist2("debeta_invn_alt_hist")
    self.debeta_drift_alt_hist = _load_hist2("debeta_drift_alt_hist")
    self.debeta_invn_co_hist = _load_hist2("debeta_invn_co_hist")
    self.debeta_drift_co_hist = _load_hist2("debeta_drift_co_hist")
    self.debeta_conj_farm_hist = _load_hist2("debeta_conj_farm_hist")
    # rebuild running sums from the histories
    self.capture_buy_sums = _dd2(sum_hist_2level(self.debeta_capbuy_hist))
    self.capture_sell_sums = _dd2(sum_hist_2level(self.debeta_capsell_hist))
    self.realized_buy_sums = _dd2(sum_hist_2level(self.debeta_realbuy_hist))
    self.realized_sell_sums = _dd2(sum_hist_2level(self.debeta_realsell_hist))
    self.capture_taker_buy_sums = _dd2(sum_hist_2level(self.debeta_captkbuy_hist))
    self.capture_taker_sell_sums = _dd2(sum_hist_2level(self.debeta_captksell_hist))
    self.debeta_mtm = _dd2(sum_hist_2level(self.debeta_mtm_hist))
    self.debeta_invsum = _dd2(sum_hist_2level(self.debeta_invsum_hist))
    self.debeta_heldn = _dd2(sum_hist_2level(self.debeta_heldn_hist))
    self.debeta_heldinv = _dd2(sum_hist_2level(self.debeta_heldinv_hist))
    self.debeta_helddrift = _dd2(sum_hist_2level(self.debeta_helddrift_hist))
    self.debeta_notional = _dd2(sum_hist_2level(self.debeta_notional_hist))
    self.debeta_cp = sum_hist_2level(self.debeta_cp_hist)
    self.debeta_invn = sum_hist_1level(self.debeta_invn_hist)
    self.debeta_drift = sum_hist_1level(self.debeta_drift_hist)
    # the order-to-trade reading: counts, so the sums are integers
    self.debeta_msg_hist = {u: {ts: int(v) for ts, v in tsd.items()} for u, tsd in _load_hist2("debeta_msg_hist").items()}
    self.debeta_fill_hist = {u: {ts: int(v) for ts, v in tsd.items()} for u, tsd in _load_hist2("debeta_fill_hist").items()}
    self.debeta_msgs = {u: int(v) for u, v in sum_hist_1level(self.debeta_msg_hist).items()}
    self.debeta_fills = {u: int(v) for u, v in sum_hist_1level(self.debeta_fill_hist).items()}
    # the dust-fill reading: counts too
    self.debeta_dusttake_hist = {u: {ts: int(v) for ts, v in tsd.items()}
                                 for u, tsd in _load_hist2("debeta_dusttake_hist").items()}
    self.debeta_dustmake_hist = {u: {ts: int(v) for ts, v in tsd.items()}
                                 for u, tsd in _load_hist2("debeta_dustmake_hist").items()}
    self.debeta_dusttakes = {u: int(v) for u, v in sum_hist_1level(self.debeta_dusttake_hist).items()}
    self.debeta_dustmakes = {u: int(v) for u, v in sum_hist_1level(self.debeta_dustmake_hist).items()}
    # reconstruction STATE (pfirst is vestigial in the windowed path — drift replaces it)
    self.debeta_pfirst = {}
    self.debeta_plast = {int(b): float(v) for b, v in (validator_state.get("debeta_plast") or {}).items()}
    self.debeta_inv = defaultdict(lambda: defaultdict(float), {
        int(b): defaultdict(float, {int(u): float(v) for u, v in (us or {}).items()})
        for b, us in (validator_state.get("debeta_inv") or {}).items()
    })
    self.debeta_pending_inv = {int(b): [(int(r), int(u), float(q)) for r, u, q in rows]
                               for b, rows in (validator_state.get("debeta_pending_inv") or {}).items() if rows}
    self.debeta_block_hist = {str(k): [[int(c), [int(u) for u in us], float(n)] for c, us, n in rows]
                              for k, rows in (validator_state.get("debeta_block_hist") or {}).items() if rows}
    self.debeta_plast_alt = {int(b): float(v) for b, v in (validator_state.get("debeta_plast_alt") or {}).items()}
    self.debeta_plast_co = {int(b): float(v) for b, v in (validator_state.get("debeta_plast_co") or {}).items()}
    self.debeta_inv_co = defaultdict(lambda: defaultdict(float), {
        int(b): defaultdict(float, {int(u): float(v) for u, v in (us or {}).items()})
        for b, us in (validator_state.get("debeta_inv_co") or {}).items()
    })
    self.debeta_adj_co = defaultdict(lambda: defaultdict(float), {
        int(u): defaultdict(float, {int(b): float(v) for b, v in (bs or {}).items()})
        for u, bs in (validator_state.get("debeta_adj_co") or {}).items()
    })
    self._debeta_class_vectors = _load_class_vectors(validator_state.get("debeta_class_vectors"))
    self._debeta_young_books = load_young_books(validator_state.get("debeta_young_books"))
    self._debeta_rule_history = load_rule_history(validator_state.get("debeta_rule_history"))
    _hand = validator_state.get("debeta_handover") or {}
    self._debeta_handover = ({"start": int(_hand.get("start") or 0), "span": int(_hand.get("span") or 0),
                              "carried": _load_class_vectors(_hand.get("carried")),
                              "new": [str(n) for n in (_hand.get("new") or [])]} if _hand else {})
    self.debeta_inv_alt = defaultdict(lambda: defaultdict(float), {
        int(b): defaultdict(float, {int(u): float(v) for u, v in (us or {}).items()})
        for b, us in (validator_state.get("debeta_inv_alt") or {}).items()
    })
    # the alternative mark's and the liquidity legs' running sums, rebuilt from their histories as the paid leg's are
    self.debeta_mtm_alt = _dd2(sum_hist_2level(self.debeta_mtm_alt_hist))
    self.debeta_invsum_alt = _dd2(sum_hist_2level(self.debeta_invsum_alt_hist))
    self.debeta_maker_buy_notional = _dd2(sum_hist_2level(self.debeta_maker_buy_notional_hist))
    self.debeta_maker_sell_notional = _dd2(sum_hist_2level(self.debeta_maker_sell_notional_hist))
    self.debeta_at_best = _dd2(sum_hist_2level(self.debeta_at_best_hist))
    self.debeta_best_size = _dd2(sum_hist_2level(self.debeta_best_size_hist))
    self.debeta_invn_alt = sum_hist_1level(self.debeta_invn_alt_hist)
    self.debeta_drift_alt = sum_hist_1level(self.debeta_drift_alt_hist)
    self.debeta_mtm_co = _dd2(sum_hist_2level(self.debeta_mtm_co_hist))
    self.debeta_invsum_co = _dd2(sum_hist_2level(self.debeta_invsum_co_hist))
    self.debeta_invn_co = sum_hist_1level(self.debeta_invn_co_hist)
    self.debeta_drift_co = sum_hist_1level(self.debeta_drift_co_hist)
    self.debeta_conj = _dd2(sum_hist_2level(self.debeta_conj_hist))
    self.debeta_conj_farm = defaultdict(float, sum_hist_1level(self.debeta_conj_farm_hist))
    self.debeta_conj_ref = {int(b): (r[0], r[1]) for b, r in (validator_state.get("debeta_conj_ref") or {}).items()}
    _clock = validator_state.get("debeta_conj_clock") or {}
    self.debeta_conj_clock = {"prev": int(_clock["prev"])} if isinstance(_clock.get("prev"), (int, float)) else {}
    self.debeta_pfirst_alt = {}
    self.debeta_mark_state_alt = {}
    self.debeta_pfirst_co = {}
    self.debeta_mark_state_co = {}

    bt.logging.info("Processing roundtrip volumes...")
    self.roundtrip_volumes = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    if "roundtrip_volumes" in validator_state:
        for uid, books in validator_state["roundtrip_volumes"].items():
            if uid < self.effective_max_uids:
                for book_id, volumes in books.items():
                    if book_id not in book_ids_set:
                        continue
                    for timestamp, volume in volumes.items():
                        self.roundtrip_volumes[uid][book_id][timestamp] = volume
            else:
                bt.logging.debug(f"Skipping roundtrip_volumes for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")

    bt.logging.info("Processing realized PnL history...")
    self.realized_pnl_history = defaultdict(lambda: defaultdict(dict))
    # Running totals over realized_pnl_history for the MVTRX push payload's
    # agent_pnl / agent_pnl_book fields. Maintained incrementally by
    # trade.py at every write/prune so the push builder doesn't have to
    # re-walk the entire O(N*T*B) history on every state cycle. Rebuilt
    # from realized_pnl_history via bootstrap_pnl_totals after load.
    self.agent_pnl_by_book = defaultdict(lambda: defaultdict(float))
    self.agent_pnl_total = defaultdict(float)
    if "realized_pnl_history" in validator_state:
        for uid, hist in validator_state["realized_pnl_history"].items():
            if uid < self.effective_max_uids:
                for timestamp, books in hist.items():
                    ts_pnl = {
                        book_id: round(pnl, self.simulation.volumeDecimals)
                        for book_id, pnl in books.items()
                        if book_id in book_ids_set and round(pnl, self.simulation.volumeDecimals) != 0.0
                    }
                    self.realized_pnl_history[uid][timestamp] = ts_pnl
            else:
                bt.logging.debug(f"Skipping realized_pnl_history for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")

    bt.logging.info("Processing open positions...")
    self.open_positions = defaultdict(lambda: defaultdict(lambda: {
        'longs': deque(),
        'shorts': deque()
    }))
    if "open_positions" in validator_state:
        legacy_count = 0
        for uid, books in validator_state["open_positions"].items():
            if uid < self.effective_max_uids:
                for book_id, pos in books.items():
                    if book_id not in book_ids_set:
                        continue
                    longs = []
                    for p in pos['longs']:
                        if len(p) == 4:
                            longs.append(tuple(p))
                        elif len(p) == 3:
                            longs.append((*p, 0.0))
                            legacy_count += 1
                    shorts = []
                    for p in pos['shorts']:
                        if len(p) == 4:
                            shorts.append(tuple(p))
                        elif len(p) == 3:
                            shorts.append((*p, 0.0))
                            legacy_count += 1
                    self.open_positions[uid][book_id]['longs'] = deque(longs)
                    self.open_positions[uid][book_id]['shorts'] = deque(shorts)
            else:
                bt.logging.debug(f"Skipping open_positions for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")
        if legacy_count > 0:
            bt.logging.info(f"Converted {legacy_count} legacy positions to new format")

    current_sampling_interval = self.config.scoring.activity.trade_volume_sampling_interval
    detected_old_interval = None
    bt.logging.info(f"Checking for sampling interval changes (current config: {current_sampling_interval}ns)...")
    for uid in self.trade_volumes:
        if detected_old_interval is not None:
            break
        for book_id in self.trade_volumes[uid]:
            if detected_old_interval is not None:
                break
            for role in ['total', 'maker', 'taker', 'self']:
                timestamps = sorted(self.trade_volumes[uid][book_id][role].keys())
                if len(timestamps) >= 3:
                    detected_old_interval = timestamps[2] - timestamps[1]
                    bt.logging.info(
                        f"Detected old sampling interval from trade_volumes[{uid}][{book_id}][{role}]: "
                        f"{detected_old_interval}ns"
                    )
                    break
    if detected_old_interval is None:
        for uid in self.roundtrip_volumes:
            if detected_old_interval is not None:
                break
            for book_id in self.roundtrip_volumes[uid]:
                timestamps = sorted(self.roundtrip_volumes[uid][book_id].keys())
                if len(timestamps) >= 2:
                    detected_old_interval = timestamps[1] - timestamps[0]
                    bt.logging.info(
                        f"Detected old sampling interval from roundtrip_volumes[{uid}][{book_id}]: "
                        f"{detected_old_interval}ns"
                    )
                    break
    if detected_old_interval is not None and detected_old_interval != current_sampling_interval:
        bt.logging.warning(
            f"Sampling interval mismatch detected! "
            f"Old: {detected_old_interval}ns ({detected_old_interval / 1e9:.0f}s), "
            f"New: {current_sampling_interval}ns ({current_sampling_interval / 1e9:.0f}s)"
        )
        migrate_sampling_interval(self, detected_old_interval, current_sampling_interval)
    elif detected_old_interval is None:
        bt.logging.info("No existing volume data found, no migration needed")
    else:
        bt.logging.info(f"Sampling interval unchanged ({current_sampling_interval}ns), no migration needed")

    bt.logging.info("Downsampling inventory_history to minimal storage...")
    downsampled_count = 0
    for uid in self.inventory_history:
        hist = self.inventory_history[uid]
        if not hist:
            continue
        if len(hist) <= 3:
            continue
        timestamps = sorted(hist.keys())
        minimal_hist = {
            timestamps[0]: hist[timestamps[0]],
            timestamps[-2]: hist[timestamps[-2]],
            timestamps[-1]: hist[timestamps[-1]]
        }
        old_size = len(hist)
        self.inventory_history[uid] = minimal_hist
        downsampled_count += (old_size - 3)
    bt.logging.info(
        f"Downsampled inventory_history: removed {downsampled_count} entries"
    )

def _load_validator_state(self):
    """Load and reconstruct validator state (scores, gentrx_scores, activity/pnl
    factors, kappa values, volume sums, histories) from the validator state file,
    handling .pt->msgpack conversion, effective_max_uids reshaping, and sampling-
    interval migration. Pure extraction of the validator half of load_state.
    """
    if os.path.exists(self.validator_state_file.replace('.mp', '.pt')):
        bt.logging.info("Pytorch validator state file exists - converting to msgpack...")
        pt_validator_state = torch.load(self.validator_state_file.replace('.mp', '.pt'), weights_only=False)
        pt_validator_state["scores"] = [score.item() for score in pt_validator_state['scores']]
        with open(self.validator_state_file, 'wb') as file:
            packed_data = msgpack.packb(
                pt_validator_state, use_bin_type=True
            )
            file.write(packed_data)
        os.rename(self.validator_state_file.replace('.mp', '.pt'), self.validator_state_file.replace('.mp', '.pt') + ".bak")
        bt.logging.info(f"Pytorch validator state file converted to msgpack at {self.validator_state_file}")

    book_ids     = list(self.engine.book_ids)
    book_ids_set = set(book_ids)

    def _default_kappa(bids):
        return {
            'books': {bookId: None for bookId in bids},
            'books_weighted': {bookId: None for bookId in bids},
            'total': None, 'average': None, 'median': None,
            'normalized_average': 0.0, 'normalized_median': 0.0,
            'normalized_total': 0.0,
            'activity_weighted_normalized_median': 0.0,
            'penalty': 0.0, 'score': 0.0,
        }

    if not self.config.neuron.reset:
        validator_state = _try_load_state_file(self.validator_state_file, "validator")
        if validator_state:
            bt.logging.info("Populating validator data...")
            self.step = validator_state["step"]
            self.simulation_timestamp = validator_state.get("simulation_timestamp", 0)
            self.hotkeys = validator_state["hotkeys"]
            # A start without the chain runs on the saved metagraph: it must describe the same uids as this state.
            if getattr(self, "chain_offline", False):
                self.verify_offline_hotkeys(self.hotkeys)
            self.deregistered_uids = list(validator_state.get("deregistered_uids", []))

            # Restore rolling request/timeout accumulators (persisted so a restart
            # doesn't wipe the ~100-request window and blackout the miner_gauges
            # requests/timeouts/call_time series in Grafana for ~12 min). Runs
            # after initialize_structures() seeded miner_stats for all UIDs, so
            # this overlays saved counts onto the fresh zeroed structure.
            _loaded_miner_stats = validator_state.get("miner_stats", {})
            if _loaded_miner_stats:
                if not isinstance(getattr(self, "miner_stats", None), dict):
                    self.miner_stats = {}
                _restored = 0
                for _uid_key, _st in _loaded_miner_stats.items():
                    if not isinstance(_st, dict):
                        continue
                    try:
                        _uid = int(_uid_key)
                    except (TypeError, ValueError):
                        continue
                    if _uid < 0 or _uid >= self.effective_max_uids:
                        continue
                    self.miner_stats[_uid] = {
                        "requests": int(_st.get("requests", 0)),
                        "timeouts": int(_st.get("timeouts", 0)),
                        "failures": int(_st.get("failures", 0)),
                        "rejections": int(_st.get("rejections", 0)),
                        "call_time": list(_st.get("call_time", [])),
                    }
                    _restored += 1
                bt.logging.info(f"Restored miner_stats for {_restored} UIDs")
            _loaded_presence = validator_state.get("miner_presence", {})
            if _loaded_presence:
                _dcfg = getattr(getattr(getattr(self, 'config', None), 'scoring', None), 'debeta', None)
                _window = int(getattr(_dcfg, 'presence_window', None) or 50)
                _n = restore_miner_presence(self, _loaded_presence, _window)
                bt.logging.info(f"Restored miner_presence windows for {_n} UIDs")

            loaded_scores = validator_state["scores"]
            self.scores = torch.zeros(self.effective_max_uids, dtype=torch.float32, device=self.device)
            num_scores_to_copy = min(len(loaded_scores), self.effective_max_uids)
            self.scores[:num_scores_to_copy] = torch.tensor(loaded_scores[:num_scores_to_copy])
            # The moving average now takes each round at unit mass (update_scores). A state saved before that
            # carries the Pareto ladder's scale (a sum in the hundreds), which would outweigh many new rounds;
            # at unit sum it carries the same weights, since weights are L1-normalised downstream.
            _ssum = float(self.scores.sum())
            if _ssum > 1.0 + 1e-6:
                bt.logging.info(f"Rescaled the carried trading scores from sum {_ssum:.3f} to 1 (weights unchanged)")
                self.scores = self.scores / _ssum

            if len(loaded_scores) > self.effective_max_uids:
                bt.logging.warning(
                    f"Loaded state has {len(loaded_scores)} scores but current effective_max_uids is {self.effective_max_uids}. "
                    f"Truncating scores for UIDs {self.effective_max_uids} onwards."
                )
            elif len(loaded_scores) < self.effective_max_uids:
                bt.logging.info(
                    f"Loaded state has {len(loaded_scores)} scores but current effective_max_uids is {self.effective_max_uids}. "
                    f"Initializing scores for UIDs {len(loaded_scores)} onwards as 0.0."
                )

            loaded_gentrx_scores = validator_state.get("gentrx_scores", [])
            self.gentrx_scores = torch.zeros(self.effective_max_uids, dtype=torch.float32, device=self.device)
            num_gentrx_to_copy = min(len(loaded_gentrx_scores), self.effective_max_uids)
            if num_gentrx_to_copy:
                self.gentrx_scores[:num_gentrx_to_copy] = torch.tensor(loaded_gentrx_scores[:num_gentrx_to_copy])

            _ema = validator_state.get("trading_score_ema", {}) or {}
            self._trading_score_ema = {int(u): float(v) for u, v in _ema.items()}
            self._trading_score_ema_ts = validator_state.get("trading_score_ema_ts", None)
            _ema_n = validator_state.get("trading_score_ema_n", {}) or {}
            self._trading_score_ema_n = {int(u): int(v) for u, v in _ema_n.items()}
            _pema = validator_state.get("debeta_pool_ema") or {}
            self._debeta_pool_ema = {str(k): {int(u): float(x) for u, x in (v or {}).items()}
                                     for k, v in _pema.items()}
            # the layout these records were scored on; an older version's state has none (the engine reads its run's)
            self._scored_layout = validator_state.get("layout") or None

            loaded_activity = validator_state.get("activity_factors", {})
            if loaded_activity and isinstance(list(loaded_activity.values())[0], float):
                loaded_activity = {
                    uid: {bookId: loaded_activity[uid] for bookId in book_ids}
                    for uid in loaded_activity
                }

            self.activity_factors = {
                uid: {bookId: 0.0 for bookId in book_ids}
                for uid in range(self.effective_max_uids)
            }
            for uid, books in loaded_activity.items():
                if uid < self.effective_max_uids:
                    self.activity_factors[uid] = books
                else:
                    bt.logging.debug(f"Skipping activity_factors for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")

            loaded_pnl = validator_state.get("pnl_factors", {})
            if loaded_pnl and isinstance(list(loaded_pnl.values())[0], float):
                loaded_pnl = {
                    uid: {bookId: loaded_pnl[uid] for bookId in book_ids}
                    for uid in loaded_pnl
                }

            self.pnl_factors = {
                uid: {bookId: 1.0 for bookId in book_ids}
                for uid in range(self.effective_max_uids)
            }
            for uid, books in loaded_pnl.items():
                if uid < self.effective_max_uids:
                    self.pnl_factors[uid] = books
                else:
                    bt.logging.debug(f"Skipping pnl_factors for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")

            loaded_inventory = validator_state.get("inventory_history", {})
            self.inventory_history = {uid: {} for uid in range(self.effective_max_uids)}
            for uid, hist in loaded_inventory.items():
                if uid < self.effective_max_uids:
                    self.inventory_history[uid] = hist
                else:
                    bt.logging.debug(f"Skipping inventory_history for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")

            bt.logging.info("Processing inventory history...")
            for uid in self.inventory_history:
                for timestamp in self.inventory_history[uid]:
                    for bookId in book_ids:
                        if bookId not in self.inventory_history[uid][timestamp]:
                            self.inventory_history[uid][timestamp][bookId] = 0.0
                    self.inventory_history[uid][timestamp] = {
                        k: v for k, v in self.inventory_history[uid][timestamp].items()
                        if k in book_ids_set
                    }

            fundamental_seed.restore_state(self, validator_state)
            # the run change on the new clock: None when the state predates the seam or no roll is inside the window
            self.debeta_seam_ts = seam_ts_or_none(validator_state.get('debeta_seam_ts'))
            bt.logging.info("Processing kappa values...")
            if 'kappa_values' in validator_state:
                loaded_kappa = validator_state['kappa_values']
                self.kappa_values = {
                    uid: _default_kappa(book_ids)
                    for uid in range(self.effective_max_uids)
                }
                for uid, kappa_data in loaded_kappa.items():
                    if uid < self.effective_max_uids and kappa_data is not None:
                        kappa = kappa_data.copy()
                        if 'books' in kappa:
                            kappa['books'] = {
                                book_id: val for book_id, val in kappa['books'].items()
                                if book_id in book_ids_set
                            }
                            for book_id in book_ids:
                                if book_id not in kappa['books']:
                                    kappa['books'][book_id] = None
                        if 'books_weighted' in kappa:
                            kappa['books_weighted'] = {
                                book_id: val for book_id, val in kappa['books_weighted'].items()
                                if book_id in book_ids_set
                            }
                            for book_id in book_ids:
                                if book_id not in kappa['books_weighted']:
                                    kappa['books_weighted'][book_id] = None
                        self.kappa_values[uid] = kappa
                    elif uid >= self.effective_max_uids:
                        bt.logging.debug(f"Skipping kappa_values for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")
            elif 'sharpe_values' in validator_state:
                bt.logging.info("Converting sharpe_values to kappa_values format...")
                self.kappa_values = {
                    uid: _default_kappa(book_ids)
                    for uid in range(self.effective_max_uids)
                }
                for uid, sharpe_data in validator_state['sharpe_values'].items():
                    if uid < self.effective_max_uids and sharpe_data:
                        self.kappa_values[uid] = {
                            'books': sharpe_data.get('books_realized', {bookId: None for bookId in book_ids}),
                            'books_weighted': sharpe_data.get('books_weighted_realized', {bookId: None for bookId in book_ids}),
                            'total': sharpe_data.get('total_realized'),
                            'average': sharpe_data.get('average_realized'),
                            'median': sharpe_data.get('median_realized'),
                            'normalized_average': sharpe_data.get('normalized_average_realized', 0.0),
                            'normalized_median': sharpe_data.get('normalized_median_realized', 0.0),
                            'normalized_total': sharpe_data.get('normalized_total_realized', 0.0),
                            'activity_weighted_normalized_median': sharpe_data.get('activity_weighted_normalized_median_realized', 0.0),
                            'penalty': sharpe_data.get('penalty_realized', 0.0),
                            'score': sharpe_data.get('score_realized', 0.0),
                        }
                    elif uid >= self.effective_max_uids:
                        bt.logging.debug(f"Skipping sharpe_values conversion for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")
            else:
                self.kappa_values = {
                    uid: _default_kappa(book_ids)
                    for uid in range(self.effective_max_uids)
                }

            loaded_unnorm = validator_state.get("unnormalized_scores", {})
            self.unnormalized_scores = {uid: 0.0 for uid in range(self.effective_max_uids)}
            for uid, score in loaded_unnorm.items():
                if uid < self.effective_max_uids:
                    self.unnormalized_scores[uid] = score
                else:
                    bt.logging.debug(f"Skipping unnormalized_scores for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")

            _restore_trade_volumes(self, validator_state, book_ids, book_ids_set)

            # Rebuild the MVTRX push running totals from the freshly-loaded
            # realized_pnl_history. From here on, trade.py maintains them
            # incrementally — but at boot we need the full walk once.
            # A restart that missed the engine's start event loads the previous run's last window under
            # the previous clock; put it on the new one before anything sums it.
            from taos.im.validator.trade import rebase_entries_beyond_clock
            # an operator-supplied correction next to the state file: the positions held at the previous run's
            # end, so the phantoms are subtracted and the positions built since the run opened are kept
            _corr_path = self.validator_state_file + ".inv_correction.json"
            _corr = None
            if os.path.exists(_corr_path):
                try:
                    import json as _json
                    _corr = _json.load(open(_corr_path))
                    _npos = sum(len(v or {}) for v in (_corr.get("positions", _corr) if isinstance(_corr, dict) else {}).values() if isinstance(v, dict))
                    bt.logging.warning(f"Loaded fill-stream inventory correction from {_corr_path} ({_npos} positions)")
                except Exception as _cx:
                    bt.logging.error(f"Could not read {_corr_path}: {_cx}")
            self._histories_rebased_at_load = rebase_entries_beyond_clock(
                self, int(self.simulation_timestamp or 0),
                lookback=int(self.config.scoring.kappa.lookback), log=bt.logging.warning,
                inventory_correction=_corr)
            from taos.im.validator.trade import bootstrap_pnl_totals
            _bp_start = time.time()
            bootstrap_pnl_totals(self)
            bt.logging.info(
                f"Bootstrapped agent_pnl running totals for {len(self.agent_pnl_total)} UIDs "
                f"({time.time()-_bp_start:.3f}s)"
            )

            bt.logging.success(f"Loaded validator state for {self.effective_max_uids} UIDs")
        else:
            bt.logging.warning("All validator state files corrupted, initializing fresh state")
            validator_state = None
    else:
        validator_state = None

    if validator_state is None:
        if self.config.neuron.reset:
            bt.logging.warning("`neuron.reset is True, ignoring previous validator state")
        else:
            bt.logging.info("No valid validator state found, initializing new state")

        self.activity_factors = {
            uid: {bookId: 0.0 for bookId in book_ids}
            for uid in range(self.effective_max_uids)
        }
        self.pnl_factors = {
            uid: {bookId: 1.0 for bookId in book_ids}
            for uid in range(self.effective_max_uids)
        }
        self.inventory_history = {uid: {} for uid in range(self.effective_max_uids)}
        self.kappa_values = {
            uid: _default_kappa(book_ids)
            for uid in range(self.effective_max_uids)
        }
        self.unnormalized_scores = {uid: 0.0 for uid in range(self.effective_max_uids)}
        self.trade_volumes = {
            uid: {bookId: {'total': {}, 'maker': {}, 'taker': {}, 'self': {}}
                for bookId in book_ids}
            for uid in range(self.effective_max_uids)
        }
        self.volume_sums = defaultdict(lambda: defaultdict(float))
        self.maker_volume_sums = defaultdict(lambda: defaultdict(float))
        self.taker_volume_sums = defaultdict(lambda: defaultdict(float))
        self.self_volume_sums = defaultdict(lambda: defaultdict(float))
        self.fee_sums = defaultdict(lambda: defaultdict(float))
        self.roundtrip_volumes = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self.roundtrip_volume_sums = defaultdict(lambda: defaultdict(float))
        self.realized_pnl_history = defaultdict(lambda: defaultdict(dict))
        # Running totals over realized_pnl_history for the MVTRX push payload's
        # agent_pnl / agent_pnl_book fields. Maintained incrementally by
        # trade.py at every write/prune so the push builder doesn't have to
        # re-walk the entire O(N*T*B) history on every state cycle. Rebuilt
        # from realized_pnl_history via bootstrap_pnl_totals after load.
        self.agent_pnl_by_book = defaultdict(lambda: defaultdict(float))
        self.agent_pnl_total = defaultdict(float)
        self.open_positions = defaultdict(lambda: defaultdict(lambda: {
            'longs': deque(),
            'shorts': deque()
        }))

def load_state(self: Validator) -> None:
    """
    Loads validator and simulation state from msgpack or legacy PyTorch files.

    Behavior:
        - Converts `.pt` state files to msgpack if detected.
        - Loads simulation variables (balances, trades, notices, timestamps).
        - Loads validator data (scores, activity, Kappa values, volumes).
        - Reconstructs missing fields or reshapes data when schema versions differ.
        - Handles changes in effective_max_uids (benchmark agent count changes).
        - Reinitializes state when `neuron.reset=True` or files are absent.

    Returns:
        None
    """
    if os.path.exists(self.simulation_state_file.replace('.mp', '.pt')):
        bt.logging.info("Pytorch simulation state file exists - converting to msgpack...")
        pt_simulation_state = torch.load(self.simulation_state_file.replace('.mp', '.pt'), weights_only=False)
        with open(self.simulation_state_file, 'wb') as file:
            packed_data = msgpack.packb(
                {
                    "start_time": pt_simulation_state['start_time'],
                    "start_timestamp": pt_simulation_state['start_timestamp'],
                    "step_rates": pt_simulation_state['step_rates'],
                    "initial_balances": pt_simulation_state['initial_balances'],
                    "recent_trades": {book_id : [t.model_dump(mode='json') for t in book_trades] for book_id, book_trades in pt_simulation_state['recent_trades'].items()},
                    "recent_miner_trades": {uid : {book_id : [[t.model_dump(mode='json'), r] for t, r in trades] for book_id, trades in uid_miner_trades.items()} for uid, uid_miner_trades in pt_simulation_state['recent_miner_trades'].items()},
                    "pending_notices": pt_simulation_state['pending_notices'],
                    "simulation.logDir": pt_simulation_state['simulation.logDir']
                }, use_bin_type=True
            )
            file.write(packed_data)
        os.rename(self.simulation_state_file.replace('.mp', '.pt'), self.simulation_state_file.replace('.mp', '.pt') + ".bak")
        bt.logging.info(f"Pytorch simulation state file converted to msgpack at {self.simulation_state_file}")

    if not self.config.neuron.reset and os.path.exists(self.simulation_state_file):
        bt.logging.info(f"Loading simulation state variables from {self.simulation_state_file}...")


    if not self.config.neuron.reset:
        simulation_state = _try_load_state_file(self.simulation_state_file, "simulation")

        if simulation_state:
            # Delegate engine-specific fields (start_time, start_timestamp, step_rates,
            # logDir for simulation; book_ids, last_block, step, etc. for exchange)
            self.engine.restore_simulation_state(simulation_state)

            loaded_pending_notices = simulation_state.get("pending_notices", {})
            self.pending_notices = {uid: [] for uid in range(self.effective_max_uids)}
            for uid, notices in loaded_pending_notices.items():
                if uid < self.effective_max_uids:
                    self.pending_notices[uid] = notices
                else:
                    bt.logging.debug(f"Skipping pending_notices for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")
            loaded_initial_balances = simulation_state.get("initial_balances", {})
            self.initial_balances = {
                uid: {bookId: {'BASE': None, 'QUOTE': None, 'WEALTH': None}
                    for bookId in self.engine.book_ids}
                for uid in range(self.effective_max_uids)
            }
            for uid, initial_balances in loaded_initial_balances.items():
                if uid < self.effective_max_uids:
                    first_entry = next(iter(initial_balances.values()), {})
                    if 'WEALTH' not in first_entry:
                        self.initial_balances[uid] = {
                            bookId: initial_balance | {'WEALTH': self.simulation.miner_wealth}
                            for bookId, initial_balance in initial_balances.items()
                        }
                    else:
                        self.initial_balances[uid] = initial_balances
                else:
                    bt.logging.debug(f"Skipping initial_balances for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")

            self.recent_trades = {}
            _rt_dropped = 0
            for book_id, book_trades in simulation_state.get("recent_trades", {}).items():
                _clean, _n = sanitize_recent_trades(book_trades)
                _rt_dropped += _n
                self.recent_trades[book_id] = [TradeInfo.model_construct(**t) for t in _clean]
            if _rt_dropped:
                bt.logging.warning(
                    f"recent_trades: dropped {_rt_dropped} restored trade(s) whose id is not the "
                    f"engine's integer id (unjoinable to any recorded trade; see sanitize_recent_trades)"
                )
            loaded_recent_miner_trades = simulation_state.get("recent_miner_trades", {})
            self.recent_miner_trades = {
                uid: {bookId: [] for bookId in self.engine.book_ids}
                for uid in range(self.effective_max_uids)
            }
            _mt_dropped = [0]
            if loaded_recent_miner_trades:
                for uid, uid_miner_trades in loaded_recent_miner_trades.items():
                    if uid < self.effective_max_uids:
                        _mt_clean = {}
                        for book_id, trades in uid_miner_trades.items():
                            _c, _n = sanitize_miner_trades(trades)
                            _mt_dropped[0] += _n
                            # Files saved before the close-reason fix carry the engine's integer `cr`.
                            _mt_clean[book_id] = [[trade_event_from_wire(t), r] for t, r in _c]
                        self.recent_miner_trades[uid] = {
                            book_id: v
                            for book_id, v in _mt_clean.items()
                        }
                    else:
                        bt.logging.debug(f"Skipping recent_miner_trades for UID {uid} (exceeds effective_max_uids={self.effective_max_uids})")
                if _mt_dropped[0]:
                    bt.logging.warning(
                        f"recent_miner_trades: dropped {_mt_dropped[0]} restored trade(s) with no fee "
                        f"fields (a fee cannot be reconstructed; metrics publishing read them as "
                        f"attributes and died: 'TradeEvent' object has no attribute 'Tf')"
                    )

            bt.logging.success("Loaded simulation state")
        else:
            bt.logging.warning("All simulation state files corrupted, initializing fresh state")
            simulation_state = None
    else:
        simulation_state = None

    if simulation_state is None:
        if self.config.neuron.reset:
            bt.logging.warning("`neuron.reset is True, ignoring previous state")
        else:
            bt.logging.info("No valid simulation state found, initializing new state")

        self.pending_notices = {uid: [] for uid in range(self.effective_max_uids)}
        self.initial_balances = {
            uid: {bookId: {'BASE': None, 'QUOTE': None, 'WEALTH': None}
                for bookId in self.engine.book_ids}
            for uid in range(self.effective_max_uids)
        }
        self.recent_trades = {bookId: [] for bookId in self.engine.book_ids}
        self.recent_miner_trades = {
            uid: {bookId: [] for bookId in self.engine.book_ids}
            for uid in range(self.effective_max_uids)
        }
        self.fundamental_price = {bookId: None for bookId in self.engine.book_ids}

    _load_validator_state(self)


def load_class_counterparty_rows(validator_state) -> tuple:
    """The per-class counterparty histories from a state file and their running rows: ``(hist, rows)``, both
    keyed by class index; empty on a snapshot written before them or on a single market."""
    hist = {}
    for c, d1 in (validator_state.get("debeta_cpc_hist") or {}).items():
        hist[int(c)] = {int(k1): {int(k2): {int(ts): float(v) for ts, v in (tsd or {}).items()}
                              for k2, tsd in (d2 or {}).items()}
                      for k1, d2 in (d1 or {}).items()}
    rows = {c: sum_hist_2level(h) for c, h in hist.items()}
    return hist, rows


debeta_hist_snapshot = build_debeta_state
