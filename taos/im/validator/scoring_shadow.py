# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""Shadow scoring service — Q3 Stage A (parity-gated groundwork for the split).

Goal: move all history-consuming background work (volume/PnL accounting, reward,
save, report prep) out of the validator main process. Before any cutover, this
shadow proves the replication property: a subprocess fed (a) one snapshot of the
history structures and (b) the same raw state bytes per round maintains
BIT-IDENTICAL structures by running the very same trade.update_trade_volumes.

Mechanics:
- Main tees each round's raw msgpack state bytes over a socketpair (sent on a
  single-thread executor: FIFO framing, ~10ms GIL-released syscalls off-loop).
- One-time INIT under _reward_lock: each history structure is plainified
  (lambda-factory defaultdicts are unpicklable), pickled and streamed; the child
  rebuilds the exact defaultdict/deque shells and applies buffered rounds newer
  than the snapshot.
- Both sides compute a cheap parity digest at deterministic sim-timestamps
  (counts + running totals; ~10ms); the child ships its digest back and main
  logs [SHADOW-PARITY] MATCH/MISMATCH against its own ring.

Default OFF (SCORING_SHADOW=1 or a repo-root .scoring_shadow sentinel enables);
zero effect on scoring — the child's structures are observed, never consumed.
"""
import hashlib
import multiprocessing
import os
import io
import pickle
import struct
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SHADOW_PARITY_NS = int(os.environ.get("SHADOW_PARITY_NS", "10000000000"))
# Parity self-heal storm breaker. This many re-INITs inside this window means the child cannot be
# brought into parity at all (a structure missing from the snapshot, a dropped tee) and every further
# re-INIT only stalls main for the snapshot: the service suspends itself and main scores in-process
# until the validator restarts. 0 disables. A storm of re-INITs inside the window, none of which
# holds parity, is the signature this breaker exists for.
# The side queue's cap, matching the pre-INIT queue's 64. Both hold whole rounds of raw state.
SHADOW_SIDE_BUFFER_MAX = int(os.environ.get("SHADOW_SIDE_BUFFER_MAX", "64"))
SHADOW_REINIT_STORM_N = int(os.environ.get("SHADOW_REINIT_STORM_N", "3"))
SHADOW_REINIT_STORM_S = float(os.environ.get("SHADOW_REINIT_STORM_S", "900"))
# A re-INIT waits until main has applied every state the dropped replica consumed (see init_waits). Main's lag
# behind the listener is held to a few rounds by the query block on pending reward tasks, so the wait is a few
# rounds; past this many the INIT runs regardless, so a clock that never reaches the floor still re-initialises.
SHADOW_REINIT_WAIT_MAX = int(os.environ.get("SHADOW_REINIT_WAIT_MAX", "16"))
# Cutover VERIFY (main recomputes every SCORING_PROC_VERIFY_EVERY-th boundary and cross-checks the
# child) is a second full get_rewards under the reward lock. A due check runs only while at most
# MAX_PENDING reward tasks are queued (the running one included); otherwise it is deferred to the
# next boundary, and after FORCE_AFTER deferrals it runs regardless so a permanently busy box still
# verifies. Unthrottled, a VERIFY holds the reward lock long enough for the queue to cross the
# query-blocking threshold, and miners go unqueried while it does.
# Every 60th boundary by default: a VERIFY is a second full scoring and lengthens the round beside it. The parity
# digest compares the accumulators every SHADOW_PARITY_NS and re-initialises the child on two mismatches in a row,
# so VERIFY is the end-to-end backstop for what the digest does not cover.
SCORING_PROC_VERIFY_EVERY = int(os.environ.get("SCORING_PROC_VERIFY_EVERY", "60"))
SCORING_PROC_VERIFY_MAX_PENDING = int(os.environ.get("SCORING_PROC_VERIFY_MAX_PENDING", "2"))
SCORING_PROC_VERIFY_FORCE_AFTER = int(os.environ.get("SCORING_PROC_VERIFY_FORCE_AFTER", "3"))


def scoring_proc_verify_decision(pending_reward_tasks: int, deferrals: int) -> tuple:
    """Whether a due VERIFY runs at this boundary. Returns (run, deferrals_after)."""
    if pending_reward_tasks <= SCORING_PROC_VERIFY_MAX_PENDING or deferrals >= SCORING_PROC_VERIFY_FORCE_AFTER:
        return True, 0
    return False, deferrals + 1


class VerifyScheduler:
    """When main runs the in-process VERIFY of the cutover child, one decision per scoring boundary.

    A check falls due every `every` boundaries. A due check runs when the reward queue is short
    (scoring_proc_verify_decision); otherwise the WHOLE due period is skipped and counted, and after
    enough skipped periods the next due check runs regardless. The period is consumed either way: a due flag
    carried to the next boundary would find the queue the same size, since the adoption wait alone queues
    three rounds, so the check would only slide three boundaries and keep the old cadence. Skipping the
    period gives one VERIFY per (force_after + 1) * every boundaries on a busy box and every `every`
    on an idle one.
    """

    def __init__(self, every: int):
        self.every = max(1, int(every))
        self.deferrals = 0
        self.last = None  # "ran", "deferred" or None when the boundary was not due

    @property
    def skips_before_force(self) -> int:
        """How many more due periods may be skipped before one runs regardless of the queue."""
        return max(0, SCORING_PROC_VERIFY_FORCE_AFTER - self.deferrals)

    def boundary(self, n: int, pending_reward_tasks: int) -> bool:
        """`n` is the running count of cutover boundaries; returns whether VERIFY runs at this one."""
        self.last = None
        if n % self.every != 0:
            return False
        run, self.deferrals = scoring_proc_verify_decision(pending_reward_tasks, self.deferrals)
        self.last = "ran" if run else "deferred"
        return run

# De-beta fill-stream accumulators (trade.update_trade_volumes). Running sums keyed {uid: {book: x}}
# (debeta_inv is {book: {uid: x}}) as two-level float defaultdicts; the rest plain dicts: the
# reconstruction state, the capture-mid print windows, the P11 counterparty sums and the
# timestamped histories every sum is pruned from.
_DEBETA_DD2 = ["capture_buy_sums", "capture_sell_sums", "realized_buy_sums", "realized_sell_sums", "debeta_mtm", "debeta_invsum", "debeta_inv",
               "debeta_heldn", "debeta_heldinv", "debeta_helddrift", "debeta_notional",
               "debeta_mtm_alt", "debeta_invsum_alt", "debeta_inv_alt",
               "debeta_mtm_co", "debeta_invsum_co", "debeta_inv_co", "debeta_adj_co",
               "debeta_maker_buy_notional", "debeta_maker_sell_notional", "debeta_at_best", "debeta_best_size",
               "debeta_conj", "capture_taker_buy_sums", "capture_taker_sell_sums"]
_DEBETA_PLAIN = [
    "debeta_invn", "debeta_pfirst", "debeta_plast", "debeta_drift", "debeta_mark_state",
    "debeta_capture_mid", "debeta_cp", "debeta_cpc", "debeta_cpc_hist",
    "debeta_capbuy_hist", "debeta_capsell_hist", "debeta_realbuy_hist", "debeta_realsell_hist", "debeta_mtm_hist", "debeta_invsum_hist",
    "debeta_invn_hist", "debeta_drift_hist", "debeta_cp_hist", "debeta_captkbuy_hist", "debeta_captksell_hist",
    "debeta_msgs", "debeta_fills", "debeta_msg_hist", "debeta_fill_hist", "capture_fee_check",
    "debeta_dusttakes", "debeta_dustmakes", "debeta_dusttake_hist", "debeta_dustmake_hist",
    "debeta_heldn_hist", "debeta_heldinv_hist", "debeta_helddrift_hist", "debeta_notional_hist",
    "debeta_invn_alt", "debeta_pfirst_alt", "debeta_plast_alt", "debeta_drift_alt", "debeta_mark_state_alt",
    "debeta_mtm_alt_hist", "debeta_invsum_alt_hist", "debeta_invn_alt_hist", "debeta_drift_alt_hist",
    "debeta_invn_co", "debeta_pfirst_co", "debeta_plast_co", "debeta_drift_co", "debeta_mark_state_co",
    "debeta_mtm_co_hist", "debeta_invsum_co_hist", "debeta_invn_co_hist", "debeta_drift_co_hist",
    "debeta_maker_buy_notional_hist", "debeta_maker_sell_notional_hist", "debeta_at_best_hist", "debeta_best_size_hist",
    "debeta_conj_hist", "debeta_conj_farm", "debeta_conj_farm_hist", "debeta_conj_ref", "debeta_conj_clock",
    "debeta_conj_samples", "_debeta_class_vectors", "_debeta_handover", "_debeta_young_books",
    "debeta_pending_inv", "uid_coldkeys", "trader_coldkeys",
    "_debeta_rule_history", "debeta_block_hist",
]

_SCALAR_NAMES = ("debeta_seam_ts",)   # scalars among the structures: a missing one is None, not an empty map


def init_default(name: str):
    """What the INIT ships for a structure the validator does not hold yet: None for a scalar, an empty map else."""
    return None if name in _SCALAR_NAMES else {}


_STRUCT_NAMES = [
    "trade_volumes", "volume_sums", "maker_volume_sums", "taker_volume_sums",
    "self_volume_sums", "fee_sums", "roundtrip_volumes", "roundtrip_volume_sums",
    "realized_pnl_history", "agent_pnl_by_book", "agent_pnl_total",
    "open_positions", "inventory_history", "inventory_quote", "initial_balances",
    "recent_trades", "recent_miner_trades",
    # Shadow-reward inputs: mutated in place by score_uids each interval, so
    # once initialized the child's own scoring keeps them in lockstep with main.
    "kappa_values", "activity_factors", "pnl_factors",
    # the run change on the new clock (0.6.8, the seam split): a child started inside the window after a roll must
    # strip each run on its own as main does; None when no roll is inside the window
    "debeta_seam_ts",
    # The de-beta accumulators. A snapshot without them would restart the child's making and skill windows
    # from zero at every INIT (and every parity re-INIT) while main's kept going; in cutover mode the child's
    # are the ones that score, so frequent re-INITs would leave the legs computed over a tiny slice of fills.
    *_DEBETA_DD2,
    *_DEBETA_PLAIN,
    # Redelivery dedup ledgers (exchange mode): a child with an empty ledger counts every redelivered
    # fill again.
    "_debeta_seen_tids", "_volume_seen_tids",
    # The per-entry legs' cadence (trade.per_entry_legs_due, 0.6.8): the child must run the inventory, at-best and
    # the conjunction at the same states as main, with the same weights.
    "legs_clock",
]


def shadow_enabled() -> bool:
    """Whether the scoring shadow is switched on for this validator."""
    if os.environ.get("SCORING_SHADOW", "0") == "1":
        return True
    try:
        repo_root = Path(__file__).resolve().parents[3]
        return (repo_root / ".scoring_shadow").exists()
    except Exception:
        return False


SERVICE_CLOCK_READ_EVERY_S = 60.0


class ServiceClock:
    """The service's reading of its replica against the clock (trade.stamps_ahead_of_clock), kept off the reward's
    path.

    The reading walks every stamp-keyed dict, so its cost grows with the history, not the book count, and read with
    every score it delays each reward. A score ships the last reading; the walk runs after the scores are sent, at
    most once per every_s; after a start, a re-INIT or a run change (reset) the next score reads at once, since that
    is where a history can land on the wrong clock. A failed reading (None) waits for the interval like any other."""

    def __init__(self, read, every_s: float = SERVICE_CLOCK_READ_EVERY_S, clock=None):
        self._read = read
        self._every = float(every_s)
        self._clock = clock or time.monotonic
        self.reading = None
        self._at = None

    def reset(self) -> None:
        self.reading, self._at = None, None

    def for_score(self):
        if self._at is None:
            self.reading, self._at = self._read(), self._clock()
        return self.reading

    def after_send(self) -> None:
        if self._at is not None and self._clock() - self._at >= self._every:
            self.reading, self._at = self._read(), self._clock()


def cutover_enabled() -> bool:
    """Cutover mode: the scoring service computes rewards authoritatively and
    main adopts them (with per-interval fallback and periodic verification).

    DEFAULT ON (validated live: full score-vector VERIFY, history parity through
    dereg resets, automatic in-process fallback). Disable with SCORING_PROC=0 or
    a repo-root .no_scoring_proc sentinel — the quick rollback switches. The
    legacy .scoring_proc opt-in sentinel is now redundant (harmless if present)."""
    env = os.environ.get("SCORING_PROC")
    if env == "0":
        return False
    if env == "1":
        return True
    try:
        repo_root = Path(__file__).resolve().parents[3]
        return not (repo_root / ".no_scoring_proc").exists()
    except Exception:
        return True


def init_timings_line(timings: dict, top: int = 5) -> str:
    """The INIT's cost in one line: the structures' total seconds and bytes, then the `top` slowest as
    name seconds (MB, the slowest of its three steps)."""
    if not timings:
        return "no structures"
    def total(t):
        return t["plainify_s"] + t["pickle_s"] + t["send_s"]
    secs = sum(total(t) for t in timings.values())
    size = sum(t["bytes"] for t in timings.values())
    slowest = sorted(timings.items(), key=lambda kv: -total(kv[1]))[:top]
    parts = []
    for name, t in slowest:
        step = max(("plainify", t["plainify_s"]), ("pickle", t["pickle_s"]), ("send", t["send_s"]), key=lambda x: x[1])[0]
        parts.append(f"{name} {total(t):.2f}s ({t['bytes'] / 1e6:.1f} MB, {step})")
    return f"{len(timings)} structures {secs:.2f}s {size / 1e6:.1f} MB; slowest: " + ", ".join(parts)


def _plainify(obj):
    """Recursively convert dict-likes to plain dicts so lambda-factory
    defaultdicts pickle; deques, tuples and model objects pass through
    (they pickle natively). Values are never copied deeper than needed."""
    if isinstance(obj, dict):
        return {k: _plainify(v) for k, v in obj.items()}
    if isinstance(obj, deque):
        return deque(_plainify(v) for v in obj)
    if isinstance(obj, list):
        return [_plainify(v) for v in obj]
    return obj


class _PlainPickler(pickle.Pickler):
    """Pickles a structure as _plainify would copy it, without the copy: every defaultdict, whatever
    its factory (lambdas do not pickle), goes to the stream as a plain dict with the same items, nested ones through
    the same override as the pickler reaches them; deques, lists, tuples and model objects pickle natively. The child
    loads plain dicts, as it did from the copy. On mainnet's 128/64/64 save the copy was 7.7 of the INIT's 14.7 s at
    rest (trade_volumes alone 3.2 s for 189 MB)."""

    def reducer_override(self, obj):
        if isinstance(obj, dict) and type(obj) is not dict:
            return (dict, (), None, None, iter(obj.items()))
        return NotImplemented


def dump_plain(obj) -> bytes:
    """pickle.dumps(_plainify(obj), protocol 5) without the plain copy."""
    buf = io.BytesIO()
    _PlainPickler(buf, protocol=5).dump(obj)
    return buf.getvalue()


def kept_frame(validator) -> bytes | None:
    """Main's kept accounts (set only under dirtyAccountsOnly) as one msgpack frame for the INIT, or None. They are
    the engine's own msgpack output, plain dicts and lists, so they need neither _plainify nor pickle: one C-level pack
    in place of a Python walk of every entry under the reward lock (0.08 s against 0.95 to 1.87 s at 256 books). They are not
    one of _STRUCT_NAMES, so no checkpoint carries them: after a restore the first state cannot be completed and the
    engine is asked for every account in full."""
    kept = getattr(validator, "kept_accounts", None)
    if not kept:
        return None
    import msgpack
    return msgpack.packb(kept, use_bin_type=True)


def kept_from_frame(blob: bytes) -> dict:
    """The kept accounts an INIT's frame carries, keyed by agent and book id as main keeps them."""
    import msgpack
    return msgpack.unpackb(blob, raw=False, strict_map_key=False)


def _rebuild_structs(parts: dict) -> dict:
    """Rebuild the exact container shells main uses, so missing-key behaviour
    (load-bearing defaultdict auto-creation) is identical in the shadow."""
    out = {}

    def dd_float_2(plain):
        """Recursively round every float in a nested structure to 2 decimals for stable digests."""
        d = defaultdict(lambda: defaultdict(float))
        for uid, books in plain.items():
            inner = defaultdict(float)
            inner.update(books)
            d[uid] = inner
        return d

    for name in ("volume_sums", "maker_volume_sums", "taker_volume_sums",
                 "self_volume_sums", "fee_sums", "roundtrip_volume_sums",
                 "agent_pnl_by_book"):
        out[name] = dd_float_2(parts.get(name, {}))

    apt = defaultdict(float)
    apt.update(parts.get("agent_pnl_total", {}))
    out["agent_pnl_total"] = apt

    rtv = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for uid, books in parts.get("roundtrip_volumes", {}).items():
        for book_id, vols in books.items():
            inner = defaultdict(float)
            inner.update(vols)
            rtv[uid][book_id] = inner
    out["roundtrip_volumes"] = rtv

    rpn = defaultdict(lambda: defaultdict(dict))
    for uid, hist in parts.get("realized_pnl_history", {}).items():
        inner = defaultdict(dict)
        inner.update(hist)
        rpn[uid] = inner
    out["realized_pnl_history"] = rpn

    pos = defaultdict(lambda: defaultdict(lambda: {'longs': deque(), 'shorts': deque()}))
    for uid, books in parts.get("open_positions", {}).items():
        for book_id, p in books.items():
            pos[uid][book_id] = {
                'longs': deque(p.get('longs', ())),
                'shorts': deque(p.get('shorts', ())),
            }
    out["open_positions"] = pos

    for name in _DEBETA_DD2:
        out[name] = dd_float_2(parts.get(name, {}))
    for name in _DEBETA_PLAIN + ["_debeta_seen_tids", "_volume_seen_tids", "legs_clock"]:
        out[name] = parts.get(name, {})

    for name in ("trade_volumes", "inventory_history", "inventory_quote", "initial_balances",
                 "recent_trades", "recent_miner_trades",
                 "kappa_values", "activity_factors", "pnl_factors"):
        out[name] = parts.get(name, {})
    if "kept_accounts" in parts:  # the INIT's own frame (kept_frame), not one of _STRUCT_NAMES
        out["kept_accounts"] = parts["kept_accounts"]
    out["debeta_seam_ts"] = parts.get("debeta_seam_ts")   # a scalar, None without a roll inside the window

    return out


def compute_parity_components(s) -> dict:
    """Per-structure digests of the history state (duck-typed: works on the
    Validator and the shadow container alike). Sorted keys + sorted-value sums
    make each insertion-order independent; exact float repr keeps them
    bit-sensitive to real divergence. Kept per-field so a mismatch names the
    diverging structure instead of just failing a combined hash."""
    def sum_books(d):
        """Sum a per-book mapping into one total."""
        return tuple(
            (int(u), float(sum(sorted(float(x) for x in b.values()))))
            for u, b in sorted(d.items())
        )

    def h(v):
        """Short stable hash of a value, for digest comparison."""
        return hashlib.md5(repr(v).encode()).hexdigest()[:12]

    return {
        "n_pnl": h(sum(len(hh) for hh in s.realized_pnl_history.values())),
        "n_tv": h(sum(len(r.get('total', {})) for b in s.trade_volumes.values() for r in b.values())),
        "n_rt": h(sum(len(v) for b in s.roundtrip_volumes.values() for v in b.values())),
        "n_pos": h(sum(len(p['longs']) + len(p['shorts'])
                       for b in s.open_positions.values() for p in b.values())),
        "pnl_total": h(tuple(sorted((int(u), float(v)) for u, v in s.agent_pnl_total.items()))),
        "pnl_book": h(sum_books(s.agent_pnl_by_book)),
        "vol": h(sum_books(s.volume_sums)),
        "rt": h(sum_books(s.roundtrip_volume_sums)),
        # The de-beta legs' inputs: a child scoring on accumulators main does not share must show here,
        # not only in the scores it publishes.
        "debeta_cap": h(sum_books(getattr(s, "capture_buy_sums", {}) or {})
                        + sum_books(getattr(s, "capture_sell_sums", {}) or {})),
        "debeta_real": h(sum_books(getattr(s, "realized_buy_sums", {}) or {})
                         + sum_books(getattr(s, "realized_sell_sums", {}) or {})),
        "debeta_mtm": h(sum_books(getattr(s, "debeta_mtm", {}) or {})),
        "prune": h(getattr(s, "_last_prune_timestamp", None)),
    }


def pnl_len_vector(s) -> dict:
    """{uid: len(realized_pnl_history[uid])} for non-empty hists — the uid-level
    breakdown behind the n_pnl component, shipped with parity frames so an
    n_pnl mismatch names WHICH uids diverge (and by how much)."""
    return {int(u): len(h) for u, h in s.realized_pnl_history.items() if h}


def mtm_vector(s) -> dict:
    """{uid: (books held, summed mark-to-market, summed inventory on those books)} for debeta_mtm, the uid-level breakdown behind the
    debeta_mtm component. A divergence on that structure otherwise shows only as two hashes in the log; this names
    the uids so the cause can be read."""
    inv = getattr(s, "debeta_inv", {}) or {}          # {book: {uid: inventory}}
    out = {}
    for u, b in (getattr(s, "debeta_mtm", {}) or {}).items():
        vals = [float(x) for x in (b or {}).values()]
        inv_sum = sum(float((inv.get(bk) or {}).get(u, 0.0)) for bk in (b or {}))
        out[int(u)] = (len(vals), round(float(sum(sorted(vals))), 6), round(inv_sum, 6))
    return out


def mtm_books_vector(s) -> dict:
    """Per uid and book, (mark-to-market, inventory), plus each book's last price and whether its rolling mark
    state carries a previous mark: the three inputs the marking loop needs. Shipped with the parity frame so a
    debeta_mtm mismatch shows WHICH input differs for the diverging uid."""
    inv = getattr(s, "debeta_inv", {}) or {}
    plast = getattr(s, "debeta_plast", {}) or {}
    mark = getattr(s, "debeta_mark_state", {}) or {}
    books = {}
    for u, b in (getattr(s, "debeta_mtm", {}) or {}).items():
        books[int(u)] = {int(bk): (round(float(v), 6), round(float((inv.get(bk) or {}).get(u, 0.0)), 6)) for bk, v in (b or {}).items()}
    return {"books": books, "p_last": {int(bk): (None if v is None else round(float(v), 6)) for bk, v in plast.items()},
            "mark_prev": {int(bk): (st or {}).get("prev") is not None for bk, st in mark.items()}}


def fills_last_vector(s) -> dict:
    """{uid: {book: [count, signed quantity]}} of the fills this side applied on the last state."""
    return {int(u): {int(b): [int(e[0]), round(float(e[1]), 6)] for b, e in bk.items()}
            for u, bk in (getattr(s, "_fills_applied_last", None) or {}).items()}


def fills_last_diff(mine: dict, theirs: dict, uid) -> dict:
    """{book: (mine, theirs)} where the two sides' last-state fills for `uid` differ; {} when they agree."""
    a, b = (mine or {}).get(uid) or {}, (theirs or {}).get(uid) or {}
    return {bk: (a.get(bk), b.get(bk)) for bk in sorted(set(a) | set(b)) if a.get(bk) != b.get(bk)}


def parity_vectors(s) -> dict:
    """The uid-level vectors that ride with a parity frame, one function for both sides."""
    return {"n_pnl": pnl_len_vector(s), "debeta_mtm": mtm_vector(s), "mtm_books": mtm_books_vector(s),
            "fills_last": fills_last_vector(s)}


def uid_level_diff(mine: dict, theirs: dict, limit: int = 8) -> dict:
    """The uids whose vector entries differ, largest sum difference first and one-sided uids after, capped
    at `limit`, plus the one-sided lists and the total count. Entries are (books, sum) pairs or ints."""
    def _sum(e):
        if e is None:
            return None
        return float(e[1]) if isinstance(e, (tuple, list)) else float(e)
    diff = {u: (mine.get(u), theirs.get(u)) for u in set(mine) | set(theirs) if mine.get(u) != theirs.get(u)}
    only_main = sorted(u for u, (a, b) in diff.items() if b is None)
    only_shadow = sorted(u for u, (a, b) in diff.items() if a is None)
    # largest difference first; a side with no entry counts as zero, so a uid one side never saw ranks by its size
    ordered = sorted(diff, key=lambda u: -abs((_sum(diff[u][0]) or 0.0) - (_sum(diff[u][1]) or 0.0)))[:limit]
    return {"uids": {u: diff[u] for u in ordered}, "only_main": only_main, "only_shadow": only_shadow, "n_diff": len(diff)}


def compute_parity_digest(s) -> str:
    """Combined digest over the per-structure components."""
    comps = compute_parity_components(s)
    return hashlib.md5(repr(sorted(comps.items())).encode()).hexdigest()


class ShadowState:
    """Attribute container exposing exactly the surface trade.update_trade_volumes
    (and, for shadow-reward, score_uids) touches, so the shadow runs the SAME
    functions on the SAME shapes."""

    def __init__(self, structs: dict, knobs: dict):
        self.kept_accounts = {}
        for name, value in structs.items():
            setattr(self, name, value)
        self._last_prune_timestamp = knobs.get("_last_prune_timestamp")
        self._last_accounted_ts = knobs.get("_last_accounted_ts")
        self.step = knobs.get("step", 0)
        self.effective_max_uids = knobs["effective_max_uids"]
        self.config = knobs["config"]
        self.simulation = knobs["simulation"]
        # Shadow-reward inputs (see shadow_score). kappa_cache stays empty —
        # the fingerprint cache is off by default and score_uids gates on it.
        self.scoring_config = knobs.get("scoring_config")
        self.simulation_config = knobs.get("simulation_config")
        self.scoring_interval = knobs.get("scoring_interval", 0)
        self.validator_uid = knobs.get("validator_uid")
        self.kappa_cache = {}
        self.deregistered_uids = []
        # 0.6.8 D3: main runs no per-entry legs, so this replica's are the only current ones
        self.legs_here = bool(knobs.get("legs_here", False))

    def pagerduty_alert(self, message, details=None):
        """Raise a PagerDuty alert from the shadow process.

        Args:
            message: Incident summary.
            details: Structured context attached to the incident.
        """
        print(f"[SHADOW] pagerduty (suppressed): {message}", flush=True)


def set_aside_legs(shadow) -> dict | None:
    """The per-entry legs' structures of a replica that alone runs them, kept across a re-INIT: main's copies are
    stale while the service runs the legs (0.6.8 D3), so an INIT must not replace them."""
    from taos.im.validator.trade import LEGS_OWN
    if shadow is None or not getattr(shadow, "legs_here", False):
        return None
    return {name: getattr(shadow, name) for name in LEGS_OWN if hasattr(shadow, name)}


def install_legs(shadow, kept: dict | None) -> None:
    """After an INIT, for a replica that alone runs the legs: its own legs set aside at the re-INIT replace main's
    copies; a fresh replica keeps main's (the last saved or pulled) with both clocks restarted, so its first run
    counts only itself and not the time it was down."""
    if not getattr(shadow, "legs_here", False):
        return
    if kept:
        for name, value in kept.items():
            setattr(shadow, name, value)
    else:
        shadow.legs_clock = {}
        shadow.debeta_conj_clock = {}


def note_accounting(shadow) -> None:
    """Keep the state's accounting time (wall, thread CPU, legs ran), for the next score's legs report: the service's
    own cost per state, which must stay under the time between states."""
    p = getattr(shadow, "accounting_profile", None)
    if not p:
        return
    recent = shadow.__dict__.setdefault("accounting_recent", [])
    recent.append((round(p["wall"], 4), round(p["cpu"], 4), int(p.get("due", 1))))
    del recent[:-200]


def legs_report(shadow) -> dict:
    """What the report reads of the legs, shipped with each score while the service alone runs them: each uid's
    first, previous and newest inventory entry, the time of the legs' last run, and the states' accounting times
    since the last score."""
    from taos.im.validator.trade import minimal_inventory
    recent = shadow.__dict__.pop("accounting_recent", None) or []
    return {"inventory": minimal_inventory(getattr(shadow, "inventory_history", None) or {}),
            "ts": (getattr(shadow, "legs_clock", None) or {}).get("last"), "accounting": recent}


def legs_frame(shadow) -> dict | None:
    """The legs' structures, plain, for a save main writes itself (ScoringShadow.request_legs)."""
    from taos.im.validator.trade import LEGS_OWN
    if shadow is None:
        return None
    return {name: _plainify(getattr(shadow, name)) for name in LEGS_OWN if hasattr(shadow, name)}


def install_pulled_legs(validator, plain: dict | None) -> bool:
    """Main takes the service's legs, with main's container shells, before writing a save of its own."""
    from taos.im.validator.trade import LEGS_OWN
    if not plain:
        return False
    rebuilt = _rebuild_structs(plain)
    for name in LEGS_OWN:
        if name in plain:
            setattr(validator, name, rebuilt[name])
    return True


def shadow_score(shadow: ShadowState, sim_ts: int, deregs: list,
                 gentrx_scores=None, gentrx_ema=None,
                 trading_ema=None, trading_ema_n=None, trading_ema_ts=None,
                 absent=None, presence=None, debeta_pool_ema=None) -> dict:
    """Run the SAME scoring main runs (score_uids + Pareto distribute) on the
    shadow's structures. Mutates kappa/activity/pnl factors in place exactly as
    main's reward does, keeping the shadow in lockstep.

    GenTRX inputs are main-side state: shipped in via score_at (cutover mode)
    or empty (shadow mode — the trading comparison is unaffected either way;
    the EMA state round-trips through main so the child stays stateless).

    Returns {'trading', 'gentrx', 'factors', 'gentrx_ema'} — everything main
    adopts in cutover mode.

    Args:
        shadow: The shadow's replica structures.
        sim_ts: Simulation timestamp of the boundary being scored.
        deregs: Uids deregistered this round.
        gentrx_scores: Live GenTRX scores.
        gentrx_ema: Carried GenTRX EMA.
        trading_ema: Carried trading EMA.
        trading_ema_n: Carried per-uid EMA counts.
        trading_ema_ts: Carried per-uid EMA timestamps.
        debeta_pool_ema: Carried smoothed making term and share, under the proportional making pool.

    Returns:
        The shadow's scoring result for parity comparison.
    """
    from taos.im.config import debeta_dial
    from taos.im.validator.reward import (apply_track_record_ema, compute_debeta_scores, making_pool_inputs,
                                          note_skill_share, paid_skill_share, pool_pay_vector, score_uids,
                                          skill_bar, smoothed_skill_share)

    shadow.deregistered_uids = list(deregs)
    # the scorer's clock: the run-boundary handover's weight is read against it, as in main
    shadow.simulation_timestamp = int(sim_ts)
    # The presence gate's absent set is main-side knowledge (query outcomes), shipped with the inputs.
    shadow.debeta_absent = (set(int(u) for u in absent) if absent is not None else None)
    # The graded presence share, main-side knowledge too, shipped the same way.
    shadow.debeta_presence_shares = ({int(u): float(v) for u, v in presence.items()} if presence is not None else None)
    all_uids = list(range(shadow.effective_max_uids))
    _ema = dict(gentrx_ema or {})
    validator_data = {
        'kappa_values': shadow.kappa_values,
        'kappa_cache': shadow.kappa_cache,
        'activity_factors': shadow.activity_factors,
        'pnl_factors': shadow.pnl_factors,
        'roundtrip_volumes': shadow.roundtrip_volumes,
        'realized_pnl_history': shadow.realized_pnl_history,
        'config': shadow.scoring_config,
        'simulation_config': shadow.simulation_config,
        'simulation_timestamp': sim_ts,
        'uids': all_uids,
        'deregistered_uids': shadow.deregistered_uids,
        'device': 'cpu',
        'gentrx_scores': dict(gentrx_scores or {}),
        'gentrx_ema': _ema,
        # Main's get_rewards ships this key from its own accumulators; the replica omitted it, which
        # (with the config duck also lacking scoring.debeta) silently pinned cutover scoring to the
        # legacy path. The shadow owns the same fill-stream accumulators via the trade.py update path.
        'debeta_scores': compute_debeta_scores(shadow),
        # Read AFTER the line above, which stashes them on the shadow (dict literals evaluate in source
        # order). Main adopts this child's kappa_values for publishing in cutover mode, and the per-uid
        # publisher reads the decomposition from these keys: without them every rank, raw leg, CP
        # factor, w_make and floor is None on the wire and num_scored_books reads 0 for every miner.
        'debeta_detail': getattr(shadow, 'debeta_detail', {}) or {},
        'debeta_floor': getattr(shadow, 'debeta_floor', None),
        'debeta_w_make': getattr(shadow, 'debeta_w_make', None),
    }
    trading_scores, gentrx_scores_out = score_uids(validator_data)
    # Track-record EMA: same pre-round state main ships (parity contract with
    # reward.get_rewards); the child stays stateless — the state round-trips.
    _tema = dict(trading_ema or {})
    _tema_n = dict(trading_ema_n or {})
    _tema_ts = trading_ema_ts
    _hl = (shadow.scoring_config.get('scoring', {}) or {}).get('score_ema_halflife', 0)
    _pema = {k: dict(v or {}) for k, v in (debeta_pool_ema or {}).items()}
    _n_snap, _last_snap = dict(_tema_n), _tema_ts
    if _hl and _hl > 0:
        # Parity with main: fresh miners still in min_lookback (no valid Kappa) keep k=0.
        _scorable = {uid for uid in all_uids if (shadow.kappa_values.get(uid) or {}).get('scorable')}
        trading_scores, _tema_ts = apply_track_record_ema(
            trading_scores, all_uids, shadow.deregistered_uids,
            sim_ts, _hl, _tema, _tema_n, _tema_ts, _scorable)
    # Identical allocation pipeline to main's get_rewards: the proportional making pool when the
    # dial is on (same helpers, same auxiliary-EMA schedule), otherwise soft floor THEN Pareto.
    # (The floor was missing here — a pre-existing divergence whenever
    # rewarding.floor.enabled is on; a no-op when it is off.)
    _dcfg = ((shadow.scoring_config.get('scoring', {}) or {}).get('debeta') or {})
    _pool_mode = str(debeta_dial(_dcfg, 'making_pool'))
    _pool = max(0.0, min(1.0, float(debeta_dial(_dcfg, 'weight')) * float(debeta_dial(_dcfg, 'w_make'))))
    # computed, smoothed and published under BOTH settings, exactly as main does, so the state main
    # adopts in cutover mode stays warm and the gauges exist whichever way the dial is set
    _ladder, _term, _share = making_pool_inputs(
        getattr(shadow, 'debeta_detail', {}) or {}, all_uids, trading_scores,
        float(debeta_dial(_dcfg, 'weight')), float(debeta_dial(_dcfg, 'w_make')))
    # as in main: under a per-class dial the class-mixed making vector is the one smoothed and paid
    _class_shares = getattr(shadow, '_debeta_class_shares', None)
    if _class_shares:
        _share = {uid: float(_class_shares[0].get(uid, 0.0)) for uid in all_uids}
    if _hl and _hl > 0 and _pool > 0.0:
        for _k, _vec in (("term", _term), ("share", _share)):
            _st = dict(_pema.get(_k) or {})
            _sm, _ = apply_track_record_ema(
                _vec, all_uids, shadow.deregistered_uids,
                sim_ts, _hl, _st, dict(_n_snap), _last_snap, _scorable)
            _pema[_k] = _st
            _vec.update(_sm)
        _ladder = {uid: max(0.0, float(trading_scores[uid]) - float(_term[uid])) for uid in all_uids}
    _share_tot = sum(_share.values())
    for uid in all_uids:
        _kv = shadow.kappa_values.get(uid)
        if _kv is not None:
            _kv['making_share'] = (float(_share[uid]) / _share_tot) if _share_tot > 0 else 0.0
            _kv['ladder_input'] = float(_ladder[uid])
    _skill_sm = None
    if _hl and _hl > 0 and _pool > 0.0 and _pool_mode == "proportional_both":
        _skill_sm = smoothed_skill_share(_dcfg, getattr(shadow, 'debeta_detail', {}) or {}, all_uids, _class_shares,
                                         _pema, shadow.deregistered_uids, sim_ts, _hl, _n_snap, _last_snap, _scorable,
                                         skill_min_books=skill_bar(shadow))
    # the skill share the pool pays, noted per uid beside the making share for main's report (0.6.8)
    _skill_paid = paid_skill_share(_pool_mode, _pool, getattr(shadow, 'debeta_detail', {}) or {}, all_uids,
                                   skill_bar(shadow), _class_shares, _skill_sm)
    note_skill_share(shadow.kappa_values, _skill_paid, all_uids)
    distributed = pool_pay_vector(
        _pool_mode, _pool, getattr(shadow, 'debeta_detail', {}) or {}, all_uids, _ladder, trading_scores, _share,
        shadow.scoring_config, skill_bar(shadow), class_shares=_class_shares,
        skill_share=_skill_paid)
    return {
        'trading': [float(x) for x in distributed.tolist()],
        'gentrx': [float(gentrx_scores_out[uid]) for uid in all_uids],
        'factors': {
            'kappa_values': shadow.kappa_values,
            'activity_factors': shadow.activity_factors,
            'pnl_factors': shadow.pnl_factors,
        },
        'gentrx_ema': validator_data.get('gentrx_ema', {}),
        'trading_ema': _tema,
        'trading_ema_n': _tema_n,
        'trading_ema_ts': _tema_ts,
        'debeta_pool_ema': _pema,
        # the de-beta map this boundary paid, for main's report (reward.debeta_for_report)
        'debeta_scores': validator_data['debeta_scores'],
        'debeta_class_summary': getattr(shadow, '_debeta_class_summary', None) or {},
        'debeta_class_details': getattr(shadow, '_debeta_class_details', None) or {},
        # a class carrying its standing through the run-boundary handover (0.6.8): w, carried and paid, as gauges
        'debeta_carry': getattr(shadow, '_debeta_carry', None) or {},
        'debeta_alphas_by_book': getattr(shadow, 'debeta_alphas_by_book', None) or {},
    }


def child_save_validator_state(shadow, light: dict, path: str) -> int:
    """Write the validator-state file from the child's replica structures plus
    main's shipped light fields — the exact dict persistence.build_validator_state
    produces, stream-packed at the same depth and atomically replaced, so the
    file is indistinguishable from a main-side save. The ongoing parity digests

    Args:
        shadow: The child's replica structures.
        light: Main-only fields shipped for the save.
        path: Destination state-file path.
    are the proof the heavy subtrees match main's. Returns bytes written."""
    import msgpack
    from taos.im.validator.persistence import (
        _SAVE_STREAM_DEPTH, _stream_pack, build_debeta_state,
        snapshot_inventory_history, snapshot_realized_pnl_history,
        snapshot_volume_sums, snapshot_trade_volumes,
        snapshot_roundtrip_volumes, snapshot_open_positions,
    )
    vols = snapshot_volume_sums(shadow)
    data = {
        "step": light["step"],
        "simulation_timestamp": light["simulation_timestamp"],
        "hotkeys": light["hotkeys"],
        "scores": light["scores"],
        "gentrx_scores": light["gentrx_scores"],
        "activity_factors": shadow.activity_factors,
        "pnl_factors": shadow.pnl_factors,
        "inventory_history": snapshot_inventory_history(shadow),
        "kappa_values": shadow.kappa_values,
        # the run change on the new clock (0.6.8, the seam split); the child sets it on its own sim_start frame
        "debeta_seam_ts": getattr(shadow, 'debeta_seam_ts', None),
        "realized_pnl_history": snapshot_realized_pnl_history(shadow),
        "open_positions": snapshot_open_positions(shadow),
        "unnormalized_scores": light["unnormalized_scores"],
        "deregistered_uids": light["deregistered_uids"],
        "trading_score_ema": light.get("trading_score_ema", {}),
        "trading_score_ema_ts": light.get("trading_score_ema_ts"),
        "trading_score_ema_n": light.get("trading_score_ema_n", {}),
        # the proportional making pool's smoothed term and share, as main's save writes them
        "debeta_pool_ema": light.get("debeta_pool_ema", {}),
        "trade_volumes": snapshot_trade_volumes(shadow),
        "roundtrip_volumes": snapshot_roundtrip_volumes(shadow),
        "volume_sums": vols["volume_sums"],
        "maker_volume_sums": vols["maker_volume_sums"],
        "taker_volume_sums": vols["taker_volume_sums"],
        "self_volume_sums": vols["self_volume_sums"],
        "roundtrip_volume_sums": vols["roundtrip_volume_sums"],
        # Same block, same function as main's build_validator_state: this file is what a restart loads,
        # and without it the de-beta windows restarted from zero on every restart with the shadow on.
        **build_debeta_state(shadow),
        "miner_stats": light["miner_stats"],
        "miner_presence": light.get("miner_presence", {}),
        "layout": light.get("layout"),
    }
    packer = msgpack.Packer(use_bin_type=True)
    tmp = f"{path}.tmp.shadow"
    try:
        with open(tmp, "wb", buffering=1024 * 1024) as f:
            total = _stream_pack(packer, f.write, data, _SAVE_STREAM_DEPTH)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return total


# Holds the forked writer for this many seconds before it writes, so a test can see the service go on scoring while a
# save is written. Unset in production.
_SAVE_TEST_DELAY_S = float(os.environ.get("SHADOW_SAVE_TEST_DELAY_S") or 0)


class ForkedWriter:
    """Writes a save from a forked copy of this process, as a database's background save does: the copy sees the
    replica as it was at the fork (copy-on-write), pickles and writes it, reports through a pipe and exits, while
    this process goes on with its frame loop. Memory grows only by the pages this process touches during the write.
    One write at a time; poll() at the loop's bottom collects it. start() declines where fork is not available, and
    the caller then writes in its loop."""

    def __init__(self):
        self._pid = None
        self._fd = None
        self._t0 = None
        self.tag = None

    @property
    def busy(self) -> bool:
        return self._pid is not None

    def start(self, tag, write) -> bool:
        """Fork a copy that runs write() (returning the bytes written) and exits. False when a write is already
        running or fork is not available."""
        if self._pid is not None or not hasattr(os, "fork"):
            return False
        r, w = os.pipe()
        try:
            pid = os.fork()
        except OSError:
            os.close(r)
            os.close(w)
            return False
        if pid == 0:
            # the copy: no logging and no frames, only the write and one line to the pipe, then out without
            # running this process's exit handlers
            code = 0
            try:
                os.close(r)
                if _SAVE_TEST_DELAY_S:
                    time.sleep(_SAVE_TEST_DELAY_S)
                msg = f"ok {int(write())}"
            except BaseException as e:
                msg = f"err {type(e).__name__}: {e}"
                code = 1
            try:
                os.write(w, msg.encode(errors="replace")[:60000])
            finally:
                os._exit(code)
        os.close(w)
        self._pid, self._fd, self._t0, self.tag = pid, r, time.monotonic(), tag
        return True

    def poll(self, block: bool = False):
        """None while the copy runs; once it has exited, (tag, ok, bytes or the failure, seconds)."""
        if self._pid is None:
            return None
        pid, status = os.waitpid(self._pid, 0 if block else os.WNOHANG)
        if pid == 0:
            return None
        chunks = []
        while True:
            chunk = os.read(self._fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        os.close(self._fd)
        tag, secs = self.tag, time.monotonic() - self._t0
        self._pid = self._fd = self._t0 = self.tag = None
        text = b"".join(chunks).decode(errors="replace")
        if text.startswith("ok "):
            return tag, True, int(text[3:]), secs
        return tag, False, text[4:] if text.startswith("err ") else f"the writer exited ({status}) with no result", secs


def _send_frame(sock, obj) -> None:
    data = pickle.dumps(obj, protocol=5)
    sock.sendall(struct.pack("Q", len(data)) + data)


def _recv_exact(sock, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("shadow socket closed")
        buf += chunk
    return buf


def _recv_frame(sock):
    (size,) = struct.unpack("Q", _recv_exact(sock, 8))
    return pickle.loads(_recv_exact(sock, size))


def apply_state_bytes(shadow: ShadowState, raw: bytes) -> int:
    """Parse the raw msgpack state exactly as the engine does and apply the same
    accounting. Returns the state timestamp."""
    import msgpack
    from taos.im.protocol import MarketSimulationStateUpdate
    from taos.im.validator.kept_accounts import fill_accounts
    from taos.im.validator.multiasset_state import flatten_multiasset_state
    from taos.im.validator.trade import update_trade_volumes

    d = msgpack.unpackb(raw, raw=False, use_list=True, strict_map_key=False)
    # Main flattens a multi-asset request (backgrounds -> instances -> books) in the engine's receive path
    # before it accounts for the round; the replica replays the bytes from before that step, so it must
    # flatten too or it sees no books at all under the multi-asset layout.
    d, _ = flatten_multiasset_state(d)
    if d.get("dirtyAccountsOnly"):
        missing = fill_accounts(shadow.__dict__.setdefault("kept_accounts", {}), d.get("accounts") or {},
                                d.get("books"), d.get("bookFees"))
        if missing:
            # Main skips such a state and never tees it, so this is a child whose INIT carried no accounts.
            print(f"[SHADOW] {missing} account entries left out with no full copy", flush=True)
    state = MarketSimulationStateUpdate.parse_dict(d)
    shadow.step += 1
    update_trade_volumes(shadow, state)
    # Derive resets from the state itself (same data main scans) and apply at
    # the same position — immediately after this round's update.
    validator_uid = getattr(shadow, 'validator_uid', None)
    if validator_uid is not None:
        from taos.im.validator.trade import collect_reset_uids, reset_agent_histories
        pending, _failed = collect_reset_uids(state, validator_uid)
        if pending:
            book_ids = list(shadow.simulation_config.get('book_ids') or range(shadow.simulation_config['book_count']))
            for uid in sorted(pending):
                reset_agent_histories(shadow, uid, book_ids)
            print(f"[SHADOW] resets applied (derived): {sorted(pending)}", flush=True)
    return state.timestamp


def _ignore_interrupt() -> None:
    """The scoring service ignores SIGINT. pm2 stops a validator with SIGINT to its whole process tree; a service that
    took it died while a reward waited for its score under the reward lock, and the stop save behind that lock ran out
    of time. The validator stops this service itself, after the stop save, and the socket's EOF ends it if the
    validator dies."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _shadow_child_main(sock, cores, parity_ns):
    """Child process: INIT -> apply teed rounds -> parity digests back.

    Shadow-reward protocol: after applying an interval-boundary round X (where
    main also scores), the child PAUSES applies — side-buffering later state
    frames — until main's ("score_at", (X, sim_ts_used, deregs)) frame arrives
    (sent after main's reward completes, carrying the exact live inputs main
    used). It then scores on histories that are exactly post-X, ships the
    trading scores back, and drains the side buffer. A missing score_at (main
    skipped/errored its reward) times out and applies continue.
    """
    _ignore_interrupt()
    import queue as _queue

    try:
        if cores:
            try:
                os.sched_setaffinity(0, set(cores))
            except OSError:
                pass
        print(f"[SHADOW] child up (pid {os.getpid()}, cores {cores or 'unpinned'})", flush=True)

        frames = _queue.Queue()

        def _drain_socket():
            try:
                while True:
                    frames.put(_recv_frame(sock))
            except (EOFError, OSError):
                frames.put(("stop", None))

        threading.Thread(target=_drain_socket, daemon=True, name="shadow-sock-drain").start()

        shadow = None
        base_ts = None
        init_parts = {}
        buffered = []       # pre-INIT state frames
        side_buffer = []    # states arriving while awaiting a score_at

        def _side_push(ts, raw):
            """Queue a frame that arrived while a score was awaited, BOUNDED.

            This queue had no cap while its sibling `buffered` has had one all along, and both hold
            the same thing: whole rounds of raw state, megabytes each. A scoring round that stalls
            therefore accumulated them until the box noticed -- which is the validator-restart memory
            spike long blamed on the metagraph sync worker, a child that ships a 0.16MB pickle and
            peaks around 125MB.

            A DROP IS NOT FREE, and it is not the same as the pre-INIT queue's drop. State frames are
            applied CUMULATIVELY -- apply_state_bytes advances shadow.step and accumulates trade
            volumes -- so a dropped frame leaves this shadow permanently short of a round and it
            diverges from main from that point on. `buffered` can drop safely because those frames
            precede INIT and the INIT snapshot supersedes them; these do not.

            The divergence is caught rather than hidden: the parent's parity check sees the mismatch
            and calls request_reinit(), and the shadow rebuilds from a fresh INIT. That is the
            system's own self-heal path, and it is why this cap can be a drop at all. It is expensive,
            and enough repeats trip the reinit storm breaker, which suspends the shadow until the
            validator restarts -- so the cap is set high enough to fire only in genuine pathology, not
            in the ordinary course of a slow round.
            """
            side_buffer.append((ts, raw))
            if len(side_buffer) > SHADOW_SIDE_BUFFER_MAX:
                print(
                    f"[SHADOW] score overdue — dropping oldest of {len(side_buffer)} side-buffered "
                    f"round(s); this shadow will diverge and re-INIT. Main scoring is unaffected.",
                    flush=True,
                )
                side_buffer.pop(0)
        awaiting_score_at = None
        pending_score_inputs = {}   # eager inputs by boundary ts
        applied = 0
        last_applied_ts = 0
        # A state that steps back (at or below the INIT base, or behind the last applied state) is held until the
        # next frame says what main did with it. The listener tees a state before main's tick handling sees it, so
        # when that state is what makes main open a new run, its sim_start reaches the child AFTER it, while main
        # shifts first and applies it second.
        held = None
        pending_save = None         # (expect_ts, path, light, mono_deadline)
        kept_legs = None            # the legs of a replica that alone runs them, across a re-INIT (0.6.8 D3)
        kept_meta = None            # (lookback, effective_max_uids) of the replica that set them aside
        # the save is written by a forked copy, so the loop goes on applying and scoring while it writes
        writer = ForkedWriter()

        def _reap_writer(block=False):
            done = writer.poll(block)
            if done is None:
                return
            ts, ok, value, secs = done
            try:
                if ok:
                    _send_frame(sock, ("save_done", (ts, value, secs)))
                    print(f"[SHADOW] validator state saved ({value/1e6:.1f}MB, {secs:.2f}s, by a forked writer)",
                          flush=True)
                else:
                    _send_frame(sock, ("save_err", (ts, value)))
            except Exception:
                pass

        def _maybe_save():
            # Fire the pending save once the replica has caught up to its
            # snapshot point (states arrive FIFO, so >= means "at or one past").
            nonlocal pending_save
            if pending_save is None or shadow is None:
                return
            expect_ts, path, light, deadline = pending_save
            if last_applied_ts >= expect_ts and writer.busy and time.monotonic() <= deadline:
                # the previous save is still being written: this one waits for it, within its own deadline
                return
            if last_applied_ts >= expect_ts and not writer.busy:
                pending_save = None
                if last_applied_ts > expect_ts:
                    print(f"[SHADOW] save snapshot at ts={last_applied_ts} > requested {expect_ts}", flush=True)
                if writer.start(expect_ts, lambda: child_save_validator_state(shadow, light, path)):
                    return
                # no fork here: written in the loop, as before
                t0 = time.time()
                try:
                    nbytes = child_save_validator_state(shadow, light, path)
                    _send_frame(sock, ("save_done", (expect_ts, nbytes, time.time() - t0)))
                    print(f"[SHADOW] validator state saved ({nbytes/1e6:.1f}MB, {time.time()-t0:.2f}s)", flush=True)
                except Exception as e:
                    try:
                        _send_frame(sock, ("save_err", (expect_ts, f"{type(e).__name__}: {e}")))
                    except Exception:
                        pass
            elif time.monotonic() > deadline:
                pending_save = None
                why = ("the previous save was still being written" if writer.busy
                       else f"snapshot point never reached (applied={last_applied_ts})")
                try:
                    _send_frame(sock, ("save_err", (expect_ts, why)))
                except Exception:
                    pass

        def _score_and_send(s_ts, sim_ts, deregs, gtx_scores, gtx_ema,
                            t_ema=None, t_ema_n=None, t_ema_ts=None, absent=None, presence=None,
                            pool_ema=None):
            t0 = time.time()
            try:
                result = shadow_score(shadow, sim_ts, deregs, gtx_scores, gtx_ema,
                                      t_ema, t_ema_n, t_ema_ts, absent=absent, presence=presence,
                                      debeta_pool_ema=pool_ema)
                if getattr(shadow, "legs_here", False) and isinstance(result, dict):
                    result["legs"] = legs_report(shadow)
                if isinstance(result, dict):
                    result["clock"] = service_clock.for_score()
                _send_frame(sock, ("scores", (s_ts, result, time.time() - t0)))
                service_clock.after_send()
            except Exception as e:
                import traceback
                print(f"[SHADOW] scoring failed at ts={s_ts}: {e}\n{traceback.format_exc()}", flush=True)
                try:
                    _send_frame(sock, ("scores_err", (s_ts, f"{type(e).__name__}: {e}")))
                except Exception:
                    pass

        def _read_clock():
            from taos.im.validator.trade import stamps_ahead_of_clock
            try:
                return stamps_ahead_of_clock(shadow)
            except Exception as e:
                print(f"[SHADOW] clock reading failed: {type(e).__name__}: {e}", flush=True)
                return None

        service_clock = ServiceClock(_read_clock)

        def _apply_one(ts, raw):
            nonlocal applied, awaiting_score_at, last_applied_ts
            t0 = time.time()
            apply_state_bytes(shadow, raw)
            note_accounting(shadow)
            applied += 1
            last_applied_ts = ts
            if ts % parity_ns == 0:
                _send_frame(sock, ("parity", (ts, compute_parity_components(shadow), parity_vectors(shadow), applied, time.time() - t0)))
            if shadow.scoring_interval and ts % shadow.scoring_interval == 0:
                eager = pending_score_inputs.pop(ts, None)
                if eager is not None:
                    # eager path: inputs arrived at tee time — compute NOW
                    # (during main's lock-queue delay) with no boundary pause.
                    _score_and_send(ts, *eager)
                else:
                    awaiting_score_at = (ts, time.monotonic())

        def _resolve_held(shifted):
            """Settle the held state: after a shift it is the new run's first state and is applied; with no
            shift it is handled as it always was, dropped at or below the INIT base, applied above it."""
            nonlocal held
            if held is None:
                return
            h_ts, h_raw, below_base = held
            held = None
            if below_base and not shifted:
                return
            if awaiting_score_at is not None:
                _side_push(h_ts, h_raw)
            else:
                _apply_one(h_ts, h_raw)

        while True:
            try:
                kind, payload = frames.get(timeout=5.0)
            except _queue.Empty:
                _reap_writer()
                _maybe_save()
                if awaiting_score_at and time.monotonic() - awaiting_score_at[1] > 120.0:
                    print(f"[SHADOW] score_at for ts={awaiting_score_at[0]} never arrived — skipping score", flush=True)
                    awaiting_score_at = None
                    pending, side_buffer = side_buffer, []
                    for ts, raw in pending:
                        if awaiting_score_at is None:
                            _apply_one(ts, raw)
                        else:
                            _side_push(ts, raw)
                continue
            if held is not None and kind != "sim_start":
                _resolve_held(False)
            if kind == "stop":
                # a save being written finishes and is reported before the service stops
                _reap_writer(block=True)
                break
            if kind == "init_part":
                name, blob = payload
                init_parts[name] = pickle.loads(blob)
            elif kind == "init_kept":
                init_parts["kept_accounts"] = kept_from_frame(payload)
            elif kind == "init_done":
                base_ts, knobs = payload
                shadow = ShadowState(_rebuild_structs(init_parts), knobs)
                service_clock.reset()
                install_legs(shadow, kept_legs)
                kept_legs = None
                # Child-local loky sizing: score on the child's own cores (or a
                # small unpinned pool when it has no dedicated slice).
                kcfg = shadow.scoring_config['scoring']['kappa']
                kcfg['reward_cores'] = list(cores) if cores else []
                if not cores and kcfg.get('parallel_workers') == -1:
                    # -1 means one loky worker per core; with no dedicated slice
                    # fall back to a small unpinned pool. Explicit 0 (serial)
                    # and positive counts pass through unchanged.
                    kcfg['parallel_workers'] = 2
                init_parts = None
                replayed = 0
                for ts, raw in buffered:
                    if ts > base_ts and awaiting_score_at is None:
                        _apply_one(ts, raw)
                        replayed += 1
                    elif ts > base_ts:
                        _side_push(ts, raw)
                buffered = []
                print(f"[SHADOW] init applied base_ts={base_ts} (replayed {replayed} buffered rounds)", flush=True)
            elif kind == "state":
                ts, raw = payload
                if shadow is None:
                    buffered.append((ts, raw))
                    if len(buffered) > 64:
                        print("[SHADOW] init overdue — dropping oldest buffered round", flush=True)
                        buffered.pop(0)
                    continue
                if ts <= base_ts or ts < last_applied_ts:
                    held = (ts, raw, ts <= base_ts)
                    continue
                if awaiting_score_at is not None:
                    _side_push(ts, raw)
                    continue
                _apply_one(ts, raw)
            elif kind == "sim_start":
                old_ts, new_ts, *_rest = payload
                _book_changes = _rest[0] if _rest else None  # the layout change's per-book map
                if shadow is not None:
                    # States teed before this shift are the old run's, and main applied them before shifting: the
                    # child applies them first too. A boundary awaited among them is void, no score follows a run
                    # change.
                    awaiting_score_at = None
                    pending, side_buffer = side_buffer, []
                    for ts, raw in pending:
                        _apply_one(ts, raw)
                        awaiting_score_at = None
                    from taos.im.validator.trade import shift_simulation_histories
                    # a layout change: the new run's books, classes and names before the shift, as main has them
                    _new_layout = (_book_changes or {}).get("layout") if isinstance(_book_changes, dict) else None
                    if _new_layout:
                        shadow.simulation_config.update(
                            {k: _new_layout[k] for k in ("book_ids", "book_count", "class_of_book", "class_names")
                             if k in _new_layout})
                        shadow._debeta_class_map_cache = None
                    shift_simulation_histories(
                        shadow, old_ts, new_ts,
                        book_count=shadow.simulation_config['book_count'],
                        volume_decimals=shadow.simulation.volumeDecimals,
                        lookback=shadow.config.scoring.kappa.lookback,
                        volume_assessment_period=shadow.config.scoring.activity.trade_volume_assessment_period,
                        miner_wealth=shadow.simulation.miner_wealth,
                        effective_max_uids=shadow.effective_max_uids,
                        book_ids=shadow.simulation_config.get('book_ids'),
                        book_changes=_book_changes,
                    )
                    # The new run restarts near ts=0, so the old-run guard must not drop its frames; the state that
                    # triggered this shift, if main noticed the run change while handling it, follows the shift.
                    base_ts = -1
                    awaiting_score_at = None
                    service_clock.reset()
                    _resolve_held(True)
                    print(f"[SHADOW] sim_start applied ({old_ts} -> {new_ts})", flush=True)
                elif kept_legs and kept_meta is not None:
                    # A layout change's re-INIT drops the state before the run change reaches the service: the legs
                    # held aside take the run change here, or they go back in at the INIT on the previous run's clock
                    # and book ids.
                    from taos.im.validator.trade import shift_kept_legs
                    kept_legs = shift_kept_legs(
                        kept_legs, old_ts, new_ts,
                        lookback=kept_meta[0],
                        effective_max_uids=kept_meta[1],
                        book_changes=_book_changes,
                    )
                    print(f"[SHADOW] sim_start applied to the legs held aside ({old_ts} -> {new_ts})", flush=True)
            elif kind == "resets":
                if shadow is not None:
                    from taos.im.validator.trade import reset_agent_histories
                    book_ids = list(shadow.simulation_config.get('book_ids') or range(shadow.simulation_config['book_count']))
                    for uid in payload:
                        reset_agent_histories(shadow, uid, book_ids)
                    print(f"[SHADOW] resets applied: {payload}", flush=True)
            elif kind == "reinit":
                if shadow is not None and getattr(shadow, "legs_here", False):
                    kept_meta = (shadow.config.scoring.kappa.lookback, shadow.effective_max_uids)
                kept_legs = set_aside_legs(shadow) or kept_legs
                shadow = None
                base_ts = None
                init_parts = {}
                buffered = []
                side_buffer = []
                awaiting_score_at = None
                pending_save = None
                print("[SHADOW] state dropped — awaiting fresh INIT", flush=True)
            elif kind == "legs_pull":
                try:
                    _send_frame(sock, ("legs", legs_frame(shadow)))
                except Exception as e:
                    print(f"[SHADOW] legs pull failed: {e}", flush=True)
                    _send_frame(sock, ("legs", None))
            elif kind == "save":
                expect_ts, path, light = payload
                if shadow is None:
                    try:
                        _send_frame(sock, ("save_err", (expect_ts, "not initialized")))
                    except Exception:
                        pass
                else:
                    pending_save = (expect_ts, path, light, time.monotonic() + 60.0)
            elif kind == "score_inputs":
                s_ts, sim_ts, deregs, gtx_scores, gtx_ema = payload[:5]
                t_ema = payload[5] if len(payload) > 5 else None
                t_ema_n = payload[6] if len(payload) > 6 else None
                t_ema_ts = payload[7] if len(payload) > 7 else None
                absent = payload[8] if len(payload) > 8 else None
                presence = payload[9] if len(payload) > 9 else None
                pool_ema = payload[10] if len(payload) > 10 else None
                if shadow is not None and awaiting_score_at is not None and awaiting_score_at[0] == s_ts:
                    # inputs arrived after the boundary was applied — score now
                    awaiting_score_at = None
                    _score_and_send(s_ts, sim_ts, deregs, gtx_scores, gtx_ema,
                                    t_ema, t_ema_n, t_ema_ts, absent, presence, pool_ema)
                    pending, side_buffer = side_buffer, []
                    for ts, raw in pending:
                        if awaiting_score_at is None:
                            _apply_one(ts, raw)
                        else:
                            _side_push(ts, raw)
                else:
                    pending_score_inputs[s_ts] = (sim_ts, deregs, gtx_scores, gtx_ema,
                                                  t_ema, t_ema_n, t_ema_ts, absent, presence, pool_ema)
                    while len(pending_score_inputs) > 4:
                        pending_score_inputs.pop(next(iter(pending_score_inputs)))
            elif kind == "score_at":
                s_ts, sim_ts, deregs = payload[0], payload[1], payload[2]
                gentrx_scores = payload[3] if len(payload) > 3 else None
                gentrx_ema = payload[4] if len(payload) > 4 else None
                t_ema = payload[5] if len(payload) > 5 else None
                t_ema_n = payload[6] if len(payload) > 6 else None
                t_ema_ts = payload[7] if len(payload) > 7 else None
                absent = payload[8] if len(payload) > 8 else None
                presence = payload[9] if len(payload) > 9 else None
                pool_ema = payload[10] if len(payload) > 10 else None
                if shadow is None or awaiting_score_at is None or awaiting_score_at[0] != s_ts:
                    print(f"[SHADOW] unexpected score_at ts={s_ts} (awaiting={awaiting_score_at}) — ignored", flush=True)
                    if shadow is not None:
                        _send_frame(sock, ("scores_err", (s_ts, "not at boundary")))
                else:
                    awaiting_score_at = None
                    _score_and_send(s_ts, sim_ts, deregs, gentrx_scores, gentrx_ema,
                                    t_ema, t_ema_n, t_ema_ts, absent, presence, pool_ema)
                    pending, side_buffer = side_buffer, []
                    for ts, raw in pending:
                        if awaiting_score_at is None:
                            _apply_one(ts, raw)
                        else:
                            _side_push(ts, raw)
            _reap_writer()
            _maybe_save()
    except (EOFError, OSError):
        pass
    except Exception as e:
        import traceback
        print(f"[SHADOW] child fatal: {e}\n{traceback.format_exc()}", flush=True)
    finally:
        try:
            sock.close()
        except Exception:
            pass


class _ReinitStorm:
    """Sliding-window counter behind the storm breaker: `hit(now)` records a re-INIT and answers whether
    `n` of them now sit inside `window` seconds. n <= 0 disables."""

    def __init__(self, n: int, window: float):
        self.n = int(n)
        self.window = float(window)
        self._times = deque()

    @property
    def count(self) -> int:
        return len(self._times)

    def hit(self, now: float) -> bool:
        if self.n <= 0:
            return False
        self._times.append(now)
        while self._times and now - self._times[0] > self.window:
            self._times.popleft()
        return len(self._times) >= self.n


class ScoringShadow:
    """Owner-side handle: tee stream, one-time INIT, parity ring + comparison."""

    def __init__(self, cores=None, parity_ns=SHADOW_PARITY_NS, child_fn=_shadow_child_main):
        self.parity_ns = parity_ns
        self._cores = list(cores) if cores else []
        self._child_fn = child_fn
        self._ctx = multiprocessing.get_context("spawn")
        self._sock = None
        self._proc = None
        self._reader = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scoring_shadow")
        self._pending = 0
        self._pending_lock = threading.Lock()
        # Orders a state's submission against the reinit frame's, so the re-INIT floor is exactly the last state
        # the dropped replica received (tee runs on the listener thread, request_reinit on main's or the reader's).
        self._submit_lock = threading.Lock()
        self._init_floor_ts = 0
        self._init_waits_n = 0
        # The child's lag: the states teed beyond the newest one it has reported applying.
        self._teed_recent = deque(maxlen=64)
        self.child_lag = 0
        self._dropped = 0
        self.initialized = False
        # Two-sided rings: the child usually computes AHEAD of main (it applies
        # a round the moment it is teed, while main's _reward runs seconds later
        # behind _reward_lock) — so whichever side arrives first stashes its
        # value and the second side completes the comparison.
        self._ring = {}
        self._score_ring = {}
        self._pending_child_parity = {}
        self._pending_child_scores = {}
        self._score_futures = {}
        # Eager scoring (cutover): inputs shipped at boundary-tee time so the
        # child computes DURING main's lock-queue delay; results arriving before
        # main asks are stashed here and returned instantly by request_scores.
        self._eager_inputs = {}
        self._score_results = {}
        # Set by the validator's cleanup when it stops: an exited service is then not started again.
        self.closing = False
        # Save offload (Stage B v2): the child writes the validator-state file
        # from its replica; main only ships the light main-only fields.
        self._save_futures = {}
        self._legs_futures = deque()
        self._last_teed_ts = 0
        self.matches = 0
        self.mismatches = 0
        self.score_matches = 0
        self.score_mismatches = 0
        self._consecutive_mismatches = 0
        self.reinits = 0
        # Set by the storm breaker: every main-facing method is then inert (no tee, no INIT, no scores,
        # no save offload) and main scores and saves in-process until the validator restarts.
        self.cutover_suspended = False
        self._storm = _ReinitStorm(SHADOW_REINIT_STORM_N, SHADOW_REINIT_STORM_S)
        self._last_drop_log = 0.0

    def start(self) -> None:
        """Start the shadow process and its feed."""
        import socket as _socket
        self._init_floor_ts = 0
        self._init_waits_n = 0
        self._sock, child_sock = _socket.socketpair()
        # daemon=False: the child spawns loky workers for shadow scoring, which
        # daemonic processes cannot. Orphan safety comes from the socket: when
        # the parent dies the child's recv EOFs and its loop exits cleanly.
        self._proc = self._ctx.Process(
            target=self._child_fn,
            args=(child_sock, self._cores, self.parity_ns),
            daemon=False,
            name="scoring-shadow",
        )
        self._proc.start()
        child_sock.close()
        self._reader = threading.Thread(target=self._read_loop, daemon=True, name="shadow-parity-reader")
        self._reader.start()

    def is_alive(self) -> bool:
        """Whether the shadow process is currently running."""
        return self._proc is not None and self._proc.is_alive()

    # ── main -> child ────────────────────────────────────────────────────────

    def tee(self, raw: bytes, timestamp: int) -> None:
        """Fire-and-forget send of one round's raw state bytes (FIFO executor).
        Bounded: if the child stalls, frames are dropped (shadow-only — never

        Args:
            raw: One round's raw state bytes.
            timestamp: The round timestamp.
        block or bloat the main process for the shadow's sake)."""
        if self.cutover_suspended or not self.is_alive():
            return
        with self._pending_lock:
            if self._pending >= 8:
                self._dropped += 1
                dropped = self._dropped
                now = time.time()
                log_it = now - self._last_drop_log >= 30.0
                if log_it:
                    self._last_drop_log = now
            else:
                self._pending += 1
                dropped = 0
                log_it = False
        if dropped:
            # A dropped round is a guaranteed parity MISMATCH and re-INIT downstream, and a diverging child
            # never prints the dropped= counter of a MATCH line, so the drop is logged here.
            if log_it:
                import bittensor as bt
                bt.logging.warning(
                    f"[SHADOW] tee dropped frame ts={timestamp}: the child is not draining "
                    f"({self._pending} sends pending, {dropped} dropped so far). Its replica now lacks "
                    f"this round; expect a parity MISMATCH and a re-INIT."
                )
            return

        def _send():
            try:
                _send_frame(self._sock, ("state", (timestamp, raw)))
            except Exception:
                pass
            finally:
                with self._pending_lock:
                    self._pending -= 1

        with self._submit_lock:
            self._executor.submit(_send)
            self._last_teed_ts = timestamp
            self._teed_recent.append(timestamp)

    def emit_sim_start(self, old_ts: int, new_ts: int, book_changes=None) -> None:
        """Simulation restart: the child must run the same history shift.

        Args:
            old_ts: The previous simulation's time base.
            new_ts: The new simulation's time base.
        FIFO-ordered with the state tee (old-sim frames before, new-sim after)."""
        # the new run's clock starts below any floor set, and any state teed, on the old one
        self._init_floor_ts = 0
        with self._submit_lock:
            self._teed_recent.clear()
        if not self.is_alive():
            return

        def _send():
            try:
                _send_frame(self._sock, ("sim_start", (old_ts, new_ts, book_changes)))
            except Exception:
                pass

        self._executor.submit(_send)

    def emit_resets(self, uids: list) -> None:
        """Deregistration resets: the child zeroes the same UIDs' histories."""
        if not self.is_alive():
            return

        def _send():
            try:
                _send_frame(self._sock, ("resets", list(uids)))
            except Exception:
                pass

        self._executor.submit(_send)

    def tee_score_inputs(self, timestamp: int, sim_ts: int, deregs: list,
                         gentrx_scores=None, gentrx_ema=None,
                         trading_ema=None, trading_ema_n=None, trading_ema_ts=None, absent=None,
                         presence=None, debeta_pool_ema=None) -> None:
        """Eager scoring: ship the boundary round's scoring inputs at TEE time,
        so the child computes during the seconds main's _reward spends queued
        behind _reward_lock — request_scores then collects a (usually) finished
        result instead of holding the lock through the full compute. The same

        Args:
            timestamp: Tee timestamp.
            sim_ts: Simulation timestamp of the boundary.
            deregs: Uids deregistered this round.
            gentrx_scores: Live GenTRX scores.
            gentrx_ema: Carried GenTRX EMA.
            trading_ema: Carried trading EMA.
            trading_ema_n: Carried per-uid EMA counts.
            trading_ema_ts: Carried per-uid EMA timestamps.
            debeta_pool_ema: Carried smoothed making term and share, under the proportional making pool.
        inputs are recorded for the verify pin (eager_inputs_for)."""
        if not self.is_alive() or not self.initialized:
            return
        pin = {
            'simulation_timestamp': sim_ts,
            'deregistered_uids': list(deregs),
            'gentrx_scores': dict(gentrx_scores or {}),
            'gentrx_ema': dict(gentrx_ema or {}),
            'trading_ema': dict(trading_ema or {}),
            'trading_ema_n': dict(trading_ema_n or {}),
            'trading_ema_ts': trading_ema_ts,
            'absent': (sorted(int(u) for u in absent) if absent is not None else None),
            'presence': ({int(u): float(v) for u, v in presence.items()} if presence is not None else None),
            'debeta_pool_ema': {str(k): dict(v or {}) for k, v in (debeta_pool_ema or {}).items()},
        }
        self._stash(self._eager_inputs, timestamp, pin, 4)

        def _send():
            try:
                _send_frame(self._sock, (
                    "score_inputs",
                    (timestamp, sim_ts, pin['deregistered_uids'],
                     pin['gentrx_scores'], pin['gentrx_ema'],
                     pin['trading_ema'], pin['trading_ema_n'], pin['trading_ema_ts'], pin['absent'],
                     pin['presence'], pin['debeta_pool_ema']),
                ))
            except Exception:
                pass

        self._executor.submit(_send)

    def eager_inputs_for(self, timestamp: int):
        """The exact inputs shipped for this boundary (verify must pin to these),
        or None if the boundary wasn't eagerly dispatched."""
        return self._eager_inputs.get(timestamp)

    def request_scores(self, timestamp: int, sim_ts: int, deregs: list,
                       gentrx_scores=None, gentrx_ema=None, timeout: float = 45.0,
                       eager: bool = False,
                       trading_ema=None, trading_ema_n=None, trading_ema_ts=None,
                       absent=None, presence=None, debeta_pool_ema=None):
        """Cutover mode: collect this boundary's full scoring result, blocking
        until it arrives (call via run_in_executor — the wait is GIL-free).
        eager=True means the inputs were already shipped at tee time (the child
        is computing or done — do not send a score_at); otherwise the score_at
        pull path runs. Returns the result dict {'trading','gentrx',
        'factors','gentrx_ema'} or None on ANY failure — the caller falls back
        to the in-process get_rewards and a dead child is respawned.

        Args:
            timestamp: The boundary timestamp.
            sim_ts: Simulation timestamp of the boundary.
            deregs: Uids deregistered this round.
            gentrx_scores: Live GenTRX scores.
            gentrx_ema: Carried GenTRX EMA.
            timeout: Wait bound in seconds.
            eager: Inputs were already shipped at tee time.
            trading_ema: Carried trading EMA.
            trading_ema_n: Carried per-uid EMA counts.
            trading_ema_ts: Carried per-uid EMA timestamps.
            debeta_pool_ema: Carried smoothed making term and share, under the proportional making pool.

        Returns:
            The child's full scoring result.
        """
        import concurrent.futures
        if self.cutover_suspended:
            return None
        ready = self._score_results.pop(timestamp, None)
        if ready is not None:
            return ready
        if not self.is_alive():
            if getattr(self, "closing", False):
                return None
            try:
                self.start()
                self.initialized = False  # fresh child needs a new INIT
            except Exception:
                pass
            return None
        if not self.initialized:
            return None
        fut = concurrent.futures.Future()
        self._score_futures[timestamp] = fut

        if not eager:
            def _send():
                try:
                    _send_frame(self._sock, (
                        "score_at",
                        (timestamp, sim_ts, list(deregs),
                         dict(gentrx_scores or {}), dict(gentrx_ema or {}),
                         dict(trading_ema or {}), dict(trading_ema_n or {}), trading_ema_ts,
                         (sorted(int(u) for u in absent) if absent is not None else None),
                         ({int(u): float(v) for u, v in presence.items()} if presence is not None else None),
                         {str(k): dict(v or {}) for k, v in (debeta_pool_ema or {}).items()}),
                    ))
                except Exception:
                    pass

            self._executor.submit(_send)
        # Waited in slices: a service that has exited never answers, and the wait holds the reward lock.
        deadline = time.monotonic() + float(timeout)
        try:
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                try:
                    return fut.result(timeout=min(0.25, left))
                except concurrent.futures.TimeoutError:
                    if not self.is_alive():
                        return None
        except Exception:
            return None
        finally:
            self._score_futures.pop(timestamp, None)

    def request_save(self, path: str, light: dict):
        """Save offload: ask the child to write the validator-state file from
        its replica once it has applied the last teed round. `light` carries
        the main-only fields (step/scores/hotkeys/miner_stats/...). Returns
        (expect_ts, Future) — the future resolves to (bytes, child_io_secs) on
        success or None on child failure — or None when the offload is

        Args:
            path: Destination state-file path.
            light: Main-only fields (step/scores/hotkeys/miner_stats/...).

        Returns:
            tuple: ``(expect_ts, Future)``; the future resolves to ``(bytes, child_io_secs)``.
        unavailable (caller falls back to the in-process save path)."""
        if not self.is_alive() or not self.initialized or not self._last_teed_ts:
            return None
        import concurrent.futures
        expect_ts = self._last_teed_ts
        fut = concurrent.futures.Future()
        self._save_futures[expect_ts] = fut

        def _send():
            try:
                _send_frame(self._sock, ("save", (expect_ts, path, light)))
            except Exception:
                pass

        self._executor.submit(_send)
        return expect_ts, fut

    def request_legs(self, timeout: float = 60.0):
        """The per-entry legs' structures, plain, from a service that alone runs them (0.6.8 D3), for a save main
        writes itself; None when the service is not alive or not initialized, or does not answer in time."""
        if not self.is_alive() or not self.initialized:
            return None
        import concurrent.futures
        fut = concurrent.futures.Future()
        self._legs_futures.append(fut)

        def _send():
            try:
                _send_frame(self._sock, ("legs_pull", None))
            except Exception:
                if not fut.done():
                    fut.set_result(None)

        self._executor.submit(_send)
        try:
            return fut.result(timeout=timeout)
        except Exception:
            return None

    def request_reinit(self, storm: bool = True) -> None:
        """Self-heal: drop the child's state and re-run INIT on the next round
        (triggered automatically after consecutive parity mismatches). Counted
        by the storm breaker: SHADOW_REINIT_STORM_N of these inside
        SHADOW_REINIT_STORM_S seconds suspend the service instead.

        storm=False is main replacing its own state (a resume reloaded from a checkpoint snapshot): counted as a
        re-INIT when there was a replica to drop, which tells it apart from a restart, but not a parity
        failure for the breaker. The frame is sent either way, so the child also drops the rounds it buffered for a
        pending INIT. The boundaries already shipped eagerly to the dropped replica are forgotten, since the new one
        never scores them."""
        import bittensor as bt
        if self.cutover_suspended:
            return

        def _send():
            try:
                _send_frame(self._sock, ("reinit", None))
            except Exception:
                pass

        suspend_reason = None
        with self._submit_lock:
            # counted against the replica it drops, read under the lock that drops it
            if storm or self.initialized:
                self.reinits += 1
            if storm and self._storm.hit(time.monotonic()):
                suspend_reason = f"{self._storm.count} re-INITs within {self._storm.window:.0f}s"
            else:
                bt.logging.warning(
                    f"[SHADOW] requesting re-INIT ({'parity self-heal' if storm else 'main restored its state'}, "
                    f"#{self.reinits})")
                # the floor is in place before main can see the shadow uninitialized and attempt the INIT
                self._init_floor_ts = self._last_teed_ts
                self._init_waits_n = 0
                self.initialized = False
                self._ring.clear()
                self._score_ring.clear()
                self._pending_child_parity.clear()
                self._pending_child_scores.clear()
                if not storm:
                    self._eager_inputs.clear()
                self._executor.submit(_send)
        if suspend_reason is not None:
            # outside the lock: suspend resolves the pending score futures, which runs their callbacks here
            self.suspend(suspend_reason)

    def init_waits(self, applied_ts: int) -> bool:
        """Whether the INIT must wait for main to apply more states. The states teed before the reinit frame reach
        the child first and are applied to the replica it drops; one main has not yet applied when the snapshot is
        taken is in neither the snapshot nor the child's pre-INIT buffer, and the fresh replica would lack it. So
        the INIT runs once main has applied the last of them (the floor), or after SHADOW_REINIT_WAIT_MAX waits.

        Args:
            applied_ts: The timestamp of the last state main has applied (the INIT's base_ts).

        Returns:
            bool: True to skip the INIT this round.
        """
        floor = self._init_floor_ts
        if not floor or applied_ts >= floor or self._init_waits_n >= SHADOW_REINIT_WAIT_MAX:
            if floor and applied_ts < floor:
                import bittensor as bt
                bt.logging.warning(
                    f"[SHADOW] re-INIT ran after {self._init_waits_n} waits with main at ts={applied_ts}, short of "
                    f"the last state the dropped replica received (ts={floor}); expect a parity MISMATCH."
                )
            self._init_floor_ts = 0
            self._init_waits_n = 0
            return False
        self._init_waits_n += 1
        if self._init_waits_n == 1:
            import bittensor as bt
            bt.logging.info(
                f"[SHADOW] re-INIT waits for main to apply ts={floor}, the last state the dropped replica received "
                f"(main at ts={applied_ts})"
            )
        return True

    def suspend(self, reason: str) -> None:
        """Storm breaker: the parity self-heal is not converging, so stop paying for it. The child
        drops its state and gets nothing further; every main-facing call becomes a no-op (request_scores
        and request_save answer None, so main's existing in-process fallbacks take over) until the
        validator restarts. Pending score waits are released with None so a boundary mid-wait falls
        back instead of running out its timeout."""
        import bittensor as bt
        if self.cutover_suspended:
            return
        self.cutover_suspended = True
        self.initialized = False
        for ring in (self._ring, self._score_ring, self._pending_child_parity,
                     self._pending_child_scores, self._eager_inputs, self._score_results):
            ring.clear()
        for fut in list(self._score_futures.values()):
            if not fut.done():
                fut.set_result(None)
        self._score_futures.clear()
        bt.logging.error(
            f"[SHADOW] {reason}: the parity self-heal is not converging, so the scoring service is "
            f"suspended and main scores and saves in-process until the validator restarts. Each re-INIT "
            f"was stalling main for the snapshot without ever restoring parity ({self.mismatches} "
            f"mismatches, {self.matches} matches, {self._dropped} tee drops). Look for "
            f"'[SHADOW] tee dropped' lines and for a structure missing from the INIT snapshot."
        )

        def _send():
            try:
                _send_frame(self._sock, ("reinit", None))
            except Exception:
                pass

        self._executor.submit(_send)

    def health(self) -> dict:
        """Counters for the report data and the validator gauges."""
        return {
            "alive": int(self.is_alive()),
            "initialized": int(self.initialized),
            "cutover_suspended": int(self.cutover_suspended),
            "parity_matches": int(self.matches),
            "parity_mismatches": int(self.mismatches),
            "reinits": int(self.reinits),
            "tee_dropped": int(self._dropped),
            "child_lag": int(self.child_lag),
        }

    def _child_applied(self, ts: int) -> None:
        """The child reports it has applied the state at `ts`: its lag is the states teed beyond it."""
        with self._submit_lock:
            self.child_lag = sum(1 for t in self._teed_recent if t > ts)

    def send_init(self, validator):
        """Build + stream the INIT snapshot on the shadow executor, FIFO-ordered with the tee frames. The caller holds
        _reward_lock (structures frozen) only until the returned future's `pickled` resolves: every structure, the
        kept accounts and the knobs are pickled first, then sent by the same executor task. The send waits on the
        child draining its socket and is most of the INIT's time, so it runs after the lock is released, and every
        later state's frames still reach the child after the whole INIT."""
        import concurrent.futures
        pickled = concurrent.futures.Future()
        if self.cutover_suspended or self.init_waits(validator._shadow_applied_ts):
            done = concurrent.futures.Future()
            done.set_result(None)
            pickled.set_result(None)
            done.pickled = pickled
            return done
        self.initialized = True
        base_ts = validator._shadow_applied_ts

        def _do_init():
            t0 = time.time()
            # what the INIT costs per structure (plainify, pickle, send), kept on the handle and logged
            # with the slowest, so a slow INIT names its slowest structures
            timings = {}
            try:
                try:
                    blobs = []
                    for name in _STRUCT_NAMES:
                        t1 = time.time()
                        # one pass: the structure is pickled as its plain copy would be, without making the copy
                        blob = dump_plain(getattr(validator, name, init_default(name)))
                        blobs.append((name, blob))
                        timings[name] = {"plainify_s": 0.0, "pickle_s": time.time() - t1, "send_s": 0.0,
                                         "bytes": len(blob)}
                    kept = kept_frame(validator)
                    from taos.im.validator.reward import build_scoring_config, build_simulation_config_dict
                    knobs = {
                        "_last_prune_timestamp": getattr(validator, "_last_prune_timestamp", None),
                        "_last_accounted_ts": getattr(validator, "_last_accounted_ts", None),
                        "step": validator.step,
                        "effective_max_uids": validator.effective_max_uids,
                        "config": _config_duck(validator.config),
                        "simulation": _simulation_duck(validator.simulation),
                        # Shadow-reward: the exact dicts main's get_rewards consumes
                        # (single source of truth: reward.build_scoring_config).
                        "scoring_config": build_scoring_config(validator),
                        "simulation_config": build_simulation_config_dict(validator),
                        "scoring_interval": validator.config.scoring.interval,
                        "validator_uid": getattr(validator, 'uid', None),
                        "legs_here": bool(getattr(validator, 'legs_elsewhere', False)),
                    }
                    # a copy taken now, so a knob main changes after the lock is released is not what the child gets
                    knobs = pickle.loads(pickle.dumps(knobs, protocol=5))
                finally:
                    pickled.set_result(None)
                t_pickled = time.time()
                while blobs:
                    name, blob = blobs.pop(0)
                    t2 = time.time()
                    _send_frame(self._sock, ("init_part", (name, blob)))
                    timings[name]["send_s"] = time.time() - t2
                    del blob
                if kept is not None:
                    _send_frame(self._sock, ("init_kept", kept))
                _send_frame(self._sock, ("init_done", (base_ts, knobs)))
                self.last_init_timings = timings
                import bittensor as bt
                bt.logging.info(f"[SHADOW] init snapshot sent (base_ts={base_ts}, {time.time()-t0:.2f}s, "
                                f"{t_pickled - t0:.2f}s of it under the reward lock): " + init_timings_line(timings))
            except Exception as e:
                import bittensor as bt
                bt.logging.warning(f"[SHADOW] init failed: {e}")

        fut = self._executor.submit(_do_init)
        fut.pickled = pickled
        return fut

    def _compare_parity(self, ts: int, mine, theirs, applied=None, apply_s=None) -> None:
        import bittensor as bt
        mine_comps, mine_vec = mine if isinstance(mine, tuple) else (mine, None)
        if isinstance(theirs, tuple):
            # (comps, vec) or (comps, vec, applied): the child's applied-round count rides along so a
            # MISMATCH line says how many rounds its replica had absorbed since INIT.
            theirs_comps = theirs[0]
            theirs_vec = theirs[1] if len(theirs) > 1 else None
            if applied is None and len(theirs) > 2:
                applied = theirs[2]
        else:
            theirs_comps, theirs_vec = theirs, None
        mine, theirs = mine_comps, theirs_comps
        if mine == theirs:
            self.matches += 1
            bt.logging.info(
                f"[SHADOW-PARITY] ts={ts} MATCH ({self.matches} ok / {self.mismatches} bad, "
                f"applied={applied}, dropped={self._dropped})"
            )
        else:
            self.mismatches += 1
            self._consecutive_mismatches += 1
            if isinstance(mine, dict) and isinstance(theirs, dict):
                # Name the diverging structures — turns a rare mismatch into a
                # self-diagnosing event instead of an opaque hash difference.
                _diff = sorted(
                    k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k)
                )
                bt.logging.error(
                    f"[SHADOW-PARITY] ts={ts} MISMATCH diverged_structures={_diff} "
                    f"(applied={applied}, dropped={self._dropped}, reinits={self.reinits}) "
                    f"(main={ {k: mine.get(k) for k in _diff} } shadow={ {k: theirs.get(k) for k in _diff} })"
                )
                # The vectors: a dict of named uid vectors; a bare {uid: len} dict is the
                # older n_pnl-only form, read the same way so the two sides can be a version apart.
                def _vectors(v):
                    if isinstance(v, dict) and ("n_pnl" in v or "debeta_mtm" in v):
                        return v
                    return {"n_pnl": v} if isinstance(v, dict) else {}
                _mv, _tv = _vectors(mine_vec), _vectors(theirs_vec)
                if 'n_pnl' in _diff and _mv.get("n_pnl") is not None and _tv.get("n_pnl") is not None:
                    _uid_diff = {
                        u: (_mv["n_pnl"].get(u, 0), _tv["n_pnl"].get(u, 0))
                        for u in set(_mv["n_pnl"]) | set(_tv["n_pnl"])
                        if _mv["n_pnl"].get(u, 0) != _tv["n_pnl"].get(u, 0)
                    }
                    bt.logging.error(
                        f"[SHADOW-PARITY] ts={ts} n_pnl uid-level diff (main,shadow): {_uid_diff}"
                    )
                if 'debeta_mtm' in _diff and _mv.get("debeta_mtm") is not None and _tv.get("debeta_mtm") is not None:
                    _d = uid_level_diff(_mv["debeta_mtm"], _tv["debeta_mtm"])
                    bt.logging.error(
                        f"[SHADOW-PARITY] ts={ts} debeta_mtm uid-level diff, {_d['n_diff']} uid(s) differ; "
                        f"only main {_d['only_main'][:8]}, only shadow {_d['only_shadow'][:8]}; "
                        f"largest (main (books, mtm, inv), shadow (books, mtm, inv)): {_d['uids']}"
                    )
                    _mb, _tb = _mv.get("mtm_books") or {}, _tv.get("mtm_books") or {}
                    if _d["uids"] and _mb and _tb:
                        _top = next(iter(_d["uids"]))
                        _bm, _bt = (_mb.get("books") or {}).get(_top, {}), (_tb.get("books") or {}).get(_top, {})
                        _rows = {bk: {"main": _bm.get(bk), "shadow": _bt.get(bk),
                                      "p_last": ((_mb.get("p_last") or {}).get(bk), (_tb.get("p_last") or {}).get(bk)),
                                      "mark_prev": ((_mb.get("mark_prev") or {}).get(bk), (_tb.get("mark_prev") or {}).get(bk))}
                                 for bk in sorted(set(_bm) | set(_bt))}
                        bt.logging.error(f"[SHADOW-PARITY] ts={ts} debeta_mtm per-book for uid {_top} (mtm, inv) and (p_last main, shadow), (mark_prev main, shadow): {_rows}")
                        _fd = fills_last_diff(_mv.get("fills_last"), _tv.get("fills_last"), _top)
                        bt.logging.error(
                            f"[SHADOW-PARITY] ts={ts} the last state's fills for uid {_top}: "
                            + (f"{len(_fd)} book(s) differ (main (count, signed qty), shadow): {_fd}" if _fd
                               else "equal on every book, so the divergence predates this state")
                        )
            else:
                bt.logging.error(f"[SHADOW-PARITY] ts={ts} MISMATCH main={mine} shadow={theirs}")
            if self._consecutive_mismatches >= 2:
                self._consecutive_mismatches = 0
                self.request_reinit()
            return
        self._consecutive_mismatches = 0

    def _compare_scores(self, ts: int, mine: list, theirs: list) -> None:
        import bittensor as bt
        if len(mine) == len(theirs) and all(a == b for a, b in zip(mine, theirs)):
            self.score_matches += 1
            bt.logging.info(
                f"[SHADOW-SCORES] ts={ts} MATCH ({self.score_matches} ok / "
                f"{self.score_mismatches} bad, n={len(theirs)})"
            )
        else:
            self.score_mismatches += 1
            _diffs = [
                (i, a, b) for i, (a, b) in enumerate(zip(mine, theirs)) if a != b
            ] if len(mine) == len(theirs) else []
            _max = max((abs(a - b) for _, a, b in _diffs), default=float('nan'))
            bt.logging.error(
                f"[SHADOW-SCORES] ts={ts} MISMATCH n_main={len(mine)} n_shadow={len(theirs)} "
                f"diff_uids={len(_diffs)} max_abs_diff={_max:.3e} first={_diffs[:3]}"
            )

    @staticmethod
    def _stash(ring: dict, key, value, cap: int) -> None:
        ring[key] = value
        while len(ring) > cap:
            ring.pop(next(iter(ring)))

    def record_main_digest(self, timestamp: int, digest: str) -> None:
        """Record the main process's scoring digest for parity comparison.

        Args:
            timestamp (int): Step timestamp the digest belongs to.
            digest (str): The main scorer's digest.
        """
        if self.cutover_suspended:
            return
        theirs = self._pending_child_parity.pop(timestamp, None)
        if theirs is not None:
            self._compare_parity(timestamp, digest, theirs)
        else:
            self._stash(self._ring, timestamp, digest, 16)

    def on_main_scored(self, timestamp: int, sim_ts_used: int, deregs_used: list, trading_scores: list,
                       trading_ema=None, trading_ema_n=None, trading_ema_ts=None) -> None:
        """Called after main's get_rewards completes on a scoring round: record
        main's trading scores for comparison and release the child (which is

        Args:
            timestamp: The scoring round timestamp.
            sim_ts_used: Simulation timestamp main actually scored on.
            deregs_used: Deregistrations main actually applied.
            trading_scores: Main's trading scores, recorded for comparison.
            trading_ema: Main's carried EMA.
            trading_ema_n: Main's carried per-uid counts.
            trading_ema_ts: Main's carried per-uid timestamps.
        holding applies at this boundary) with the exact live inputs main used."""
        theirs = self._pending_child_scores.pop(timestamp, None)
        if theirs is not None:
            self._compare_scores(timestamp, list(trading_scores), theirs)
        else:
            self._stash(self._score_ring, timestamp, list(trading_scores), 8)
        if not self.is_alive():
            return

        def _send():
            try:
                _send_frame(self._sock, ("score_at", (timestamp, sim_ts_used, list(deregs_used),
                                                      None, None,
                                                      dict(trading_ema or {}), dict(trading_ema_n or {}),
                                                      trading_ema_ts)))
            except Exception:
                pass

        self._executor.submit(_send)

    # ── child -> main ────────────────────────────────────────────────────────

    def _read_loop(self):
        import bittensor as bt
        try:
            while True:
                kind, payload = _recv_frame(self._sock)
                if kind == "parity":
                    ts, comps, vec, applied, apply_s = payload
                    self._child_applied(ts)
                    mine = self._ring.pop(ts, None)
                    if mine is None:
                        # Child computed ahead of main (normal: it applies on tee,
                        # main applies seconds later behind _reward_lock) — stash
                        # and let record_main_digest complete the comparison.
                        self._stash(self._pending_child_parity, ts, (comps, vec, applied), 32)
                    else:
                        self._compare_parity(ts, mine, (comps, vec, applied))
                elif kind == "scores":
                    ts, result, score_s = payload
                    # scored on its state at the boundary, before applying any state after it
                    self._child_applied(ts)
                    fut = self._score_futures.pop(ts, None)
                    if fut is not None:
                        # cutover mode: resolve the awaiting _reward directly
                        fut.set_result(result)
                        continue
                    if ts in self._eager_inputs:
                        # eager result landed before main asked — stash for
                        # request_scores to return instantly
                        self._stash(self._score_results, ts, result, 4)
                        continue
                    trading = result['trading'] if isinstance(result, dict) else result
                    mine = self._score_ring.pop(ts, None)
                    if mine is None:
                        self._stash(self._pending_child_scores, ts, trading, 8)
                    else:
                        self._compare_scores(ts, mine, trading)
                elif kind == "scores_err":
                    ts, msg = payload
                    bt.logging.warning(f"[SHADOW] child scoring error at ts={ts}: {msg}")
                    fut = self._score_futures.pop(ts, None)
                    if fut is not None:
                        fut.set_result(None)
                elif kind == "legs":
                    while self._legs_futures:
                        fut = self._legs_futures.popleft()
                        if not fut.done():
                            fut.set_result(payload)
                            break
                elif kind == "save_done":
                    ts, nbytes, secs = payload
                    fut = self._save_futures.pop(ts, None)
                    if fut is not None:
                        fut.set_result((nbytes, secs))
                elif kind == "save_err":
                    ts, msg = payload
                    bt.logging.warning(f"[SHADOW] child save failed at ts={ts}: {msg}")
                    fut = self._save_futures.pop(ts, None)
                    if fut is not None:
                        fut.set_result(None)
        except (EOFError, OSError):
            pass
        except Exception as e:
            bt.logging.warning(f"[SHADOW] parity reader: {e}")

    def stop(self) -> None:
        """Stop the shadow process and release its resources."""
        try:
            self._executor.submit(lambda: _send_frame(self._sock, ("stop", None)))
            self._executor.shutdown(wait=True)
        except Exception:
            pass
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
        if self._proc is not None:
            self._proc.join(timeout=3.0)
            if self._proc.is_alive():
                self._proc.kill()
            self._proc = None
        # A save still pending will never be written: answer it, or the save waiting on it holds its executor.
        for ts in list(self._save_futures):
            fut = self._save_futures.pop(ts, None)
            if fut is not None and not fut.done():
                fut.set_result(None)
        while self._legs_futures:
            fut = self._legs_futures.popleft()
            if not fut.done():
                fut.set_result(None)


def _num(v, default, cast):
    """Cast v, or return default when v is genuinely absent. `v or default` would swallow a
    legitimate zero (see the debeta note in _config_duck)."""
    if v is None:
        return cast(default)
    try:
        return cast(v)
    except (TypeError, ValueError):
        return cast(default)


def _debeta_duck(d):
    """Every scoring.debeta dial the parser declares, read off main's config, cast to the parser default's type.
    `is None` decides absence, never `or`: a configured zero (floor_scale 0, w_make 0) reaches the child as zero."""
    from types import SimpleNamespace
    from taos.im.config import debeta_defaults, debeta_dial
    return SimpleNamespace(**{name: _num(debeta_dial(d, name), default, type(default))
                              for name, default in debeta_defaults().items()})


def _config_duck(config):
    """Minimal picklable stand-in exposing exactly the config paths trade.py reads."""
    from types import SimpleNamespace
    _d = getattr(config.scoring, 'debeta', None)
    return SimpleNamespace(
        scoring=SimpleNamespace(
            activity=SimpleNamespace(
                trade_volume_assessment_period=config.scoring.activity.trade_volume_assessment_period,
                trade_volume_sampling_interval=config.scoring.activity.trade_volume_sampling_interval,
            ),
            kappa=SimpleNamespace(lookback=config.scoring.kappa.lookback),
            # the per-entry legs' cadence (trade.per_entry_legs_due): without it the child ran them every state
            interval=getattr(config.scoring, 'interval', 0),
            # De-beta gates both the trade.py accumulators and compute_debeta_scores, so the child carries every
            # dial main's config holds; a dial main lacks takes the parser default, as main's own reads do.
            debeta=_debeta_duck(_d),
        )
    )


def _simulation_duck(simulation):
    """What the scoring child reads off the simulation: the two scalars, and config_for_book answering each book's
    minimum order size, the dust floor's voting bar (trade._min_order_size). Without that answer the child took the
    0.0 fallback on every book while main read the layout's minimum, and the two sides built different floors from
    the same prints on a two-class layout. The map is built here, once, so the duck stays plain data to ship."""
    min_sizes = {}
    lookup = getattr(simulation, "config_for_book", None)
    if callable(lookup):
        books = getattr(simulation, "book_ids", None) or range(int(getattr(simulation, "book_count", 0) or 0))
        for b in books:
            try:
                min_sizes[int(b)] = float(getattr(lookup(int(b)), "min_order_size", 0.0) or 0.0)
            except Exception:
                min_sizes[int(b)] = 0.0
    return _SimulationDuck(simulation.volumeDecimals, simulation.miner_wealth, min_sizes)


class _SimulationDuck:
    """Plain data with one lookup; a module-level class so the INIT frame pickles (a lambda on a namespace does not)."""

    def __init__(self, volume_decimals, miner_wealth, min_order_size_by_book):
        self.volumeDecimals = volume_decimals
        self.miner_wealth = miner_wealth
        self.min_order_size_by_book = dict(min_order_size_by_book)

    def config_for_book(self, book_id):
        from types import SimpleNamespace
        return SimpleNamespace(min_order_size=self.min_order_size_by_book.get(int(book_id), 0.0))
