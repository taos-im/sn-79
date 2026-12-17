# SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
from __future__ import annotations

import bisect
import hashlib
import json
import time
import traceback
from array import array
from collections import defaultdict, deque
from typing import TYPE_CHECKING

import bittensor as bt
import numpy as np

from taos.im.protocol.models import TradeInfo
from taos.im.protocol.events import trade_event_from_wire
from taos.im.protocol import MarketSimulationStateUpdate
from taos.im.protocol.config import RUN_BOOKKEEPING_FIELDS
from taos.im.config import debeta_dial
from taos.im.validator.block_stats import note_otr
from taos.im.validator.debeta import (fills_applied, 
    _hadd1, _hadd2, accumulate_book_capture, accumulate_book_mtm, block_uids_in, accumulate_counterparties, et_book_batches,
    drop_uid_from_pending, flush_capture_state,
    prune_hist_2level, prune_hist_1level, shift_hist_2level, shift_hist_1level,
)

# De-beta making: default half-window (in trades) for the non-lagging centered mid used for
# spread capture. Live capture reads --scoring.debeta.centered_window; this constant is the
# default and the fallback for callers without a validator config (tests, offline agents).
CAPTURE_W = 15


def _centered_window(self):
    """Half-window (in trades) for the non-lagging centered mid used for spread capture.

    Reads --scoring.debeta.centered_window through the one dial reader, so an absent dial takes the parser's
    default; CAPTURE_W when the value is unreadable. A non-positive value is treated as missing (a zero-width window is not a
    centered mid).
    """
    try:
        cfg = getattr(getattr(getattr(self, 'config', None), 'scoring', None), 'debeta', None)
        w = int(debeta_dial(cfg, 'centered_window') or CAPTURE_W)  # the parser's default when the dial is absent
    except (TypeError, ValueError, AttributeError):
        return CAPTURE_W
    if w <= 0:
        return CAPTURE_W
    return w

# The alternative mark's leg (scoring.debeta.mark_mode_alt): a second mark-to-market set beside the paid one, windowed,
# pruned, shifted, persisted and reset with it; the scorer publishes its skill per uid, pay never reads it.
ALT_MARK_STATE = ("debeta_mtm_alt", "debeta_invsum_alt", "debeta_inv_alt", "debeta_invn_alt", "debeta_pfirst_alt",
                  "debeta_plast_alt", "debeta_drift_alt", "debeta_mark_state_alt",
                  "debeta_mtm_alt_hist", "debeta_invsum_alt_hist", "debeta_invn_alt_hist", "debeta_drift_alt_hist")
# The close-out mark's leg (scoring.debeta.mark_closeout): the paid mid's path on its own accumulators
# plus each uid's liquidity adjustment, its inventory times the close-out price less the mid (book_closeout_price),
# carried in debeta_adj_co and brought to its current value at every batch; published, never paid in 0.6.9.
CO_MARK_STATE = ("debeta_mtm_co", "debeta_invsum_co", "debeta_inv_co", "debeta_adj_co", "debeta_invn_co", "debeta_pfirst_co",
                 "debeta_plast_co", "debeta_drift_co", "debeta_mark_state_co",
                 "debeta_mtm_co_hist", "debeta_invsum_co_hist", "debeta_invn_co_hist", "debeta_drift_co_hist")


# The liquidity a maker provides (0.6.5, read before a making rule pays for it): maker-side notional of its fills by
# side, the states it had an order resting at the best bid or ask, and the size resting there; per uid and book,
# windowed, pruned, shifted, persisted and reset with the other de-beta accumulators; published, never paid.
LIQUIDITY_STATE = ("debeta_maker_buy_notional", "debeta_maker_sell_notional", "debeta_at_best", "debeta_best_size",
                   "debeta_maker_buy_notional_hist", "debeta_maker_sell_notional_hist", "debeta_at_best_hist",
                   "debeta_best_size_hist")


def init_liquidity_state(self):
    for _name in ("debeta_maker_buy_notional", "debeta_maker_sell_notional", "debeta_at_best", "debeta_best_size"):
        if not hasattr(self, _name):
            setattr(self, _name, defaultdict(lambda: defaultdict(float)))
    for _name in ("debeta_maker_buy_notional_hist", "debeta_maker_sell_notional_hist", "debeta_at_best_hist",
                  "debeta_best_size_hist"):
        if not hasattr(self, _name):
            setattr(self, _name, {})


def accumulate_maker_notional(self, book_id, trades, ts=None):
    """The maker side's notional of each fill with a miner maker, by the side the maker took (side 0: the taker
    bought, so the maker sold)."""
    for t in trades:
        ma = t.get('Ma') if isinstance(t, dict) else getattr(t, 'Ma', None)
        if ma is None or int(ma) < 0:
            continue
        p = float(t.get('p') if isinstance(t, dict) else getattr(t, 'p'))
        q = float((t.get('q') if isinstance(t, dict) else getattr(t, 'q')) or 0.0)
        s = int(t.get('s') if isinstance(t, dict) else getattr(t, 's'))
        sums, hist = ((self.debeta_maker_sell_notional, self.debeta_maker_sell_notional_hist) if s == 0
                      else (self.debeta_maker_buy_notional, self.debeta_maker_buy_notional_hist))
        sums[int(ma)][book_id] = sums[int(ma)].get(book_id, 0.0) + p * q
        if ts is not None:
            _hadd2(hist, int(ma), book_id, ts, p * q)


def _level_price(levels):
    if not levels:
        return None
    lv = levels[0]
    return float(lv.get('p') if isinstance(lv, dict) else getattr(lv, 'p'))


def _value_at(account, price):
    """An account's value at a price, as get_inventory_value's midquote values it, the price read once a book."""
    return (account['qb']['t'] - account['ql'] + account['qc']) + price * (account['bb']['t'] - account['bl'] + account['bc'])


def _per_book_touch(self, books, debeta_on):
    """Each book's (best bid, best ask), conjunction band and inventory mid for this state, read once a book for the
    uid loop instead of once a uid. The band is None for a book without one; the bands are None when the conjunction
    is off this state; the mid is get_inventory_value's (0 for a one-sided book)."""
    best, mids = {}, {}
    for book_id, book in books.items():
        b = book.get('b') if isinstance(book, dict) else getattr(book, 'b', None)
        a = book.get('a') if isinstance(book, dict) else getattr(book, 'a', None)
        best[book_id] = (_level_price(b), _level_price(a))
        # read as get_inventory_value reads it, so a book it cannot read raises here and the caller falls back
        book_a, book_b = book['a'], book['b']
        mids[book_id] = (book_a[0]['p'] + book_b[0]['p']) / 2 if len(book_a) > 0 and len(book_b) > 0 else 0.0
    bands = None
    if debeta_on and hasattr(self, 'debeta_conj') and getattr(self, '_conj_dt', 0.0):
        dials = _conj_dials(self)
        bands = {book_id: _conj_band(self, book_id, book, dials=dials) for book_id, book in books.items()}
    return best, bands, mids


def accumulate_at_best(self, uid_item, books, accounts_uid, ts=None, best=None):
    """One state: on each book where the uid has an order resting at the best bid (buy, side 0) or the best ask
    (sell, side 1), one more state at the best and the size resting there. best: each book's (best bid, best ask)
    this state, from _per_book_touch, read instead of the book's levels."""
    for book_id, account in (accounts_uid or {}).items():
        book = books.get(book_id) if isinstance(books, dict) else None
        if book is None:
            continue
        orders = (account.get('o') if isinstance(account, dict) else getattr(account, 'o', None)) or []
        if not orders:
            continue
        if best is not None:
            bb, ba = best[book_id]
        else:
            bb = _level_price(book.get('b') if isinstance(book, dict) else getattr(book, 'b', None))
            ba = _level_price(book.get('a') if isinstance(book, dict) else getattr(book, 'a', None))
        size = 0.0
        for o in orders:
            p = o.get('p') if isinstance(o, dict) else getattr(o, 'p', None)
            if p is None:
                continue
            s = int(o.get('s') if isinstance(o, dict) else getattr(o, 's'))
            q = float((o.get('q') if isinstance(o, dict) else getattr(o, 'q')) or 0.0)
            if (s == 0 and bb is not None and float(p) == bb) or (s == 1 and ba is not None and float(p) == ba):
                size += q
        if size > 0.0:
            self.debeta_at_best[uid_item][book_id] = self.debeta_at_best[uid_item].get(book_id, 0.0) + 1
            self.debeta_best_size[uid_item][book_id] = self.debeta_best_size[uid_item].get(book_id, 0.0) + size
            if ts is not None:
                _hadd2(self.debeta_at_best_hist, uid_item, book_id, ts, 1.0)
                _hadd2(self.debeta_best_size_hist, uid_item, book_id, ts, size)


# The conjunction (0.6.6): each miner's two-sided resting presence near the touch, per uid and book, with the farm
# reference per book (what a quote at the gate's size on both sides would score). Windowed on the kappa lookback,
# pruned, shifted, persisted and reset with the other de-beta accumulators; published per miner and per class, never
# paid. The per-book references are the medians of the trailing hour's quoted spread in bps of the mid and fill size,
# taken every five simulated minutes from each book's samples, each book on its own phase of the period
# (CONJ_REF_PHASES slots) so a state refreshes a few books; the references and the previous state's time
# are persisted, the samples are not and refill after a start.
CONJUNCTION_STATE = ("debeta_conj", "debeta_conj_hist", "debeta_conj_farm", "debeta_conj_farm_hist")
CONJ_REF_WINDOW_NS = 3600 * 10 ** 9
CONJ_REF_REFRESH_NS = 300 * 10 ** 9
CONJ_REF_PHASES = 60
CONJ_MAX_INTERVAL_S = 60.0
CONJ_FALLBACK_BOUND = 5.0


def init_conjunction_state(self):
    if not hasattr(self, 'debeta_conj'):
        self.debeta_conj = defaultdict(lambda: defaultdict(float))
    if not hasattr(self, 'debeta_conj_farm'):
        self.debeta_conj_farm = defaultdict(float)
    for _name in ('debeta_conj_hist', 'debeta_conj_farm_hist', 'debeta_conj_ref', 'debeta_conj_clock',
                  'debeta_conj_samples'):
        if not hasattr(self, _name):
            setattr(self, _name, {})


def conjunction_interval(self, ts):
    """Seconds since the previous state, capped, and 0 for the first state this process sees."""
    clock = getattr(self, 'debeta_conj_clock', None)
    if not isinstance(clock, dict):
        clock = self.debeta_conj_clock = {}
    prev = clock.get('prev')
    clock['prev'] = int(ts)
    if not isinstance(prev, (int, float)) or int(ts) <= int(prev):
        return 0.0
    return min((int(ts) - int(prev)) / 1e9, CONJ_MAX_INTERVAL_S)


def _conj_touch(book):
    bb = _level_price(book.get('b') if isinstance(book, dict) else getattr(book, 'b', None))
    ba = _level_price(book.get('a') if isinstance(book, dict) else getattr(book, 'a', None))
    if bb is None or ba is None or ba <= bb:
        return None
    return bb, ba, 0.5 * (bb + ba)


def _conj_book_samples(self, book_id):
    store = getattr(self, 'debeta_conj_samples', None)
    if not isinstance(store, dict):
        store = self.debeta_conj_samples = {}
    s = store.get(book_id)
    if s is None:
        s = store[book_id] = {"st": array('q'), "sv": array('d'), "qt": array('q'), "qv": array('d'), "at": None}
    return s


def _conj_median(values):
    return float(np.median(np.frombuffer(values, dtype=np.float64))) if len(values) else None


def _conj_refresh_due(book_id, at, t):
    """Whether the book's refresh boundary, the period shifted by the book's phase, lies in (at, t]."""
    phase = (int(book_id) % CONJ_REF_PHASES) * (CONJ_REF_REFRESH_NS // CONJ_REF_PHASES)
    return (t + phase) // CONJ_REF_REFRESH_NS > (at + phase) // CONJ_REF_REFRESH_NS


def conjunction_book_refs(self, book_id, book, trades, ts=None):
    """One state's update of the book's references, the medians of the trailing hour (CONJ_REF_WINDOW_NS) of its
    quoted spread in bps of the mid, sampled at each state where the book has a bid and an ask that do not cross, and
    of its fill sizes, taken at the book's refresh, once every CONJ_REF_REFRESH_NS on the book's own phase. A missing
    reference is taken at its first sample; after a restart the saved references hold until the book's next refresh; a
    state earlier than the newest sample (a new run's clock) drops the samples and keeps the references. Without ts
    every call takes them."""
    s = _conj_book_samples(self, book_id)
    t = int(ts) if ts is not None else 0
    if ts is not None and ((s["st"] and t < s["st"][-1]) or (s["qt"] and t < s["qt"][-1])):
        for k in ("st", "sv", "qt", "qv"):
            del s[k][:]
        s["at"] = t
    touch = _conj_touch(book)
    if touch is not None:
        s["st"].append(t)
        s["sv"].append((touch[1] - touch[0]) / touch[2] * 1e4)
    for tr in trades or ():
        q = float((tr.get('q') if isinstance(tr, dict) else getattr(tr, 'q', 0.0)) or 0.0)
        if q > 0.0:
            s["qt"].append(t)
            s["qv"].append(q)
    ref = self.debeta_conj_ref.get(book_id)
    whole = bool(ref) and ref[0] is not None and ref[1] is not None
    if ts is not None:
        if s["at"] is None:
            s["at"] = t
            if whole:
                return
        elif whole and not _conj_refresh_due(book_id, s["at"], t):
            return
        s["at"] = t
        cutoff = t - CONJ_REF_WINDOW_NS
        for kt, kv in (("st", "sv"), ("qt", "qv")):
            i = bisect.bisect_right(s[kt], cutoff)
            if i:
                del s[kt][:i]
                del s[kv][:i]
    spread = _conj_median(s["sv"])
    size = _conj_median(s["qv"])
    spread = spread if spread is not None else (ref[0] if ref else None)
    size = size if size is not None else (ref[1] if ref else None)
    if spread is not None or size is not None:
        self.debeta_conj_ref[book_id] = (spread, size)


def _conj_dials(self):
    """The bound per class name from 'name:bound' pairs, and the size gate."""
    dcfg = getattr(getattr(getattr(self, 'config', None), 'scoring', None), 'debeta', None)
    bounds = {}
    for part in str(debeta_dial(dcfg, 'conjunction_bounds')).split(','):
        name, _, value = part.partition(':')
        try:
            bounds[name.strip()] = float(value)
        except ValueError:
            continue
    frac = float(debeta_dial(dcfg, 'conjunction_min_size_frac'))
    return bounds, frac


def _class_name(self, cls):
    """The asset class's name for a class index on the running layout, None when there is no layout."""
    try:
        classes = self.simulation.asset_classes()
        return str(classes[int(cls)].name)
    except Exception:
        return None


def _conj_band(self, book_id, book, dials=None):
    """(mid, low, high, gate) for a book this state, or None when it has no two-sided touch or no references. dials:
    _conj_dials(self), when the caller reads them once for many books."""
    touch = _conj_touch(book)
    ref = self.debeta_conj_ref.get(book_id)
    if touch is None or not ref or ref[0] is None or ref[1] is None:
        return None
    bounds, frac = dials if dials is not None else _conj_dials(self)
    cls = class_of_book(self, book_id)
    b = bounds.get(_class_name(self, cls), CONJ_FALLBACK_BOUND) if cls is not None else CONJ_FALLBACK_BOUND
    width = b * ref[0] / 1e4 * touch[2]
    return touch[2], touch[2] - width, touch[2] + width, frac * ref[1]


def accumulate_conjunction(self, uid_item, books, accounts_uid, dt, ts=None, bands=None):
    """One state: on each book, the uid's resting buy volume at or above the band's low edge and sell volume at or
    below its high edge; when both reach the gate, the smaller of the two times the interval is its presence. bands:
    each book's band this state, from _per_book_touch, read instead of rebuilding it per uid."""
    if not dt:
        return
    for book_id, account in (accounts_uid or {}).items():
        book = books.get(book_id) if isinstance(books, dict) else None
        if book is None:
            continue
        orders = (account.get('o') if isinstance(account, dict) else getattr(account, 'o', None)) or []
        if not orders:
            continue
        band = bands.get(book_id) if bands is not None else _conj_band(self, book_id, book)
        if band is None:
            continue
        _mid, low, high, gate = band
        bid = ask = 0.0
        for o in orders:
            p = o.get('p') if isinstance(o, dict) else getattr(o, 'p', None)
            if p is None:
                continue
            s = int(o.get('s') if isinstance(o, dict) else getattr(o, 's'))
            q = float((o.get('q') if isinstance(o, dict) else getattr(o, 'q')) or 0.0)
            if s == 0 and float(p) >= low:
                bid += q
            elif s == 1 and float(p) <= high:
                ask += q
        if bid >= gate and ask >= gate and min(bid, ask) > 0.0:
            val = min(bid, ask) * float(dt)
            self.debeta_conj[uid_item][book_id] = self.debeta_conj[uid_item].get(book_id, 0.0) + val
            if ts is not None:
                _hadd2(self.debeta_conj_hist, uid_item, book_id, ts, val)


def accumulate_order_legs(self, uid_item, books, accounts_uid, dt, ts=None, best=None, bands=None, at_best=True,
                          conj=True, weight=1):
    """One state's at-best and conjunction legs for a uid, reading each account's resting orders once: what
    accumulate_at_best and then accumulate_conjunction leave, value for value and key for key, each sum taken over the
    orders in their order. at_best, conj: whether each leg runs (main has its structures). weight: the states this run
    stands for (per_entry_legs_due), by which at-best's states and size at the best are counted; the conjunction is
    weighted by dt, the time since its last run. Returns the resting orders read."""
    conj = conj and bool(dt)
    if not (at_best or conj):
        return 0
    read = 0
    for book_id, account in (accounts_uid or {}).items():
        book = books.get(book_id) if isinstance(books, dict) else None
        if book is None:
            continue
        orders = (account.get('o') if isinstance(account, dict) else getattr(account, 'o', None)) or []
        if not orders:
            continue
        band = None
        if conj:
            band = bands.get(book_id) if bands is not None else _conj_band(self, book_id, book)
        if not at_best and band is None:
            continue
        read += len(orders)
        if at_best:
            if best is not None:
                bb, ba = best[book_id]
            else:
                bb = _level_price(book.get('b') if isinstance(book, dict) else getattr(book, 'b', None))
                ba = _level_price(book.get('a') if isinstance(book, dict) else getattr(book, 'a', None))
        if band is not None:
            _mid, low, high, gate = band
        size = bid = ask = 0.0
        for o in orders:
            if isinstance(o, dict):
                p = o.get('p')
                if p is None:
                    continue
                s = int(o.get('s'))
                q = float(o.get('q') or 0.0)
            else:
                p = getattr(o, 'p', None)
                if p is None:
                    continue
                s = int(getattr(o, 's'))
                q = float(getattr(o, 'q') or 0.0)
            p = float(p)
            if at_best and ((s == 0 and bb is not None and p == bb) or (s == 1 and ba is not None and p == ba)):
                size += q
            if band is not None:
                if s == 0 and p >= low:
                    bid += q
                elif s == 1 and p <= high:
                    ask += q
        if at_best and size > 0.0:
            if weight != 1:
                size *= weight
            self.debeta_at_best[uid_item][book_id] = self.debeta_at_best[uid_item].get(book_id, 0.0) + weight
            self.debeta_best_size[uid_item][book_id] = self.debeta_best_size[uid_item].get(book_id, 0.0) + size
            if ts is not None:
                _hadd2(self.debeta_at_best_hist, uid_item, book_id, ts, 1.0 * weight)
                _hadd2(self.debeta_best_size_hist, uid_item, book_id, ts, size)
        if band is not None and bid >= gate and ask >= gate and min(bid, ask) > 0.0:
            val = min(bid, ask) * float(dt)
            self.debeta_conj[uid_item][book_id] = self.debeta_conj[uid_item].get(book_id, 0.0) + val
            if ts is not None:
                _hadd2(self.debeta_conj_hist, uid_item, book_id, ts, val)
    return read


def accounting_profile_line(p):
    """The state's accounting profile (update_trade_volumes' accounting_profile) as one log line."""
    return ("[ACCOUNTING-PROFILE] " + " ".join(f"{k}={p[k]:.3f}s" for k in ("wall", "cpu", "books", "prune", "uids",
                                                                           "legs", "inventory", "post"))
            + f" entries={p['entries']} orders={p['orders']} due={p.get('due', 1)}")


# The structures only the per-entry legs keep, with their clocks. None is paid. While the scoring service runs the
# legs (legs_elsewhere, 0.6.8 D3) main's copies are the last loaded or pulled ones and the service's are current.
LEGS_OWN = ("inventory_history", "inventory_quote", "debeta_at_best", "debeta_best_size", "debeta_at_best_hist",
            "debeta_best_size_hist", "debeta_conj", "debeta_conj_hist", "debeta_conj_farm", "debeta_conj_farm_hist",
            "debeta_conj_clock", "legs_clock")
# A state this far or less behind the legs' last run was counted by it: a replay after the scoring service's re-INIT
# or a resume to an engine checkpoint. Farther behind is a new run's clock.
LEGS_REPLAY_NS = 600 * 10 ** 9


def per_entry_legs_due(self, ts):
    """Whether this state runs the per-entry legs (the inventory's value, at-best and the conjunction with its farm
    reference), and the states the run stands for. None of them is paid: the report and the published detail read
    them. In the simulation they run at the first state at or past
    each scoring interval's boundary, and at a new run's clock; on the exchange, whose states are a block apart, every
    state. Never where the scoring service runs them (legs_elsewhere, D3). The weight is the states accounted since the
    last run, this one included; at a new run's clock it is 1, the old run's waiting states going with its
    histories."""
    if getattr(self, 'legs_elsewhere', False):
        return False, 0
    clock = getattr(self, 'legs_clock', None)
    if not isinstance(clock, dict):
        clock = self.legs_clock = {}
    interval = int(getattr(getattr(getattr(self, 'config', None), 'scoring', None), 'interval', 0) or 0)
    last = clock.get('last')
    n = clock.get('n', 0) + 1
    if getattr(getattr(self, 'engine', None), 'mode', 'simulation') == 'exchange' or interval <= 0 or last is None:
        weight = n
    elif int(ts) <= int(last):
        if int(last) - int(ts) < LEGS_REPLAY_NS:
            return False, 0
        weight = 1
    elif int(ts) // interval > int(last) // interval:
        weight = n
    else:
        clock['n'] = n
        return False, 0
    clock['n'] = 0
    clock['last'] = int(ts)
    return True, weight


def minimal_inventory(inventory_history):
    """Each uid's first, previous and newest inventory entry: what the report reads of the history."""
    out = {}
    for uid, hist in inventory_history.items():
        if not hist:
            continue
        timestamps = sorted(hist.keys())
        if len(timestamps) >= 3:
            out[uid] = {timestamps[0]: hist[timestamps[0]], timestamps[-2]: hist[timestamps[-2]],
                        timestamps[-1]: hist[timestamps[-1]]}
        else:
            out[uid] = {ts: hist[ts] for ts in timestamps}
    return out


def legs_health(self):
    """For the validator gauges: whether the scoring service alone runs the per-entry legs, and how many simulated
    seconds behind the clock its last run is (-1 before it has shipped one), so a reader can see them go stale."""
    if not getattr(self, 'legs_elsewhere', False):
        return {"legs_in_service": 0, "legs_age_s": 0.0}
    ts = (getattr(self, 'service_legs', None) or {}).get('ts')
    now = getattr(self, 'simulation_timestamp', None)
    age = -1.0 if ts is None or now is None else max(0.0, (int(now) - int(ts)) / 1e9)
    return {"legs_in_service": 1, "legs_age_s": age}


def report_inventory(self):
    """The inventory history the report reads: the scoring service's, shipped with its scores, while it alone runs
    the per-entry legs (D3), main's last loaded or pulled copy until it has shipped one; main's own otherwise."""
    if getattr(self, 'legs_elsewhere', False):
        shipped = (getattr(self, 'service_legs', None) or {}).get('inventory')
        if shipped is not None:
            return shipped
    return minimal_inventory(getattr(self, 'inventory_history', None) or {})


def accumulate_conjunction_farm(self, books, dt, ts=None):
    """One state: on each book with a band, the gate's size times the interval, what a quote at the gate's size on
    both sides would score."""
    if not dt:
        return
    for book_id, book in (books or {}).items():
        band = _conj_band(self, book_id, book)
        if band is None:
            continue
        val = band[3] * float(dt)
        self.debeta_conj_farm[book_id] = self.debeta_conj_farm.get(book_id, 0.0) + val
        if ts is not None:
            _hadd1(self.debeta_conj_farm_hist, book_id, ts, val)


def init_alt_mark_state(self):
    for _name in ("debeta_mtm_alt", "debeta_invsum_alt", "debeta_inv_alt"):
        if not hasattr(self, _name):
            setattr(self, _name, defaultdict(lambda: defaultdict(float)))
    for _name in ("debeta_invn_alt", "debeta_pfirst_alt", "debeta_plast_alt", "debeta_drift_alt", "debeta_mark_state_alt",
                  "debeta_mtm_alt_hist", "debeta_invsum_alt_hist", "debeta_invn_alt_hist", "debeta_drift_alt_hist"):
        if not hasattr(self, _name):
            setattr(self, _name, {})


def init_closeout_mark_state(self):
    for _name in ("debeta_mtm_co", "debeta_invsum_co", "debeta_inv_co", "debeta_adj_co"):
        if not hasattr(self, _name):
            setattr(self, _name, defaultdict(lambda: defaultdict(float)))
    for _name in ("debeta_invn_co", "debeta_pfirst_co", "debeta_plast_co", "debeta_drift_co", "debeta_mark_state_co",
                  "debeta_mtm_co_hist", "debeta_invsum_co_hist", "debeta_invn_co_hist", "debeta_drift_co_hist"):
        if not hasattr(self, _name):
            setattr(self, _name, {})


def accumulate_closeout_mark(self, book_id, trades, book, mark_floor_k, ts=None, fill_charge="none", charge_ref="mark",
                             taker_fee_weight=0.0):
    """One book's batch into the close-out mark's leg: the paid leg's accumulate_book_mtm on its own state under the
    paid mid (the fill charge the paid leg's), then each uid's liquidity adjustment brought to its current value: its
    inventory times the close-out price of that inventory against the book's levels less the mid, the change booked
    as a mark move into the leg's mtm and its history. A flat position carries no adjustment, so the discount a
    position took unwinds when it closes; a book without a mid or a side keeps the last adjustment."""
    mid = mark_mid(self, book, book_id, mark_floor_k)
    accumulate_book_mtm(
        self.debeta_mtm_co, self.debeta_invsum_co, self.debeta_invn_co, self.debeta_inv_co,
        self.debeta_pfirst_co, self.debeta_plast_co, book_id, trades,
        mtm_hist=self.debeta_mtm_co_hist, invsum_hist=self.debeta_invsum_co_hist, invn_hist=self.debeta_invn_co_hist,
        drift=self.debeta_drift_co, drift_hist=self.debeta_drift_co_hist, ts=ts,
        mark_state=self.debeta_mark_state_co, mark_mode="mid", mark_window=0, mark_mid=mid, fill_charge=fill_charge,
        charge_ref=charge_ref, taker_fee_weight=taker_fee_weight,
    )
    binv = self.debeta_inv_co.get(book_id) or {}
    adj_all = self.debeta_adj_co
    for uid in set(binv) | {u for u, books in adj_all.items() if book_id in books}:
        iv = float(binv.get(uid, 0.0))
        prev = float(adj_all[uid].get(book_id, 0.0)) if uid in adj_all else 0.0
        if iv:
            if mid is None:
                continue
            close = book_closeout_price(book, iv)
            if close is None:
                continue
            adj = iv * (close - mid)
        else:
            adj = 0.0
        inc = adj - prev
        if inc:
            self.debeta_mtm_co[uid][book_id] = self.debeta_mtm_co[uid].get(book_id, 0.0) + inc
            if ts is not None:
                _hadd2(self.debeta_mtm_co_hist, uid, book_id, ts, inc)
        if adj:
            adj_all[uid][book_id] = adj
        elif uid in adj_all:
            adj_all[uid].pop(book_id, None)


def accumulate_alt_mark(self, book_id, trades, book, mark_mode, mark_window, ts=None, fill_charge="none",
                        charge_ref="mark", mark_floor_k=0.0, taker_fee_weight=0.0):
    """One book's batch into the alternative mark's leg: the paid leg's accumulate_book_mtm on its own state, the
    fill charge the paid leg's, so the two marks differ in the mark alone."""
    accumulate_book_mtm(
        self.debeta_mtm_alt, self.debeta_invsum_alt, self.debeta_invn_alt, self.debeta_inv_alt,
        self.debeta_pfirst_alt, self.debeta_plast_alt, book_id, trades,
        mtm_hist=self.debeta_mtm_alt_hist, invsum_hist=self.debeta_invsum_alt_hist, invn_hist=self.debeta_invn_alt_hist,
        drift=self.debeta_drift_alt, drift_hist=self.debeta_drift_alt_hist, ts=ts,
        mark_state=self.debeta_mark_state_alt, mark_mode=mark_mode, mark_window=mark_window,
        mark_mid=mark_mid(self, book, book_id, mark_floor_k) if mark_mode == 'mid' else None, fill_charge=fill_charge,
        charge_ref=charge_ref, taker_fee_weight=taker_fee_weight,
    )


def book_mid(book):
    """The mid-quote of a state's book, the mean of its best bid and ask; None without both sides or when they cross
    (a stand-in book is no mark)."""
    bids = book.get('b') if isinstance(book, dict) else getattr(book, 'b', None)
    asks = book.get('a') if isinstance(book, dict) else getattr(book, 'a', None)
    if not bids or not asks:
        return None

    def px(level):
        return float(level.get('p') if isinstance(level, dict) else getattr(level, 'p'))
    bb, ba = px(bids[0]), px(asks[0])
    if ba <= bb:
        return None
    return 0.5 * (bb + ba)


def book_mid_floored(book, k_size):
    """The mid of the first bid level and the first ask level at which the side's cumulative size reaches k_size; a
    side whose levels never reach it is taken at its deepest level.
    None without both sides or when the floored levels cross. A k_size of 0 or less is the raw mid (book_mid)."""
    if not k_size or k_size <= 0:
        return book_mid(book)
    bids = book.get('b') if isinstance(book, dict) else getattr(book, 'b', None)
    asks = book.get('a') if isinstance(book, dict) else getattr(book, 'a', None)
    if not bids or not asks:
        return None

    def field(level, name):
        return float((level.get(name) if isinstance(level, dict) else getattr(level, name)) or 0.0)

    def side(levels):
        cum = 0.0
        for level in levels:
            cum += field(level, 'q')
            if cum >= k_size - 1e-12:
                return field(level, 'p')
        return field(levels[-1], 'p')
    fb, fa = side(bids), side(asks)
    if fa <= fb:
        return None
    return 0.5 * (fb + fa)


def book_closeout_price(book, qty):
    """The price a position of `qty` (positive long, negative short) would close at against the book's published
    levels: a long walked down the bids, a short up the asks, the volume-weighted price for its size; what the book
    does not hold is taken at its deepest published level, so a position larger than the depth is marked down by its
    own close-out. No position marks at the mid (book_mid); a side the book lacks marks nothing (None). A
    liquidity-adjusted mark: a position valued at what the book's published levels would pay for it."""
    if not qty:
        return book_mid(book)
    levels = (book.get('b') if qty > 0 else book.get('a')) if isinstance(book, dict) else \
        (getattr(book, 'b', None) if qty > 0 else getattr(book, 'a', None))
    if not levels:
        return None

    def field(level, name):
        return float((level.get(name) if isinstance(level, dict) else getattr(level, name)) or 0.0)
    size, left, cost = abs(float(qty)), abs(float(qty)), 0.0
    for level in levels:
        take = min(left, field(level, 'q'))
        cost += take * field(level, 'p')
        left -= take
        if left <= 1e-12:
            break
    if left > 1e-12:
        cost += left * field(levels[-1], 'p')
    return cost / size


def mark_mid(self, book, book_id, mark_floor_k):
    """The mid the skill mark reads: the raw mid, or under scoring.debeta.mark_floor_k the mid floored at that many of
    the book's minimum order sizes (a book whose minimum is unknown keeps its raw mid)."""
    if not mark_floor_k or mark_floor_k <= 0:
        return book_mid(book)
    return book_mid_floored(book, float(mark_floor_k) * _min_order_size(self, book_id))


def _min_order_size(self, book_id):
    """The book's minimum order size, the dust floor's voting bar in the capture mid (0.6.4): from the book's own
    class configuration on a multi-asset layout; 0.0 when the configuration cannot say, which leaves every print a vote."""
    try:
        return float(getattr(self.simulation.config_for_book(int(book_id)), "min_order_size", 0.0) or 0.0)
    except Exception:
        return 0.0

if TYPE_CHECKING:
    from taos.im.neurons.validator import Validator


_missing_fee_notices = 0


def missing_fee_count() -> int:
    """How many notices arrived without a fee field. Diagnostic, not control flow."""
    return _missing_fee_notices


def reset_missing_fee_count() -> None:
    """Reset the missing-fee warning counter (used between runs and in tests)."""
    global _missing_fee_notices
    _missing_fee_notices = 0


class MissingNoticeField(Exception):
    """A notice arrived without a field its producer is required to populate.

    Never substituted with a default. A fee is an input to realized PnL, and in simulation fees are
    real, so quietly reading an absent Tf as 0.0 would UNDERSTATE cost and corrupt PnL for every
    affected trade. A wrong number that looks fine is worse than a missing update, because nothing
    downstream can tell it apart from a correct one.
    """


def capture_fee_disagreements(book_id, fills, notices) -> int:
    """How many booked sides of a book's fills disagree with the notice their uid received (the
    per-state check behind the fee fix): for every fill the de-beta accumulators book (fee_complete_sides applied),
    the maker's notice for that trade (y ET, the same book and trade id) must carry the fill's maker fee and the
    taker's its taker fee; a booked side whose uid has no such notice, or whose notice carries another fee, is one
    disagreement. No miner can produce such a fill: the count is a check on the validator's own two paths, published
    as a gauge and expected at 0."""
    by_uid = {}
    for uid, uid_notices in (notices or {}).items():
        for n in uid_notices or ():
            y = n.get("y") if isinstance(n, dict) else getattr(n, "y", None)
            if y not in ("ET", "EVENT_TRADE"):
                continue
            b = n.get("b") if isinstance(n, dict) else getattr(n, "b", None)
            i = n.get("i") if isinstance(n, dict) else getattr(n, "i", None)
            if b == book_id and i is not None:
                by_uid.setdefault((int(uid), int(i)), n)
    bad = 0
    for t in fills or ():
        tid = t.get("i")
        if tid is None:
            continue
        for agent_key, fee_key in (("Ma", "Mf"), ("Ta", "Tf")):
            uid = t.get(agent_key)
            if uid is None or int(uid) < 0:
                continue
            n = by_uid.get((int(uid), int(tid)))
            if n is None:
                bad += 1
                continue
            nf = n.get(fee_key) if isinstance(n, dict) else getattr(n, fee_key, None)
            try:
                if abs(float(nf) - float(t[fee_key])) > 1e-9 * max(1.0, abs(float(t[fee_key]))):
                    bad += 1
            except (KeyError, TypeError, ValueError):
                bad += 1
    return bad


def fee_complete_sides(t: dict) -> dict | None:
    """A fill as the de-beta accumulators may book it: the side whose fee its notice needs (Mf for the maker, Tf for the
    taker) is missing or not a number loses its agent (-1) and the field (None), as the notice path skips that notice;
    a fill with neither is None, one with both is returned unchanged."""
    ok = {}
    for key in ("Mf", "Tf"):
        try:
            float(t[key])
            ok[key] = True
        except (KeyError, TypeError, ValueError):
            ok[key] = False
    if ok["Mf"] and ok["Tf"]:
        return t
    if not ok["Mf"] and not ok["Tf"]:
        return None
    out = dict(t)
    bad = "Mf" if not ok["Mf"] else "Tf"
    out["Ma" if bad == "Mf" else "Ta"] = -1
    out[bad] = None
    return out


def notice_fee(trade: dict, is_maker: bool) -> float:
    """The fee this agent paid on a trade notice. Raises rather than inventing one.

    `fee = trade['Mf'] if is_maker else trade['Tf']` raised KeyError repeatedly in live
    running, because the hand-built exchange notice omitted both fee
    fields while the canonical to_notice_dict() emits them. That exception propagated out of
    _process_uid_notices, so _process_uid_trade_volumes aborted for the whole uid and its trade
    volumes, realized PnL and roundtrip volume were left unupdated for the block.

    The fix is that producers always populate these fields (all three ET builders now do, pinned by
    tests/test_notice_contract_across_layers.py), so an absence here is a producer bug and is reported
    as one. What changed is only the blast radius: the caller skips THAT NOTICE rather than losing the
    uid's entire update, and says so loudly.
    """
    global _missing_fee_notices
    key = "Mf" if is_maker else "Tf"
    if key not in trade:
        _missing_fee_notices += 1
        raise MissingNoticeField(
            f"notice has no '{key}': every ET builder is required to populate it, so this is a "
            f"producer defect. notice={ {k: trade.get(k) for k in ('y', 'b', 'i', 'q', 'p', 's')} }"
        )
    try:
        return float(trade[key])
    except (TypeError, ValueError) as exc:
        _missing_fee_notices += 1
        raise MissingNoticeField(f"notice '{key}' is not a number: {trade[key]!r}") from exc


def _apply_pnl_delta(self: Validator, uid: int, book_id: int, delta: float) -> None:
    """Incrementally update the (uid → book → pnl) and (uid → pnl) running
    totals used by the MVTRX push payload's agent_pnl_book / agent_pnl
    fields. Called from every site in this file that mutates
    realized_pnl_history so the payload builder can read the totals
    directly instead of re-walking the whole history (O(N*T*B)) each cycle.
    Delta is the change to be added — positive for adds, negative for
    removes. Zero delta is a no-op.
    """
    if delta == 0.0:
        return
    self.agent_pnl_by_book[uid][book_id] += delta
    self.agent_pnl_total[uid] += delta


def bootstrap_pnl_totals(self: Validator) -> None:
    """Rebuild agent_pnl_by_book / agent_pnl_total from realized_pnl_history.
    Called after state load and after any bulk rebuild of the history
    (e.g. simulation restart / prune-shift). O(N*T*B) — the very cost the
    running totals are designed to avoid on the hot path — but it runs
    once at boot / restart, not per state cycle.
    """
    self.agent_pnl_by_book = defaultdict(lambda: defaultdict(float))
    self.agent_pnl_total = defaultdict(float)
    for uid, hist in self.realized_pnl_history.items():
        per_book: dict[int, float] = {}
        total = 0.0
        for ts_d in hist.values():
            for book_id, pnl in ts_d.items():
                per_book[book_id] = per_book.get(book_id, 0.0) + pnl
                total += pnl
        for book_id, v in per_book.items():
            self.agent_pnl_by_book[uid][book_id] = v
        self.agent_pnl_total[uid] = total


def match_trade_fifo(self: Validator, uid: int, book_id: int, is_buy: bool, quantity: float,
                    price: float, fee: float, timestamp: int) -> tuple[float, float]:
    """
    FIFO matching including fee accounting.
    Args:
        uid: Miner UID
        book_id: Book identifier
        is_buy: True if buying (going long), False if selling (going short)
        quantity: Trade quantity
        price: Trade price
        fee: Fee paid for this trade (positive = cost, negative = rebate)
        timestamp: Trade timestamp

    Returns:
        tuple[float, float]: (realized_pnl, roundtrip_volume)
            - realized_pnl: Realized P&L from matched trades (including fees)
            - roundtrip_volume: Total quantity that completed a round-trip
    """
    positions = self.open_positions[uid][book_id]

    if is_buy:
        shorts = positions['shorts']
        if not shorts:
            positions['longs'].append((timestamp, quantity, price, fee))
            return 0.0, 0.0
    else:
        longs = positions['longs']
        if not longs:
            positions['shorts'].append((timestamp, quantity, price, fee))
            return 0.0, 0.0

    realized_pnl = 0.0
    roundtrip_volume = 0.0
    remaining_qty = quantity

    quantity_inv = 1.0 / quantity if quantity > 0 else 0.0

    if is_buy:
        # Buying: close shorts first (FIFO), then open longs
        while remaining_qty > 0 and shorts:
            old_ts, old_qty, old_price, old_fee = shorts[0]

            if old_qty <= remaining_qty:
                # Fully close this short position
                price_pnl = (old_price - price) * old_qty
                close_fee = fee * old_qty * quantity_inv
                realized_pnl += price_pnl - old_fee - close_fee
                roundtrip_volume += old_qty
                remaining_qty -= old_qty
                shorts.popleft()
            else:
                # Partially close short position
                old_qty_inv = 1.0 / old_qty

                price_pnl = (old_price - price) * remaining_qty
                # Prorate the fill fee to the portion that closes here; earlier
                # fully-closed lots in this same fill already took their share.
                close_fee = fee * remaining_qty * quantity_inv
                open_fee = old_fee * remaining_qty * old_qty_inv
                realized_pnl += price_pnl - open_fee - close_fee
                roundtrip_volume += remaining_qty

                # Update remaining position with reduced fee
                remaining_position_fee = old_fee - open_fee
                shorts[0] = (old_ts, old_qty - remaining_qty, old_price, remaining_position_fee)
                remaining_qty = 0

        # Any remaining quantity opens new long position
        if remaining_qty > 0:
            open_fee = fee * remaining_qty * quantity_inv
            positions['longs'].append((timestamp, remaining_qty, price, open_fee))

    else:
        # Selling: close longs first (FIFO), then open shorts
        while remaining_qty > 0 and longs:
            old_ts, old_qty, old_price, old_fee = longs[0]

            if old_qty <= remaining_qty:
                # Fully close this long position
                price_pnl = (price - old_price) * old_qty
                close_fee = fee * old_qty * quantity_inv
                realized_pnl += price_pnl - old_fee - close_fee
                roundtrip_volume += old_qty
                remaining_qty -= old_qty
                longs.popleft()
            else:
                # Partially close long position
                old_qty_inv = 1.0 / old_qty

                price_pnl = (price - old_price) * remaining_qty
                # Prorate the fill fee to the portion that closes here; earlier
                # fully-closed lots in this same fill already took their share.
                close_fee = fee * remaining_qty * quantity_inv
                open_fee = old_fee * remaining_qty * old_qty_inv
                realized_pnl += price_pnl - open_fee - close_fee
                roundtrip_volume += remaining_qty

                # Update remaining position with reduced fee
                remaining_position_fee = old_fee - open_fee
                longs[0] = (old_ts, old_qty - remaining_qty, old_price, remaining_position_fee)
                remaining_qty = 0

        # Any remaining quantity opens new short position
        if remaining_qty > 0:
            open_fee = fee * remaining_qty * quantity_inv
            positions['shorts'].append((timestamp, remaining_qty, price, open_fee))

    return realized_pnl, roundtrip_volume




def _process_uid_notices(self, uid_item, notices, timestamp, sampled_timestamp, trade_volumes_uid, volume_deltas, realized_pnl_updates, roundtrip_volume_updates, uids_to_round):
    """Process this UID's trade notices: per-role (maker/taker/self) volume,
    FIFO realized-P&L + round-trip volume, and recent-trade buffers. Pure
    extraction of the notice loop from _process_uid_trade_volumes.
    """
    if uid_item in notices:
        trades = [notice for notice in notices[uid_item] if notice.get('y') in ['EVENT_TRADE', "ET"]]
        if trades:
            recent_miner_trades_uid = self.recent_miner_trades[uid_item]
            if uid_item not in volume_deltas:
                volume_deltas[uid_item] = {}

            # Settled-fill notices are DELIBERATELY redelivered on every update for
            # fill_notice_window_seconds (exchange_notices.merge_settled_fills), so the same fill
            # arrives ~75 times at a 900s window and ~12s updates. Counting each delivery inflated
            # volume, the maker/taker splits, roundtrip volume and the FIFO realized-PnL history by
            # that factor. de-beta already guards this with _debeta_seen_tids; this is the same
            # guard for the volume/PnL consumer. Keyed by (uid, book, trade id): ONE trade is
            # listed in both the maker's and the taker's notices, so a global ledger would let the
            # first uid processed consume it and starve the counterparty of its own side; and a
            # trade id names a trade only within its book.
            #
            # EXCHANGE MODE ONLY. Redelivery is an exchange mechanism; the simulation delivers each
            # fill once. In the simulation every book mints its own trade ids from 0, so the ids
            # overlap across all 128 books, and they start again at every simulation roll while a
            # ledger pruned by timestamp keeps the old ones. Keyed by (uid, trade id) and applied
            # in both modes, the ledger would drop a fill on book B whenever book A had already used
            # the same id, losing it from volume, the maker/taker split, roundtrip volume and the
            # FIFO realized-PnL leg.
            _dedup_fills = getattr(getattr(self, 'engine', None), 'mode', 'simulation') == 'exchange'
            if not hasattr(self, '_volume_seen_tids'):
                self._volume_seen_tids = {}
            _seen_tids = self._volume_seen_tids

            for trade in trades:
                _tid = trade.get('i')
                if _dedup_fills and _tid is not None:
                    _seen_key = (uid_item, trade.get('b'), _tid)
                    if _seen_key in _seen_tids:
                        continue
                    _seen_tids[_seen_key] = sampled_timestamp
                # Check the required fields up front so one malformed notice costs that notice and
                # nothing more. A missing 'Tf' raised out of this whole function costs the
                # uid its trade volumes, realized PnL and roundtrip volume for the block, and the
                # same absence separately breaks metrics publishing in report.py, where the notice is
                # rebuilt with TradeEvent.model_construct and a missing key becomes a missing
                # ATTRIBUTE. Reported as the producer defect it is, never defaulted: a fabricated zero
                # fee would understate cost and corrupt PnL wherever fees are real.
                try:
                    notice_fee(trade, trade.get('Ma') == uid_item)
                except MissingNoticeField as exc:
                    bt.logging.error(f"PD: skipping malformed trade notice for UID {uid_item}: {exc}")
                    continue

                is_maker = trade['Ma'] == uid_item
                is_taker = trade['Ta'] == uid_item
                book_id = trade['b']

                # Update recent miner trades
                recent_miner_trades_uid.setdefault(book_id, [])
                # trade_event_from_wire, not a bare model_construct: the engine's integer close reason
                # must become the model's string form here, or the copy trips the serializer on save.
                if is_maker:
                    recent_miner_trades_uid[book_id].append([trade_event_from_wire(trade), "maker"])
                if is_taker:
                    recent_miner_trades_uid[book_id].append([trade_event_from_wire(trade), "taker"])
                if len(recent_miner_trades_uid[book_id]) > 5:
                    del recent_miner_trades_uid[book_id][:-5]

                if book_id not in trade_volumes_uid:
                    trade_volumes_uid[book_id] = {'total': {sampled_timestamp: 0.0}, 'maker': {sampled_timestamp: 0.0}, 'taker': {sampled_timestamp: 0.0}, 'self': {sampled_timestamp: 0.0}}
                book_volumes = trade_volumes_uid[book_id]
                trade_value = trade['q'] * trade['p']
                if book_id not in volume_deltas[uid_item]:
                    volume_deltas[uid_item][book_id] = {'total': 0.0, 'maker': 0.0, 'taker': 0.0, 'self': 0.0, 'fee': 0.0}

                book_volumes['total'][sampled_timestamp] += trade_value
                volume_deltas[uid_item][book_id]['total'] += trade_value

                if trade['Ma'] == trade['Ta'] or bound_to_own_coldkey(self, uid_item, trade['Ta'] if is_maker else trade['Ma']):
                    book_volumes['self'][sampled_timestamp] += trade_value
                    volume_deltas[uid_item][book_id]['self'] += trade_value
                elif is_maker:
                    book_volumes['maker'][sampled_timestamp] += trade_value
                    volume_deltas[uid_item][book_id]['maker'] += trade_value
                elif is_taker:
                    book_volumes['taker'][sampled_timestamp] += trade_value
                    volume_deltas[uid_item][book_id]['taker'] += trade_value

                uids_to_round.add(uid_item)

                # A SELF-TRADE IS POSITION-NEUTRAL, so it must not enter FIFO at all.
                #
                # The volume split above already routes Ma == Ta to the 'self' bucket, but the FIFO
                # block below it was unconditional. With Ma == Ta both is_maker and is_taker are true,
                # so `is_buy` evaluates True for EITHER value of s, and the notice books a directional
                # leg — fabricating realized PnL and roundtrip volume from a trade in which the miner
                # was both sides and its position did not move. Both feed scoring.
                #
                # No such notice can arrive today: the sim instruction model omits STP.NO_STP from its
                # Literal so a sim self-match is always cancelled, and in exchange mode
                # resolve_trade_roles refuses to name the same uid on both sides. This is defence
                # against that invariant changing, not a fix for a live path. It is cheap and it is
                # the correct accounting either way. Raised by code review, which noted the
                # NO_STP justification in query.py leans on a protection that covers volume only.
                if trade['Ma'] is not None and trade['Ma'] == trade['Ta']:
                    continue

                # FIFO Matching: Calculate realized P&L and round-trip volume
                quantity = trade['q']
                price = trade['p']
                side = trade['s']
                is_buy = (is_taker and side == 0) or (is_maker and side == 1)
                fee = notice_fee(trade, is_maker)
                volume_deltas[uid_item][book_id]['fee'] += fee

                realized_pnl, roundtrip_volume = match_trade_fifo(
                    self, uid_item, book_id, is_buy, quantity, price, fee, timestamp
                )

                if realized_pnl != 0.0:
                    if uid_item not in realized_pnl_updates:
                        realized_pnl_updates[uid_item] = {}
                    if timestamp not in realized_pnl_updates[uid_item]:
                        realized_pnl_updates[uid_item][timestamp] = {}
                    if book_id not in realized_pnl_updates[uid_item][timestamp]:
                        realized_pnl_updates[uid_item][timestamp][book_id] = 0.0
                    realized_pnl_updates[uid_item][timestamp][book_id] += realized_pnl

                if roundtrip_volume > 0:
                    roundtrip_value = roundtrip_volume * price
                    if uid_item not in roundtrip_volume_updates:
                        roundtrip_volume_updates[uid_item] = {}
                    if sampled_timestamp not in roundtrip_volume_updates[uid_item]:
                        roundtrip_volume_updates[uid_item][sampled_timestamp] = {}
                    if book_id not in roundtrip_volume_updates[uid_item][sampled_timestamp]:
                        roundtrip_volume_updates[uid_item][sampled_timestamp][book_id] = 0.0
                    roundtrip_volume_updates[uid_item][sampled_timestamp][book_id] += roundtrip_value

            for book_id, deltas in volume_deltas[uid_item].items():
                self.volume_sums[uid_item][book_id] = self.volume_sums[uid_item].get(book_id, 0.0) + deltas['total']
                self.maker_volume_sums[uid_item][book_id] = self.maker_volume_sums[uid_item].get(book_id, 0.0) + deltas['maker']
                self.taker_volume_sums[uid_item][book_id] = self.taker_volume_sums[uid_item].get(book_id, 0.0) + deltas['taker']
                self.self_volume_sums[uid_item][book_id] = self.self_volume_sums[uid_item].get(book_id, 0.0) + deltas['self']
                self.fee_sums[uid_item][book_id] = self.fee_sums[uid_item].get(book_id, 0.0) + deltas['fee']
    # Initialize zero P&L for timestamps with no trades

def bound_to_own_coldkey(self, uid, other):
    """Whether the fill's other side is a wallet bound to the uid's own coldkey: a bound trader id whose
    coldkey, from the map the exchange rebuilds each round (trader_coldkeys), is the uid's in the metagraph's list
    (uid_coldkeys). A miner's fills against its own bound wallet are its self volume, as fills between its own uids
    are. False off the exchange, for a miner's uid on the other side, and
    where either map is missing."""
    try:
        other = int(other)
    except (TypeError, ValueError):
        return False
    from taos.im.validator.ranges import is_bound_trader
    if not is_bound_trader(other):
        return False
    traders = getattr(self, 'trader_coldkeys', None) or {}
    uids = getattr(self, 'uid_coldkeys', None) or []
    ck = traders.get(other) or traders.get(str(other))
    try:
        own = uids[int(uid)] if 0 <= int(uid) < len(uids) else None
    except (TypeError, ValueError):
        return False
    return bool(ck) and bool(own) and str(ck) == str(own)


def _process_uid_trade_volumes(self, uid_item, books, accounts, notices, timestamp, sampled_timestamp, should_prune, volume_prune_threshold, volume_decimals, volume_deltas, realized_pnl_updates, roundtrip_volume_updates, uids_to_round, best=None, bands=None, mids=None, prof=None, legs_due=True, legs_weight=1):
    """Per-UID trade-volume / FIFO-PnL / inventory processing.

    Pure extraction of the per-UID loop body of update_trade_volumes; logic
    unchanged. Shared accumulators (volume_deltas, realized_pnl_updates,
    roundtrip_volume_updates, uids_to_round) are mutated in place by reference.
    prof: the state's accounting profile, given the order legs' and the inventory's time and the entries and orders
    read. legs_due, legs_weight: per_entry_legs_due's answer; off it, the inventory's value and the order legs wait,
    and a new account's starting balances are still taken.
    """
    from taos.im.utils.reward import get_inventory_value
    # Initialize trade volumes structure if needed
    if uid_item not in self.trade_volumes:
        self.trade_volumes[uid_item] = {
            book_id: {'total': {}, 'maker': {}, 'taker': {}, 'self': {}}
            for book_id in books.keys()
        }
    trade_volumes_uid = self.trade_volumes[uid_item]

    # Prune old volumes and update sums
    if should_prune:
        for book_id, role_trades in trade_volumes_uid.items():
            for role, trades in role_trades.items():
                if not trades:
                    continue
                old_count = len(trades)
                pruned = {t: v for t, v in trades.items() if t >= volume_prune_threshold}
                if len(pruned) < old_count:
                    pruned_volume = sum(v for t, v in trades.items() if t < volume_prune_threshold)
                    if pruned_volume > 0:
                        if role == 'total':
                            self.volume_sums[uid_item][book_id] = max(0.0, self.volume_sums[uid_item][book_id] - pruned_volume)
                        elif role == 'maker':
                            self.maker_volume_sums[uid_item][book_id] = max(0.0, self.maker_volume_sums[uid_item][book_id] - pruned_volume)
                        elif role == 'taker':
                            self.taker_volume_sums[uid_item][book_id] = max(0.0, self.taker_volume_sums[uid_item][book_id] - pruned_volume)
                        elif role == 'self':
                            self.self_volume_sums[uid_item][book_id] = max(0.0, self.self_volume_sums[uid_item][book_id] - pruned_volume)
                        uids_to_round.add(uid_item)
                    trade_volumes_uid[book_id][role] = pruned

    # Initialize sampled timestamp entries, once a sampling interval for a uid whose volumes have not changed: every
    # writer of a uid's volumes replaces them whole (a reset, a load, a run change, a defragment) or moves them (a
    # benchmark's new uid), and a book stripped at a layout change is dropped from them, so the same object, holding
    # every book of the state, with this interval's slot on the first, has every slot this loop would create.
    slot_cache = getattr(self, '_slot_cache', None)
    if slot_cache is None:
        slot_cache = self._slot_cache = {}
    _first = next(iter(books), None)
    _c = slot_cache.get(uid_item)
    if not (_c is not None and _c[0] == sampled_timestamp and _c[1] is trade_volumes_uid
            and books.keys() <= trade_volumes_uid.keys()
            and (_first is None or sampled_timestamp in trade_volumes_uid[_first]['total'])):
        for book_id in books.keys():
            if book_id not in trade_volumes_uid:
                trade_volumes_uid[book_id] = {'total': {}, 'maker': {}, 'taker': {}, 'self': {}}
            book_trade_volumes = trade_volumes_uid[book_id]
            if sampled_timestamp not in book_trade_volumes['total']:
                book_trade_volumes['total'][sampled_timestamp] = 0.0
                book_trade_volumes['maker'][sampled_timestamp] = 0.0
                book_trade_volumes['taker'][sampled_timestamp] = 0.0
                book_trade_volumes['self'][sampled_timestamp] = 0.0
        slot_cache[uid_item] = (sampled_timestamp, trade_volumes_uid)

    # Process trade notices
    _process_uid_notices(self, uid_item, notices, timestamp, sampled_timestamp, trade_volumes_uid, volume_deltas, realized_pnl_updates, roundtrip_volume_updates, uids_to_round)
    if timestamp not in self.realized_pnl_history[uid_item]:
        self.realized_pnl_history[uid_item][timestamp] = {}

    # Update inventory history
    if uid_item in accounts:
        _t = time.perf_counter()
        initial_balances_uid = self.initial_balances[uid_item]
        accounts_uid = accounts[uid_item]

        # A new account's starting balances, taken when it is first seen. Once taken for every account the uid holds
        # they stay, until a writer replaces the uid's balances whole (a reset, a load, a run change) or moves them
        # (a benchmark's new uid; a reset's entries for every book wait unfilled until the uid holds an account there):
        # the same object, every account the uid holds now among the books this pass filled in it, needs no pass.
        ib_cache = getattr(self, '_ib_cache', None)
        if ib_cache is None:
            ib_cache = self._ib_cache = {}
        _ic = ib_cache.get(uid_item)
        if not (_ic is not None and _ic[0] is initial_balances_uid and accounts_uid.keys() <= _ic[1]):
            for bookId, account in accounts_uid.items():
                if bookId not in initial_balances_uid:
                    initial_balances_uid[bookId] = {'BASE': None, 'QUOTE': None, 'WEALTH': None}
                initial_balance_book = initial_balances_uid[bookId]
                if initial_balance_book['BASE'] is None:
                    initial_balance_book['BASE'] = account.get('BASE', (account.get('bb') or {}).get('t', 0.0))
                if initial_balance_book['QUOTE'] is None:
                    initial_balance_book['QUOTE'] = account.get('QUOTE', (account.get('qb') or {}).get('t', 0.0))
                if initial_balance_book['WEALTH'] is None:
                    initial_balance_book['WEALTH'] = account['WEALTH'] if 'WEALTH' in account else get_inventory_value(account, books[bookId])
            filled = frozenset(accounts_uid)
            if _ic is not None and _ic[0] is initial_balances_uid:
                filled |= _ic[1]
            ib_cache[uid_item] = (initial_balances_uid, filled)

        if not legs_due:
            current_inventory = None
        elif mids is not None:
            current_inventory = {
                book_id: (accounts_uid[book_id]['WEALTH'] if 'WEALTH' in accounts_uid[book_id] else _value_at(accounts_uid[book_id], mids[book_id])) - initial_balances_uid[book_id]['WEALTH']
                for book_id in books
                if book_id in accounts_uid
            }
        else:
            current_inventory = {
                book_id: (accounts_uid[book_id]['WEALTH'] if 'WEALTH' in accounts_uid[book_id] else get_inventory_value(accounts_uid[book_id], book)) - initial_balances_uid[book_id]['WEALTH']
                for book_id, book in books.items()
                if book_id in accounts_uid
            }
        if prof is not None:
            prof['inventory'] += time.perf_counter() - _t
            prof['entries'] += len(accounts_uid)
        _ab, _cj = hasattr(self, 'debeta_at_best'), hasattr(self, 'debeta_conj')
        if legs_due and (_ab or _cj):
            _t = time.perf_counter()
            _read = accumulate_order_legs(self, uid_item, books, accounts_uid, self._conj_dt if _cj else 0.0,
                                          ts=sampled_timestamp, best=best, bands=bands, at_best=_ab, conj=_cj,
                                          weight=legs_weight)
            if prof is not None:
                prof['legs'] += time.perf_counter() - _t
                prof['orders'] += _read or 0
    else:
        current_inventory = {book_id: 0.0 for book_id in books}
    if not legs_due:
        return
    # The first, the previous and the newest entry, whether or not the uid has an account this update.
    hist = self.inventory_history.setdefault(uid_item, {})
    if len(hist) < 2:
        hist[timestamp] = current_inventory
    else:
        timestamps = sorted(hist.keys())
        self.inventory_history[uid_item] = {
            timestamps[0]: hist[timestamps[0]],
            timestamps[-1]: hist[timestamps[-1]],
            timestamp: current_inventory
        }
    # ONE QUOTE BALANCE IS SHARED BY EVERY BOOK ON THE EXCHANGE, so each book's inventory value carries every move of
    # it. The balance at each kept timestamp lets the report count that move once (report.exchange_inventory); the
    # history scoring reads is unchanged. Spot accounts carry no quote loan or collateral.
    _sim = getattr(self, 'simulation', None)
    if _sim is not None and not hasattr(_sim, 'block_count') and uid_item in accounts and accounts[uid_item]:
        _acct = next(iter(accounts[uid_item].values()))
        _q = (_acct.get('qb') or {}).get('t', 0.0) - _acct.get('ql', 0.0) + _acct.get('qc', 0.0)
        _rec = getattr(self, 'inventory_quote', None)
        if _rec is None:
            _rec = self.inventory_quote = {}
        _kept = self.inventory_history[uid_item]
        _rec[uid_item] = {ts: q for ts, q in (_rec.get(uid_item) or {}).items() if ts in _kept}
        _rec[uid_item][timestamp] = _q


# A forward jump of this many states or more is a resume or downtime, not states missed in a running stream.
SKIP_RUN_LIMIT = 60


def note_state_order(self, timestamp) -> bool:
    """Whether a simulation state is new to the accounting. The state accounted last, handed again, is not: it counts
    in _states_repeated. A forward gap of fewer than SKIP_RUN_LIMIT states inside a run counts the states never seen in
    _states_skipped; the first state, a run change (the clock falls) and a longer jump count nothing. Both counters
    are published as gauges (history_clock_health): a validator answering one state behind
    the engine is handed a state twice and never sees the next."""
    last = getattr(self, '_last_accounted_ts', None)
    repeated = getattr(self, '_states_repeated', 0)
    skipped = getattr(self, '_states_skipped', 0)
    if timestamp == last:
        self._states_repeated, self._states_skipped = repeated + 1, skipped
        return False
    step = int(getattr(getattr(self, 'simulation', None), 'publish_interval', 0) or 0)
    if last is not None and step > 0 and timestamp > last:
        gap = (timestamp - last) // step
        if 1 < gap < SKIP_RUN_LIMIT:
            skipped += gap - 1
    self._states_repeated, self._states_skipped = repeated, skipped
    self._last_accounted_ts = timestamp
    return True


def update_trade_volumes(self: Validator, state: MarketSimulationStateUpdate):
    """
    Updates and maintains all trade volume tracking and position accounting structures.

    This function processes raw trade events from the simulator state and updates
    the following per-UID per-book time series:

    **Volume Tracking:**
    • **total** — total traded notional value
    • **maker** — maker-side volume
    • **taker** — taker-side volume
    • **self** — trades where maker == taker
    • **roundtrip_volumes** — volume from completed round-trip trades (open + close)
    • **volume_sums** / **maker_volume_sums** / **taker_volume_sums** / **self_volume_sums** / **roundtrip_volume_sums**

    **Position Accounting (FIFO):**
    • **open_positions** — tracks open long/short positions with (timestamp, quantity, price, fee)
    • **realized_pnl_history** — realized profit/loss from closed positions (fee-adjusted)
    • Matches trades via FIFO to calculate realized P&L and round-trip volume

    **Inventory & History:**
    • **inventory_history** — mark-to-market inventory value changes over time
    • **recent_trades** — rolling buffer of last 25 trades per book
    • **recent_miner_trades** — rolling buffer of last 5 trades per miner per book
    • **initial_balances** — baseline balances for inventory value calculations

    **Operations:**
    • Samples volume at aligned timestamps (trade_volume_sampling_interval)
    • Prunes old volume entries outside assessment window (trade_volume_assessment_period)
    • Prunes old inventory and realized P&L history outside Kappa lookback window
    • Batch processes updates for performance (deferred rounding)
    • Ensures all nested structures are initialized dynamically

    Args:
        state (MarketSimulationStateUpdate):
            Full simulation tick state containing books, accounts, and notices.

    Returns:
        None

    Raises:
        Logs errors when UID-level processing fails but continues processing remaining UIDs.
    """
    total_start = time.time()
    _w0, _c0 = time.perf_counter(), time.thread_time()
    prof = dict.fromkeys(("books", "prune", "uids", "legs", "inventory", "post"), 0.0)
    prof["entries"] = prof["orders"] = 0

    books = state.books
    timestamp = state.timestamp
    accounts = state.accounts
    notices = state.notices

    # A simulation state handled twice is accounted once. On a stale queue frame the engine reads whatever shared
    # memory holds, which can be the state it handled last. Nothing in the simulation dedupes a fill, so a repeat
    # would count every fill again, and the scoring child, which drops a repeat of its INIT base, would then
    # disagree with main. The exchange dedupes by trade id and is left as it was.
    if getattr(getattr(self, 'engine', None), 'mode', 'simulation') != 'exchange':
        if not note_state_order(self, timestamp):
            bt.logging.warning(f"State at ts={timestamp} repeats the last accounted state; its fills are counted once.")
            return

    volume_decimals = self.simulation.volumeDecimals

    sampled_timestamp = (timestamp // self.config.scoring.activity.trade_volume_sampling_interval) * self.config.scoring.activity.trade_volume_sampling_interval

    if not hasattr(self, '_last_prune_timestamp'):
        self._last_prune_timestamp = None

    # The prune runs when the state clock crosses a minute: the same state for every process reading the stream
    # (main and the scoring child, whatever moment each was anchored at), so a parity read between them never sees
    # one side trimmed and the other not. A process's first state always prunes.
    prune_interval = 60_000_000_000
    if self._last_prune_timestamp:
        should_prune = timestamp // prune_interval > self._last_prune_timestamp // prune_interval
    else:
        should_prune = True
    if should_prune:
        self._last_prune_timestamp = timestamp
        bt.logging.info(f"Pruning at step {self.step} (timestamp {timestamp})")
    volume_prune_threshold = timestamp - self.config.scoring.activity.trade_volume_assessment_period

    # De-beta (P8) making + drift-strip skill inputs: accumulated over the ordered per-book fill
    # stream, carried across publish batches. ALWAYS ON since scoring.debeta.weight replaced the
    # enabled boolean: the decomposition is published at every weight (0 = legacy emissions with
    # full visibility), so the accumulators can never silently go dark behind a flag.
    _debeta_on = True
    if _debeta_on:
        # Running SUMS (what the score reads).
        for _name in ('capture_buy_sums', 'capture_sell_sums', 'realized_buy_sums', 'realized_sell_sums', 'debeta_mtm', 'debeta_invsum',
                      'debeta_heldn', 'debeta_heldinv', 'debeta_helddrift', 'debeta_notional',
                      'capture_taker_buy_sums', 'capture_taker_sell_sums'):
            if not hasattr(self, _name):
                setattr(self, _name, defaultdict(lambda: defaultdict(float)))
        if not hasattr(self, 'debeta_inv'):
            self.debeta_inv = defaultdict(lambda: defaultdict(float))  # STATE (carried, re-based at boundary)
        if not hasattr(self, 'debeta_pending_inv'):
            self.debeta_pending_inv = {}  # STATE {book: [(release_ts, uid, signed_qty)]}: block fills not yet marked
        if not hasattr(self, 'debeta_block_hist'):
            self.debeta_block_hist = {}  # STATE {"coldkey|side": [[clock_ns, [uids], notional]]}: the burst window's groups
        for _name in ('debeta_invn', 'debeta_pfirst', 'debeta_plast', 'debeta_drift'):
            if not hasattr(self, _name):
                setattr(self, _name, {})  # invn/drift running (per book); pfirst/plast STATE
        init_otr_state(self)
        if not hasattr(self, 'debeta_mark_state'):
            self.debeta_mark_state = {}  # STATE (M1 rolling settlement-mark window; re-based at boundary, not persisted)
        init_alt_mark_state(self)
        init_liquidity_state(self)
        init_conjunction_state(self)
        if not hasattr(self, 'debeta_capture_mid'):
            # STATE {book: rolling print window + pending fills}: carries the capture mid ACROSS
            # state updates (median 4 prints/update live, so a batch-local mid degrades to the batch
            # mean 91% of the time). Bounded (<= W pending + 2W+1 prices per book); drained at the
            # sim boundary, not persisted.
            self.debeta_capture_mid = {}
        _debeta_cfg = getattr(self.config.scoring, 'debeta', None)
        _mark_mode = str(debeta_dial(_debeta_cfg, 'mark_mode'))
        _mark_window = int(debeta_dial(_debeta_cfg, 'mark_window'))
        _mark_floor_k = float(debeta_dial(_debeta_cfg, 'mark_floor_k') or 0.0)
        _mark_alt = str(debeta_dial(_debeta_cfg, 'mark_mode_alt'))
        _mark_closeout = str(debeta_dial(_debeta_cfg, 'mark_closeout'))
        # the fill charge: a taker fill pays its price against the mark at the fill, under both marks
        _fill_charge = str(debeta_dial(_debeta_cfg, 'fill_charge'))
        _charge_ref = str(debeta_dial(_debeta_cfg, 'charge_ref'))
        # realized spread: the horizon a fill is marked at, sim seconds; accumulated at every making_basis
        _realized_ns = int(float(debeta_dial(_debeta_cfg, 'making_horizon_s')) * 1e9)
        # fee-aware making (0.6.4): the share of each maker fee netted from the maker's captured and realized spread
        _fee_w = float(debeta_dial(_debeta_cfg, 'making_fee_weight'))
        _skill_fee_w = float(debeta_dial(_debeta_cfg, 'skill_fee_weight'))
        # capture mid votes (0.6.4): 1 lets only background-sided prints vote in a fill's capture mid
        _market_votes = bool(int(debeta_dial(_debeta_cfg, 'capture_market_votes')))
        _capture_w = _centered_window(self)
        if not hasattr(self, 'debeta_cp'):
            self.debeta_cp = {}  # {maker_uid: {taker_uid: vol}} for P11 (running sum)
            self.debeta_cpc = {}  # {class: {maker_uid: {taker_uid: vol}}}: the same rows per asset class
            self.debeta_cpc_hist = {}  # {class: {maker_uid: {taker_uid: {ts: vol}}}}
        # Timestamped HISTORIES ({...:{sampled_ts: incr}}) so every sum can be live-pruned + shifted at a
        # sim boundary exactly like trade_volumes. Invariant: running == sum(history within window).
        for _name in ('debeta_capbuy_hist', 'debeta_capsell_hist', 'debeta_realbuy_hist', 'debeta_realsell_hist', 'debeta_mtm_hist',
                      'debeta_invsum_hist', 'debeta_invn_hist', 'debeta_drift_hist', 'debeta_cp_hist',
                      'debeta_heldn_hist', 'debeta_heldinv_hist', 'debeta_helddrift_hist', 'debeta_notional_hist',
                      'debeta_captkbuy_hist', 'debeta_captksell_hist', 'debeta_msg_hist', 'debeta_fill_hist',
                      'debeta_dusttake_hist', 'debeta_dustmake_hist'):
            if not hasattr(self, _name):
                setattr(self, _name, {})

    # De-beta fill SOURCE: sim reads the book 't' events; exchange reads the ET settled-fill notices
    # (correct aggressor=taker role; AMM/pool fills reach de-beta only here), deduped by trade id and
    # built once. Stays under the _debeta_on gate, so the OFF and sim paths are byte-identical.
    _debeta_exchange = _debeta_on and getattr(getattr(self, 'engine', None), 'mode', 'simulation') == 'exchange'
    _et_batches = {}
    # the per-state fee check's counts, {"total": since the start, "state": this state} (snapshotted)
    _fee_check = getattr(self, 'capture_fee_check', None)
    if _fee_check is None:
        _fee_check = self.capture_fee_check = {}
    _fee_check['state'] = 0
    if _debeta_exchange:
        if not hasattr(self, '_debeta_seen_tids'):
            self._debeta_seen_tids = {}  # {trade_id: ts} carried + windowed-pruned; redelivery dedupe
        _et_batches = et_book_batches(notices, self._debeta_seen_tids, sampled_timestamp)

    # the synchronous-block rule (0.6.9): the block is read over every book's fills of this state before the books
    # are accumulated, so a member's fills in every book defer together
    _block_uids = {}
    _block_netting = str(debeta_dial(_debeta_cfg, 'block_netting') or 'none')
    _block_window_ns = 0
    if _debeta_on and int(debeta_dial(_debeta_cfg, 'block_min_uids') or 0) > 0:
        # the uid to coldkey list main sets at each metagraph sync and the INIT ships to the scoring service
        _ck_list = getattr(self, 'uid_coldkeys', None)
        if isinstance(_ck_list, (list, tuple)) and _ck_list:
            _de_pre = {}
            for _b, _bk in books.items():
                _raw = _et_batches.get(_b, []) if _debeta_exchange else [e for e in _bk.get('e', []) if e['y'] == 't']
                _de_pre[_b] = [x for x in map(fee_complete_sides, _raw) if x is not None]
            _burst_ns = int(float(debeta_dial(_debeta_cfg, 'block_window_s') or 0.0) * 1e9)
            _block_uids = block_uids_in(_de_pre, lambda u: _ck_list[u] if 0 <= u < len(_ck_list) else None,
                                        int(debeta_dial(_debeta_cfg, 'block_min_uids')),
                                        float(debeta_dial(_debeta_cfg, 'block_min_notional') or 0.0),
                                        history=self.debeta_block_hist if _burst_ns > 0 else None,
                                        now_ns=timestamp, window_ns=_burst_ns)
            _block_window_ns = int(float(debeta_dial(_debeta_cfg, 'block_impact_window_s')) * 1e9)
    _taker_window_ns = int(float(debeta_dial(_debeta_cfg, 'taker_impact_window_s') or 0.0) * 1e9) if _debeta_on else 0
    _t = time.perf_counter()
    _legs_due, _legs_weight = per_entry_legs_due(self, timestamp)
    prof["due"] = int(_legs_due)
    # the conjunction's interval runs from the legs' last run, so presence and the farm are weighted by it
    _conj_dt = conjunction_interval(self, timestamp) if (_debeta_on and _legs_due) else 0.0
    self._conj_dt = _conj_dt
    # the fills applied this state per uid and book, shipped with the parity vectors
    self._fills_applied_last = {}
    for bookId, book in books.items():
        trades = [event for event in book.get('e', []) if event['y'] == 't']
        if _debeta_on:
            conjunction_book_refs(self, bookId, book, trades, ts=timestamp)
            # sim: the book 't' events; exchange: the ET batch for this book (same accumulators). Never
            # both, so a fill is not double-counted between the parallel 't' copy and the ET notice.
            de_trades = _et_batches.get(bookId, []) if _debeta_exchange else trades
            de_trades = [x for x in map(fee_complete_sides, de_trades) if x is not None]
            if de_trades and not _debeta_exchange:
                _bad = capture_fee_disagreements(bookId, de_trades, notices)
                if _bad:
                    _fee_check['total'] = _fee_check.get('total', 0) + _bad
                    _fee_check['state'] = _fee_check.get('state', 0) + _bad
                    bt.logging.warning(f"Book {bookId}: {_bad} booked fill side(s) disagree with their notice's fee (fee check)")
            if de_trades:
                _dust_fills = {}
                accumulate_book_capture(
                    self.capture_buy_sums, self.capture_sell_sums, bookId, de_trades, _capture_w,
                    buy_hist=self.debeta_capbuy_hist, sell_hist=self.debeta_capsell_hist,
                    ts=sampled_timestamp, mid_state=self.debeta_capture_mid,
                    real_buy_sums=self.realized_buy_sums, real_sell_sums=self.realized_sell_sums,
                    real_buy_hist=self.debeta_realbuy_hist, real_sell_hist=self.debeta_realsell_hist,
                    horizon_ns=_realized_ns, now_ns=timestamp,
                    min_size=_min_order_size(self, bookId), fee_weight=_fee_w, market_votes=_market_votes,
                    taker=(self.capture_taker_buy_sums, self.capture_taker_sell_sums, self.debeta_captkbuy_hist, self.debeta_captksell_hist),
                    dust_out=_dust_fills,
                )
                # the fills under their floor, counted for their takers and makers over the making window
                for _u, _d in _dust_fills.items():
                    note_otr(self, _u, "dust_take", sampled_timestamp, _d["takes"])
                    note_otr(self, _u, "dust_make", sampled_timestamp, _d["makes"])
                accumulate_book_mtm(
                    self.debeta_mtm, self.debeta_invsum, self.debeta_invn, self.debeta_inv,
                    self.debeta_pfirst, self.debeta_plast, bookId, de_trades,
                    mtm_hist=self.debeta_mtm_hist, invsum_hist=self.debeta_invsum_hist,
                    invn_hist=self.debeta_invn_hist, drift=self.debeta_drift,
                    drift_hist=self.debeta_drift_hist, ts=sampled_timestamp,
                    mark_state=self.debeta_mark_state, mark_mode=_mark_mode,
                    mark_window=_mark_window,
                    mark_mid=mark_mid(self, book, bookId, _mark_floor_k) if _mark_mode == 'mid' else None,
                    fill_charge=_fill_charge,
                    charge_ref=_charge_ref,
                    block_uids=_block_uids, impact_window_ns=_block_window_ns, taker_window_ns=_taker_window_ns,
                    clock_ns=timestamp,
                    net_pending=(_block_netting == 'opening'),
                    pending=(self.debeta_pending_inv if (_block_uids or _taker_window_ns or self.debeta_pending_inv)
                             else None),
                    heldn=self.debeta_heldn, heldinv=self.debeta_heldinv, helddrift=self.debeta_helddrift,
                    notional=self.debeta_notional, heldn_hist=self.debeta_heldn_hist,
                    heldinv_hist=self.debeta_heldinv_hist, helddrift_hist=self.debeta_helddrift_hist,
                    notional_hist=self.debeta_notional_hist, taker_fee_weight=_skill_fee_w,
                )
                if _mark_alt not in ('none', _mark_mode):
                    accumulate_alt_mark(self, bookId, de_trades, book, _mark_alt, _mark_window, ts=sampled_timestamp,
                                        fill_charge=_fill_charge, charge_ref=_charge_ref, mark_floor_k=_mark_floor_k,
                                          taker_fee_weight=_skill_fee_w)
                if _mark_closeout != 'off':
                    if not hasattr(self, 'debeta_mtm_co'):
                        init_closeout_mark_state(self)
                    accumulate_closeout_mark(self, bookId, de_trades, book, _mark_floor_k, ts=sampled_timestamp,
                                             fill_charge=_fill_charge, charge_ref=_charge_ref,
                                             taker_fee_weight=_skill_fee_w)
                accumulate_maker_notional(self, bookId, de_trades, ts=sampled_timestamp)
                for _u, _e in fills_applied(de_trades).items():
                    self._fills_applied_last.setdefault(_u, {})[bookId] = _e
                accumulate_counterparty_rows(self, bookId, de_trades, ts=sampled_timestamp)  # P11, pooled and per class
        if trades:
            if bookId not in self.recent_trades:
                self.recent_trades[bookId] = []
            recent_trades_book = self.recent_trades[bookId]
            recent_trades_book.extend([
                TradeInfo.model_construct(
                    **{k: v for k, v in t.items() if k not in ('Ti', 'Ta', 'Mi', 'Ma', 'i', 'Tf', 'Mf')},
                    i  = t.get('i',  0),
                    Ti = t.get('Ti', 0),
                    Ta = t.get('Ta', -1),
                    Mi = t.get('Mi', 0),
                    Ma = t.get('Ma', -1),
                    Tf = t.get('Tf', None),
                    Mf = t.get('Mf', None),
                )
                for t in trades
            ])
            del recent_trades_book[:-25]

    if _debeta_on:
        accumulate_conjunction_farm(self, books, dt=_conj_dt, ts=sampled_timestamp)

    # A book with no fills this update never reaches accumulate_book_capture, so drain its stale
    # pending capture fills here (bounded lag: a fill waits at most CAPTURE_FLUSH_NS for its
    # forward window, then finalizes truncated).
    if _debeta_on and getattr(self, 'debeta_capture_mid', None):
        flush_capture_state(self.debeta_capture_mid, self.capture_buy_sums, self.capture_sell_sums,
                            _capture_w, buy_hist=self.debeta_capbuy_hist,
                            sell_hist=self.debeta_capsell_hist, ts=sampled_timestamp,
                            real_buy_sums=self.realized_buy_sums, real_sell_sums=self.realized_sell_sums,
                            real_buy_hist=self.debeta_realbuy_hist, real_sell_hist=self.debeta_realsell_hist,
                            horizon_ns=_realized_ns, now_ns=timestamp, fee_weight=_fee_w,
                            taker=(self.capture_taker_buy_sums, self.capture_taker_sell_sums, self.debeta_captkbuy_hist, self.debeta_captksell_hist),)
    prof["books"] = time.perf_counter() - _t
    _t = time.perf_counter()

    # De-beta live prune. BOTH legs share ONE window, the kappa lookback. Pruning making on the
    # 24h volume-assessment window, each leg inheriting the retention of the legacy leg it
    # replaced, splits them; de-beta replaces both, so that split is an artifact of implementation. It also
    # pointed the wrong way: making alignment against two-sidedness falls monotonically as the
    # window lengthens (measured 23 windows, all sliding positions: +0.175 at 2h to +0.067 at 24h),
    # because over a long window a directional miner accumulates offsetting flow across time and
    # presents as balanced. Subtracts pruned mass from the running sums so
    # running == sum(history within window).
    if _debeta_on and should_prune:
        _debeta_prune_threshold = timestamp - self.config.scoring.kappa.lookback
        prune_hist_2level(self.debeta_capbuy_hist, self.capture_buy_sums, _debeta_prune_threshold)
        prune_hist_2level(self.debeta_capsell_hist, self.capture_sell_sums, _debeta_prune_threshold)
        prune_hist_2level(self.debeta_realbuy_hist, self.realized_buy_sums, _debeta_prune_threshold)
        prune_hist_2level(self.debeta_realsell_hist, self.realized_sell_sums, _debeta_prune_threshold)
        prune_hist_2level(self.debeta_captkbuy_hist, self.capture_taker_buy_sums, _debeta_prune_threshold)
        prune_hist_2level(self.debeta_captksell_hist, self.capture_taker_sell_sums, _debeta_prune_threshold)
        prune_hist_2level(self.debeta_cp_hist, self.debeta_cp, _debeta_prune_threshold)
        for _c, _h in (getattr(self, 'debeta_cpc_hist', None) or {}).items():
            prune_hist_2level(_h, self.debeta_cpc.setdefault(_c, {}), _debeta_prune_threshold)
        prune_hist_2level(self.debeta_mtm_hist, self.debeta_mtm, _debeta_prune_threshold)
        prune_hist_2level(self.debeta_invsum_hist, self.debeta_invsum, _debeta_prune_threshold)
        prune_hist_2level(self.debeta_heldn_hist, self.debeta_heldn, _debeta_prune_threshold)
        prune_hist_2level(self.debeta_heldinv_hist, self.debeta_heldinv, _debeta_prune_threshold)
        prune_hist_2level(self.debeta_helddrift_hist, self.debeta_helddrift, _debeta_prune_threshold)
        prune_hist_2level(self.debeta_notional_hist, self.debeta_notional, _debeta_prune_threshold)
        prune_hist_1level(self.debeta_invn_hist, self.debeta_invn, _debeta_prune_threshold)
        prune_hist_1level(self.debeta_drift_hist, self.debeta_drift, _debeta_prune_threshold)
        if getattr(self, 'debeta_msg_hist', None) is not None:
            prune_hist_1level(self.debeta_msg_hist, self.debeta_msgs, _debeta_prune_threshold)
            prune_hist_1level(self.debeta_fill_hist, self.debeta_fills, _debeta_prune_threshold)
        if getattr(self, 'debeta_dusttake_hist', None) is not None:
            prune_hist_1level(self.debeta_dusttake_hist, self.debeta_dusttakes, _debeta_prune_threshold)
            prune_hist_1level(self.debeta_dustmake_hist, self.debeta_dustmakes, _debeta_prune_threshold)
        if hasattr(self, 'debeta_mtm_alt_hist'):
            prune_hist_2level(self.debeta_mtm_alt_hist, self.debeta_mtm_alt, _debeta_prune_threshold)
            prune_hist_2level(self.debeta_invsum_alt_hist, self.debeta_invsum_alt, _debeta_prune_threshold)
            prune_hist_1level(self.debeta_invn_alt_hist, self.debeta_invn_alt, _debeta_prune_threshold)
            prune_hist_1level(self.debeta_drift_alt_hist, self.debeta_drift_alt, _debeta_prune_threshold)
        if hasattr(self, 'debeta_mtm_co_hist'):
            prune_hist_2level(self.debeta_mtm_co_hist, self.debeta_mtm_co, _debeta_prune_threshold)
            prune_hist_2level(self.debeta_invsum_co_hist, self.debeta_invsum_co, _debeta_prune_threshold)
            prune_hist_1level(self.debeta_invn_co_hist, self.debeta_invn_co, _debeta_prune_threshold)
            prune_hist_1level(self.debeta_drift_co_hist, self.debeta_drift_co, _debeta_prune_threshold)
        if hasattr(self, 'debeta_at_best_hist'):
            prune_hist_2level(self.debeta_maker_buy_notional_hist, self.debeta_maker_buy_notional, _debeta_prune_threshold)
            prune_hist_2level(self.debeta_maker_sell_notional_hist, self.debeta_maker_sell_notional, _debeta_prune_threshold)
            prune_hist_2level(self.debeta_at_best_hist, self.debeta_at_best, _debeta_prune_threshold)
            prune_hist_2level(self.debeta_best_size_hist, self.debeta_best_size, _debeta_prune_threshold)
        if hasattr(self, 'debeta_conj_hist'):
            prune_hist_2level(self.debeta_conj_hist, self.debeta_conj, _debeta_prune_threshold)
            prune_hist_1level(self.debeta_conj_farm_hist, self.debeta_conj_farm, _debeta_prune_threshold)
        if hasattr(self, '_debeta_seen_tids'):  # bound the exchange dedup ledger to the same window
            self._debeta_seen_tids = {k: v for k, v in self._debeta_seen_tids.items()
                                      if v >= _debeta_prune_threshold}
        if hasattr(self, '_volume_seen_tids'):  # same, for the volume/PnL dedup ledger
            self._volume_seen_tids = {k: v for k, v in self._volume_seen_tids.items()
                                      if v >= volume_prune_threshold}

    prof["prune"] = time.perf_counter() - _t
    _t = time.perf_counter()
    volume_deltas = {}
    realized_pnl_updates = {}
    roundtrip_volume_updates = {}
    uids_to_round = set()

    # each book's touch, conjunction band and mid, once a state: the books loop above has updated the references the
    # bands read, and nothing in the uid loop changes them. If any book's touch cannot be read, the whole state uses
    # the per-uid path, where only the uids holding that book fail
    try:
        _best, _bands, _mids = _per_book_touch(self, books, _debeta_on) if _legs_due else (None, None, None)
    except Exception:
        bt.logging.debug("per-book touch unreadable this state; the legs read each book per uid", exc_info=True)
        _best = _bands = _mids = None
    uid_count = 0
    for uid_item in range(self.effective_max_uids):
        uid_count += 1
        try:
            _process_uid_trade_volumes(
                self, uid_item, books, accounts, notices, timestamp, sampled_timestamp,
                should_prune, volume_prune_threshold, volume_decimals, volume_deltas,
                realized_pnl_updates, roundtrip_volume_updates, uids_to_round,
                best=_best, bands=_bands, mids=_mids, prof=prof, legs_due=_legs_due, legs_weight=_legs_weight,
            )
        except Exception as ex:
            self.pagerduty_alert(f"Failed to update trade data for UID {uid_item}: {ex}", details={"trace": traceback.format_exc()})
    prof["uids"] = time.perf_counter() - _t
    _t = time.perf_counter()

    if should_prune:
        lookback_time = self.config.scoring.kappa.lookback
        lookback_threshold = timestamp - lookback_time
        # Both realized_pnl_history[uid] and roundtrip_volumes[uid][book] are
        # keyed by simulation timestamp inserted monotonically — exactly one
        # append per round (lines below), value-updates to an existing ts leave
        # dict insertion order unchanged, and msgpack save/restore preserves it.
        # So expired entries (ts < threshold) are always a contiguous HEAD; we
        # delete that head in place and break at the first retained ts, making
        # each prune O(expired) instead of O(total), which matters because it runs
        # every 60s under _reward_lock on the round path.
        for uid_item in self.realized_pnl_history:
            pnl_hist = self.realized_pnl_history[uid_item]
            if not pnl_hist:
                continue
            # Sum pnl in the expired head so we can subtract the equivalent from
            # the running totals — otherwise the push builder's agent_pnl_book
            # would include already-pruned data. Batch the subtraction per
            # (uid, book_id).
            book_deltas = {}
            uid_total_delta = 0.0
            expired_ts = []
            for ts in pnl_hist:
                if ts >= lookback_threshold:
                    break
                for book_id, pnl in pnl_hist[ts].items():
                    book_deltas[book_id] = book_deltas.get(book_id, 0.0) - pnl
                    uid_total_delta -= pnl
                expired_ts.append(ts)
            if book_deltas:
                per_book = self.agent_pnl_by_book[uid_item]
                for book_id, delta in book_deltas.items():
                    per_book[book_id] = per_book.get(book_id, 0.0) + delta
                self.agent_pnl_total[uid_item] = self.agent_pnl_total.get(uid_item, 0.0) + uid_total_delta
            for ts in expired_ts:
                del pnl_hist[ts]
        for uid_item in self.roundtrip_volumes:
            roundtrip_volumes_uid = self.roundtrip_volumes[uid_item]

            for book_id, rt_volumes in roundtrip_volumes_uid.items():
                if not rt_volumes:
                    continue
                pruned_rt_volume = 0.0
                expired_ts = []
                for t in rt_volumes:
                    if t >= volume_prune_threshold:
                        break
                    pruned_rt_volume += rt_volumes[t]
                    expired_ts.append(t)
                if expired_ts:
                    if pruned_rt_volume > 0:
                        current = self.roundtrip_volume_sums[uid_item][book_id]
                        self.roundtrip_volume_sums[uid_item][book_id] = max(0.0, current - pruned_rt_volume)
                        uids_to_round.add(uid_item)
                    for t in expired_ts:
                        del rt_volumes[t]

    for uid_item, timestamps in realized_pnl_updates.items():
        if uid_item not in self.realized_pnl_history:
            self.realized_pnl_history[uid_item] = {}
        for ts, books in timestamps.items():
            if ts not in self.realized_pnl_history[uid_item]:
                self.realized_pnl_history[uid_item][ts] = {}
            ts_pnl = self.realized_pnl_history[uid_item][ts]
            for book_id, pnl in books.items():
                rounded_pnl = round(pnl, volume_decimals)
                if rounded_pnl == 0.0:
                    continue
                current = ts_pnl.get(book_id, 0.0)
                new_value = round(current + rounded_pnl, volume_decimals)
                if new_value != 0.0:
                    ts_pnl[book_id] = new_value
                    # Running-total maintenance: delta = new - current so the
                    # rounded-value drift stays consistent with what's stored.
                    _apply_pnl_delta(self, uid_item, book_id, new_value - current)
                elif book_id in ts_pnl:
                    # Explicit removal: subtract the entry we're deleting from
                    # the running total so agent_pnl_book stays in sync.
                    del ts_pnl[book_id]
                    _apply_pnl_delta(self, uid_item, book_id, -current)
    for uid_item, timestamps in roundtrip_volume_updates.items():
        for ts, books in timestamps.items():
            for book_id, rt_vol in books.items():
                if uid_item not in self.roundtrip_volumes:
                    self.roundtrip_volumes[uid_item] = defaultdict(lambda: defaultdict(float))
                if book_id not in self.roundtrip_volumes[uid_item]:
                    self.roundtrip_volumes[uid_item][book_id] = defaultdict(float)
                if ts not in self.roundtrip_volumes[uid_item][book_id]:
                    self.roundtrip_volumes[uid_item][book_id][ts] = 0.0
                self.roundtrip_volumes[uid_item][book_id][ts] += rt_vol
                self.roundtrip_volume_sums[uid_item][book_id] = self.roundtrip_volume_sums[uid_item].get(book_id, 0.0) + rt_vol
                uids_to_round.add(uid_item)
    for uid_item in uids_to_round:
        changed_books = set(volume_deltas.get(uid_item, {}).keys())

        if uid_item in roundtrip_volume_updates:
            for ts_books in roundtrip_volume_updates[uid_item].values():
                changed_books.update(ts_books.keys())
        if not changed_books:
            changed_books = books.keys()

        for book_id in changed_books:
            if uid_item in self.trade_volumes and book_id in self.trade_volumes[uid_item]:
                book_vols = self.trade_volumes[uid_item][book_id]
                for role in ['total', 'maker', 'taker', 'self']:
                    if sampled_timestamp in book_vols[role]:
                        book_vols[role][sampled_timestamp] = round(book_vols[role][sampled_timestamp], volume_decimals)

            if book_id in self.volume_sums[uid_item]:
                self.volume_sums[uid_item][book_id] = round(self.volume_sums[uid_item][book_id], volume_decimals)
            if book_id in self.maker_volume_sums[uid_item]:
                self.maker_volume_sums[uid_item][book_id] = round(self.maker_volume_sums[uid_item][book_id], volume_decimals)
            if book_id in self.taker_volume_sums[uid_item]:
                self.taker_volume_sums[uid_item][book_id] = round(self.taker_volume_sums[uid_item][book_id], volume_decimals)
            if book_id in self.self_volume_sums[uid_item]:
                self.self_volume_sums[uid_item][book_id] = round(self.self_volume_sums[uid_item][book_id], volume_decimals)
            if book_id in self.roundtrip_volume_sums[uid_item]:
                self.roundtrip_volume_sums[uid_item][book_id] = round(self.roundtrip_volume_sums[uid_item][book_id], volume_decimals)

            if uid_item in realized_pnl_updates:
                for ts in realized_pnl_updates[uid_item]:
                    if book_id in books and ts in self.realized_pnl_history[uid_item]:
                        if book_id in self.realized_pnl_history[uid_item][ts]:
                            self.realized_pnl_history[uid_item][ts][book_id] = round(
                                self.realized_pnl_history[uid_item][ts][book_id],
                                volume_decimals
                            )
    prof["post"] = time.perf_counter() - _t
    prof["wall"], prof["cpu"] = time.perf_counter() - _w0, time.thread_time() - _c0
    self.accounting_profile = prof
    total_time = time.time() - total_start
    if should_prune:
        bt.logging.debug(f"[UPDATE_VOLUMES] Total: {total_time:.4f}s (pruned, {uid_count} UIDs)")
    else:
        bt.logging.debug(f"[UPDATE_VOLUMES] Total: {total_time:.4f}s ({uid_count} UIDs)")


# A class's market across two runs: every field of its configuration, the price process
# and the agents included, but the run's own bookkeeping, so any change of the market clears its books' records.
# The class file's source digest leaves out the same bookkeeping (RUN_BOOKKEEPING_FIELDS).
_MARKET_EXCLUDE = frozenset(RUN_BOOKKEEPING_FIELDS)


def _market_digest(cfg):
    dump = getattr(cfg, 'model_dump', None)
    if not callable(dump):
        return cfg.label() if callable(getattr(cfg, 'label', None)) else str(cfg)
    fields = {k: v for k, v in dump().items() if k not in _MARKET_EXCLUDE}
    # the class file's whole market, the parameters the protocol does not parse included
    fields["market_source"] = getattr(cfg, "_market_source", None)
    return hashlib.sha256(json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()


def _book_signature(sim, book_id):
    """What makes a book the same market across two layouts: its class's name and its whole market configuration
    (the price process, the agents, the grids, the fees), its decimals and its minimum order size."""
    cls = None
    for c in (sim.asset_classes() if hasattr(sim, 'asset_classes') else []):
        if c.books and c.books[0] <= book_id <= c.books[-1]:
            cls = c
            break
    cfg = cls.config if cls is not None else sim.config_for_book(book_id)
    return (getattr(cls, 'name', 'market'), _market_digest(cfg),
            getattr(cfg, 'priceDecimals', None), getattr(cfg, 'volumeDecimals', None),
            getattr(cfg, 'min_order_size', None))


def layout_book_changes(old_sim, new_sim) -> dict:
    """The change map at a run boundary whose layout may differ from the one scored before it:
    book_layout.book_changes between the two layouts, each a simulation config or a layout already described (a saved
    state's). A class whose market is unchanged keeps its records book by book in order, at new ids where its ids
    shifted ("move"), its added books "new"; a class whose market changed starts fresh ("clear") and restarts its
    pool; a class new to the layout starts empty and ramps in; an old book no new book takes is dropped. With no old
    layout, or a configuration without the layout surface, nothing changes."""
    from taos.im.validator.book_layout import book_changes, layout_of
    try:
        return book_changes(layout_of(old_sim), layout_of(new_sim))
    except (AttributeError, KeyError, TypeError):
        # a configuration without the layout surface (single-market stubs, older configs): nothing to compare
        return {"books": {}, "classes": []}


def _class_names(sim):
    try:
        return [str(c.name) for c in sim.asset_classes()]
    except (AttributeError, TypeError):
        return []


def begin_class_handover(self, book_changes, start_ts, span):
    """At a run boundary that changes the layout or a class's market: each class's
    end-of-run making and skill shares, by class name, are carried into the new run and blended into the shares it
    earns there over one lookback; a class new to the layout ramps its weight in over the same span. The books'
    records follow the change map; the standing follows the class."""
    names_old = list(book_changes.get("names_old") or [])
    names_new = list(book_changes.get("names_new") or [])
    # a kept class keeps its records, so only the classes whose pool restarts carry their standing, and the classes
    # that shrank (their lost books' records have no book of their market to go to, while every
    # existing book carries over): at the boundary they pay the standing earned on all their old books, blending into
    # what the kept books earn over one lookback, the time the lost books' history would have taken to age out
    restarted = {names_new[i] for i in (book_changes.get("classes") or []) if 0 <= int(i) < len(names_new)}
    restarted |= {names_new[i] for i in (book_changes.get("shrunk") or []) if 0 <= int(i) < len(names_new)}
    vectors = getattr(self, "_debeta_class_vectors", None) or {}
    carried = {n: {"making": {int(u): float(x) for u, x in (v.get("making") or {}).items()},
                   "skill": {int(u): float(x) for u, x in (v.get("skill") or {}).items()}}
               for n, v in vectors.items() if n in restarted}
    new = [n for n in names_new if n not in names_old]
    # a change that only moves or adds books carries nothing and opens no class: no handover runs
    if not carried and not new:
        self._debeta_handover = {}
        return
    self._debeta_handover = {"start": int(start_ts), "span": int(span), "carried": carried, "new": new}


def note_young_books(self, book_changes, start_ts, span):
    """At a run boundary that changes the layout: when each book that starts empty (added, or its class's market
    changed) started, so the skill bar counts it by the part of one lookback it has existed for
    (reward.books_with_history). Books noted at an earlier boundary of the same run follow the change map with their
    start, and are forgotten once a lookback old. A boundary whose clock has not moved past their start is the next
    run's, whose clock starts again: those books have existed for a whole run and are not young any more."""
    prev = getattr(self, "_debeta_young_books", None) or {}
    dest = book_changes.get("dest")
    since = {}
    for b, t in (prev.get("since") or {}).items():
        nb = dest.get(b) if dest is not None else b
        if nb is not None and 0 < int(start_ts) - int(t) < int(span):
            since[int(nb)] = int(t)
    for b, d in (book_changes.get("books") or {}).items():
        if d in ("new", "clear"):
            since[int(b)] = int(start_ts)
    self._debeta_young_books = {"span": int(span), "since": since} if since else {}


_TWO_LEVEL_HISTS = (
    ("debeta_capbuy_hist", "capture_buy_sums"), ("debeta_capsell_hist", "capture_sell_sums"),
    ("debeta_realbuy_hist", "realized_buy_sums"), ("debeta_realsell_hist", "realized_sell_sums"),
    ("debeta_captkbuy_hist", "capture_taker_buy_sums"), ("debeta_captksell_hist", "capture_taker_sell_sums"),
    ("debeta_mtm_hist", "debeta_mtm"), ("debeta_invsum_hist", "debeta_invsum"),
    ("debeta_heldn_hist", "debeta_heldn"), ("debeta_heldinv_hist", "debeta_heldinv"),
    ("debeta_helddrift_hist", "debeta_helddrift"), ("debeta_notional_hist", "debeta_notional"),
    ("debeta_mtm_alt_hist", "debeta_mtm_alt"), ("debeta_invsum_alt_hist", "debeta_invsum_alt"),
    ("debeta_mtm_co_hist", "debeta_mtm_co"), ("debeta_invsum_co_hist", "debeta_invsum_co"),
    ("debeta_maker_buy_notional_hist", "debeta_maker_buy_notional"),
    ("debeta_maker_sell_notional_hist", "debeta_maker_sell_notional"),
    ("debeta_at_best_hist", "debeta_at_best"), ("debeta_best_size_hist", "debeta_best_size"),
    ("debeta_conj_hist", "debeta_conj"),
)
_ONE_LEVEL_HISTS = (
    ("debeta_invn_hist", "debeta_invn"), ("debeta_drift_hist", "debeta_drift"),
    ("debeta_invn_co_hist", "debeta_invn_co"), ("debeta_drift_co_hist", "debeta_drift_co"),
    ("debeta_msg_hist", "debeta_msgs"), ("debeta_fill_hist", "debeta_fills"),
    ("debeta_dusttake_hist", "debeta_dusttakes"), ("debeta_dustmake_hist", "debeta_dustmakes"),
    ("debeta_invn_alt_hist", "debeta_invn_alt"), ("debeta_drift_alt_hist", "debeta_drift_alt"),
    ("debeta_conj_farm_hist", "debeta_conj_farm"),
)


def strip_books_at_boundary(self, reset_books, reset_classes, log=None):
    """Remove the given books from every book-keyed history and running sum, and restart the given classes' pools:
    the part of a run change that a layout change adds. Runs before the shift, so what is shifted is what
    the new layout keeps."""
    _log = log or (lambda m: None)
    reset_books = {int(b) for b in reset_books}
    if not reset_books and not reset_classes:
        return
    _log(f"Layout change at the boundary: {len(reset_books)} book(s) start fresh or are dropped, "
         f"{len(reset_classes)} class pool(s) restart")
    for vols in (getattr(self, 'trade_volumes', None), getattr(self, 'roundtrip_volumes', None)):
        if vols is None:
            continue
        for uid in list(vols.keys()):
            for b in reset_books:
                if b in vols[uid]:
                    del vols[uid][b]
    for name in ('volume_sums', 'maker_volume_sums', 'taker_volume_sums', 'self_volume_sums', 'roundtrip_volume_sums'):
        sums = getattr(self, name, None)
        if sums is None:
            continue
        for uid in list(sums.keys()):
            for b in reset_books:
                if b in sums[uid]:
                    sums[uid][b] = 0.0
    pnl = getattr(self, 'realized_pnl_history', None)
    if pnl is not None:
        for uid in list(pnl.keys()):
            for ts in list(pnl[uid].keys()):
                books = pnl[uid][ts]
                for b in reset_books:
                    if b in books:
                        del books[b]
                if not books:
                    del pnl[uid][ts]
    for hist_name, sum_name in _TWO_LEVEL_HISTS:
        hist, running = getattr(self, hist_name, None), getattr(self, sum_name, None)
        if hist is None:
            continue
        for uid in list(hist.keys()):
            for b in reset_books:
                hist[uid].pop(b, None)
                if running is not None and uid in running:
                    running[uid].pop(b, None)
    for hist_name, sum_name in _ONE_LEVEL_HISTS:
        hist, running = getattr(self, hist_name, None), getattr(self, sum_name, None)
        if hist is None:
            continue
        for b in reset_books:
            hist.pop(b, None)
            if running is not None:
                running.pop(b, None)
    # the pending capture state is flushed into the histories at the boundary: a reset book's goes with it, as do the
    # per-book marks and inventories the shift resets anyway
    for name in ('debeta_capture_mid', 'debeta_pfirst', 'debeta_plast', 'debeta_mark_state',
                 'debeta_pfirst_alt', 'debeta_plast_alt', 'debeta_mark_state_alt', 'debeta_inv', 'debeta_inv_alt',
                 'debeta_pfirst_co', 'debeta_plast_co', 'debeta_mark_state_co', 'debeta_inv_co', 'debeta_adj_co',
                 'debeta_conj_ref', 'debeta_conj_samples'):
        d = getattr(self, name, None)
        if not isinstance(d, dict):
            continue
        for key in list(d.keys()):
            book = key[1] if isinstance(key, tuple) and len(key) == 2 else key
            if isinstance(book, int) and book in reset_books:
                del d[key]
            elif isinstance(d[key], dict) and name in ('debeta_inv', 'debeta_inv_alt', 'debeta_inv_co', 'debeta_adj_co'):
                for b in reset_books:
                    d[key].pop(b, None)
    cpc_hist, cpc = getattr(self, 'debeta_cpc_hist', None), getattr(self, 'debeta_cpc', None)
    for c in reset_classes:
        if cpc_hist is not None and c in cpc_hist:
            cpc_hist[c] = {}
        if cpc is not None and c in cpc:
            cpc[c] = {}


def seam_nudge(hists_2level, hists_1level, seam_ts):
    """Move any history entry landing exactly on the seam to one unit before it, so the old run's entries all sit
    before the seam and the new run's at or after it (an old fill at the old run's last timestamp maps onto the seam
    exactly). Values unchanged, so every running sum stays equal to its history."""
    for h in hists_2level:
        for d2 in (h or {}).values():
            for tsd in d2.values():
                if seam_ts in tsd:
                    tsd[seam_ts - 1] = tsd.get(seam_ts - 1, 0.0) + tsd.pop(seam_ts)
    for h in hists_1level:
        for tsd in (h or {}).values():
            if seam_ts in tsd:
                tsd[seam_ts - 1] = tsd.get(seam_ts - 1, 0.0) + tsd.pop(seam_ts)



def _shift_inventory_history(self, old_ts, new_ts, effective_max_uids):
    """The run change on the inventory history: each uid's last three entries onto the new clock."""
    shifted_inventory = {}
    for uid in range(effective_max_uids):
        if uid in self.inventory_history and self.inventory_history[uid]:
            hist = self.inventory_history[uid]
            if len(hist) > 3:
                timestamps_to_keep = sorted(hist.keys())[-3:]
                hist = {ts: hist[ts] for ts in timestamps_to_keep}
            shifted_inventory[uid] = {}
            for prev_time, values in hist.items():
                shifted_inventory[uid][new_ts - (old_ts - prev_time)] = values
    self.inventory_history = {
        uid: shifted_inventory.get(uid, {}) for uid in range(effective_max_uids)
    }


def _shift_leg_hists(self, old_ts, new_ts, threshold):
    """The run change on the per-entry legs' windowed histories (at-best, best size, the conjunction and its farm
    reference), each with its running sum."""
    if hasattr(self, 'debeta_at_best_hist'):
        shift_hist_2level(self.debeta_at_best_hist, self.debeta_at_best, old_ts, new_ts, threshold)
        shift_hist_2level(self.debeta_best_size_hist, self.debeta_best_size, old_ts, new_ts, threshold)
    if hasattr(self, 'debeta_conj_hist'):
        shift_hist_2level(self.debeta_conj_hist, self.debeta_conj, old_ts, new_ts, threshold)
        shift_hist_1level(self.debeta_conj_farm_hist, self.debeta_conj_farm, old_ts, new_ts, threshold)

def shift_simulation_histories(
    self, old_ts: int, new_ts: int, *,
    book_count: int, volume_decimals: int, lookback: int,
    volume_assessment_period: int, miner_wealth, effective_max_uids: int,
    log=None, book_ids=None, book_changes=None,
):
    """Shift every history structure from the old simulation's time base to the
    new one on a simulation restart, pruning entries that fall outside the
    volume-assessment / kappa-lookback windows and adjusting the running sums.

    Extracted verbatim from SimulationEngine.on_start so main AND the shadow
    scoring service run the SAME transition (the shadow receives a
    ("sim_start", (old_ts, new_ts)) frame and calls this on its own container).
    The per-entry legs' clock restarts with the run.
    Deterministic in (structures, old_ts, new_ts, knobs) — no wall clock.

    NOTE: simulation-restart only. It is NEVER invoked in exchange mode: the
    exchange engine inherits the no-op base on_start and a live chain has no sim
    restarts, so the shadow's "sim_start" frame never fires there either.
    Book iteration runs over `book_ids` when given (multi-asset: sparse canonical
    ids) and falls back to the dense 0-based range that is correct for
    single-market simulation. Neither is the exchange's root-excluded [1..128]
    set — this is never invoked in exchange mode.

    Args:
        old_ts: The previous simulation's time base.
        new_ts: The new simulation's time base.
    """
    # A load restores the alternative mark's and the liquidity legs' histories, but their accumulators are created
    # by the trade update; a start that arrives before the first update needs them here.
    init_alt_mark_state(self)
    init_liquidity_state(self)
    self.legs_clock = {}
    _log = log or (lambda m: None)
    book_ids = list(book_ids) if book_ids is not None else list(range(book_count))
    # a layout change between the runs: every structure goes to the new layout's books before the shift, the
    # records of a book whose class kept its market to that class's book in the new layout, the books that changed
    # market or vanished nowhere, so what is shifted is what the new layout keeps; the shadow receives the same map
    if book_changes:
        _bk = book_changes.get("books", {}) or {}
        if "dest" in book_changes:
            from taos.im.validator.book_layout import rekey_books
            _n = {d: sum(1 for x in _bk.values() if x == d) for d in ("move", "clear", "new", "drop")}
            _log(f"Layout change at the boundary: {_n['move']} book(s) keep their records at a new id, "
                 f"{_n['clear']} start fresh, {_n['new']} start empty, {_n['drop']} dropped; "
                 f"{len(book_changes.get('classes') or [])} class pool(s) restart")
            rekey_books(self, book_changes["dest"], book_changes.get("class_sources"),
                        book_changes.get("classes") or (), keep_unmapped=False)
        else:
            strip_books_at_boundary(self, {b for b, d in _bk.items() if d in ("clear", "drop")},
                                    list(book_changes.get("classes", []) or []), log=_log)
        begin_class_handover(self, book_changes, new_ts, lookback)
        # the classes that carry their standing and the classes new to the layout, by name: the boundary line counts
        # pools that restart, and a class that only lost books carries without one
        _h = getattr(self, "_debeta_handover", None) or {}
        if _h.get("span"):
            _log(f"[DEBETA-HANDOVER] start: carried={','.join(sorted(_h.get('carried') or {})) or '-'} "
                 f"new={','.join(_h.get('new') or []) or '-'} span={int(_h['span'])}")
        note_young_books(self, book_changes, new_ts, lookback)
    new_threshold = new_ts - lookback
    new_volume_threshold = new_ts - volume_assessment_period

    pruned_total = defaultdict(lambda: defaultdict(float))
    pruned_maker = defaultdict(lambda: defaultdict(float))
    pruned_taker = defaultdict(lambda: defaultdict(float))
    pruned_self = defaultdict(lambda: defaultdict(float))
    pruned_roundtrip = defaultdict(lambda: defaultdict(float))

    _log("Shifting trade volume timestamps...")
    shifted_trade_volumes = {}
    for uid in range(effective_max_uids):
        if uid in self.trade_volumes:
            shifted_trade_volumes[uid] = {}
            for bookId in book_ids:
                if bookId in self.trade_volumes[uid]:
                    shifted_trade_volumes[uid][bookId] = {}
                    for role in ['total', 'maker', 'taker', 'self']:
                        if role in self.trade_volumes[uid][bookId]:
                            shifted_times = {}
                            for prev_time, volume in self.trade_volumes[uid][bookId][role].items():
                                new_time = new_ts - (old_ts - prev_time)
                                if new_time >= new_volume_threshold:
                                    shifted_times[new_time] = volume
                                else:
                                    if role == 'total':
                                        pruned_total[uid][bookId] += volume
                                    elif role == 'maker':
                                        pruned_maker[uid][bookId] += volume
                                    elif role == 'taker':
                                        pruned_taker[uid][bookId] += volume
                                    elif role == 'self':
                                        pruned_self[uid][bookId] += volume
                            if shifted_times:
                                shifted_trade_volumes[uid][bookId][role] = shifted_times

    self.trade_volumes = {
        uid: {
            bookId: {
                role: shifted_trade_volumes.get(uid, {}).get(bookId, {}).get(role, {})
                for role in ['total', 'maker', 'taker', 'self']
            }
            for bookId in book_ids
        }
        for uid in range(effective_max_uids)
    }

    _log("Adjusting volume sums for pruned data...")
    for pruned, sums in (
        (pruned_total, self.volume_sums),
        (pruned_maker, self.maker_volume_sums),
        (pruned_taker, self.taker_volume_sums),
        (pruned_self, self.self_volume_sums),
    ):
        for uid in pruned:
            for bookId in pruned[uid]:
                sums[uid][bookId] = max(0.0, sums[uid][bookId] - pruned[uid][bookId])
                sums[uid][bookId] = round(sums[uid][bookId], volume_decimals)

    _log("Shifting inventory history timestamps...")
    _shift_inventory_history(self, old_ts, new_ts, effective_max_uids)

    _log("Shifting realized P&L history timestamps...")
    shifted_pnl_history = {}
    self._last_prune_timestamp = None
    for uid in range(effective_max_uids):
        if uid in self.realized_pnl_history and self.realized_pnl_history[uid]:
            hist = self.realized_pnl_history[uid]
            shifted_pnl_history[uid] = {}
            for prev_time, books in hist.items():
                new_time = new_ts - (old_ts - prev_time)
                if new_time >= new_threshold:
                    shifted_pnl_history[uid][new_time] = books
    self.realized_pnl_history = defaultdict(lambda: defaultdict(dict))
    for uid, timestamps_data in shifted_pnl_history.items():
        for ts, books in timestamps_data.items():
            # Preserve EVERY timestamp, including empty (zero-PnL / breakeven) book-dicts. The prior
            # nested `for book_id, pnl in books.items()` never created the ts key when books was {},
            # silently dropping breakeven-round timestamps. Those timestamps count toward the kappa
            # assessment span in-sim, so dropping them at the crossover could collapse a miner's span
            # below min_lookback -> kappa None -> score 0 (established miners then get their EMA
            # dragged down). Keep the crossover a pure time-rebase of the exact in-sim history.
            self.realized_pnl_history[uid][ts] = dict(books)
    bootstrap_pnl_totals(self)
    _log(f"Shifted realized P&L history: {len(shifted_pnl_history)} UIDs with data")

    _log("Shifting round-trip volume timestamps...")
    shifted_rt_volumes = {}
    for uid in range(effective_max_uids):
        if uid in self.roundtrip_volumes:
            shifted_rt_volumes[uid] = {}
            for bookId in book_ids:
                if bookId in self.roundtrip_volumes[uid]:
                    shifted_times = {}
                    for prev_time, volume in self.roundtrip_volumes[uid][bookId].items():
                        new_time = new_ts - (old_ts - prev_time)
                        if new_time >= new_volume_threshold:
                            shifted_times[new_time] = volume
                        else:
                            pruned_roundtrip[uid][bookId] += volume
                    if shifted_times:
                        shifted_rt_volumes[uid][bookId] = shifted_times
    self.roundtrip_volumes = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for uid, books in shifted_rt_volumes.items():
        for book_id, volumes in books.items():
            for ts, volume in volumes.items():
                self.roundtrip_volumes[uid][book_id][ts] = volume
    _log(f"Shifted round-trip volumes: {len(shifted_rt_volumes)} UIDs with data")

    for uid in pruned_roundtrip:
        for bookId in pruned_roundtrip[uid]:
            self.roundtrip_volume_sums[uid][bookId] = max(
                0.0, self.roundtrip_volume_sums[uid][bookId] - pruned_roundtrip[uid][bookId]
            )
            self.roundtrip_volume_sums[uid][bookId] = round(
                self.roundtrip_volume_sums[uid][bookId], volume_decimals
            )

    # De-beta transition (only present when enabled): shift+prune the additive histories onto the new
    # clock so the assessment window spans the boundary continuously (identical to the volume/kappa
    # histories), then re-base the reconstructed-inventory + last-price STATE so the boundary price jump
    # (openB-closeA) never enters the dp/drift accumulator. BOTH legs use the kappa lookback, matching
    # the live prune: see the retention note there for why making no longer uses the 24h window.
    # Shared verbatim with the shadow. See SCORING_PATH_ARCHITECTURE.md §7.
    if getattr(self, 'debeta_capbuy_hist', None) is not None:
        _log("Shifting de-beta histories...")
        # Drain pending capture fills at the OLD clock first (their increments then shift with the
        # histories); the mid window must never span the boundary price jump, so the stream resets.
        if getattr(self, 'debeta_capture_mid', None):
            flush_capture_state(self.debeta_capture_mid, self.capture_buy_sums, self.capture_sell_sums,
                                _centered_window(self), buy_hist=self.debeta_capbuy_hist,
                                sell_hist=self.debeta_capsell_hist, ts=old_ts, force=True,
                                real_buy_sums=getattr(self, 'realized_buy_sums', None), real_sell_sums=getattr(self, 'realized_sell_sums', None),
                                real_buy_hist=getattr(self, 'debeta_realbuy_hist', None), real_sell_hist=getattr(self, 'debeta_realsell_hist', None),
                                taker=_taker_pair(self),
                                fee_weight=float(getattr(getattr(getattr(self, 'config', None), 'scoring', None) and
                                                         self.config.scoring.debeta, 'making_fee_weight', 0.0) or 0.0))
            self.debeta_capture_mid = {}
        shift_hist_2level(self.debeta_capbuy_hist, self.capture_buy_sums, old_ts, new_ts, new_threshold)
        shift_hist_2level(self.debeta_capsell_hist, self.capture_sell_sums, old_ts, new_ts, new_threshold)
        if getattr(self, 'debeta_realbuy_hist', None) is not None:
            shift_hist_2level(self.debeta_realbuy_hist, self.realized_buy_sums, old_ts, new_ts, new_threshold)
            shift_hist_2level(self.debeta_realsell_hist, self.realized_sell_sums, old_ts, new_ts, new_threshold)
        if getattr(self, 'debeta_captkbuy_hist', None) is not None:
            shift_hist_2level(self.debeta_captkbuy_hist, self.capture_taker_buy_sums, old_ts, new_ts, new_threshold)
            shift_hist_2level(self.debeta_captksell_hist, self.capture_taker_sell_sums, old_ts, new_ts, new_threshold)
        shift_hist_2level(self.debeta_cp_hist, self.debeta_cp, old_ts, new_ts, new_threshold)
        for _c, _h in (getattr(self, 'debeta_cpc_hist', None) or {}).items():
            shift_hist_2level(_h, self.debeta_cpc.setdefault(_c, {}), old_ts, new_ts, new_threshold)
        shift_hist_2level(self.debeta_mtm_hist, self.debeta_mtm, old_ts, new_ts, new_threshold)
        shift_hist_2level(self.debeta_invsum_hist, self.debeta_invsum, old_ts, new_ts, new_threshold)
        shift_hist_2level(self.debeta_heldn_hist, self.debeta_heldn, old_ts, new_ts, new_threshold)
        shift_hist_2level(self.debeta_heldinv_hist, self.debeta_heldinv, old_ts, new_ts, new_threshold)
        shift_hist_2level(self.debeta_helddrift_hist, self.debeta_helddrift, old_ts, new_ts, new_threshold)
        shift_hist_2level(self.debeta_notional_hist, self.debeta_notional, old_ts, new_ts, new_threshold)
        shift_hist_1level(self.debeta_invn_hist, self.debeta_invn, old_ts, new_ts, new_threshold)
        shift_hist_1level(self.debeta_drift_hist, self.debeta_drift, old_ts, new_ts, new_threshold)
        if getattr(self, 'debeta_msg_hist', None) is not None:
            shift_hist_1level(self.debeta_msg_hist, self.debeta_msgs, old_ts, new_ts, new_threshold)
            shift_hist_1level(self.debeta_fill_hist, self.debeta_fills, old_ts, new_ts, new_threshold)
        if getattr(self, 'debeta_dusttake_hist', None) is not None:
            shift_hist_1level(self.debeta_dusttake_hist, self.debeta_dusttakes, old_ts, new_ts, new_threshold)
            shift_hist_1level(self.debeta_dustmake_hist, self.debeta_dustmakes, old_ts, new_ts, new_threshold)
        if hasattr(self, 'debeta_mtm_alt_hist'):
            shift_hist_2level(self.debeta_mtm_alt_hist, self.debeta_mtm_alt, old_ts, new_ts, new_threshold)
            shift_hist_2level(self.debeta_invsum_alt_hist, self.debeta_invsum_alt, old_ts, new_ts, new_threshold)
            shift_hist_1level(self.debeta_invn_alt_hist, self.debeta_invn_alt, old_ts, new_ts, new_threshold)
            shift_hist_1level(self.debeta_drift_alt_hist, self.debeta_drift_alt, old_ts, new_ts, new_threshold)
        if hasattr(self, 'debeta_mtm_co_hist'):
            shift_hist_2level(self.debeta_mtm_co_hist, self.debeta_mtm_co, old_ts, new_ts, new_threshold)
            shift_hist_2level(self.debeta_invsum_co_hist, self.debeta_invsum_co, old_ts, new_ts, new_threshold)
            shift_hist_1level(self.debeta_invn_co_hist, self.debeta_invn_co, old_ts, new_ts, new_threshold)
            shift_hist_1level(self.debeta_drift_co_hist, self.debeta_drift_co, old_ts, new_ts, new_threshold)
        if hasattr(self, 'debeta_at_best_hist'):
            shift_hist_2level(self.debeta_maker_buy_notional_hist, self.debeta_maker_buy_notional, old_ts, new_ts, new_threshold)
            shift_hist_2level(self.debeta_maker_sell_notional_hist, self.debeta_maker_sell_notional, old_ts, new_ts, new_threshold)
        _shift_leg_hists(self, old_ts, new_ts, new_threshold)
        # The seam (0.6.8): the run change on the new clock, so the finalizer strips each run on its own
        # (debeta.book_alphas_split); an old entry landing exactly on it is moved just before it.
        self.debeta_seam_ts = new_ts
        seam_nudge([self.debeta_mtm_hist, self.debeta_invsum_hist, self.debeta_heldn_hist, self.debeta_heldinv_hist,
                    self.debeta_helddrift_hist, getattr(self, 'debeta_mtm_alt_hist', None),
                    getattr(self, 'debeta_invsum_alt_hist', None)],
                   [self.debeta_invn_hist, self.debeta_drift_hist, getattr(self, 'debeta_invn_alt_hist', None),
                    getattr(self, 'debeta_drift_alt_hist', None)], new_ts)
        # STATE re-base: fresh flat market, fresh price reference (new sim starts everyone flat).
        self.debeta_inv = defaultdict(lambda: defaultdict(float))
        self.debeta_pending_inv = {}
        self.debeta_block_hist = {}
        self.debeta_pfirst = {}
        self.debeta_plast = {}
        self.debeta_mark_state = {}
        self.debeta_inv_alt = defaultdict(lambda: defaultdict(float))
        self.debeta_pfirst_alt = {}
        self.debeta_plast_alt = {}
        self.debeta_mark_state_alt = {}
        self.debeta_inv_co = defaultdict(lambda: defaultdict(float))
        self.debeta_adj_co = defaultdict(lambda: defaultdict(float))
        self.debeta_pfirst_co = {}
        self.debeta_plast_co = {}
        self.debeta_mark_state_co = {}

    _log("Clearing open positions...")
    self.open_positions = defaultdict(lambda: defaultdict(lambda: {
        'longs': deque(), 'shorts': deque()
    }))
    self.initial_balances = {
        uid: {
            bookId: {'BASE': None, 'QUOTE': None, 'WEALTH': miner_wealth}
            for bookId in book_ids
        } for uid in range(effective_max_uids)
    }
    self.recent_trades = {bookId: [] for bookId in book_ids}
    self.recent_miner_trades = {
        uid: {bookId: [] for bookId in book_ids}
        for uid in range(effective_max_uids)
    }
    # every per-book set follows the new layout's books: the legacy factor sets keep a uid's
    # value on a book the new layout still has and start a new book at their initial value, and the initial balances,
    # rebuilt above, are published again for the new run
    for _name, _init in (('activity_factors', 0.0), ('pnl_factors', 1.0)):
        _old = getattr(self, _name, None)
        if isinstance(_old, dict):
            setattr(self, _name, {uid: {b: (_old.get(uid) or {}).get(b, _init) for b in book_ids}
                                  for uid in range(effective_max_uids)})
    for _uid, _kv in (getattr(self, 'kappa_values', None) or {}).items():
        if isinstance(_kv, dict):
            for _key in ('books', 'books_weighted'):
                if isinstance(_kv.get(_key), dict):
                    _kv[_key] = {b: _kv[_key].get(b) for b in book_ids}
    if isinstance(getattr(self, 'initial_balances_published', None), dict):
        self.initial_balances_published = {uid: False for uid in range(effective_max_uids)}



def shift_kept_legs(kept: dict, old_ts, new_ts, *, lookback, effective_max_uids, book_changes=None) -> dict:
    """The run change on the per-entry legs a scoring service holds aside across a re-INIT (LEGS_OWN, by name): the
    part of shift_simulation_histories that reaches them, a layout change's book map included, so they go back in where
    main's own copies went. A run change that reaches the service between a re-INIT and its INIT finds no state to
    shift; without this the legs went back in on the previous run's clock and book ids, and every windowed sum of them
    counted the previous run's last window until a restart's load guard moved it."""
    class _Legs:
        pass

    holder = _Legs()
    for name, value in kept.items():
        setattr(holder, name, value)
    if book_changes:
        _bk = book_changes.get("books", {}) or {}
        if "dest" in book_changes:
            from taos.im.validator.book_layout import rekey_books
            rekey_books(holder, book_changes["dest"], book_changes.get("class_sources"),
                        book_changes.get("classes") or (), keep_unmapped=False)
        else:
            strip_books_at_boundary(holder, {b for b, d in _bk.items() if d in ("clear", "drop")},
                                    list(book_changes.get("classes", []) or []))
    if isinstance(getattr(holder, "inventory_history", None), dict):
        _shift_inventory_history(holder, old_ts, new_ts, effective_max_uids)
    _shift_leg_hists(holder, old_ts, new_ts, new_ts - lookback)
    holder.legs_clock = {}
    return {name: getattr(holder, name) for name in (*kept, "legs_clock")}

def rebase_entries_beyond_clock(self, now: int, *, lookback: int, log=None, inventory_correction=None) -> int:
    """Repair a state whose histories carry timestamps ahead of the clock.

    The rebase at a run change (shift_simulation_histories) runs from the engine's start event. A
    validator that restarts after the engine has already opened the new run never receives that event,
    so the previous run's last window stays in every history under the previous clock. On the new
    clock those stamps are in the future: they sort after everything the new run writes, no window
    ever prunes them, and every windowed sum counts them. This guard runs at load: any stamp ahead of
    the clock is treated as the previous run's, moved onto the new time base with the previous run's
    end mapped to the new run's start (so it sits at or below zero, where each structure's own prune
    drops it), the de-beta windows are pruned here with their running sums rebuilt, and the inventory
    history drops them outright: its entries are differences against initial balances the new run
    reset, and nothing prunes that history by time. Entries on the clock are not touched.

    The fill-stream reconstruction state (per-book inventory, last print, mark state) is carried too:
    the run change resets it because the new engine opens every account flat, so a carried position
    is a phantom that every later price step is charged against. With `inventory_correction`
    ({book: {uid: qty}}, the positions held at the previous run's end) those phantoms are subtracted
    and the positions built since the run opened are kept; without it the state is reset as the run
    change would have done, which drops the positions built since the run opened.

    Args:
        now: The simulation clock the state was saved under.
        lookback: The de-beta assessment window in simulation ns.
        log: Optional logger for the summary line.
        inventory_correction: Optional ``{book: {uid: qty}}`` to subtract from the fill-stream inventory.

    Returns:
        int: Entries moved; 0 when the state was already on the clock.
    """
    from taos.im.validator.debeta import sum_hist_1level, sum_hist_2level
    tolerance = 600_000_000_000
    limit = int(now) + tolerance
    two_level = ("debeta_mtm_hist", "debeta_invsum_hist", "debeta_capbuy_hist", "debeta_capsell_hist",
                 "debeta_realbuy_hist", "debeta_realsell_hist", "debeta_captkbuy_hist", "debeta_captksell_hist",
                 "debeta_cp_hist", "debeta_heldn_hist", "debeta_heldinv_hist", "debeta_helddrift_hist",
                 "debeta_notional_hist", "debeta_mtm_alt_hist", "debeta_invsum_alt_hist",
                 "debeta_maker_buy_notional_hist", "debeta_maker_sell_notional_hist", "debeta_at_best_hist", "debeta_best_size_hist",
                 "debeta_conj_hist")
    one_level = ("debeta_invn_hist", "debeta_drift_hist", "debeta_invn_alt_hist", "debeta_drift_alt_hist", "debeta_conj_farm_hist",
                 "debeta_msg_hist", "debeta_fill_hist", "debeta_dusttake_hist", "debeta_dustmake_hist")
    other = ("realized_pnl_history", "inventory_history", "trade_volumes", "roundtrip_volumes")

    def stamps(d):
        if not isinstance(d, dict):
            return
        keys = [k for k in d if isinstance(k, int) and k > 10**11]
        if keys:
            yield from keys
            return
        for v in d.values():
            yield from stamps(v)

    _cpc_hist = getattr(self, "debeta_cpc_hist", None) or {}
    ahead = [ts for name in two_level + one_level + other for ts in stamps(getattr(self, name, None)) if ts > limit]
    ahead += [ts for _h in _cpc_hist.values() for ts in stamps(_h) if ts > limit]
    if not ahead:
        return 0
    old_end = max(ahead)

    def shift(d):
        if not isinstance(d, dict):
            return 0
        keys = [k for k in d if isinstance(k, int) and k > 10**11]
        if keys:
            moved = 0
            for k in keys:
                if k > limit:
                    d[k - old_end] = d.pop(k)
                    moved += 1
            return moved
        return sum(shift(v) for v in d.values())

    moved = sum(shift(getattr(self, name, None)) for name in two_level + one_level + other)
    moved += sum(shift(_h) for _h in _cpc_hist.values())
    # inventory entries are differences against initial balances the new run reset, and nothing prunes
    # this history by time, so a moved entry would become an account's first entry and the previous
    # run's final value its baseline
    inv = getattr(self, "inventory_history", None) or {}
    for uid in list(inv):
        for ts in [t for t in inv[uid] if isinstance(t, int) and t <= 0]:
            del inv[uid][ts]
    threshold = int(now) - int(lookback)
    for name in two_level:
        hist = getattr(self, name, None) or {}
        for k1 in list(hist):
            for k2 in list(hist[k1]):
                kept = {ts: v for ts, v in hist[k1][k2].items() if ts >= threshold}
                if kept:
                    hist[k1][k2] = kept
                else:
                    del hist[k1][k2]
            if not hist[k1]:
                del hist[k1]
    for name in one_level:
        hist = getattr(self, name, None) or {}
        for k in list(hist):
            kept = {ts: v for ts, v in hist[k].items() if ts >= threshold}
            if kept:
                hist[k] = kept
            else:
                del hist[k]
    running = (("debeta_mtm_hist", "debeta_mtm"), ("debeta_invsum_hist", "debeta_invsum"),
               ("debeta_capbuy_hist", "capture_buy_sums"), ("debeta_capsell_hist", "capture_sell_sums"),
               ("debeta_realbuy_hist", "realized_buy_sums"), ("debeta_realsell_hist", "realized_sell_sums"),
               ("debeta_captkbuy_hist", "capture_taker_buy_sums"), ("debeta_captksell_hist", "capture_taker_sell_sums"),
               ("debeta_cp_hist", "debeta_cp"), ("debeta_heldn_hist", "debeta_heldn"),
               ("debeta_heldinv_hist", "debeta_heldinv"), ("debeta_helddrift_hist", "debeta_helddrift"),
               ("debeta_notional_hist", "debeta_notional"),
               ("debeta_mtm_alt_hist", "debeta_mtm_alt"), ("debeta_invsum_alt_hist", "debeta_invsum_alt"),
               ("debeta_maker_buy_notional_hist", "debeta_maker_buy_notional"),
               ("debeta_maker_sell_notional_hist", "debeta_maker_sell_notional"),
               ("debeta_at_best_hist", "debeta_at_best"), ("debeta_best_size_hist", "debeta_best_size"),
               ("debeta_conj_hist", "debeta_conj"))
    for hist_name, sum_name in running:
        sums = sum_hist_2level(getattr(self, hist_name, None) or {})
        setattr(self, sum_name, defaultdict(lambda: defaultdict(float), {u: defaultdict(float, b) for u, b in sums.items()}))
    for _c, _h in list(_cpc_hist.items()):
        for k1 in list(_h):
            for k2 in list(_h[k1]):
                kept = {ts: v for ts, v in _h[k1][k2].items() if ts >= threshold}
                if kept:
                    _h[k1][k2] = kept
                else:
                    del _h[k1][k2]
            if not _h[k1]:
                del _h[k1]
        self.debeta_cpc[_c] = sum_hist_2level(_h)
    for hist_name, sum_name in (("debeta_invn_hist", "debeta_invn"), ("debeta_drift_hist", "debeta_drift"),
                                ("debeta_invn_alt_hist", "debeta_invn_alt"), ("debeta_drift_alt_hist", "debeta_drift_alt"),
                                ("debeta_conj_farm_hist", "debeta_conj_farm")):
        setattr(self, sum_name, defaultdict(float, sum_hist_1level(getattr(self, hist_name, None) or {})))
    inv = getattr(self, "debeta_inv", None)
    inv_note = ""
    if inv is not None:
        if inventory_correction:
            # {"positions": {book: {uid: qty}}, "hotkeys": {uid: hotkey}} gates each uid on the hotkey that held
            # the slot at the previous run's end: a slot that changed hands since had its inventory reset
            # already and carries nothing to subtract. A bare {book: {uid: qty}} applies to every uid.
            positions = inventory_correction.get("positions", inventory_correction)
            gate = inventory_correction.get("hotkeys") if isinstance(inventory_correction.get("positions"), dict) else None
            current = list(getattr(self, "hotkeys", None) or [])
            fixed = skipped = 0
            for b, by_uid in positions.items():
                for u, q in (by_uid or {}).items():
                    if gate is not None:
                        held = current[int(u)] if int(u) < len(current) else None
                        was = gate.get(str(u), gate.get(int(u)))
                        # a uid outside the metagraph on both sides (the validator's own agent) cannot have
                        # changed hands; a uid with a hotkey on either side is corrected only when it matches
                        if (held is not None or was is not None) and was != held:
                            skipped += 1
                            continue
                    inv[int(b)][int(u)] -= float(q)
                    fixed += 1
            inv_note = (f"; fill-stream inventory corrected on {fixed} (book, uid) positions"
                        + (f", {skipped} skipped on slots that changed hands" if skipped else ""))
        else:
            self.debeta_inv = defaultdict(lambda: defaultdict(float))
            self.debeta_pfirst = {}
            self.debeta_plast = {}
            self.debeta_mark_state = {}
            self.debeta_inv_alt = defaultdict(lambda: defaultdict(float))
            self.debeta_pfirst_alt = {}
            self.debeta_plast_alt = {}
            self.debeta_mark_state_alt = {}
            self.debeta_inv_co = defaultdict(lambda: defaultdict(float))
            self.debeta_adj_co = defaultdict(lambda: defaultdict(float))
            self.debeta_pfirst_co = {}
            self.debeta_plast_co = {}
            self.debeta_mark_state_co = {}
            inv_note = "; fill-stream inventory, last print and mark state reset as the run change would have (no correction supplied)"
    if log:
        log(f"HISTORIES AHEAD OF THE CLOCK: {moved} entries stamped up to {old_end} moved onto the clock at {now} "
            f"(a run change the process did not see); de-beta windows pruned below {threshold} and sums rebuilt{inv_note}")
    return moved


def missed_run_change(previous_ts, incoming_ts, *, fresh_threshold) -> bool:
    """A state update whose clock is behind the one the process holds, on a run that has only just opened, is the
    first update of a run whose start event this process never received: the process went down while the old
    run's end handling was starting the new engine, and came up after the event had been delivered. A checkpoint
    resume also steps the clock back, and never lands near zero: that case is the engine's own resume branch, which
    re-opens the run on the resumed clock (its start event is lost the same way on a full relaunch)."""
    try:
        previous_ts = int(previous_ts or 0)
        incoming_ts = int(incoming_ts or 0)
    except (TypeError, ValueError):
        return False
    return incoming_ts < previous_ts and incoming_ts <= int(fresh_threshold)


def stamps_ahead_of_clock(self) -> dict:
    """How far the furthest stamp in any history sits ahead of the clock, and in which history: every structure
    whose innermost dicts are keyed by stamps (the guard's own test, an int above 1e11), the per-entry legs among
    them, read in full (about a tenth of a second on a 384-book state). The scoring service reads its replica with
    each score and ships the reading with it (history_clock_health)."""
    now = int(getattr(self, "simulation_timestamp", 0) or 0)
    best, where = now, ""
    for name, value in vars(self).items():
        if not isinstance(value, dict):
            continue
        stack = [value]
        while stack:
            d = stack.pop()
            if not d:
                continue
            first = next(iter(d))
            if isinstance(first, int) and not isinstance(first, bool) and first > 10**11:
                try:
                    top = max(d)
                except TypeError:
                    top = max(k for k in d if isinstance(k, int))
                if top > best:
                    best, where = top, name
            else:
                stack.extend(v for v in d.values() if isinstance(v, dict))
    return {"ahead_ns": int(best - now), "history": where}


def note_service_clock(self, reading, log=None) -> None:
    """Main keeps the scoring service's reading of its histories (stamps_ahead_of_clock) for the gauge, and logs it
    when it turns, not at every score: the first stamp ahead, a different history, and the return to the clock."""
    if not isinstance(reading, dict):
        return
    previous = getattr(self, "service_clock", None) or {}
    self.service_clock = reading
    if log is None:
        return
    ahead, was = int(reading.get("ahead_ns") or 0), int(previous.get("ahead_ns") or 0)
    if ahead > 0 and (was <= 0 or reading.get("history") != previous.get("history")):
        log(f"[SCORING-PROC] HISTORIES AHEAD OF THE CLOCK in the scoring service: {reading.get('history')} holds a "
            f"stamp {ahead / 1e9:.0f} s ahead (a run change its replica did not apply)")
    elif ahead <= 0 < was:
        log("[SCORING-PROC] the scoring service's histories are back on the clock")


def history_clock_health(self) -> dict:
    """What a dashboard needs to see a run change that was not applied: how far the furthest stamp sits ahead of
    the clock (0 when clean), and the counters of the two repairs. Main reads its per-book inventory history, which
    every run change shifts with the rest of main's; the scoring service, which alone runs the per-entry legs and puts
    them back after a re-INIT, reads every history of its replica and ships the reading with its scores, and while it
    runs the gauge is the larger of the two. A resume to an engine checkpoint is counted apart: reloaded from the
    validator's snapshot there, or re-opened without one (the replayed stretch then counts twice in every window and
    the positions held at the checkpoint are reset). The last two count the states handed twice and the states never
    seen (note_state_order)."""
    now = int(getattr(self, "simulation_timestamp", 0) or 0)
    ahead = 0
    for tsd in (getattr(self, "debeta_invn_hist", None) or {}).values():
        if tsd:
            gap = max(tsd) - now
            if gap > ahead:
                ahead = gap
    if getattr(self, "_scoring_shadow", None) is not None:
        shipped = getattr(self, "service_clock", None) or {}
        ahead = max(ahead, int(shipped.get("ahead_ns") or 0))
    return {
        "history_stamp_ahead_ns": int(ahead),
        "run_changes_recovered": int(getattr(self, "_run_changes_recovered", 0) or 0),
        "histories_rebased_at_load": int(getattr(self, "_histories_rebased_at_load", 0) or 0),
        "resumes_restored": int(getattr(self, "_resumes_restored", 0) or 0),
        "resumes_unrestored": int(getattr(self, "_resumes_unrestored", 0) or 0),
        "states_repeated": int(getattr(self, "_states_repeated", 0) or 0),
        "states_skipped": int(getattr(self, "_states_skipped", 0) or 0),
    }


def _taker_pair(self):
    """The taker-leg pair the captured basis also books into, or None when the validator carries none (an older
    version's state); the making pool subtracts it from the captured pair."""
    names = ('capture_taker_buy_sums', 'capture_taker_sell_sums', 'debeta_captkbuy_hist', 'debeta_captksell_hist')
    parts = tuple(getattr(self, n, None) for n in names)
    return None if any(p is None for p in parts) else parts


def init_otr_state(self) -> None:
    """The order-to-trade reading's histories and running sums and the dust-fill reading's,
    created when absent: a state restored from before them starts them empty."""
    for _name in ('debeta_msg_hist', 'debeta_fill_hist', 'debeta_msgs', 'debeta_fills',
                  'debeta_dusttake_hist', 'debeta_dustmake_hist', 'debeta_dusttakes', 'debeta_dustmakes'):
        if not isinstance(getattr(self, _name, None), dict):
            setattr(self, _name, {})


def reset_agent_histories(self, uid: int, book_ids: list) -> None:
    """Zero one UID's history/scoring structures (deregistration reset).

    Extracted from SimulationEngine.apply_resets so main AND the shadow scoring
    service run the SAME zeroing (the shadow receives a ("resets", uids) frame).
    Main-only bookkeeping (miner_stats, deregistered_uids, publish flags,
    unnormalized_scores) stays in apply_resets.

    Args:
        uid: The uid whose structures are zeroed.
        book_ids: The books to zero across.
    """
    self.kappa_values[uid] = {
        'books': {bookId: None for bookId in book_ids},
        'books_weighted': {bookId: None for bookId in book_ids},
        'total': None, 'average': None, 'median': None,
        'normalized_average': 0.0, 'normalized_median': 0.0,
        'normalized_total': 0.0,
        'activity_weighted_normalized_median': 0.0,
        'penalty': 0.0, 'score': 0.0,
    }
    # Evict the kappa fingerprint-cache entry for the reused slot so a stale (old-occupant) entry can
    # never be served after the reset (belt-and-suspenders alongside the dereg-first guard in kappa_3).
    if hasattr(self, 'kappa_cache'):
        self.kappa_cache.pop(uid, None)
    self.activity_factors[uid] = {bookId: 0.0 for bookId in book_ids}
    self.pnl_factors[uid] = {bookId: 1.0 for bookId in book_ids}
    self.inventory_history[uid] = {}
    if getattr(self, 'inventory_quote', None) is not None:
        self.inventory_quote.pop(uid, None)
    # a block's fills still waiting out the impact window: a new miner on the uid inherits none of them
    _pend = getattr(self, 'debeta_pending_inv', None)
    if isinstance(_pend, dict):
        for _b in list(_pend.keys()):
            _kept = [r for r in _pend[_b] if len(r) > 1 and int(r[1]) != int(uid)]
            if _kept:
                _pend[_b] = _kept
            else:
                _pend.pop(_b, None)
    for _name in ('debeta_msg_hist', 'debeta_fill_hist', 'debeta_msgs', 'debeta_fills',
                  'debeta_dusttake_hist', 'debeta_dustmake_hist', 'debeta_dusttakes', 'debeta_dustmakes'):
        if isinstance(getattr(self, _name, None), dict):
            getattr(self, _name).pop(uid, None)
    # the skill persistence history (scoring.debeta.skill_persist_windows): a new occupant starts with none
    for _hist in (getattr(self, '_debeta_rule_history', None) or {}).values():
        if isinstance(_hist, dict):
            _hist.pop(uid, None)
    self.trade_volumes[uid] = {
        bookId: {'total': {}, 'maker': {}, 'taker': {}, 'self': {}}
        for bookId in book_ids
    }
    for book_id in book_ids:
        self.volume_sums[uid][book_id] = 0.0
        self.maker_volume_sums[uid][book_id] = 0.0
        self.taker_volume_sums[uid][book_id] = 0.0
        self.self_volume_sums[uid][book_id] = 0.0
    self.roundtrip_volumes[uid] = defaultdict(lambda: defaultdict(float))
    for book_id in book_ids:
        self.roundtrip_volume_sums[uid][book_id] = 0.0
    # De-beta (P8/E5/P11): a reused UID must NOT inherit the deregistered miner's making/skill/
    # counterparty accumulation. Clear this UID from every de-beta accumulator (only present when
    # de-beta is enabled; getattr guards the off/shadow case).
    # uid-keyed running sums + their timestamped histories (invn/drift are book-keyed, not per-uid).
    for _n in ('capture_buy_sums', 'capture_sell_sums', 'realized_buy_sums', 'realized_sell_sums', 'debeta_mtm', 'debeta_invsum',
               'capture_taker_buy_sums', 'capture_taker_sell_sums', 'debeta_captkbuy_hist', 'debeta_captksell_hist',
               'debeta_heldn', 'debeta_heldinv', 'debeta_helddrift', 'debeta_notional',
               'debeta_capbuy_hist', 'debeta_capsell_hist', 'debeta_realbuy_hist', 'debeta_realsell_hist', 'debeta_mtm_hist', 'debeta_invsum_hist',
               'debeta_heldn_hist', 'debeta_heldinv_hist', 'debeta_helddrift_hist', 'debeta_notional_hist',
               'debeta_mtm_alt', 'debeta_invsum_alt', 'debeta_mtm_alt_hist', 'debeta_invsum_alt_hist',
               'debeta_mtm_co', 'debeta_invsum_co', 'debeta_mtm_co_hist', 'debeta_invsum_co_hist', 'debeta_adj_co',
               'debeta_maker_buy_notional', 'debeta_maker_sell_notional', 'debeta_at_best', 'debeta_best_size',
               'debeta_maker_buy_notional_hist', 'debeta_maker_sell_notional_hist', 'debeta_at_best_hist', 'debeta_best_size_hist',
               'debeta_conj', 'debeta_conj_hist', '_fills_applied_last'):
        _d = getattr(self, _n, None)
        if _d is not None:
            _d.pop(uid, None)
    # the run-boundary handover's carried shares and the classes' kept vectors lose the uid too (0.6.6)
    for _vecs in ((getattr(self, '_debeta_class_vectors', None) or {}),
                  ((getattr(self, '_debeta_handover', None) or {}).get('carried') or {})):
        for _legs in _vecs.values():
            for _leg in (_legs or {}).values():
                if isinstance(_leg, dict):
                    _leg.pop(uid, None)
    for _inv in (getattr(self, 'debeta_inv', None), getattr(self, 'debeta_inv_alt', None), getattr(self, 'debeta_inv_co', None)):
        if _inv is not None:
            for _b in list(_inv.keys()):
                _inv[_b].pop(uid, None)
    # fills still queued for their mark settle after the reset, so the uid's side of each is dropped from the queues
    drop_uid_from_pending(getattr(self, 'debeta_capture_mid', None), uid)
    clear_counterparty_rows(self, uid)    # UID as a maker AND as a counterparty of other makers, pooled and per class
    self.realized_pnl_history[uid] = {}
    if hasattr(self, 'agent_pnl_by_book'):
        self.agent_pnl_by_book.pop(uid, None)
        self.agent_pnl_total.pop(uid, None)
    self.open_positions[uid] = defaultdict(lambda: {
        'longs': deque(), 'shorts': deque()
    })
    self.initial_balances[uid] = {
        bookId: {'BASE': None, 'QUOTE': None, 'WEALTH': None}
        for bookId in book_ids
    }
    self.recent_miner_trades[uid] = {bookId: [] for bookId in book_ids}


_RESET_NOTICE_TYPES = frozenset({
    'RDRA', 'RESPONSE_DISTRIBUTED_RESET_AGENT',
    'ERDRA', 'ERROR_RESPONSE_DISTRIBUTED_RESET_AGENT',
})


def collect_reset_uids(state, validator_uid: int):
    """Scan the validator's own notices in `state` for agent-reset results.

    Returns (pending_uids, failed_resets). Shared by main's collect_resets and
    the scoring service: BOTH sides derive resets from the same teed state and
    apply them at the same position (right after that round's volume update),
    which makes the reset transition deterministic by construction — a reset
    delivered via a separate control frame raced the round stream and left the
    two sides one round apart on the reset uid's history.
    """
    pending, failed = set(), []
    notices = state.notices.get(validator_uid, []) if isinstance(state.notices, dict) else []
    for notice in notices:
        if notice.get('y') in _RESET_NOTICE_TYPES:
            for reset in notice.get('r', []):
                if reset.get('u'):
                    pending.add(reset['a'])
                else:
                    failed.append(reset)
    return pending, failed


def class_of_book(self, book_id):
    """The asset class of a canonical book id on this layout, from the class map the scorer uses; None on a
    single market. Cached against the simulation object, so the per-fill lookup costs a dict read."""
    sim = getattr(self, 'simulation', None)
    sc = getattr(self, 'simulation_config', None)
    key = (id(sim), id(sc))
    cache = getattr(self, '_debeta_class_map_cache', None)
    if not cache or cache[0] != key:
        from taos.im.validator.reward import class_map
        try:
            cmap = class_map(self)
        except Exception:
            cmap = {}
        cache = (key, cmap)
        self._debeta_class_map_cache = cache
    return cache[1].get(int(book_id))


def accumulate_counterparty_rows(self, book_id, trades, *, ts):
    """One book's trade batch into the pooled counterparty rows (P11 as deployed on a single market, and the
    tether everywhere) and into the book's class rows (P11 within the class under a multi-asset layout)."""
    accumulate_counterparties(self.debeta_cp, book_id, trades, cp_hist=self.debeta_cp_hist, ts=ts)
    cls = class_of_book(self, book_id)
    if cls is None:
        return
    if not isinstance(getattr(self, 'debeta_cpc', None), dict):
        self.debeta_cpc = {}
    if not isinstance(getattr(self, 'debeta_cpc_hist', None), dict):
        self.debeta_cpc_hist = {}
    accumulate_counterparties(self.debeta_cpc.setdefault(cls, {}), book_id, trades,
                              cp_hist=self.debeta_cpc_hist.setdefault(cls, {}), ts=ts)


def clear_counterparty_rows(self, uid):
    """Drop a uid from the counterparty rows as a maker and as a counterparty of every other maker, in the pooled
    rows and in every class's rows, so a slot's new occupant inherits no concentration."""
    for _n in ('debeta_cp', 'debeta_cp_hist'):
        _cp = getattr(self, _n, None)
        if _cp is not None:
            _cp.pop(uid, None)
            for _m in list(_cp.keys()):
                _cp[_m].pop(uid, None)
    for _n in ('debeta_cpc', 'debeta_cpc_hist'):
        _by = getattr(self, _n, None)
        if isinstance(_by, dict):
            for _cp in _by.values():
                _cp.pop(uid, None)
                for _m in list(_cp.keys()):
                    _cp[_m].pop(uid, None)
