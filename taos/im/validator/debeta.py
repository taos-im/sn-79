"""De-beta scoring component: balanced two-sided spread capture (making) + directional-skill
(kappa-of-alpha), drift-riding stripped. Combined, rank-weighted by w_make (operator dial).

Two properties are deliberate and load-bearing:

  Making credit is BALANCED and proportional: two-sided capture measured against a centred mid, with a
  counterparty-concentration discount (p11_discount) so credit earned repeatedly from the same small set
  of counterparties is worth less than the same capture spread across the field. Resistance here is
  economic rather than identity-based, and the making weight is kept modest.

  Directional skill requires magnitude as well as consistency: a per-book alpha must clear a magnitude
  floor before it counts, and skill is assessed across books rather than from a single one. Consistency
  at negligible size is not skill.

ALWAYS COMPUTED, WEIGHTED IN BY ONE DIAL. trade.py accumulates per-uid/book buy/sell capture and
the inventory mark-to-market path unconditionally; persistence.py and report.py carry the sums
across restarts and snapshots; reward.py computes the scores every cycle and blends them into the
trading score by --scoring.debeta.weight (default 0.0: legacy emissions with the decomposition
fully published; 1.0: full replacement). The old --scoring.debeta.enabled boolean is deprecated
and ignored.
"""
import bisect
import statistics
from bisect import bisect_left, insort
from collections import defaultdict, deque


# --- timestamped-history helpers (mirror trade.py's volume-history machinery) ------------------------
# Every windowed de-beta accumulator is a running SUM plus a {..., ts: increment} history, so it can be
# live-pruned and shifted at a sim boundary exactly like trade_volumes. Invariant: running == sum(history
# within window). These helpers keep that invariant. See SCORING_PATH_ARCHITECTURE.md §7.

def _hadd2(hist, k1, k2, ts, val):
    d = hist.setdefault(k1, {}).setdefault(k2, {})
    d[ts] = d.get(ts, 0.0) + val


def _hadd1(hist, k, ts, val):
    d = hist.setdefault(k, {})
    d[ts] = d.get(ts, 0.0) + val


def prune_hist_2level(hist, running, threshold):
    """hist {k1:{k2:{ts:val}}}, running {k1:{k2:val}}. Drop ts<threshold, subtract pruned mass from
    running. Keeps running == sum(kept). A pair whose history empties is removed from both maps: it has
    no fills inside the window, and a key left behind would carry a running total of a floating-point
    residue into every pool built from the map (the skill floor's median, kappa's book count), where
    such residues accumulate until they outnumber the live pairs.

    Args:
        hist: ``{k1: {k2: {ts: val}}}`` history, pruned in place.
        running: ``{k1: {k2: val}}`` running totals, reduced by the pruned mass.
        threshold: Timestamps strictly below this are dropped.
    """
    for k1 in list(hist):
        d2 = hist[k1]
        for k2 in list(d2):
            tsd = d2[k2]
            pruned = 0.0
            keep = {}
            for ts, v in tsd.items():
                if ts >= threshold:
                    keep[ts] = v
                else:
                    pruned += v
            if len(keep) != len(tsd):
                d2[k2] = keep
                if pruned and k1 in running and k2 in running.get(k1, {}):
                    running[k1][k2] = running[k1][k2] - pruned
            if not keep:
                del d2[k2]
                if k1 in running:
                    running[k1].pop(k2, None)
        if not d2:
            del hist[k1]
            if k1 in running and not running[k1]:
                del running[k1]


def prune_hist_1level(hist, running, threshold):
    """hist {k:{ts:val}}, running {k:val}. A key whose history empties is removed from both maps, for
    the reason given on prune_hist_2level.

    Args:
        hist: ``{k: {ts: val}}`` history, pruned in place.
        running: ``{k: val}`` running totals, reduced by the pruned mass.
        threshold: Timestamps strictly below this are dropped.
    """
    for k in list(hist):
        tsd = hist[k]
        pruned = 0.0
        keep = {}
        for ts, v in tsd.items():
            if ts >= threshold:
                keep[ts] = v
            else:
                pruned += v
        if len(keep) != len(tsd):
            hist[k] = keep
            if pruned and k in running:
                running[k] = running[k] - pruned
        if not keep:
            del hist[k]
            running.pop(k, None)


def shift_hist_2level(hist, running, old_ts, new_ts, threshold):
    """Remap every ts (new = new_ts-(old_ts-ts)); prune those still outside threshold on the new clock;

    Args:
        hist: ``{k1: {k2: {ts: val}}}`` history, remapped and pruned in place.
        running: ``{k1: {k2: val}}`` running totals, reduced by any pruned mass.
        old_ts: The clock the stored timestamps were recorded on.
        new_ts: The clock they are being remapped onto.
        threshold: Remapped timestamps strictly below this are dropped.
    subtract pruned mass from running. Values unchanged, so running stays == sum(kept)."""
    for k1, d2 in list(hist.items()):
        for k2, tsd in list(d2.items()):
            newd = {}
            pruned = 0.0
            for ts, v in tsd.items():
                nts = new_ts - (old_ts - ts)
                if nts >= threshold:
                    newd[nts] = newd.get(nts, 0.0) + v
                else:
                    pruned += v
            d2[k2] = newd
            if pruned and k1 in running and k2 in running.get(k1, {}):
                running[k1][k2] = running[k1][k2] - pruned
            if not newd:
                del d2[k2]
                if k1 in running:
                    running[k1].pop(k2, None)
        if not d2:
            del hist[k1]
            if k1 in running and not running[k1]:
                del running[k1]


def shift_hist_1level(hist, running, old_ts, new_ts, threshold):
    """Age a one-level history window forward, dropping entries older than the threshold.

    Args:
        hist: The history mapping being aged.
        running: The running total to adjust as entries drop.
        old_ts: Previous window edge.
        new_ts: New window edge.
        threshold: Age limit for retained entries.
    """
    for k, tsd in list(hist.items()):
        newd = {}
        pruned = 0.0
        for ts, v in tsd.items():
            nts = new_ts - (old_ts - ts)
            if nts >= threshold:
                newd[nts] = newd.get(nts, 0.0) + v
            else:
                pruned += v
        hist[k] = newd
        if pruned and k in running:
            running[k] = running[k] - pruned


def sum_hist_2level(hist):
    """{k1:{k2:{ts:val}}} -> {k1:{k2: sum}}. Rebuilds a running sum from its history (used on load, so
    running == sum(history) holds by construction)."""
    return {k1: {k2: sum(tsd.values()) for k2, tsd in d2.items()} for k1, d2 in hist.items()}


def sum_hist_1level(hist):
    """{k:{ts:val}} -> {k: sum}."""
    return {k: sum(tsd.values()) for k, tsd in hist.items()}


def centered_mid(prices, W):
    """Symmetric (non-lagging) benchmark mid. In a pure trend it equals the current price, so capture
    measures only deviation from the trend line (drift removed). W = half-window in trades."""
    n = len(prices)
    if n == 0:
        return []
    csum = [0.0]
    for p in prices:
        csum.append(csum[-1] + p)
    mid = []
    for i in range(n):
        lo = max(0, i - W)
        hi = min(n, i + W + 1)
        mid.append((csum[hi] - csum[lo]) / (hi - lo))
    return mid


# A print below this fraction of its window's typical background-sided size takes no part in the capture mid;
# a print of real size still shapes it.
DUST_FLOOR_FRAC = 0.1


def _background_sided(t):
    ma, ta = t.get("Ma", -1), t.get("Ta", -1)
    return (ma is None or ma < 0) or (ta is None or ta < 0)


def _typical_size(sizes, min_size=0.0):
    """The median size of the given prints among those at or above the book's minimum order size. A print below the
    minimum can only be the residual of a partial fill, so residual dust cannot vote the reference down; a flood of
    minimum-size prints can pull the median no lower than that minimum, which keeps the floor above any residual."""
    voters = sorted(s for s in sizes if s > 0.0 and s >= min_size)
    if not voters:
        return 0.0
    return voters[len(voters) // 2]


FLOOR_REFERENCE_PRINTS = 256   # the trailing voters a book's dust floor is read from


def _push_floor_reference(sorted_sizes, fifo, size, bg, min_size, n=FLOOR_REFERENCE_PRINTS):
    """Admit a print to a book's floor reference, the trailing n background-sided prints at or above the minimum
    order size, kept as two plain lists (sorted, and in arrival order for eviction) so the state snapshots and
    persists as data; return the floor as of this print. Fixed per print on arrival, so the batch and the live path
    read the same floor for the same print whatever the batching."""
    if bg and size > 0.0 and size >= min_size:
        bisect.insort(sorted_sizes, size)
        fifo.append(size)
        if len(fifo) > n:
            old = fifo.pop(0)
            del sorted_sizes[bisect.bisect_left(sorted_sizes, old)]
    return DUST_FLOOR_FRAC * sorted_sizes[len(sorted_sizes) // 2] if sorted_sizes else 0.0


def running_floors(sizes, bg, min_size=0.0):
    """Each print's dust floor in sequence: DUST_FLOOR_FRAC of the median size of the trailing qualifying
    background-sided prints up to and including it (a book that has seen none yet has floor 0: every print takes
    part)."""
    srt, fifo, ms = [], [], float(min_size or 0.0)
    return [_push_floor_reference(srt, fifo, float(s), bool(b), ms) for s, b in zip(sizes, bg)]


# How far, in multiples of W, a fill's capture window reaches past prints that do not vote for the W prints a side that
# do. Prints that take no part in the mid must not take a voter's place in the window either: otherwise a fill wrapped
# in them becomes its own reference and books nothing.
CAPTURE_REACH_WINDOWS = 8


CAPTURE_MARKET_MIN = 5   # with market votes on: the fewest background-sided votes a side a capture mid reaches for


def _clears(size, floor):
    return size > 0.0 and size >= floor


def _vote_weight(size, floor):
    """A voter's weight in the capture mid: its size up to the median background print the floor is taken from
    (the floor over DUST_FLOOR_FRAC), so a small print moves the reference by its size and a print of any larger
    size counts as one median print; before a book has a floor reference every voter weighs the same."""
    if floor <= 0.0:
        return 1.0
    return min(size, floor / DUST_FLOOR_FRAC)


def _floored_mean_at(prices, sizes, floors, bgs, i, W, reach, market=False):
    """The capture mid of print i, the size-weighted mean of its voters (_vote_weight). The span is print i and the W
    nearest prints on each side that clear its dust floor, looking at most `reach` prints a side, so prints below the
    floor neither vote nor take a voter's place. With `market` (scoring.debeta.capture_market_votes) only the
    background-sided prints of that span vote, and a side holding fewer than CAPTURE_MARKET_MIN of them reaches on,
    within the reach, until it does: a print between two miners then moves no one's mid at any size. None when
    nothing votes."""
    n = len(prices)
    floor = floors[i]

    def votes(j):
        return _clears(sizes[j], floor) and (not market or bgs[j])
    tot, cnt = (prices[i] * _vote_weight(sizes[i], floor), _vote_weight(sizes[i], floor)) if votes(i) else (0.0, 0.0)
    need = CAPTURE_MARKET_MIN if market else 0
    for step in (-1, 1):
        span = mkt = 0
        j, stop = i + step, (max(-1, i - reach - 1) if step < 0 else min(n, i + reach + 1))
        while j != stop and (span < W or mkt < need):
            if _clears(sizes[j], floor):
                span += 1
                if not market or bgs[j]:
                    mkt += 1
                    w = _vote_weight(sizes[j], floor)
                    tot += prices[j] * w
                    cnt += w
            j += step
    return tot / cnt if cnt else None


def centered_mid_floored(prices, sizes, floors, W, bgs=None, reach=None, market=False):
    """The capture mid at each print: the print itself and the W nearest prints on each side that clear the print's own
    dust floor (running_floors), reaching past prints below it up to `reach` prints a side (CAPTURE_REACH_WINDOWS x W
    by default); each voter weighted by its size up to the median print (_vote_weight), and the plain 2W+1 window
    when nothing in it is below the floor. With
    `market` only background-sided prints (`bgs`, _background_sided) vote (see _floored_mean_at). None where nothing
    in reach votes (no reference)."""
    r = int(reach) if reach is not None else CAPTURE_REACH_WINDOWS * W
    flags = bgs if bgs is not None else [True] * len(prices)
    return [_floored_mean_at(prices, sizes, floors, flags, i, W, r, market) for i in range(len(prices))]


def _floored_mid_at(st, idx, W):
    """The capture mid of the live window's print idx, over the prints the window still holds."""
    return _floored_mean_at(st["prices"], st["sizes"], st["floors"], st["bgs"], idx - st["base"], W,
                            CAPTURE_REACH_WINDOWS * W, bool(st.get("market")))


def _forward_complete(st, idx, W):
    """Whether print idx's forward side is settled: W later prints clear its floor (and, with market votes on,
    CAPTURE_MARKET_MIN of them are background-sided), or its whole reach has arrived."""
    reach = CAPTURE_REACH_WINDOWS * W
    if st["n"] - 1 >= idx + reach:
        return True
    sizes, floors, bgs, fi = st["sizes"], st["floors"], st["bgs"], idx - st["base"]
    need = CAPTURE_MARKET_MIN if st.get("market") else 0
    floor, span, mkt = floors[fi], 0, 0
    for j in range(fi + 1, len(sizes)):
        if _clears(sizes[j], floor):
            span += 1
            mkt += bool(bgs[j])
            if span >= W and mkt >= need:
                return True
    return False


def capture_floor_stats(mid_state):
    """The dust floor's footprint per book, read off the live capture window the scorer keeps: the share of the
    window's prints that fall below their floor (what the floor excludes), the floor's current level and the
    window's print count. The reporting payload ships it, and the report publishes it as book_gauges
    capture_dust_share and capture_floor."""
    out = {}
    for book, st in (mid_state or {}).items():
        sizes, floors = (st or {}).get("sizes") or [], (st or {}).get("floors") or []
        # read from W prints before the oldest pending fill, not over the backward reach the window also keeps, so
        # the share reflects the prints around the fills still pending, not the window's older history
        pend, rpend = (st or {}).get("pend") or [], (st or {}).get("rpend") or []
        end = int((st or {}).get("n", len(sizes)))
        oldest = min((pend[0][0] if pend else end), (rpend[0][0] if rpend else end))
        start = max(0, oldest - int((st or {}).get("W", 15)) - int((st or {}).get("base", 0)))
        sizes, floors = sizes[start:], floors[start:]
        n = min(len(sizes), len(floors))
        if n == 0:
            continue
        dust = sum(1 for s, f in zip(sizes, floors) if s < f)
        out[int(book)] = {"floor": float(floors[-1]), "dust_share": dust / n, "n": n}
    return out


def capture_settle_counts(mid_state):
    """Per book, the capture fills settled with a complete forward side and those settled cut (stale or drained
    before W later prints cleared their floor), counted since the book's live window began."""
    out = {}
    for book, st in (mid_state or {}).items():
        full, cut = int((st or {}).get("n_full", 0)), int((st or {}).get("n_cut", 0))
        if full or cut:
            out[int(book)] = {"full": full, "cut": cut}
    return out


def capture_settle_by_class(counts, class_of):
    """capture_settle_counts summed per asset class (class_of: {book: class}; a book it lacks, or a single market,
    is class 0), with the cut share: the quantity the class gauges publish."""
    out = {}
    for book, c in (counts or {}).items():
        row = out.setdefault(int((class_of or {}).get(int(book), 0)), {"full": 0, "cut": 0})
        row["full"] += int(c.get("full", 0))
        row["cut"] += int(c.get("cut", 0))
    for row in out.values():
        tot = row["full"] + row["cut"]
        row["cut_share"] = row["cut"] / tot if tot else 0.0
    return out


def caps_from_fills(fills):
    """fills: iterable of (buyer, seller, price, mid, volume). Returns {agent: [buy_cap, sell_cap]}.
    Per-trade buyer capture (mid-price)*v + seller capture (price-mid)*v == 0 (zero-sum: no making
    is created ex nihilo; a ring can only TRANSFER it, hence H1)."""
    caps = defaultdict(lambda: [0.0, 0.0])
    for (buyer, seller, price, mid, vol) in fills:
        if buyer is not None:
            caps[buyer][0] += (mid - price) * vol
        if seller is not None:
            caps[seller][1] += (price - mid) * vol
    return caps


def _uid(x):
    """Coerce a maker/taker id to int, mapping None (a pool/AMM side with no miner) to -1 so the >=0 miner
    guards skip it. Sim 't' events carry int ids (identity); exchange ET notices may carry None."""
    return -1 if x is None else int(x)


def _mark_weight(t):
    """A print's weight in the realized mark: its size when the background market is on at least one side, else 0."""
    ma, ta = t.get("Ma", -1), t.get("Ta", -1)
    bg = (ma is None or ma < 0) or (ta is None or ta < 0)
    return float(t.get("q") or 0.0) if bg else 0.0


def _weighted_mark(prices, weights):
    """Size-weighted average over the background-sided prints of a window; None when the window holds none.

    There is no plain-average fallback: a window without a background-sided print sets no mark."""
    tw = sum(weights)
    if tw > 0:
        return sum(p * w for p, w in zip(prices, weights)) / tw
    return None


MARK_REACH_WINDOWS = 4  # how far, in multiples of W, a mark reaches outward for a background-sided print


def _mark_near(prices, weights, i, W, reach):
    """The mark at print i: the weighted mark of the centered window, widened outward (doubling) to the nearest
    background-sided prints up to `reach` prints each side; None when none is in reach."""
    n = len(prices)
    h = W
    while True:
        lo, hi = max(0, i - h), min(n, i + h + 1)
        m = _weighted_mark(prices[lo:hi], weights[lo:hi])
        if m is not None or h >= reach or (lo == 0 and hi == n):
            return m
        h = min(reach, h * 2)


def centered_mark(prices, weights, W, reach=None):
    """The realized basis's mark at each print: the weighted mark over the symmetric window centered_mid uses,
    reaching outward to the nearest background-sided prints when that window holds none; None where none is in
    reach (MARK_REACH_WINDOWS x W prints each side by default)."""
    n = len(prices)
    r = int(reach) if reach is not None else MARK_REACH_WINDOWS * W
    return [_mark_near(prices, weights, i, W, r) for i in range(n)]


def _capped_mark(t, mark, cap_mid):
    """The mark that books the maker's realized spread on this fill clamped to plus or minus its captured spread, so
    one fill moves a uid's markout quality by at most its own weight (the quality sums over fills before the ratio).
    A fill with no mark in reach books nothing: its mark is its own price."""
    p, q = float(t["p"]), float(t["q"])
    if mark is None or q <= 0.0:
        return p
    cap = abs((float(cap_mid) - p) * q)
    realized_buy = (float(mark) - p) * q
    if abs(realized_buy) <= cap:
        return float(mark)
    return p + (cap if realized_buy > 0 else -cap) / q


def _attribute_capture(buy_sums, sell_sums, book_id, t, mid, buy_hist, sell_hist, ts, maker_only=False,
                       fee_weight=0.0, taker=None):
    """Book one fill's capture against `mid`: buyer gets (mid-price)*q, seller the negation
    (zero-sum per fill under ANY mid, so a degraded mid can shift capture between counterparties
    but never mint it). The maker's side is booked net of `fee_weight` times the maker fee it paid (Mf; a rebate is a
    negative fee and adds): the spread a maker earns after the venue's charge. The taker's side is unchanged.
    `taker` (buy_sums, sell_sums, buy_hist, sell_hist) also receives each taker leg booked here, so the making pool can
    take the taker legs back out of the captured pair: taking never earns making credit."""
    buy_cap = (mid - float(t["p"])) * float(t["q"])
    fee = fee_weight * float(t.get("Mf") or 0.0) if fee_weight else 0.0
    ma = t.get("Ma", -1)
    ta = t.get("Ta", -1)
    buyer, seller = (ta, ma) if int(t["s"]) == 0 else (ma, ta)
    if maker_only:
        # Realized basis: only the liquidity the maker supplied is judged. A taker that trades with the next move
        # marks positive at the horizon, and crediting it would pay taking out of the making pool.
        if buyer != ma:
            buyer = None
        if seller != ma:
            seller = None
    if buyer is not None and buyer >= 0:
        v = buy_cap - (fee if buyer == ma else 0.0)
        buy_sums[buyer][book_id] = buy_sums[buyer].get(book_id, 0.0) + v
        if buy_hist is not None:
            _hadd2(buy_hist, buyer, book_id, ts, v)
        if taker is not None and buyer == ta and buyer != ma:
            _book_taker_leg(taker[0], taker[2], buyer, book_id, ts, v)
    if seller is not None and seller >= 0:
        v = -buy_cap - (fee if seller == ma else 0.0)
        sell_sums[seller][book_id] = sell_sums[seller].get(book_id, 0.0) + v
        if sell_hist is not None:
            _hadd2(sell_hist, seller, book_id, ts, v)
        if taker is not None and seller == ta and seller != ma:
            _book_taker_leg(taker[1], taker[3], seller, book_id, ts, v)


def _book_taker_leg(sums, hist, uid, book_id, ts, v):
    sums.setdefault(uid, {})
    sums[uid][book_id] = sums[uid].get(book_id, 0.0) + v
    if hist is not None:
        _hadd2(hist, uid, book_id, ts, v)


# A pending fill settles on a cut forward side once it has waited this long without W forward prints: long enough
# that a quiet book's fills are judged on the prints after them, short against the scoring lookback.
CAPTURE_FLUSH_NS = 300_000_000_000
REALIZED_HORIZON_NS_DEFAULT = 20_000_000_000  # realized spread: a fill is marked against the mid this far after it (sim time)


def _print_time(t, ts):
    """A print's own simulation time: the wire event's `t`, an offline record's `ts`, else the batch stamp. The
    horizon is measured on this clock; `ts` as passed by the caller is the SAMPLED timestamp that keys the windowed
    histories, and on it every print of a sampling bucket reads alike, so a fill could only mature at the next
    bucket."""
    v = t.get("t")
    if v is None:
        v = t.get("ts")
    if v is None:
        return int(ts) if ts is not None else -1
    return int(v)


def _finalize_ready(st, book_id, buy_sums, sell_sums, W, buy_hist, sell_hist, ts,
                    now_ns, flush_ns, force=False, fee_weight=0.0, taker=None):
    """Finalize every pending fill whose forward window is complete (W prints that clear its floor arrived after it,
    or its whole reach did), stale (older than flush_ns of sim time, so a quiet book cannot hold capture hostage), or
    force-flushed. The window truncates only at genuine stream edges, never at batch edges. Each settled fill is
    counted in the book's state as settled full (n_full) or cut (n_cut), the counts capture_settle_counts reads."""
    pend = st["pend"]
    while pend:
        idx, arrive_ns, t = pend[0]
        full = _forward_complete(st, idx, W)
        if not (force or full or (now_ns is not None and arrive_ns is not None and now_ns - arrive_ns >= flush_ns)):
            break
        key = "n_full" if full else "n_cut"
        st[key] = st.get(key, 0) + 1
        mid = _floored_mid_at(st, idx, W)
        _attribute_capture(buy_sums, sell_sums, book_id, t, mid if mid is not None else float(t["p"]),
                           buy_hist, sell_hist, ts, fee_weight=fee_weight, taker=taker)
        pend.pop(0)
    _trim_window(st, W)


def _trim_window(st, W):
    """Drop the prints no pending fill can still need: everything before the oldest pending fill's backward reach,
    on either queue (capture's `pend`, realized's `rpend`). With no realized queue the window holds at most two
    reaches and the fill; with one, the horizon's prints more."""
    prices, pend = st["prices"], st["pend"]
    rpend = st.get("rpend") or []
    base, n = st["base"], st["n"]
    oldest = min((pend[0][0] if pend else n), (rpend[0][0] if rpend else n))
    new_base = max(base, oldest - CAPTURE_REACH_WINDOWS * W)
    if new_base > base:
        del prices[:new_base - base]
        times = st.get("times")
        if times is not None:
            del times[:new_base - base]
        wts = st.get("wts")
        if wts is not None:
            del wts[:new_base - base]
        for key in ("sizes", "floors", "bgs"):
            lst = st.get(key)
            if lst is not None:
                del lst[:new_base - base]
        st["base"] = new_base


def _finalize_realized_ready(st, book_id, buy_sums, sell_sums, W, buy_hist, sell_hist, ts,
                             now_ns, horizon_ns, flush_ns, force=False, fee_weight=0.0):
    """Realized spread: release every pending fill whose print stream has reached the fill's time
    plus the horizon with a full forward window after that print, or that has waited horizon + flush_ns of sim
    time on a quiet book, or everything when forced. The fill is booked against the centered window around the
    first print at or after the horizon; a fill released stale or forced with no such print is marked against the
    latest window the book has. Same attribution as capture (zero-sum per fill), into the realized sums."""
    prices, times, rpend = st["prices"], st["times"], st["rpend"]
    base, n = st["base"], st["n"]
    while rpend:
        idx, arrive_ns, t = rpend[0]
        j = None
        if arrive_ns is not None and arrive_ns >= 0:
            k = bisect.bisect_left(times, arrive_ns + horizon_ns, max(0, idx - base))
            if k < len(times):
                j = k + base
        # the fill's capture mid bounds its realized spread below, so its capture window must be settled too
        ready = (force or (j is not None and n - 1 >= j + W and _forward_complete(st, idx, W))
                 or (now_ns is not None and arrive_ns is not None and now_ns - arrive_ns >= horizon_ns + flush_ns))
        if not ready:
            break
        if j is None:
            j = n - 1
        wts = st.get("wts") or [0.0] * len(prices)
        mark = _mark_near(prices, wts, j - base, W, MARK_REACH_WINDOWS * W)
        # the fill's own centered window, the captured basis's mid, bounds how much realized spread it can book
        cap_mid = _floored_mid_at(st, max(base, idx), W)
        if cap_mid is None:
            cap_mid = float(t["p"])
        _attribute_capture(buy_sums, sell_sums, book_id, t, _capped_mark(t, mark, cap_mid),
                           buy_hist, sell_hist, ts, maker_only=True, fee_weight=fee_weight)
        rpend.pop(0)


def accumulate_book_capture(buy_sums, sell_sums, book_id, trades, W, *,
                            buy_hist=None, sell_hist=None, ts=None,
                            mid_state=None, flush_ns=CAPTURE_FLUSH_NS,
                            real_buy_sums=None, real_sell_sums=None, real_buy_hist=None, real_sell_hist=None,
                            horizon_ns=None, now_ns=None, min_size=0.0, fee_weight=0.0, market_votes=False,
                            taker=None, dust_out=None):
    """Accumulate per-uid two-sided spread capture for ONE book's ordered trade batch into
    buy_sums / sell_sums ({uid: {book: cap}}), in place. Each `trade` is dict-like with keys
    p (price), q (quantity), s (side), Ma (maker uid), Ta (taker uid). side==0 => taker buys /
    maker sells; side==1 => maker buys / taker sells. buyer captures (mid-price)*q, seller
    (price-mid)*q, vs a non-lagging centered mid. Self-trades (Ma==Ta) earn nothing but their
    prints still shape the mid unless market_votes is on (first-line wash guard; cross-uid rings are netted by P11).

    mid_state=None (offline callers passing a whole run as one batch): the centered mid is computed
    over THIS batch, truncating at its edges. At live print density that truncation is the rule,
    not the exception (a state update carries a few prints a book, so most batches degrade to the
    plain batch mean and few prints see a full window), so live
    callers pass mid_state ({book: st}) to carry the print window ACROSS batches: each fill is held
    (bounded: the prints of two capture reaches per book) until W forward prints clear its floor, then
    booked against its full centered window at the finalizing call's ts. A fill with no W forward
    prints inside flush_ns of sim time finalizes with a truncated forward side, so the lag is
    bounded and a quiet book still settles. Batch shape then cannot move capture: only the print
    stream itself can.

    When buy_hist/sell_hist ({uid:{book:{ts:incr}}}) + ts are given, increments are also recorded
    at ts so the sums can be windowed (pruned/shifted).

    REALIZED SPREAD (behind scoring.debeta.making_basis): when real_buy_sums/real_sell_sums are
    given, every fill is also marked at the first print horizon_ns of sim time after it, against the size-weighted
    average of the background-sided prints in the centered window there (centered_mark)
    (REALIZED_HORIZON_NS_DEFAULT when None) and booked into those sums with the same attribution. Offline, the
    horizon print is found in the batch by each trade's `ts`; live, the fill waits on a second pending queue
    (`rpend`, with the print times kept in `times`) and is released by _finalize_realized_ready. With the realized
    arguments absent nothing here changes."""
    _h = int(horizon_ns) if horizon_ns else REALIZED_HORIZON_NS_DEFAULT
    if mid_state is None:
        prices = [float(t["p"]) for t in trades]
        # a fill in a window where nothing clears the floor has no reference and is graded against its own price,
        # booking nothing
        sizes = [float(t.get("q") or 0.0) for t in trades]
        bgs = [_background_sided(t) for t in trades]
        floors = running_floors(sizes, bgs, float(min_size or 0.0))
        mids = [m if m is not None else p
                for m, p in zip(centered_mid_floored(prices, sizes, floors, W, bgs, market=market_votes), prices)]
        for t, mid in zip(trades, mids):
            if t.get("Ma", -1) == t.get("Ta", -1):
                continue
            _attribute_capture(buy_sums, sell_sums, book_id, t, mid, buy_hist, sell_hist, ts, fee_weight=fee_weight,
                               taker=taker)
        if real_buy_sums is not None:
            times = [_print_time(t, ts if ts is not None else 0) for t in trades]
            marks = centered_mark(prices, [_mark_weight(t) for t in trades], W)
            for i, t in enumerate(trades):
                if t.get("Ma", -1) == t.get("Ta", -1):
                    continue
                k = min(len(times) - 1, bisect.bisect_left(times, times[i] + _h))
                _attribute_capture(real_buy_sums, real_sell_sums, book_id, t, _capped_mark(t, marks[k], mids[i]),
                                   real_buy_hist, real_sell_hist, ts, maker_only=True, fee_weight=fee_weight)
        return
    st = mid_state.setdefault(book_id, {"prices": [], "pend": [], "base": 0, "n": 0})
    st.setdefault("rpend", [])
    times = st.setdefault("times", [])
    if len(times) < len(st["prices"]):
        # a print window carried from before the realized queue existed: pad so the lists stay parallel
        times[:0] = [-1] * (len(st["prices"]) - len(times))
    wts = st.setdefault("wts", [])
    if len(wts) < len(st["prices"]):
        # carried from before the weighted mark: those prints count as unweighted until they leave the window
        wts[:0] = [0.0] * (len(st["prices"]) - len(wts))
    sizes, floors = st.setdefault("sizes", []), st.setdefault("floors", [])
    if len(sizes) < len(st["prices"]):
        # prints persisted without a size or a floor take part unconditionally until they leave the window
        sizes[:0] = [float("inf")] * (len(st["prices"]) - len(sizes))
        floors[:0] = [0.0] * (len(st["prices"]) - len(floors))
    bgs = st.setdefault("bgs", [])
    if len(bgs) < len(st["prices"]):
        # prints persisted without their vote flag vote, as they did before the flag existed, until they leave
        bgs[:0] = [True] * (len(st["prices"]) - len(bgs))
    ref_sorted, ref_fifo = st.setdefault("ref_sorted", []), st.setdefault("ref_fifo", [])
    st["min_size"] = float(min_size or 0.0)   # the book's minimum order size, the reference's voting bar
    st["W"] = int(W)
    st["market"] = bool(market_votes)   # scoring.debeta.capture_market_votes, read by _floored_mid_at and the readiness
    # two clocks: `ts` (sampled) keys the windowed histories; the prints' own times and `now` (the update's time)
    # measure the horizon and the flush grace, so a fill matures when the market has moved on, not when a bucket ends
    _now = int(now_ns) if now_ns is not None else ts
    for t in trades:
        st["prices"].append(float(t["p"]))
        pt = _print_time(t, ts)
        times.append(pt)
        wts.append(_mark_weight(t))
        sizes.append(float(t.get("q") or 0.0))
        bgs.append(_background_sided(t))
        floors.append(_push_floor_reference(ref_sorted, ref_fifo, sizes[-1], bgs[-1], st["min_size"]))
        if dust_out is not None and sizes[-1] < floors[-1]:
            # a print under its floor, by its miner sides: the taker's take, the maker's make; a
            # background side is nobody's reading
            for side, uid in (("takes", t.get("Ta")), ("makes", t.get("Ma"))):
                if uid is not None and int(uid) >= 0:
                    dust_out.setdefault(int(uid), {"takes": 0, "makes": 0})[side] += 1
        if t.get("Ma", -1) != t.get("Ta", -1):
            st["pend"].append((st["n"], pt, t))
            # only fills with a miner on either side can earn or pay realized spread; background-on-background
            # prints shape the mid but never wait on the queue (it would otherwise hold the horizon's prints twice)
            if real_buy_sums is not None and ((t.get("Ma") or -1) >= 0 or (t.get("Ta") or -1) >= 0):
                st["rpend"].append((st["n"], pt, t))
        st["n"] += 1
    _finalize_ready(st, book_id, buy_sums, sell_sums, W, buy_hist, sell_hist, ts, _now, flush_ns, fee_weight=fee_weight,
                    taker=taker)
    if real_buy_sums is not None:
        _finalize_realized_ready(st, book_id, real_buy_sums, real_sell_sums, W, real_buy_hist, real_sell_hist, ts, _now, _h,
                                 flush_ns, fee_weight=fee_weight)
        _trim_window(st, W)


def drop_uid_from_pending(mid_state, uid):
    """At a reset, the departed uid's side of every fill still queued for its capture mark (`pend`) or its realized
    mark (`rpend`) is dropped, so the next miner on the slot does not settle the departed miner's last fills; the
    counterparty's side stays queued. The fill is copied, not edited, since both queues hold the same object."""
    u = int(uid)
    for st in (mid_state or {}).values():
        for key in ("pend", "rpend"):
            queue = st.get(key)
            if not queue:
                continue
            out = []
            for item in queue:
                t = item[2]
                if t.get("Ma") == u or t.get("Ta") == u:
                    t = dict(t)
                    for side in ("Ma", "Ta"):
                        if t.get(side) == u:
                            t[side] = -1
                    item = type(item)((item[0], item[1], t)) if isinstance(item, tuple) else [item[0], item[1], t]
                out.append(item)
            st[key] = out


def flush_capture_state(mid_state, buy_sums, sell_sums, W, *,
                        buy_hist=None, sell_hist=None, ts=None,
                        flush_ns=CAPTURE_FLUSH_NS, force=False,
                        real_buy_sums=None, real_sell_sums=None, real_buy_hist=None, real_sell_hist=None,
                        horizon_ns=None, now_ns=None, fee_weight=0.0, taker=None):
    """Finalize stale pending fills on EVERY book (books with no new trades never reach
    accumulate_book_capture, so the live loop calls this each cycle; force=True drains everything,
    for offline end-of-run and the sim-boundary re-base). With the realized arguments, the realized
    queue is drained on the same terms (stale after horizon + flush_ns of the update's own clock `now_ns`, or
    forced); `ts` keys the histories."""
    _h = int(horizon_ns) if horizon_ns else REALIZED_HORIZON_NS_DEFAULT
    _now = int(now_ns) if now_ns is not None else ts
    for book_id, st in mid_state.items():
        _finalize_ready(st, book_id, buy_sums, sell_sums, W, buy_hist, sell_hist, ts,
                        _now, flush_ns, force=force, fee_weight=fee_weight, taker=taker)
        if real_buy_sums is not None and st.get("rpend"):
            st.setdefault("times", [])
            _finalize_realized_ready(st, book_id, real_buy_sums, real_sell_sums, W, real_buy_hist, real_sell_hist, ts,
                                     _now, _h, flush_ns, force=force, fee_weight=fee_weight)
            _trim_window(st, W)


def balanced_reward(caps):
    """{agent: [buy_cap, sell_cap]} -> {agent: 2*min(buy_cap, sell_cap)} clamped at 0. The MAKING
    (liquidity) component: genuine two-sided spread capture; a one-sided accumulator/drift-rider -> ~0."""
    return {a: max(0.0, 2.0 * min(bc, sc)) for a, (bc, sc) in caps.items()}


def balanced_reward_per_book(capture_buy_sums, capture_sell_sums, uids):
    """Two-sided capture summed PER BOOK: sum_b 2*min(buy_b, sell_b), clamped at 0.

    Two-sidedness must hold on each book separately: capture is a fill-level quantity, so summing
    the sides before taking the minimum does not measure it. Strictly tighter than balanced_reward,
    since min is subadditive and the clamp is on the total, so this can only lower a score.
    """
    out = {}
    for u in uids:
        cb = capture_buy_sums.get(u) or {}
        cs = capture_sell_sums.get(u) or {}
        tot = 0.0
        for b in set(cb) | set(cs):
            # The clamp belongs on the total, not here. Capture is (mid - p) * q and is genuinely
            # negative on 43% of per-book values, so clamping inside the loop would drop a miner's
            # loss-making books instead of counting them, breaking the subadditivity the docstring
            # relies on.
            tot += 2.0 * min(cb.get(b, 0.0), cs.get(b, 0.0))
        out[u] = max(0.0, tot)
    return out


def markout_quality(capture_buy_sums, capture_sell_sums, real_buy_sums, real_sell_sums, uids):
    """The realized basis's quality factor per uid: the share of its captured spread a maker still holds at the
    horizon, clamp(R / C, 0, 1), with R the uid's realized spread over its maker fills (the realized pair is booked
    maker-side only) and C its captured spread over the same maker fills (the making pool passes the captured pair
    with its taker legs taken out), both summed over every book. 0 when C <= 0.

    The making pool keeps the captured basis's two-sided test and multiplies each uid's captured credit by this
    factor, so it can only discount: a maker whose quotes the market runs over keeps none of its credit, one that
    keeps 80 per cent of its spread keeps 80 per cent, and nobody is paid more than under captured. A single fill's
    realized mark is mostly noise at the horizon; summing over all of a uid's fills before the ratio averages that
    noise out, where a two-sided minimum of realized sums would be biased negative and empty the pool."""
    out = {}
    for u in uids:
        c = sum((capture_buy_sums.get(u) or {}).values()) + sum((capture_sell_sums.get(u) or {}).values())
        r = sum((real_buy_sums.get(u) or {}).values()) + sum((real_sell_sums.get(u) or {}).values())
        out[u] = 0.0 if c <= 0.0 else min(1.0, max(0.0, r / c))
    return out


# Making resistance is ECONOMIC and identity-neutral: on the exchange, capital is really committed and
# really lost by a counterparty, and credit is proportional rather than winner-take-all. Identity-based
# grouping is deliberately NOT used. In simulation, where capital is free, a residual is inherent to any
# spread-capture reward; it is bounded by keeping the making weight modest.


def kappa_of_alpha(book_alphas):
    """DIRECTIONAL SKILL. book_alphas = per-book benchmark-relative (excess) PnL for one agent
    (each = book_total_pnl - mean_inventory*book_drift). Consistency across independent books
    (MAD-normalised downside-adjusted mean): a skilled forecaster is consistently positive; a
    drift-rider is positive only where drift helped (inconsistent) -> low. Needs >=4 books."""
    v = [float(x) for x in book_alphas]
    if len(v) < 4:
        return 0.0
    med = statistics.median(v)
    mad = max(statistics.median([abs(x - med) for x in v]), 1e-9)
    r = [x / mad for x in v]
    mean = sum(r) / len(r)
    sd = (sum((x - mean) ** 2 for x in r) / len(r)) ** 0.5
    lpm3 = sum(max(-x, 0.0) ** 3 for x in r) / len(r)
    reg = (abs(mean) + sd) ** 3 * 1e-3 + 1e-9
    return mean / (lpm3 + reg) ** (1.0 / 3.0)


MIN_SKILL_BOOKS_DEFAULT = 4


def kappa_floored(book_alphas, floor, min_books=MIN_SKILL_BOOKS_DEFAULT):
    """Magnitude floor on directional skill.

    kappa measures consistency and is blind to magnitude, so a book only counts toward it once its
    |alpha| clears `floor`, and skill is assessed across several qualifying books rather than one.
    Consistency at negligible size is not skill. `floor` is scaled to real per-book traded notional and
    calibrated offline against the observed per-book alpha distribution.

    `min_books` is the sample kappa is allowed to be computed on. Four was chosen to stop single-book
    scoring and has been carrying more weight than that: kappa divides by the median absolute
    deviation of the alphas, so it is maximised at its smallest admissible sample, and an agent whose
    floor leaves four survivors out of a hundred-odd traded books scores a consistency ratio on three
    per cent of its own evidence. Raising the minimum is a statement about statistical validity, not
    about size: below it there is not enough evidence to call anything consistent, so skill is 0.

    Args:
        book_alphas: Per-book alphas for one agent.
        floor: Magnitude floor; a book counts only once |alpha| clears it.
        min_books: Qualifying books required before kappa is computed at all.
    Returns:
        float: kappa, or 0.0 below the minimum.
    """
    q = [float(x) for x in book_alphas if abs(float(x)) >= floor]
    return kappa_of_alpha(q) if len(q) >= max(4, int(min_books or 4)) else 0.0


def _mean_se2(book_alphas):
    """(mean, squared standard error) of one agent's per-book alphas, the sample variance over the book count; None
    under two books."""
    v = [float(x) for x in book_alphas]
    k = len(v)
    if k < 2:
        return None
    m = sum(v) / k
    return m, sum((x - m) ** 2 for x in v) / (k - 1) / k


def shrunk_skill_self(book_alphas):
    """Self-normalising shrinkage of an agent's mean per-book alpha toward zero by its own standard error.

    skill = alpha_hat * alpha_hat^2 / (alpha_hat^2 + se^2), alpha_hat the mean of the per-book alphas and se their
    sample standard deviation over the square root of the book count. An agent whose books agree keeps nearly all of
    its mean; one whose mean rests on books of opposite sign keeps little of it. The sign is kept, nothing is floored
    and the only bar is the two books a standard error needs. Published beside the present skill; never paid.

    Args:
        book_alphas: Per-book alphas for one agent, the pool the present skill reads.
    Returns:
        float: the shrunk mean, or 0.0 under two books.
    """
    s = _mean_se2(book_alphas)
    if s is None:
        return 0.0
    m, se2 = s
    den = m * m + se2
    return m * m * m / den if den > 0 else 0.0


def shrunk_skill_eb(book_alphas_by_uid):
    """Empirical Bayes shrinkage of each agent's mean per-book alpha toward zero by the pool's between-agent variance.

    tau2 = max(0, Var_i(alpha_hat_i) - mean_i(se_i^2)) over the agents of the pool with two books or more (the sample
    variance of their means less their mean squared standard error), B_i = tau2 / (tau2 + se_i^2) and skill_i =
    B_i * alpha_hat_i. The factor depends on the pool rather than on the agent alone, so the caller passes the pool
    the present skill is ranked in: one asset class under a multi-asset layout. Means that vary no more than their
    own noise explains give tau2 = 0 and every skill 0. Published beside the present skill; never paid.

    Args:
        book_alphas_by_uid: ``{uid: [per-book alpha]}``, the pool.
    Returns:
        dict: ``{uid: skill}``; 0.0 for an agent under two books, and for every agent of a pool of fewer than two.
    """
    pool = book_alphas_by_uid or {}
    out = {u: 0.0 for u in pool}
    est = {}
    for u, a in pool.items():
        s = _mean_se2(a)
        if s is not None:
            est[u] = s
    n = len(est)
    if n < 2:
        return out
    means = [m for m, _ in est.values()]
    mu = sum(means) / n
    tau2 = max(0.0, sum((m - mu) ** 2 for m in means) / (n - 1) - sum(se2 for _, se2 in est.values()) / n)
    for u, (m, se2) in est.items():
        den = tau2 + se2
        out[u] = tau2 / den * m if den > 0 else 0.0
    return out


def _rank01(vals):
    """Ties share their block's MINIMUM rank: equal raw values must map to equal ranks (uid order
    must never decide emissions, and most miners can share making_raw==0.0), and a
    zero-making mass earns zero relative making credit rather than a positional lottery."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    rank = [0.0] * len(vals)
    denom = max(len(vals) - 1, 1)
    pos = 0
    for k, i in enumerate(order):
        if k and vals[i] != vals[order[k - 1]]:
            pos = k
        rank[i] = pos / denom
    return rank


# Counterparty bucket for takers that are not miners (background agents, external exchange flow, pool
# fills). It counts in a maker's total flow but is never a "top counterparty": concentration is only
# ever measured over miner takers, against the whole flow.
MARKET_FLOW = -1


def accumulate_counterparties(cp, book_id, trades, *, cp_hist=None, ts=None):
    """P11 input: accumulate per-MAKER counterparty (taker) volume over ONE book's trade batch, IN
    PLACE (carried across batches). cp: {maker_uid: {taker_uid: vol}}. A maker fed by a dedicated
    counterparty concentrates here; a maker hit by the diverse market spreads out. Self-trades and
    background agents (<0) are excluded (same as the capture guard).

    When cp_hist ({maker:{taker:{ts:vol}}}) + ts are given, the per-batch volume is recorded at ts for

    Args:
        cp: ``{maker_uid: {taker_uid: vol}}`` counterparty volumes, accumulated in place.
        book_id: The book this batch belongs to.
        trades: Ordered trade batch, each dict-like with ``p``, ``q``, ``s``, ``Ma``, ``Ta``.
    windowing (making window). Offline callers pass none.

    Non-miner takers (simulation background agents, exchange external flow and pool fills, all with a
    negative or missing id) are kept under the single MARKET_FLOW bucket. They are the diverse market
    the discount is meant to leave untouched: dropping them judged a maker on its miner slice alone.
    A maker quoting into the broad market can take almost all of its flow from non-miner
    counterparties, and judging it on the miner slice alone read that as concentration."""
    for t in trades:
        ma = _uid(t.get("Ma", -1))
        ta = _uid(t.get("Ta", -1))
        if ma < 0 or ma == ta:
            continue
        if ta < 0:
            # a bound trader taking from the maker keeps its own key: its flow is one counterparty's, not the diverse
            # market's, so a miner trading against its own bound wallet reads as concentration
            ta = int(t["Tt"]) if t.get("Tt") is not None else MARKET_FLOW
        q = float(t["q"])
        d = cp.setdefault(ma, {})
        d[ta] = d.get(ta, 0.0) + q
        if cp_hist is not None:
            _hadd2(cp_hist, ma, ta, ts, q)


def _scored_sides(t):
    """A bound trader's side (ranges.is_bound_trader) handed on as None, the shape of a pool fill's side that every
    accumulator skips, its id kept beside it (Mt, Tt) for the counterparty rows: a trader is never scored or paid."""
    from taos.im.validator.ranges import is_bound_trader
    for side, keep in (("Ma", "Mt"), ("Ta", "Tt")):
        v = t.get(side)
        if v is not None and is_bound_trader(int(v)):
            t[keep] = int(v)
            t[side] = None
    return t


def et_book_batches(notices, seen_tids, ts):
    """Regroup exchange ET settled-fill notices into per-book ordered trade batches for de-beta.
    notices: {uid: [notice, ...]} from state.notices; seen_tids: {(book, trade_id): ts} carried across calls
    (mutated) so a fill counted once is never recounted -- neutralizes the maker+taker duplicate listing
    and the deliberate redelivery of settled fills across blocks; ts: current sample ts. Returns
    {book_id: [{p,q,s,Ma,Ta,i}, ...]} ordered by trade id (monotone engine mint order), the shape the
    accumulators expect. Pool fills carry Ma or Ta = None (no miner on that side); the accumulators skip

    Args:
        notices: ``{uid: [notice, ...]}`` from ``state.notices``.
        seen_tids: ``{(book, trade_id): ts}`` carried across calls and mutated, so no fill is recounted.
        ts: The current sample timestamp.

    Returns:
        dict: ``{book_id: [{p, q, s, Ma, Ta, i}, ...]}`` ordered by trade id.
    the None side via _uid. Sim mode has no ET notices, so this yields {} and the sim path is unchanged."""
    by_book = {}
    for uid_notices in notices.values():
        for n in uid_notices:
            if n.get("y") != "ET":
                continue
            tid = n.get("i")
            # A trade id names a trade within its book: the exchange mints them from one counter
            # today, but the ledger must not depend on that.
            seen_key = (int(n["b"]), tid)
            if seen_key in seen_tids:
                continue
            seen_tids[seen_key] = ts
            by_book.setdefault(int(n["b"]), []).append(
                # Mf/Tf carried through so making and skill CAN be measured net of fees. The
                # accumulators ignore unknown keys, so adding them changes no score by itself; the
                # dynamic fee policy is live and material (maker fees observed inverting from
                # -0.332% on ordinary fills to +0.626% on sweep fills), and legacy FIFO PnL counts
                # fees while de-beta does not, so replacing kappa+PnL silently drops them.
                _scored_sides({"p": n["p"], "q": n["q"], "s": n["s"], "Ma": n.get("Ma"), "Ta": n.get("Ta"),
                               "i": tid, "Mf": n.get("Mf"), "Tf": n.get("Tf")})
            )
    for b in by_book:
        by_book[b].sort(key=lambda e: (e["i"] is None, e["i"] if e["i"] is not None else 0))
    return by_book


def counterparty_ec(cp, maker, topk=2):
    """P11 excess concentration (leave-one-out): maker's top-k counterparty share MINUS those
    takers' share of the market's OTHER makers' flow. ~1.0 for a dedicated feeder (a big share of the
    maker, ~0 of everyone else); ~0 for a maker served by the diverse market. Identity-agnostic by

    Args:
        cp: ``{maker_uid: {taker_uid: vol}}`` counterparty volumes.
        maker: The maker uid being scored.
        topk: How many top counterparties the share is computed over.

    Returns:
        float: Excess concentration, ~1.0 for a feeder-fed maker and ~0 for a diverse one.
    design: it reads flow concentration, so it needs no account linkage to see a dedicated feeder."""
    my = cp.get(maker, {})
    tot = sum(my.values())
    if tot <= 0:
        return 0.0
    other = {}
    for mk, cps in cp.items():
        if mk == maker:
            continue
        for t, v in cps.items():
            other[t] = other.get(t, 0.0) + v
    other_tot = sum(other.values()) or 1.0
    # Shares are over the WHOLE flow, MARKET_FLOW included; the top-k is drawn from miner takers only.
    top = sorted((t for t in my if t != MARKET_FLOW), key=lambda t: my[t], reverse=True)[:topk]
    my_share = sum(my[t] for t in top) / tot
    mkt_share = sum(other.get(t, 0.0) for t in top) / other_tot
    return my_share - mkt_share


def otr_discount(own, otr, uids, threshold, power=1.0):
    """The order-to-trade discount on the making leg: a uid whose messages per fill over the making
    window exceed `threshold` keeps min(1, (threshold / messages_per_fill) ** power) of its making credit. `otr` maps
    uid to messages per fill (placements and cancels the engine applied, over fills); a uid without a reading keeps
    its credit, one with messages and no fills (inf) keeps none. The real-market mirror is the order-to-trade ratio
    limit a venue sets (MiFID II RTS 9) and the excessive-messaging fee: noise that never trades is not liquidity."""
    out = {}
    for u in uids:
        v = own.get(u, 0.0)
        r = (otr or {}).get(u)
        if r is None or threshold <= 0 or r <= threshold:
            out[u] = v
        elif r == float("inf"):
            out[u] = 0.0
        else:
            out[u] = v * min(1.0, (float(threshold) / float(r)) ** float(power))
    return out


def p11_discount(own, cp, uids, strength, topk=2, ec=None):
    """Apply the P11 counterparty-diversity discount to the making leg: making *= (1 - strength*EC+),
    EC+ = max(0, excess concentration). strength 0 disables. A feeder-fed maker (EC~1) loses ~strength
    of its making; a diverse maker (EC~0) is untouched. Applied to the MAGNITUDE before ranking, so a
    feeder cannot rank-buy a top making slot it did not earn from the diverse market.

    Args:
        own: The making magnitudes being discounted; not modified.
        cp: ``{maker_uid: {taker_uid: vol}}`` counterparty volumes.
        uids: The uids to score.
        strength: Discount strength; 0 disables.
        topk: Counterparty count for the concentration measure.
        ec: p11_ec(cp, uids, topk) when the caller has it, else computed here.

    Returns:
        ``{uid: discounted making}`` for every uid in ``uids``, a new dict; ``own`` itself when strength is 0."""
    if strength <= 0:
        return own
    if ec is None:
        ec = p11_ec(cp, uids, topk)
    out = {}
    for u in uids:
        e = ec.get(u)
        out[u] = own.get(u, 0.0) if e is None else own.get(u, 0.0) * max(0.0, 1.0 - strength * e)
    return out


def p11_ec(cp, uids, topk=2):
    """Each maker's excess concentration EC+ for p11_discount: ``{uid: EC+}``, None for a uid with no counterparty
    volume. Computed once per counterparty map and reused by every discount on it.

    O(total entries), not O(makers x total entries): the GLOBAL taker aggregate is built once and each maker's
    leave-one-out derived by subtraction. Numerically identical to the per-maker rebuild (asserted in tests); the
    naive per-maker rebuild dominated the scoring cycle."""
    g = {}
    g_tot = 0.0
    for cps in cp.values():
        for t, v in cps.items():
            g[t] = g.get(t, 0.0) + v
            g_tot += v
    out = {}
    for u in uids:
        my = cp.get(u, {})
        tot = sum(my.values())
        if tot <= 0:
            out[u] = None
            continue
        other_tot = (g_tot - tot) or 1.0
        # Same rule as counterparty_ec: the market bucket is flow, never a counterparty.
        top = sorted((t for t in my if t != MARKET_FLOW), key=lambda t: my[t], reverse=True)[:topk]
        my_share = sum(my[t] for t in top) / tot
        mkt_share = sum((g.get(t, 0.0) - my.get(t, 0.0)) for t in top) / other_tot
        out[u] = max(0.0, my_share - mkt_share)
    return out


def _bg_share_of(cp, uid):
    """A maker's background (MARKET_FLOW) share of its fill volume on the given counterparty rows; None without rows."""
    my = (cp or {}).get(uid) or {}
    tot = float(sum(my.values()))
    if tot <= 0:
        return None
    return float(my.get(MARKET_FLOW, 0.0)) / tot


def tether_miner_sourced(own, cp, uids, k):
    """S3': a maker earns making credit from other miners' flow only in proportion to the liquidity it supplies
    to the open market. On the volume basis of the same counterparty rows P11 reads: with bg the maker's
    MARKET_FLOW volume and miner the rest, credit *= (bg + min(miner, k * bg)) / (bg + miner). A maker served
    by the market is untouched; one fed by miners keeps at most k times its open-market share; one with no
    open-market flow keeps nothing. Applied after P11 and before ranking; k <= 0 disables.

    Args:
        own: The making magnitudes, returned scaled (not mutated).
        cp: ``{maker_uid: {taker_uid: vol}}`` counterparty volumes.
        uids: The uids to score.
        k: The tether, in multiples of the open-market credit; 0 disables.

    Returns:
        ``{uid: tethered making magnitude}``.
    """
    if k <= 0:
        return dict(own)
    out = {}
    for u in uids:
        my = cp.get(u, {})
        bg = float(my.get(MARKET_FLOW, 0.0))
        miner = float(sum(v for t, v in my.items() if t != MARKET_FLOW))
        tot = bg + miner
        if tot <= 0:
            out[u] = own.get(u, 0.0)
            continue
        out[u] = own.get(u, 0.0) * (bg + min(miner, k * bg)) / tot
    return out


SKILL_RANK_SCOPES = ("positives", "whole")


PRESENCE_WINDOW_DEFAULT = 50


def absent_uids(presence, window=PRESENCE_WINDOW_DEFAULT):
    """The uids whose last `window` query outcomes hold no successful response.

    `presence` is {uid: outcomes}, each outcome truthy for a valid (HTTP 200) response, kept by
    forward.update_stats as a bounded deque, or a list when shipped to the scoring child. A uid with
    fewer than `window` outcomes is present: a fresh validator has not seen enough to judge, so a
    restart never zeroes the board. One success anywhere in the window makes the uid present again.

    Without the gate a uid that had stopped answering kept earning on the timing of resting fills
    already inside the window: the skill leg is built from fills, so credit continues to accrue after
    the agent goes away.

    Args:
        presence: ``{uid: outcomes}``.
        window: Number of most recent outcomes that must all be failures.
    Returns:
        set: The absent uids.
    """
    n = max(int(window or PRESENCE_WINDOW_DEFAULT), 1)
    out = set()
    # a snapshot: the metagraph resync pops a departed uid from the live mapping on another thread
    for u, outcomes in list((presence or {}).items()):
        seq = list(outcomes)
        if len(seq) >= n and not any(bool(x) for x in seq[-n:]):
            out.add(int(u))
    return out


def absent_now(validator):
    """The absent set from a live validator's presence records and dials, sorted for the wire; None when
    the gate is off (so the child applies none either)."""
    dcfg = getattr(getattr(getattr(validator, "config", None), "scoring", None), "debeta", None)
    gate = getattr(dcfg, "presence_gate", None)
    if gate is not None and int(gate) == 0:
        return None
    window = int(getattr(dcfg, "presence_window", None) or PRESENCE_WINDOW_DEFAULT)
    return sorted(absent_uids(getattr(validator, "miner_presence", {}) or {}, window))


def presence_shares_now(validator):
    """The graded presence shares from a live validator's records, for the wire; None when the presence
    gate is off (so the child applies none either)."""
    dcfg = getattr(getattr(getattr(validator, "config", None), "scoring", None), "debeta", None)
    gate = getattr(dcfg, "presence_gate", None)
    if gate is not None and int(gate) == 0:
        return None
    window = int(getattr(dcfg, "presence_window", None) or PRESENCE_WINDOW_DEFAULT)
    return presence_shares(getattr(validator, "miner_presence", {}) or {}, window)


def _rank_positive_leg(values, scope, dial):
    if scope not in SKILL_RANK_SCOPES:
        raise ValueError(f"{dial} must be one of {SKILL_RANK_SCOPES}, got {scope!r}")
    if scope == "whole":
        return _rank01([max(0.0, float(v)) for v in values])
    idx = [i for i, v in enumerate(values) if v > 0]
    out = [0.0] * len(values)
    if len(idx) == 1:
        # A lone positive is the best there is: _rank01 of one value is 0, which would pay the only
        # maker or the only skilled trader nothing on that leg (seen in the warm-up gate).
        out[idx[0]] = 1.0
    elif idx:
        for i, r in zip(idx, _rank01([float(values[i]) for i in idx])):
            out[i] = r
    return out


def rank_making(making, scope="positives"):
    """The making leg's rank, the twin of rank_skill. A uid with no two-sided capture ranks 0.

    scope="positives" (default): the positive makings are ranked among themselves, lowest positive 0,
    highest 1, a lone positive 1. scope="whole": ranked over the whole pool, the rule shipped previously, kept for
    rollback. Under "whole" the smallest positive making inherits the rank of the entire zero-maker
    block, and on both networks most of the pool makes nothing, so negligible two-sided capture is
    materially overpaid. Ranking among positives removes that without disturbing the top of the
    board.

    Args:
        making: Per-uid making values (post floor), any order.
        scope: "positives" or "whole".
    Returns:
        list: Ranks in [0, 1], aligned to `making`.
    """
    return _rank_positive_leg(making, scope, "making_rank_scope")


def rank_skill(skill, scope="positives"):
    """The skill leg's rank. Non-positive skill always ranks 0 (no directional skill, no credit).

    scope="positives" (default): the positive skills are ranked among themselves, lowest positive 0,
    highest 1, a lone positive 1. scope="whole": the clamped skills are ranked over the whole pool, the rule shipped previously,
    kept for rollback. Under "whole" the smallest positive skill inherits the rank of the entire
    non-positive block, so a negligible skill collects a mid score and near-zero skills square-wave as
    their sign flips between boards. Ranking among positives removes both effects without disturbing
    the top of the board.

    Args:
        skill: Per-uid skill values, any order.
        scope: "positives" or "whole".
    Returns:
        list: Ranks in [0, 1], aligned to `skill`.
    """
    return _rank_positive_leg(skill, scope, "skill_rank_scope")


def coverage_weight(skill, book_counts, max_inactive, total_books=None):
    """Penalise the skill leg for lack of book coverage, the same idea the kappa leg already has in
    `scoring.max_inactive_books`: an agent may have no qualifying alpha on ``max_inactive`` of the
    field's books for free, and below that its skill is scaled by ``n / required``, where
    ``required = (1 - max_inactive) * total_books``. ``max_inactive`` 0 disables.

    kappa is a consistency ratio normalised by the median absolute deviation of the per-book alphas,
    so it is maximised at its smallest admissible sample: four alphas can always be made to look
    consistent where a hundred cannot, and `kappa_floored`'s four-book minimum is a floor to sit on
    rather than a bar to clear. The kappa leg's answer pads the neglected books into the average as
    zero; that cannot be reused here, because padding a MAD-normalised ratio with zeros puts the MAD
    at its clamp and the ratio saturates around 2 instead of collapsing. Scaling does collapse it, is
    continuous so no agent falls off a cliff, and leaves every agent at or above the bar untouched.

    ``total_books`` defaults to the widest coverage anyone in the field achieved, which is the board's
    book count whenever one agent quotes the whole field.

    ``book_counts`` must be books the agent FILLED, pre-floor. The post-floor count falls with size
    per book rather than with breadth, so passing it here would scale an agent quoting the whole
    field at modest size as though it were narrow, which is the opposite of this rule's purpose. The
    two counts are published separately as coverage_books and skill_books for that reason.

    Note also what this rule does NOT bound. Presence in a book is cheap: a single small fill counts.
    So the rule closes the case of skill taken from a narrow slice of the field, and does not by
    itself establish that an agent is meaningfully active in the books it is credited with. The
    minimum sample in `kappa_floored` is the load-bearing constraint; this is the cheaper companion.

    Args:
        skill: Per-uid skill values, aligned to ``book_counts``.
        book_counts: Per-uid counts of books FILLED (pre-floor), same order and length.
        max_inactive: Share of the field's books that may carry no qualifying alpha for free;
            0 disables.
        total_books: The field's book count; defaults to the widest coverage observed.
    Returns:
        list: Weighted skill, aligned to the input.
    """
    if not max_inactive or float(max_inactive) <= 0:
        return list(skill)
    counts = [float(n) for n in book_counts]
    total = float(total_books) if total_books else (max(counts) if counts else 0.0)
    required = (1.0 - float(max_inactive)) * total
    if required <= 0:
        return list(skill)
    return [float(k) * min(1.0, n / required) if n > 0 else 0.0 for k, n in zip(skill, counts)]


def making_magnitude_floor(making, scale=0.5):
    """Magnitude floor for the MAKING rank, the making-side twin of median_abs_floor: scale times the
    median of the strictly positive making values across the field. Rank is magnitude-blind, so a
    two-sided quoter of negligible size ranked beside the field's real makers on testnet:
    two uids with 34k and 19k of daily maker volume (0.02 per cent of the scored field's) carried
    making raws of 5.4 and 3.8 against a median of about 200 and ranked 0.77 and 0.68 because only 8
    of 23 uids made at all. Below the floor a uid's making enters the rank as 0. 0 disables.

    Args:
        making: Per-uid making values (post-P11), any order.
        scale: Multiple of the positive-making median.
    Returns:
        float: The floor, 0.0 when scale is 0 or nobody made.
    """
    if scale <= 0:
        return 0.0
    pos = [float(m) for m in making if m > 0]
    if not pos:
        return 0.0
    return float(scale) * statistics.median(pos)


def debeta_scores(capture_buy_sums, capture_sell_sums, book_alphas_by_uid, floor=0.0, w_make=0.65,
                  cp=None, p11_strength=0.0, detail=None, making_floor_scale=0.0,
                  skill_rank_scope="positives", making_rank_scope="positives",
                  skill_values=None, skill_rank_scale=1.0, skill_max_inactive_books=0.0,
                  skill_min_books=MIN_SKILL_BOOKS_DEFAULT, skill_p11_strength=0.0, p11_topk=2, s3_k=0.0,
                  cp_tether=None, otr=None, otr_threshold=0.0, otr_power=1.0):
    """Full per-uid de-beta score. making = per-uid two-sided spread capture, combined by RANK. Rank
    rather than magnitude-proportional, because proportional combining re-concentrates reward on the
    largest flow; and per-uid rather than netted across linked accounts, because grouping by identity is
    deliberately not used here. skill = floored kappa-of-alpha. Making resistance is economic, with rank
    bounding any one participant's share; the simulation free-capital residual is inherent to a
    spread-capture reward and is bounded by a modest w_make.
    P11: when cp (counterparty volumes) + p11_strength>0 are given, the making leg is discounted by
    excess counterparty concentration (feeder-ring defence) BEFORE ranking. S3' (s3_k > 0) then tethers
    the miner-sourced part of the making leg to s3_k times the open-market part (tether_miner_sourced).

    capture_buy_sums/capture_sell_sums: {uid: {book: cap}}. book_alphas_by_uid: {uid: [per-book alpha]}.

    Args:
        capture_buy_sums: ``{uid: {book: capture}}`` buyer-side spread capture.
        capture_sell_sums: ``{uid: {book: capture}}`` seller-side spread capture.
        book_alphas_by_uid: ``{uid: [alpha per book]}`` drift-stripped alphas.
        floor: Kappa floor applied to the skill leg.
        w_make: Weight of the making leg in the combined score.
        cp: Counterparty volumes for the P11 discount, or None.
        p11_strength: P11 discount strength; 0 disables.
        making_floor_scale: Making magnitude floor as a multiple of the positive-making median
            (making_magnitude_floor); 0 disables.
        skill_rank_scope: How the skill leg is ranked, see rank_skill: "positives" (default) ranks the
            positive skills among themselves, "whole" ranks the clamped skills over the whole pool.
            Non-positive skill ranks 0 either way.
        making_rank_scope: How the making leg is ranked, see rank_making: "positives" (default) ranks
            the positive makings among themselves, "whole" ranks over the whole pool. Zero making
            ranks 0 either way.
        skill_values: ``{uid: skill}`` already assessed by a time-consistency or hurdle form
            (subwindow_skill, hurdle_filter); when given it replaces the plain floored kappa of
            ``book_alphas_by_uid``, which still defines skill_books in the detail.
        skill_rank_scale: Multiplier on the skill rank before combination (skill_pool_factor);
            1.0 leaves the rank as ranked.
        skill_max_inactive_books: Share of the field's books an agent may carry no qualifying alpha
            on for free; below that its skill is scaled by coverage (coverage_weight). The skill-leg
            twin of scoring.max_inactive_books. 0 disables.
        skill_min_books: Qualifying books kappa needs before it is computed at all (kappa_floored);
            4, the shipped value, is the floor a thin-alpha agent sits on.
        skill_p11_strength: The counterparty factor applied to the SKILL leg: skill *= max(0,
            1 - strength * EC+), the same excess concentration P11 measures for making, taken from
            ``cp`` at unit strength so it does not depend on p11_strength being on. 0 disables. A
            maker fed by a dedicated counterparty manufactures per-book alpha on the fed side; this
            factor discounts that skill as P11 discounts the making, and leaves a skill account with
            no concentrated counterparty at 1.0.
        p11_topk: How many of a maker's largest takers the excess-concentration measure looks at, for
            both discounts. 2 is the shipped scorer; wider scopes expose rings that spread the
            feeding over many takers (see p11_discount).

    Returns:
        dict: ``{uid: combined score}``.
    cp: {maker_uid: {taker_uid: vol}}. Returns {uid: combined_score in [0,1]}."""
    uids = sorted(set(capture_buy_sums) | set(capture_sell_sums) | set(book_alphas_by_uid))
    if detail is not None:
        # Cleared BEFORE the empty-input return, not after: callers reuse one dict across cycles,
        # so an early return that skipped the clear would republish the previous cycle's legs.
        detail.clear()
    if not uids:
        return {}
    # Two-sidedness is required per book, not across global sums, and is deliberately not
    # configurable. Rollback lives one level up at scoring.debeta.enabled.
    own = balanced_reward_per_book(capture_buy_sums, capture_sell_sums, uids)
    pre_p11 = dict(own)
    _ec = p11_ec(cp, uids, max(1, int(p11_topk))) if cp is not None and (p11_strength > 0 or skill_p11_strength > 0) else None
    if cp is not None and p11_strength > 0:
        own = p11_discount(own, cp, uids, p11_strength, topk=max(1, int(p11_topk)), ec=_ec)
    pre_s3 = dict(own)
    # The tether reads the pooled rows (cp_tether) when a class run hands P11 its class's rows: liquidity
    # supplied to the market in any class is service, while concentration is judged within the class.
    _cp_t = cp_tether if cp_tether is not None else cp
    if _cp_t is not None and s3_k > 0:
        own = tether_miner_sourced(own, _cp_t, uids, float(s3_k))
    pre_otr = dict(own)
    # The order-to-trade discount last, on the credit the tether left: messages that never trade are not liquidity
    # (otr_discount). Off at threshold 0.
    if otr is not None and otr_threshold > 0:
        own = otr_discount(own, otr, uids, float(otr_threshold), float(otr_power))
    making = [own.get(u, 0.0) for u in uids]
    if skill_values is None:
        skill = [kappa_floored(book_alphas_by_uid.get(u, []), floor, skill_min_books) for u in uids]
    else:
        skill = [float(skill_values.get(u, 0.0)) for u in uids]
    # TWO different book counts, which must not be conflated: `skill_books`
    # is post-floor, the books whose alpha was big enough to carry skill, and it falls with SIZE per
    # book, not with coverage. Agents that fill in all 128 books at modest
    # size qualify on 1 to 5 of them, while the large makers qualify on 55 to 59 per cent. Feeding
    # the post-floor count to the coverage rule would therefore punish an agent quoting the whole
    # field for being small, which is the opposite of the rule's purpose. Coverage reads the books
    # the agent actually filled; the floor keeps its separate job of deciding which alphas carry
    # skill at all.
    coverage_books = [len(book_alphas_by_uid.get(u) or []) for u in uids]
    skill_books = [sum(1 for a in (book_alphas_by_uid.get(u) or []) if abs(float(a)) >= floor)
                   for u in uids]
    uncovered = list(skill)
    skill = coverage_weight(skill, coverage_books, skill_max_inactive_books)
    # The counterparty factor, on skill. P11 discounts making by the excess concentration of the
    # takers that filled a maker; feeding manufactures per-book alpha on the same fed side, so the
    # same measurement is the right discount here. Taken at unit strength (1 - EC+) and scaled by
    # this leg's own strength, so switching the making discount off does not switch this off. On a
    # rank ladder the discount is only partly effective (kappa 9.9 x 0.25 is still top-decile); under
    # a proportional skill pool it lands in full, which is what makes such a pool safe to run.
    if cp is not None and skill_p11_strength > 0:
        _unit = p11_discount({u: 1.0 for u in uids}, cp, uids, 1.0, topk=max(1, int(p11_topk)), ec=_ec)
        skill_p11f = [max(0.0, 1.0 - float(skill_p11_strength) * (1.0 - _unit.get(u, 1.0))) for u in uids]
    else:
        skill_p11f = [1.0] * len(uids)
    skill = [k * f for k, f in zip(skill, skill_p11f)]
    # Net alpha over every filled book: what a proportional skill pool pays on, published whether or
    # not one is enabled so the alternative is readable before it pays.
    net_alpha = [sum(float(a) for a in (book_alphas_by_uid.get(u) or [])) for u in uids]
    # What enters the two ranks. SKILL: only positive skill earns skill rank (rank_skill). Before the
    # Under the earlier clamp, a skill of exactly 0.0 (no book clears the magnitude floor) ranked ABOVE every
    # negative trader: testnet rung 2, 13 of 23 scored uids negative, 3 exactly 0.0, 4 positive, so the
    # zero block ranked 0.73 and at w_make 0.30 earned 0.51 of the score for no directional exposure.
    # The clamp alone then left the smallest positive skill on the step above the whole non-positive
    # block (see rank_skill), which "positives", the default scope, removes. MAKING below the
    # magnitude floor enters the rank as 0 for the same reason on the other leg (see
    # making_magnitude_floor). The raw legs in `detail` are the unclamped, unfloored values, so a
    # miner can still see what was measured.
    making_floor = making_magnitude_floor(making, making_floor_scale)
    making_ranked = [m if m >= making_floor else 0.0 for m in making] if making_floor > 0 else list(making)
    # Both legs rank their positives among themselves by default: the pool is mostly zero makers on
    # both networks (see rank_making), so a whole-pool making rank hands the smallest positive maker
    # the rank of the whole zero block, the making-side twin of the skill cliff.
    rm = rank_making(making_ranked, making_rank_scope)
    rs = rank_skill(skill, skill_rank_scope)
    if skill_rank_scale != 1.0:
        rs = [r * float(skill_rank_scale) for r in rs]
    comb = [w_make * rm[i] + (1.0 - w_make) * rs[i] for i in range(len(uids))]
    if detail is not None:
        # The SAME numbers the score was built from, not a recomputation: the dashboards publish
        # these and a recomputation could disagree with what was emitted, so
        # making_rank*w + skill_rank*(1-w) reproduces the score exactly.
        for i, u in enumerate(uids):
            base = pre_p11.get(u, 0.0)
            detail[u] = {
                "making_raw": making[i],          # POST-P11, i.e. what was ranked
                "making_rank": rm[i],
                "skill_raw": skill[i],          # POST coverage weighting, i.e. what was ranked
                # The multiplier coverage_weight applied, the skill-leg twin of p11_factor:
                # one interpretable number rather than a second copy of the score. 1.0 when the dial
                # is off or the agent is at or above the bar.
                "skill_coverage_factor": ((skill[i] / skill_p11f[i]) / uncovered[i])
                                         if (uncovered[i] and skill_p11f[i]) else 1.0,
                # The counterparty factor applied to skill; 1.0 when the dial is off or the flow is
                # diverse. Its twin on the making side is p11_factor below.
                "skill_p11_factor": skill_p11f[i],
                "skill_net_alpha": net_alpha[i],
                "skill_rank": rs[i],
                "p11_factor": (pre_s3.get(u, 0.0) / base) if base else 1.0,
                "making_s3_factor": (pre_otr.get(u, 0.0) / pre_s3.get(u, 0.0)) if pre_s3.get(u, 0.0) else 1.0,
                # The order-to-trade discount applied (1.0 when the dial is off or the uid is under the threshold),
                # the credit before it, and the reading it was judged on (None without one).
                "making_otr_factor": (making[i] / pre_otr.get(u, 0.0)) if pre_otr.get(u, 0.0) else 1.0,
                "making_pre_otr": pre_otr.get(u, 0.0),
                "messages_per_fill": (None if otr is None or otr.get(u) is None else float(otr.get(u))),
                # The maker's background share of fill volume on the rows the tether read: what the tether
                # keys on, and what tells a griefed honest maker (high share, low P11 factor) from a fed one.
                "bg_share": _bg_share_of(_cp_t, u),
                # Books whose |alpha| clears the floor: the de-beta coverage count. The kappa leg's
                # num_scored_books is a penalty-floor artifact (a constant for idle miners) and must
                # not stand in for this on any surface.
                "skill_books": skill_books[i],
                # Books filled, pre-floor: what the coverage rule reads. Distinct from skill_books,
                # which is post-floor and tracks size per book rather than breadth.
                "coverage_books": coverage_books[i],
            }
    return {uids[i]: comb[i] for i in range(len(uids))}


def combined_reward(making, skill, w_make=0.65):
    """Combined de-beta: w_make*rank01(making) + (1-w_make)*rank01(skill). Both legs are RANKS (0-1,
    comparable scales). w_make is the operator dial. Offline: drift-OPPOSING at every w_make; genuine
    top-skill decile preserved (reward-rank 0.83-0.95); de-concentrates (combined Gini 0.29).

    Making is RANK, NOT magnitude-proportional, by decision: (1) rank de-concentrates best
    (combined Gini 0.286 vs 0.62-0.68 for any magnitude leg, since making magnitude is Gini-0.89
    heavy-tailed); (2) rank BOUNDS a wash to top-rank reward (~one top-decile slot) which it cannot
    exceed, whereas magnitude-proportional lets a wash out-burn the field to approach the full making

    Args:
        making: ``{uid: making magnitude}``.
        skill: ``{uid: skill score}``.
        w_make: Weight of the making leg.

    Returns:
        dict: ``{uid: w_make*rank01(making) + (1-w_make)*rank01(skill)}``.
    weight (domination). So rank is both more de-concentrating AND more wash-safe against domination."""
    rm, rs = _rank01(list(making)), _rank01(list(skill))
    return [w_make * rm[i] + (1.0 - w_make) * rs[i] for i in range(len(rm))]


def block_uids_in(batches, coldkey_of, min_uids, min_notional=0.0, history=None, now_ns=None, window_ns=0):
    """The uids whose taker fills in one state form a synchronous block: per coldkey and side, the distinct taker
    uids across the books and their aggressor notional; a group with min_uids uids or more and min_notional or more
    is a block. {uid: side} for every member (the side its block took), {} when min_uids is 0, no coldkey map is
    given, or no group reaches the bar. A uid can sit in a buy block and a sell block of the same state.

    With a burst window (window_ns above 0, a history dict carried across states and the state's clock), the group is
    read over the coldkey's same-side taker fills of the last window_ns of states: the history holds one row per
    state and group ([clock, uids, notional], keyed "coldkey|side"), rows older than the window leave it, and a wave
    spread over seconds is one block whose members are the group's uids with fills in the state being read."""
    if not min_uids or coldkey_of is None:
        return {}
    groups = {}
    for book_trades in (batches or {}).values():
        for t in book_trades or []:
            ta = t.get("Ta")
            if ta is None or int(ta) < 0:
                continue
            ck = coldkey_of(int(ta))
            if not ck:
                continue
            g = groups.setdefault((ck, int(t["s"])), [set(), 0.0])
            g[0].add(int(ta))
            g[1] += float(t["p"]) * float(t["q"])
    out = {}
    if window_ns and history is not None and now_ns is not None:
        cut = int(now_ns) - int(window_ns)
        for (ck, side), (uids, notional) in groups.items():
            history.setdefault(f"{ck}|{side}", []).append([int(now_ns), sorted(uids), float(notional)])
        for key in list(history):
            rows = [r for r in history[key] if int(r[0]) >= cut]
            if rows:
                history[key] = rows
            else:
                history.pop(key)
        for (ck, side), (uids, _notional) in groups.items():
            seen, total = set(), 0.0
            for _clock, row_uids, row_notional in history.get(f"{ck}|{side}", []):
                seen.update(int(u) for u in row_uids)
                total += float(row_notional)
            if len(seen) >= int(min_uids) and total >= float(min_notional or 0.0):
                for u in uids:
                    out[u] = side
        return out
    for (_ck, side), (uids, notional) in groups.items():
        if len(uids) >= int(min_uids) and notional >= float(min_notional or 0.0):
            for u in uids:
                out[u] = side
    return out


def net_pending_inventory(pending, book_id, uid, q, against_sign):
    """Cancel up to ``q`` of ``uid``'s waiting rows of sign ``against_sign`` on ``book_id``, oldest first; return the
    quantity left over (the part that opens a position rather than closing one still waiting)."""
    rows = pending.get(book_id)
    if not rows:
        return q
    left, kept = q, []
    for release, u, sq in rows:
        if left > 0 and u == uid and (sq > 0) == (against_sign > 0) and sq != 0:
            take = min(left, abs(sq))
            left -= take
            rest = abs(sq) - take
            if rest > 1e-12:
                kept.append((release, u, rest if sq > 0 else -rest))
        else:
            kept.append((release, u, sq))
    if kept:
        pending[book_id] = kept
    else:
        pending.pop(book_id, None)
    return left


def release_pending_inventory(pending, book_id, binv, ts):
    """Move a book's pending block fills whose release time has come into the marked inventory, at the mark the
    next batch marks from; the moves before the release were not theirs."""
    rows = (pending or {}).get(book_id)
    if not rows or ts is None:
        return
    keep = []
    for rel, uid, q in rows:
        if rel <= ts:
            binv[uid] = binv.get(uid, 0.0) + q
        else:
            keep.append((rel, uid, q))
    if keep:
        pending[book_id] = keep
    else:
        pending.pop(book_id, None)


def fills_applied(trades):
    """{uid: [count, signed quantity]} of one book's trade batch as the inventory accounting reads it: s == 0 is a
    taker buy and a maker sell, s == 1 a maker buy and a taker sell; background uids (below zero) are left out, and
    so is a side handed on as None (a pool fill's side, a bound trader's: _scored_sides), as every accumulator skips
    it. Both sides keep the last state's record so a parity mismatch can name the fills they disagree on."""
    out = {}
    for t in trades:
        q = float(t["q"])
        buy_taker = int(t["s"]) != 1
        for side, signed in (("Ta", q if buy_taker else -q), ("Ma", -q if buy_taker else q)):
            if t.get(side) is None:
                continue
            uid = int(t[side])
            if uid < 0:
                continue
            e = out.setdefault(uid, [0, 0.0])
            e[0] += 1
            e[1] += signed
    return out


def accumulate_book_mtm(mtm, invsum, invn, inv, p_first, p_last, book_id, trades, *,
                        mtm_hist=None, invsum_hist=None, invn_hist=None,
                        drift=None, drift_hist=None, ts=None,
                        mark_state=None, mark_mode="last", mark_window=0, mark_mid=None, fill_charge="none",
                        charge_ref="mark", block_uids=None, impact_window_ns=0, pending=None,
                        taker_window_ns=0, clock_ns=None, net_pending=False,
                        heldn=None, heldinv=None, helddrift=None, notional=None,
                        heldn_hist=None, heldinv_hist=None, helddrift_hist=None, notional_hist=None,
                        taker_fee_weight=0.0):
    """Accumulate the drift-strip inputs for kappa-of-alpha over ONE book's ordered trade batch,
    IN PLACE and CARRIED ACROSS BATCHES (inv + p_last persist between publish intervals).
    Reconstructs, per miner, the MTM PnL path-integral (sum inv*dp), the inventory time-sum, and the
    price drift (sum dp), from the SAME fill stream as accumulate_book_capture. Each `trade` is dict-like
    with p (price), q (quantity), s (side), Ma (maker uid), Ta (taker uid): s==0 => taker buys / maker
    sells, s==1 => maker buys / taker sells. Only miner uids (>=0) are tracked. Faithful to the offline
    L3 reconstruction (build_debeta_report.process_l3): the alpha numerator is the MTM path integral,
    NOT realized PnL (realized double-subtracts drift for a holder).

    Drift: `drift` ({book: sum dp}) telescopes to p_last-p_first over the window, so it REPLACES the
    p_first/p_last extent for the windowed drift-strip (book_alphas_from_drift). p_first/p_last are still
    maintained for the offline full-run finalizer (book_alphas_from_mtm). When the *_hist ({...:{ts}}) +
    ts are given, per-batch increments are recorded at ts for windowing. A boundary re-base of p_last to

    Args:
        mtm: ``{uid: {book: pnl}}`` MTM path-integral, accumulated in place.
        invsum: ``{uid: {book: sum}}`` inventory time-sums, accumulated in place.
        invn: ``{book: n}`` trade counts, accumulated in place.
        inv: ``{uid: {book: inventory}}`` current inventories, carried across batches.
        p_first: ``{book: price}`` first seen price per book, carried across batches.
        p_last: ``{book: price}`` last seen price per book, carried across batches.
        book_id: The book this batch belongs to.
        trades: Ordered trade batch, each dict-like with ``p``, ``q``, ``s``, ``Ma``, ``Ta``.
        mark_state: ``{book: state}`` rolling settlement-mark state, carried across batches (M1).
        mark_mode: ``"last"`` (default, byte-identical to the pre-M1 path), ``"vwap"`` (rolling
            volume-weighted mean of the last mark_window prints) or ``"median"`` (rolling window
            median, robust to both price and volume outliers).
        mark_window: Window length in prints for vwap/median marking; <=0 disables.
        mark_mid: With ``mark_mode="mid"``, the book's mid-quote from the state this batch came with (the mean of
            the best bid and ask), the mark for every trade of the batch; None (a state without both sides) keeps
            the previous mark. No bounce by construction, one state of lag, no window, so a sparse book marks as
            well as a dense one.
        fill_charge: ``"none"`` values every fill at the mark, the fill price entering the notional only, so a
            taker that sweeps a thin book is scored as if it traded at the mark;
            ``"taker"`` charges the aggressor its price against the mark at the fill, a buyer (mark - fill) x q and a
            seller (fill - mark) x q, so the sweep pays what it paid over the mark and keeps only what the mark then
            does; ``"both"`` credits the resting side at its fill price too (the spread the making leg already
            pays). Nothing under ``"last"``, where the mark is the fill. The charge is one more term of mtm, in its
            history like the marked moves, so a boundary shift and a prune carry it.
        net_pending: a taker's fill that closes against its own fills still waiting in ``pending`` (the
            opposite sign, this book) cancels them first, oldest first, and only the excess opens; so a block's
            round trip inside its window is removed rather than shifted, and only a position-opening fill ever
            waits. Off (the default) books every block fill as a waiting row, closing legs included.
    None means the first new-sim trade emits no dp, so the boundary jump never enters drift.

    M1 settlement-style marking (mark_mode != "last"): the marked series is a rolling reference
    over the last mark_window prints, so ONE print at an extreme price cannot revalue a holder's
    whole position - the same reason real venues settle on a window, not the last trade. "vwap"
    is the naive settlement analogue but is itself movable by a single large wash print (the
    unload leg drags the volume-weighted mean toward the manufactured price - measured in
    mark_impl_check); "median" needs a sustained majority of window prints to move, fusing the
    window mark (M1) with erroneous-print exclusion (M2). The drift accumulator and
    p_first/p_last then track the SAME marked series, so the drift-strip finalizers stay
    consistent (alpha = mtm - mean_inv * drift telescopes over the marked series either way).
    mark_state is NOT persisted: after a restart the window re-warms and the first trade emits
    no dp - it can miss a marking move, never invent one."""
    binv = inv[book_id]  # {uid: current signed inventory in this book}, carried across batches
    # a synchronous block's fills (block_uids: {uid: side}) wait in `pending` for impact_window_ns before they join
    # the marked inventory; the ones whose time has come join now, at the mark this batch marks from
    # the pending list keys on the state's own clock: `ts` is the volume-sampling stamp, floored to its interval
    clock = ts if clock_ns is None else clock_ns
    if pending is not None:
        release_pending_inventory(pending, book_id, binv, clock)
    use_mid = mark_mode == "mid" and mark_state is not None
    use_mark = (not use_mid) and mark_mode != "last" and mark_window > 0 and mark_state is not None
    if use_mid:
        st = mark_state.get(book_id)
        if st is None:
            st = mark_state[book_id] = {"prev": None}
        prev = st["prev"]
    elif use_mark:
        st = mark_state.get(book_id)
        if st is None:
            st = mark_state[book_id] = {"pv": deque(), "vv": deque(), "pvs": 0.0, "vvs": 0.0,
                                        "pq": deque(), "sorted": [], "prev": None}
        prev = st["prev"]
    else:
        prev = p_last.get(book_id)
    # the book's mark as it stood before this batch: under charge_ref "prev" the taker fill is charged against it,
    # the quote the taker crossed, rather than the mark after the batch
    ref_prev = prev
    for t in trades:
        p = float(t["p"])
        fill_p = p
        q = float(t["q"])
        if use_mid:
            p = float(mark_mid) if mark_mid is not None else (prev if prev is not None else p)
        elif use_mark:
            if mark_mode == "vwap":
                st["pv"].append(p * q)
                st["vv"].append(q)
                st["pvs"] += p * q
                st["vvs"] += q
                if len(st["pv"]) > mark_window:
                    st["pvs"] -= st["pv"].popleft()
                    st["vvs"] -= st["vv"].popleft()
                p = st["pvs"] / st["vvs"] if st["vvs"] > 0 else p
            else:  # median
                sl = st["sorted"]
                insort(sl, p)
                st["pq"].append(p)
                if len(st["pq"]) > mark_window:
                    old = st["pq"].popleft()
                    del sl[bisect_left(sl, old)]
                m = len(sl) // 2
                p = sl[m] if len(sl) % 2 else 0.5 * (sl[m - 1] + sl[m])
        if prev is not None and p != prev:
            dp = p - prev
            for uid, iv in binv.items():
                if iv:
                    mtm[uid][book_id] = mtm[uid].get(book_id, 0.0) + iv * dp
                    if mtm_hist is not None:
                        _hadd2(mtm_hist, uid, book_id, ts, iv * dp)
                    # The held-period variant strips drift only over the prints on which this uid
                    # held inventory: a print count, the inventory summed over those prints (the
                    # same pre-print inventory the path integral uses, so a constant position strips
                    # to exactly zero) and the drift summed over them. All three are additive.
                    if heldn is not None:
                        heldn[uid][book_id] = heldn[uid].get(book_id, 0) + 1
                        if heldn_hist is not None:
                            _hadd2(heldn_hist, uid, book_id, ts, 1)
                    if heldinv is not None:
                        heldinv[uid][book_id] = heldinv[uid].get(book_id, 0.0) + iv
                        if heldinv_hist is not None:
                            _hadd2(heldinv_hist, uid, book_id, ts, iv)
                    if helddrift is not None:
                        helddrift[uid][book_id] = helddrift[uid].get(book_id, 0.0) + dp
                        if helddrift_hist is not None:
                            _hadd2(helddrift_hist, uid, book_id, ts, dp)
            if drift is not None:
                drift[book_id] = drift.get(book_id, 0.0) + dp
                if drift_hist is not None:
                    _hadd1(drift_hist, book_id, ts, dp)
        ma = _uid(t.get("Ma", -1))
        ta = _uid(t.get("Ta", -1))
        buyer, seller = (ta, ma) if int(t["s"]) == 0 else (ma, ta)
        ref = ref_prev if (charge_ref == "prev" and ref_prev is not None) else p
        if fill_charge != "none" and ref != fill_p:
            # the fill at its price against the reference: what a sweep pays over it is its own cost, not a move
            for u, c in ((buyer, (ref - fill_p) * q), (seller, (fill_p - ref) * q)):
                if u < 0 or (fill_charge == "taker" and u != ta):
                    continue
                mtm[u][book_id] = mtm[u].get(book_id, 0.0) + c
                if mtm_hist is not None:
                    _hadd2(mtm_hist, u, book_id, ts, c)
        # the taker's fill waits for its impact to settle: a synchronous block's member for impact_window_ns, any
        # taker for taker_window_ns (the longer of the two when both apply)
        wait_ns = 0
        if pending is not None and clock is not None and ta >= 0:
            if block_uids and block_uids.get(ta) == int(t["s"]):
                wait_ns = int(impact_window_ns)
            if taker_window_ns:
                wait_ns = max(wait_ns, int(taker_window_ns))
        if taker_fee_weight and ta >= 0:
            # the taker's venue fee on this fill (Tf; a rebate is negative) is the taker's own money, booked against its
            # position's value at the weight: the skill half reads the taker net of the venue's charge, as the making
            # half reads the maker net of its fee (making_fee_weight), each side's fee in the half that judges it
            tf = float(t.get("Tf") or 0.0)
            if tf:
                c = -taker_fee_weight * tf
                mtm[ta][book_id] = mtm[ta].get(book_id, 0.0) + c
                if mtm_hist is not None:
                    _hadd2(mtm_hist, ta, book_id, ts, c)
        if buyer >= 0:
            q_b = q
            if net_pending and pending is not None and buyer == ta:
                q_b = net_pending_inventory(pending, book_id, buyer, q_b, -1)
            if q_b > 0:
                if wait_ns and buyer == ta:
                    pending.setdefault(book_id, []).append((int(clock) + wait_ns, buyer, q_b))
                else:
                    binv[buyer] = binv.get(buyer, 0.0) + q_b
        if seller >= 0:
            q_s = q
            if net_pending and pending is not None and seller == ta:
                q_s = net_pending_inventory(pending, book_id, seller, q_s, 1)
            if q_s > 0:
                if wait_ns and seller == ta:
                    pending.setdefault(book_id, []).append((int(clock) + wait_ns, seller, -q_s))
                else:
                    binv[seller] = binv.get(seller, 0.0) - q_s
        if notional is not None:
            # Filled notional at the fill price (not the marked price): the hurdle is a cost of trading.
            for u in (buyer, seller):
                if u >= 0:
                    notional[u][book_id] = notional[u].get(book_id, 0.0) + fill_p * q
                    if notional_hist is not None:
                        _hadd2(notional_hist, u, book_id, ts, fill_p * q)
        for uid, iv in binv.items():
            invsum[uid][book_id] = invsum[uid].get(book_id, 0.0) + iv
            if invsum_hist is not None:
                _hadd2(invsum_hist, uid, book_id, ts, iv)
        invn[book_id] = invn.get(book_id, 0) + 1
        if invn_hist is not None:
            _hadd1(invn_hist, book_id, ts, 1)
        if p_first.get(book_id) is None:
            p_first[book_id] = p
        prev = p
    p_last[book_id] = prev
    if use_mark or use_mid:
        st["prev"] = prev


def book_alphas_from_mtm(mtm, invsum, invn, p_first, p_last):
    """Finalize per-uid per-book alpha = MTM_pnl - mean_inventory * book_drift (drift-beta stripped),
    returning {uid: [alpha per book]} for kappa_of_alpha / kappa_floored. mean_inventory = inventory
    time-sum / book trade count; book_drift = p_last - p_first. A book with no trades is skipped.

    Args:
        mtm: ``{uid: {book: pnl}}`` MTM path-integrals.
        invsum: ``{uid: {book: sum}}`` inventory time-sums.
        invn: ``{book: n}`` trade counts.
        p_first: ``{book: price}`` first price per book.
        p_last: ``{book: price}`` last price per book.

    Returns:
        dict: ``{uid: [alpha per book]}`` with drift-beta stripped.
    FULL-RUN finalizer (offline reference); production uses book_alphas_from_drift (windowed)."""
    out = {}
    for uid in set(mtm) | set(invsum):
        alphas = []
        for b in set(mtm.get(uid, {})) | set(invsum.get(uid, {})):
            n = invn.get(b, 0)
            if n <= 0:
                continue
            mi = invsum.get(uid, {}).get(b, 0.0) / n
            drift = p_last.get(b, 0.0) - (p_first.get(b) or 0.0)
            tb = mtm.get(uid, {}).get(b, 0.0)
            alphas.append(tb - mi * drift)
        out[uid] = alphas
    return out


def book_alphas_from_drift(mtm, invsum, invn, drift):
    """WINDOWED finalizer: same as book_alphas_from_mtm but book_drift = drift[b] (the telescoped sum of
    dp over the window) instead of p_last-p_first. Over a full non-pruned run drift[b] == p_last-p_first,
    so this equals book_alphas_from_mtm exactly (asserted in tests); under pruning it is the windowed

    Args:
        mtm: ``{uid: {book: pnl}}`` MTM path-integrals.
        invsum: ``{uid: {book: sum}}`` inventory time-sums.
        invn: ``{book: n}`` trade counts.
        drift: ``{book: drift}`` telescoped windowed price drift.

    Returns:
        dict: ``{uid: [alpha per book]}`` with the windowed drift-beta stripped.
    drift-strip. mean_inventory = invsum[uid][b] / invn[b]."""
    return {uid: list(by_book.values())
            for uid, by_book in book_alphas_by_book(mtm, invsum, invn, drift).items()}


def book_alphas_by_book(mtm, invsum, invn, drift, only=None):
    """Same arithmetic as book_alphas_from_drift, but BOOK IDENTITY IS PRESERVED: {uid: {book: alpha}}.

    The list form loses it. Each miner's list is built from the set of books THAT MINER traded, so
    position i is a different book for different miners (the lists differ in length from
    miner to miner). Kappa does not care, being order-blind. Anything CROSS-SECTIONAL does:
    comparing miners at the same list index silently compares different books, which invalidates any
    per-book aggregate computed that way. `only` ({uid: books}) computes those pairs alone, in the same order, so
    traded_book_alphas' pairs need not be computed and dropped."""
    out = {}
    for uid in set(mtm) | set(invsum):
        by_book = {}
        keep = None if only is None else only.get(uid, ())
        for b in set(mtm.get(uid, {})) | set(invsum.get(uid, {})):
            if keep is not None and b not in keep:
                continue
            n = invn.get(b, 0)
            if n <= 0:
                continue
            mi = invsum.get(uid, {}).get(b, 0.0) / n
            tb = mtm.get(uid, {}).get(b, 0.0)
            by_book[b] = tb - mi * drift.get(b, 0.0)
        out[uid] = by_book
    return out


def _strip_sides(entries_2, entries_n, entries_d, seam_ts):
    """alpha = sum over the sides of (M - (I / n) x D), each side's sums over its own entries: before the seam the
    old run's (shifted onto the new clock at the run change), at or after it the new run's. seam_ts None: one side."""
    sides = ((lambda ts: ts < seam_ts), (lambda ts: ts >= seam_ts)) if seam_ts is not None else ((lambda ts: True),)
    out = 0.0
    for side in sides:
        n = sum(v for ts, v in entries_n.items() if side(ts))
        if n <= 0:
            continue
        m = sum(v for ts, v in entries_2[0].items() if side(ts))
        i = sum(v for ts, v in entries_2[1].items() if side(ts))
        d = sum(v for ts, v in entries_d.items() if side(ts))
        out += m - (i / n) * d
    return out


def book_alphas_split(mtm_hist, invsum_hist, invn_hist, drift_hist, seam_ts, only=None):
    """book_alphas_by_book from the histories, each side of a run change stripped on its own: {uid: {book: alpha}}.

    At a run change the histories are shifted onto the new clock so the window spans the boundary, and every inventory
    starts flat; one strip over the whole window then multiplies the old run's mean inventory by the new run's drift,
    a term from no trade that lasts until the old entries leave the window (a uid with no fill in the new run can
    carry a large published net alpha from it). The old
    run's entries sit before `seam_ts` on the new clock (the shift moves one landing exactly on it just before it), the
    new run's at or after it; each side is stripped with its own mean inventory and drift and the two are summed. With
    no entry on one side this equals the one-strip finalizer, by the invariant running == sum(history in window).

    Args:
        mtm_hist, invsum_hist: ``{uid: {book: {ts: incr}}}``.
        invn_hist, drift_hist: ``{book: {ts: incr}}``.
        seam_ts: The run change on the new clock (the validator's ``debeta_seam_ts``), or None for one side.
        only: ``{uid: books}`` to compute, as in book_alphas_by_book.
    """
    out = {}
    for uid in set(mtm_hist) | set(invsum_hist):
        by_book = {}
        keep = None if only is None else only.get(uid, ())
        for b in set(mtm_hist.get(uid, {})) | set(invsum_hist.get(uid, {})):
            if keep is not None and b not in keep:
                continue
            n_entries = invn_hist.get(b) or {}
            if not n_entries:
                continue
            by_book[b] = _strip_sides((mtm_hist.get(uid, {}).get(b) or {}, invsum_hist.get(uid, {}).get(b) or {}),
                                      n_entries, drift_hist.get(b) or {}, seam_ts)
        out[uid] = by_book
    return out


def book_alphas_held_split(mtm_hist, heldinv_hist, heldn_hist, helddrift_hist, seam_ts, only=None):
    """book_alphas_held_by_book from the histories with each side of a run change stripped on its own; the held
    variant's count and drift are per uid and book, so every history here is ``{uid: {book: {ts: incr}}}``."""
    out = {}
    for uid in set(mtm_hist) | set(heldn_hist):
        by_book = {}
        keep = None if only is None else only.get(uid, ())
        for b in set(mtm_hist.get(uid, {})) | set(heldn_hist.get(uid, {})):
            if keep is not None and b not in keep:
                continue
            n_entries = heldn_hist.get(uid, {}).get(b) or {}
            if not n_entries:
                continue
            by_book[b] = _strip_sides((mtm_hist.get(uid, {}).get(b) or {}, heldinv_hist.get(uid, {}).get(b) or {}),
                                      n_entries, helddrift_hist.get(uid, {}).get(b) or {}, seam_ts)
        out[uid] = by_book
    return out


def seam_inside(drift_hist, seam_ts):
    """Whether any history entry still sits before the seam: once the old run's entries have left the window the
    one-strip and the split finalizers agree and the seam is spent."""
    if not isinstance(seam_ts, int) or isinstance(seam_ts, bool):
        # None without a run change inside the window; anything else that is not a timestamp (a validator started
        # with no saved state ships none, a map stands in for a missing scalar) is no seam either
        return False
    return any(ts < seam_ts for tsd in (drift_hist or {}).values() for ts in tsd)


def traded_book_alphas(alphas_by_book, capture_buy_sums, capture_sell_sums):
    """Keep, per uid, the books on which the uid FILLED inside the window: {uid: {book: alpha}}.

    The mark-to-market and inventory accumulators run for every miner holding a position on a book,
    on every trade in that book, so a miner that merely holds a static position through the window
    carries an alpha entry for it, and by the defining invariant that alpha is exactly zero. On a
    long-running validator those held-not-traded pairs come to be half of all pairs, so a floor taken
    over every pair collapses to a rounding residue and kappa counts books the miner never traded. The
    capture maps hold exactly the (uid, book) pairs with fills inside the window (they are pruned on
    the same clock), so they define the pool for both the floor and the skill leg.

    Args:
        alphas_by_book: ``{uid: {book: alpha}}`` from book_alphas_by_book.
        capture_buy_sums: ``{uid: {book: capture}}`` buyer-side capture, windowed.
        capture_sell_sums: ``{uid: {book: capture}}`` seller-side capture, windowed.

    Returns:
        dict: ``{uid: {book: alpha}}`` restricted to books with fills; a uid with none keeps an empty map.
    """
    out = {}
    for uid, by_book in alphas_by_book.items():
        traded = set((capture_buy_sums.get(uid) or {})) | set((capture_sell_sums.get(uid) or {}))
        out[uid] = {b: a for b, a in by_book.items() if b in traded}
    return out


def median_abs_floor(book_alphas_by_uid, scale=0.5):
    """E5 magnitude floor for kappa_floored: scale * median(|alpha|) over the per-book alphas passed
    in. Kappa is magnitude-blind, so a tiny-consistent spammer ranks high without a floor. The caller
    passes the pool of (uid, book) pairs with fills inside the window (traded_book_alphas): a held but
    untraded book has an alpha of exactly zero by the invariant and would drag the median to nothing."""
    mags = [abs(a) for al in book_alphas_by_uid.values() for a in al if a is not None]
    if not mags:
        return 0.0
    return scale * statistics.median(mags)


def book_alphas_held_by_book(mtm, heldinv, heldn, helddrift, only=None):
    """Held-period drift strip, book identity preserved: {uid: {book: alpha}}.

    The windowed finalizer strips the whole window's drift, so a position closed early keeps being
    re-marked by prints the uid had no position in. Here the strip uses only the prints on which the
    uid held inventory: alpha = mtm - (heldinv / heldn) * helddrift, with heldn the count of those
    prints, heldinv the inventory summed over them and helddrift the price change summed over them,
    all three from the same prints as the path integral. A single constant position gives exactly
    zero; a closed round trip is scored once and stays scored. A (uid, book) never held has no entry.

    Args:
        mtm: ``{uid: {book: pnl}}`` MTM path-integrals (unchanged by the variant: a flat print adds 0).
        heldinv: ``{uid: {book: sum}}`` inventory summed over the prints with nonzero inventory.
        heldn: ``{uid: {book: n}}`` count of those prints.
        helddrift: ``{uid: {book: drift}}`` price change summed over those prints.

        only: ``{uid: books}``, the pairs to compute (in the same order), or None for every pair.

    Returns:
        dict: ``{uid: {book: alpha}}``.
    """
    out = {}
    for uid in set(mtm) | set(heldn):
        by_book = {}
        keep = None if only is None else only.get(uid, ())
        for b in set(mtm.get(uid, {})) | set(heldn.get(uid, {})):
            if keep is not None and b not in keep:
                continue
            n = heldn.get(uid, {}).get(b, 0)
            if n <= 0:
                continue
            mi = heldinv.get(uid, {}).get(b, 0.0) / n
            by_book[b] = mtm.get(uid, {}).get(b, 0.0) - mi * helddrift.get(uid, {}).get(b, 0.0)
        out[uid] = by_book
    return out


def book_alphas_by_subwindow(mtm_hist, invsum_hist, invn_hist, drift_hist, t_start, t_end, k, only=None):
    """The windowed alpha per (uid, book) in each of k equal sub-windows of [t_start, t_end].

    Built from the timestamped per-batch histories the rolling window already keeps, so it costs no
    new accumulator. Each sub-window strips its own drift; a sub-window in which the book did not
    trade is None. With k = 1 the single entry equals book_alphas_by_book over the same span. `only` ({uid: books},
    the skill pool) computes those pairs alone: subwindow_skill reads no other.

    Returns:
        dict: ``{uid: {book: [alpha or None] * k}}``, or None when k <= 1 or the span is empty.
    """
    k = int(k)
    if k <= 1 or t_end <= t_start:
        return None
    span = float(t_end - t_start)
    t0 = float(t_start)
    # Each timestamp's sub-window, computed once per call: the (uid, book) histories sample the same timestamps, so
    # the per-entry arithmetic was a few thousand values recomputed for every entry. Same arithmetic
    # and the same summation order, so the output is unchanged.
    index = {}

    def sums(tsd, row):
        get = index.get
        for ts, v in tsd.items():
            if t_start <= ts <= t_end:
                i = get(ts)
                if i is None:
                    i = min(max(int((float(ts) - t0) * k / span), 0), k - 1)
                    index[ts] = i
                row[i] += v
        return row

    invn_k = {b: sums(tsd, [0.0] * k) for b, tsd in (invn_hist or {}).items()}
    drift_k = {b: sums(tsd, [0.0] * k) for b, tsd in (drift_hist or {}).items()}
    mtm_hist = mtm_hist or {}
    invsum_hist = invsum_hist or {}
    empty = {}
    zeros = [0.0] * k
    out = {}
    for uid in set(mtm_hist) | set(invsum_hist):
        m_u = mtm_hist.get(uid, empty)
        s_u = invsum_hist.get(uid, empty)
        by_book = {}
        keep = None if only is None else only.get(uid, ())
        for b in set(m_u) | set(s_u):
            if keep is not None and b not in keep:
                continue
            m_k = sums(m_u.get(b, empty), [0.0] * k)
            s_k = sums(s_u.get(b, empty), [0.0] * k)
            n_row = invn_k.get(b, zeros)
            d_row = drift_k.get(b, zeros)
            by_book[b] = [(m_k[i] - (s_k[i] / n_row[i]) * d_row[i]) if n_row[i] > 0 else None
                          for i in range(k)]
        out[uid] = by_book
    return out


def subwindow_skill(alphas_by_book, sub_alphas, form, min_agree, floor, min_books=MIN_SKILL_BOOKS_DEFAULT):
    """Skill assessed with temporal consistency inside the window.

    ``weakest``: skill is the smallest floored kappa across the sub-windows, each assessed over the
    books that traded in it. ``sign_gated``: a book enters the full-window floored kappa only when its
    sub-window alphas agree in sign with its full-window alpha on at least ``min_agree`` of the
    sub-windows it traded in. Both pay a trader whose alpha is there throughout the window and not
    one whose window total rests on a single excursion.

    Args:
        alphas_by_book: ``{uid: {book: alpha}}`` full-window alphas, the skill pool.
        sub_alphas: ``{uid: {book: [alpha or None] * k}}`` from book_alphas_by_subwindow.
        form: ``weakest`` or ``sign_gated``.
        min_agree: Sub-windows that must agree in sign (sign_gated).
        floor: The magnitude floor passed to kappa_floored.
        min_books: The skill bar passed to kappa_floored, as the single-window path applies it
            (``scoring.debeta.skill_min_books``).

    Returns:
        tuple: (``{uid: skill}``, ``{uid: {"books": n, "weakest": v}}``) with n the books that
        entered the assessment and v the weakest sub-window kappa (None under sign_gated).
    """
    skills, info = {}, {}
    for uid, by_book in alphas_by_book.items():
        subs = (sub_alphas or {}).get(uid, {})
        if form == "weakest":
            k = max((len(v) for v in subs.values()), default=0)
            ks = []
            for i in range(k):
                vals = [subs[b][i] for b in by_book if b in subs and subs[b][i] is not None]
                ks.append(kappa_floored(vals, floor, min_books))
            skills[uid] = min(ks) if ks else 0.0
            info[uid] = {"books": len(by_book), "weakest": skills[uid]}
        else:
            kept = []
            for b, a in by_book.items():
                sw = subs.get(b)
                if not sw:
                    continue
                agree = sum(1 for x in sw if x is not None and x != 0.0 and (x > 0) == (a > 0))
                if agree >= int(min_agree):
                    kept.append(a)
            skills[uid] = kappa_floored(kept, floor, min_books)
            info[uid] = {"books": len(kept), "weakest": None}
    return skills, info


def hurdle_skill(kept_by_book, floor, min_books):
    """Skill per uid on the books the hurdle kept, with the configured bar, and the count of those books.

    The count is what the pool gates on (``skill_books``): with the pool-relative floor off every filled book
    clears the floor, so counting books above it counted books the hurdle had rejected.

    Args:
        kept_by_book: ``{uid: {book: alpha}}`` after `hurdle_filter`.
        floor: The magnitude floor (0 when off).
        min_books: ``scoring.debeta.skill_min_books``.
    Returns:
        (values, books): ``{uid: kappa or 0.0}`` and ``{uid: qualifying book count}``.
    """
    values, books = {}, {}
    for u, b in (kept_by_book or {}).items():
        a = list(b.values())
        values[u] = kappa_floored(a, floor, min_books)
        books[u] = sum(1 for x in a if abs(float(x)) >= floor)
    return values, books


def hurdle_filter(alphas_by_book, notional_by_book, hurdle_bps):
    """Keep the (uid, book) alphas whose magnitude clears hurdle_bps of the uid's filled notional on
    that book. A pool-relative floor lets a tiny consistent scalper through at negligible size; the
    hurdle is absolute, a cost of trading the book. 0 keeps every alpha."""
    if hurdle_bps is None or float(hurdle_bps) <= 0:
        return alphas_by_book
    rate = float(hurdle_bps) / 10_000.0
    out = {}
    for uid, by_book in alphas_by_book.items():
        nb = (notional_by_book or {}).get(uid) or {}
        out[uid] = {b: a for b, a in by_book.items()
                    if float(nb.get(b, 0.0)) > 0.0 and abs(float(a)) >= rate * float(nb.get(b, 0.0))}
    return out


def skill_pool_factor(kept_by_uid, pool_by_uid, min_books=4):
    """Share of the skill pool (uids with at least min_books books) that still has min_books books
    after the hurdle. Scales the skill leg's rank so an emptying pool pays less, not the same to
    fewer. 1.0 when nobody is in the pool to begin with."""
    pool = sum(1 for by in pool_by_uid.values() if len(by) >= int(min_books))
    if pool == 0:
        return 1.0
    kept = sum(1 for by in kept_by_uid.values() if len(by) >= int(min_books))
    return kept / pool


def presence_shares(presence, window=PRESENCE_WINDOW_DEFAULT):
    """Fraction of successful responses over the last ``window`` query outcomes per uid, the graded
    companion of absent_uids: {uid: share}. A uid with no outcomes has no entry."""
    n = max(int(window or PRESENCE_WINDOW_DEFAULT), 1)
    out = {}
    # a snapshot, as absent_uids: the resync pops from the live mapping on another thread
    for u, outcomes in list((presence or {}).items()):
        seq = list(outcomes)[-n:]
        if seq:
            out[int(u)] = sum(1 for x in seq if bool(x)) / len(seq)
    return out
