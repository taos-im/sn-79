"""One mechanism for the simulation and the venues: the simulation validator, which sets the subnet's weights, blends
its own trading scores with the exchange validator's per-uid venue scores before the pool allocation,
final = (1 - s) x simulation + s x venue per uid, each half normalised to one and the blend scaled back to the
simulation's mass, with s a published share that defaults to 0. The venue vector is read from the exchange
validator's metrics (the venue_score gauge per uid with its round, block and time stamps); when it is missing, empty
or older than a bound the validator keeps its own weights and says so, so a stopped exchange validator neither
zeroes nor freezes the venue's miners.
"""
import re
import time
import urllib.request

import torch

# the exchange validator's series: the per-uid shares as miner_gauges{..., agent_id="<uid>", miner_gauge_name=
# "venue_score"} and the three stamps as validator_gauges{..., validator_gauge_name="venue_score_round|_block|_ts"},
# both on its /metrics (the all-families endpoint), the labels in any order
_SCORE = re.compile(r'^miner_gauges\{([^}]*)\}\s+([-+0-9.eE]+|nan|NaN)\s*$', re.M)
_STAMP = re.compile(r'^validator_gauges\{([^}]*)\}\s+([-+0-9.eE]+)\s*$', re.M)
_UID = re.compile(r'\bagent_id="(\d+)"')
_SCORE_NAME = re.compile(r'\bminer_gauge_name="venue_score"')
_STAMP_NAME = re.compile(r'\bvalidator_gauge_name="venue_score_(round|block|ts)"')


def parse_venue_scores(text):
    """{uids: {uid: score}, round, block, ts} from the exchange validator's /metrics text (miner_gauges venue_score by
    agent_id, the validator_gauges stamps), or None without the series or its time stamp."""
    uids = {}
    for m in _SCORE.finditer(text or ""):
        labels = m.group(1)
        u = _UID.search(labels)
        if not u or not _SCORE_NAME.search(labels):
            continue
        try:
            uids[int(u.group(1))] = float(m.group(2))
        except ValueError:
            continue
    stamps = {}
    for m in _STAMP.finditer(text or ""):
        n = _STAMP_NAME.search(m.group(1))
        if not n:
            continue
        try:
            stamps[n.group(1)] = float(m.group(2))
        except ValueError:
            continue
    if not uids or "ts" not in stamps:
        return None
    return {"uids": uids, "round": int(stamps.get("round", 0)), "block": int(stamps.get("block", 0)), "ts": stamps["ts"]}


def read_venue_scores(url, timeout=10.0):
    """The parsed vector from the exchange validator's metrics endpoint, or None on any failure."""
    if not url:
        return None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "sn79-validator"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return parse_venue_scores(r.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def combine_trading_scores(sim_scores, venue, share, now, max_age_s):
    """(the blended vector, info). The info names the share, whether the venue half was used, and on a fallback why
    (missing, stale with its age, empty), published as gauges."""
    s = min(max(float(share or 0.0), 0.0), 1.0)
    info = {"share": s, "used": False, "fallback": False, "reason": None, "age_s": None, "round": None, "block": None}
    if s <= 0.0:
        return sim_scores, info
    if not venue or not isinstance(venue.get("uids"), dict):
        info.update(fallback=True, reason="missing")
        return sim_scores, info
    age = float(now) - float(venue.get("ts") or 0.0)
    info.update(age_s=age, round=venue.get("round"), block=venue.get("block"))
    if max_age_s is not None and age > float(max_age_s):
        info.update(fallback=True, reason="stale")
        return sim_scores, info
    n = sim_scores.numel()
    v = torch.zeros(n, dtype=sim_scores.dtype, device=sim_scores.device)
    for uid, score in venue["uids"].items():
        try:
            u, x = int(uid), float(score)
        except (TypeError, ValueError):
            continue
        if 0 <= u < n and x > 0:
            v[u] = x
    v_sum = float(v.sum())
    if v_sum <= 0:
        info.update(fallback=True, reason="empty")
        return sim_scores, info
    sim_sum = float(sim_scores.sum())
    sim_n = sim_scores / sim_sum if sim_sum > 0 else torch.zeros_like(sim_scores)
    blend = (1.0 - s) * sim_n + s * (v / v_sum)
    info["used"] = True
    return blend * (sim_sum if sim_sum > 0 else 1.0), info


def apply_to_trading_scores(validator, sim_scores):
    """The weight path's hook: with the share above 0 and a URL set, blend the validator's trading scores with the
    venue vector it holds (refreshed by refresh_venue_scores) and record the info on the validator for the gauges;
    otherwise return the scores as they are."""
    scoring = getattr(getattr(validator, "config", None), "scoring", None)
    share = float(getattr(scoring, "venue_share", 0.0) or 0.0)
    url = str(getattr(scoring, "venue_scores_url", "") or "")
    max_age = float(getattr(scoring, "venue_max_age_s", 900.0) or 900.0)
    if share <= 0.0 or not url:
        validator.venue_combine_info = {"share": share, "used": False, "fallback": False, "reason": None, "age_s": None, "round": None, "block": None}
        return sim_scores
    now_fn = getattr(validator, "_venue_now", None) or time.time
    out, info = combine_trading_scores(sim_scores, getattr(validator, "_venue_scores", None), share, now_fn(), max_age)
    validator.venue_combine_info = info
    return out


def refresh_venue_scores(validator):
    """Read the venue vector from the configured URL into the validator; a failed read keeps the last vector, whose
    age the combine then judges."""
    scoring = getattr(getattr(validator, "config", None), "scoring", None)
    url = str(getattr(scoring, "venue_scores_url", "") or "")
    if not url or float(getattr(scoring, "venue_share", 0.0) or 0.0) <= 0.0:
        return None
    v = read_venue_scores(url)
    if v is not None:
        validator._venue_scores = v
    return v
