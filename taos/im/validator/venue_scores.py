"""The exchange validator's venue scores: each uid's share of the scores it would set as its own weights.

The simulation validator combines these with its own scores into the one weight vector the subnet's single mechanism
sets, so an exchange validator publishes them with the round, the chain block and the time they were computed, and the
reader can tell a fresh vector from a stale one. Every uid the validator scores is published, a uid scored 0 as 0, so
the reader can tell scored nothing from not scored. Observe mode trades nothing and a simulation validator runs no
venue, so neither publishes.
"""
import time


def publishes_venue_scores(engine_mode, observe) -> bool:
    return engine_mode == "exchange" and not observe


def venue_scores(scores, uids) -> dict:
    """{uid: share} over uids, from the score vector the weights are set from; shares sum to 1 when any score is
    positive, every uid reads 0 when none is."""
    values = {}
    for uid in uids:
        u = int(uid)
        if hasattr(scores, "get"):
            v = float(scores.get(u, 0.0) or 0.0)
        else:
            v = float(scores[u]) if u < len(scores) else 0.0
        values[u] = v if v > 0.0 else 0.0
    total = sum(values.values())
    return {u: (v / total if total > 0.0 else 0.0) for u, v in values.items()}


def venue_score_payload(scores, uids, round_, block, ts) -> dict:
    """The ingest payload's venue_scores entry: the shares by uid (string keys, as JSON carries them) and the three
    stamps."""
    return {
        "uids": {str(u): s for u, s in venue_scores(scores, uids).items()},
        "round": int(round_),
        "block": int(block),
        "ts": float(ts),
    }


def _validator_publishes(validator) -> bool:
    mode = getattr(getattr(validator, "engine", None), "mode", "simulation")
    observe = bool(getattr(getattr(getattr(validator, "config", None), "neuron", None), "observe", False))
    return publishes_venue_scores(mode, observe)


def _score_list(scores) -> list:
    if hasattr(scores, "tolist"):
        return list(scores.tolist())
    if hasattr(scores, "get"):
        return scores
    return list(scores or [])


def venue_payload_for(validator, now=None):
    """The ingest payload's venue_scores for this validator, or None when it publishes none: every uid of its score
    vector, the round (its step), the chain block it last read and the time."""
    if not _validator_publishes(validator):
        return None
    raw = getattr(validator, "scores", None)
    scores = _score_list(raw if raw is not None else [])
    uids = list(scores) if hasattr(scores, "get") else range(len(scores))
    return venue_score_payload(scores, uids, getattr(validator, "step", 0) or 0,
                               getattr(validator, "current_block", 0) or 0, time.time() if now is None else now)


def venue_score_stamps(validator, now=None) -> list:
    """The three validator gauges beside the per-uid venue_score: [] when the validator publishes none."""
    if not _validator_publishes(validator):
        return []
    return [("venue_score_round", float(getattr(validator, "step", 0) or 0)),
            ("venue_score_block", float(getattr(validator, "current_block", 0) or 0)),
            ("venue_score_ts", float(time.time() if now is None else now))]
