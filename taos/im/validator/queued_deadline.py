# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""An accepted order is either taken or refused, never expired.

The data service queues every accepted order with the wall-clock nanoseconds of its receipt (``receivedNs``) and a
deadline sixty seconds on (``deadlineNs``, its PENDING_ORDER_DEADLINE_S); its own sweep refuses an order the
validator has not taken by then as ``not_placed_deadline``. The validator's side here: a verdict on each fetched
order, read after the service's receipt is checked and before any signature work, and on each drained order again,
so that an order the validator cannot take is answered rather than placed late or dropped:

* ``not_placed_validator_down``: the order was queued while the validator was down (its receipt predates this
  process's start) or while the process is still starting (the executor's wallets not yet loaded, minutes on a
  host with hundreds of wallets). The detail names the span the validator can vouch for; the reason is the token the
  service relays and the interface words.
* ``not_placed_deadline``: the order reaches the validator past the service's deadline, so the trader's pending row
  ends exactly as it does when the service's sweep answers first.

A stamp that is absent or malformed refuses nothing: the drain re-stamps such orders as before, and an order that
carries no deadline is the service of an earlier release, which this code does not second-guess.
"""
from dataclasses import dataclass
from datetime import datetime, timezone

VALIDATOR_DOWN = "not_placed_validator_down"
DEADLINE = "not_placed_deadline"


@dataclass(frozen=True)
class Verdict:
    reason: str
    detail: str


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _iso(ns):
    try:
        return datetime.fromtimestamp(int(ns) / 1e9, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, OSError, ValueError, TypeError):
        return "?"


def refusal(order, now_ns, started_ns, ready) -> Verdict | None:
    """The refusal a queued order earns at this moment, or None when the validator can take it.

    ``now_ns`` is the wall clock, ``started_ns`` this process's start on the same clock, ``ready`` whether the
    engine can place orders yet (the executor's wallets loaded)."""
    received = _int(order.get("receivedNs")) if isinstance(order, dict) else None
    deadline = _int(order.get("deadlineNs")) if isinstance(order, dict) else None
    if deadline is None:
        return None  # the service of an earlier release, or a stamp this code does not read: taken as before
    if not ready:
        return Verdict(VALIDATOR_DOWN,
                       f"the validator is starting at {_iso(now_ns)} and cannot place it; received {_iso(received)}")
    if received is not None and started_ns is not None and received < int(started_ns):
        return Verdict(VALIDATOR_DOWN, f"queued at {_iso(received)} while the validator was down until "
                                       f"{_iso(started_ns)}")
    if deadline is not None and int(now_ns) > deadline:
        return Verdict(DEADLINE, f"the service's deadline {_iso(deadline)} passed before the validator took it "
                                 f"(now {_iso(now_ns)})")
    return None
