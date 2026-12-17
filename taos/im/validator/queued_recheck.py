# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The validator's second check of a queued (interface or API) order, besides its signature: the owner of a miner's uid
and the order's nonce.

An order is queued with a nonce within 30 s of the data service's clock and kept in the queue for up to 300 s; an
order the validator fetches must carry a nonce within both of those of the validator's clock, and each signed order is
used once. A batch shares one nonce, so an order is known by its hotkey, nonce, signed form (its order hash) and batch
index; the source label is not signed, so it is no part of the key and a broadcast copy under another label is the same
order. The seen set
is recorded only once the signature verifies, so an entry that is not genuine cannot spend a genuine order's nonce,
and it is kept in memory."""

SERVICE_NONCE_WINDOW_MS = 30_000
QUEUE_TTL_MS = 300_000
NONCE_WINDOW_MS = SERVICE_NONCE_WINDOW_MS + QUEUE_TTL_MS


def as_int(value) -> int | None:
    """An integer field of a fetched order as an int, or None: a bool, a string or anything else is not one."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def nonce_refusal(meta: dict, now_ms: int) -> str | None:
    """Why the order's nonce is refused, or None: not a number, or outside the queue's window of the validator's
    clock."""
    try:
        nonce = int(meta.get("nonce"))
    except (TypeError, ValueError):
        return "nonce is not a number"
    if abs(int(now_ms) - nonce) > NONCE_WINDOW_MS:
        return "nonce outside the queue's window"
    return None


def owner_refusal(uid, hotkey: str, coldkey: str, metagraph, bm_by_uid: dict) -> str | None:
    """Why the uid is not the signer's, or None. A benchmark agent is checked against its configuration, any other uid
    against the metagraph's hotkey and coldkey; a uid that is neither is refused."""
    bm = bm_by_uid.get(uid)
    if bm is not None:
        if bm.get("hotkey", "") != hotkey:
            return "hotkey does not match the benchmark agent"
        if bm.get("coldkey", "") != coldkey:
            return "coldkey does not match the benchmark agent"
        return None
    hotkeys = list(getattr(metagraph, "hotkeys", None) or [])
    coldkeys = list(getattr(metagraph, "coldkeys", None) or [])
    if as_int(uid) is None or not 0 <= uid < len(hotkeys):
        return "uid not in metagraph or benchmark agents"
    if hotkeys[uid] != hotkey:
        return "hotkey does not match UID"
    if uid >= len(coldkeys) or coldkeys[uid] != coldkey:
        return "coldkey does not match UID"
    return None


class SeenNonces:
    """The signed orders already taken, by hotkey, nonce, order hash and batch index, over the queue's window."""

    def __init__(self) -> None:
        self._seen: dict[tuple, int] = {}

    def __len__(self) -> int:
        return len(self._seen)

    @staticmethod
    def _key(meta: dict) -> tuple:
        return (
            str(meta.get("hotkey", "")),
            int(meta.get("nonce")),
            str(meta.get("order_hash", "")).lower(),
            str(meta.get("batch_index")),
        )

    def replayed(self, meta: dict) -> bool:
        return self._key(meta) in self._seen

    def record(self, meta: dict) -> None:
        key = self._key(meta)
        self._seen[key] = key[1]

    def prune(self, now_ms: int) -> None:
        """Forget what the window refuses anyway."""
        floor = int(now_ms) - NONCE_WINDOW_MS
        for key in [k for k, nonce in self._seen.items() if nonce < floor]:
            del self._seen[key]


def seen_nonces(engine) -> SeenNonces:
    seen = getattr(engine, "_seen_queued_nonces", None)
    if seen is None:
        seen = engine._seen_queued_nonces = SeenNonces()
    return seen


def freshness_refusal(engine, meta: dict, now_ms: int) -> str | None:
    """The nonce's refusal before the signature is checked: outside the window, or already taken."""
    reason = nonce_refusal(meta, now_ms)
    if reason is not None:
        return reason
    seen = seen_nonces(engine)
    seen.prune(now_ms)
    if seen.replayed(meta):
        return "nonce already used (a replay)"
    return None
