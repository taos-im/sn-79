# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The data service's receipt on a queued order, and its check.

The service signs, with a key of its own, the order's identity and the time it received it, so a validator can tell
an order the service really queued from one placed in the queue some other way. The text is the service's: eight
lines joined by a newline, UTF-8, no trailing newline, integers in decimal and strings exactly as queued. The
signature is sr25519 over the text's raw bytes. The service publishes its keys at GET /api/v1/meta/receipt-key: the
current one, and the previous one while a rotation is under way.
"""

from bittensor_wallet import Keypair

HEADER = "MVTRX receipt"

SIGNED = "signed"
UNSIGNED = "unsigned"
UNKNOWN_KEY = "unknown_key"
BAD_SIGNATURE = "bad_signature"
MALFORMED = "malformed"
VERDICTS = (SIGNED, UNSIGNED, UNKNOWN_KEY, BAD_SIGNATURE, MALFORMED)

_SIGNATURE_HEX = 128


def receipt_text(key_id, agent_id, order_id, signature, index, received_ns, deadline_ns) -> str:
    """The text the service signs; a missing order id or order signature is the empty string, a missing index 0."""
    return "\n".join(
        (
            HEADER,
            f"key: {key_id}",
            f"agent: {int(agent_id)}",
            f"order: {order_id or ''}",
            f"signature: {signature or ''}",
            f"index: {int(index or 0)}",
            f"received: {int(received_ns)}",
            f"deadline: {int(deadline_ns)}",
        )
    )


def order_receipt_text(order: dict) -> str:
    """The receipt text of a queued order as fetched: its key id, agent, order id, the trader's signature and batch
    index from its _meta, and the service's received and deadline stamps."""
    meta = order.get("_meta") or {}
    return receipt_text(
        order["receiptKeyId"],
        order["agentId"],
        order.get("_order_id"),
        meta.get("signature"),
        meta.get("batch_index"),
        order["receivedNs"],
        order["deadlineNs"],
    )


def parse_keys(answer) -> dict:
    """{key id: Keypair} from the receipt-key route's answer. A key whose public key does not give its id is left out,
    so an answer cannot name one key and carry another."""
    keys = {}
    for entry in (answer or {}).get("keys") or []:
        try:
            public = str(entry["public_key"])
            keypair = Keypair(public_key=public[2:] if public.startswith("0x") else public)
        except Exception:
            continue
        if keypair.ss58_address == entry.get("id"):
            keys[entry["id"]] = keypair
    return keys


def verify(order: dict, keys: dict) -> str:
    """SIGNED when the order's receipt verifies under a key the validator holds; otherwise why not: UNSIGNED (no
    receipt), UNKNOWN_KEY (a key not held), MALFORMED (a stamp that cannot be read) or BAD_SIGNATURE."""
    if not isinstance(order, dict):
        return MALFORMED
    key_id, signature = order.get("receiptKeyId"), order.get("receiptSig")
    if key_id is None and signature is None:
        return UNSIGNED
    if not key_id or not isinstance(signature, str) or not signature.startswith("0x"):
        return MALFORMED
    if len(signature) != 2 + _SIGNATURE_HEX:
        return MALFORMED
    keypair = keys.get(key_id)
    if keypair is None:
        return UNKNOWN_KEY
    try:
        text = order_receipt_text(order).encode("utf-8")
        raw = bytes.fromhex(signature[2:])
    except (KeyError, TypeError, ValueError):
        return MALFORMED
    try:
        return SIGNED if keypair.verify(text, raw) else BAD_SIGNATURE
    except Exception:
        return BAD_SIGNATURE


class ReceiptCheck:
    """The receipt check a validator runs on each fetched queue: the service's keys read from its receipt-key route,
    again when an order names a key not held (at most once per refresh_s), every verdict counted, and an order
    refused only when `enforce` is on and its receipt is not SIGNED, so a rollout can be watched before it binds."""

    ROUTE = "/api/v1/meta/receipt-key"

    def __init__(self, enforce: bool = False, refresh_s: float = 60.0):
        self.enforce, self.refresh_s = bool(enforce), float(refresh_s)
        self.keys: dict = {}
        self.counts: dict = {}
        self._read_at = None

    async def ensure_keys(self, session, base_url: str, orders, now: float, timeout=None) -> None:
        """Read the keys if never read, or if an order names a key not held and refresh_s has passed. A read that
        fails keeps the keys held; `timeout` goes to the request, so a route that hangs cannot hold the queue."""
        unknown = any(
            isinstance(o, dict) and o.get("receiptKeyId") and o.get("receiptKeyId") not in self.keys
            for o in (orders if isinstance(orders, list) else ())
        )
        due = self._read_at is None or (unknown and now - self._read_at >= self.refresh_s)
        if not due:
            return
        self._read_at = now
        kwargs = {} if timeout is None else {"timeout": timeout}
        try:
            async with session.get(f"{base_url.rstrip('/')}{self.ROUTE}", **kwargs) as resp:
                if resp.status == 200:
                    keys = parse_keys(await resp.json())
                    if keys:
                        self.keys = keys
        except Exception:
            return

    def admit(self, order: dict):
        """None to admit the order; else the reason it is refused. Every verdict is counted either way."""
        verdict = verify(order, self.keys)
        self.counts[verdict] = self.counts.get(verdict, 0) + 1
        if verdict == SIGNED or not self.enforce:
            return None
        return f"receipt {verdict}"

    def take(self) -> dict:
        """Every verdict counted since the last take, as receipt_<verdict> (zeros included, so a reader tells a
        check that ran and counted nothing from one that never ran), and the count restarted."""
        out = {f"receipt_{v}": self.counts.get(v, 0) for v in VERDICTS}
        self.counts = {}
        return out


def check_for(engine, mode_config) -> ReceiptCheck:
    """The engine's receipt check, made on first use with the mode's receipt_enforce flag."""
    check = getattr(engine, "_receipt_check", None)
    if check is None:
        check = engine._receipt_check = ReceiptCheck(enforce=bool(getattr(mode_config, "receipt_enforce", False)))
    return check


def take_counts(engine) -> dict:
    """The drain's receipt counts: the engine's check's verdicts since the last drain, nothing from an engine whose
    fetch never ran the check."""
    check = getattr(engine, "_receipt_check", None)
    return check.take() if check is not None else {}
