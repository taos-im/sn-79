# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""A queued order bound to what its trader signed (the validator's binding check).

The data service queues each interface and API order with `_meta.signed`, the value its signature covers, and
`_meta.signed_kind`: 'instruction' (the instruction as sent), 'batch' ({count, instructions}, this order at
`_meta.batch_index`), 'api' (the order API's request body without its signature) or 'api_cancel' (the order API's
signed cancel). The validator checks that the signed form hashes to `_meta.order_hash` (the signature, checked apart,
covers that hash) and that the queued order is what the service's conversion makes of the signed form, so whoever
writes the queue cannot change an order's content under a valid signature.

The signed order form, as the data service converts it, and the order API's translation are reproduced here.
Two switches of the service that a validator cannot see shape the queued form: whether leverage and a loan settlement
are carried, and whether the engine's spelling is queued; a queued order passes if it matches any of the four
translations. An exchange-API cancel names the engine's order ids from the service's order store, which cannot be
derived from what was signed: its hash, its signature, its sender and its book where the symbol names one are
checked, and the engine cancels only the sender's own orders. An order queued without a signed form (a service from
before the change) keeps the earlier checks and is counted."""

import hashlib
import json
import math

KINDS = ("instruction", "batch", "api", "api_cancel")
_CLIENT_KEYS = ("type", "payload", "_client_order_id")

# ---- the signed order form, as the data service converts it, with its leverage switch as an argument ---------------

TIME_IN_FORCE = {0: "GTC", 1: "GTT", 2: "IOC", 3: "FOK"}
NS_PER_S = 1_000_000_000
EXPIRY_MAX_NS = 366 * 86_400 * NS_PER_S
CLIENT_ORDER_ID_MAX = 2**32 - 1
_PLACE = ("PLACE_ORDER_LIMIT", "PLACE_ORDER_MARKET")
_CURRENCY = {"ALPHA": "ALPHA", "BASE": "ALPHA", "0": "ALPHA", "TAO": "TAO", "QUOTE": "TAO", "1": "TAO"}
_CONSUMED = (
    "direction",
    "volume",
    "quantity",
    "currency",
    "timeInForce",
    "tif",
    "expiryPeriod",
    "expiry",
    "stp",
    "stpFlag",
    "postOnly",
    "leverage",
    "settleFlag",
    "allowPartial",
    "allow_partial",
    "clientOrderId",
)
_TIF_CODE = {name: code for code, name in TIME_IN_FORCE.items()}


class OrderFormatError(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _direction(v) -> str:
    if _is_int(v) and v in (0, 1):
        return "BUY" if v == 0 else "SELL"
    if isinstance(v, str) and v.upper() in ("BUY", "SELL"):
        return v.upper()
    raise OrderFormatError("bad_direction")


def _size(p: dict):
    volume, quantity = p.get("volume"), p.get("quantity")
    if volume is not None and quantity is not None and volume != quantity:
        raise OrderFormatError("volume_and_quantity_differ")
    size = volume if volume is not None else quantity
    if not (isinstance(size, (int, float)) and not isinstance(size, bool) and size > 0):
        raise OrderFormatError("bad_volume")
    return size


def _currency(v) -> str | None:
    if v is None:
        return None
    if _is_int(v) and v in (0, 1):
        return "ALPHA" if v == 0 else "TAO"
    if isinstance(v, str) and v.upper() in _CURRENCY:
        return _CURRENCY[v.upper()]
    raise OrderFormatError("bad_currency")


def currency_name(value) -> str | None:
    return _currency(value)


def _time_in_force(p: dict) -> str:
    names = []
    for v in (p.get("timeInForce"), p.get("tif")):
        if v is None:
            continue
        if _is_int(v) and v in TIME_IN_FORCE:
            names.append(TIME_IN_FORCE[v])
        elif isinstance(v, str) and v.upper() in TIME_IN_FORCE.values():
            names.append(v.upper())
        else:
            raise OrderFormatError("bad_time_in_force")
    if len(set(names)) > 1:
        raise OrderFormatError("time_in_force_differs")
    return names[0] if names else "GTC"


def _expiry_ns(v) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
        raise OrderFormatError("bad_expiry")
    if v <= 0 or v > EXPIRY_MAX_NS:
        raise OrderFormatError("bad_expiry")
    if v < NS_PER_S:
        raise OrderFormatError("expiry_not_nanoseconds")
    return int(v)


def _stp(p: dict) -> int | None:
    v = p.get("stp", p.get("stpFlag"))
    if v is None:
        return None
    if _is_int(v) and 0 <= v <= 4:
        return v or 1
    raise OrderFormatError("bad_stp")


def _loan(p: dict, leverage_on: bool) -> dict:
    leverage, settle = p.get("leverage"), p.get("settleFlag")
    if not leverage_on:
        if leverage not in (None, 0):
            raise OrderFormatError("leverage_not_offered")
        if settle not in (None, -2):
            raise OrderFormatError("settle_flag_not_supported")
        return {}
    out = {}
    if leverage is not None:
        if isinstance(leverage, bool) or not isinstance(leverage, (int, float)) or not math.isfinite(leverage):
            raise OrderFormatError("bad_leverage")
        if leverage < 0:
            raise OrderFormatError("bad_leverage")
        if leverage > 0:
            out["leverage"] = leverage
    if settle is not None:
        if not _is_int(settle) or settle < -2:
            raise OrderFormatError("bad_settle_flag")
        if settle != -2:
            out["settleFlag"] = settle
    return out


def queued(instruction: dict, leverage_on: bool = False) -> dict:
    """The queued form of a signed instruction: the old spelling the validators up to 0.6.8 rebuild."""
    kind = instruction.get("type")
    payload = instruction.get("payload")
    if kind not in _PLACE or not isinstance(payload, dict):
        return instruction
    p = payload
    if p.get("postOnly") not in (None, False):
        raise OrderFormatError("post_only_not_supported")
    loan = _loan(p, leverage_on)
    coid = p.get("clientOrderId")
    if coid is not None and not (_is_int(coid) and 0 <= coid <= CLIENT_ORDER_ID_MAX):
        raise OrderFormatError("bad_client_order_id")
    allow_partial = p.get("allowPartial", p.get("allow_partial"))
    if allow_partial is not None and not isinstance(allow_partial, bool):
        raise OrderFormatError("bad_allow_partial")
    if kind == "PLACE_ORDER_MARKET" and allow_partial is False:
        raise OrderFormatError("market_allow_partial_not_supported")

    out = {k: v for k, v in p.items() if k not in _CONSUMED}
    out["direction"] = _direction(p.get("direction"))
    out["quantity"] = _size(p)
    currency = _currency(p.get("currency"))
    if currency is not None:
        out["currency"] = currency
    stp = _stp(p)
    if stp is not None:
        out["stp"] = stp
    if allow_partial is not None:
        out["allowPartial"] = allow_partial
    out.update(loan)
    if kind == "PLACE_ORDER_LIMIT":
        out["tif"] = _time_in_force(p)
        expiry = p.get("expiryPeriod", p.get("expiry"))
        if out["tif"] == "GTT":
            if expiry is None:
                raise OrderFormatError("gtt_without_period")
            out["expiryPeriod"] = _expiry_ns(expiry)

    result = {k: v for k, v in instruction.items() if k != "payload"}
    result["payload"] = out
    if coid is not None:
        result["_client_order_id"] = coid
    return result


def engine(instruction: dict, leverage_on: bool = False) -> dict:
    """The engine form of a signed instruction: the engine's spelling."""
    kind = instruction.get("type")
    payload = instruction.get("payload")
    if kind not in _PLACE or not isinstance(payload, dict):
        return instruction
    p = payload
    loan = _loan(p, leverage_on)
    coid = p.get("clientOrderId")
    if coid is not None and not (_is_int(coid) and 0 <= coid <= CLIENT_ORDER_ID_MAX):
        raise OrderFormatError("bad_client_order_id")
    allow_partial = p.get("allowPartial", p.get("allow_partial"))
    if allow_partial is not None and not isinstance(allow_partial, bool):
        raise OrderFormatError("bad_allow_partial")
    post_only = p.get("postOnly")
    if post_only is not None and not isinstance(post_only, bool):
        raise OrderFormatError("bad_post_only")

    out = {k: v for k, v in p.items() if k not in _CONSUMED}
    out["direction"] = 0 if _direction(p.get("direction")) == "BUY" else 1
    out["volume"] = _size(p)
    currency = _currency(p.get("currency"))
    if currency is not None:
        out["currency"] = 0 if currency == "ALPHA" else 1
    stp = _stp(p)
    if stp is not None:
        out["stp"] = stp
    if allow_partial is not None:
        out["allowPartial"] = allow_partial
    out.update(loan)
    if kind == "PLACE_ORDER_LIMIT":
        if post_only is not None:
            out["postOnly"] = post_only
        tif = _time_in_force(p)
        out["timeInForce"] = _TIF_CODE[tif]
        expiry = p.get("expiryPeriod", p.get("expiry"))
        if tif == "GTT":
            if expiry is None:
                raise OrderFormatError("gtt_without_period")
            out["expiryPeriod"] = _expiry_ns(expiry)

    result = {k: v for k, v in instruction.items() if k != "payload"}
    result["payload"] = out
    if coid is not None:
        result["_client_order_id"] = coid
    return result


# ---- the order API's translation -----------------------------------------------------------------------------------


def parse_symbol(symbol) -> int:
    """'SN79' to 79; anything else is refused, as the order API refuses it."""
    s = str(symbol or "").strip().upper()
    if s.startswith("SN") and s[2:].isdigit():
        return int(s[2:])
    raise OrderFormatError("bad_symbol")


def _order_payload(req, netuid: int) -> tuple[str, dict]:
    lob_type = "PLACE_ORDER_MARKET" if req.type == "MARKET" else "PLACE_ORDER_LIMIT"
    payload: dict = {
        "direction": req.side,
        "bookId": netuid,
        "quantity": req.quantity,
        "currency": (req.currency or "ALPHA").upper(),
        "delegate": "",
        "allow_partial": req.allow_partial,
    }
    if lob_type == "PLACE_ORDER_LIMIT":
        payload["price"] = req.price or 0.0
        payload["tif"] = "IOC" if req.type == "LIMIT_IOC" else "GTC"
    elif req.tolerance is not None:
        payload["max_slippage"] = req.tolerance
    if req.stopLoss is not None:
        payload["stopLoss"] = req.stopLoss
    if req.takeProfit is not None:
        payload["takeProfit"] = req.takeProfit
    if req.sltpStd is not None:
        payload["sltpStd"] = req.sltpStd
    return lob_type, payload


class _ApiRequest:
    """The order API's request as its model reads the signed body: floats coerced, defaults filled, side and type
    upper-cased and the currency read as the signed routes read it, as the order API does before it converts."""

    def __init__(self, body: dict):
        self.side = str(body.get("side", "")).upper()
        self.type = str(body.get("type", "")).upper()
        self.quantity = float(body["quantity"])
        self.price = None if body.get("price") is None else float(body["price"])
        self.tolerance = float(body.get("tolerance", 0.005))
        self.allow_partial = _model_bool(body.get("allow_partial", True))
        self.currency = currency_name(body.get("currency") or None)
        self.stopLoss = None if body.get("stopLoss") is None else float(body["stopLoss"])
        self.takeProfit = None if body.get("takeProfit") is None else float(body["takeProfit"])
        self.sltpStd = None if body.get("sltpStd") is None else float(body["sltpStd"])


def _model_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if _is_int(v) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in ("true", "false", "1", "0", "yes", "no", "on", "off", "t", "f",
                                                    "y", "n"):
        return v.strip().lower() in ("true", "1", "yes", "on", "t", "y")
    raise OrderFormatError("bad_allow_partial")


# ---- the check -----------------------------------------------------------------------------------------------------


def canonical_hash(value, drop_signature: bool = False) -> str:
    """SHA3-256 of the canonical JSON the service hashes (keys sorted, no spaces); the order API's params hash leaves
    out a 'signature' key."""
    if drop_signature and isinstance(value, dict):
        value = {k: v for k, v in value.items() if k != "signature"}
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha3_256(canonical.encode()).hexdigest()


def has_signed_form(meta: dict) -> bool:
    return isinstance(meta, dict) and "signed" in meta


def hash_refusal(meta: dict) -> str | None:
    """Why the signed form does not stand behind the signature's hash, or None (also None without a signed form)."""
    if not has_signed_form(meta):
        return None
    kind = meta.get("signed_kind")
    if kind not in KINDS:
        return f"unknown signed_kind {kind!r}"
    digest = canonical_hash(meta.get("signed"), drop_signature=kind in ("api", "api_cancel"))
    if digest != str(meta.get("order_hash", "")).lower():
        return "signed form does not hash to order_hash"
    return None


def _client_part(order: dict) -> dict:
    return {k: order[k] for k in _CLIENT_KEYS if k in order}


def translations(signed_instruction: dict) -> list[dict]:
    """What the service may have queued for a signed instruction: the old spelling or the engine's, with leverage
    carried or not, as each switch of the service stands."""
    out = []
    for form in (queued, engine):
        for leverage_on in (False, True):
            try:
                out.append(_client_part(form(signed_instruction, leverage_on)))
            except OrderFormatError:
                continue
    return out


def api_translations(body: dict) -> list[dict]:
    """What the order API may have queued for a signed request body."""
    try:
        req = _ApiRequest(body)
        lob_type, payload = _order_payload(req, parse_symbol(body.get("symbol")))
    except (OrderFormatError, KeyError, TypeError, ValueError):
        return []
    out = []
    for form in (queued, engine):
        for leverage_on in (False, True):
            try:
                converted = form({"type": lob_type, "payload": payload}, leverage_on)["payload"]
            except OrderFormatError:
                continue
            out.append({"type": lob_type, "payload": converted, "_client_order_id": body.get("clientOrderId")})
    return out


def _same_uid(signed_uid, agent_id) -> bool:
    """The signed body's uid as the order API's model reads it (an int, or a decimal string it coerces) against the
    queued order's agent."""
    if isinstance(signed_uid, bool) or not isinstance(agent_id, int) or isinstance(agent_id, bool):
        return False
    if isinstance(signed_uid, int):
        return signed_uid == agent_id
    if isinstance(signed_uid, str) and signed_uid.strip().isdigit():
        return int(signed_uid.strip()) == agent_id
    return False


def content_refusal(order: dict, meta: dict) -> str | None:
    """Why the queued order is not what its signed form makes, or None (also None without a signed form). Run after
    hash_refusal and the signature."""
    if not has_signed_form(meta):
        return None
    kind, signed = meta.get("signed_kind"), meta.get("signed")
    differs = "queued order differs from the signed one"
    if kind == "instruction":
        candidates = translations(signed) if isinstance(signed, dict) else []
    elif kind == "batch":
        index = meta.get("batch_index")
        items = signed.get("instructions") if isinstance(signed, dict) else None
        if (not isinstance(items, list) or signed.get("count") != len(items) or not _is_int(index)
                or not 0 <= index < len(items) or not isinstance(items[index], dict)):
            return "batch index outside the signed batch"
        candidates = translations(items[index])
    elif kind == "api":
        if not isinstance(signed, dict) or not _same_uid(signed.get("uid"), order.get("agentId")):
            return differs
        candidates = api_translations(signed)
    elif kind == "api_cancel":
        if not isinstance(signed, dict) or not _same_uid(signed.get("uid"), order.get("agentId")):
            return differs
        if order.get("type") != "CANCEL_ORDERS":
            return differs
        if "symbol" in signed:
            try:
                book = parse_symbol(signed.get("symbol"))
            except OrderFormatError:
                return differs
            if (order.get("payload") or {}).get("bookId") != book:
                return differs
        return None
    else:
        return f"unknown signed_kind {kind!r}"
    mine = _client_part(order)
    if kind == "api":
        mine.setdefault("_client_order_id", None)
    return None if any(mine == c for c in candidates) else differs


def note_unsigned(engine_obj) -> None:
    """Count an order queued without a signed form (a service from before the change), for the drain's counts."""
    engine_obj.queued_unsigned_forms = getattr(engine_obj, "queued_unsigned_forms", 0) + 1


def take_unsigned(engine_obj) -> int:
    n = int(getattr(engine_obj, "queued_unsigned_forms", 0) or 0)
    engine_obj.queued_unsigned_forms = 0
    return n
