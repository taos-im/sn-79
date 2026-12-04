# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The trader's own client order id of an interface or API order, by the order's UUID.

The data service queues each order with the trader's client order id as `_client_order_id`, a string or an int. The
validator stamps a numeric token of its own into the order's clientOrderId for the engine, so the engine's answers
tie back to the order, and keeps the UUID beside it ('xo' on the order's notices). The trader's id is kept here by
the UUID and travels as 'xc' beside 'xo', unchanged; a refusal's text names it, never the token. The map is bounded
as the token maps are: past KEPT entries the oldest PRUNED are dropped."""

KEY = "_client_order_id"
NOTICE_KEY = "xc"
KEPT = 10_000
PRUNED = 1_000


def client_id_of(order) -> str | int | None:
    """The queued order's client order id, or None when it has none (an empty string, a bool or any other type is
    none)."""
    value = order.get(KEY) if isinstance(order, dict) else None
    if isinstance(value, bool) or not isinstance(value, (str, int)) or value == "":
        return None
    return value


def remember(ids: dict, order_uuid, client_id) -> None:
    """Keep the client id against the order's UUID; nothing when either is missing."""
    if not order_uuid or client_id is None:
        return
    ids[str(order_uuid)] = client_id
    if len(ids) > KEPT:
        for stale in list(ids)[:PRUNED]:
            ids.pop(stale, None)


def lookup(ids, order_uuid) -> str | int | None:
    if not order_uuid or not ids:
        return None
    return ids.get(str(order_uuid))


def stamp(notice, ids):
    """Put the trader's id as 'xc' on a notice that names its order by 'xo'. Returns the notice."""
    if isinstance(notice, dict) and notice.get("xo"):
        client_id = lookup(ids, notice["xo"])
        if client_id is not None:
            notice[NOTICE_KEY] = client_id
    return notice


def named(client_id) -> str:
    """The clause a refusal's text gives the order: ' (clientOrderId <id>)', or nothing without an id."""
    return f" (clientOrderId {client_id})" if client_id is not None else ""
