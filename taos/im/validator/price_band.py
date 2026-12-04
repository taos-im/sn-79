# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""What the price band cut and refused, as totals for the validator's gauges.

An engine whose exchange carries a price band lists each order or close the band cut in its response's 'band' list
and reports each order it refused whole among its rejects with the reason PRICE_BAND. The engine calls count() on every
response, and the report publishes the totals since the process started. A response without a band list (the simulation engine's, or an engine's from before the band) adds
nothing, and an engine that never sent one has no totals, so a reader sees 'not measured' rather than a zero.

The simulation engine's band is counted on the notices the validator forwards instead: a placement
answered ERDPOL or ERDPOM with the message PRICE_BAND is a crossing limit refused whole (every opposite level beyond
the band), and a cancellation carrying the message PRICE_BAND is a band-cut leftover the book ended. Counted from the
first batch of notices, so a 0.6.9 validator publishes price_band_sim_refusals and price_band_sim_cuts as zeros,
measured; a validator before it publishes neither. Both sets are published as gauges."""

REASON = "PRICE_BAND"


def count(engine, response) -> None:
    """Add a response's band cuts and band refusals to the engine's totals; nothing without a band list."""
    if not isinstance(response, dict) or not isinstance(response.get("band"), list):
        return
    totals = getattr(engine, "_price_band_totals", None)
    if totals is None:
        totals = {"cuts": 0, "cut_closes": 0, "refusals": 0}
        engine._price_band_totals = totals
    for cut in response["band"]:
        if not isinstance(cut, dict):
            continue
        totals["cuts"] += 1
        if cut.get("k") == "close":
            totals["cut_closes"] += 1
    for reject in response.get("rejects") or []:
        if isinstance(reject, dict) and reject.get("m") == REASON:
            totals["refusals"] += 1


_REFUSAL_TYPES = frozenset({"ERDPOL", "ERDPOM", "ERROR_RESPONSE_DISTRIBUTED_PLACE_ORDER_LIMIT",
                            "ERROR_RESPONSE_DISTRIBUTED_PLACE_ORDER_MARKET"})
_CANCEL_TYPES = frozenset({"RDCO", "ERDCO", "RESPONSE_DISTRIBUTED_CANCEL_ORDERS",
                           "ERROR_RESPONSE_DISTRIBUTED_CANCEL_ORDERS"})


def _field(obj, short, long):
    """A wire field off an event model or its raw dict, by its wire name or its alias."""
    if isinstance(obj, dict):
        return obj.get(short, obj.get(long))
    value = getattr(obj, short, None)
    return value if value is not None else getattr(obj, long, None)


def count_notices(engine, notices) -> None:
    """Add a batch of forwarded notices' band refusals and band-cut cancels to the simulation totals; the first batch,
    empty or not, starts them at zero. A notice the count cannot read costs that notice only."""
    totals = getattr(engine, "_price_band_sim_totals", None)
    if totals is None:
        totals = {"sim_refusals": 0, "sim_cuts": 0}
        try:
            engine._price_band_sim_totals = totals
        except AttributeError:
            return
    for notice in notices or []:
        event = getattr(notice, "event", notice)
        if event is None or isinstance(event, str):
            continue
        kind = _field(event, "y", "type")
        if kind in _REFUSAL_TYPES:
            if _field(event, "m", "message") == REASON:
                totals["sim_refusals"] += 1
        elif kind in _CANCEL_TYPES:
            for cancellation in _field(event, "c", "cancellations") or []:
                if cancellation is not None and _field(cancellation, "m", "message") == REASON:
                    totals["sim_cuts"] += 1


def health(engine) -> dict | None:
    """The totals for the report: the exchange's after the first response with a band list, the simulation's after
    the first batch of notices, side by side when an engine sends both; None before either."""
    exchange = getattr(engine, "_price_band_totals", None)
    simulation = getattr(engine, "_price_band_sim_totals", None)
    if exchange is None and simulation is None:
        return None
    out = {}
    if exchange is not None:
        out.update(exchange)
    if simulation is not None:
        out.update(simulation)
    return out


def gauge_name(key: str) -> str:
    """price_band_cuts, price_band_cut_closes, price_band_refusals; price_band_sim_refusals, price_band_sim_cuts."""
    return f"price_band_{key}"
