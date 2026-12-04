# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""A dropped instruction at admission is recorded with its reason and its round (the record half).

The query service drops an instruction whose delay exceeds the bound, a non-cancel on a (uid, book) at or over the
volume cap, every instruction past the per-book cap and one naming a book the run has not, and voids a whole
response whose agent id is not the miner's or that carries a reset. Each left a log line and one per-uid count,
`dropped`, with no reason, instruction or round, and a voided response was not counted at all. Now every drop is an
event with uid, book, instruction type and reason; forward.py counts it into the miner's block by reason, keeps the
round's events on the validator with the round and the state's time as the record, and the ingest payload carries
them to the data service. The miner's notice is the other half.
"""
import pathlib
from types import SimpleNamespace

from taos.im.protocol.models import OrderDirection
from taos.im.protocol.response import FinanceAgentResponse
from taos.im.validator import block_stats, forward, report
from taos.im.validator.query import QueryService

SECOND = 1_000_000_000


def _reply(uid, books=(0,), delay=0, agent_id=None):
    response = FinanceAgentResponse(agent_id=uid)
    for book in books:
        response.limit_order(book_id=book, direction=OrderDirection.BUY, quantity=1.0, price=299.0)
        response.instructions[-1].delay = delay
        if agent_id is not None:
            response.instructions[-1].agentId = agent_id
    return SimpleNamespace(response=response, is_timeout=False, is_failure=False, is_success=True, compressed=False,
                           dendrite=SimpleNamespace(status_message="", hotkey=f"5Hotkey{uid:03d}"))


def _request(volume_sums=None, **extra):
    req = {"version": 64, "books": {}, "book_count": 2, "book_ids": [0, 1], "volume_sums": volume_sums or {},
           "capital_turnover_cap": 5.0, "miner_wealth": 100000.0, "volume_decimals": 2,
           "max_instructions_per_book": 1, "engine_mode": "simulation", "max_instruction_delay_ns": 600 * SECOND}
    req.update(extra)
    return req


def test_each_drop_site_records_the_uid_the_book_the_type_and_its_reason():
    svc = SimpleNamespace()
    synapses = {1: _reply(1, delay=601 * SECOND), 2: _reply(2), 3: _reply(3, books=(0, 0)), 4: _reply(4, books=(7,)),
                5: _reply(5, agent_id=9), 6: _reply(6)}
    QueryService.validate_responses(svc, synapses, _request({2: {0: 500000.0}}), set())
    by_uid = {d["uid"]: d for d in svc._dropped_detail}
    assert by_uid[1]["reason"] == "delay_bound" and by_uid[1]["book"] == 0 and by_uid[1]["type"] == "PLACE_ORDER_LIMIT"
    assert by_uid[2]["reason"] == "volume_cap"
    assert by_uid[3]["reason"] == "per_book_cap" and len([d for d in svc._dropped_detail if d["uid"] == 3]) == 1
    assert by_uid[4]["reason"] == "invalid_book" and by_uid[4]["book"] == 7
    assert by_uid[5]["reason"] == "agent_id" and by_uid[5]["count"] == 1, "the voided response is counted"
    assert 6 not in by_uid and len(synapses[6].response.instructions) == 1
    assert svc._dropped_instructions == {1: 1, 2: 1, 3: 1, 4: 1, 5: 1}, "every drop is also in the per-uid count"


def test_the_drops_reach_the_miners_block_by_reason_and_the_record_with_the_round():
    v = SimpleNamespace(miner_stats={}, step=4471, last_state=SimpleNamespace(timestamp=54_000_000_000_000))
    drops = [{"uid": 1, "book": 0, "type": "PLACE_ORDER_LIMIT", "reason": "delay_bound"},
             {"uid": 1, "book": 3, "type": "PLACE_ORDER_MARKET", "reason": "volume_cap"},
             {"uid": 5, "book": None, "type": None, "reason": "agent_id", "count": 2}]
    forward.update_dropped_stats(v, {"validation_stats": {"dropped": {1: 2, 5: 2}, "drops": drops}})
    assert v.miner_stats[1]["dropped"] == 2 and v.miner_stats[1]["dropped_delay_bound"] == 1
    assert v.miner_stats[1]["dropped_volume_cap"] == 1 and v.miner_stats[5]["dropped_agent_id"] == 2
    record = forward.admission_drops_payload(v)
    assert [r["uid"] for r in record] == [1, 1, 5] and all(r["round"] == 4471 for r in record)
    assert record[0]["ts"] == 54_000_000_000_000 and record[2]["count"] == 2
    forward.update_dropped_stats(v, {"validation_stats": {}})
    assert forward.admission_drops_payload(v) == [], "the payload carries the current round's drops only"
    assert len(v.admission_drops) == 3, "the record keeps them"


def test_a_validator_without_the_record_yet_takes_it_from_empty():
    v = SimpleNamespace(miner_stats={}, step=1)
    forward.update_dropped_stats(v, {"validation_stats": {"drops": [{"uid": 2, "book": 1, "type": "PLACE_ORDER_LIMIT",
                                                                       "reason": "per_book_cap"}]}})
    assert forward.admission_drops_payload(v)[0]["ts"] is None and v.miner_stats[2]["dropped_per_book_cap"] == 1


def test_the_block_publishes_the_drops_by_reason_and_the_reset_row_holds_them_at_zero():
    row = block_stats.empty_block_stats()
    published = dict(report.round_block_gauges(row))
    for reason in block_stats.DROP_REASONS:
        assert published[f"dropped_{reason}"] == 0, reason
    row["dropped_invalid_book"] = 3
    assert dict(report.round_block_gauges(row))["dropped_invalid_book"] == 3


def test_the_record_is_bounded():
    v = SimpleNamespace(miner_stats={}, step=1)
    drops = [{"uid": 1, "book": 0, "type": "PLACE_ORDER_LIMIT", "reason": "delay_bound"}] * (forward.DROP_RECORD_CAP + 5)
    forward.update_dropped_stats(v, {"validation_stats": {"drops": drops}})
    assert len(v.admission_drops) == forward.DROP_RECORD_CAP


def test_the_ingest_payload_and_the_wire_carry_the_record():
    root = pathlib.Path(__file__).resolve().parents[1]
    validator = (root / "taos" / "im" / "neurons" / "validator.py").read_text()
    assert "'admission_drops': admission_drops_payload(self)" in validator, "the ingest payload no longer carries it"
    query = (root / "taos" / "im" / "validator" / "query.py").read_text()
    assert '"drops": list(getattr(self, "_dropped_detail", None) or [])' in query, "the wire no longer carries it"


def test_each_drop_names_the_order_as_sent_its_client_order_id_and_the_signing_hotkey():
    """Each drop is recorded once per instruction with the order as sent."""
    svc = SimpleNamespace()
    reply = _reply(1, delay=601 * SECOND)
    reply.response.instructions[0].clientOrderId = 4242
    QueryService.validate_responses(svc, {1: reply, 5: _reply(5, agent_id=9)}, _request(), set())
    by_uid = {d["uid"]: d for d in svc._dropped_detail}
    d = by_uid[1]
    assert d["client_order_id"] == 4242 and d["hotkey"] == "5Hotkey001"
    sent = d["sent"]
    assert sent["direction"] == OrderDirection.BUY and sent["volume"] == 1.0 and sent["price"] == 299.0
    assert sent["bookId"] == 0 and sent["timeInForce"] is not None and "stp" in sent
    void = by_uid[5]
    assert void["hotkey"] == "5Hotkey005" and void["sent"] is None and void["client_order_id"] is None


def test_the_record_and_the_payload_carry_the_order_as_sent_through():
    v = SimpleNamespace(miner_stats={}, step=9)
    drops = [{"uid": 1, "book": 0, "type": "PLACE_ORDER_LIMIT", "reason": "delay_bound", "client_order_id": 7,
              "hotkey": "5H", "sent": {"direction": 0, "volume": 1.0, "price": 299.0}}]
    forward.update_dropped_stats(v, {"validation_stats": {"drops": drops}})
    (row,) = forward.admission_drops_payload(v)
    assert row["client_order_id"] == 7 and row["hotkey"] == "5H" and row["sent"]["price"] == 299.0
