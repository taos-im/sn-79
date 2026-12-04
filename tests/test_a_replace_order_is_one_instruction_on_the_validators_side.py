# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""An atomic replace is one instruction from the miner to the engine (the validator and protocol half).

A miner replacing an order sent a cancel and a new placement; a refused placement left the order cancelled. The
REPLACE_ORDER instruction names the resting order and carries its replacement's limit fields, and the engine cancels
and places in one step or moves nothing. On success the engine answers with the cancel's notice for the old order and
the placement's notice for the replacement; a refusal comes back as ERDRO, and the old order still rests. This file
pins the validator's and the protocol's half: the instruction and its engine payload, the fields the first cut
refuses, the miner's helpers, the ERDRO notice in both trees, and the simulation validator's counting, ordering and
admission of a replace.
"""
import inspect
import random
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter, ValidationError

from taos.im.protocol import FinanceNotice, MarketSimulationStateUpdate
from taos.im.protocol import instructions as I
from taos.im.protocol.events import FinanceEvent
from taos.im.protocol.models import STP, LoanSettlementOption, OrderDirection, TimeInForce
from taos.im.protocol.response import FinanceAgentResponse
from taos.im.validator import block_stats, forward
from taos.im.validator.query import QueryService

SECOND = 1_000_000_000
REPLACE = dict(agentId=3, bookId=0, orderId=41, direction=OrderDirection.BUY, quantity=2.0, price=101.5,
               clientOrderId=7)


def _replace(**over):
    return I.ReplaceOrderInstruction(**{**REPLACE, **over})


# the instruction and its engine payload


def test_a_replace_sends_the_engine_the_old_order_and_the_replacements_limit_fields():
    msg = _replace(stp=STP.CANCEL_NEWEST, postOnly=True).serialize()
    assert msg["type"] == "REPLACE_ORDER" and msg["agentId"] == 3
    assert msg["payload"] == {
        "orderId": 41, "direction": OrderDirection.BUY, "volume": 2.0, "price": 101.5, "bookId": 0,
        "currency": I.OrderCurrency.BASE, "clientOrderId": 7, "postOnly": True, "allowPartial": True,
        "timeInForce": TimeInForce.GTC, "expiryPeriod": None, "stp": STP.CANCEL_NEWEST,
    }, "the limit payload's msgpack names, the old order's id beside them, nothing the engine inherits"


def test_a_replace_re_validated_from_its_own_payload_keeps_every_field():
    sent = _replace(stp=STP.CANCEL_BOTH, timeInForce=TimeInForce.GTT, expiryPeriod=5 * SECOND, allowPartial=False)
    again = I.ReplaceOrderInstruction(agentId=3, **sent.payload())
    assert again.payload() == sent.payload()


@pytest.mark.parametrize("field,value", [
    ("stop_loss", -0.01), ("take_profit", 0.02), ("leverage", 0.5), ("settleFlag", LoanSettlementOption.FIFO),
    ("settleFlag", 12),
    ("delegate", "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"), ("max_slippage", 0.01),
])
def test_a_replace_carrying_a_field_the_first_cut_leaves_out_is_invalid(field, value):
    with pytest.raises(ValidationError, match=field):
        _replace(**{field: value})


def test_the_left_out_fields_at_their_defaults_are_accepted():
    assert _replace(stop_loss=None, take_profit=None, leverage=0.0, settleFlag=LoanSettlementOption.NONE, delegate="",
                    max_slippage=None)


def test_no_stp_is_coerced_on_a_replace_as_on_a_placement():
    assert _replace(stp=STP.NO_STP).stp == STP.CANCEL_OLDEST


def test_the_response_union_reads_a_replace_by_its_type():
    r = FinanceAgentResponse.model_validate({"agent_id": 3, "instructions": [_replace().model_dump()]})
    assert isinstance(r.instructions[0], I.ReplaceOrderInstruction) and r.instructions[0].orderId == 41


def test_the_response_helper_adds_a_replace_and_refuses_what_limit_order_refuses():
    r = FinanceAgentResponse(agent_id=3)
    r.replace_order(book_id=0, order_id=41, direction=OrderDirection.SELL, quantity=1.0, price=99.0, clientOrderId=5)
    (ins,) = r.instructions
    assert ins.type == "REPLACE_ORDER" and ins.orderId == 41 and ins.direction == OrderDirection.SELL
    r.replace_order(book_id=0, order_id=41, direction=OrderDirection.SELL, quantity=1.0, price=99.0,
                    timeInForce=TimeInForce.GTT)
    r.replace_order(book_id=0, order_id=41, direction=OrderDirection.SELL, quantity=1.0, price=99.0,
                    timeInForce=TimeInForce.IOC, postOnly=True)
    assert len(r.instructions) == 1, "GTT without an expiry and a post-only IOC are refused, as limit_order refuses"


@pytest.mark.parametrize("engine", ("lz4", "zlib", "zstd"))
def test_a_miner_reply_with_a_replace_is_read_by_the_validator(engine):
    syn = MarketSimulationStateUpdate(timestamp=1, version=63, compression_engine=engine)
    syn.response = FinanceAgentResponse(agent_id=7)
    syn.response.replace_order(book_id=2, order_id=88, direction=OrderDirection.BUY, quantity=1.5, price=299.5)
    reply = syn.clear_inputs().compress()
    assert reply.decompress_reply(version=63, max_bytes=1 << 20, max_instructions=1_000) is None
    (ins,) = reply.response.instructions
    assert isinstance(ins, I.ReplaceOrderInstruction) and (ins.bookId, ins.orderId) == (2, 88)


# the ERDRO notice


ERDRO = {"y": "ERDRO", "t": 1, "a": 4, "b": 2, "o": 9, "c": 5, "s": 0, "q": 1.0, "p": 10.0,
         "m": "ORDER_NOT_FOUND"}


@pytest.mark.parametrize("tree", ("simulation", "exchange"))
def test_an_erdro_notice_parses_in_both_trees_and_names_the_order_that_still_rests(tree):
    if tree == "simulation":
        from taos.im.protocol.events import parse_notices
    else:
        from taos.im.protocol.exchange.events import parse_notices
    (ev,) = parse_notices({"4": [dict(ERDRO)]})[4]
    assert not isinstance(ev, dict) and ev.type == "ERDRO"
    assert (ev.bookId, ev.orderId, ev.clientOrderId, ev.message) == (2, 9, 5, "ORDER_NOT_FOUND")
    assert ev.success is False


def test_the_engines_long_form_refusal_becomes_erdro():
    ev = FinanceEvent.from_json({
        "type": "ERROR_RESPONSE_DISTRIBUTED_REPLACE_ORDER", "timestamp": 11,
        "payload": {"agentId": 4, "payload": {
            "requestPayload": {"orderId": 9, "bookId": 2, "clientOrderId": 5, "direction": 1, "price": 10.0,
                               "volume": 1.0},
            "errorPayload": {"message": "REPLACE_MISMATCH"}}},
    })
    assert ev.type == "ERDRO" and (ev.orderId, ev.side, ev.message, ev.agentId) == (9, 1, "REPLACE_MISMATCH", 4)


def test_the_state_updates_notice_union_takes_erdro():
    ev = TypeAdapter(FinanceNotice).validate_python(dict(ERDRO))
    assert type(ev).__name__ == "ReplaceRejectionEvent"


# the simulation validator


def _replies():
    cancel = I.CancelOrdersInstruction(agentId=3, bookId=0, cancellations=[I.CancelOrderInstruction(orderId=11,
                                                                                                    volume=None)])
    return {3: SimpleNamespace(response=FinanceAgentResponse(agent_id=3, instructions=[_replace(), cancel]),
                               dendrite=SimpleNamespace(process_time=0.4))}


def test_a_replace_is_counted_as_a_placement_sent_and_names_the_order_it_cancels():
    rows, named = block_stats.sent_counts([FinanceAgentResponse(agent_id=3, instructions=[_replace()])])
    assert rows == {3: {"placements_sent": 1, "cancel_orders_sent": 1}}
    assert named == [(3, 0, 41)]


def _validator(policy=None):
    return SimpleNamespace(
        config=SimpleNamespace(
            neuron=SimpleNamespace(timeout=3.0),
            scoring=SimpleNamespace(min_delay=10_000_000, max_delay=1_000_000_000, delay_policy=policy,
                                    min_instruction_delay=5_000_000, max_instruction_delay=25_000_000)),
        simulation=SimpleNamespace(time_unit="ns"), miner_stats={}, engine=SimpleNamespace(mode="simulation"))


def _answers(*extra):
    rdco = {"y": "RDCO", "b": 0, "c": [{"o": 41, "b": 0, "u": True}, {"o": 11, "b": 0, "u": True}]}
    return {3: [rdco, {"y": "RDPOL", "b": 0, "o": 42, "c": 7}, *extra]}


@pytest.mark.parametrize("path", ("unpacked", "packed"))
def test_the_engines_cancel_of_the_replaced_order_is_a_cancel_asked_not_a_self_trade_cancel(path):
    v = _validator()
    state = random.getstate()
    random.seed(3)
    try:
        if path == "unpacked":
            forward.update_sent_stats(v, forward.set_delays(v, _replies()))
        else:
            forward.take_packed_sent(v, QueryService._pack_orders(None, _replies(), forward.delay_settings(v)))
    finally:
        random.setstate(state)
    forward.update_placement_stats(v, _answers())
    row = v.miner_stats[3]
    assert (row["orders_cancelled"], row.get("stp_cancels", 0), row["placed"]) == (2, 0, 1)


def test_an_erdro_is_a_refused_placement_and_frees_the_named_order():
    v = _validator()
    forward.update_sent_stats(v, forward.set_delays(v, {3: _replies()[3]}))
    forward.update_placement_stats(v, {3: [dict(ERDRO, a=3, b=0, o=41)]})
    assert v.miner_stats[3]["refused"] == 1
    assert (3, 0, 41) not in v._cancel_pending, "the old order still rests: its cancel was never applied"


def test_under_the_measured_policy_a_replace_sorts_with_the_placements():
    v = _validator(policy="measured")
    (resp,) = forward.set_delays(v, _replies())
    assert [i.type for i in resp.instructions] == ["CANCEL_ORDERS", "REPLACE_ORDER"]


def _reply(uid, instructions):
    response = FinanceAgentResponse(agent_id=uid, instructions=instructions)
    return SimpleNamespace(response=response, is_timeout=False, is_failure=False, is_success=True, compressed=False,
                           dendrite=SimpleNamespace(status_message="", hotkey=f"5Hotkey{uid:03d}"))


def _request(volume_sums=None):
    return {"version": 64, "books": {}, "book_count": 2, "book_ids": [0, 1], "volume_sums": volume_sums or {},
            "capital_turnover_cap": 5.0, "miner_wealth": 100000.0, "volume_decimals": 2,
            "max_instructions_per_book": 1, "engine_mode": "simulation", "max_instruction_delay_ns": 600 * SECOND}


def test_admission_counts_a_replace_once_against_the_books_cap_and_gives_it_no_delegate():
    limit = I.PlaceLimitOrderInstruction(agentId=3, bookId=0, direction=OrderDirection.BUY, quantity=1.0, price=99.0,
                                         clientOrderId=None)
    svc = SimpleNamespace()
    syn = {3: _reply(3, [_replace(), limit])}
    QueryService.validate_responses(svc, syn, _request(), set())
    (kept,) = syn[3].response.instructions
    assert kept.type == "REPLACE_ORDER" and [d["reason"] for d in svc._dropped_detail] == ["per_book_cap"]
    assert "delegate" not in kept.payload(), "the engine gives the replacement the old order's delegate"


def test_admission_drops_a_replace_on_a_book_at_the_volume_cap_as_a_placement():
    svc = SimpleNamespace()
    syn = {3: _reply(3, [_replace()])}
    QueryService.validate_responses(svc, syn, _request({3: {0: 500000.0}}), set())
    assert syn[3].response.instructions == [] and svc._dropped_detail[0]["reason"] == "volume_cap"


def test_a_second_uid_of_a_coldkey_has_its_replace_refused_as_a_placement():
    trading_uid = pytest.importorskip("taos.im.validator.engines.trading_uid")
    kept, refused = trading_uid.refuse_second_uids(
        [{"agentId": 2, "type": "REPLACE_ORDER", "payload": {"bookId": 1, "orderId": 5}}],
        {1: "5Cold", 2: "5Cold"}, {"5Cold": 1})
    assert kept == [] and refused and refused[0]["uid"] == 2


def test_the_validators_notice_cap_keeps_erdro_for_the_data_service():
    from taos.im.neurons import validator as vmod
    src = inspect.getsource(vmod)
    block = src[src.index("def _cap_notices_per_book"):]
    block = block[:block.index("by_book")]
    assert "'ERDRO'" in block


# the miner's side


def test_the_unified_response_builds_a_replace_in_simulation_mode():
    from taos.im.agents import UnifiedAgentResponse
    r = UnifiedAgentResponse(agent_id=3, exchange_mode=False)
    r.replace_order(book_id=0, order_id=41, direction=OrderDirection.BUY, quantity=2.0, price=101.5, clientOrderId=7)
    (ins,) = r.finalize().instructions
    assert isinstance(ins, I.ReplaceOrderInstruction) and ins.payload()["orderId"] == 41


def test_the_unified_response_builds_the_exchange_replace_in_exchange_mode():
    from taos.im.agents import UnifiedAgentResponse
    from taos.im.protocol.exchange.instructions import ReplaceOrderInstruction as XchReplace
    r = UnifiedAgentResponse(agent_id=3, exchange_mode=True, delegate="5Hot")
    r.replace_order(book_id=0, order_id=41, direction=OrderDirection.BUY, quantity=2.0, price=101.5)
    (ins,) = r.instructions
    assert isinstance(ins, XchReplace) and ins.payload()["orderId"] == 41 and "delegate" not in ins.payload()


def test_the_agent_tells_a_refused_replace_to_on_replace_rejected_on_both_paths():
    from taos.im.agents import FinanceAgent, FinanceAgentBase
    assert "onReplaceRejected" in FinanceAgentBase.__dict__
    assert FinanceAgentBase.onReplaceRejected(SimpleNamespace(), FinanceEvent.from_json(dict(ERDRO))) is None
    update = inspect.getsource(FinanceAgentBase.update)
    case = update[update.index('"ERDRO"'):]
    assert "self.onReplaceRejected(event)" in case[:200], "the simulation path dispatches ERDRO"
    seen = []

    class _A:
        _dispatch_notice_handlers = FinanceAgent._dispatch_notice_handlers
        _notice_log_line = FinanceAgent._notice_log_line
        uid = 4

        def onReplaceRejected(self, event):
            seen.append(event)

    a = _A()
    a.events = [FinanceEvent.from_json(dict(ERDRO))]
    a._dispatch_notice_handlers(SimpleNamespace(dendrite=SimpleNamespace(hotkey="h")))
    assert len(seen) == 1 and seen[0].orderId == 9
