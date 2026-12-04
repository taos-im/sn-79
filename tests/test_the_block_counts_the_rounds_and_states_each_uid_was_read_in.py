# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""Two block counters beside the others, so a state whose answers the counting never read shows: sent_rounds, the rounds
in which the uid's placements were counted as sent, and answer_states, the states in which its notices were read for
placed, refused and fills. Where the placed-and-refused count falls short of the placements sent, these two published
per block count the skipped states, and their timing is read off the log."""
from types import SimpleNamespace

from taos.im.protocol.models import OrderDirection
from taos.im.protocol.response import FinanceAgentResponse
from taos.im.validator import block_stats, forward, report


def _n(y):
    return {"y": y, "u": y[0] != "E", "m": "", "b": 5, "c": []}


def test_a_state_read_counts_once_per_uid_present_whatever_its_notices_hold():
    v = SimpleNamespace(miner_stats={})
    forward.update_placement_stats(v, {3: [_n("RDPOL"), _n("RDPOL"), _n("ET")], 4: [_n("ERDPOL")], 5: []})
    forward.update_placement_stats(v, {3: [_n("RDCO")]})
    assert v.miner_stats[3]["answer_states"] == 2 and v.miner_stats[3]["placed"] == 2
    assert v.miner_stats[4]["answer_states"] == 1 and v.miner_stats[5]["answer_states"] == 1


def test_a_round_with_placements_sent_counts_once_per_uid():
    v = SimpleNamespace(miner_stats={})
    r = FinanceAgentResponse(agent_id=4)
    r.limit_order(book_id=0, direction=OrderDirection.BUY, quantity=1.0, price=299.0)
    r.limit_order(book_id=1, direction=OrderDirection.SELL, quantity=1.0, price=301.0)
    c = FinanceAgentResponse(agent_id=6)
    c.cancel_orders(book_id=0, order_ids=[11])
    forward.update_sent_stats(v, [r, c])
    forward.update_sent_stats(v, [r])
    assert (v.miner_stats[4]["placements_sent"], v.miner_stats[4]["sent_rounds"]) == (4, 2)
    assert v.miner_stats[6]["sent_rounds"] == 0, "a round of cancels alone sends no placement"


def test_both_are_block_counters_published_and_reset_with_the_block():
    assert "sent_rounds" in block_stats.BLOCK_COUNTERS and "answer_states" in block_stats.BLOCK_COUNTERS
    row = block_stats.empty_block_stats()
    row["sent_rounds"], row["answer_states"] = 7, 5
    names = dict(report.round_block_gauges(row))
    assert (names["sent_rounds"], names["answer_states"]) == (7, 5)
    old = {"requests": 5, "timeouts": 0, "failures": 0, "rejections": 0, "call_time": []}
    assert dict(report.round_block_gauges(old))["answer_states"] == 0, "a row from an older state reads zero"


def test_each_state_read_logs_one_line_naming_its_stamp_and_the_uids_counted(monkeypatch):
    """A debug line per state read, [PLACEMENT-COUNT], with the state's stamp, the uids counted and the bound traders
    skipped, so the states the counting read can be paired with the states the query sent (the skipped states are
    spread, not at a block's edge, and the INFO log names none of them)."""
    import bittensor as bt
    from taos.im.validator.ranges import TRADER_BASE

    lines = []
    monkeypatch.setattr(bt.logging, "debug", lambda msg, *a, **k: lines.append(str(msg)))
    v = SimpleNamespace(miner_stats={})
    forward.update_placement_stats(v, {3: [_n("RDPOL")], 4: [], TRADER_BASE + 2: [_n("RDPOL")]}, ts=1234)
    forward.update_placement_stats(v, None, ts=1235)
    got = [ln for ln in lines if ln.startswith("[PLACEMENT-COUNT]")]
    assert got == ["[PLACEMENT-COUNT] ts=1234 uids=2 traders=1", "[PLACEMENT-COUNT] ts=1235 uids=0 traders=0"]
    assert TRADER_BASE + 2 not in v.miner_stats, "a trader's answers count toward no miner's stats"
