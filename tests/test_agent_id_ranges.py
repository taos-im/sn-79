"""One definition of which agent ids are miners, benchmark agents and bound traders.

A trader without a miner binds through the data service and gets trader_id = 1,000,000 + the bind's sequence
number; the engine trades for it under that id. Miners hold the subnet's uids and benchmark agents the slots
right after them, and the validator's dense per-uid structures (scores, histories) cover only those. Every path
that walks agents asks this module which kind an id is, so a bound trader is never scored or paid and never lands
in a dense array.
"""

import pytest

from taos.im.validator.ranges import (
    TRADER_BASE,
    AgentKind,
    engine_agent_id,
    is_bound_trader,
    kind_of,
    scored,
)


def test_the_trader_base_matches_the_data_service():
    assert TRADER_BASE == 1_000_000


@pytest.mark.parametrize(
    "agent_id,expected",
    [
        (0, AgentKind.MINER),
        (255, AgentKind.MINER),
        (256, AgentKind.BENCHMARK),
        (257, AgentKind.BENCHMARK),
        (258, AgentKind.UNKNOWN),
        (999_999, AgentKind.UNKNOWN),
        (1_000_000, AgentKind.UNKNOWN),
        (1_000_001, AgentKind.TRADER),
        (-1, AgentKind.UNKNOWN),
    ],
)
def test_kind_of_reads_the_three_ranges(agent_id, expected):
    # 256 miner slots, two benchmark agents after them; trader ids start at base + 1 (sequence numbers start at 1).
    assert kind_of(agent_id, max_uids=256, n_benchmark=2) is expected


def test_only_miners_and_benchmark_agents_are_scored():
    assert scored(0, max_uids=256, n_benchmark=2)
    assert scored(257, max_uids=256, n_benchmark=2)
    assert not scored(1_000_001, max_uids=256, n_benchmark=2), "a bound trader would be scored and paid"
    assert not scored(300, max_uids=256, n_benchmark=2)


def test_is_bound_trader_needs_no_subnet_size():
    assert is_bound_trader(1_000_001)
    assert not is_bound_trader(1_000_000)
    assert not is_bound_trader(255)


def test_the_engine_trades_a_trader_under_its_trader_id():
    assert engine_agent_id(1_000_042) == 1_000_042


@pytest.mark.parametrize("bad", [255, 1_000_000, 2**31])
def test_an_id_outside_the_trader_range_is_refused(bad):
    # The engine's agent id is a signed 32-bit integer; a miner's uid is never a trader's.
    with pytest.raises(ValueError):
        engine_agent_id(bad)


def test_a_subnet_that_reaches_the_trader_base_is_refused():
    with pytest.raises(ValueError):
        kind_of(5, max_uids=999_999, n_benchmark=2)
