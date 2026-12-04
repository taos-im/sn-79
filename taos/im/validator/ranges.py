"""Which agent ids are miners, benchmark agents and bound traders.

Miners hold the subnet's uids, 0 to max_uids - 1. Benchmark agents hold the slots right after them, max_uids to
max_uids + n_benchmark - 1. A trader without a miner, bound through the data service, holds TRADER_BASE plus its
bind's sequence number, which starts at 1 and is never reused, and the engine trades for it under that id. The
validator's dense per-uid structures (scores, histories, the extended metagraph) cover miners and benchmark agents
only; a bound trader is never scored or paid. Every path that walks agents asks kind_of or scored.

TRADER_BASE must match the data service's trader id base.
"""

from enum import Enum

TRADER_BASE = 1_000_000
_ENGINE_ID_MAX = 2**31 - 1


class AgentKind(Enum):
    MINER = "miner"
    BENCHMARK = "benchmark"
    TRADER = "trader"
    UNKNOWN = "unknown"


def is_bound_trader(agent_id: int) -> bool:
    return TRADER_BASE < agent_id <= _ENGINE_ID_MAX


def kind_of(agent_id: int, max_uids: int, n_benchmark: int) -> AgentKind:
    if max_uids + n_benchmark > TRADER_BASE:
        raise ValueError(f"{max_uids} uids and {n_benchmark} benchmark slots reach the trader base {TRADER_BASE}")
    if 0 <= agent_id < max_uids:
        return AgentKind.MINER
    if max_uids <= agent_id < max_uids + n_benchmark:
        return AgentKind.BENCHMARK
    if is_bound_trader(agent_id):
        return AgentKind.TRADER
    return AgentKind.UNKNOWN


def scored(agent_id: int, max_uids: int, n_benchmark: int) -> bool:
    """Whether the id is scored and paid: miners and benchmark agents, never a bound trader."""
    return kind_of(agent_id, max_uids, n_benchmark) in (AgentKind.MINER, AgentKind.BENCHMARK)


def engine_agent_id(trader_id: int) -> int:
    """The engine agent id a bound trader trades under: its trader id, checked to be one."""
    if not is_bound_trader(trader_id):
        raise ValueError(f"{trader_id} is not a bound trader's id (above {TRADER_BASE}, a signed 32-bit integer)")
    return trader_id
