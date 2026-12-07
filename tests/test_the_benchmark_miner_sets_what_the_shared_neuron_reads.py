# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The benchmark miner sets, before it calls them, every attribute the shared neuron's chain methods read.

BenchmarkMiner.__init__ does not run BaseNeuron.__init__: it repeats the set-up for a neuron that is never
registered. When BaseNeuron.__init__ began setting chain_offline, which update_block and update_hyperparams read, the
benchmark started without it and raised AttributeError on its first update_block, so the testnet benchmark
crash-looped from its start on 0.6.9 (hundreds of restarts an hour). Read from the source, so the
next attribute the base adds is caught the same way."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "taos" / "common" / "neurons" / "__init__.py"
BENCHMARK = ROOT / "taos" / "im" / "neurons" / "benchmark.py"
CALLED = ("update_block", "update_hyperparams")


def _function(tree, cls, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise AssertionError(f"{cls}.{name} not found")


def _self_attrs(node, ctx):
    return {n.attr for n in ast.walk(node)
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"
            and isinstance(n.ctx, ctx)}


def test_the_benchmark_sets_each_base_attribute_its_chain_calls_read_before_calling_them():
    base = ast.parse(BASE.read_text())
    set_by_base = _self_attrs(_function(base, "BaseNeuron", "__init__"), ast.Store)
    read = set()
    for name in CALLED:
        read |= _self_attrs(_function(base, "BaseNeuron", name), ast.Load)
    needed = (read & set_by_base) - {"config", "subtensor", "metagraph", "wallet", "uid"}
    assert "chain_offline" in needed, "the guard no longer reads what it was written for"

    init = _function(ast.parse(BENCHMARK.read_text()), "BenchmarkMiner", "__init__")
    first_call = min((n.lineno for n in ast.walk(init)
                      if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                      and isinstance(n.func.value, ast.Name) and n.func.value.id == "self"
                      and n.func.attr in CALLED), default=None)
    assert first_call is not None, "BenchmarkMiner.__init__ no longer calls the chain methods"
    assigned_before = {n.attr for n in ast.walk(init)
                       if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                       and isinstance(n.value, ast.Name) and n.value.id == "self" and n.lineno < first_call}
    missing = sorted(needed - assigned_before)
    assert not missing, f"BenchmarkMiner calls {CALLED} before setting {missing}, which BaseNeuron.__init__ sets"
