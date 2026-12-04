# SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""Starting a neuron when its chain endpoint does not answer.

A start whose chain is unreachable retries the connection a few times with a growing delay; when every attempt fails
the neuron can run on the metagraph it saved after its last successful sync (the chain cache), with syncing disabled,
and connect again on a later sync.
"""

import copy
import os
import pickle
import threading
import time
from collections.abc import Callable
from typing import Any

import bittensor as bt


def _bounded(make: Callable[[], Any], timeout: float | None) -> Any:
    """make() or TimeoutError after `timeout` seconds; a node that accepts the socket and never answers would otherwise
    hold an attempt for its own retries (several minutes). The abandoned call finishes on a daemon thread."""
    if timeout is None:
        return make()
    box: dict = {}

    def run():
        try:
            box["value"] = make()
        except BaseException as e:
            box["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"no answer within {timeout:.0f} s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def connect_with_retries(
    make: Callable[[], Any],
    attempts: int = 5,
    first_delay: float = 10.0,
    max_delay: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    attempt_timeout: float | None = None,
) -> Any | None:
    """The first connection `make` returns, or None once `attempts` have all raised or run out of time.

    The delay between attempts doubles from `first_delay` up to `max_delay`; there is no wait after the last attempt.
    `attempt_timeout` bounds each attempt.
    """
    delay = first_delay
    for attempt in range(1, attempts + 1):
        try:
            return _bounded(make, attempt_timeout)
        except Exception as e:
            bt.logging.warning(f"Chain connection attempt {attempt}/{attempts} failed: {e}")
            if attempt < attempts:
                sleep(delay)
                delay = min(delay * 2, max_delay)
    return None


def save_chain_cache(
    path: str, metagraph: Any, hyperparams: Any, block: int | None, max_uids: int | None = None
) -> None:
    """Write what a start without the chain runs on, atomically (a temporary file renamed over the old one).

    The metagraph is copied first: a synced one holds its live subtensor, whose websocket lock cannot be pickled, and
    bittensor's Metagraph.__copy__ leaves the copy's subtensor None. A failed write removes its temporary file.
    """
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        with open(tmp, "wb") as fh:
            pickle.dump({"metagraph": copy.copy(metagraph), "hyperparams": hyperparams, "block": block,
                         "max_uids": max_uids}, fh)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_chain_cache(path: str) -> dict | None:
    """The saved metagraph, hyperparameters and block, or None when the file is missing, unreadable or not a cache."""
    try:
        with open(path, "rb") as fh:
            cache = pickle.load(fh)
    except Exception:
        return None
    if not isinstance(cache, dict) or "metagraph" not in cache:
        return None
    return cache


def hotkeys_match(state_hotkeys: Any, cache_hotkeys: Any) -> bool:
    """Whether the saved state and the chain cache describe the same uids; an offline start on a cache that differs
    from the state would credit one hotkey's rounds to another."""
    return list(state_hotkeys or []) == list(cache_hotkeys or [])
