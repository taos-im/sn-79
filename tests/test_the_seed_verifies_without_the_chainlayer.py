# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The fundamental seed verifies quicknet's beacons without the chainlayer.

beacon_verifier() took the chainlayer's verifier or nothing, and a validator without the chainlayer counted every
drand round unverified. Now it takes the chainlayer's where installed, else the pure-Python one (drand_verify, on
py_ecc), else nothing; the fallback takes seconds a check, so the fetch runs it off the event loop; the report
publishes which verifier is in use.
"""
import asyncio
import hashlib
import sys
import threading
import types

from taos.im.validator import fundamental_seed as fs
from taos.im.validator import report


def _reset(monkeypatch, chainlayer=None, fallback=None):
    """Install or remove the two verifier modules and forget the cached choice."""
    monkeypatch.setattr(fs, "_VERIFIER", None)
    monkeypatch.setattr(fs, "_VERIFIER_NAME", "none")
    for name, mod in (("mvtrx_chainlayer", chainlayer), ("taos.im.validator.drand_verify", fallback)):
        if mod is None:
            monkeypatch.setitem(sys.modules, name, None)   # import raises ImportError
        else:
            monkeypatch.setitem(sys.modules, name, mod)


def _module(name, verify, slow=False):
    mod = types.ModuleType(name)
    verify.slow = slow
    mod.verify_quicknet_beacon = verify
    return mod


def test_the_chainlayer_wins_where_it_is_installed(monkeypatch):
    chain = _module("mvtrx_chainlayer", lambda r, s: True)
    _reset(monkeypatch, chainlayer=chain, fallback=_module("taos.im.validator.drand_verify", lambda r, s: False, True))
    assert fs.beacon_verifier() is chain.verify_quicknet_beacon and fs.verifier_name() == "chainlayer"


def test_the_pure_python_verifier_is_taken_where_the_chainlayer_is_absent(monkeypatch):
    fallback = _module("taos.im.validator.drand_verify", lambda r, s: True, slow=True)
    _reset(monkeypatch, chainlayer=None, fallback=fallback)
    assert fs.beacon_verifier() is fallback.verify_quicknet_beacon and fs.verifier_name() == "python"


def test_without_either_the_seed_still_runs_unverified(monkeypatch):
    _reset(monkeypatch, chainlayer=None, fallback=None)
    assert fs.beacon_verifier() is None and fs.verifier_name() == "none"


def _beacon(r, sig_hex):
    return {"round": r, "signature": sig_hex, "randomness": hashlib.sha256(bytes.fromhex(sig_hex)).hexdigest()}


def _aiohttp(monkeypatch, beacon):
    class _Resp:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def json(self, content_type=None):
            return dict(beacon)

    class _Session:
        def __init__(self, timeout=None):
            pass

        def get(self, url):
            return _Resp()

    mod = types.ModuleType("aiohttp")
    mod.ClientTimeout = lambda total=None: None
    mod.ClientError = type("ClientError", (Exception,), {})
    mod.ClientSession = _Session
    monkeypatch.setitem(sys.modules, "aiohttp", mod)
    monkeypatch.setattr(fs, "_SESSIONS", {})


def test_a_slow_verifier_runs_off_the_event_loop_and_a_fast_one_on_it(monkeypatch):
    sig = "ab" * 48
    _aiohttp(monkeypatch, _beacon(7, sig))
    threads = []

    def verify(r, s):
        threads.append(threading.current_thread() is threading.main_thread())
        return True

    verify.slow = True
    out = asyncio.run(fs.http_randomness(7, verifier=verify))
    assert out is not None and out[1] == "drand" and threads and not any(threads), "the slow check ran on the loop"
    threads.clear()
    fast = lambda r, s: True  # noqa: E731
    asyncio.run(fs.http_randomness(7, verifier=fast))
    assert threads == [], "a fast verifier is called inline, not recorded by this stub"


def test_the_report_publishes_which_verifier_is_in_use(monkeypatch):
    _reset(monkeypatch, chainlayer=None, fallback=_module("taos.im.validator.drand_verify", lambda r, s: True, True))
    fields = fs.report_fields(types.SimpleNamespace())
    assert fields["fundamental_seed_verifier"] == "python"
    holder = types.SimpleNamespace(fundamental_seed_verifier="python")
    assert ("verifier", {"name": "python"}) in report.fundamental_seed_info(holder)
    assert report.fundamental_seed_info(types.SimpleNamespace()) == []
