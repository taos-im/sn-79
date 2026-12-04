# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The accounting of the same states gives the same structures whatever the interpreter's hash seed.

Main and the scoring child are two processes with their own hash seeds. If any step of the accounting iterated a set
or a hash-ordered dict where the order changes the result, the child's structures would drift from main's on the same
bytes, which is what the shadow's parity digest guards. Inventories apart between the two sides with the marks equal
would be the shape of an order-dependent application, so the accounting is run here twice under different seeds and
compared, on ordinary rounds and on many small prints on both sides of one maker's quotes on every book.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

_SCRIPT = r'''
import json, sys
sys.path.insert(0, %(tests)r)
sys.path.insert(0, %(root)r)
import test_scoring_shadow as tss
import test_shadow_snapshot_completeness as tsc
import test_a_resume_to_a_checkpoint_reloads_the_scoring_snapshot as trs
from taos.im.validator.scoring_shadow import _STRUCT_NAMES
from taos.im.validator.trade import update_trade_volumes
import tempfile, pathlib
tmp = pathlib.Path(tempfile.mkdtemp(prefix="seed_"))
m = trs._main(tmp)
import os as _os
if _os.environ.get("SEED_TEST_MODE") == "flood":
    # one taker's many small prints on both sides of one maker's quotes on every book
    books = int(getattr(tss, "_BOOKS", 8))
    rounds = []
    for k in range(1, 7):
        fills = []
        for n in range(300):
            b = n %% books
            side = n %% 2
            price = 100.0 + (b %% 7) * 0.25 + (0.05 if side else -0.05)
            fills.append((1, 2, b, 0.01 + (n %% 3) * 0.005, price, side))
        rounds.append(tsc._fill_state(k * tss._S, fills))
else:
    rounds = tsc._debeta_rounds(1, 12)
for st in rounds:
    st.logDir = m.simulation.logDir
    update_trade_volumes(m, st)
out = {name: tsc._plain(getattr(m, name, {})) for name in _STRUCT_NAMES}
import os as _os
json.dump(out, open(_os.environ["SEED_TEST_OUT"], "w"), sort_keys=True, default=str)
'''


def _run(seed, tmp_path, mode="debeta"):
    out = tmp_path / f"structs_{mode}_{seed}.json"
    env = dict(os.environ, PYTHONHASHSEED=str(seed), SEED_TEST_OUT=str(out), SEED_TEST_MODE=mode)
    r = subprocess.run([sys.executable, "-c", _SCRIPT % {"tests": str(HERE), "root": str(ROOT)}],
                       env=env, capture_output=True, text=True, timeout=600, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(out.read_text())


def test_the_structures_after_twelve_rounds_are_identical_under_two_hash_seeds(tmp_path):
    a, b = _run(1, tmp_path), _run(4242, tmp_path)
    assert set(a) == set(b)
    for name in sorted(a):
        assert a[name] == b[name], f"{name} differs between hash seeds"


def test_a_flood_of_small_prints_on_both_sides_of_a_makers_quotes_accounts_the_same_under_two_seeds(tmp_path):
    """Many small prints: one taker's 300 small prints a round against one maker, both sides, every book."""
    a, b = _run(7, tmp_path, "flood"), _run(99991, tmp_path, "flood")
    assert set(a) == set(b)
    for name in sorted(a):
        assert a[name] == b[name], f"{name} differs between hash seeds under the flood"
    assert a["debeta_inv"] or a["trade_volumes"], "the flood fixture must reach the accumulators"
