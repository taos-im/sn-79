# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""An example agent's restart loads only the lookback window of its own event logs (the restart half).

The agent appends every order, cancellation and trade of a run to CSV logs under its output directory and, on a
restart, rebuilt its event history from the whole files before trimming to its lookback window: at 256 books over
days of quoting that read every row into event objects first, so a restart's memory grew with the whole logs.
Rows older than the window are now skipped before any event is built.
"""
import csv
from types import SimpleNamespace

import taos.im.agents as agents
from taos.im.agents import FinanceAgentBase
from taos.im.utils import duration_from_timestamp

S = 1_000_000_000
HEADER = ['timestamp', 'bookId', 'orderId', 'clientOrderId', 'side', 'price', 'currency', 'quantity', 'leverage',
          'settleFlag', 'success', 'message']


def _orders_csv(path, stamps_ns):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for n, ts in enumerate(stamps_ns):
            w.writerow([duration_from_timestamp(ts), n % 4, 1000 + n, n, n % 2, 100.0, "OrderCurrency.BASE", 1.0, 0.0,
                        "0", "True", ""])


def test_rows_older_than_the_lookback_window_are_never_built_into_events(tmp_path, monkeypatch):
    now = 10 * 3600 * S
    old = [n * S for n in range(3000)]                      # the first 50 minutes of the run, hours ago
    recent = [now - (50 - 10 * k) * 60 * S for k in range(5)]   # inside the last hour
    _orders_csv(tmp_path / "orders.csv", old + recent)
    built = []

    class _Counting(agents.LimitOrderPlacementEvent):
        def __init__(self, **kw):
            built.append(kw.get("timestamp"))
            super().__init__(**kw)

    monkeypatch.setattr(agents, "LimitOrderPlacementEvent", _Counting)
    stub = SimpleNamespace(uid=7, config=SimpleNamespace(event_lookback_minutes=60),
                           simulation_config=SimpleNamespace(publish_interval=S),
                           event_history={}, simulation_output_dir=lambda state: str(tmp_path))
    state = SimpleNamespace(timestamp=now, dendrite=SimpleNamespace(hotkey="v"), config=SimpleNamespace(publish_interval=S))
    FinanceAgentBase.load_event_history(stub, state)
    eh = stub.event_history["v"]
    assert len(eh.events) == 5 and min(e.timestamp for e in eh.events.values()) >= now - 60 * 60 * S
    assert len(built) == 5, f"{len(built)} events were built for 5 rows inside the window"
