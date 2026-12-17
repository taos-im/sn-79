"""Each round logs the gradient server's resident memory beside the sizes of the stores that grow with the run's data.

A server whose memory keeps growing can then be read against its source from its log alone: the rows waiting for a
page, the reorder buffer, the book engines, the pages written and the per-round maps.

Run: pytest GenTRX/tests/test_the_round_logs_the_servers_memory.py -v
"""

import logging


def _make_aggregator(tmp_path):
    from GenTRX.src.gradient_server import GradientAggregator

    return GradientAggregator(
        checkpoint_path=str(tmp_path / "ckpt.pt"),
        val_data_path=str(tmp_path / "val"),
        output_path=str(tmp_path / "out.pt"),
        books_per_miner=1,
        interval=60,
        window_ns=50,
        warmup_rounds=0,
        rollback=False,
    )


def _tick(ts):
    events = [{"y": "o", "s": k % 2, "p": 300.0 + 0.01 * (k % 5), "t": ts + k, "i": 1000 + k, "q": 1.0}
              for k in range(20)]
    book = {"bids": [[299.9, 5.0]], "asks": [[300.1, 5.0]], "events": events}
    cfg = {"simulation_id": "SIM_A", "priceDecimals": 2, "volumeDecimals": 4}
    return {"ts": ts, "books": {"0": book, "1": dict(book)}, "config": cfg, "sim_id": "SIM_A"}


def test_the_summary_reads_the_process_and_its_intake_stores(tmp_path):
    agg = _make_aggregator(tmp_path)
    for n in range(3):
        agg._process_tick(_tick(1_000_000_000 * (n + 1)))

    summary = agg._memory_summary()

    assert summary["rss_gb"] > 0
    assert summary["pending_rows"] == sum(len(rows) for rows in agg._pending_rows.values())
    assert summary["pending_rows"] > 0, "the ticks left no rows waiting for a page"
    assert summary["reorder_buf"] == len(agg._reorder_buf)
    assert summary["engines"] == len(agg._engines)
    assert summary["pages"] == sum(len(p) for p in agg._written_parquets.values())
    assert summary["val_rounds"] == len(agg._round_val_books)


def test_every_round_logs_it_even_with_nothing_to_aggregate(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="GenTRX.src.gradient_server")
    agg = _make_aggregator(tmp_path)
    agg._process_tick(_tick(1_000_000_000))

    agg._aggregate_round()

    lines = [r.getMessage() for r in caplog.records if " memory rss_gb=" in r.getMessage()]
    assert len(lines) == 1, "the round did not log the server's memory"
    for key in ("rss_gb=", "pending_rows=", "reorder_buf=", "engines=", "pages="):
        assert key in lines[0]
