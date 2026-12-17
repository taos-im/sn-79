"""A book's rows waiting for their page are held as typed columns, not as one dict per row.

As dicts a buffered row cost about 3 KB, so a server holding up to a page of rows for each of hundreds of books ran to
tens of GB, and saving the whole buffer to its staging file every loop made each save as large. Held as columns a row
costs a few hundred bytes; the page written from them is the page the rows make, sorted by time; the staging file
round-trips them, an older staging file of row dicts still restores, and the staging save runs at most once an
interval.

Run: pytest GenTRX/tests/test_the_pending_rows_are_held_compactly.py -v
"""

import io
import tracemalloc
from unittest.mock import MagicMock

import msgpack
import pytest

from GenTRX.src.util.schema import LOB_DEPTH


def _row(ts: int, k: int = 0) -> dict:
    r = {
        "timestamp": ts,
        "order_type": k % 5,
        "rel_price": k - 50,
        "volume_int": k % 7,
        "volume_dec": 0.25,
        "interval_ns": 1000 + k,
        "mid_price": 30_000 + k,
        "time_of_day_s": k % 86_400,
        "mid_price_delta": -k,
    }
    for i in range(LOB_DEPTH):
        r[f"lob_ask_vol_{i + 1}"] = 1.5 * i + k
        r[f"lob_bid_vol_{i + 1}"] = 2.5 * i + k
    return r


@pytest.fixture
def aggregator(tmp_path):
    from GenTRX.src.gradient_server import GradientAggregator

    agg = GradientAggregator(
        checkpoint_path=str(tmp_path / "ckpt.pt"),
        val_data_path=str(tmp_path / "val"),
        output_path=str(tmp_path / "out.pt"),
    )
    agg.validator_store = MagicMock()
    agg.validator_store.put_data.return_value = None
    agg._s3_cache_dir = tmp_path / "s3_cache"
    return agg


def test_a_buffered_row_costs_a_tenth_of_a_dict():
    from GenTRX.src.pending_rows import PendingRows

    rows = [_row(1_700_000_000_000_000_000 + k, k) for k in range(20_000)]
    tracemalloc.start()
    buf = PendingRows()
    for r in rows:
        buf.append(r)
    held, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(buf) == len(rows)
    assert held / len(rows) < 400, f"{held / len(rows):.0f} bytes a row"


def test_the_page_written_from_the_buffer_is_the_page_the_rows_make(aggregator):
    import pyarrow.parquet as pq

    from GenTRX.src.pending_rows import PendingRows
    from GenTRX.src.util.schema import order_stream_schema

    rows = [_row(ts, k) for k, ts in enumerate((300, 100, 400, 200))]
    aggregator._pending_rows[0] = PendingRows(rows)

    aggregator._flush_book_parquet(0)

    data = aggregator.validator_store.put_data.call_args.kwargs["data"]
    table = pq.read_table(io.BytesIO(data))
    assert table.schema.equals(order_stream_schema(), check_metadata=False)
    expected = sorted(rows, key=lambda r: r["timestamp"])
    got = table.to_pylist()
    assert [r["timestamp"].value for r in got] == [r["timestamp"] for r in expected]
    for want, have in zip(expected, got):
        for field, value in want.items():
            if field == "timestamp":
                continue
            assert have[field] == pytest.approx(value), field
    assert not aggregator._pending_rows[0], "the written rows were not taken off the buffer"


def test_a_buffer_set_as_a_list_of_rows_is_flushed_the_same_way(aggregator):
    aggregator._pending_rows[0] = [_row(200, 1), _row(100, 2)]

    aggregator._flush_book_parquet(0)

    assert aggregator.validator_store.put_data.called
    assert aggregator._pending_rows[0] == []


def test_the_staging_file_round_trips_the_buffer(aggregator, tmp_path):
    from GenTRX.src.gradient_server import GradientAggregator
    from GenTRX.src.pending_rows import PendingRows

    rows = [_row(100 + k, k) for k in range(50)]
    aggregator._sim_id = "SIM_A"
    aggregator._pending_rows[3] = PendingRows(rows)
    aggregator._pending_interval_start[3] = 100
    aggregator._save_pending_rows()

    again = GradientAggregator(
        checkpoint_path=str(tmp_path / "ckpt.pt"),
        val_data_path=str(tmp_path / "val"),
        output_path=str(tmp_path / "out.pt"),
    )
    again._restore_pending_rows()

    assert isinstance(again._pending_rows[3], PendingRows)
    assert again._pending_rows[3] == rows


def test_a_staging_file_of_row_dicts_still_restores(aggregator):
    from GenTRX.src.pending_rows import PendingRows

    rows = [_row(100 + k, k) for k in range(5)]
    aggregator._pending_staging_path.parent.mkdir(parents=True, exist_ok=True)
    aggregator._pending_staging_path.write_bytes(
        msgpack.packb(
            {"pending_rows": {"7": rows}, "interval_start": {"7": 100}, "last_ts": {"7": 104}, "max_ts": 104,
             "sim_id": "SIM_A"},
            use_bin_type=True,
        )
    )

    aggregator._restore_pending_rows()

    assert isinstance(aggregator._pending_rows[7], PendingRows)
    assert aggregator._pending_rows[7] == rows


def test_the_staging_save_runs_at_most_once_an_interval(aggregator):
    aggregator._pending_save_interval_s = 30.0
    aggregator._last_pending_save_ts = 1000.0

    assert not aggregator._pending_save_due(1010.0)
    assert aggregator._pending_save_due(1030.0)
