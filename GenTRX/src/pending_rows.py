"""A book's rows waiting for their page, held one typed column per field.

A row is the order-stream record _process_tick builds for each event. Held as a dict it costs about 3 KB, so a server
holding up to a page of rows for each of hundreds of books ran to tens of GB. As typed columns a row costs 8 bytes a
field, about 230 bytes. The buffer still reads as a list of row dicts where code or tests read it so, and the page it
gives is sorted by time, stably, as the flush always wrote it.

One thread appends while another may take a page: a row counts only once its last field is appended, so a page taken
mid-append never holds part of a row.
"""

from array import array
from typing import Iterable, Iterator

from GenTRX.src.util.schema import LOB_DEPTH

_INT_FIELDS = (
    "timestamp",
    "order_type",
    "rel_price",
    "volume_int",
    "interval_ns",
    "mid_price",
    "time_of_day_s",
    "mid_price_delta",
)

FIELDS: tuple[str, ...] = (
    "timestamp",
    "order_type",
    "rel_price",
    "volume_int",
    "volume_dec",
    "interval_ns",
    "mid_price",
    "time_of_day_s",
    "mid_price_delta",
) + tuple(f"lob_{side}_vol_{i + 1}" for i in range(LOB_DEPTH) for side in ("ask", "bid"))

_CODES = {f: ("q" if f in _INT_FIELDS else "d") for f in FIELDS}


class PendingRows:
    __slots__ = ("_cols",)

    def __init__(self, rows: Iterable[dict] = ()):
        self._cols = {f: array(code) for f, code in _CODES.items()}
        for row in rows:
            self.append(row)

    def append(self, row: dict) -> None:
        # Every field is read before any is appended, so a row missing one leaves no column longer than the others.
        values = [int(row[f]) if code == "q" else float(row[f]) for f, code in _CODES.items()]
        for col, value in zip(self._cols.values(), values):
            col.append(value)

    def __len__(self) -> int:
        return len(self._cols[FIELDS[-1]])

    def __bool__(self) -> bool:
        return len(self) > 0

    def _row(self, i: int) -> dict:
        return {f: col[i] for f, col in self._cols.items()}

    def __getitem__(self, i):
        n = len(self)
        if isinstance(i, slice):
            return [self._row(j) for j in range(*i.indices(n))]
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError("pending row index out of range")
        return self._row(i)

    def __iter__(self) -> Iterator[dict]:
        return (self._row(i) for i in range(len(self)))

    def __eq__(self, other):
        if isinstance(other, (PendingRows, list)):
            return list(self) == list(other)
        return NotImplemented

    __hash__ = None

    def __delitem__(self, key) -> None:
        if not isinstance(key, slice) or key.start not in (None, 0) or key.step not in (None, 1):
            raise TypeError("only the leading rows of a pending buffer are removed")
        stop = len(self) if key.stop is None else min(key.stop, len(self))
        for col in self._cols.values():
            del col[:stop]

    def first_timestamp(self) -> int:
        return self._cols["timestamp"][0]

    def page(self, n: int) -> dict:
        """The first n rows as numpy columns, sorted by timestamp (stable)."""
        import numpy as np

        cols = {
            f: np.frombuffer(col[:n], dtype=np.int64 if col.typecode == "q" else np.float64)
            for f, col in self._cols.items()
        }
        order = np.argsort(cols["timestamp"], kind="stable")
        return {f: c[order] for f, c in cols.items()}

    def to_payload(self) -> dict:
        n = len(self)
        return {"n": n, "cols": {f: col[:n].tobytes() for f, col in self._cols.items()}}

    @classmethod
    def from_payload(cls, payload) -> "PendingRows":
        """The buffer a staging file holds: its columns, or the row dicts a staging file written before them holds."""
        if isinstance(payload, list):
            return cls(payload)
        buf = cls()
        n = int(payload["n"])
        for f, col in buf._cols.items():
            col.frombytes(payload["cols"][f])
            if len(col) != n:
                raise ValueError(f"staged column {f} holds {len(col)} rows, not {n}")
        return buf
