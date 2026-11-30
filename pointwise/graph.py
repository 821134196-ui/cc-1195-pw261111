"""Physical operators: deterministic partitioning, the exchange, both sinks."""

from __future__ import annotations

import zlib
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Row = Tuple[str, int]
Partition = int


class HashPartitioner:
    """CRC32-based, so partition assignment is identical across processes."""

    def __init__(self, partitions: int) -> None:
        if partitions < 1:
            raise ValueError("partitions must be >= 1")
        self.partitions = partitions

    def assign(self, key: str) -> Partition:
        return zlib.crc32(key.encode("utf-8")) % self.partitions


class Operator:
    """Named row source for one producer feeding the exchange."""

    def __init__(self, name: str, rows: Iterable[Row], partitioner: HashPartitioner) -> None:
        self.name = name
        self.rows: List[Row] = list(rows)
        self.partitioner = partitioner

    def partitions(self) -> int:
        return self.partitioner.partitions


class Exchange:
    """The shared node both producers push into; owns the memory ledger.

    `held` is the source of truth for what each side currently charges. Push
    and take move rows between the drivers' buffers and the ledger; the ledger
    total is what quota strategies reason about.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.held: Dict[str, int] = {"left": 0, "right": 0}
        self._rows: Dict[str, List[Row]] = {"left": [], "right": []}
        self.peak = 0
        self.folds = 0

    @property
    def total(self) -> int:
        return self.held["left"] + self.held["right"]

    def add(self, side: str, rows: Sequence[Row]) -> None:
        self.held[side] += len(rows)
        self._rows[side].extend(rows)
        self.peak = max(self.peak, self.total)

    def take(self, side: str, rows: Optional[int] = None) -> List[Row]:
        """Pop buffered rows (all, or a prefix) from one side, updating the ledger."""
        n = self.held[side] if rows is None else rows
        if n > self.held[side] or n < 0:
            raise ValueError(f"take {n} from {side} holding {self.held[side]}")
        out = self._rows[side][:n]
        self._rows[side] = self._rows[side][n:]
        self.held[side] -= n
        return out

    def drain(self, side: Optional[str] = None) -> Dict[str, List[Row]]:
        """Pop buffered rows for one side or all sides (fold bookkeeping only)."""
        self.folds += 1
        sides = [side] if side is not None else ["left", "right"]
        out = {s: self.take(s) for s in sides}
        return out


class Sink:
    """Grouped output operator interface."""

    query = "sink"

    def consume(self, side: str, rows: Sequence[Row]) -> None:  # pragma: no cover
        raise NotImplementedError

    def finish(self) -> Dict[str, int]:  # pragma: no cover
        raise NotImplementedError


class AggregateSink(Sink):
    """Grouped aggregation: sum per key across both sides."""

    query = "aggregate"

    def __init__(self) -> None:
        self.per_side: Dict[str, Dict[str, int]] = {"left": {}, "right": {}}
        self.rows_folded = 0
        self.done = False

    def consume(self, side: str, rows: Sequence[Row]) -> None:
        table = self.per_side[side]
        for key, value in rows:
            table[key] = table.get(key, 0) + value
        self.rows_folded += len(rows)

    def finish(self) -> Dict[str, int]:
        self.done = True
        out: Dict[str, int] = {}
        for side in ("left", "right"):
            for key, value in self.per_side[side].items():
                out[key] = out.get(key, 0) + value
        return out


class JoinSink(Sink):
    """Grouped join: count rows per key on each side, emit pairs per key."""

    query = "join"

    def __init__(self) -> None:
        self.per_side: Dict[str, Dict[str, List[int]]] = {"left": {}, "right": {}}
        self.rows_folded = 0
        self.done = False

    def consume(self, side: str, rows: Sequence[Row]) -> None:
        table = self.per_side[side]
        for key, _value in rows:
            entry = table.get(key)
            if entry is None:
                table[key] = [1, 0]
            else:
                entry[0] += 1
        self.rows_folded += len(rows)

    def finish(self) -> Dict[str, int]:
        self.done = True
        left = self.per_side["left"]
        right = self.per_side["right"]
        out: Dict[str, int] = {}
        for key in set(left) & set(right):
            out[key] = left[key][0] * right[key][0]
        return out


def make_sink(query: str) -> Sink:
    if query == "aggregate":
        return AggregateSink()
    if query == "join":
        return JoinSink()
    raise ValueError(f"unknown query {query!r}")


def reference_aggregate(rows: Sequence[Row]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for key, value in rows:
        out[key] = out.get(key, 0) + value
    return out


def reference_join(left: Sequence[Row], right: Sequence[Row]) -> Dict[str, int]:
    left_count: Dict[str, int] = {}
    right_count: Dict[str, int] = {}
    for key, _ in left:
        left_count[key] = left_count.get(key, 0) + 1
    for key, _ in right:
        right_count[key] = right_count.get(key, 0) + 1
    return {k: left_count[k] * right_count[k] for k in set(left_count) & set(right_count)}


__all__ = ["Operator", "Exchange", "Sink", "AggregateSink", "JoinSink", "make_sink",
           "reference_aggregate", "reference_join", "HashPartitioner"]
