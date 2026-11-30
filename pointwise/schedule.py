"""Streams, per-run statistics, block records, and the outcome container.

The engine is deterministic: no clocks, no threads, no asyncio in the core. A
run takes two sorted row sequences, cuts them into whole-key-group batches, and
moves them through one quota plan. Because the schedule is explicit, the exact
blocking path is reproducible from the report.

A **block** is a side that cannot admit its pending batch *this round*. The
driver then tries the other side. If neither side can advance and no memory
can be released, the run stops deadlocked with the recorded path instead of
hanging.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

Row = Tuple[str, int]

STATUS_COMPLETED = "completed"
STATUS_CANCELLED = "cancelled"
STATUS_ABORTED = "aborted"
STATUS_DEADLOCKED = "deadlocked"


class GroupedStream:
    """Sorted rows consumed as whole-key-group batches of at least `min_rows`.

    A hot key with hundreds of rows becomes one oversized batch, which is what
    breaks a static per-side memory slice. The stream records every fetched row
    so the driver can rebuild the reference aggregate exactly.
    """

    def __init__(self, label: str, rows: Sequence[Row], min_rows: int = 32) -> None:
        if min_rows < 1:
            raise ValueError("min_rows must be >= 1")
        self.label = label
        self.rows: List[Row] = list(rows)
        self.min_rows = min_rows
        self.offset = 0
        self.produced: List[Row] = []

    def next_batch(self) -> Optional[List[Row]]:
        if self.offset >= len(self.rows):
            return None
        start = self.offset
        key: Optional[str] = None
        while self.offset < len(self.rows):
            next_key = self.rows[self.offset][0]
            if key is not None and next_key != key and self.offset - start >= self.min_rows:
                break
            key = next_key
            self.offset += 1
        batch = list(self.rows[start:self.offset])
        self.produced.extend(batch)
        return batch

    def remaining(self) -> int:
        return len(self.rows) - self.offset

    def skip_rest(self) -> int:
        skipped = self.remaining()
        self.offset = len(self.rows)
        return skipped

    def __len__(self) -> int:
        return len(self.rows)


@dataclass
class Block:
    """One contiguous stall episode for a side, with the full decision context."""

    side: str
    reason: str                # batch_exceeds_limit | slice_full | pool_full | disk_full
    refused_by: str            # fixed_slice | pool_capacity | disk_capacity
    wanted: int                # rows in the batch that could not be admitted
    limit: int                 # the numeric limit that refused
    memory_free: int           # capacity - live rows at refusal (physical headroom)
    pool_free: int             # free rows as the quota strategy sees them
    other_live: int            # rows the other side held at refusal
    other_released: int        # rows the other side had released before refusal
    round_started: int
    waited_rounds: int = 0
    resolved_by: str = ""      # granted | granted_after_wait | self_spill |
                               # spill_reclaimed | folded_other | DEADLOCK | aborted
    final_memory_free: Optional[int] = None
    final_pool_free: Optional[int] = None
    final_other_released: Optional[int] = None

    def as_dict(self) -> dict:
        return dict(vars(self))


@dataclass
class SideStats:
    side: str
    produced: int = 0
    admitted: int = 0
    spilled: int = 0
    read_back: int = 0
    borrowed: int = 0       # rows of this side spilled *on behalf of* the other
    folded: int = 0
    dropped: int = 0
    blocked: int = 0
    batches: int = 0
    releases: int = 0
    released_rows: int = 0
    spill_attempts: int = 0
    spill_failures: int = 0
    peak_held: int = 0
    wait_rounds: int = 0
    cancelled: bool = False
    finished: bool = False

    def as_dict(self) -> dict:
        return dict(vars(self))


@dataclass
class Outcome:
    plan: str
    query: str
    result: Dict[str, int]
    expected: Dict[str, int]
    status: str
    sides: Dict[str, SideStats]
    blocks: List[Block]
    peak_live: int
    peak_capacity: int
    peak_disk: Dict[str, int]
    peak_batch: int
    total_rows: int
    rounds: int
    spill_failures: List[str] = field(default_factory=list)
    recovery: Optional[str] = None
    dropped: Dict[str, List[Row]] = field(default_factory=dict)
    unfinished: Dict[str, List[Row]] = field(default_factory=dict)
    backlog_after: Dict[str, int] = field(default_factory=lambda: {"left": 0, "right": 0})

    @property
    def completed(self) -> bool:
        return self.status == STATUS_COMPLETED

    @property
    def deadlocked(self) -> bool:
        return self.status == STATUS_DEADLOCKED

    @property
    def validation_ok(self) -> bool:
        return self.result == self.expected

    def digest(self) -> str:
        h = hashlib.sha256()
        for key, value in sorted(self.result.items()):
            h.update(f"{key}\x00{value}\x00".encode())
        return h.hexdigest()[:16]

    def accounted(self) -> Dict[str, int]:
        """Fetched rows must land in exactly one bucket (completed runs)."""
        return {
            side: st.admitted + st.spilled + st.dropped
            for side, st in self.sides.items()
        }

    def to_dict(self) -> dict:
        return {
            "plan": self.plan,
            "query": self.query,
            "status": self.status,
            "digest": self.digest(),
            "validation_ok": self.validation_ok,
            "rounds": self.rounds,
            "total_rows": self.total_rows,
            "peak_live": self.peak_live,
            "peak_capacity": self.peak_capacity,
            "peak_disk": dict(self.peak_disk),
            "peak_batch": self.peak_batch,
            "recovery": self.recovery,
            "sides": {side: st.as_dict() for side, st in self.sides.items()},
            "accounted": self.accounted(),
            "blocks": [b.as_dict() for b in self.blocks],
            "spill_failures": list(self.spill_failures),
            "dropped_rows": {side: len(rows) for side, rows in self.dropped.items()},
            "unfinished_rows": {side: len(rows) for side, rows in self.unfinished.items()},
        }


class Cycle:
    """Per-run bookkeeping: pending batches, drops, blocks, completion flags."""

    SIDES = ("left", "right")

    def __init__(self, streams: Dict[str, GroupedStream]) -> None:
        if set(streams) != set(self.SIDES):
            raise ValueError("cycle needs exactly the 'left' and 'right' streams")
        self.streams = streams
        self.pending: Dict[str, Optional[List[Row]]] = {s: None for s in self.SIDES}
        self.stats = {s: SideStats(s) for s in self.SIDES}
        self.blocks: List[Block] = []
        self.active: Dict[str, Optional[Block]] = {s: None for s in self.SIDES}
        self.finished: Dict[str, bool] = {s: False for s in self.SIDES}
        self.cancelled: Dict[str, bool] = {s: False for s in self.SIDES}
        self.dropped: Dict[str, List[Row]] = {s: [] for s in self.SIDES}
        self.unfinished: Dict[str, List[Row]] = {s: [] for s in self.SIDES}
        self.round = 0

    # -- readiness --------------------------------------------------------

    def ready(self, side: str) -> bool:
        return (not self.finished[side] and not self.cancelled[side]
                and (self.pending[side] is not None
                     or self.streams[side].remaining() > 0))

    def fetch(self, side: str) -> Optional[List[Row]]:
        if self.pending[side] is not None:
            return self.pending[side]
        batch = self.streams[side].next_batch()
        if batch is not None:
            self.pending[side] = batch
            self.stats[side].produced += len(batch)
            self.stats[side].batches += 1
        return batch

    def clear_pending(self, side: str) -> Optional[List[Row]]:
        batch = self.pending[side]
        self.pending[side] = None
        return batch

    def done(self) -> bool:
        return all(self.finished[s] or self.cancelled[s] for s in self.SIDES)

    def cancel(self, side: str) -> bool:
        """Cancel a side's *unfinished* work. Returns True if anything was cancelled."""
        if self.cancelled[side] or self.finished[side]:
            return False
        pending = self.clear_pending(side)
        dropped = 0
        if pending:
            self.dropped[side].extend(pending)
            dropped += len(pending)
        self.streams[side].skip_rest()
        self.stats[side].dropped += dropped
        self.cancelled[side] = True
        self.stats[side].cancelled = True
        return True

    # -- blocks -----------------------------------------------------------

    def open_block(self, side: str, *, reason: str, refused_by: str, wanted: int,
                   limit: int, memory_free: int, pool_free: int, other_live: int,
                   other_released: int) -> Block:
        block = self.active[side]
        if (block is not None and block.reason == reason
                and block.refused_by == refused_by and block.wanted == wanted):
            return block
        block = Block(side=side, reason=reason, refused_by=refused_by, wanted=wanted,
                      limit=limit, memory_free=memory_free, pool_free=pool_free,
                      other_live=other_live, other_released=other_released,
                      round_started=self.round)
        self.blocks.append(block)
        self.active[side] = block
        return block

    def close_block(self, side: str, how: str, final_memory_free: int,
                    final_pool_free: int, final_other_released: int) -> None:
        block = self.active[side]
        if block is not None and not block.resolved_by:
            block.resolved_by = how
            block.waited_rounds = self.round - block.round_started
            block.final_memory_free = final_memory_free
            block.final_pool_free = final_pool_free
            block.final_other_released = final_other_released
        self.active[side] = None

    def fail_open_blocks(self, how: str, final_memory_free: int,
                         final_pool_free: int, final_other_released: int) -> None:
        for side in self.SIDES:
            if self.active[side] is not None:
                self.close_block(side, how, final_memory_free,
                                 final_pool_free, final_other_released)


__all__ = [
    "Row", "GroupedStream", "Block", "SideStats", "Outcome", "Cycle",
    "STATUS_COMPLETED", "STATUS_CANCELLED", "STATUS_ABORTED", "STATUS_DEADLOCKED",
]
