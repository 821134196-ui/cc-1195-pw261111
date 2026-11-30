"""Quota strategies and spill disks.

A *charge* is a batch resident in memory. A *spill* moves a batch to disk.
Both strategies expose the same verbs the driver uses:

    free_for(side, holders)  -> rows this side could still take *right now*
    try_admit(side, size, holders) -> Admission
    commit(side, size) / release(side, rows)
    live() / pool_free() / peak()

The important observable is ``free_for`` — **what the requester believes it may
use**. It is recorded in every block, so the report can show the headline case:

    memory_free = 900        (the machine really has 900 free rows)
    pool_free   = 0          (this plan will not lend them to this side)

Three strategies:

``FixedQuota``
    Each side gets a fixed slice of ``per_side`` rows. ``free_for`` is
    ``per_side - held[side]``: a release on the *other* side never increases
    it. A batch larger than the slice can never be resident, so skewed hot
    groups always spill.

``ReclaimablePool``
    One shared budget. ``free_for`` is ``capacity - live``. A release is
    immediately visible to both sides, and under pressure a requester may ask
    the driver to spill the other side's *idle* buffer (borrowing) instead of
    spilling its own incoming batch.

``ReclaimablePool(hostile=True)``
    Deliberately buggy variant used by one drill: released rows are credited
    back to the *releasing side's* ledger rather than the shared pool, so the
    waiter's ``free_for`` never sees them. This reproduces the classic
    "release did not wake the waiter" stranding bug. It exists only to show
    the failure and to prove the test catches it; nothing else uses it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

from .schedule import Row


class SpillError(RuntimeError):
    """A batch could not be placed on disk (simulated full temp disk)."""

    def __init__(self, message: str, *, disk: str = "", needed: int = 0,
                 side: str = "") -> None:
        super().__init__(message)
        self.disk = disk
        self.needed = needed
        self.side = side


class SpillDisk:
    """Append-only simulated disk with an optional hard capacity in rows."""

    def __init__(self, label: str, capacity: Optional[int] = None) -> None:
        self.label = label
        self.capacity = capacity
        self.stored = 0
        self.peak = 0
        self.attempts = 0
        self.failures = 0

    def has_room_for(self, n: int) -> bool:
        return self.capacity is None or self.stored + n <= self.capacity

    def write(self, rows: Sequence[Row]) -> None:
        self.attempts += 1
        n = len(rows)
        if not self.has_room_for(n):
            self.failures += 1
            raise SpillError(
                f"{self.label}: capacity {self.capacity} < stored {self.stored} + {n}",
                disk=self.label, needed=n,
            )
        self.stored += n
        self.peak = max(self.peak, self.stored)

    def read(self, n: int) -> None:
        """Remove `n` rows from the disk (read back into memory).

        Clamped at zero: this is a coarse simulation where a reclaim may have
        discarded rows the backlog still references. Write failures (the thing
        the drills exercise) remain exact.
        """
        if n < 0:
            raise ValueError(f"{self.label}: negative read {n}")
        self.stored = max(0, self.stored - n)

    def reclaim(self) -> int:
        """Free the whole disk (models compacting spilled files)."""
        freed = self.stored
        self.stored = 0
        return freed


@dataclass
class Admission:
    ok: bool
    refused_by: str = ""                 # fixed_slice | pool_capacity
    limit: int = 0                       # the numeric limit that refused
    # Why a refusal happened. These are fundamentally different:
    #   batch_exceeds_limit: no plan ever makes this batch resident -> spill it;
    #   no_room:             the batch fits the limit but the budget is busy
    #                        now -> a wait-for-release engine may wait, and a
    #                        reclaimable plan instead borrows/reclaims.
    reason: str = ""
    force_spill: Dict[str, int] = field(default_factory=dict)  # side -> rows


class QuotaStrategy:
    """Interface implemented by every quota plan."""

    name = "base"

    def free_for(self, side: str, holders: Dict[str, int]) -> int:
        raise NotImplementedError

    def try_admit(self, side: str, size: int, holders: Dict[str, int]) -> Admission:
        raise NotImplementedError

    def commit(self, side: str, size: int) -> None:
        raise NotImplementedError

    def release(self, side: str, rows: int) -> None:
        raise NotImplementedError

    def live(self) -> int:
        raise NotImplementedError

    def pool_free(self) -> int:
        """Total free rows the *plan* admits to having (not per-side)."""
        raise NotImplementedError

    def peak(self) -> int:
        raise NotImplementedError

    def released_rows(self, side: str) -> int:
        raise NotImplementedError


class FixedQuota(QuotaStrategy):
    """Each side owns ``per_side`` rows; releases never transfer between sides."""

    name = "fixed"

    def __init__(self, per_side: int) -> None:
        if per_side < 1:
            raise ValueError("per_side must be >= 1")
        self.per_side = per_side
        self._held: Dict[str, int] = {"left": 0, "right": 0}
        self._released: Dict[str, int] = {"left": 0, "right": 0}
        self._peak = 0

    # What this side may use: its own slice minus its own charges. The other
    # side's release does not appear here, by design.
    def free_for(self, side: str, holders: Dict[str, int]) -> int:
        return max(0, self.per_side - holders.get(side, 0))

    def try_admit(self, side: str, size: int, holders: Dict[str, int]) -> Admission:
        if size > self.per_side:
            return Admission(False, "fixed_slice", self.per_side,
                             reason="batch_exceeds_limit")
        if holders.get(side, 0) + size > self.per_side:
            return Admission(False, "fixed_slice", self.per_side,
                             reason="no_room")
        return Admission(True)

    def commit(self, side: str, size: int) -> None:
        self._held[side] += size
        self._peak = max(self._peak, self.live())

    def release(self, side: str, rows: int) -> None:
        self._held[side] = max(0, self._held[side] - rows)
        self._released[side] += rows

    def live(self) -> int:
        return self._held["left"] + self._held["right"]

    def pool_free(self) -> int:
        # A fixed-slice plan has no pooled free space; each side sees only its
        # own slice, so the machine-wide headroom is invisible to the plan.
        return 0

    def peak(self) -> int:
        return self._peak

    def released_rows(self, side: str) -> int:
        return self._released[side]


class ReclaimablePool(QuotaStrategy):
    """One shared budget; releases are immediately borrowable by either side."""

    name = "reclaimable"

    def __init__(self, capacity: int, *, hostile: bool = False) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.hostile = hostile
        self._held: Dict[str, int] = {"left": 0, "right": 0}
        # Hostile mode: rows released by a side are reserved to that side and
        # invisible to the other. This is the stranding defect, on purpose.
        self._reserved: Dict[str, int] = {"left": 0, "right": 0}
        self._released: Dict[str, int] = {"left": 0, "right": 0}
        self._peak = 0

    def free_for(self, side: str, holders: Dict[str, int]) -> int:
        if not self.hostile:
            return max(0, self.capacity - sum(holders.values()))
        other = "right" if side == "left" else "left"
        # The waiter cannot use the other side's released rows.
        return max(0, self.capacity - sum(holders.values()) - self._reserved[other])

    def try_admit(self, side: str, size: int, holders: Dict[str, int]) -> Admission:
        if size > self.capacity:
            return Admission(False, "pool_capacity", self.capacity,
                             reason="batch_exceeds_limit")
        free = self.free_for(side, holders)
        if size <= free:
            return Admission(True)
        need = size - free
        other = "right" if side == "left" else "left"
        # Borrowing: prefer spilling the other side's idle buffer; spill our
        # own only when the requester is the sole holder. This is what makes
        # a release on *either* side productive.
        if holders.get(other, 0) > 0:
            return Admission(True, force_spill={other: min(need, holders[other])})
        if holders.get(side, 0) > 0:
            return Admission(True, force_spill={side: min(need, holders[side])})
        return Admission(False, "pool_capacity", self.capacity, reason="no_room")

    def commit(self, side: str, size: int) -> None:
        self._held[side] += size
        if self.hostile and self._reserved[side] > 0:
            used = min(size, self._reserved[side])
            self._reserved[side] -= used
        self._peak = max(self._peak, self.live())

    def release(self, side: str, rows: int) -> None:
        self._held[side] = max(0, self._held[side] - rows)
        self._released[side] += rows
        if self.hostile:
            self._reserved[side] += rows

    def live(self) -> int:
        return self._held["left"] + self._held["right"]

    def pool_free(self) -> int:
        return max(0, self.capacity - self.live())

    def peak(self) -> int:
        return self._peak

    def released_rows(self, side: str) -> int:
        return self._released[side]


__all__ = ["QuotaStrategy", "FixedQuota", "ReclaimablePool", "SpillDisk",
           "SpillError", "Admission"]
