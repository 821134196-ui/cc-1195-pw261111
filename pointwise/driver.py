"""The driver: pump two producers through one quota plan, record every path.

One round visits both sides in order. For each ready side:

1. **Read back** a quota-sized chunk from this side's disk backlog, if any.
   Chunking matters: a 600-row hot group spilled under a 128-row slice comes
   back in 128-row pieces that the slice *can* admit, so spill always converges.
2. **Fetch** the next whole-key-group batch from the stream.
3. **Admit** it via the quota strategy:
   * admitted -> charge memory; the pull policy folds (and releases) after
     ``memory_hold`` rounds;
   * refused as too large -> spill the whole batch to this side's disk;
   * refused for room held by someone's buffer -> the strategy returns a
     ``force_spill`` plan; the driver spills those *idle* rows (borrowing) and
     retries. The fixed plan never returns one;
   * refused with nothing spilling-capable -> *blocked*; keep the pending
     batch and record the block with the exact refusal context.
4. If a round changes nothing: cancellation drill, else deadlock with path.

Accounting
----------
Every fetched row lands in exactly one bucket per side::

    produced == admitted + spilled + dropped + unfinished

and, for a side, ``spilled`` is the count written to disk; rows reach the sink
through ``delivered`` (appended exactly where ``sink.consume`` happens). A
completed run must satisfy ``delivered`` == ``produced`` (multiset), and no disk
backlog or unfinished batch may remain. The reference output is computed from
``delivered`` rows only, so an aborted/deadlocked/cancelled run can still be
validated on the portion it actually emitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .graph import Exchange, make_sink, reference_aggregate, reference_join
from .quota import (
    FixedQuota,
    QuotaStrategy,
    ReclaimablePool,
    SpillDisk,
    SpillError,
)
from .schedule import (
    Cycle,
    GroupedStream,
    Outcome,
    Row,
    STATUS_ABORTED,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_DEADLOCKED,
)


@dataclass
class DriverConfig:
    min_batch_rows: int = 32           # whole-key-group batch floor
    memory_hold: int = 1               # rounds a charge may sit before a fold
    on_spill_full: str = "abort"       # abort | reclaim | buffer
    cancel_after_rounds: Optional[int] = None
    cancel_side: Optional[str] = None  # default: side with more pending rows
    deadlock_limit: int = 200          # no-progress rounds before giving up
    # Refusal behaviour. Default spills immediately (the pragmatic engine).
    # `wait_for_release` models an engine whose in-flight batch *must* stay in
    # memory: it waits for another side's release and only spills once no
    # release can come. This is what makes the stranding defect observable.
    wait_for_release: bool = False


class Plan:
    """A quota strategy with its spill disks and a label for reports."""

    def __init__(self, label: str, strategy: QuotaStrategy,
                 disks: Dict[str, SpillDisk], capacity: int) -> None:
        self.label = label
        self.strategy = strategy
        self.disks = disks
        self.capacity = capacity

    def max_chunk(self, side: str) -> int:
        """Largest single read-back chunk a side can admit in one go."""
        if isinstance(self.strategy, FixedQuota):
            return self.strategy.per_side
        return self.capacity


def fixed_plan(per_side: int, *,
               disk_capacity: Optional[int] = None,
               disk_capacity_by_side: Optional[Dict[str, int]] = None) -> Plan:
    by_side = disk_capacity_by_side or {}
    disks = {side: SpillDisk(f"fixed-{side}", by_side.get(side, disk_capacity))
             for side in ("left", "right")}
    return Plan("fixed", FixedQuota(per_side), disks, capacity=2 * per_side)


def reclaimable_plan(capacity: int, *,
                     disk_capacity: Optional[int] = None,
                     disk_capacity_by_side: Optional[Dict[str, int]] = None,
                     hostile: bool = False) -> Plan:
    by_side = disk_capacity_by_side or {}
    disks = {side: SpillDisk(f"reclaim-{side}", by_side.get(side, disk_capacity))
             for side in ("left", "right")}
    label = "reclaimable-hostile" if hostile else "reclaimable"
    return Plan(label, ReclaimablePool(capacity, hostile=hostile), disks,
                capacity=capacity)


class Driver:
    """Runs one plan over two grouped streams and returns a full Outcome."""

    def __init__(self, config: Optional[DriverConfig] = None) -> None:
        self.config = config or DriverConfig()

    # ------------------------------------------------------------------
    def run(self, plan: Plan, left_rows: Sequence[Row], right_rows: Sequence[Row],
            query: str = "aggregate") -> Outcome:
        cfg = self.config
        streams = {
            "left": GroupedStream("left", left_rows, cfg.min_batch_rows),
            "right": GroupedStream("right", right_rows, cfg.min_batch_rows),
        }
        cycle = Cycle(streams)
        exchange = Exchange(plan.capacity)
        sink = make_sink(query)
        strat = plan.strategy

        failures: List[str] = []
        recovery: Optional[str] = None
        abort_reason: Optional[str] = None
        peak_batch = 0
        backlog: Dict[str, List[Row]] = {"left": [], "right": []}
        delivered: Dict[str, List[Row]] = {"left": [], "right": []}
        hold_age: Dict[str, int] = {"left": 0, "right": 0}
        no_progress_rounds = 0

        def other(side: str) -> str:
            return "right" if side == "left" else "left"

        def memory_free() -> int:
            return plan.capacity - exchange.total

        def deliver(side: str, rows: Sequence[Row]) -> None:
            sink.consume(side, rows)
            delivered[side].extend(rows)

        def shortfall(side: str) -> List[Row]:
            """Rows fetched but neither delivered nor spilled: pending + backlog.

            Used to build the reference for a run that ends early, so validation
            checks *exactly* the rows the run was responsible for delivering.
            """
            pending = cycle.pending[side]
            if pending is not None:
                return list(pending) + list(backlog[side])
            return list(backlog[side])

        def fold(side: str, why: str) -> bool:
            rows = exchange.held[side]
            if rows <= 0:
                return False
            buf = exchange.take(side)
            deliver(side, buf)
            strat.release(side, rows)
            st = cycle.stats[side]
            st.folded += rows
            st.releases += 1
            st.released_rows += rows
            cycle.close_block(side, why, memory_free(), strat.pool_free(),
                              strat.released_rows(other(side)))
            return True

        def spill(side: str, rows: Sequence[Row]) -> str:
            """Write to disk and queue the backlog. Returns 'ok'|'buffer'|'failed'."""
            nonlocal recovery
            disk = plan.disks[side]
            st = cycle.stats[side]
            st.spill_attempts += 1
            try:
                disk.write(rows)
            except SpillError as exc:
                st.spill_failures += 1
                failures.append(str(exc))
                if cfg.on_spill_full == "reclaim":
                    freed = disk.reclaim()
                    recovery = f"reclaimed {freed} rows on {disk.label}, retried"
                    try:
                        disk.write(rows)
                    except SpillError:
                        return "failed"
                elif cfg.on_spill_full == "buffer":
                    recovery = f"{disk.label}: disk full, rows re-buffered in memory"
                    return "buffer"
                else:
                    return "failed"
            st.spilled += len(rows)
            backlog[side].extend(rows)
            return "ok"

        def read_back_chunk(side: str) -> bool:
            """Read one quota-sized chunk back from disk and fold it to the sink.

            The chunk is charged to the quota momentarily (so peak_live honestly
            includes the read-back working set) and released as soon as it
            reaches the sink. This models `read spilled partition -> operator`,
            and guarantees disk space falls with each chunk so a spill of any
            size eventually drains.
            """
            remaining = backlog[side]
            if not remaining:
                return False
            want = min(len(remaining), plan.max_chunk(side))
            adm = strat.try_admit(side, want, exchange.held)
            if not adm.ok:
                return False
            if adm.force_spill:
                if not run_forced(adm.force_spill):
                    return False
                adm = strat.try_admit(side, want, exchange.held)
                if not adm.ok:
                    return False
            chunk = remaining[:want]
            del remaining[:want]
            # Charge the chunk, then deliver it directly and release — do NOT
            # round-trip through the exchange buffer, which may already hold a
            # different in-flight batch. peak_live still reflects the transient
            # charge because commit() bumps the peak.
            strat.commit(side, len(chunk))
            plan.disks[side].read(len(chunk))
            cycle.stats[side].read_back += len(chunk)
            deliver(side, chunk)
            strat.release(side, len(chunk))
            st = cycle.stats[side]
            st.folded += len(chunk)
            st.releases += 1
            st.released_rows += len(chunk)
            return True

        def run_forced(force: Dict[str, int]) -> bool:
            """Spill *idle charged* rows (preferring the other side) to free room.

            These rows were already admitted; moving them to the victim's
            backlog converts ``admitted`` -> ``spilled`` (the row's disposition
            becomes "on disk"), so the accounting identity stays a partition:
            ``produced == admitted + spilled + dropped + unfinished``. The
            ``borrowed`` counter records the subset of spills caused by another
            side's request rather than by this side's own oversized batch.
            """
            nonlocal recovery
            for victim, want in force.items():
                rows = min(want, exchange.held[victim])
                if rows <= 0:
                    continue
                chunk = exchange.take(victim, rows)
                disk = plan.disks[victim]
                try:
                    disk.write(chunk)
                except SpillError as exc:
                    failures.append(str(exc))
                    exchange.add(victim, chunk)   # put it back; disk refused
                    cycle.stats[victim].spill_failures += 1
                    return False
                strat.release(victim, len(chunk))
                st = cycle.stats[victim]
                st.releases += 1
                st.released_rows += len(chunk)
                st.admitted -= len(chunk)
                st.spilled += len(chunk)
                backlog[victim].extend(chunk)
                st.borrowed += len(chunk)
                cycle.close_block(victim, "spilled_for_other", memory_free(),
                                  strat.pool_free(),
                                  strat.released_rows(other(victim)))
            return True

        # -- main loop ----------------------------------------------------
        while not cycle.done():
            cycle.round += 1
            progressed = False

            # Cancellation drill fires at a fixed round, regardless of whether
            # things are progressing, so the scenario is deterministic. The
            # target is chosen by current backlog size, not by "has fetched",
            # because a side may have already spilled and fetched again.
            if (cfg.cancel_after_rounds is not None
                    and cycle.round == cfg.cancel_after_rounds
                    and not any(cycle.cancelled.values())):
                if self._maybe_cancel(cycle, cfg, strat, exchange, hold_age,
                                      backlog, delivered, deliver, plan.disks):
                    progressed = True

            # Pull policy. `memory_hold` is how many rounds an admitted batch
            # may stay charged before the sink folds it. 0 = fold in the same
            # round it was admitted (streaming, minimal residency); N>=1 folds
            # at the top of the loop once the batch has aged N rounds.
            if cfg.memory_hold > 0:
                for side in Cycle.SIDES:
                    if exchange.held[side] > 0:
                        hold_age[side] += 1
                        if hold_age[side] >= cfg.memory_hold and fold(side, "fold"):
                            hold_age[side] = 0
                            progressed = True

            for side in Cycle.SIDES:
                if abort_reason is not None:
                    break
                if cycle.cancelled[side]:
                    continue
                if not cycle.ready(side):
                    # Stream exhausted (no pending, nothing left to fetch):
                    # retire the side once its backlog and charge are empty.
                    if backlog[side] and read_back_chunk(side):
                        progressed = True
                    elif not backlog[side] and not cycle.finished[side]:
                        cycle.finished[side] = True
                        cycle.stats[side].finished = True
                        fold(side, "final")
                        progressed = True
                    continue
                if read_back_chunk(side):
                    progressed = True

                batch = cycle.fetch(side)
                if batch is None:
                    cycle.finished[side] = True
                    cycle.stats[side].finished = True
                    progressed = True
                    continue

                peak_batch = max(peak_batch, len(batch))
                adm = strat.try_admit(side, len(batch), exchange.held)
                if adm.ok and adm.force_spill:
                    if not run_forced(adm.force_spill):
                        cycle.close_block(side, "spill_failed", memory_free(),
                                          strat.pool_free(),
                                          strat.released_rows(other(side)))
                        abort_reason = failures[-1] if failures else "forced spill failed"
                        break
                    adm = strat.try_admit(side, len(batch), exchange.held)

                if adm.ok:
                    exchange.add(side, batch)
                    strat.commit(side, len(batch))
                    st = cycle.stats[side]
                    st.admitted += len(batch)
                    st.batches += 1
                    st.peak_held = max(st.peak_held, exchange.held[side])
                    cycle.clear_pending(side)
                    hold_age[side] = 0
                    if cycle.active[side] is not None:
                        block = cycle.active[side]
                        assert block is not None
                        cycle.close_block(
                            side,
                            "granted" if block.waited_rounds == 0
                            else "granted_after_wait",
                            memory_free(), strat.pool_free(),
                            strat.released_rows(other(side)))
                    # memory_hold == 0: streaming pull, fold this batch now.
                    if cfg.memory_hold == 0:
                        fold(side, "fold")
                    progressed = True
                    continue

                # -- refused --------------------------------------------
                st = cycle.stats[side]
                block = cycle.open_block(
                    side,
                    reason=adm.reason or "quota_refuse",
                    refused_by=adm.refused_by,
                    wanted=len(batch),
                    limit=adm.limit,
                    memory_free=memory_free(),
                    pool_free=strat.pool_free(),
                    other_live=exchange.held[other(side)],
                    other_released=strat.released_rows(other(side)))

                # Wait-for-release engines split refusal causes:
                #   * batch_exceeds_limit — the batch can never be resident, so
                #     it must spill;
                #   * quota_refuse — there is not enough room *now*; such an
                #     engine keeps the batch in memory and waits for a release
                #     instead of spilling. That wait is exactly what can strand
                #     the side if the release it is waiting for never counts.
                wait_here = cfg.wait_for_release and adm.reason == "no_room"
                if wait_here:
                    block.waited_rounds += 1
                    st.wait_rounds += 1
                    continue

                res = spill(side, batch)
                if res == "ok":
                    cycle.clear_pending(side)
                    cycle.close_block(side, "self_spill", memory_free(),
                                      strat.pool_free(),
                                      strat.released_rows(other(side)))
                    progressed = True
                    continue
                if res == "buffer":
                    # Recovery: deliver past quota, recorded explicitly.
                    deliver(side, batch)
                    cycle.clear_pending(side)
                    st.admitted += len(batch)
                    cycle.close_block(side, "spilled_to_memory", memory_free(),
                                      0, strat.released_rows(other(side)))
                    progressed = True
                    continue
                cycle.close_block(side, "spill_failed", memory_free(),
                                  strat.pool_free(),
                                  strat.released_rows(other(side)))
                abort_reason = failures[-1] if failures else "spill failed"
                break

            if abort_reason is not None:
                break

            if progressed:
                no_progress_rounds = 0
            if not progressed:
                no_progress_rounds += 1
                if self._stuck(cycle):
                    # Capture the exact stall per side: the block's start
                    # context (wanted, pool_free, other_released) plus how long
                    # it waited. This is the "each blocking path" in the report.
                    for s in Cycle.SIDES:
                        if cycle.active[s] is not None:
                            blk = cycle.active[s]
                            assert blk is not None
                            blk.pool_free = strat.pool_free()
                            blk.other_released = strat.released_rows(other(s))
                    cycle.fail_open_blocks("DEADLOCK", memory_free(),
                                           strat.pool_free(),
                                           strat.released_rows(other("left")))
                    break
                elif no_progress_rounds > cfg.deadlock_limit:
                    cycle.fail_open_blocks("DEADLOCK", memory_free(),
                                           strat.pool_free(), 0)
                    break

        # -- teardown -------------------------------------------------------
        # A completed run must deliver everything still on disk; reading the
        # rest of a finished spill file back to the sink is safe. On abort or
        # deadlock, leftover backlog stays reported as undelivered.
        for side in Cycle.SIDES:
            if exchange.held[side] > 0:
                fold(side, "final")
            pending = cycle.pending[side]
            if pending is not None:
                cycle.unfinished[side] = list(pending)
                cycle.clear_pending(side)
            if abort_reason is None and backlog[side]:
                deliver(side, backlog[side])
                st = cycle.stats[side]
                st.read_back += len(backlog[side])
                st.folded += len(backlog[side])
                plan.disks[side].read(len(backlog[side]))
                backlog[side].clear()

        # Union of every row this run was responsible for delivering: fetched
        # rows minus the ones cancellation or an abort explicitly discarded.
        planned: Dict[str, List[Row]] = {
            side: _subtract(streams[side].produced, cycle.dropped[side])
            for side in Cycle.SIDES
        }
        if query == "aggregate":
            expected = reference_aggregate(planned["left"] + planned["right"])
        else:
            expected = reference_join(planned["left"], planned["right"])

        # Conservation law: every fetched row is delivered, dropped, unfinished,
        # or still sitting in the backlog. This is the delivery-side complement
        # of `_check_accounting`'s produced == admitted+spilled+dropped+unfinished.
        for side in Cycle.SIDES:
            st = cycle.stats[side]
            total = (len(delivered[side]) + len(cycle.dropped[side])
                     + len(cycle.unfinished[side]) + len(backlog[side]))
            if total != st.produced:
                raise AssertionError(
                    f"{side}: delivered {len(delivered[side])} + dropped "
                    f"{len(cycle.dropped[side])} + unfinished "
                    f"{len(cycle.unfinished[side])} + backlog "
                    f"{len(backlog[side])} != produced {st.produced}")

        result = sink.finish()

        if abort_reason is not None:
            status = STATUS_ABORTED
        elif any(b.resolved_by == "DEADLOCK" for b in cycle.blocks):
            status = STATUS_DEADLOCKED
        elif any(cycle.cancelled.values()):
            status = STATUS_CANCELLED
        else:
            status = STATUS_COMPLETED

        if status != STATUS_COMPLETED:
            # An early-ending run validates only the rows it actually delivered;
            # the planned set (fetched minus dropped) is the completed-run ideal
            # and is kept for diagnostics.
            expected = reference_aggregate(delivered["left"] + delivered["right"]) \
                if query == "aggregate" else \
                reference_join(delivered["left"], delivered["right"])

        for side in Cycle.SIDES:
            st = cycle.stats[side]
            st.blocked = sum(1 for b in cycle.blocks
                             if b.side == side and b.resolved_by in ("DEADLOCK",
                                                                     "spill_failed"))

        self._check_accounting(cycle, backlog, delivered, status)

        return Outcome(
            plan=plan.label,
            query=query,
            result=result,
            expected=expected,
            status=status,
            sides=cycle.stats,
            blocks=cycle.blocks,
            peak_live=exchange.peak,
            peak_capacity=plan.capacity,
            peak_disk={s: plan.disks[s].peak for s in Cycle.SIDES},
            peak_batch=peak_batch,
            total_rows=sum(st.produced for st in cycle.stats.values()),
            rounds=cycle.round,
            spill_failures=failures,
            recovery=recovery,
            dropped={s: list(v) for s, v in cycle.dropped.items()},
            unfinished={s: list(v) for s, v in cycle.unfinished.items()},
            backlog_after={s: len(v) for s, v in backlog.items()},
        )

    # ------------------------------------------------------------------
    def _maybe_cancel(self, cycle: Cycle, cfg: DriverConfig, strat: QuotaStrategy,
                      exchange: Exchange, hold_age: Dict[str, int],
                      backlog: Dict[str, List[Row]],
                      delivered: Dict[str, List[Row]], deliver,
                      disks: Dict[str, SpillDisk]) -> bool:
        if cfg.cancel_after_rounds is None or cycle.round < cfg.cancel_after_rounds:
            return False
        side = cfg.cancel_side or self._hotter_pending(cycle)
        if side is None or not cycle.cancel(side):
            return False
        # Rows already admitted to the exchange are *delivered* as part of the
        # cancel: their charges were counted in `admitted`, so the delivery
        # invariant demands they reach the sink. Only pending / backlog rows are
        # dropped.
        rows = exchange.take(side)
        if rows:
            deliver(side, rows)
            strat.release(side, len(rows))
            st = cycle.stats[side]
            st.releases += 1
            st.released_rows += len(rows)
            st.folded += len(rows)
        # Spilled-but-unread rows of a cancelled side are dropped, not emitted:
        # they move from the `spilled` bucket to `dropped` (never both). Free
        # their disk space too, so the simulated disk reflects reality.
        if backlog[side]:
            n = len(backlog[side])
            cycle.stats[side].dropped += n
            cycle.stats[side].spilled -= n
            cycle.dropped[side].extend(backlog[side])
            disks[side].read(n)
            backlog[side].clear()
        st = cycle.stats[side]
        st.cancelled = True
        hold_age[side] = 0
        return True

    @staticmethod
    def _hotter_pending(cycle: Cycle) -> Optional[str]:
        candidates = [(len(cycle.pending[s] or []), s) for s in Cycle.SIDES
                      if not cycle.finished[s] and not cycle.cancelled[s]]
        if not candidates:
            return None
        return max(candidates)[1]

    @staticmethod
    def _stuck(cycle: Cycle) -> bool:
        """True when every unfinished side is blocked waiting on the other.

        A side that is waiting-for-release (pending, with an open block) and
        whose counterpart is finished/cancelled will never move again: that is
        the strand a real engine would hang on, and the driver reports it as a
        deadlock instead of looping to `deadlock_limit`.
        """
        waiting: List[str] = []
        for side in Cycle.SIDES:
            if cycle.finished[side] or cycle.cancelled[side]:
                continue
            if cycle.pending[side] is None or cycle.active[side] is None:
                return False
            waiting.append(side)
        if not waiting:
            return True
        for side in waiting:
            counterpart = "right" if side == "left" else "left"
            if not (cycle.finished[counterpart] or cycle.cancelled[counterpart]):
                return False
        return True

    @staticmethod
    def _check_accounting(cycle: Cycle, backlog: Dict[str, List[Row]],
                          delivered: Dict[str, List[Row]], status: str) -> None:
        for side in Cycle.SIDES:
            st = cycle.stats[side]
            accounted = st.admitted + st.spilled + st.dropped
            shortfall = len(cycle.unfinished[side])
            if accounted + shortfall != st.produced:
                raise AssertionError(
                    f"{side}: produced {st.produced} != admitted {st.admitted} + "
                    f"spilled {st.spilled} + dropped {st.dropped} + "
                    f"unfinished {shortfall}")
            # Delivered rows are the reference basis; they must never exceed
            # what was fetched, and for a completed run they must equal it.
            if len(delivered[side]) > st.produced:
                raise AssertionError(
                    f"{side}: delivered {len(delivered[side])} > produced {st.produced}")
            if status == STATUS_COMPLETED:
                if backlog[side] or shortfall:
                    raise AssertionError(
                        f"{side}: completed run left {len(backlog[side])} rows on disk, "
                        f"{shortfall} unfinished")
                if sorted(delivered[side]) != sorted(stream_rows(cycle, side)):
                    raise AssertionError(
                        f"{side}: completed run delivered a different multiset "
                        f"than produced")


def stream_rows(cycle: Cycle, side: str) -> List[Row]:
    return list(cycle.streams[side].produced)


__all__ = ["Driver", "DriverConfig", "Plan", "fixed_plan", "reclaimable_plan"]


def _subtract(rows: Sequence[Row], remove: Sequence[Row]) -> List[Row]:
    """Multiset difference, duplicate-safe, order-preserving."""
    if not remove:
        return list(rows)
    out = list(rows)
    for item in remove:
        for i, candidate in enumerate(out):
            if candidate == item:
                del out[i]
                break
        else:
            raise AssertionError(f"excluded row {item!r} was never produced")
    return out
