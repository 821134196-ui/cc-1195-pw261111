# pointwise — a deterministic spill engine for grouped aggregation and joins

Two producers push grouped rows into **one exchange node**. The node has a
bounded memory budget; both sides compete for it and can **spill to disk** when
they lose. The engine's job is to finish both sides without either one waiting
forever on a release that never arrives.

The whole thing is pure Python 3.11, stdlib only. There is no threading and no
asyncio: time is an explicit *round* counter, so a deadlock is **detected and
reported with its exact path** instead of hanging a test.

```
python3 -m pointwise              # run the drills, print the report, write artifacts
python3 -m unittest discover -s tests -v
```

## Why the two producers conflict

Grouped execution consumes **whole key groups**. A skewed stream with one huge
group (e.g. `L-hot -> 600 rows`) therefore arrives as a *single oversized
batch*. That batch either fits in memory or it must go to disk — there is no
"admit half of a key" option. This is what makes the memory plan observable:

* a batch larger than a per-side slice can never be resident — it must spill;
* a batch that fits the *total* budget but not the side's current headroom is
  the interesting case: **wait for a release, borrow idle memory, or spill.**

Each refusal is recorded as a `Block` with the exact numbers at the moment of
refusal, so the report can reconstruct every blocking path.

## Two quota plans

| | `FixedQuota(per_side)` | `ReclaimablePool(capacity)` |
|---|---|---|
| `free_for(side)` | `per_side - held[side]` | `capacity - live` |
| Other side's release | invisible | immediately usable |
| Oversized batch | spill | spill |
| Batch fits total but side is full | spill (cannot borrow) | spill the other side's **idle** buffer (borrow) |
| Deadlock risk | none (each side is independent) | none — *unless* releases are mis-accounted |

`fixed_plan(per_side)` and `reclaimable_plan(capacity)` build a `Plan` bundling
the strategy with one `SpillDisk` per side.

### The stranding defect, reproduced on purpose

`ReclaimablePool(hostile=True)` credits released rows to the **releasing side's
ledger** instead of the shared pool. A waiter's `free_for` therefore never sees
them:

```
memory_free = 64   (the machine is empty)
pool_free   = 24   (this plan still counts the other side's release as reserved)
```

The `cancel_survivor_strands` drill cancels one side mid-run; the survivor's
next batch sees that phantom reservation and waits forever. Because the driver
is synchronous, it stops and reports `status=deadlocked` with the block path
instead of spinning. The identical fixture under an honest pool
(`cancel_survivor_safe`) finishes. Both are asserted in the sweep.

## Drills (each is a regression test)

| scenario | what it proves |
|---|---|
| `balanced` | baseline: both plans complete, no spill |
| `skew_left` | a 600-row hot group exceeds a 128 slice → fixed spills; both validate |
| `borrow_saves_spill` | 200-row batch fits a 256 pool but not a 128 slice → fixed spills, reclaimable does not |
| `borrow_idle_buffer` | reclaimable spills **36 idle left rows** to admit right's 100-row batch; fixed spills all 100 of right's |
| `skewed_both` | both sides skewed; shared exchange stays under capacity |
| `cancel_left` | one side cancelled mid-run; survivor finishes alone |
| `cancel_survivor_strands` | **hostile pool + wait-for-release → DEADLOCK**, path names the unclaimed release |
| `cancel_survivor_safe` | same fixture, honest pool → survivor completes |
| `disk_full_abort` | temp disk full → ABORTED, failure attributed to the left disk |
| `disk_full_reclaim` | recovery = reclaim → COMPLETED, recovery recorded |
| `disk_full_buffer` | recovery = buffer → COMPLETED, re-buffered rows validate |
| `join_smoke` | grouped join over overlapping keys equals the reference |

## Accounting and validation

Every fetched row lands in exactly one bucket per side:

```
produced == admitted + spilled + dropped + unfinished
```

and on the delivery side:

```
delivered + dropped + unfinished + backlog == produced
```

`admitted` counts rows that were resident (and then folded/released); a row that
is force-spilled for the **other** side moves from `admitted` to `spilled` and
is additionally counted in `borrowed`. Cancellation moves a side's on-disk
backlog from `spilled` to `dropped` (never both), so the partition stays exact.

A **completed** run must deliver the exact multiset it produced and leave no
backlog. Its result is compared against an independent reference built from the
rows actually delivered (`AggregateSink`/`reference_aggregate` for sums,
`JoinSink`/`reference_join` for count-pair joins). Early-ending runs
(aborted/cancelled/deadlocked) validate the partial result they actually
emitted; `validation_ok` is still a real check, not a tautology.

The driver raises `AssertionError` if either accounting identity is violated,
so an accounting bug fails loudly during the run, before any report exists.

## Peaks reported

For each run the `Outcome` records:

* `peak_live` / `peak_capacity` — highest resident rows vs the plan's budget;
* `peak_disk` per side — highest rows on each simulated spill disk;
* `peak_batch` — largest single batch (the skew indicator);
* `sides[side].peak_held` — each side's own high-water mark.

## Reading the blocking-path report

`python3 -m pointwise` prints one line per non-trivial stall:

```
short side: wanted 40 refused_by=pool_capacity reason=no_room
    limit=64 pool_free=64 other_live=0 other_released=40 r1+2 -> DEADLOCK
```

Fields are the block's *start* context; `r<round>+<waited>` is when it began and
how many rounds it waited; the arrow shows how it resolved (`self_spill`,
`granted_after_wait`, `spilled_for_other`, `spill_failed`, `DEADLOCK`, …). This
is the "每条阻塞路径" view: you can see *why* a side could not progress and what
was supposed to unblock it.

## Module map

| file | contents |
|---|---|
| `pointwise/dataset.py` | deterministic grouped data, skew generator, reference sums |
| `pointwise/graph.py` | CRC32 partitioner, `Exchange` ledger, aggregate/join sinks |
| `pointwise/quota.py` | `FixedQuota`, `ReclaimablePool` (+hostile), `SpillDisk`, `Admission` |
| `pointwise/schedule.py` | `GroupedStream`, `Cycle`, `Block`, `SideStats`, `Outcome` |
| `pointwise/driver.py` | the round loop: admit / borrow / spill / read-back / cancel / deadlock |
| `pointwise/experiments.py` | scenario table, checker, report, CLI |
| `tests/test_units.py` | units for every building block (25 tests) |
| `tests/test_engine.py` | driver integration: validation, skew, cancel, disk-full, determinism |
| `tests/test_scenarios.py` | full-sweep regression |

## Artifacts

`python3 -m pointwise` writes `artifacts/scenarios.json` (full outcomes,
including every block) and `artifacts/scenarios.md` (the summary table).
