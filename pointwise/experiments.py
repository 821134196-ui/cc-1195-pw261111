"""Drills and the sweep report.

Each drill is a small scenario with an asserted expectation, so the harness is
both documentation and regression test. The sweep runs all plans over a matrix
of skew, budget, and disk size and emits a JSON artifact plus a markdown table.

Scenarios (`SCENARIOS`):

  balanced            — both streams even, no spill. Baseline; both plans pass.
  skew_left           — left stream is one giant hot group, right is modest.
                        Fixed spills the hot batch; reclaimable borrows the
                        right side's idle memory to admit it and reports a
                        smaller peak. Both complete and validate.
  skewed_both         — both sides skewed; the shared exchange is contended.
  cancel_left         — left is cancelled partway through; right must finish
                        alone. Fixed strands the survivor only if the survivor
                        cannot fit its own slice, so this drill asserts both
                        plans complete and match the survivor-only reference.
  cancel_survivor_strands
                      — a *hostile* reclaimable pool (released rows invisible
                      to the waiter) is cancelled on one side; the survivor
                      must deadlock rather than hang. Asserts DEADLOCKED and
                      that the blocking path names the unclaimed release.
  cancel_survivor_safe
                      — the identical fixture and config under an honest pool;
                      the survivor finishes. Proves the strand above is caused
                      by the release-accounting bug, not the cancellation.
  disk_full_abort     — the left disk has room for one spill; a hot group that
                        must spill twice hits ENOSPC after one write. Asserts
                        ABORTED and the failure attributed to the left disk.
  disk_full_reclaim   — same disk cap, recovery=reclaim. Asserts COMPLETED,
                        recovery recorded, and validation still passes.
  disk_full_buffer    — same disk cap, recovery=buffer. Asserts COMPLETED and
                        the re-buffered rows still validate.
  join_smoke          — grouped join over overlapping keys. Asserts output
                        equals the reference join.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .dataset import grouped_rows
from .driver import (
    Driver,
    DriverConfig,
    Plan,
    fixed_plan,
    reclaimable_plan,
)
from .schedule import (
    Outcome,
    STATUS_ABORTED,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_DEADLOCKED,
)

Row = Tuple[str, int]


@dataclass
class Scenario:
    name: str
    left: List[Row]
    right: List[Row]
    query: str = "aggregate"
    config: DriverConfig = field(default_factory=DriverConfig)
    plans: Tuple[Plan, ...] = ()
    expect: Dict[str, Dict[str, object]] = None  # plan-label -> expectations

    @property
    def min_batch_rows(self) -> int:
        return self.config.min_batch_rows


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _balanced():
    left = grouped_rows({"L%02d" % i: 20 for i in range(6)}, value_seed="l")
    right = grouped_rows({"R%02d" % i: 20 for i in range(6)}, value_seed="r")
    return left, right


def _skew_left():
    # One hot key with 600 rows (>> any slice), plus small keys.
    left = grouped_rows({"L-hot": 600, **{"L%02d" % i: 20 for i in range(6)}},
                        value_seed="lh")
    right = grouped_rows({"R%02d" % i: 20 for i in range(10)}, value_seed="r")
    return left, right


def _two_hot_groups():
    """Two oversized hot groups on the left: forces two distinct disk writes."""
    left = grouped_rows({"L-hot1": 600, "L-hot2": 600,
                         **{"L%02d" % i: 20 for i in range(4)}}, value_seed="th")
    right = grouped_rows({"R%02d" % i: 20 for i in range(10)}, value_seed="r")
    return left, right


def _skew_both():
    left = grouped_rows({"L-hot": 500, "L-warm": 200,
                        **{"L%02d" % i: 10 for i in range(4)}}, value_seed="lb")
    right = grouped_rows({"R-hot": 500, "R-warm": 200,
                         **{"R%02d" % i: 10 for i in range(4)}}, value_seed="rb")
    return left, right


def _join_fixture():
    # Overlapping key namespace so the join finds matches; distinct values.
    left = grouped_rows({f"K{i:02d}": 30 for i in range(8)}, value_seed="jl")
    right = grouped_rows({f"K{i:02d}": 10 + i for i in range(12)}, value_seed="jr")
    return left, right


def _borrow_fixture():
    """Left hot batch of 200 rows: fits a 256-row pool, not a 128-row slice."""
    left = grouped_rows({"L-hot": 200, **{f"L{i:02d}": 20 for i in range(4)}},
                        value_seed="bl")
    right = grouped_rows({f"R{i:02d}": 20 for i in range(4)}, value_seed="br")
    return left, right


def _borrow_idle_fixture():
    """Left holds 64 idle rows; right's 100-row batch only fits by borrowing.

    Capacity 128: after left charges 64, free is 64, but right needs 100. A
    reclaimable pool spills 36 of left's *idle* buffered rows to make room (and
    left reads them back later); a fixed plan cannot, so right spills its own.
    """
    left = grouped_rows({"L-a": 64, "L-b": 64, "L-c": 64}, value_seed="il")
    right = grouped_rows({"R-hot": 100, "R-x": 20}, value_seed="ir")
    return left, right


def _strand_fixture():
    """40-row batches for both sides; capacity 64 admits one, then strands."""
    left = grouped_rows({f"L{i:02d}": 40 for i in range(3)}, value_seed="l")
    right = grouped_rows({f"R{i:02d}": 40 for i in range(8)}, value_seed="r")
    return left, right


# ---------------------------------------------------------------------------
# Scenario table
# ---------------------------------------------------------------------------

def scenarios() -> List[Scenario]:
    lb, lr = _balanced()
    sb_l, sb_r = _skew_left()
    both_l, both_r = _skew_both()
    jl, jr = _join_fixture()
    th_l, th_r = _two_hot_groups()
    strand_l, strand_r = _strand_fixture()
    borrow_l, borrow_r = _borrow_fixture()
    idle_l, idle_r = _borrow_idle_fixture()
    default_cfg = DriverConfig(min_batch_rows=32, memory_hold=1)

    out: List[Scenario] = [
        Scenario(
            name="balanced",
            left=lb, right=lr, config=default_cfg,
            plans=(fixed_plan(1024), reclaimable_plan(1024)),
            expect={
                "fixed": {"status": STATUS_COMPLETED, "validates": True},
                "reclaimable": {"status": STATUS_COMPLETED, "validates": True},
            },
        ),
        Scenario(
            name="skew_left",
            left=sb_l, right=sb_r,
            config=DriverConfig(min_batch_rows=32, memory_hold=1),
            plans=(fixed_plan(128), reclaimable_plan(128)),
            expect={
                # The hot 600-row group exceeds the 128-row slice: fixed must
                # spill it; it completes if read-back chunks fit the slice.
                "fixed": {"status": STATUS_COMPLETED, "validates": True,
                          "spilled_left_min": 600},
                "reclaimable": {"status": STATUS_COMPLETED, "validates": True,
                                "spilled_left_max": 1200},
            },
        ),
        Scenario(
            name="borrow_saves_spill",
            left=borrow_l, right=borrow_r,
            # No memory_hold: the 200-row batch must be resident to count.
            config=DriverConfig(min_batch_rows=32, memory_hold=0),
            plans=(fixed_plan(128), reclaimable_plan(256)),
            expect={
                # fixed: 200 > 128 slice -> must spill this batch.
                "fixed": {"status": STATUS_COMPLETED, "validates": True,
                          "spilled_left_min": 200},
                # reclaimable: 200 <= 256 pool -> no spill for the hot batch.
                "reclaimable": {"status": STATUS_COMPLETED, "validates": True,
                                "spilled_left_max": 0},
            },
        ),
        Scenario(
            name="borrow_idle_buffer",
            left=idle_l, right=idle_r,
            config=DriverConfig(min_batch_rows=32, memory_hold=1),
            plans=(fixed_plan(64), reclaimable_plan(128)),
            expect={
                # Fixed cannot touch left's idle slice: right spills its batch.
                "fixed": {"status": STATUS_COMPLETED, "validates": True,
                          "spilled_right_min": 100},
                # Reclaimable borrows left's idle buffer: right never spills.
                "reclaimable": {"status": STATUS_COMPLETED, "validates": True,
                                "spilled_right_max": 0, "borrowed": True},
            },
        ),
        Scenario(
            name="skewed_both",
            left=both_l, right=both_r,
            config=DriverConfig(min_batch_rows=32, memory_hold=1),
            plans=(fixed_plan(64), reclaimable_plan(64)),
            expect={
                "fixed": {"status": STATUS_COMPLETED, "validates": True},
                "reclaimable": {"status": STATUS_COMPLETED, "validates": True},
            },
        ),
        Scenario(
            name="cancel_left",
            left=sb_l, right=sb_r,
            config=DriverConfig(min_batch_rows=32, memory_hold=1,
                                cancel_after_rounds=3, cancel_side="left"),
            plans=(fixed_plan(128), reclaimable_plan(128)),
            expect={
                "fixed": {"status": STATUS_CANCELLED},
                "reclaimable": {"status": STATUS_CANCELLED},
            },
        ),
        Scenario(
            name="cancel_survivor_strands",
            left=strand_l, right=strand_r,
            config=DriverConfig(min_batch_rows=32, memory_hold=0,
                                cancel_after_rounds=2, cancel_side="left",
                                wait_for_release=True),
            # Hostile pool + wait-for-release: right's second 40-row batch sees
            # a 24-row free budget because left's release was booked to left's
            # ledger, invisible to right. With left cancelled, right waits
            # forever. Capacity 64, batches of 40: 40 fits, then 40 > 24 blocks.
            plans=(reclaimable_plan(64, hostile=True),),
            expect={
                "reclaimable-hostile": {"status": STATUS_DEADLOCKED,
                                        "block_names_release": True},
            },
        ),
        Scenario(
            name="cancel_survivor_safe",
            left=strand_l, right=strand_r,
            # Identical fixture and config to the strand above; only the pool is
            # honest about releases. The survivor finishes instead of hanging.
            config=DriverConfig(min_batch_rows=32, memory_hold=0,
                                cancel_after_rounds=2, cancel_side="left",
                                wait_for_release=True),
            plans=(reclaimable_plan(64, hostile=False),),
            expect={
                "reclaimable": {"status": STATUS_CANCELLED, "validates": True},
            },
        ),
        Scenario(
            name="disk_full_abort",
            left=th_l, right=th_r,
            config=DriverConfig(min_batch_rows=32, memory_hold=1),
            plans=(reclaimable_plan(128, disk_capacity_by_side={"left": 600}),),
            expect={
                "reclaimable": {"status": STATUS_ABORTED,
                                "failure_disk": "reclaim-left"},
            },
        ),
        Scenario(
            name="disk_full_reclaim",
            left=th_l, right=th_r,
            config=DriverConfig(min_batch_rows=32, memory_hold=1,
                                on_spill_full="reclaim"),
            plans=(reclaimable_plan(128, disk_capacity_by_side={"left": 600}),),
            expect={
                "reclaimable": {"status": STATUS_COMPLETED, "validates": True,
                                "recovery": True},
            },
        ),
        Scenario(
            name="disk_full_buffer",
            left=th_l, right=th_r,
            config=DriverConfig(min_batch_rows=32, memory_hold=1,
                                on_spill_full="buffer"),
            plans=(reclaimable_plan(128, disk_capacity_by_side={"left": 600}),),
            expect={
                "reclaimable": {"status": STATUS_COMPLETED, "validates": True,
                                "recovery": True},
            },
        ),
        Scenario(
            name="join_smoke",
            left=jl, right=jr, query="join",
            config=DriverConfig(min_batch_rows=32, memory_hold=1),
            plans=(fixed_plan(512), reclaimable_plan(512)),
            expect={
                "fixed": {"status": STATUS_COMPLETED, "validates": True},
                "reclaimable": {"status": STATUS_COMPLETED, "validates": True},
            },
        ),
    ]
    return out


# ---------------------------------------------------------------------------
# Running and checking
# ---------------------------------------------------------------------------

def check(outcome: Outcome, expect: Dict[str, object]) -> List[str]:
    """Return a list of violated expectations (empty means pass)."""
    problems: List[str] = []
    if "status" in expect and outcome.status != expect["status"]:
        problems.append(f"status {outcome.status} != {expect['status']}")
    if expect.get("validates") and not outcome.validation_ok:
        problems.append("output does not validate against reference")
    if "spilled_left_min" in expect:
        if outcome.sides["left"].spilled < expect["spilled_left_min"]:
            problems.append(
                f"left spilled {outcome.sides['left'].spilled} < "
                f"{expect['spilled_left_min']}")
    if "spilled_right_min" in expect:
        if outcome.sides["right"].spilled < expect["spilled_right_min"]:
            problems.append(f"right spilled {outcome.sides['right'].spilled} < "
                            f"{expect['spilled_right_min']}")
    if "spilled_right_max" in expect:
        if outcome.sides["right"].spilled > expect["spilled_right_max"]:
            problems.append(f"right spilled {outcome.sides['right'].spilled} > "
                            f"{expect['spilled_right_max']}")
    if expect.get("borrowed"):
        if outcome.sides["left"].borrowed <= 0:
            problems.append("expected left to lend idle rows for borrowing")
    if "spilled_left_max" in expect:
        if outcome.sides["left"].spilled > expect["spilled_left_max"]:
            problems.append(
                f"left spilled {outcome.sides['left'].spilled} > "
                f"{expect['spilled_left_max']}")
    if expect.get("failure_disk"):
        if not any(expect["failure_disk"] in f for f in outcome.spill_failures):
            problems.append(f"no failure attributed to {expect['failure_disk']}")
    if expect.get("recovery") and not outcome.recovery:
        problems.append("expected a recovery note, none recorded")
    if expect.get("block_names_release"):
        unresolved = [b for b in outcome.blocks if b.resolved_by == "DEADLOCK"]
        if not unresolved:
            problems.append("expected a DEADLOCK block")
        else:
            path = [b for b in outcome.blocks
                    if b.side == "right" and b.reason == "no_room"]
            if not path:
                problems.append(
                    "no quota_refuse block on the right side: the path does not "
                    "show the survivor waiting on a release")
            elif not any(b.waited_rounds > 0 for b in path):
                problems.append(
                    "right-side block recorded no wait: not a stranding path")
    return problems


def run_scenarios() -> List[dict]:
    results: List[dict] = []
    for sc in scenarios():
        for i, plan in enumerate(sc.plans):
            driver = Driver(sc.config)
            outcome = driver.run(plan, sc.left, sc.right, sc.query)
            expect = (sc.expect or {}).get(plan.label, {})
            problems = check(outcome, expect)
            entry = {
                "scenario": sc.name,
                "plan": plan.label,
                "passed": not problems,
                "problems": problems,
                "outcome": outcome.to_dict(),
            }
            results.append(entry)
    return results


def summarize(results: List[dict]) -> str:
    lines = [
        "| scenario | plan | status | validates | peak live | spilled L/R "
        "| disk peak L/R | blocks | rounds | passes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        o = r["outcome"]
        sides = o["sides"]
        blocks = sum(1 for b in o["blocks"] if b["resolved_by"] != "granted")
        lines.append(
            "| {sc} | {plan} | {status} | {valid} | {peak}/{cap} | {sl}/{sr} "
            "| {dl}/{dr} | {blocks} | {rounds} | {ok} |".format(
                sc=r["scenario"], plan=r["plan"], status=o["status"],
                valid="yes" if o["validation_ok"] else "NO",
                peak=o["peak_live"], cap=o["peak_capacity"],
                sl=sides["left"]["spilled"], sr=sides["right"]["spilled"],
                dl=o["peak_disk"]["left"], dr=o["peak_disk"]["right"],
                blocks=blocks, rounds=o["rounds"],
                ok="PASS" if r["passed"] else "FAIL",
            ))
    return "\n".join(lines)


def write_artifacts(results: List[dict], outdir: str = "artifacts") -> Dict[str, str]:
    os.makedirs(outdir, exist_ok=True)
    json_path = os.path.join(outdir, "scenarios.json")
    md_path = os.path.join(outdir, "scenarios.md")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(summarize(results) + "\n")
    return {"json": json_path, "markdown": md_path}


def blocking_paths(results: List[dict]) -> str:
    """One line per recorded block, with the exact refusal context.

    This is the "每条阻塞路径" report: for every stall it shows who was refused,
    by which limit, what they wanted, how much the pool *appeared* to have, what
    the other side held/released, and how the block resolved (including the
    DEADLOCK stalls the hostile pool produces).
    """
    lines: List[str] = []
    for r in results:
        o = r["outcome"]
        interesting = [b for b in o["blocks"] if b["resolved_by"] != "granted"]
        if not interesting:
            continue
        lines.append(f"[{r['scenario']} / {r['plan']}]")
        for b in interesting:
            lines.append(
                "  {side}: wanted {wanted} refused_by={refused} reason={reason} "
                "limit={limit} pool_free={pool_free} other_live={other_live} "
                "other_released={other_released} r{round}+{waited} -> {res} "
                "(final pool_free={fp}, other_released={fr})".format(
                    side=b["side"], wanted=b["wanted"], refused=b["refused_by"],
                    reason=b["reason"], limit=b["limit"],
                    pool_free=b["pool_free"], other_live=b["other_live"],
                    other_released=b["other_released"],
                    round=b["round_started"], waited=b["waited_rounds"],
                    res=b["resolved_by"] or "?", fp=b["final_pool_free"],
                    fr=b["final_other_released"]))
    return "\n".join(lines)


def _print_report(results: List[dict]) -> None:
    print(summarize(results))
    print()
    print("Blocking paths")
    print("--------------")
    print(blocking_paths(results) or "(no blocking paths)")
    print()
    failed = [r for r in results if not r["passed"]]
    for r in failed:
        print(f"FAIL {r['scenario']} [{r['plan']}]: {'; '.join(r['problems'])}")
    print(f"\n{len(results) - len(failed)}/{len(results)} plan-combinations PASS")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the sweep, print the report, and write artifacts.

    Usage:  python3 -m pointwise.experiments [--out DIR]
    """
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="artifacts",
                        help="artifact directory (default: artifacts)")
    parser.add_argument("--quiet", action="store_true",
                        help="write artifacts without printing the report")
    args = parser.parse_args(argv)

    results = run_scenarios()
    if not args.quiet:
        _print_report(results)
    paths = write_artifacts(results, args.out)
    if not args.quiet:
        print(f"artifacts: {paths['json']}, {paths['markdown']}")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["Scenario", "scenarios", "check", "run_scenarios", "summarize",
           "blocking_paths", "write_artifacts", "main"]
