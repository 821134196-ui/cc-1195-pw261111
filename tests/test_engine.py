"""Integration tests: run the driver end-to-end and assert invariants.

These cover the exercise's required drills: skew, batch cancellation, disk
fill, and the fixed-vs-reclaimable comparison. Run with:

    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from pointwise.dataset import grouped_rows, make_rows
from pointwise.driver import (
    Driver,
    DriverConfig,
    fixed_plan,
    reclaimable_plan,
)
from pointwise.graph import reference_aggregate, reference_join
from pointwise.schedule import (
    STATUS_ABORTED,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_DEADLOCKED,
)


def balanced(seed="t"):
    left = grouped_rows({f"L{i:02d}": 40 for i in range(5)}, value_seed=seed + "l")
    right = grouped_rows({f"R{i:02d}": 40 for i in range(5)}, value_seed=seed + "r")
    return left, right


def hot(seed="t"):
    left = grouped_rows({"L-hot": 600, **{f"L{i:02d}": 20 for i in range(4)}},
                        value_seed=seed + "l")
    right = grouped_rows({f"R{i:02d}": 20 for i in range(6)}, value_seed=seed + "r")
    return left, right


class OutputValidationTests(unittest.TestCase):
    def test_balanced_both_plans_agree(self):
        left, right = balanced()
        ref = reference_aggregate(left + right)
        for plan in (fixed_plan(256), reclaimable_plan(256)):
            out = Driver(DriverConfig(min_batch_rows=32,
                                      memory_hold=1)).run(plan, left, right)
            self.assertEqual(out.status, STATUS_COMPLETED)
            self.assertEqual(out.result, ref)
            self.assertTrue(out.validation_ok)

    def test_join_validates(self):
        left = grouped_rows({f"K{i:02d}": 30 for i in range(6)}, value_seed="jl")
        right = grouped_rows({f"K{i:02d}": 10 + i for i in range(9)}, value_seed="jr")
        out = Driver().run(reclaimable_plan(512), left, right, "join")
        self.assertEqual(out.result, reference_join(left, right))
        self.assertTrue(out.validation_ok)

    def test_row_conservation_on_skew(self):
        left, right = hot()
        out = Driver(DriverConfig(memory_hold=1)).run(
            reclaimable_plan(128), left, right)
        for side in ("left", "right"):
            st = out.sides[side]
            self.assertEqual(st.admitted + st.spilled + st.dropped, st.produced)
        self.assertEqual(out.status, STATUS_COMPLETED)


class SkewTests(unittest.TestCase):
    def test_fixed_spills_hot_batch_reclaimable_does_not_if_fits(self):
        # 200-row group: fits a 256 pool, not a 128 slice.
        left = grouped_rows({"L-hot": 200, **{f"L{i:02d}": 20 for i in range(4)}},
                            value_seed="hl")
        right = grouped_rows({f"R{i:02d}": 20 for i in range(4)}, value_seed="hr")
        cfg = DriverConfig(min_batch_rows=32, memory_hold=0)
        fixed_out = Driver(cfg).run(fixed_plan(128), left, right)
        rec_out = Driver(cfg).run(reclaimable_plan(256), left, right)
        self.assertEqual(fixed_out.result, rec_out.result)
        self.assertGreaterEqual(fixed_out.sides["left"].spilled, 200)
        self.assertEqual(rec_out.sides["left"].spilled, 0)

    def test_reclaimable_borrows_idle_buffer(self):
        # Capacity 128; left holds 64 idle; right's 100 batch fits only by
        # spilling 36 of left's buffered rows.
        left = grouped_rows({"L-a": 64, "L-b": 64, "L-c": 64}, value_seed="il")
        right = grouped_rows({"R-hot": 100, "R-x": 20}, value_seed="ir")
        cfg = DriverConfig(min_batch_rows=32, memory_hold=1)
        fixed_out = Driver(cfg).run(fixed_plan(64), left, right)
        rec_out = Driver(cfg).run(reclaimable_plan(128), left, right)
        self.assertEqual(fixed_out.result, rec_out.result)
        self.assertGreaterEqual(fixed_out.sides["right"].spilled, 100)
        self.assertEqual(rec_out.sides["right"].spilled, 0)
        self.assertGreater(rec_out.sides["left"].borrowed, 0)


class CancellationTests(unittest.TestCase):
    def test_cancel_releases_and_survivor_finishes(self):
        left = grouped_rows({f"L{i:02d}": 40 for i in range(6)}, value_seed="cl")
        right = grouped_rows({f"R{i:02d}": 40 for i in range(6)}, value_seed="cr")
        for plan in (fixed_plan(128), reclaimable_plan(128)):
            out = Driver(DriverConfig(cancel_after_rounds=2,
                                      cancel_side="left",
                                      memory_hold=1)).run(plan, left, right)
            self.assertEqual(out.status, STATUS_CANCELLED)
            self.assertTrue(out.sides["left"].cancelled)
            # Survivor must have finished all its own rows.
            self.assertTrue(out.sides["right"].finished)
            self.assertEqual(out.sides["right"].produced,
                             out.sides["right"].admitted + out.sides["right"].spilled)

    def test_cancelled_side_output_excluded(self):
        # Left is cancelled mid-run. Rows it already fetched are either
        # delivered (and therefore in the sink) or dropped; rows it never
        # fetched are not "produced" at all. Validation rebuilds the reference
        # from delivered rows only, so validation_ok proves nothing dropped or
        # unread leaked into the result.
        left = grouped_rows({f"L{i:02d}": 40 for i in range(6)}, value_seed="cl2")
        right = grouped_rows({f"R{i:02d}": 40 for i in range(6)}, value_seed="cr2")
        out = Driver(DriverConfig(cancel_after_rounds=2, cancel_side="left",
                                  memory_hold=1)).run(reclaimable_plan(128),
                                                      left, right)
        self.assertTrue(out.validation_ok)
        self.assertTrue(out.sides["left"].cancelled)
        # Cancelled before exhausting its stream: it fetched less than it owns.
        self.assertLess(out.sides["left"].produced, len(left))
        # Everything fetched is delivered or dropped — never both.
        self.assertEqual(out.sides["left"].produced,
                         out.sides["left"].admitted + out.sides["left"].spilled
                         + out.sides["left"].dropped)

    def test_cancel_drops_backlog_and_accounting_holds(self):
        # hold=2, capacity 128, cancel at round 4: left has both an in-flight
        # batch and rows already spilled to disk when it is cancelled. Rows that
        # were forced-spilled for the other side must be counted in `spilled`
        # (not only `borrowed`), so cancellation's spilled->dropped transfer can
        # never drive the counter negative.
        left = grouped_rows({f"L{i:02d}": 40 for i in range(8)}, value_seed="x")
        right = grouped_rows({f"R{i:02d}": 40 for i in range(8)}, value_seed="y")
        out = Driver(DriverConfig(cancel_after_rounds=4, cancel_side="left",
                                  memory_hold=2,
                                  wait_for_release=True)).run(
            reclaimable_plan(128, hostile=True), left, right)
        self.assertEqual(out.status, STATUS_CANCELLED)
        st = out.sides["left"]
        self.assertGreater(st.dropped, 0)
        self.assertGreaterEqual(st.spilled, 0)
        self.assertGreaterEqual(st.admitted, 0)
        self.assertEqual(st.admitted + st.spilled + st.dropped, st.produced)

    def test_hostile_pool_strands_survivor(self):
        left = grouped_rows({f"L{i:02d}": 40 for i in range(3)}, value_seed="sl")
        right = grouped_rows({f"R{i:02d}": 40 for i in range(8)}, value_seed="sr")
        out = Driver(DriverConfig(cancel_after_rounds=2, cancel_side="left",
                                  memory_hold=0, wait_for_release=True)).run(
            reclaimable_plan(64, hostile=True), left, right)
        self.assertEqual(out.status, STATUS_DEADLOCKED)
        dead = [b for b in out.blocks if b.resolved_by == "DEADLOCK"]
        self.assertTrue(dead)
        # The blocking path must name the survivor waiting on a refused budget.
        stranded = [b for b in dead if b.side == "right" and b.reason == "no_room"]
        self.assertTrue(stranded)


class DiskFullTests(unittest.TestCase):
    def two_hot(self):
        left = grouped_rows({"L-hot1": 600, "L-hot2": 600,
                             **{f"L{i:02d}": 20 for i in range(4)}}, value_seed="dl")
        right = grouped_rows({f"R{i:02d}": 20 for i in range(8)}, value_seed="dr")
        return left, right

    def test_disk_full_aborts_and_attributes(self):
        left, right = self.two_hot()
        out = Driver(DriverConfig(memory_hold=1)).run(
            reclaimable_plan(128, disk_capacity_by_side={"left": 600}), left, right)
        self.assertEqual(out.status, STATUS_ABORTED)
        self.assertTrue(any("reclaim-left" in f for f in out.spill_failures))

    def test_disk_full_reclaim_completes(self):
        left, right = self.two_hot()
        out = Driver(DriverConfig(memory_hold=1, on_spill_full="reclaim")).run(
            reclaimable_plan(128, disk_capacity_by_side={"left": 600}), left, right)
        self.assertEqual(out.status, STATUS_COMPLETED)
        self.assertTrue(out.recovery)
        self.assertTrue(out.validation_ok)

    def test_disk_full_buffer_completes(self):
        left, right = self.two_hot()
        out = Driver(DriverConfig(memory_hold=1, on_spill_full="buffer")).run(
            reclaimable_plan(128, disk_capacity_by_side={"left": 600}), left, right)
        self.assertEqual(out.status, STATUS_COMPLETED)
        self.assertTrue(out.recovery)
        self.assertTrue(out.validation_ok)


class AccountingTests(unittest.TestCase):
    def test_peak_never_exceeds_fixed_total(self):
        left, right = hot("pk")
        out = Driver(DriverConfig(memory_hold=1)).run(fixed_plan(128), left, right)
        self.assertLessEqual(out.peak_live, out.peak_capacity)

    def test_peak_within_pool(self):
        left, right = hot("pk2")
        out = Driver(DriverConfig(memory_hold=1)).run(reclaimable_plan(128),
                                                      left, right)
        self.assertLessEqual(out.peak_live, out.peak_capacity)

    def test_no_wait_on_balanced_reclaimable(self):
        left, right = balanced("nb")
        out = Driver(DriverConfig(memory_hold=1)).run(reclaimable_plan(256),
                                                      left, right)
        self.assertEqual(out.status, STATUS_COMPLETED)
        # A generously-sized pool should never block either side.
        self.assertEqual(sum(st.wait_rounds for st in out.sides.values()), 0)


class DeterminismTests(unittest.TestCase):
    def test_same_input_same_digest(self):
        left, right = hot("det")
        a = Driver(DriverConfig(memory_hold=1)).run(reclaimable_plan(128),
                                                    left, right)
        b = Driver(DriverConfig(memory_hold=1)).run(reclaimable_plan(128),
                                                    left, right)
        self.assertEqual(a.digest(), b.digest())
        self.assertEqual(a.to_dict()["blocks"], b.to_dict()["blocks"])

    def test_plans_agree_on_digest(self):
        left, right = hot("det2")
        a = Driver(DriverConfig(memory_hold=1)).run(fixed_plan(128), left, right)
        b = Driver(DriverConfig(memory_hold=1)).run(reclaimable_plan(128),
                                                    left, right)
        self.assertEqual(a.digest(), b.digest())


if __name__ == "__main__":
    unittest.main()
