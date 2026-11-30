"""Unit tests for the pointwise engine's building blocks.

Run with:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from pointwise.dataset import grouped_rows, make_rows, reference_sums
from pointwise.graph import (
    AggregateSink,
    JoinSink,
    HashPartitioner,
    reference_aggregate,
    reference_join,
)
from pointwise.quota import (
    FixedQuota,
    ReclaimablePool,
    SpillDisk,
    SpillError,
)
from pointwise.schedule import GroupedStream, Cycle, STATUS_COMPLETED


class DatasetTests(unittest.TestCase):
    def test_grouped_rows_sorted_and_contiguous(self):
        rows = grouped_rows({"b": 3, "a": 2, "c": 1})
        keys = [k for k, _ in rows]
        self.assertEqual(keys, ["a", "a", "b", "b", "b", "c"])

    def test_grouped_rows_reproducible(self):
        a = grouped_rows({"a": 5, "b": 5}, value_seed="x")
        b = grouped_rows({"a": 5, "b": 5}, value_seed="x")
        self.assertEqual(a, b)

    def test_make_rows_skew_concentrates(self):
        rows = make_rows(100, skew=0.8, hot_keys=2, key_prefix="H")
        counts = {}
        for k, _ in rows:
            counts[k] = counts.get(k, 0) + 1
        hot = sum(counts[f"H{i:05d}"] for i in range(2))
        self.assertGreaterEqual(hot, 70)
        self.assertEqual(len(rows), 100)

    def test_make_rows_rejects_bad_skew(self):
        with self.assertRaises(ValueError):
            make_rows(10, skew=1.5, hot_keys=1)

    def test_reference_sums(self):
        self.assertEqual(reference_sums([("a", 1), ("a", 2), ("b", 3)]),
                         {"a": 3, "b": 3})


class PartitionerTests(unittest.TestCase):
    def test_stable_across_instances(self):
        p1 = HashPartitioner(4)
        p2 = HashPartitioner(4)
        self.assertEqual(p1.assign("hello"), p2.assign("hello"))

    def test_partitions_in_range(self):
        p = HashPartitioner(7)
        for key in ["a", "bb", "ccc", "0", "phase"]:
            self.assertTrue(0 <= p.assign(key) < 7)

    def test_zero_partitions_rejected(self):
        with self.assertRaises(ValueError):
            HashPartitioner(0)


class SinkTests(unittest.TestCase):
    def test_aggregate_sums_per_key(self):
        sink = AggregateSink()
        sink.consume("left", [("a", 1), ("b", 2)])
        sink.consume("right", [("a", 3), ("c", 4)])
        self.assertEqual(sink.finish(), {"a": 4, "b": 2, "c": 4})

    def test_join_counts_pairs(self):
        sink = JoinSink()
        sink.consume("left", [("k", 0), ("k", 0), ("x", 0)])
        sink.consume("right", [("k", 0), ("k", 0), ("k", 0), ("y", 0)])
        self.assertEqual(sink.finish(), {"k": 6})

    def test_reference_join_matches_sink(self):
        left = [("a", 1), ("a", 2), ("b", 3)]
        right = [("a", 1), ("b", 2), ("b", 3), ("c", 4)]
        s = JoinSink()
        s.consume("left", left)
        s.consume("right", right)
        self.assertEqual(s.finish(), reference_join(left, right))

    def test_reference_aggregate(self):
        rows = [("a", 1), ("b", 2), ("a", 3)]
        self.assertEqual(reference_aggregate(rows), {"a": 4, "b": 2})


class StreamTests(unittest.TestCase):
    def test_grouped_batch_is_whole_keys_and_meets_min(self):
        rows = grouped_rows({"a": 10, "b": 10, "c": 30, "d": 5})
        s = GroupedStream("left", rows, min_rows=25)
        first = s.next_batch()
        keys = {k for k, _ in first}
        # First batch must be whole keys and >= min_rows: a alone is 10 (<25),
        # so it grows to include b: 20 (<25), then c: 50 >= 25 -> stop.
        self.assertEqual(keys, {"a", "b", "c"})
        self.assertGreaterEqual(len(first), 25)
        second = s.next_batch()
        self.assertEqual({k for k, _ in second}, {"d"})
        self.assertIsNone(s.next_batch())

    def test_stream_records_produced(self):
        rows = grouped_rows({"a": 3, "b": 3})
        s = GroupedStream("left", rows, min_rows=2)
        while s.next_batch() is not None:
            pass
        self.assertEqual(s.produced, rows)


class QuotaTests(unittest.TestCase):
    def test_fixed_free_for_is_per_side(self):
        q = FixedQuota(100)
        holders = {"left": 40, "right": 0}
        self.assertEqual(q.free_for("left", holders), 60)
        # A release on the other side never raises this.
        q.release("right", 0)
        self.assertEqual(q.free_for("left", holders), 60)

    def test_fixed_refuses_oversized_batch(self):
        q = FixedQuota(100)
        adm = q.try_admit("left", 150, {"left": 0, "right": 0})
        self.assertFalse(adm.ok)
        self.assertEqual(adm.reason, "batch_exceeds_limit")
        self.assertEqual(adm.refused_by, "fixed_slice")

    def test_fixed_refuses_no_room(self):
        q = FixedQuota(100)
        adm = q.try_admit("left", 80, {"left": 40, "right": 0})
        self.assertFalse(adm.ok)
        self.assertEqual(adm.reason, "no_room")

    def test_reclaimable_shares_release(self):
        q = ReclaimablePool(100)
        holders = {"left": 40, "right": 0}
        self.assertEqual(q.free_for("left", holders), 60)
        # After right releases its rows into the pool, left can use more.
        holders = {"left": 40, "right": 40}
        self.assertEqual(q.free_for("left", holders), 20)
        q.release("right", 40)
        holders = {"left": 40, "right": 0}
        self.assertEqual(q.free_for("left", holders), 60)

    def test_reclaimable_borrows_other_side(self):
        q = ReclaimablePool(100)
        holders = {"left": 60, "right": 0}
        adm = q.try_admit("right", 70, holders)  # 70 <= 100 but free is 40
        self.assertTrue(adm.ok)
        self.assertIn("left", adm.force_spill)
        self.assertEqual(adm.force_spill["left"], 30)

    def test_reclaimable_refuses_oversized(self):
        q = ReclaimablePool(100)
        adm = q.try_admit("left", 150, {"left": 0, "right": 0})
        self.assertFalse(adm.ok)
        self.assertEqual(adm.reason, "batch_exceeds_limit")

    def test_hostile_pool_strands_waiter(self):
        q = ReclaimablePool(100, hostile=True)
        q.commit("left", 40)
        q.release("left", 40)
        # Left's release is booked to left's ledger; right cannot see it, so
        # right's usable free space is 100 - 40(reserved) = 60, not 100.
        holders = {"left": 0, "right": 0}
        self.assertEqual(q.free_for("right", holders), 60)
        # A 70-row batch would fit the empty pool (100) but is refused, because
        # the hostile plan hides left's released rows from right.
        adm = q.try_admit("right", 70, holders)
        self.assertFalse(adm.ok)
        self.assertEqual(adm.reason, "no_room")
        # Non-hostile identical state grants it: this is the whole defect.
        good = ReclaimablePool(100, hostile=False)
        good.commit("left", 40)
        good.release("left", 40)
        self.assertEqual(good.free_for("right", {"left": 0, "right": 0}), 100)
        self.assertTrue(good.try_admit("right", 70, {"left": 0, "right": 0}).ok)

    def test_spill_disk_capacity(self):
        d = SpillDisk("d", capacity=100)
        d.write([("a", 0)] * 60)
        with self.assertRaises(SpillError):
            d.write([("b", 0)] * 60)
        self.assertEqual(d.failures, 1)

    def test_spill_disk_reclaim(self):
        d = SpillDisk("d", capacity=100)
        d.write([("a", 0)] * 60)
        self.assertEqual(d.reclaim(), 60)
        d.write([("b", 0)] * 100)


class CycleTests(unittest.TestCase):
    def test_cancel_drops_pending_and_skips_rest(self):
        rows = grouped_rows({"a": 10, "b": 10, "c": 10})
        cyc = Cycle({"left": GroupedStream("left", rows, 12),
                     "right": GroupedStream("right", [], 12)})
        batch = cyc.fetch("left")
        self.assertEqual(len(batch), 20)  # a+b (10<12, 20>=12)
        ok = cyc.cancel("left")
        self.assertTrue(ok)
        self.assertEqual(cyc.stats["left"].dropped, 20)
        self.assertEqual(cyc.dropped["left"], batch)
        self.assertFalse(cyc.ready("left"))

    def test_done_requires_both_sides(self):
        cyc = Cycle({"left": GroupedStream("left", [], 1),
                     "right": GroupedStream("right", [], 1)})
        self.assertFalse(cyc.done())
        cyc.finished["left"] = True
        self.assertFalse(cyc.done())
        cyc.finished["right"] = True
        self.assertTrue(cyc.done())


if __name__ == "__main__":
    unittest.main()
