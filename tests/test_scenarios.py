"""Regression test over the full scenario sweep.

This pins the end-to-end behaviour of every drill: statuses, validation,
spill counts, the borrow comparison, the disk-full recovery modes, and the
hostile-pool strand. If any invariant regresses, this fails with the exact
scenario and problem list.
"""

from __future__ import annotations

import unittest

from pointwise.experiments import (
    blocking_paths,
    check,
    run_scenarios,
    scenarios,
    summarize,
)
from pointwise.schedule import STATUS_COMPLETED


class SweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = run_scenarios()

    def test_every_plan_combination_passes(self):
        failed = [(r["scenario"], r["plan"], r["problems"])
                  for r in self.results if not r["passed"]]
        self.assertEqual(failed, [])

    def test_every_completed_run_validates(self):
        for r in self.results:
            if r["outcome"]["status"] == STATUS_COMPLETED:
                self.assertTrue(r["outcome"]["validation_ok"],
                                f"{r['scenario']}/{r['plan']} did not validate")

    def test_completed_runs_leave_nothing_undelivered(self):
        for r in self.results:
            o = r["outcome"]
            if o["status"] != STATUS_COMPLETED:
                continue
            for side in ("left", "right"):
                st = o["sides"][side]
                self.assertEqual(st["admitted"] + st["spilled"] + st["dropped"],
                                 st["produced"],
                                 f"{r['scenario']}/{r['plan']} {side} accounted")

    def test_scenario_count_and_plans(self):
        names = {r["scenario"] for r in self.results}
        expected = {sc.name for sc in scenarios()}
        self.assertEqual(names, expected)
        self.assertGreaterEqual(len(self.results), len(expected))

    def test_report_renders(self):
        self.assertIn("| scenario |", summarize(self.results))
        # Every record carries the block context the report needs.
        for r in self.results:
            for b in r["outcome"]["blocks"]:
                self.assertIn("resolved_by", b)
                self.assertIn("pool_free", b)

    def test_blocking_paths_mentions_strand(self):
        text = blocking_paths(self.results)
        self.assertIn("cancel_survivor_strands", text)
        self.assertIn("DEADLOCK", text)
        self.assertIn("reason=no_room", text)

    def test_hostile_strand_is_not_a_validation_failure(self):
        # A deadlocked run delivered a consistent (partial) result: status is
        # deadlocked, but `validation_ok` compares against what it delivered.
        strand = [r for r in self.results
                  if r["scenario"] == "cancel_survivor_strands"][0]
        self.assertEqual(strand["outcome"]["status"], "deadlocked")
        self.assertTrue(strand["outcome"]["validation_ok"])


class CheckHelperTests(unittest.TestCase):
    def test_check_accepts_matching_expectation(self):
        out = run_one("balanced", "fixed")
        self.assertEqual(check(out, {"status": "completed", "validates": True}), [])

    def test_check_flags_status_mismatch(self):
        out = run_one("balanced", "fixed")
        problems = check(out, {"status": "aborted"})
        self.assertEqual(len(problems), 1)
        self.assertIn("status", problems[0])


def run_one(scenario_name: str, plan_label: str):
    from pointwise.driver import Driver
    for sc in scenarios():
        if sc.name != scenario_name:
            continue
        for plan in sc.plans:
            if plan.label == plan_label:
                return Driver(sc.config).run(plan, sc.left, sc.right, sc.query)
    raise AssertionError(f"no scenario {scenario_name}/{plan_label}")


if __name__ == "__main__":
    unittest.main()
