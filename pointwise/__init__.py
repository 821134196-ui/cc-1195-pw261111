"""Pointwise: a simplified grouped-execution engine.

Two producers feed one exchange; memory is quota'd; overflow spills to disk;
releasing one side's buffer must not strand the other side forever.

The public entry points are:

* :class:`pointwise.driver.Driver` — runs one plan over two row streams;
* :func:`pointwise.driver.fixed_plan` and :func:`reclaimable_plan` — the two
  quota plans the exercise compares;
* :func:`pointwise.experiments.run_scenarios` — the full drill-and-report harness.
"""

from .driver import (
    Driver,
    DriverConfig,
    Plan,
    fixed_plan,
    reclaimable_plan,
)
from .schedule import (
    GroupedStream,
    Outcome,
    STATUS_ABORTED,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_DEADLOCKED,
)

__all__ = [
    "Driver",
    "DriverConfig",
    "Plan",
    "fixed_plan",
    "reclaimable_plan",
    "GroupedStream",
    "Outcome",
    "STATUS_ABORTED",
    "STATUS_CANCELLED",
    "STATUS_COMPLETED",
    "STATUS_DEADLOCKED",
]
