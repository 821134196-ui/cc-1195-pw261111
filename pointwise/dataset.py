"""Deterministic, replayable test data.

Rows are `(key, value)`; input is sorted so each key's rows are contiguous.
Grouped execution batches whole key groups, so a hot key with hundreds of rows
arrives as one oversized batch — exactly what stresses a static memory slice.
"""

from __future__ import annotations

import random
from typing import Dict, Iterable, List, Tuple

Row = Tuple[str, int]


def _rows_from_counts(counts: Dict[str, int], seed: str) -> List[Row]:
    if any(c < 0 for c in counts.values()):
        raise ValueError("group counts must be >= 0")
    rng = random.Random(seed)
    rows: List[Row] = []
    for key in sorted(counts):
        for _ in range(counts[key]):
            rows.append((key, rng.randrange(1 << 20)))
    return rows


def grouped_rows(groups: Dict[str, int], *, value_seed: str = "g") -> List[Row]:
    """Rows sorted by key, one contiguous run per key."""
    return _rows_from_counts(dict(groups), f"pointwise:{value_seed}")


def make_rows(
    n: int,
    *,
    skew: float = 0.0,
    hot_keys: int = 0,
    key_prefix: str = "k",
    value_seed: int = 0,
) -> List[Row]:
    """`n` rows; a `skew` fraction lands on the first `hot_keys` keys.

    With skew=0 keys spread over `max(hot_keys + 1, n // 8)` distinct values.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    if not 0.0 <= skew <= 1.0:
        raise ValueError("skew must be in [0, 1]")
    if skew > 0.0 and hot_keys <= 0:
        raise ValueError("hot_keys must be > 0 when skew > 0")
    rng = random.Random(f"pointwise:make:{key_prefix}:{n}:{skew}:{hot_keys}:{value_seed}")
    cold_keys = max(hot_keys + 1, n // 8)
    counts: Dict[str, int] = {}
    n_hot = int(n * skew)
    for i in range(n):
        idx = rng.randrange(hot_keys) if i < n_hot else rng.randrange(hot_keys, cold_keys)
        key = f"{key_prefix}{idx:05d}"
        counts[key] = counts.get(key, 0) + 1
    return _rows_from_counts(counts, f"pointwise:values:{key_prefix}:{value_seed}")


def two_streams(
    left_groups: Dict[str, int],
    right_groups: Dict[str, int],
) -> Tuple[List[Row], List[Row]]:
    """Two grouped streams over the same key namespace (so a join can match)."""
    return (
        grouped_rows(left_groups, value_seed="left"),
        grouped_rows(right_groups, value_seed="right"),
    )


def reference_sums(rows: Iterable[Row]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for key, value in rows:
        out[key] = out.get(key, 0) + value
    return out


__all__ = ["Row", "grouped_rows", "make_rows", "two_streams", "reference_sums"]
