"""Time-alignment helpers for cross-exchange snapshots.

Real exchanges publish funding/mark ticks on slightly different timelines.
This module abstracts the `"snapshot at approximately time T from venue X"`
lookup so feature construction and label look-ahead are robust to minor
timing drift, while preserving exact-match behaviour when tolerance=0.
"""
from __future__ import annotations

from bisect import bisect_left
from datetime import datetime
from typing import Callable, Iterable


def parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


NearestIndex = dict[tuple[str, str], list[tuple[datetime, dict]]]
"""{(canonical_symbol, exchange) -> sorted list of (ts, row)}"""


def build_nearest_index(rows: Iterable[dict]) -> NearestIndex:
    idx: NearestIndex = {}
    for r in rows:
        key = (r["canonical_symbol"], r["exchange"])
        idx.setdefault(key, []).append((parse_ts(r["ts"]), r))
    for key in idx:
        idx[key].sort(key=lambda x: x[0])
    return idx


def find_nearest(
    index: NearestIndex,
    canonical_symbol: str,
    exchange: str,
    target_ts: datetime,
    tolerance_seconds: int,
) -> tuple[dict | None, float | None]:
    """Return (row, abs_dt_seconds) for the snapshot closest to target_ts.

    Returns (None, None) if no snapshot falls inside the tolerance window.
    With `tolerance_seconds=0`, only exact-match timestamps will return a row.
    """
    arr = index.get((canonical_symbol, exchange))
    if not arr:
        return None, None
    times = [t for t, _ in arr]
    i = bisect_left(times, target_ts)
    candidates: list[tuple[datetime, dict]] = []
    if i < len(arr):
        candidates.append(arr[i])
    if i > 0:
        candidates.append(arr[i - 1])
    best_row: dict | None = None
    best_dt: float | None = None
    for t, row in candidates:
        dt = abs((t - target_ts).total_seconds())
        if dt <= tolerance_seconds and (best_dt is None or dt < best_dt):
            best_row, best_dt = row, dt
    return best_row, best_dt


def make_nearest_lookup(
    index: NearestIndex, tolerance_seconds: int
) -> Callable[[str, str, datetime], dict | None]:
    """Curry a `(canonical, exchange, ts) -> row|None` function."""

    def _lookup(canonical: str, exchange: str, ts: datetime) -> dict | None:
        row, _ = find_nearest(index, canonical, exchange, ts, tolerance_seconds)
        return row

    return _lookup


def iter_pairs_with_tolerance(
    rows: list[dict], tolerance_seconds: int
) -> Iterable[tuple[dict, dict, float]]:
    """Yield `(long_row, short_row, abs_dt_seconds)` across exchanges per canonical.

    Each snapshot is treated as a long-side anchor; for every other exchange
    the nearest snapshot inside the tolerance window is selected as the short
    side. Both directional orderings are covered because every snapshot in
    the input gets a turn as long-anchor.
    """
    index = build_nearest_index(rows)
    canonicals: dict[str, set[str]] = {}
    for sym, ex in index.keys():
        canonicals.setdefault(sym, set()).add(ex)
    for sym, exchanges in canonicals.items():
        if len(exchanges) < 2:
            continue
        for long_ex in sorted(exchanges):
            for _ts_dt, long_row in index[(sym, long_ex)]:
                target = parse_ts(long_row["ts"])
                for short_ex in sorted(exchanges):
                    if short_ex == long_ex:
                        continue
                    short_row, dt = find_nearest(
                        index, sym, short_ex, target, tolerance_seconds
                    )
                    if short_row is not None:
                        yield long_row, short_row, float(dt or 0.0)
