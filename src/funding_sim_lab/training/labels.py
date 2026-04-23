"""Future-looking label construction.

Simplified delta-neutral accounting, unified direction:

    per_cycle_pnl[k] = notional * (funding_rate_short[t_k] - funding_rate_long[t_k])
                     = notional * funding_edge[t_k]

    net_pnl_over_k_cycles = sum(per_cycle_pnl[1..k])
                            - notional * spread_cost_bps_est / 10_000

Cost is applied *once* (round-trip) regardless of holding horizon.
If a required future snapshot is missing (or outside alignment tolerance)
for any cycle up to horizon k, that horizon's label is `None`.

Future snapshots are resolved through a `lookup(canonical, exchange, target_ts)`
callable so the caller controls the alignment policy (exact vs. nearest within
tolerance). A legacy dict keyed by `(ts_iso, canonical, exchange)` is still
accepted for backwards compatibility.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable

from funding_sim_lab.training.features import NOTIONAL


LOOKAHEAD_HORIZONS: tuple[int, ...] = (1, 2, 3, 4)


def _parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def _cycle_hours(feature: dict) -> int:
    return int(
        min(
            feature.get("funding_interval_hours_long", 8),
            feature.get("funding_interval_hours_short", 8),
        )
        or 8
    )


LookupFn = Callable[[str, str, datetime], "dict | None"]


def _as_lookup(snapshot_index) -> LookupFn:
    """Normalize legacy exact dict or callable into a unified lookup fn."""
    if callable(snapshot_index):
        return snapshot_index

    def _exact(canonical: str, exchange: str, target: datetime) -> dict | None:
        return snapshot_index.get((target.isoformat(), canonical, exchange))

    return _exact


def compute_labels(
    feature: dict,
    snapshot_index,
    horizons: tuple[int, ...] = LOOKAHEAD_HORIZONS,
) -> dict:
    """Compute per-horizon labels.

    `snapshot_index` is either a callable `(canonical, exchange, ts) -> row|None`
    or a legacy exact dict keyed by `(ts_iso, canonical, exchange)`.
    """
    lookup = _as_lookup(snapshot_index)
    base_ts = _parse_ts(feature["ts"])
    cycle_h = _cycle_hours(feature)
    canonical = feature["canonical_symbol"]
    long_ex = feature["long_exchange"]
    short_ex = feature["short_exchange"]
    cost = NOTIONAL * float(feature["spread_cost_bps_est"]) / 10_000.0

    cumulative_funding_pnl = 0.0
    net_pnl_by_horizon: dict[int, float | None] = {h: None for h in horizons}
    missing = False
    for k in range(1, max(horizons) + 1):
        future_ts = base_ts + timedelta(hours=cycle_h * k)
        long_fut = lookup(canonical, long_ex, future_ts)
        short_fut = lookup(canonical, short_ex, future_ts)
        if long_fut is None or short_fut is None:
            missing = True
        if not missing:
            per_cycle = NOTIONAL * (
                float(short_fut["funding_rate"]) - float(long_fut["funding_rate"])
            )
            cumulative_funding_pnl += per_cycle
            if k in net_pnl_by_horizon:
                net_pnl_by_horizon[k] = round(cumulative_funding_pnl - cost, 6)

    labels: dict = {}
    for h in horizons:
        pnl = net_pnl_by_horizon[h]
        labels[f"label_net_pnl_{h}_cycle" if h == 1 else f"label_net_pnl_{h}_cycles"] = pnl
        labels[
            f"label_positive_{h}_cycle" if h == 1 else f"label_positive_{h}_cycles"
        ] = (None if pnl is None else int(pnl > 0))

    valid = [
        (h, net_pnl_by_horizon[h])
        for h in horizons
        if net_pnl_by_horizon[h] is not None
    ]
    labels["label_best_holding_cycles"] = (
        max(valid, key=lambda x: x[1])[0] if valid else None
    )
    filled = sum(1 for h in horizons if net_pnl_by_horizon[h] is not None)
    labels["data_quality_score"] = round(filled / len(horizons), 4) if horizons else 0.0
    return labels
