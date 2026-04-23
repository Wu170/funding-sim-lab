"""Future-looking label construction with pluggable cost model.

Simplified delta-neutral accounting, unified direction:

    per_cycle_pnl[k] = notional * (funding_rate_short[t_k] - funding_rate_long[t_k])
                     = notional * funding_edge[t_k]

    net_pnl_over_k_cycles = sum(per_cycle_pnl[1..k]) - total_trade_cost

``total_trade_cost`` is produced by :mod:`funding_sim_lab.costs` given the
active :class:`CostProfile`, notional, snapshot spread and 24h volumes.
Cost is applied *once* (round-trip) regardless of holding horizon.

If a required future snapshot is missing (or outside alignment tolerance)
for any cycle up to horizon k, that horizon's label is ``None``.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable

from funding_sim_lab.costs import (
    COST_MODEL_VERSION,
    CostProfile,
    compute_trade_cost,
    get_profile,
)
from funding_sim_lab.costs.profiles import DEFAULT_PROFILE_NAME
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


def _resolve_profile(cost_profile):
    if isinstance(cost_profile, CostProfile):
        return cost_profile
    return get_profile(cost_profile or DEFAULT_PROFILE_NAME)


def compute_labels(
    feature: dict,
    snapshot_index,
    horizons: tuple[int, ...] = LOOKAHEAD_HORIZONS,
    cost_profile=None,
    notional: float = NOTIONAL,
    long_snapshot: dict | None = None,
    short_snapshot: dict | None = None,
) -> dict:
    """Compute per-horizon labels against a given cost profile."""
    lookup = _as_lookup(snapshot_index)
    profile = _resolve_profile(cost_profile)
    base_ts = _parse_ts(feature["ts"])
    cycle_h = _cycle_hours(feature)
    canonical = feature["canonical_symbol"]
    long_ex = feature["long_exchange"]
    short_ex = feature["short_exchange"]

    spread_long_bps = (
        float(long_snapshot.get("bid_ask_spread_bps"))
        if long_snapshot and long_snapshot.get("bid_ask_spread_bps") is not None
        else None
    )
    spread_short_bps = (
        float(short_snapshot.get("bid_ask_spread_bps"))
        if short_snapshot and short_snapshot.get("bid_ask_spread_bps") is not None
        else None
    )
    volume_long = (
        float(long_snapshot.get("volume_24h") or 0.0)
        if long_snapshot
        else float(feature.get("volume_24h_long") or 0.0)
    )
    volume_short = (
        float(short_snapshot.get("volume_24h") or 0.0)
        if short_snapshot
        else float(feature.get("volume_24h_short") or 0.0)
    )

    trade_cost = compute_trade_cost(
        profile=profile,
        long_exchange=long_ex,
        short_exchange=short_ex,
        notional=notional,
        spread_bps_long=spread_long_bps,
        spread_bps_short=spread_short_bps,
        volume_long=volume_long,
        volume_short=volume_short,
    )
    cost_dollars = trade_cost.total_cost

    cumulative_funding_pnl = 0.0
    net_pnl_by_horizon: dict[int, float | None] = {h: None for h in horizons}
    funding_pnl_by_horizon: dict[int, float | None] = {h: None for h in horizons}
    missing = False
    for k in range(1, max(horizons) + 1):
        future_ts = base_ts + timedelta(hours=cycle_h * k)
        long_fut = lookup(canonical, long_ex, future_ts)
        short_fut = lookup(canonical, short_ex, future_ts)
        if long_fut is None or short_fut is None:
            missing = True
        if not missing:
            per_cycle = notional * (
                float(short_fut["funding_rate"]) - float(long_fut["funding_rate"])
            )
            cumulative_funding_pnl += per_cycle
            if k in net_pnl_by_horizon:
                net_pnl_by_horizon[k] = round(cumulative_funding_pnl - cost_dollars, 6)
                funding_pnl_by_horizon[k] = round(cumulative_funding_pnl, 6)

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

    # Cost metadata — written once per sample.
    labels["label_cost_profile"] = profile.name
    labels["label_cost_version"] = COST_MODEL_VERSION
    labels["label_notional"] = round(float(notional), 6)
    labels["label_total_cost"] = round(float(cost_dollars), 6)
    # Funding-only PnL at each horizon: useful for cross-profile comparison
    # because cost can be recomputed as (net - funding) == -cost trivially.
    for h in horizons:
        key = (
            f"label_funding_pnl_{h}_cycle"
            if h == 1
            else f"label_funding_pnl_{h}_cycles"
        )
        labels[key] = funding_pnl_by_horizon[h]
    return labels
