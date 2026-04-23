"""Cost model: turn a :class:`CostProfile` plus trade context into
numerical costs.

Semantics
---------

A pair trade has two legs (long venue + short venue). A round trip
consists of **one entry** (open both legs) plus **one exit** (close both
legs). Fees are paid per leg per action, so total fee = ``2 * (fee_long
+ fee_short)`` in bps of notional.

Spread cost is modelled separately: on each leg we cross *half* the
bid-ask spread on entry and another half on exit, giving a round-trip
spread cost of ``(spread_long + spread_short) / 2`` in bps of notional
(i.e. the **average** snapshot spread).

Slippage is modelled with a square-root impact formula::

    size_factor = 1 + alpha * sqrt( (notional / min(volume_24h)) * 1e4 )
    slippage_bps_total = base_slippage_bps * size_factor * 2   # entry + exit

When ``alpha == 0`` (naive profile) slippage is identically zero. When
either side's volume is missing or non-positive we fall back to
``base_slippage_bps * 2`` (no size multiplier).

Fee-per-side is a maker/taker blend::

    fee_bps(side) = maker_fraction * maker(side) + (1 - maker_fraction) * taker(side)

All cost components scale linearly with ``notional``. Holding cycles do
**not** affect cost (fees and spread are paid once per round trip) — the
holding horizon only affects funding PnL upstream.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from funding_sim_lab.costs.profiles import CostProfile


COST_MODEL_VERSION = "v1"


@dataclass(frozen=True)
class TradeCost:
    """Itemised round-trip cost in dollars (same unit as notional)."""

    entry_fee: float
    exit_fee: float
    spread_cost: float
    slippage_cost: float
    total_cost: float
    fee_long_bps: float
    fee_short_bps: float
    slippage_bps_total: float
    spread_bps_total: float

    def to_dict(self) -> dict:
        return asdict(self)


def _side_fee_bps(profile: CostProfile, exchange: str) -> float:
    taker = profile.taker_fee_bps.get(exchange, profile.default_taker_fee_bps)
    maker = profile.maker_fee_bps.get(exchange, profile.default_maker_fee_bps)
    return profile.maker_fraction * maker + (1.0 - profile.maker_fraction) * taker


def _safe_float(x, default: float = 0.0) -> float:
    try:
        v = float(x) if x is not None else default
    except (TypeError, ValueError):
        return default
    if math.isnan(v) or math.isinf(v):
        return default
    return v


def _avg_spread_bps(spread_long, spread_short) -> float:
    """Average of the two snapshot spreads, with graceful None handling.

    If both are missing we return 0.0 — the profile's slippage term is
    expected to absorb unknown liquidity risk in that case.
    """
    sl = _safe_float(spread_long, default=0.0)
    ss = _safe_float(spread_short, default=0.0)
    # If only one side is known, use it directly rather than halving.
    if spread_long is None and spread_short is None:
        return 0.0
    if spread_long is None:
        return ss
    if spread_short is None:
        return sl
    return (sl + ss) / 2.0


def _size_factor(
    profile: CostProfile, notional: float, volume_long, volume_short
) -> float:
    if profile.slippage_alpha <= 0:
        return 1.0
    vl = _safe_float(volume_long, default=0.0)
    vs = _safe_float(volume_short, default=0.0)
    positives = [v for v in (vl, vs) if v > 0]
    if not positives:
        return 1.0
    min_vol = min(positives)
    # share of 24h dollar-volume consumed by this notional, scaled to bps.
    share_bps = (notional / min_vol) * 1e4
    if share_bps <= 0:
        return 1.0
    return 1.0 + profile.slippage_alpha * math.sqrt(share_bps)


def compute_trade_cost(
    profile: CostProfile,
    long_exchange: str,
    short_exchange: str,
    notional: float,
    spread_bps_long: float | None = None,
    spread_bps_short: float | None = None,
    volume_long: float | None = None,
    volume_short: float | None = None,
) -> TradeCost:
    """Compute the round-trip cost for a (long, short) pair trade.

    All bps arguments are in **basis points of notional** as they appear
    on ``market_snapshots``. Returns a :class:`TradeCost` in dollars.
    """
    if notional <= 0:
        return TradeCost(
            entry_fee=0.0,
            exit_fee=0.0,
            spread_cost=0.0,
            slippage_cost=0.0,
            total_cost=0.0,
            fee_long_bps=0.0,
            fee_short_bps=0.0,
            slippage_bps_total=0.0,
            spread_bps_total=0.0,
        )

    fee_long_bps = _side_fee_bps(profile, long_exchange)
    fee_short_bps = _side_fee_bps(profile, short_exchange)
    per_action_fee_bps = fee_long_bps + fee_short_bps
    entry_fee = notional * per_action_fee_bps / 10_000.0
    exit_fee = entry_fee

    avg_spread_bps = _avg_spread_bps(spread_bps_long, spread_bps_short)
    spread_cost = notional * avg_spread_bps / 10_000.0

    size_factor = _size_factor(profile, notional, volume_long, volume_short)
    slippage_bps_total = profile.base_slippage_bps * size_factor * 2.0
    slippage_cost = notional * slippage_bps_total / 10_000.0

    total_cost = entry_fee + exit_fee + spread_cost + slippage_cost
    return TradeCost(
        entry_fee=round(entry_fee, 6),
        exit_fee=round(exit_fee, 6),
        spread_cost=round(spread_cost, 6),
        slippage_cost=round(slippage_cost, 6),
        total_cost=round(total_cost, 6),
        fee_long_bps=round(fee_long_bps, 6),
        fee_short_bps=round(fee_short_bps, 6),
        slippage_bps_total=round(slippage_bps_total, 6),
        spread_bps_total=round(avg_spread_bps, 6),
    )
