"""Depth-aware slippage estimator.

Given an L2 order-book snapshot and a target notional, compute:
  - how much of the notional is executable at the top N levels
  - the expected fill price (volume-weighted average price, VWAP)
  - slippage vs the best-bid/ask
  - spread cost
  - whether the depth is sufficient for the target notional

The model is intentionally *simple and transparent*:

1. Walk the book level-by-level.
2. Fill each level in full until the target notional is exhausted.
3. Partial fills at the last touched level are allowed.
4. slippage_bps = (vwap / best_price - 1) * 10_000 * direction

This answers "can we enter a $5k / $10k / $20k position on this pair
without moving the book significantly?" which is the key shortlist
validation question.

No complex market-impact models, no square-root impact — just the raw
order-book walk. For shortlist feasibility checks this is sufficient.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class DepthFillResult:
    """Result of a single-side depth fill simulation."""

    exchange: str
    venue_symbol: str
    side: Literal["buy", "sell"]
    target_notional: float

    # Output
    executable_notional: float  # how much we could actually fill
    expected_fill_price: float | None  # VWAP across filled levels
    slippage_bps: float | None  # vs best price; positive = worse fill
    spread_cost_bps: float | None  # half-spread in bps (ask - mid) or (mid - bid)
    insufficient_depth: bool  # True when executable_notional < target_notional

    # Depth consumed summary
    levels_consumed: int
    depth_top1_notional: float | None  # total notional at level 1 only
    depth_top5_notional: float | None
    depth_top10_notional: float | None


def _side_levels(
    snapshot_bids: list[list[float]],
    snapshot_asks: list[list[float]],
    side: Literal["buy", "sell"],
) -> list[list[float]]:
    """Return price levels for the relevant side.

    Buying hits the ask side (ascending prices).
    Selling hits the bid side (descending prices).
    """
    if side == "buy":
        return snapshot_asks
    return snapshot_bids


def _cumulative_notional(levels: list[list[float]], max_levels: int) -> float | None:
    """Sum price*qty across the first ``max_levels`` levels."""
    if not levels:
        return None
    total = 0.0
    for price, qty in levels[:max_levels]:
        total += price * qty
    return round(total, 4)


def simulate_fill(
    exchange: str,
    venue_symbol: str,
    side: Literal["buy", "sell"],
    target_notional: float,
    bids: list[list[float]],
    asks: list[list[float]],
) -> DepthFillResult:
    """Simulate filling ``target_notional`` USD against the given book.

    Parameters
    ----------
    exchange, venue_symbol:
        Identifiers carried through to the result for reporting.
    side:
        ``"buy"`` consumes ask levels; ``"sell"`` consumes bid levels.
    target_notional:
        Size to fill in USD (notional = price * qty per level).
    bids, asks:
        Lists of ``[price, qty]`` best-first (highest bid, lowest ask).
    """
    levels = _side_levels(bids, asks, side)

    # Pre-compute aggregated depth at top-1/5/10 for reporting
    depth_top1 = _cumulative_notional(levels, 1)
    depth_top5 = _cumulative_notional(levels, 5)
    depth_top10 = _cumulative_notional(levels, 10)

    best_bid = bids[0][0] if bids else None
    best_ask = asks[0][0] if asks else None

    # Spread cost (half-spread in bps)
    spread_cost_bps: float | None = None
    if best_bid is not None and best_ask is not None and best_bid > 0:
        mid = (best_bid + best_ask) / 2.0
        half_spread = (best_ask - best_bid) / 2.0
        spread_cost_bps = round(half_spread / mid * 10_000, 4) if mid > 0 else None

    # Best price for slippage reference
    best_price = best_ask if side == "buy" else best_bid

    if not levels or target_notional <= 0:
        return DepthFillResult(
            exchange=exchange,
            venue_symbol=venue_symbol,
            side=side,
            target_notional=target_notional,
            executable_notional=0.0,
            expected_fill_price=best_price,
            slippage_bps=0.0,
            spread_cost_bps=spread_cost_bps,
            insufficient_depth=(target_notional > 0),
            levels_consumed=0,
            depth_top1_notional=depth_top1,
            depth_top5_notional=depth_top5,
            depth_top10_notional=depth_top10,
        )

    # Walk the book
    remaining = target_notional
    filled_notional = 0.0
    weighted_price_sum = 0.0  # sum of (fill_notional * price) for VWAP
    levels_touched = 0

    for price, qty in levels:
        if remaining <= 0:
            break
        level_notional = price * qty
        fill_this_level = min(level_notional, remaining)
        # qty actually filled at this level (partial OK)
        fill_qty = fill_this_level / price if price > 0 else 0.0
        filled_notional += fill_this_level
        weighted_price_sum += fill_qty * price
        remaining -= fill_this_level
        levels_touched += 1

    total_qty = weighted_price_sum / filled_notional if filled_notional > 0 else None
    # VWAP = total_fill_notional / total_qty = weighted_price_sum / total_qty_sum
    # which simplifies to: filled_notional / sum_qty
    total_qty_filled = filled_notional / (weighted_price_sum / filled_notional) if (
        filled_notional > 0 and weighted_price_sum > 0
    ) else None
    vwap = (weighted_price_sum / total_qty_filled) if (
        total_qty_filled is not None and total_qty_filled > 0
    ) else None

    # Recompute VWAP properly: vwap = sum(price * qty_fill) / sum(qty_fill)
    # which equals filled_notional / sum_qty  — let me redo cleanly
    sum_qty_filled = 0.0
    sum_notional = 0.0
    remaining2 = target_notional
    for price, qty in levels:
        if remaining2 <= 0:
            break
        level_notional = price * qty
        fill_this = min(level_notional, remaining2)
        fill_qty2 = fill_this / price if price > 0 else 0.0
        sum_qty_filled += fill_qty2
        sum_notional += fill_this
        remaining2 -= fill_this

    vwap = (sum_notional / sum_qty_filled) if sum_qty_filled > 0 else best_price

    slippage_bps: float | None = None
    if vwap is not None and best_price is not None and best_price > 0:
        # buy: vwap > best_ask means we paid more → positive slippage (worse)
        # sell: vwap < best_bid means we received less → positive slippage
        if side == "buy":
            slippage_bps = round((vwap / best_price - 1.0) * 10_000, 4)
        else:
            slippage_bps = round((1.0 - vwap / best_price) * 10_000, 4)

    insufficient = sum_notional < target_notional * 0.999  # 0.1% tolerance

    return DepthFillResult(
        exchange=exchange,
        venue_symbol=venue_symbol,
        side=side,
        target_notional=target_notional,
        executable_notional=round(sum_notional, 4),
        expected_fill_price=round(vwap, 8) if vwap else None,
        slippage_bps=slippage_bps,
        spread_cost_bps=spread_cost_bps,
        insufficient_depth=insufficient,
        levels_consumed=levels_touched,
        depth_top1_notional=depth_top1,
        depth_top5_notional=depth_top5,
        depth_top10_notional=depth_top10,
    )


def evaluate_pair_depth(
    long_exchange: str,
    long_venue_symbol: str,
    long_bids: list[list[float]],
    long_asks: list[list[float]],
    short_exchange: str,
    short_venue_symbol: str,
    short_bids: list[list[float]],
    short_asks: list[list[float]],
    target_notional: float = 10_000.0,
    funding_edge_bps: float | None = None,
) -> dict:
    """Evaluate depth feasibility for a funding-arb pair.

    The strategy is:
      - **Long leg**: buy on the long exchange → hits asks
      - **Short leg**: sell on the short exchange → hits bids

    Returns a combined summary dict suitable for JSON output.
    """
    long_fill = simulate_fill(
        long_exchange, long_venue_symbol, "buy",
        target_notional, long_bids, long_asks,
    )
    short_fill = simulate_fill(
        short_exchange, short_venue_symbol, "sell",
        target_notional, short_bids, short_asks,
    )

    total_slippage_bps = (
        (long_fill.slippage_bps or 0.0) + (short_fill.slippage_bps or 0.0)
    )
    total_spread_bps = (
        (long_fill.spread_cost_bps or 0.0) + (short_fill.spread_cost_bps or 0.0)
    )
    total_entry_cost_bps = total_slippage_bps + total_spread_bps
    depth_feasible = (
        not long_fill.insufficient_depth and not short_fill.insufficient_depth
    )

    # Compute infeasibility reason for easy diagnosis
    infeasibility_reason: str | None = None
    if not depth_feasible:
        long_empty = not long_asks
        short_empty = not short_bids
        long_insuf = long_fill.insufficient_depth
        short_insuf = short_fill.insufficient_depth
        if long_empty and short_empty:
            infeasibility_reason = "empty_orderbook_both_legs"
        elif long_empty:
            infeasibility_reason = "empty_long_orderbook"
        elif short_empty:
            infeasibility_reason = "empty_short_orderbook"
        elif long_insuf and short_insuf:
            infeasibility_reason = "insufficient_depth_both_legs"
        elif long_insuf:
            infeasibility_reason = "insufficient_long_depth"
        else:
            infeasibility_reason = "insufficient_short_depth"

    # Depth-adjusted expected pnl (rough estimate):
    # funding_edge_bps minus all entry costs (one-way, so we multiply edge by
    # the number of cycles we hold, but here we just show per-cycle estimate)
    depth_adjusted_pnl_bps: float | None = None
    if funding_edge_bps is not None:
        depth_adjusted_pnl_bps = round(funding_edge_bps - total_entry_cost_bps, 4)

    return {
        "long_exchange": long_exchange,
        "long_venue_symbol": long_venue_symbol,
        "short_exchange": short_exchange,
        "short_venue_symbol": short_venue_symbol,
        "target_notional": target_notional,
        "depth_feasible": depth_feasible,
        "infeasibility_reason": infeasibility_reason,
        "funding_edge_bps": funding_edge_bps,
        "total_entry_cost_bps": round(total_entry_cost_bps, 4),
        "depth_adjusted_pnl_bps": depth_adjusted_pnl_bps,
        "long_leg": {
            "slippage_bps": long_fill.slippage_bps,
            "spread_cost_bps": long_fill.spread_cost_bps,
            "executable_notional": long_fill.executable_notional,
            "insufficient_depth": long_fill.insufficient_depth,
            "levels_consumed": long_fill.levels_consumed,
            "depth_top1_notional": long_fill.depth_top1_notional,
            "depth_top5_notional": long_fill.depth_top5_notional,
            "depth_top10_notional": long_fill.depth_top10_notional,
        },
        "short_leg": {
            "slippage_bps": short_fill.slippage_bps,
            "spread_cost_bps": short_fill.spread_cost_bps,
            "executable_notional": short_fill.executable_notional,
            "insufficient_depth": short_fill.insufficient_depth,
            "levels_consumed": short_fill.levels_consumed,
            "depth_top1_notional": short_fill.depth_top1_notional,
            "depth_top5_notional": short_fill.depth_top5_notional,
            "depth_top10_notional": short_fill.depth_top10_notional,
        },
    }
