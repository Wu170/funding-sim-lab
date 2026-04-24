"""Continuous shadow runner.

Orchestrates the full paper-execution loop without placing real orders:

  1. Call ``run_monitor_iteration`` to capture fresh opportunity snapshots.
  2. Call ``open_from_opportunity_snapshots`` (with risk controls) to open
     new paper positions where eligible.
  3. Call ``advance_paper_positions`` to close positions that have passed
     their funding deadline.
  4. Return a per-iteration summary dict.

The caller (CLI) owns the sleep / stop logic.  All state is persisted in
SQLite; the runner is therefore stateless and restartable.

Risk controls applied every iteration
--------------------------------------
- **Cooldown** – if a combo (symbol, long_ex, short_ex) already has an open
  position, no second position is opened.
- **max_open_positions** – global cap on concurrent open paper positions.
- **min_depth_adjusted_pnl_bps** – minimum depth-adjusted PnL required to
  open.  Snapshots below the threshold are skipped.
- **Tier filter** – only tiers listed in ``allowed_tiers`` may open.
"""
from __future__ import annotations

import json
import statistics
from datetime import datetime, timedelta, timezone
from typing import Sequence

from funding_sim_lab.monitor.shortlist import run_monitor_iteration
from funding_sim_lab.paper.engine import (
    advance_paper_positions,
    open_from_opportunity_snapshots,
)
from funding_sim_lab.storage.repository import (
    fetch_open_paper_positions,
    fetch_paper_positions,
    paper_position_report as _repo_report,
)
from funding_sim_lab.storage.schema import init_db


# ---------------------------------------------------------------------------
# Single iteration
# ---------------------------------------------------------------------------


def run_shadow_iteration(
    db_url: str,
    symbols: list[str],
    pairs: list[tuple[str, str]],
    allowed_tiers: Sequence[str] = ("A", "B"),
    notional: float = 5000.0,
    levels: int = 15,
    max_open_positions: int | None = None,
    min_depth_adjusted_pnl_bps: float | None = None,
    connectors: dict | None = None,
    iteration_index: int = 0,
) -> dict:
    """Run one pass of: monitor → open → step.

    Returns a summary dict suitable for JSON serialisation.
    """
    init_db(db_url)

    # 1. Monitor: fetch live orderbook depth + funding rates
    monitor_result = run_monitor_iteration(
        db_url=db_url,
        symbols=symbols,
        pairs=pairs,
        notional=notional,
        levels=levels,
        connectors=connectors,
    )

    # 2. Open: create new paper positions respecting risk controls
    open_result = open_from_opportunity_snapshots(
        db_url=db_url,
        symbols=symbols,
        pairs=pairs,
        allowed_tiers=allowed_tiers,
        notional=notional,
        max_open_positions=max_open_positions,
        min_depth_adjusted_pnl_bps=min_depth_adjusted_pnl_bps,
    )

    # 3. Step: close positions past their funding deadline
    step_result = advance_paper_positions(db_url)

    # Snapshot current state for the summary
    open_positions = fetch_open_paper_positions(db_url)
    closed_positions = fetch_paper_positions(db_url, status="closed", limit=1000)
    closed_pnl = [
        float(p["realized_net_pnl_bps"])
        for p in closed_positions
        if p["realized_net_pnl_bps"] is not None
    ]

    return {
        "iteration": iteration_index,
        "ts": datetime.now(timezone.utc).isoformat(),
        "monitor": {
            "combos_evaluated": monitor_result.get("combos_evaluated", 0),
            "combos_feasible": monitor_result.get("combos_feasible", 0),
            "tier_a": monitor_result.get("tier_a", 0),
            "tier_b": monitor_result.get("tier_b", 0),
        },
        "opened": open_result["opened"],
        "skipped_cooldown": open_result.get("skipped_cooldown", 0),
        "skipped_tier": open_result.get("skipped_tier", 0),
        "skipped_max_positions": open_result.get("skipped_max_positions", 0),
        "skipped_min_pnl": open_result.get("skipped_min_pnl", 0),
        "closed_this_step": step_result["closed"],
        "open_positions_count": len(open_positions),
        "total_closed": len(closed_positions),
        "realized_pnl_so_far": {
            "count": len(closed_pnl),
            "total_bps": round(sum(closed_pnl), 4) if closed_pnl else None,
            "avg_bps": round(sum(closed_pnl) / len(closed_pnl), 4) if closed_pnl else None,
            "win_rate": round(
                sum(1 for v in closed_pnl if v > 0) / len(closed_pnl), 4
            ) if closed_pnl else None,
        },
    }


# ---------------------------------------------------------------------------
# Multi-iteration loop (called by CLI)
# ---------------------------------------------------------------------------


def run_shadow_loop(
    db_url: str,
    symbols: list[str],
    pairs: list[tuple[str, str]],
    allowed_tiers: Sequence[str] = ("A", "B"),
    notional: float = 5000.0,
    levels: int = 15,
    poll_seconds: float = 30.0,
    iterations: int = 100,
    max_open_positions: int | None = None,
    min_depth_adjusted_pnl_bps: float | None = None,
    connectors: dict | None = None,
    on_iteration: object | None = None,
) -> list[dict]:
    """Run ``iterations`` passes of the shadow loop.

    Parameters
    ----------
    on_iteration:
        Optional callable ``(iteration_summary: dict) -> None`` invoked after
        each iteration.  The CLI uses this to print JSON lines.  The sleep
        between iterations also happens here; pass ``poll_seconds=0`` to
        disable waits (useful in tests).

    Returns
    -------
    list[dict]
        All iteration summary dicts (newest last).
    """
    import time

    init_db(db_url)
    summaries: list[dict] = []

    for i in range(iterations):
        summary = run_shadow_iteration(
            db_url=db_url,
            symbols=symbols,
            pairs=pairs,
            allowed_tiers=allowed_tiers,
            notional=notional,
            levels=levels,
            max_open_positions=max_open_positions,
            min_depth_adjusted_pnl_bps=min_depth_adjusted_pnl_bps,
            connectors=connectors,
            iteration_index=i + 1,
        )
        summaries.append(summary)
        if on_iteration is not None:
            on_iteration(summary)
        if i < iterations - 1 and poll_seconds > 0:
            time.sleep(poll_seconds)

    return summaries


# ---------------------------------------------------------------------------
# shadow_status
# ---------------------------------------------------------------------------


def shadow_status(db_url: str) -> dict:
    """Return current shadow execution status.

    Includes:
    - open positions (with time until funding deadline)
    - positions closing within the next hour (imminent)
    - recently closed positions (last 10)
    - cumulative realized PnL summary
    """
    init_db(db_url)
    now = datetime.now(timezone.utc)

    open_positions = fetch_open_paper_positions(db_url)
    recent_closed = fetch_paper_positions(db_url, status="closed", limit=10)
    all_closed = fetch_paper_positions(db_url, status="closed", limit=10000)

    closed_pnl = [
        float(p["realized_net_pnl_bps"])
        for p in all_closed
        if p["realized_net_pnl_bps"] is not None
    ]

    # Annotate open positions with time_until_funding_hours
    open_with_eta: list[dict] = []
    imminent: list[dict] = []
    for pos in open_positions:
        nf = pos.get("expected_next_funding_at")
        eta_hours = None
        if nf:
            try:
                nf_dt = datetime.fromisoformat(nf)
                if nf_dt.tzinfo is None:
                    nf_dt = nf_dt.replace(tzinfo=timezone.utc)
                eta_hours = round((nf_dt - now).total_seconds() / 3600, 2)
            except ValueError:
                pass
        annotated = {**pos, "time_until_funding_hours": eta_hours}
        open_with_eta.append(annotated)
        if eta_hours is not None and eta_hours <= 1.0:
            imminent.append(annotated)

    return {
        "ts": now.isoformat(),
        "open_positions_count": len(open_positions),
        "imminent_settlements": imminent,
        "recent_closed": recent_closed,
        "cumulative_realized_pnl": {
            "count": len(closed_pnl),
            "total_bps": round(sum(closed_pnl), 4) if closed_pnl else None,
            "avg_bps": round(sum(closed_pnl) / len(closed_pnl), 4) if closed_pnl else None,
            "median_bps": (
                round(statistics.median(closed_pnl), 4) if closed_pnl else None
            ),
            "win_rate": round(
                sum(1 for v in closed_pnl if v > 0) / len(closed_pnl), 4
            ) if closed_pnl else None,
        },
        "open_positions": open_with_eta,
    }


# ---------------------------------------------------------------------------
# shadow_report
# ---------------------------------------------------------------------------


def shadow_report(
    db_url: str,
    symbol: str | None = None,
    pair: str | None = None,
) -> dict:
    """Full aggregate shadow report.

    Thin wrapper over ``paper_position_report`` with additional analysis:
    - which combos should be kept (win_rate ≥ 0.6 AND avg_pnl_bps > 0)
    - which combos should be downgraded (win_rate < 0.5 OR avg_pnl_bps ≤ 0)
    - expected vs realized delta (positive = realized < expected)
    """
    init_db(db_url)
    base = _repo_report(db_url, symbol=symbol, pair=pair)

    # Annotate by_combo with recommendation
    for combo in base.get("by_combo", []):
        wr = combo.get("win_rate")
        avg = combo.get("avg_pnl_bps")
        if wr is None or avg is None:
            combo["recommendation"] = "insufficient_data"
        elif wr >= 0.6 and avg > 0:
            combo["recommendation"] = "keep"
        elif wr < 0.5 or avg <= 0:
            combo["recommendation"] = "downgrade"
        else:
            combo["recommendation"] = "watch"

    return base
