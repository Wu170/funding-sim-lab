"""Policy calibration report — offline parameter sweep.

Loads existing opportunity_snapshots from the DB, runs
``RuleBasedPolicy`` across a parameter grid without writing anything
to the DB, and computes per-configuration metrics against existing
paper_positions (as a proxy for realized performance).

The sweep is purely offline / read-only — no DB writes occur.
"""

from __future__ import annotations

import statistics
from itertools import product
from typing import Optional

# ---------------------------------------------------------------------------
# Parameter grid
# ---------------------------------------------------------------------------

_MIN_PNL_VALUES = [10.0, 25.0, 50.0, 100.0]
_TOP_K_VALUES = [5, 10, 20]
_TIER_SETS: list[tuple[str, ...]] = [("A",), ("A", "B")]

SWEEP_PARAMS: list[dict] = [
    {"min_pnl": p, "top_k": k, "tiers": t}
    for p, k, t in product(_MIN_PNL_VALUES, _TOP_K_VALUES, _TIER_SETS)
]


def policy_calibration_report(
    db_url: str,
    symbol: Optional[str] = None,
    pair: Optional[str] = None,
) -> dict:
    """Run a parameter sweep over ``RuleBasedPolicy`` and return metrics.

    Parameters
    ----------
    db_url:
        SQLAlchemy DB URL.
    symbol:
        Optional canonical symbol filter.
    pair:
        Optional exchange-pair filter (``"bybit:bitunix"``).

    Returns
    -------
    dict with keys:
        sweep_results (list of per-config dicts, sorted by avg_realized_pnl desc),
        best_config (dict), note (str).
    """
    opps = None
    papers = None

    # --- Deferred imports to avoid circular dependency -----------------------
    from funding_sim_lab.policy.rule_policy import RuleBasedPolicy
    from funding_sim_lab.storage.repository import (
        fetch_opportunity_snapshots,
        fetch_paper_positions,
    )

    opps = fetch_opportunity_snapshots(db_url, symbol=symbol, pair=pair, limit=10_000)
    papers = fetch_paper_positions(db_url, symbol=symbol, pair=pair, limit=10_000)

    # --- Build paper PnL lookup -----------------------------------------------
    paper_pnl_by_combo: dict[tuple[str, str, str], list[float]] = {}
    for p in papers:
        combo = (
            str(p.get("canonical_symbol", "") or ""),
            str(p.get("long_exchange", "") or ""),
            str(p.get("short_exchange", "") or ""),
        )
        pnl_val = p.get("realized_pnl_bps") or p.get("realized_pnl") or 0.0
        try:
            paper_pnl_by_combo.setdefault(combo, []).append(float(pnl_val))
        except (TypeError, ValueError):
            pass

    sweep_results: list[dict] = []

    for params in SWEEP_PARAMS:
        policy = RuleBasedPolicy(
            allowed_tiers=params["tiers"],
            min_depth_adjusted_pnl_bps=params["min_pnl"],
            top_k=params["top_k"],
            recommended_notional=5000.0,
            experiment_name="calibration_sweep",
            run_tag=f"min{params['min_pnl']}_k{params['top_k']}_tiers{''.join(params['tiers'])}",
        )

        decisions = policy.decide(opps)
        candidates_count = len(decisions)

        # Gather realized PnL for each decision's combo
        realized_pnl: list[float] = []
        realized_combos: set[tuple[str, str, str]] = set()
        for d in decisions:
            combo = (d.canonical_symbol, d.long_exchange, d.short_exchange)
            if combo in paper_pnl_by_combo:
                realized_combos.add(combo)
                realized_pnl.extend(paper_pnl_by_combo[combo])

        realization_rate = (
            len(realized_combos) / len(decisions) if decisions else 0.0
        )
        avg_realized_pnl = statistics.mean(realized_pnl) if realized_pnl else None
        median_realized_pnl = statistics.median(realized_pnl) if realized_pnl else None
        win_rate = (
            sum(1 for v in realized_pnl if v > 0) / len(realized_pnl)
            if realized_pnl
            else None
        )

        sweep_results.append(
            {
                "min_pnl_bps": params["min_pnl"],
                "top_k": params["top_k"],
                "tiers": list(params["tiers"]),
                "candidates_count": candidates_count,
                "realization_rate": round(realization_rate, 4),
                "avg_realized_pnl": (
                    round(avg_realized_pnl, 4) if avg_realized_pnl is not None else None
                ),
                "median_realized_pnl": (
                    round(median_realized_pnl, 4) if median_realized_pnl is not None else None
                ),
                "win_rate": round(win_rate, 4) if win_rate is not None else None,
            }
        )

    # Sort by avg_realized_pnl descending (None → last)
    sweep_results.sort(
        key=lambda r: (r["avg_realized_pnl"] is not None, r["avg_realized_pnl"] or 0.0),
        reverse=True,
    )

    best_config = sweep_results[0] if sweep_results else {}

    return {
        "sweep_results": sweep_results,
        "best_config": best_config,
        "note": (
            "Calibration sweep is offline/read-only. "
            "No DB writes were performed. "
            f"{len(opps)} opportunities, {len(papers)} paper positions used."
        ),
    }
