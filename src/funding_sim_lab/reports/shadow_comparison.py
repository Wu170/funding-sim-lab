"""Formal shadow comparison module.

Treats the existing ``signal_events`` pipeline as the **external baseline**
and the policy layer's ``candidate_decisions`` as the **sim-lab output**.

Three reports
-------------

1. ``shadow_comparison_report``
   High-level side-by-side: counts, tier breakdown, paper PnL, top-K lists.

2. ``candidate_overlap_report``
   Venn diagram of (symbol, long_ex, short_ex) combos present in each pipeline.

3. ``decision_vs_paper_report``
   For every unique combo that appeared in ``candidate_decisions``, check whether
   a matching paper position was opened and report its PnL outcome.
   Also computes per-policy stability metrics.
"""
from __future__ import annotations

import json
import statistics
from typing import Any


# ---------------------------------------------------------------------------
# 1. shadow_comparison_report
# ---------------------------------------------------------------------------


def shadow_comparison_report(
    db_url: str,
    symbol: str | None = None,
    pair: str | None = None,
) -> dict:
    """Compare ``signal_events`` (baseline) vs ``candidate_decisions`` (sim-lab).

    Returns
    -------
    dict with keys:
    - ``baseline_pipeline``  — statistics from the signal_events path.
    - ``sim_lab_policy``     — statistics from the candidate_decisions path.
    - ``paper_pnl_summary``  — aggregate over all closed paper positions.
    - ``total_open_positions``
    - ``total_closed_positions``
    """
    from funding_sim_lab.storage.repository import (
        fetch_candidate_decisions,
        fetch_paper_positions,
        fetch_signal_events,
    )
    from funding_sim_lab.storage.schema import init_db

    init_db(db_url)

    signals = fetch_signal_events(db_url, limit=10000)
    candidates = fetch_candidate_decisions(db_url, limit=10000)
    papers = fetch_paper_positions(db_url, limit=10000)

    # Filters
    if symbol:
        _sym = symbol.upper()
        signals = [s for s in signals if s["canonical_symbol"] == _sym]
        candidates = [c for c in candidates if (c.get("canonical_symbol") or "") == _sym]
    if pair:
        lo, sh = pair.split(":", 1)
        signals = [
            s for s in signals
            if s["long_exchange"] == lo.lower() and s["short_exchange"] == sh.lower()
        ]
        candidates = [
            c for c in candidates
            if c.get("long_exchange") == lo.lower() and c.get("short_exchange") == sh.lower()
        ]

    # --- Paper PnL stats (all positions, no filter) ---
    closed_papers = [
        p for p in papers
        if p.get("status") == "closed" and p.get("realized_net_pnl_bps") is not None
    ]
    pnls = [float(p["realized_net_pnl_bps"]) for p in closed_papers]

    if pnls:
        sorted_pnls = sorted(pnls)
        p95_idx = max(0, int(len(sorted_pnls) * 0.95) - 1)
        pnl_stats: dict[str, Any] = {
            "count": len(pnls),
            "avg_pnl_bps": round(statistics.mean(pnls), 2),
            "median_pnl_bps": round(statistics.median(pnls), 2),
            "p95_pnl_bps": round(sorted_pnls[p95_idx], 2) if len(pnls) >= 5 else None,
            "win_rate": round(sum(1 for p in pnls if p > 0) / len(pnls), 3),
            "best_pnl_bps": round(max(pnls), 2),
            "worst_pnl_bps": round(min(pnls), 2),
        }
    else:
        pnl_stats = {"count": 0, "note": "no closed positions yet"}

    # --- Baseline stats ---
    sig_tier_a = sum(1 for s in signals if s.get("quality_tier") == "A")
    sig_tier_b = sum(1 for s in signals if s.get("quality_tier") == "B")
    top_signals = sorted(
        signals,
        key=lambda s: float(s.get("depth_adjusted_pnl_bps") or 0),
        reverse=True,
    )[:5]

    # --- Sim-lab policy stats ---
    cand_tier_a = sum(1 for c in candidates if c.get("quality_tier") == "A")
    cand_tier_b = sum(1 for c in candidates if c.get("quality_tier") == "B")
    top_candidates = sorted(
        candidates,
        key=lambda c: float(c.get("score") or 0),
        reverse=True,
    )[:5]

    return {
        "baseline_pipeline": {
            "name": "signal_events",
            "description": "Current shortlist → emit_signals pipeline (external baseline)",
            "total_candidates": len(signals),
            "tier_a_count": sig_tier_a,
            "tier_b_count": sig_tier_b,
            "top5_by_pnl": [
                {
                    "symbol": s["canonical_symbol"],
                    "pair": f"{s['long_exchange']}:{s['short_exchange']}",
                    "tier": s.get("quality_tier"),
                    "depth_adjusted_pnl_bps": s.get("depth_adjusted_pnl_bps"),
                }
                for s in top_signals
            ],
        },
        "sim_lab_policy": {
            "name": "candidate_decisions",
            "description": "Policy layer output (funding-sim-lab)",
            "total_candidates": len(candidates),
            "tier_a_count": cand_tier_a,
            "tier_b_count": cand_tier_b,
            "top5_by_score": [
                {
                    "symbol": c.get("canonical_symbol"),
                    "pair": f"{c.get('long_exchange')}:{c.get('short_exchange')}",
                    "tier": c.get("quality_tier"),
                    "score": c.get("score"),
                    "policy_name": c.get("policy_name"),
                }
                for c in top_candidates
            ],
        },
        "paper_pnl_summary": pnl_stats,
        "total_open_positions": sum(1 for p in papers if p.get("status") == "open"),
        "total_closed_positions": sum(1 for p in papers if p.get("status") == "closed"),
    }


# ---------------------------------------------------------------------------
# 2. candidate_overlap_report
# ---------------------------------------------------------------------------


def candidate_overlap_report(
    db_url: str,
    symbol: str | None = None,
    pair: str | None = None,
) -> dict:
    """Venn diagram of (symbol, long_ex, short_ex) combos across pipelines.

    Returns
    -------
    dict with keys:
    - ``total_signal_combos``
    - ``total_candidate_combos``
    - ``overlap_count``
    - ``signal_only_count``
    - ``candidate_only_count``
    - ``overlap_rate``  (intersection / union)
    - ``in_both``
    - ``signal_pipeline_only``
    - ``sim_lab_policy_only``
    """
    from funding_sim_lab.storage.repository import (
        fetch_candidate_decisions,
        fetch_signal_events,
    )
    from funding_sim_lab.storage.schema import init_db

    init_db(db_url)

    signals = fetch_signal_events(db_url, limit=10000)
    candidates = fetch_candidate_decisions(db_url, limit=10000)

    if symbol:
        _sym = symbol.upper()
        signals = [s for s in signals if s["canonical_symbol"] == _sym]
        candidates = [c for c in candidates if (c.get("canonical_symbol") or "") == _sym]
    if pair:
        lo, sh = pair.split(":", 1)
        signals = [
            s for s in signals
            if s["long_exchange"] == lo.lower() and s["short_exchange"] == sh.lower()
        ]
        candidates = [
            c for c in candidates
            if c.get("long_exchange") == lo.lower() and c.get("short_exchange") == sh.lower()
        ]

    signal_combos: set[tuple[str, str, str]] = {
        (s["canonical_symbol"], s["long_exchange"], s["short_exchange"])
        for s in signals
    }
    candidate_combos: set[tuple[str, str, str]] = {
        (c.get("canonical_symbol") or "", c.get("long_exchange") or "", c.get("short_exchange") or "")
        for c in candidates
        if c.get("canonical_symbol")
    }

    both = signal_combos & candidate_combos
    signal_only = signal_combos - candidate_combos
    candidate_only = candidate_combos - signal_combos
    union = signal_combos | candidate_combos

    def _combo_list(s: set[tuple[str, str, str]]) -> list[dict]:
        return [
            {"symbol": t[0], "long_exchange": t[1], "short_exchange": t[2]}
            for t in sorted(s, key=lambda x: (x[0], x[1], x[2]))
        ]

    return {
        "total_signal_combos": len(signal_combos),
        "total_candidate_combos": len(candidate_combos),
        "overlap_count": len(both),
        "signal_only_count": len(signal_only),
        "candidate_only_count": len(candidate_only),
        "overlap_rate": round(len(both) / max(len(union), 1), 3),
        "in_both": _combo_list(both),
        "signal_pipeline_only": _combo_list(signal_only),
        "sim_lab_policy_only": _combo_list(candidate_only),
    }


# ---------------------------------------------------------------------------
# 3. decision_vs_paper_report
# ---------------------------------------------------------------------------


def decision_vs_paper_report(
    db_url: str,
    symbol: str | None = None,
    pair: str | None = None,
) -> dict:
    """Show which candidate decisions were realized as paper positions.

    For every unique (symbol, long_ex, short_ex) that appeared in
    ``candidate_decisions``, check whether a matching paper position was
    opened.  Computes per-policy stability metrics.

    Returns
    -------
    dict with keys:
    - ``total_unique_decision_combos``
    - ``realized_in_paper``
    - ``unrealized_decisions``
    - ``realization_rate``
    - ``policy_performance``  — list, one entry per policy_name
    - ``top_realized``        — top-10 by PnL
    - ``top_unrealized_by_score`` — top-10 high-score decisions with no paper match
    """
    from funding_sim_lab.storage.repository import (
        fetch_candidate_decisions,
        fetch_paper_positions,
    )
    from funding_sim_lab.storage.schema import init_db

    init_db(db_url)

    candidates = fetch_candidate_decisions(db_url, limit=10000)
    papers = fetch_paper_positions(db_url, limit=10000)

    if symbol:
        _sym = symbol.upper()
        candidates = [c for c in candidates if (c.get("canonical_symbol") or "") == _sym]
        papers = [p for p in papers if p["canonical_symbol"] == _sym]
    if pair:
        lo, sh = pair.split(":", 1)
        candidates = [
            c for c in candidates
            if c.get("long_exchange") == lo.lower() and c.get("short_exchange") == sh.lower()
        ]
        papers = [
            p for p in papers
            if p["long_exchange"] == lo.lower() and p["short_exchange"] == sh.lower()
        ]

    # Index paper positions by combo
    paper_by_combo: dict[tuple[str, str, str], list[dict]] = {}
    for p in papers:
        combo = (p["canonical_symbol"], p["long_exchange"], p["short_exchange"])
        paper_by_combo.setdefault(combo, []).append(p)

    policy_stats: dict[str, dict] = {}
    realized: list[dict] = []
    unrealized: list[dict] = []
    seen_combos: set[tuple[str, str, str]] = set()

    # Process latest decision per combo (candidates are newest-first)
    for c in candidates:
        sym = c.get("canonical_symbol") or ""
        le = c.get("long_exchange") or ""
        se = c.get("short_exchange") or ""
        if not (sym and le and se):
            continue
        combo = (sym, le, se)
        if combo in seen_combos:
            continue
        seen_combos.add(combo)

        pol = c.get("policy_name") or "unknown"
        ps = policy_stats.setdefault(
            pol,
            {"total": 0, "realized": 0, "pnl_values": [], "win_count": 0},
        )
        ps["total"] += 1

        matching = paper_by_combo.get(combo, [])
        if matching:
            best = max(
                matching,
                key=lambda p: float(p.get("realized_net_pnl_bps") or 0),
            )
            pnl = best.get("realized_net_pnl_bps")
            realized.append(
                {
                    "symbol": sym,
                    "long_exchange": le,
                    "short_exchange": se,
                    "decision_score": c.get("score"),
                    "quality_tier": c.get("quality_tier"),
                    "policy_name": pol,
                    "paper_status": best.get("status"),
                    "realized_net_pnl_bps": pnl,
                }
            )
            ps["realized"] += 1
            if pnl is not None:
                ps["pnl_values"].append(float(pnl))
                if float(pnl) > 0:
                    ps["win_count"] += 1
        else:
            unrealized.append(
                {
                    "symbol": sym,
                    "long_exchange": le,
                    "short_exchange": se,
                    "decision_score": c.get("score"),
                    "quality_tier": c.get("quality_tier"),
                    "policy_name": pol,
                    "paper_status": None,
                    "realized_net_pnl_bps": None,
                }
            )

    # Per-policy summary
    policy_perf: list[dict] = []
    for pol_name, stats in policy_stats.items():
        pnl_vals = stats["pnl_values"]
        avg_pnl = round(statistics.mean(pnl_vals), 2) if pnl_vals else None
        win_rate = round(stats["win_count"] / max(len(pnl_vals), 1), 3) if pnl_vals else None
        policy_perf.append(
            {
                "policy_name": pol_name,
                "total_decisions": stats["total"],
                "realized_count": stats["realized"],
                "realization_rate": round(stats["realized"] / max(stats["total"], 1), 3),
                "avg_pnl_bps": avg_pnl,
                "win_rate": win_rate,
            }
        )
    policy_perf.sort(key=lambda r: r.get("avg_pnl_bps") or 0, reverse=True)

    realized.sort(key=lambda r: float(r.get("realized_net_pnl_bps") or 0), reverse=True)
    unrealized.sort(key=lambda r: float(r.get("decision_score") or 0), reverse=True)

    total_combos = len(seen_combos)
    return {
        "total_unique_decision_combos": total_combos,
        "realized_in_paper": len(realized),
        "unrealized_decisions": len(unrealized),
        "realization_rate": round(len(realized) / max(total_combos, 1), 3),
        "policy_performance": policy_perf,
        "top_realized": realized[:10],
        "top_unrealized_by_score": unrealized[:10],
    }
