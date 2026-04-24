"""Shadow summary report — rolling window (1d / 7d) analytics.

Aggregates candidate decisions, paper positions and simulation ticks
that fall within a sliding time window and produces a single summary
dict suitable for both human-readable CLI output and programmatic use.
"""

from __future__ import annotations

import statistics
from datetime import UTC, datetime, timedelta
from typing import Optional


def _parse_ts(ts_str: str) -> datetime:
    """Parse ISO timestamp string to UTC-aware datetime."""
    ts_str = ts_str.strip()
    if ts_str.endswith("Z"):
        ts_str = ts_str[:-1] + "+00:00"
    dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def shadow_summary_report(
    db_url: str,
    window: str = "1d",
    symbol: Optional[str] = None,
    pair: Optional[str] = None,
) -> dict:
    """Return rolling-window analytics for the shadow simulation pipeline.

    Parameters
    ----------
    db_url:
        SQLAlchemy DB URL.
    window:
        ``"1d"`` (last 24 h) or ``"7d"`` (last 7 days).
    symbol:
        Optional canonical symbol filter (e.g. ``"BTC"``).
    pair:
        Optional exchange-pair filter (e.g. ``"bybit:bitunix"``).

    Returns
    -------
    dict with keys:
        window, since_ts, total_candidates, tier_a_count, tier_b_count,
        paper_open_count, paper_closed_count,
        realized_pnl_avg, realized_pnl_median, realized_pnl_p95, win_rate,
        decision_realization_rate, simulation_ticks_count,
        best_symbol_pair, worst_symbol_pair.
    """
    if window not in ("1d", "7d"):
        raise ValueError(f"window must be '1d' or '7d', got {window!r}")

    days = 1 if window == "1d" else 7
    now = datetime.now(UTC)
    since_ts = now - timedelta(days=days)

    # --- Fetch raw data (deferred imports to avoid circular dependency) -------
    from funding_sim_lab.storage.repository import (
        fetch_candidate_decisions,
        fetch_paper_positions,
        fetch_simulation_ticks,
    )
    candidates_raw = fetch_candidate_decisions(db_url, symbol=symbol, limit=10_000)
    paper_raw = fetch_paper_positions(db_url, symbol=symbol, pair=pair, limit=10_000)
    ticks_raw = fetch_simulation_ticks(db_url, limit=10_000)

    # --- Filter by time window -----------------------------------------------
    candidates = [
        c for c in candidates_raw
        if c.get("ts") and _parse_ts(c["ts"]) >= since_ts
    ]
    # If pair filter was specified, apply it to candidates manually
    if pair:
        lo, sh = pair.split(":", 1)
        candidates = [
            c for c in candidates
            if c.get("long_exchange") == lo.lower() and c.get("short_exchange") == sh.lower()
        ]
    papers = [
        p for p in paper_raw
        if p.get("opened_at") and _parse_ts(p["opened_at"]) >= since_ts
    ]
    ticks = [
        t for t in ticks_raw
        if t.get("ts") and _parse_ts(t["ts"]) >= since_ts
    ]

    # --- Candidate stats -------------------------------------------------------
    total_candidates = len(candidates)
    tier_a_count = sum(1 for c in candidates if c.get("quality_tier") == "A")
    tier_b_count = sum(1 for c in candidates if c.get("quality_tier") == "B")

    # --- Paper position stats -------------------------------------------------
    paper_open_count = sum(1 for p in papers if p.get("status") == "open")
    paper_closed_count = sum(1 for p in papers if p.get("status") == "closed")

    closed_positions = [p for p in papers if p.get("status") == "closed"]
    pnl_values: list[float] = []
    for p in closed_positions:
        pnl = p.get("realized_pnl_bps") or p.get("realized_pnl") or 0.0
        try:
            pnl_values.append(float(pnl))
        except (TypeError, ValueError):
            pass

    realized_pnl_avg: float | None = statistics.mean(pnl_values) if pnl_values else None
    realized_pnl_median: float | None = statistics.median(pnl_values) if pnl_values else None
    realized_pnl_p95: float | None = (
        sorted(pnl_values)[int(len(pnl_values) * 0.95)] if len(pnl_values) >= 2 else None
    )
    win_rate: float | None = (
        sum(1 for v in pnl_values if v > 0) / len(pnl_values) if pnl_values else None
    )

    # --- Decision realization rate -------------------------------------------
    # Fraction of candidate decisions that have a matching paper position
    # (matched by canonical_symbol + long_exchange + short_exchange).
    candidate_combos = {
        (c.get("canonical_symbol", ""), c.get("long_exchange", ""), c.get("short_exchange", ""))
        for c in candidates
    }
    paper_combos = {
        (p.get("canonical_symbol", ""), p.get("long_exchange", ""), p.get("short_exchange", ""))
        for p in papers
    }
    realized_combos = candidate_combos & paper_combos
    decision_realization_rate: float | None = (
        len(realized_combos) / len(candidate_combos) if candidate_combos else None
    )

    # --- Best / worst symbol+pair by avg realized PnL -------------------------
    pair_pnl: dict[tuple[str, str, str], list[float]] = {}
    for p in closed_positions:
        key = (
            p.get("canonical_symbol", ""),
            p.get("long_exchange", ""),
            p.get("short_exchange", ""),
        )
        pnl_val = p.get("realized_pnl_bps") or p.get("realized_pnl") or 0.0
        try:
            pair_pnl.setdefault(key, []).append(float(pnl_val))
        except (TypeError, ValueError):
            pass

    pair_avg = {k: statistics.mean(v) for k, v in pair_pnl.items() if v}
    best_symbol_pair: str | None = None
    worst_symbol_pair: str | None = None
    if pair_avg:
        best_key = max(pair_avg, key=pair_avg.__getitem__)
        worst_key = min(pair_avg, key=pair_avg.__getitem__)
        best_symbol_pair = f"{best_key[0]}@{best_key[1]}:{best_key[2]}"
        worst_symbol_pair = f"{worst_key[0]}@{worst_key[1]}:{worst_key[2]}"

    return {
        "window": window,
        "since_ts": since_ts.isoformat(),
        "total_candidates": total_candidates,
        "tier_a_count": tier_a_count,
        "tier_b_count": tier_b_count,
        "paper_open_count": paper_open_count,
        "paper_closed_count": paper_closed_count,
        "realized_pnl_avg": round(realized_pnl_avg, 4) if realized_pnl_avg is not None else None,
        "realized_pnl_median": round(realized_pnl_median, 4) if realized_pnl_median is not None else None,
        "realized_pnl_p95": round(realized_pnl_p95, 4) if realized_pnl_p95 is not None else None,
        "win_rate": round(win_rate, 4) if win_rate is not None else None,
        "decision_realization_rate": (
            round(decision_realization_rate, 4)
            if decision_realization_rate is not None
            else None
        ),
        "simulation_ticks_count": len(ticks),
        "best_symbol_pair": best_symbol_pair,
        "worst_symbol_pair": worst_symbol_pair,
    }
