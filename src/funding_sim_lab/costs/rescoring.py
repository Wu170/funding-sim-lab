"""Cross-profile label summarisation.

Given an existing populated ``training_samples`` table — each row
materialised under a *single* ``label_cost_profile`` — this module lets
us re-score those same rows under a DIFFERENT cost profile without
rebuilding the database, using the persisted ``label_funding_pnl_*``
columns (which are profile-independent) plus a fresh
:func:`compute_trade_cost` call per row.

This powers the ``compare-cost-profiles`` CLI and the top-k evaluation
under counter-factual cost assumptions.
"""
from __future__ import annotations

from funding_sim_lab.costs.model import compute_trade_cost
from funding_sim_lab.costs.profiles import CostProfile, get_profile, list_profiles


_HORIZON_SUFFIX = {
    1: "1_cycle",
    2: "2_cycles",
    3: "3_cycles",
    4: "4_cycles",
}


def _funding_pnl_key(h: int) -> str:
    return f"label_funding_pnl_{_HORIZON_SUFFIX[h]}"


def rescore_row_under_profile(
    row: dict,
    profile: CostProfile,
    horizon: int = 2,
) -> dict | None:
    """Recompute ``label_net_pnl_k_cycles`` for a single training-sample row
    under ``profile``.

    Returns ``None`` if the row is missing funding pnl for the requested
    horizon (i.e. its future snapshot was unreachable when originally built).
    """
    funding_pnl = row.get(_funding_pnl_key(horizon))
    if funding_pnl is None:
        return None
    notional = float(row.get("label_notional") or 0.0)
    if notional <= 0:
        return None
    avg_spread_bps = _avg_spread_component_bps(row)
    tc = compute_trade_cost(
        profile=profile,
        long_exchange=str(row["long_exchange"]),
        short_exchange=str(row["short_exchange"]),
        notional=notional,
        # Pass the reconstructed avg spread to both sides — the cost model
        # then averages them back to the same value.
        spread_bps_long=avg_spread_bps,
        spread_bps_short=avg_spread_bps,
        volume_long=row.get("volume_24h_long"),
        volume_short=row.get("volume_24h_short"),
    )
    net_pnl = round(float(funding_pnl) - tc.total_cost, 6)
    return {
        "net_pnl": net_pnl,
        "funding_pnl": round(float(funding_pnl), 6),
        "total_cost": round(tc.total_cost, 6),
        "fee_component": round(tc.entry_fee + tc.exit_fee, 6),
        "slippage_component": round(tc.slippage_cost, 6),
        "spread_component": round(tc.spread_cost, 6),
        "is_positive": int(net_pnl > 0),
    }


def _avg_spread_component_bps(row: dict) -> float:
    """Strip the fee portion out of ``spread_cost_bps_est`` to recover the
    pure snapshot avg spread.

    Legacy features.py computes ``spread_cost_bps_est = avg_spread + 2*4``
    so ``avg_spread = max(0, spread_cost_bps_est - 8)``. This is a
    transparent best-effort reconstruction; it exactly inverts the legacy
    formula and gracefully returns 0 if the stored value is below 8 bps.
    """
    sce = float(row.get("spread_cost_bps_est") or 0.0)
    return max(0.0, sce - 8.0)


def summarise_profile_over_rows(
    rows: list[dict],
    profile_name: str,
    horizon: int = 2,
) -> dict:
    """Summarise what labels would look like under ``profile_name``.

    Returns counts, positive rate, PnL stats and top-k PnL averages, along
    with the profile's description for explainability.
    """
    profile = get_profile(profile_name)
    scored: list[dict] = []
    for row in rows:
        rs = rescore_row_under_profile(row, profile, horizon=horizon)
        if rs is None:
            continue
        rs["funding_edge_bps"] = float(row.get("funding_edge_bps") or 0.0)
        rs["pair_quality_score"] = float(row.get("pair_quality_score") or 0.0)
        scored.append(rs)

    if not scored:
        return {
            "profile": profile_name,
            "horizon_cycles": horizon,
            "n_rows": 0,
            "error": "no rows with funding_pnl available",
        }

    pnls = [s["net_pnl"] for s in scored]
    positives = [p for p in pnls if p > 0]
    # top-k by funding_edge_bps (a naive, label-free ranker) so we don't
    # need a trained model here — the goal is to see if ANY top-k slice
    # turns positive under the new cost profile.
    scored_sorted = sorted(scored, key=lambda s: s["funding_edge_bps"], reverse=True)
    topk_stats = {}
    for k in (10, 20, 50):
        head = scored_sorted[:k]
        if not head:
            continue
        head_pnls = [s["net_pnl"] for s in head]
        topk_stats[f"top_{k}_avg_pnl"] = round(sum(head_pnls) / len(head), 4)
        topk_stats[f"top_{k}_positive_fraction"] = round(
            sum(1 for p in head_pnls if p > 0) / len(head), 4
        )

    return {
        "profile": profile_name,
        "profile_description": profile.description,
        "horizon_cycles": horizon,
        "n_rows": len(scored),
        "positive_label_count": len(positives),
        "positive_label_rate": round(len(positives) / len(scored), 4),
        "mean_net_pnl": round(sum(pnls) / len(pnls), 4),
        "median_net_pnl": round(
            sorted(pnls)[len(pnls) // 2], 4
        ),
        "min_net_pnl": round(min(pnls), 4),
        "max_net_pnl": round(max(pnls), 4),
        "mean_total_cost": round(
            sum(s["total_cost"] for s in scored) / len(scored), 4
        ),
        **topk_stats,
    }


def compare_cost_profiles(
    db_url: str,
    horizon: int = 2,
    profile_names: list[str] | None = None,
    min_quality_score: float | None = None,
    real_real_only: bool = False,
) -> dict:
    """Run :func:`summarise_profile_over_rows` for each profile and return
    a side-by-side summary."""
    from funding_sim_lab.storage.repository import fetch_training_samples

    rows = fetch_training_samples(
        db_url=db_url,
        limit=10_000,
        min_quality_score=min_quality_score,
        real_real_only=real_real_only,
    )
    names = profile_names or list_profiles()
    summaries = [
        summarise_profile_over_rows(rows, name, horizon=horizon) for name in names
    ]
    # Rank profiles by top_10_avg_pnl if present, else by positive rate.
    def _score(summary: dict) -> float:
        if "top_10_avg_pnl" in summary:
            return summary["top_10_avg_pnl"]
        return summary.get("positive_label_rate", -1.0)

    ranked = sorted(
        (s for s in summaries if "error" not in s),
        key=_score,
        reverse=True,
    )
    best = ranked[0]["profile"] if ranked else None
    return {
        "n_source_rows": len(rows),
        "horizon_cycles": horizon,
        "best_profile_by_top10_pnl": best,
        "summaries": summaries,
    }
