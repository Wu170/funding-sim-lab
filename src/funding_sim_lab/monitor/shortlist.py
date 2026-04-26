"""monitor_shortlist: one-shot poll of depth + funding for a shortlist.

The monitor service is called by the ``monitor-shortlist`` CLI.  It does NOT
own the sleep/iteration loop; that belongs to the CLI so the service stays
purely functional and fully testable without real time passing.

Main entry point: :func:`run_monitor_iteration`.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from funding_sim_lab.costs.depth import evaluate_pair_depth
from funding_sim_lab.ingestion.levels import resolve_supported_levels
from funding_sim_lab.ingestion.registry import get_connector
from funding_sim_lab.pool.scoring import compute_opportunity_score, compute_pool_score
from funding_sim_lab.storage.repository import (
    by_symbol_pair_tail_stats,
    fetch_stored_orderbook_snap,
    insert_opportunity_snapshots,
    insert_orderbook_snapshots,
)
from funding_sim_lab.storage.schema import init_db


# ---------------------------------------------------------------------------
# Quality tier classification
# ---------------------------------------------------------------------------

TIER_THRESHOLDS: dict[str, float] = {
    "A": 100.0,
    "B": 25.0,
    "C": 5.0,
}


def classify_tier(depth_adjusted_pnl_bps: float | None) -> str:
    """Return 'A', 'B', 'C', or 'none'."""
    if depth_adjusted_pnl_bps is None:
        return "none"
    if depth_adjusted_pnl_bps >= TIER_THRESHOLDS["A"]:
        return "A"
    if depth_adjusted_pnl_bps >= TIER_THRESHOLDS["B"]:
        return "B"
    if depth_adjusted_pnl_bps >= TIER_THRESHOLDS["C"]:
        return "C"
    return "none"


# ---------------------------------------------------------------------------
# Single-iteration implementation
# ---------------------------------------------------------------------------


def run_monitor_iteration(
    db_url: str,
    symbols: list[str],
    pairs: list[tuple[str, str]],
    notional: float = 5000.0,
    levels: int = 15,
    run_id: str | None = None,
    connectors: dict[str, object] | None = None,
) -> dict:
    """Execute one monitoring poll.

    Fetches live depth for every (symbol, exchange) combination, evaluates
    each (symbol, long_ex, short_ex) pair for depth-feasibility and
    depth-adjusted PnL, then writes all results to ``opportunity_snapshots``.

    Parameters
    ----------
    connectors:
        Optional dict ``{exchange_name: connector}`` for dependency injection
        in tests.  When absent the registry is used.

    Returns
    -------
    dict
        ``{"run_id", "ts", "combos_evaluated", "combos_feasible",
           "tier_a", "tier_b", "tier_c",
           "top_opportunity", "results"}``
    """
    init_db(db_url)

    if run_id is None:
        run_id = str(uuid.uuid4())

    ts_now = datetime.now(timezone.utc).isoformat()
    sym_list = [s.upper() for s in symbols]

    # Load tail stats for funding_edge reference
    tail = by_symbol_pair_tail_stats(db_url, sort_by="p99_label_net_pnl_2_cycles", limit=500)
    tail_map = {
        (r["symbol"], r["long_exchange"], r["short_exchange"]): r
        for r in tail
    }

    errors: list[str] = []

    def _get_conn(exchange: str):
        if connectors and exchange in connectors:
            return connectors[exchange]
        return get_connector(exchange)

    def _fetch_snap(exchange: str, sym: str):
        eff = resolve_supported_levels(exchange, levels)
        try:
            conn = _get_conn(exchange)
            snaps = conn.fetch_orderbook_snapshot([sym], levels=eff)
        except Exception as exc:
            errors.append(f"{exchange}/{sym}: {exc}")
            fallback = fetch_stored_orderbook_snap(db_url, exchange, sym)
            if fallback is not None:
                return fallback, "stored_fallback"
            return None, "live"
        snap = snaps[0] if snaps else None
        # Auto-fallback to stored on api_error
        if snap is not None and getattr(snap, "parse_status", "ok") != "ok":
            fallback = fetch_stored_orderbook_snap(db_url, exchange, sym)
            if fallback is not None:
                return fallback, "stored_fallback"
        return snap, "live"

    results = []
    opp_rows: list[dict] = []

    for sym in sym_list:
        for long_ex, short_ex in pairs:
            long_snap, long_src = _fetch_snap(long_ex, sym)
            short_snap, short_src = _fetch_snap(short_ex, sym)

            hist = tail_map.get((sym, long_ex, short_ex))
            hist_edge = hist.get("max_funding_edge_bps") if hist else None
            hist_p99 = hist.get("p99_label_net_pnl_2_cycles") if hist else None

            long_parse = getattr(long_snap, "parse_status", "ok") if long_snap else "no_snapshot"
            short_parse = getattr(short_snap, "parse_status", "ok") if short_snap else "no_snapshot"
            long_eff = resolve_supported_levels(long_ex, levels)
            short_eff = resolve_supported_levels(short_ex, levels)

            depth_eval: dict
            if long_snap and short_snap:
                depth_eval = evaluate_pair_depth(
                    long_exchange=long_ex,
                    long_venue_symbol=long_snap.venue_symbol,
                    long_bids=long_snap.bids,
                    long_asks=long_snap.asks,
                    short_exchange=short_ex,
                    short_venue_symbol=short_snap.venue_symbol,
                    short_bids=short_snap.bids,
                    short_asks=short_snap.asks,
                    target_notional=notional,
                    funding_edge_bps=hist_edge,
                )
                # Annotate api-error infeasibility on empty books from error snaps
                if not depth_eval.get("depth_feasible") and depth_eval.get("infeasibility_reason") in (
                    None, "empty_long_orderbook", "empty_short_orderbook", "empty_orderbook_both_legs"
                ):
                    if long_parse != "ok" and short_parse != "ok":
                        depth_eval["infeasibility_reason"] = (
                            f"api_error_both_legs: long={getattr(long_snap,'parse_error','?')} "
                            f"short={getattr(short_snap,'parse_error','?')}"
                        )
                    elif long_parse != "ok":
                        depth_eval["infeasibility_reason"] = (
                            f"long_api_error: {getattr(long_snap,'parse_error','?')}"
                        )
                    elif short_parse != "ok":
                        depth_eval["infeasibility_reason"] = (
                            f"short_api_error: {getattr(short_snap,'parse_error','?')}"
                        )
            else:
                if long_snap is None and short_snap is None:
                    infeas = "missing_both_depth"
                elif long_snap is None:
                    infeas = "missing_long_depth"
                else:
                    infeas = "missing_short_depth"
                depth_eval = {
                    "long_exchange": long_ex,
                    "short_exchange": short_ex,
                    "depth_feasible": False,
                    "infeasibility_reason": infeas,
                    "long_data_available": long_snap is not None,
                    "short_data_available": short_snap is not None,
                }

            depth_eval["levels_requested"] = levels
            depth_eval["levels_effective_long"] = long_eff
            depth_eval["levels_effective_short"] = short_eff
            depth_eval["long_depth_source_mode"] = long_src
            depth_eval["short_depth_source_mode"] = short_src

            pnl = depth_eval.get("depth_adjusted_pnl_bps")
            tier = classify_tier(pnl if depth_eval.get("depth_feasible") else None)

            # Build opportunity row
            long_leg = depth_eval.get("long_leg") or {}
            short_leg = depth_eval.get("short_leg") or {}
            opp_row = {
                "ts": ts_now,
                "run_id": run_id,
                "canonical_symbol": sym,
                "long_exchange": long_ex,
                "short_exchange": short_ex,
                "funding_edge_bps": hist_edge,
                "historical_p99_label_net_pnl_2c": hist_p99,
                "depth_feasible": bool(depth_eval.get("depth_feasible", False)),
                "depth_adjusted_pnl_bps": pnl,
                "total_entry_cost_bps": depth_eval.get("total_entry_cost_bps"),
                "notional": notional,
                "long_levels_consumed": long_leg.get("levels_consumed"),
                "short_levels_consumed": short_leg.get("levels_consumed"),
                "long_depth_top5_notional": long_leg.get("depth_top5_notional"),
                "short_depth_top5_notional": short_leg.get("depth_top5_notional"),
                "infeasibility_reason": depth_eval.get("infeasibility_reason"),
                "quality_tier": tier,
                "raw_context_json": json.dumps(depth_eval, ensure_ascii=False),
            }

            # --- Phase 7a: Pool + Opportunity scoring ---
            pool_result = compute_pool_score(opp_row)
            opp_result = compute_opportunity_score(opp_row)
            opp_row["pool_score"] = pool_result["pool_score"]
            opp_row["opportunity_score"] = opp_result["opportunity_score"]
            opp_row["pool_pass"] = pool_result["pool_pass"]
            opp_row["opportunity_pass"] = opp_result["opportunity_pass"]
            opp_row["pool_filter_reasons_json"] = json.dumps(
                pool_result["pool_filter_reasons"], ensure_ascii=False
            )
            opp_row["opportunity_filter_reasons_json"] = json.dumps(
                opp_result["opportunity_filter_reasons"], ensure_ascii=False
            )
            opp_row["pool_score_components_json"] = json.dumps(
                pool_result["pool_score_components"], ensure_ascii=False
            )
            opp_row["opportunity_score_components_json"] = json.dumps(
                opp_result["opportunity_score_components"], ensure_ascii=False
            )
            opp_row["missing_flags_json"] = json.dumps(
                pool_result["missing_flags"], ensure_ascii=False
            )

            opp_rows.append(opp_row)

            results.append({
                "symbol": sym,
                "long_exchange": long_ex,
                "short_exchange": short_ex,
                "depth_feasible": bool(depth_eval.get("depth_feasible", False)),
                "depth_adjusted_pnl_bps": pnl,
                "quality_tier": tier,
                "infeasibility_reason": depth_eval.get("infeasibility_reason"),
                "pool_score": pool_result["pool_score"],
                "opportunity_score": opp_result["opportunity_score"],
                "pool_pass": pool_result["pool_pass"],
                "opportunity_pass": opp_result["opportunity_pass"],
                "missing_flags": pool_result["missing_flags"],
            })

            # Persist live orderbook snaps
            if long_snap and long_src == "live":
                try:
                    insert_orderbook_snapshots(db_url, [long_snap])
                except Exception:
                    pass
            if short_snap and short_src == "live":
                try:
                    insert_orderbook_snapshots(db_url, [short_snap])
                except Exception:
                    pass

    insert_opportunity_snapshots(db_url, opp_rows)

    # Sort results: feasible first, then by pnl desc
    results.sort(
        key=lambda r: (int(r["depth_feasible"]), r.get("depth_adjusted_pnl_bps") or -9999),
        reverse=True,
    )

    top = results[0] if results else None

    # --- Phase 7a summary ---
    feas_count = sum(1 for r in results if r["depth_feasible"])
    pool_scores = [r["pool_score"] for r in results if r.get("pool_score") is not None]
    opp_scores = [r["opportunity_score"] for r in results if r.get("opportunity_score") is not None]
    avg_pool = round(sum(pool_scores) / len(pool_scores), 4) if pool_scores else None
    avg_opp = round(sum(opp_scores) / len(opp_scores), 4) if opp_scores else None
    pool_pass_count = sum(1 for r in results if r.get("pool_pass"))
    opp_pass_count = sum(1 for r in results if r.get("opportunity_pass"))
    missing_counts: dict[str, int] = {}
    for r in results:
        for k, v in (r.get("missing_flags") or {}).items():
            if v:
                missing_counts[k] = missing_counts.get(k, 0) + 1

    return {
        "run_id": run_id,
        "ts": ts_now,
        "combos_evaluated": len(results),
        "combos_feasible": feas_count,
        "tier_a": sum(1 for r in results if r["quality_tier"] == "A"),
        "tier_b": sum(1 for r in results if r["quality_tier"] == "B"),
        "tier_c": sum(1 for r in results if r["quality_tier"] == "C"),
        "avg_pool_score": avg_pool,
        "avg_opportunity_score": avg_opp,
        "pool_pass_count": pool_pass_count,
        "opportunity_pass_count": opp_pass_count,
        "missing_flag_counts": missing_counts,
        "top_opportunity": top,
        "results": results,
        "errors": errors,
    }
