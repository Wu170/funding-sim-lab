"""Phase 7g — read-only observation & calibration report.

Aggregates ``opportunity_snapshots`` + ``signal_events`` into a single JSON
report.  This module **never** writes to those tables, never opens paper
positions, and never calls any exchange API.

Main entry point: :func:`generate_observation_report`.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

from funding_sim_lab.storage.repository import (
    fetch_opportunity_snapshots_by_run_ids,
    fetch_recent_opportunity_snapshot_runs,
    fetch_signal_events_by_run_ids,
)
from funding_sim_lab.storage.schema import init_db


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _avg(values: list[float | int | None]) -> float | None:
    nums = [float(v) for v in values if v is not None]
    if not nums:
        return None
    return round(sum(nums) / len(nums), 4)


def _safe_loads(value: Any):
    if value in (None, ""):
        return None
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None


def _candidate_view(snap: dict, *, score_field: str) -> dict:
    """Compact view of a snapshot used in top-N lists."""
    return {
        "ts": snap.get("ts"),
        "run_id": snap.get("run_id"),
        "canonical_symbol": snap.get("canonical_symbol"),
        "long_exchange": snap.get("long_exchange"),
        "short_exchange": snap.get("short_exchange"),
        "quality_tier": snap.get("quality_tier"),
        "depth_feasible": snap.get("depth_feasible"),
        "depth_adjusted_pnl_bps": snap.get("depth_adjusted_pnl_bps"),
        "total_entry_cost_bps": snap.get("total_entry_cost_bps"),
        "notional": snap.get("notional"),
        "pool_score": snap.get("pool_score"),
        "opportunity_score": snap.get("opportunity_score"),
        "pool_pass": snap.get("pool_pass"),
        "opportunity_pass": snap.get("opportunity_pass"),
        "score_field": score_field,
    }


def _summarise_run(rows: list[dict]) -> dict:
    pool_scores = [r.get("pool_score") for r in rows]
    opp_scores = [r.get("opportunity_score") for r in rows]
    pnls = [r.get("depth_adjusted_pnl_bps") for r in rows]
    notionals = [r.get("notional") for r in rows]
    tier_counts = Counter((r.get("quality_tier") or "none") for r in rows)
    return {
        "count": len(rows),
        "avg_pool_score": _avg(pool_scores),
        "avg_opportunity_score": _avg(opp_scores),
        "pool_pass_count": sum(1 for r in rows if r.get("pool_pass")),
        "opportunity_pass_count": sum(1 for r in rows if r.get("opportunity_pass")),
        "avg_depth_adjusted_pnl_bps": _avg(pnls),
        "avg_notional": _avg(notionals),
        "quality_tier_counts": dict(tier_counts),
        "depth_feasible_count": sum(1 for r in rows if r.get("depth_feasible")),
    }


def _aggregate_missing_flags(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rows:
        flags = _safe_loads(r.get("missing_flags_json")) or {}
        for k, v in flags.items():
            if v:
                counts[k] = counts.get(k, 0) + 1
    return counts


def _aggregate_rejected_reasons(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rows:
        for json_key in ("pool_filter_reasons_json", "opportunity_filter_reasons_json"):
            reasons = _safe_loads(r.get(json_key)) or []
            for reason in reasons:
                key = str(reason)
                counts[key] = counts.get(key, 0) + 1
        if not r.get("depth_feasible") and r.get("infeasibility_reason"):
            key = f"infeasible:{r.get('infeasibility_reason')}"
            counts[key] = counts.get(key, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Calibration hints (Chinese explanations)
# ---------------------------------------------------------------------------


def _build_calibration_hints(
    *,
    latest_detail: dict,
    signal_summary: dict,
    missing_flag_counts: dict[str, int],
    run_summary: list[dict],
) -> dict:
    hints: list[str] = []
    warnings: list[str] = []
    next_actions: list[str] = []

    pool_pass = latest_detail.get("pool_pass_count", 0)
    opp_pass = latest_detail.get("opportunity_pass_count", 0)
    total = latest_detail.get("total_candidates", 0)
    signal_count = signal_summary.get("total_signal_events", 0)
    tier_counts_in_pass: Counter[str] = Counter()
    for cand in latest_detail.get("opportunity_pass_candidates", []) or []:
        tier_counts_in_pass[cand.get("quality_tier") or "none"] += 1

    # 1. pool 多但 opp 少 → 阈值过严
    if pool_pass >= 5 and opp_pass <= 1:
        hints.append(
            "pool_pass 多但 opportunity_pass 极少：opportunity 阈值（如 depth_adjusted_pnl_bps>=25）"
            "可能较严，建议继续观察样本，再决定是否调参。"
        )
    elif pool_pass == 0 and total > 0:
        hints.append("最新 run 没有任何 pool_pass，建议先排查数据完整性与 depth_feasible 链路。")

    # 2. opportunity_pass 集中在 B 档
    if tier_counts_in_pass:
        if tier_counts_in_pass.get("B", 0) > 0 and tier_counts_in_pass.get("A", 0) == 0:
            hints.append(
                "opportunity_pass 全部落在 quality_tier=B：A/B/C 派生阈值可作为后续回测变量，"
                "暂不建议直接调整。"
            )

    # 3. Bitunix 缺数据
    bitunix_total_missing = sum(
        v for k, v in missing_flag_counts.items() if "bitunix" in k.lower()
    )
    suspicious_volume_oi = (
        missing_flag_counts.get("volume_24h_long_missing", 0)
        + missing_flag_counts.get("volume_24h_short_missing", 0)
        + missing_flag_counts.get("open_interest_long_missing", 0)
        + missing_flag_counts.get("open_interest_short_missing", 0)
    )
    if bitunix_total_missing > 0 or suspicious_volume_oi > 0:
        # 我们无法仅从 missing_flag_counts 100% 锁定 Bitunix，但足够提示用户检查。
        hints.append(
            "存在大量 volume/OI missing flag：若主要来自 Bitunix 腿，可能说明该交易所数据完整性"
            "惩罚正在压低 pool_score，建议在后续阶段单独评估。"
        )

    # 4. signal 样本太少
    if signal_count < 10:
        hints.append(
            "signal_event_count 过少（<10）：当前样本不足以支撑阈值调优，"
            "建议继续积累观察样本，不建议立刻调参。"
        )

    # Conclusion / warnings / next-actions
    conclusion_cn = (
        f"最近共统计 {len(run_summary)} 个 run，最新 run 候选 {total} 条，"
        f"pool_pass={pool_pass}，opportunity_pass={opp_pass}，"
        f"signal_events 累计 {signal_count} 条。当前为 observe-only 模式，未触发任何真实交易。"
    )

    if total == 0:
        warnings.append("最新 run 无候选数据，建议确认 funding-rate -> opportunity_snapshots 写回链路是否正常。")
    if signal_count == 0 and opp_pass > 0:
        warnings.append("有 opportunity_pass 但无 signal_events，可能是 bridge 未触发或被去重。")

    next_actions.append("继续保持只读观察，积累更多 run 后再统一回测阈值。")
    next_actions.append("不要在本阶段开启 auto-submit 或 live submit。")
    if not hints:
        next_actions.append("当前数据未触发阈值告警，无需调参。")

    return {
        "hints": hints,
        "conclusion_cn": conclusion_cn,
        "warnings_cn": warnings,
        "next_actions_cn": next_actions,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def generate_observation_report(
    db_url: str,
    latest_runs: int = 20,
    min_pool_score: float = 0.0,
    min_opportunity_score: float = 0.0,
) -> dict:
    """Build a JSON-serialisable observation + calibration report.

    Read-only.  Touches no trading path.
    """
    init_db(db_url)

    runs = fetch_recent_opportunity_snapshot_runs(db_url, limit=latest_runs)
    run_ids = [r["run_id"] for r in runs]

    if not run_ids:
        return {
            "run_summary": [],
            "latest_run_detail": {
                "run_id": None,
                "total_candidates": 0,
                "pool_pass_count": 0,
                "opportunity_pass_count": 0,
                "signal_event_count": 0,
                "top_pool_candidates": [],
                "top_opportunity_candidates": [],
                "opportunity_pass_candidates": [],
                "rejected_reason_counts": {},
                "missing_flag_counts": {},
            },
            "signal_summary": {
                "total_signal_events": 0,
                "signal_type_counts": {},
                "delivery_status_counts": {},
                "latest_signals": [],
            },
            "calibration_hints": {
                "hints": [],
                "conclusion_cn": "暂无 opportunity_snapshots 数据，无法生成观察报告。",
                "warnings_cn": ["数据库中没有 opportunity_snapshots 行，请先跑 monitor / depth_check。"],
                "next_actions_cn": ["先确认 funding-rate -> opportunity_snapshots 写回链路。"],
            },
            "filters": {
                "latest_runs": latest_runs,
                "min_pool_score": min_pool_score,
                "min_opportunity_score": min_opportunity_score,
            },
        }

    snapshots = fetch_opportunity_snapshots_by_run_ids(db_url, run_ids)
    signals = fetch_signal_events_by_run_ids(db_url, run_ids)

    # Apply optional score filters (read-only — do not mutate DB).
    def _passes_filter(s: dict) -> bool:
        ps = s.get("pool_score")
        os_ = s.get("opportunity_score")
        if min_pool_score > 0 and (ps is None or float(ps) < min_pool_score):
            return False
        if min_opportunity_score > 0 and (os_ is None or float(os_) < min_opportunity_score):
            return False
        return True

    if min_pool_score > 0 or min_opportunity_score > 0:
        filtered_snapshots = [s for s in snapshots if _passes_filter(s)]
    else:
        filtered_snapshots = snapshots

    # ---- run_summary ----
    by_run: dict[str, list[dict]] = {}
    for s in filtered_snapshots:
        by_run.setdefault(s["run_id"], []).append(s)

    run_summary = []
    sig_count_by_run: dict[str, int] = {}
    for sig in signals:
        sig_count_by_run[sig["source_run_id"]] = sig_count_by_run.get(sig["source_run_id"], 0) + 1

    for r in runs:  # preserve newest-first order
        rid = r["run_id"]
        rows = by_run.get(rid, [])
        summary = _summarise_run(rows)
        summary["run_id"] = rid
        summary["max_ts"] = r["max_ts"]
        summary["signal_event_count"] = sig_count_by_run.get(rid, 0)
        run_summary.append(summary)

    # ---- latest_run_detail ----
    latest_run_id = runs[0]["run_id"]
    latest_rows = by_run.get(latest_run_id, [])

    def _key_pool(r: dict) -> float:
        v = r.get("pool_score")
        return float(v) if v is not None else float("-inf")

    def _key_opp(r: dict) -> float:
        v = r.get("opportunity_score")
        return float(v) if v is not None else float("-inf")

    top_pool = sorted(latest_rows, key=_key_pool, reverse=True)[:20]
    top_opp = sorted(latest_rows, key=_key_opp, reverse=True)[:20]
    opp_pass_rows = [r for r in latest_rows if r.get("opportunity_pass")]

    latest_detail = {
        "run_id": latest_run_id,
        "max_ts": runs[0]["max_ts"],
        "total_candidates": len(latest_rows),
        "pool_pass_count": sum(1 for r in latest_rows if r.get("pool_pass")),
        "opportunity_pass_count": len(opp_pass_rows),
        "signal_event_count": sig_count_by_run.get(latest_run_id, 0),
        "top_pool_candidates": [_candidate_view(r, score_field="pool_score") for r in top_pool],
        "top_opportunity_candidates": [
            _candidate_view(r, score_field="opportunity_score") for r in top_opp
        ],
        "opportunity_pass_candidates": [
            _candidate_view(r, score_field="opportunity_score") for r in opp_pass_rows
        ],
        "rejected_reason_counts": _aggregate_rejected_reasons(latest_rows),
        "missing_flag_counts": _aggregate_missing_flags(latest_rows),
    }

    # ---- signal_summary ----
    signal_type_counts = Counter(s.get("signal_type") for s in signals)
    delivery_status_counts = Counter(s.get("delivery_status") for s in signals)
    latest_signals = [
        {
            "ts": s.get("ts"),
            "source_run_id": s.get("source_run_id"),
            "canonical_symbol": s.get("canonical_symbol"),
            "long_exchange": s.get("long_exchange"),
            "short_exchange": s.get("short_exchange"),
            "signal_type": s.get("signal_type"),
            "quality_tier": s.get("quality_tier"),
            "delivery_status": s.get("delivery_status"),
            "depth_adjusted_pnl_bps": s.get("depth_adjusted_pnl_bps"),
            "notional": s.get("notional"),
            "paper_position_id": s.get("paper_position_id"),
        }
        for s in signals[:20]
    ]
    signal_summary = {
        "total_signal_events": len(signals),
        "signal_type_counts": {k: v for k, v in signal_type_counts.items() if k is not None},
        "delivery_status_counts": {k: v for k, v in delivery_status_counts.items() if k is not None},
        "latest_signals": latest_signals,
    }

    # ---- calibration_hints ----
    hints = _build_calibration_hints(
        latest_detail=latest_detail,
        signal_summary=signal_summary,
        missing_flag_counts=latest_detail["missing_flag_counts"],
        run_summary=run_summary,
    )

    return {
        "run_summary": run_summary,
        "latest_run_detail": latest_detail,
        "signal_summary": signal_summary,
        "calibration_hints": hints,
        "filters": {
            "latest_runs": latest_runs,
            "min_pool_score": min_pool_score,
            "min_opportunity_score": min_opportunity_score,
        },
    }
