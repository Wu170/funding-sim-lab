"""PoolScore v1 + OpportunityScore v1 + Missing Policy v1.

Phase 7a: upgrade candidate-pool filtering from "sort by depth_adjusted_pnl_bps"
to ``hard-filter + missing-flag + soft-score``.

This module is **purely functional** — it operates on dict-shaped rows
(training samples, opportunity snapshots, or candidate-like dicts) and never
touches storage, network, or models.

PoolScore v1 — interpretable rules only (no ML).  Range 0..100.
    Component weights:
      * funding / depth-adjusted edge .................. 35
      * volume / OI tradability ........................ 20
      * depth feasibility / entry cost ................. 25
      * data completeness / freshness .................. 20

OpportunityScore v1 — real-time executability.  Range 0..100.
    Hard gates: depth_feasible == True, depth_adjusted_pnl_bps >= 25,
                quality_tier in {A, B}.
"""
from __future__ import annotations

from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Volume/OI fields whose absence should be tracked as a *missing flag*
# rather than silently treated as 0.
_MISSING_TRACKED_FIELDS: tuple[str, ...] = (
    "volume_24h_long",
    "volume_24h_short",
    "open_interest_long",
    "open_interest_short",
    "funding_interval_long",
    "funding_interval_short",
)


def safe_float(value: Any, default: float | None = None) -> float | None:
    """Best-effort float conversion.

    Returns ``default`` for ``None``, empty strings, NaN/Inf or any
    non-coercible input.  Never raises.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        # bool is a subclass of int — treat True/False as themselves only when
        # the caller really intended it.  For numeric coercion we fall through.
        return float(value)
    if isinstance(value, str) and not value.strip():
        return default
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    # Reject NaN / +-Inf — they break comparisons silently.
    if f != f or f in (float("inf"), float("-inf")):
        return default
    return f


def _is_missing(row: dict, field: str) -> bool:
    """A field is missing if absent, None, empty string, or NaN."""
    if field not in row:
        return True
    value = row[field]
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    if isinstance(value, float) and value != value:  # NaN
        return True
    return False


def missing_flag(row: dict, field: str) -> int:
    """Return ``1`` if ``field`` is missing in ``row``, else ``0``."""
    return 1 if _is_missing(row, field) else 0


def compute_missing_flags(row: dict) -> dict:
    """Return per-field missing flags used by Pool/Opportunity scoring.

    Output keys are bool-typed so they JSON-serialize cleanly.
    """
    flags = {f"{f}_missing": bool(missing_flag(row, f)) for f in _MISSING_TRACKED_FIELDS}

    # Depth-missing is true when neither top-5 notional is reported AND no
    # explicit ``depth_feasible`` decision was made upstream.
    long_depth_missing = _is_missing(row, "long_depth_top5_notional")
    short_depth_missing = _is_missing(row, "short_depth_top5_notional")
    depth_feasible_missing = "depth_feasible" not in row or row.get("depth_feasible") is None
    flags["depth_missing"] = bool(
        long_depth_missing and short_depth_missing and depth_feasible_missing
    )
    return flags


def _pick_first(row: dict, fields: Iterable[str]) -> float | None:
    for f in fields:
        if not _is_missing(row, f):
            v = safe_float(row.get(f))
            if v is not None:
                return v
    return None


# ---------------------------------------------------------------------------
# PoolScore v1
# ---------------------------------------------------------------------------

# Per-component max points (sum = 100)
_W_EDGE = 35.0
_W_TRADABILITY = 20.0
_W_DEPTH_COST = 25.0
_W_COMPLETENESS = 20.0

# Tradability reference floors (USD-equivalent).  Linear ramp 0..1.
_VOLUME_REF_USD = 1_000_000.0
_OI_REF_USD = 500_000.0


def _edge_bps(row: dict) -> tuple[float | None, str]:
    """Pick the best available edge value in bps along with its source label."""
    v = safe_float(row.get("depth_adjusted_pnl_bps"))
    if v is not None:
        return v, "depth_adjusted_pnl_bps"
    v = safe_float(row.get("funding_edge_bps"))
    if v is not None:
        return v, "funding_edge_bps"
    raw = safe_float(row.get("funding_edge"))
    if raw is not None:
        return raw * 10000.0, "funding_edge_x10000"
    return None, "missing"


def _score_edge(edge_bps: float | None) -> float:
    """Map edge bps -> 0.._W_EDGE."""
    if edge_bps is None:
        return 0.0
    # 0 bps -> 0, 25 bps -> ~half, 100 bps -> full.
    if edge_bps <= 0:
        return 0.0
    if edge_bps >= 100.0:
        return _W_EDGE
    return _W_EDGE * (edge_bps / 100.0)


def _score_tradability(row: dict, missing: dict) -> tuple[float, dict]:
    """Volume + OI based tradability sub-score.  Penalises missing values."""
    vol_l = safe_float(row.get("volume_24h_long"))
    vol_s = safe_float(row.get("volume_24h_short"))
    oi_l = safe_float(row.get("open_interest_long"))
    oi_s = safe_float(row.get("open_interest_short"))

    def _ratio(value: float | None, ref: float) -> float:
        if value is None or value <= 0:
            return 0.0
        return min(1.0, value / ref)

    vol_component = (_ratio(vol_l, _VOLUME_REF_USD) + _ratio(vol_s, _VOLUME_REF_USD)) / 2.0
    oi_component = (_ratio(oi_l, _OI_REF_USD) + _ratio(oi_s, _OI_REF_USD)) / 2.0
    raw = (vol_component + oi_component) / 2.0  # 0..1

    # Penalty: 25% of weight per missing volume/OI side, capped at 100%.
    miss_count = sum(
        1
        for k in (
            "volume_24h_long_missing",
            "volume_24h_short_missing",
            "open_interest_long_missing",
            "open_interest_short_missing",
        )
        if missing.get(k)
    )
    penalty = min(1.0, 0.25 * miss_count)
    score = _W_TRADABILITY * raw * (1.0 - penalty)
    return score, {
        "volume_component": round(vol_component, 4),
        "oi_component": round(oi_component, 4),
        "missing_penalty": round(penalty, 4),
    }


def _score_depth_cost(row: dict) -> tuple[float, dict]:
    """Depth feasibility + entry cost sub-score."""
    feasible = row.get("depth_feasible")
    cost = safe_float(row.get("total_entry_cost_bps"))
    long_top5 = safe_float(row.get("long_depth_top5_notional"))
    short_top5 = safe_float(row.get("short_depth_top5_notional"))
    notional = safe_float(row.get("notional"), default=0.0) or 0.0

    # Feasibility component: explicit True = full credit, False = 0,
    # missing = half-credit (no information).
    if feasible is True:
        feas_part = 1.0
    elif feasible is False:
        feas_part = 0.0
    else:
        feas_part = 0.5

    # Depth headroom vs notional: ratio of min(top5_long, top5_short) / notional.
    if long_top5 is not None and short_top5 is not None and notional > 0:
        headroom = min(long_top5, short_top5) / notional
        depth_part = max(0.0, min(1.0, headroom / 5.0))  # 5x headroom -> full
    else:
        depth_part = 0.5  # unknown -> half-credit

    # Cost component: 0 bps -> full, 25 bps -> 0.
    if cost is None:
        cost_part = 0.5
    elif cost <= 0:
        cost_part = 1.0
    elif cost >= 25.0:
        cost_part = 0.0
    else:
        cost_part = 1.0 - (cost / 25.0)

    raw = (feas_part * 0.5) + (depth_part * 0.25) + (cost_part * 0.25)
    score = _W_DEPTH_COST * raw
    return score, {
        "feasibility_part": round(feas_part, 4),
        "depth_part": round(depth_part, 4),
        "cost_part": round(cost_part, 4),
    }


def _score_completeness(missing: dict) -> tuple[float, dict]:
    """Penalise rows with many missing flags."""
    total = max(1, len(missing))
    missing_count = sum(1 for v in missing.values() if v)
    completeness = 1.0 - (missing_count / total)
    return _W_COMPLETENESS * completeness, {
        "missing_count": missing_count,
        "missing_total": total,
        "completeness_ratio": round(completeness, 4),
    }


def _hard_filter_pool(row: dict) -> list[str]:
    """Apply Pool v1 hard filters; return list of failing reasons (empty=pass)."""
    reasons: list[str] = []

    sym = (row.get("canonical_symbol") or row.get("symbol") or "").strip()
    if not sym:
        reasons.append("missing_symbol")

    long_ex = (row.get("long_exchange") or "").strip()
    short_ex = (row.get("short_exchange") or "").strip()
    if not long_ex:
        reasons.append("missing_long_exchange")
    if not short_ex:
        reasons.append("missing_short_exchange")
    if long_ex and short_ex and long_ex.lower() == short_ex.lower():
        reasons.append("same_exchange_pair")

    status = row.get("status") or row.get("state")
    if status is not None:
        if str(status).lower() not in {"live", "trading", "online", "active"}:
            reasons.append(f"status_not_live:{status}")

    age = safe_float(row.get("listing_age_days"))
    if age is not None and age < 14.0:
        reasons.append("listing_age_lt_14d")

    sa_long = row.get("settle_asset_long")
    sa_short = row.get("settle_asset_short")
    if sa_long is not None and sa_short is not None:
        if str(sa_long).upper() != str(sa_short).upper():
            reasons.append("settle_asset_mismatch")

    if row.get("depth_feasible") is False:
        reasons.append("depth_infeasible")

    return reasons


def compute_pool_score(row: dict) -> dict:
    """Compute PoolScore v1 for a single candidate-like row.

    Returns a dict with ``pool_score``, ``pool_score_components``,
    ``pool_filter_reasons``, ``missing_flags`` and ``pool_pass``.
    """
    if row is None:
        row = {}

    missing = compute_missing_flags(row)
    reasons = _hard_filter_pool(row)

    edge_bps, edge_source = _edge_bps(row)
    edge_score = _score_edge(edge_bps)
    trad_score, trad_detail = _score_tradability(row, missing)
    depth_score, depth_detail = _score_depth_cost(row)
    comp_score, comp_detail = _score_completeness(missing)

    pool_score = round(edge_score + trad_score + depth_score + comp_score, 4)

    components = {
        "edge": {
            "score": round(edge_score, 4),
            "weight": _W_EDGE,
            "edge_bps": edge_bps,
            "edge_source": edge_source,
        },
        "tradability": {
            "score": round(trad_score, 4),
            "weight": _W_TRADABILITY,
            **trad_detail,
        },
        "depth_cost": {
            "score": round(depth_score, 4),
            "weight": _W_DEPTH_COST,
            **depth_detail,
        },
        "completeness": {
            "score": round(comp_score, 4),
            "weight": _W_COMPLETENESS,
            **comp_detail,
        },
    }

    pool_pass = len(reasons) == 0

    return {
        "pool_score": pool_score,
        "pool_score_components": components,
        "pool_filter_reasons": reasons,
        "missing_flags": missing,
        "pool_pass": pool_pass,
    }


# ---------------------------------------------------------------------------
# OpportunityScore v1
# ---------------------------------------------------------------------------

_OPP_MIN_PNL_BPS = 25.0
_OPP_ALLOWED_TIERS = {"A", "B"}


def compute_opportunity_score(row: dict) -> dict:
    """Compute OpportunityScore v1 — real-time executability score 0..100."""
    if row is None:
        row = {}

    reasons: list[str] = []

    feasible = row.get("depth_feasible")
    if feasible is not True:
        reasons.append("depth_not_feasible")

    pnl = safe_float(row.get("depth_adjusted_pnl_bps"))
    if pnl is None or pnl < _OPP_MIN_PNL_BPS:
        reasons.append("depth_adjusted_pnl_lt_min")

    tier = (row.get("quality_tier") or "").upper()
    if tier not in _OPP_ALLOWED_TIERS:
        reasons.append(f"tier_not_allowed:{tier or 'none'}")

    cost = safe_float(row.get("total_entry_cost_bps"))
    notional = safe_float(row.get("notional"))
    infeas_reason = row.get("infeasibility_reason")

    # --- Sub-scores (only meaningful when not hard-rejected, but we always
    #     compute so callers can inspect what ranking *would* have been). ---

    # PnL component: 25 bps -> 0.5, 100 bps -> 1.0.
    if pnl is None or pnl <= 0:
        pnl_part = 0.0
    elif pnl >= 100.0:
        pnl_part = 1.0
    else:
        pnl_part = pnl / 100.0
    pnl_score = 50.0 * pnl_part

    # Cost component: 0 bps -> full, 25 bps -> 0.
    if cost is None:
        cost_part = 0.5
    elif cost <= 0:
        cost_part = 1.0
    elif cost >= 25.0:
        cost_part = 0.0
    else:
        cost_part = 1.0 - (cost / 25.0)
    cost_score = 20.0 * cost_part

    # Tier bonus: A=full, B=0.6, else 0.
    if tier == "A":
        tier_part = 1.0
    elif tier == "B":
        tier_part = 0.6
    else:
        tier_part = 0.0
    tier_score = 20.0 * tier_part

    # Feasibility component (binary).
    feas_score = 10.0 if feasible is True else 0.0

    opp_score = round(pnl_score + cost_score + tier_score + feas_score, 4)

    components = {
        "pnl": {"score": round(pnl_score, 4), "depth_adjusted_pnl_bps": pnl},
        "cost": {"score": round(cost_score, 4), "total_entry_cost_bps": cost},
        "tier": {"score": round(tier_score, 4), "quality_tier": tier or None},
        "feasibility": {
            "score": round(feas_score, 4),
            "depth_feasible": bool(feasible) if feasible is not None else None,
            "infeasibility_reason": infeas_reason,
        },
        "notional": notional,
    }

    opportunity_pass = len(reasons) == 0

    return {
        "opportunity_score": opp_score,
        "opportunity_score_components": components,
        "opportunity_filter_reasons": reasons,
        "opportunity_pass": opportunity_pass,
    }
