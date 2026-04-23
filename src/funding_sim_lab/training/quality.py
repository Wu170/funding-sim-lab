"""Explainable pair-level quality scoring for training samples.

Inputs are two canonical ``market_snapshots`` rows (long side + short side)
as returned by the repository. We read `source_type`,
`field_completeness_score` and `placeholder_fields_json` written by the v3
normalizer and produce a compact, fully-deterministic score plus an
explanation blob (`quality_reason_json`). No ML, no hidden thresholds.

Scoring formula (v1)::

    base   = min(long_completeness, short_completeness)
    score  = base
    score += 0.15   if both sides are source_type == "real_api"
    score += 0.15   if mark_price is real on BOTH sides
    score += 0.10   if volume_24h is real on BOTH sides
    score += 0.15   if open_interest is real on BOTH sides
    score += 0.10   if bid_ask_spread_bps is real on BOTH sides
    score *= 0.5    if either side is NOT real_api (mock/demo penalty)
    score -= 0.05   if total placeholder fields across both sides >= 8
    score  = clip(score, 0.0, 1.0)

Buckets::

    high   >= 0.50
    medium >= 0.25
    low    <  0.25
"""
from __future__ import annotations

import json
from typing import Any


QUALITY_VERSION = "v1"

# Bucket thresholds — kept as module constants so tests and CLI can import.
BUCKET_HIGH_MIN = 0.50
BUCKET_MEDIUM_MIN = 0.25


def _load_placeholders(row: dict[str, Any]) -> set[str]:
    raw = row.get("placeholder_fields_json")
    if not raw:
        return set()
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return set()
    if isinstance(parsed, list):
        return {str(x) for x in parsed}
    return set()


def bucket_for_score(score: float) -> str:
    if score >= BUCKET_HIGH_MIN:
        return "high"
    if score >= BUCKET_MEDIUM_MIN:
        return "medium"
    return "low"


def compute_pair_quality(long_row: dict[str, Any], short_row: dict[str, Any]) -> dict:
    """Return the per-sample quality block to merge into a training sample."""
    long_comp = float(long_row.get("field_completeness_score") or 0.0)
    short_comp = float(short_row.get("field_completeness_score") or 0.0)
    long_ph = _load_placeholders(long_row)
    short_ph = _load_placeholders(short_row)
    long_src = str(long_row.get("source_type") or "unknown")
    short_src = str(short_row.get("source_type") or "unknown")

    is_real_real = long_src == "real_api" and short_src == "real_api"
    has_mark_both = "mark_price" not in long_ph and "mark_price" not in short_ph
    has_volume_both = "volume_24h" not in long_ph and "volume_24h" not in short_ph
    has_open_interest_both = (
        "open_interest" not in long_ph and "open_interest" not in short_ph
    )
    has_spread_both = (
        "bid_ask_spread_bps" not in long_ph
        and "bid_ask_spread_bps" not in short_ph
    )

    base = min(long_comp, short_comp)
    score = base
    bonuses: dict[str, float] = {}
    if is_real_real:
        score += 0.15
        bonuses["real_real_pair"] = 0.15
    if has_mark_both:
        score += 0.15
        bonuses["mark_price_both"] = 0.15
    if has_volume_both:
        score += 0.10
        bonuses["volume_24h_both"] = 0.10
    if has_open_interest_both:
        score += 0.15
        bonuses["open_interest_both"] = 0.15
    if has_spread_both:
        score += 0.10
        bonuses["spread_both"] = 0.10

    penalties: dict[str, float | str] = {}
    if not is_real_real:
        score *= 0.5
        penalties["non_real_api_halves_score"] = 0.5
    placeholder_total = len(long_ph) + len(short_ph)
    if placeholder_total >= 8:
        score -= 0.05
        penalties["many_placeholders"] = -0.05

    score = round(max(0.0, min(1.0, score)), 4)
    bucket = bucket_for_score(score)

    reason = {
        "base_min_completeness": round(base, 4),
        "long_completeness": round(long_comp, 4),
        "short_completeness": round(short_comp, 4),
        "long_source_type": long_src,
        "short_source_type": short_src,
        "long_placeholders": sorted(long_ph),
        "short_placeholders": sorted(short_ph),
        "bonuses": bonuses,
        "penalties": penalties,
        "final_score": score,
        "bucket": bucket,
        "quality_version": QUALITY_VERSION,
    }

    return {
        "long_field_completeness_score": round(long_comp, 4),
        "short_field_completeness_score": round(short_comp, 4),
        "long_source_type": long_src,
        "short_source_type": short_src,
        "long_placeholder_count": len(long_ph),
        "short_placeholder_count": len(short_ph),
        "pair_quality_score": score,
        "quality_bucket": bucket,
        "is_real_real_pair": bool(is_real_real),
        "has_mark_price_both": bool(has_mark_both),
        "has_volume_both": bool(has_volume_both),
        "has_open_interest_both": bool(has_open_interest_both),
        "has_spread_both": bool(has_spread_both),
        "quality_version": QUALITY_VERSION,
        "quality_reason_json": json.dumps(reason, ensure_ascii=False, sort_keys=True),
    }


def meets_filters(
    sample: dict[str, Any],
    *,
    min_quality_score: float | None = None,
    quality_bucket: str | None = None,
    require_real_real: bool = False,
    require_mark_price_both: bool = False,
    require_volume_both: bool = False,
    require_open_interest_both: bool = False,
    require_spread_both: bool = False,
) -> bool:
    """Return True iff ``sample`` passes every enabled filter."""
    if min_quality_score is not None and (
        sample.get("pair_quality_score") or 0.0
    ) < float(min_quality_score):
        return False
    if quality_bucket and sample.get("quality_bucket") != quality_bucket:
        return False
    if require_real_real and not sample.get("is_real_real_pair"):
        return False
    if require_mark_price_both and not sample.get("has_mark_price_both"):
        return False
    if require_volume_both and not sample.get("has_volume_both"):
        return False
    if require_open_interest_both and not sample.get("has_open_interest_both"):
        return False
    if require_spread_both and not sample.get("has_spread_both"):
        return False
    return True
