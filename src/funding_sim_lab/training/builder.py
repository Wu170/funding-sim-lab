"""End-to-end training sample builder: snapshots -> features + labels -> DB.

Supports tolerance-based pairing across exchanges and tolerance-based
future snapshot lookup for labels. With `alignment_tolerance_seconds=0`
the behaviour is identical to exact-timestamp matching (legacy default).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from funding_sim_lab.costs import CostProfile, get_profile
from funding_sim_lab.costs.profiles import DEFAULT_PROFILE_NAME
from funding_sim_lab.storage.repository import (
    fetch_snapshots_in_range,
    insert_training_samples,
)
from funding_sim_lab.storage.schema import init_db
from funding_sim_lab.training.alignment import (
    build_nearest_index,
    find_nearest,
    iter_pairs_with_tolerance,
    make_nearest_lookup,
    parse_ts,
)
from funding_sim_lab.training.features import NOTIONAL, build_pair_features
from funding_sim_lab.training.labels import LOOKAHEAD_HORIZONS, compute_labels
from funding_sim_lab.training.quality import compute_pair_quality, meets_filters


LABEL_SOURCE = "realized_future_snapshots_v1"
FEATURE_VERSION = "v2_funding_edge"
LABEL_VERSION = "v3_cost_profile"

NOTIONAL_MODES: tuple[str, ...] = ("fixed", "quality_scaled")

# Lookup tolerance for the historical OI-change features. Real feeds
# arrive on 1h granularity so we need non-zero slack to hit the nearest
# bucket.
_OI_CHANGE_TOLERANCE_SECONDS = 3600


def _resolve_notional(base: float, mode: str, quality_score: float | None) -> float:
    """Return the per-sample notional under the requested mode.

    ``fixed`` returns ``base`` unchanged. ``quality_scaled`` multiplies by
    ``max(0.25, quality_score)`` so low-quality pairs trade smaller.
    """
    if mode == "fixed" or quality_score is None:
        return float(base)
    if mode == "quality_scaled":
        scale = max(0.25, min(1.0, float(quality_score)))
        return round(float(base) * scale, 6)
    return float(base)


def _all_horizons_missing(labels: dict, horizons: tuple[int, ...]) -> bool:
    return all(
        labels.get(
            f"label_net_pnl_{h}_cycle" if h == 1 else f"label_net_pnl_{h}_cycles"
        )
        is None
        for h in horizons
    )


def _any_horizon_missing(labels: dict, horizons: tuple[int, ...]) -> bool:
    return any(
        labels.get(
            f"label_net_pnl_{h}_cycle" if h == 1 else f"label_net_pnl_{h}_cycles"
        )
        is None
        for h in horizons
    )


def _oi_pct_change(
    index, canonical_symbol: str, exchange: str, ts_now: datetime, current_oi, delta: timedelta
) -> float | None:
    """Return (oi_now - oi_past) / oi_past using nearest-point lookup."""
    if current_oi is None:
        return None
    try:
        cur = float(current_oi)
    except (TypeError, ValueError):
        return None
    past_target = ts_now - delta
    row, _ = find_nearest(
        index, canonical_symbol, exchange, past_target, _OI_CHANGE_TOLERANCE_SECONDS
    )
    if row is None:
        return None
    past = row.get("open_interest")
    if past in (None, 0, 0.0):
        return None
    try:
        past_f = float(past)
    except (TypeError, ValueError):
        return None
    if past_f <= 0:
        return None
    return round((cur - past_f) / past_f, 8)


def _oi_change_features(
    index,
    long_row: dict,
    short_row: dict,
) -> dict:
    """Compute 1h / 8h OI pct-change features for both sides plus diffs.

    All six fields default to ``None`` — the dataset loader fills zero.
    """
    out = {
        "oi_change_1h_long": None,
        "oi_change_1h_short": None,
        "oi_change_diff_1h": None,
        "oi_change_8h_long": None,
        "oi_change_8h_short": None,
        "oi_change_diff_8h": None,
    }
    ts_long = parse_ts(long_row["ts"])
    ts_short = parse_ts(short_row["ts"])
    for label, delta in (("1h", timedelta(hours=1)), ("8h", timedelta(hours=8))):
        long_chg = _oi_pct_change(
            index, long_row["canonical_symbol"], long_row["exchange"],
            ts_long, long_row.get("open_interest"), delta,
        )
        short_chg = _oi_pct_change(
            index, short_row["canonical_symbol"], short_row["exchange"],
            ts_short, short_row.get("open_interest"), delta,
        )
        out[f"oi_change_{label}_long"] = long_chg
        out[f"oi_change_{label}_short"] = short_chg
        if long_chg is not None and short_chg is not None:
            out[f"oi_change_diff_{label}"] = round(long_chg - short_chg, 8)
    return out


def build_training_samples(
    db_url: str,
    lookahead_cycles: int = 4,
    start_ts: str | None = None,
    end_ts: str | None = None,
    limit_symbols: list[str] | None = None,
    symbols: list[str] | None = None,
    exchanges: list[str] | None = None,
    alignment_tolerance_seconds: int = 0,
    is_placeholder_data: bool | None = None,
    min_quality_score: float | None = None,
    require_real_real: bool = False,
    require_mark_price_both: bool = False,
    require_volume_both: bool = False,
    require_open_interest_both: bool = False,
    require_spread_both: bool = False,
    cost_profile: "str | CostProfile | None" = None,
    notional: float = NOTIONAL,
    notional_mode: str = "fixed",
) -> dict:
    """Materialize rows into `training_samples` with tolerance-based alignment.

    ``cost_profile`` selects the cost model used for label PnL. See
    :mod:`funding_sim_lab.costs` for available profiles. Default is
    ``naive_fixed`` which reproduces the pre-v3 fixed 4-bps assumption.

    ``notional_mode`` supports ``fixed`` (use ``notional`` verbatim) or
    ``quality_scaled`` (scale notional by pair_quality_score, floor 0.25x).
    """
    init_db(db_url)
    horizons = tuple(h for h in LOOKAHEAD_HORIZONS if h <= lookahead_cycles) or (1,)

    if notional_mode not in NOTIONAL_MODES:
        raise ValueError(
            f"Unknown notional_mode {notional_mode!r}. Known: {NOTIONAL_MODES}"
        )
    if isinstance(cost_profile, CostProfile):
        profile = cost_profile
    else:
        profile = get_profile(cost_profile or DEFAULT_PROFILE_NAME)

    effective_symbols = symbols or limit_symbols
    rows = fetch_snapshots_in_range(
        db_url=db_url,
        start_ts=start_ts,
        end_ts=end_ts,
        symbols=effective_symbols,
        exchanges=exchanges,
    )

    nearest_index = build_nearest_index(rows)
    lookup = make_nearest_lookup(nearest_index, alignment_tolerance_seconds)

    generated = 0
    matched = 0
    missing_future = 0
    partially_labeled = 0
    created_at = datetime.now(timezone.utc).isoformat()
    alignment_method = (
        "exact" if alignment_tolerance_seconds == 0 else "nearest_within_tolerance"
    )
    # Heuristic default: if only mock/demo exchanges are present treat as placeholder.
    if is_placeholder_data is None:
        exch_present = {r["exchange"] for r in rows}
        is_placeholder_data = bool(exch_present) and exch_present <= {"mock", "demo"}

    samples: list[dict] = []
    quality_filtered_out = 0
    bucket_counts: dict[str, int] = {"high": 0, "medium": 0, "low": 0}
    positive_label_counts: dict[int, int] = {h: 0 for h in horizons}
    for long_row, short_row, _dt in iter_pairs_with_tolerance(
        rows, alignment_tolerance_seconds
    ):
        generated += 1
        matched += 1
        feature = build_pair_features(long_row, short_row)
        oi_changes = _oi_change_features(nearest_index, long_row, short_row)
        quality = compute_pair_quality(long_row, short_row)
        effective_notional = _resolve_notional(
            notional, notional_mode, quality["pair_quality_score"]
        )
        labels = compute_labels(
            feature,
            lookup,
            horizons=horizons,
            cost_profile=profile,
            notional=effective_notional,
            long_snapshot=long_row,
            short_snapshot=short_row,
        )
        if _all_horizons_missing(labels, horizons):
            missing_future += 1
        elif _any_horizon_missing(labels, horizons):
            partially_labeled += 1
        for h in horizons:
            key = f"label_positive_{h}_cycle" if h == 1 else f"label_positive_{h}_cycles"
            if labels.get(key) == 1:
                positive_label_counts[h] += 1
        sample = {
            **feature,
            **oi_changes,
            **labels,
            **quality,
            "label_source": LABEL_SOURCE,
            "alignment_method": alignment_method,
            "alignment_tolerance_seconds": int(alignment_tolerance_seconds),
            "label_horizon_count": len(horizons),
            "is_placeholder_data": bool(is_placeholder_data),
            "feature_version": FEATURE_VERSION,
            "label_version": LABEL_VERSION,
            "created_at": created_at,
        }
        if not meets_filters(
            sample,
            min_quality_score=min_quality_score,
            require_real_real=require_real_real,
            require_mark_price_both=require_mark_price_both,
            require_volume_both=require_volume_both,
            require_open_interest_both=require_open_interest_both,
            require_spread_both=require_spread_both,
        ):
            quality_filtered_out += 1
            continue
        bucket_counts[sample["quality_bucket"]] = (
            bucket_counts.get(sample["quality_bucket"], 0) + 1
        )
        samples.append(sample)

    inserted = insert_training_samples(db_url, samples)
    # `unmatched_pairs` = pairs attempted but whose short side was not found
    # within tolerance. `iter_pairs_with_tolerance` currently skips unmatched
    # silently, so unmatched_pairs is derivable by counting anchor snapshots
    # without a partner. We surface it by recomputing here.
    unmatched_pairs = _count_unmatched_anchors(
        rows, nearest_index, alignment_tolerance_seconds
    )

    return {
        "generated_pairs": generated,
        "matched_pairs": matched,
        "unmatched_pairs": unmatched_pairs,
        "inserted_samples": inserted,
        "skipped_pairs": generated - inserted - quality_filtered_out,
        "quality_filtered_out": quality_filtered_out,
        "quality_bucket_counts": bucket_counts,
        "missing_future_labels": missing_future,
        "partially_labeled_samples": partially_labeled,
        "positive_label_counts": positive_label_counts,
        "alignment_method": alignment_method,
        "alignment_tolerance_seconds": int(alignment_tolerance_seconds),
        "lookahead_cycles": lookahead_cycles,
        "feature_version": FEATURE_VERSION,
        "label_version": LABEL_VERSION,
        "cost_profile": profile.name,
        "notional": float(notional),
        "notional_mode": notional_mode,
    }


def _count_unmatched_anchors(
    rows: list[dict], nearest_index, tolerance_seconds: int
) -> int:
    from funding_sim_lab.training.alignment import find_nearest, parse_ts

    exch_by_sym: dict[str, set[str]] = {}
    for r in rows:
        exch_by_sym.setdefault(r["canonical_symbol"], set()).add(r["exchange"])
    unmatched = 0
    for r in rows:
        sym = r["canonical_symbol"]
        others = exch_by_sym.get(sym, set()) - {r["exchange"]}
        if not others:
            continue
        target = parse_ts(r["ts"])
        for other in others:
            hit, _ = find_nearest(
                nearest_index, sym, other, target, tolerance_seconds
            )
            if hit is None:
                unmatched += 1
    return unmatched
