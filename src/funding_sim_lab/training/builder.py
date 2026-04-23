"""End-to-end training sample builder: snapshots -> features + labels -> DB.

Supports tolerance-based pairing across exchanges and tolerance-based
future snapshot lookup for labels. With `alignment_tolerance_seconds=0`
the behaviour is identical to exact-timestamp matching (legacy default).
"""
from __future__ import annotations

from datetime import datetime, timezone

from funding_sim_lab.storage.repository import (
    fetch_snapshots_in_range,
    insert_training_samples,
)
from funding_sim_lab.storage.schema import init_db
from funding_sim_lab.training.alignment import (
    build_nearest_index,
    iter_pairs_with_tolerance,
    make_nearest_lookup,
)
from funding_sim_lab.training.features import build_pair_features
from funding_sim_lab.training.labels import LOOKAHEAD_HORIZONS, compute_labels
from funding_sim_lab.training.quality import compute_pair_quality, meets_filters


LABEL_SOURCE = "realized_future_snapshots_v1"
FEATURE_VERSION = "v2_funding_edge"
LABEL_VERSION = "v2_tolerance_aligned"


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
) -> dict:
    """Materialize rows into `training_samples` with tolerance-based alignment.

    `limit_symbols` is an alias for `symbols` kept for backwards compatibility.
    Quality filters are applied AFTER scoring so the ``generated_pairs`` /
    ``quality_filtered_out`` counts are both reported.
    """
    init_db(db_url)
    horizons = tuple(h for h in LOOKAHEAD_HORIZONS if h <= lookahead_cycles) or (1,)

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
    for long_row, short_row, _dt in iter_pairs_with_tolerance(
        rows, alignment_tolerance_seconds
    ):
        generated += 1
        matched += 1
        feature = build_pair_features(long_row, short_row)
        labels = compute_labels(feature, lookup, horizons=horizons)
        if _all_horizons_missing(labels, horizons):
            missing_future += 1
        elif _any_horizon_missing(labels, horizons):
            partially_labeled += 1
        quality = compute_pair_quality(long_row, short_row)
        sample = {
            **feature,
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
        "alignment_method": alignment_method,
        "alignment_tolerance_seconds": int(alignment_tolerance_seconds),
        "lookahead_cycles": lookahead_cycles,
        "feature_version": FEATURE_VERSION,
        "label_version": LABEL_VERSION,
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
