"""End-to-end training sample builder: snapshots -> features + labels -> DB."""
from __future__ import annotations

from datetime import datetime, timezone

from funding_sim_lab.storage.repository import (
    fetch_all_snapshots,
    insert_training_samples,
)
from funding_sim_lab.storage.schema import init_db
from funding_sim_lab.training.features import build_pair_features, iter_pairs_at_ts
from funding_sim_lab.training.labels import LOOKAHEAD_HORIZONS, compute_labels


LABEL_SOURCE = "realized_future_snapshots_v1"


def _group_by_ts(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["ts"], []).append(r)
    return out


def _snapshot_index(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    return {(r["ts"], r["canonical_symbol"], r["exchange"]): r for r in rows}


def build_training_samples(
    db_url: str,
    lookahead_cycles: int = 4,
    start_ts: str | None = None,
    end_ts: str | None = None,
    limit_symbols: list[str] | None = None,
) -> dict:
    """Scan `market_snapshots` and materialize rows into `training_samples`.

    Returns a summary: generated_pairs, inserted_samples, skipped_pairs,
    missing_future_labels.
    """
    init_db(db_url)
    horizons = tuple(h for h in LOOKAHEAD_HORIZONS if h <= lookahead_cycles) or (1,)

    rows = fetch_all_snapshots(db_url)
    if start_ts:
        rows = [r for r in rows if r["ts"] >= start_ts]
    if end_ts:
        rows = [r for r in rows if r["ts"] <= end_ts]
    if limit_symbols:
        wanted = {s.upper() for s in limit_symbols}
        rows = [r for r in rows if r["canonical_symbol"] in wanted]

    snap_index = _snapshot_index(rows)
    by_ts = _group_by_ts(rows)

    generated = 0
    skipped = 0
    missing_future = 0
    created_at = datetime.now(timezone.utc).isoformat()
    samples: list[dict] = []

    for ts, rows_at_ts in by_ts.items():
        for long_row, short_row in iter_pairs_at_ts(rows_at_ts):
            generated += 1
            feature = build_pair_features(long_row, short_row)
            labels = compute_labels(feature, snap_index, horizons=horizons)
            if all(
                labels.get(
                    f"label_net_pnl_{h}_cycle" if h == 1 else f"label_net_pnl_{h}_cycles"
                )
                is None
                for h in horizons
            ):
                missing_future += 1
                # Keep the sample (features are still valid for feature-only use)
            sample = {
                **feature,
                **labels,
                "label_source": LABEL_SOURCE,
                "created_at": created_at,
            }
            samples.append(sample)

    inserted = insert_training_samples(db_url, samples)
    skipped = generated - inserted
    return {
        "generated_pairs": generated,
        "inserted_samples": inserted,
        "skipped_pairs": skipped,
        "missing_future_labels": missing_future,
        "lookahead_cycles": lookahead_cycles,
    }
