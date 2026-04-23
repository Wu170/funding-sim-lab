"""Dataset loader that turns `training_samples` rows into (X, y, weight).

Kept deliberately simple: feature list is hard-coded, missing values are
filled with zero (open_interest / volume fields often legitimately zero),
and filters mirror the CLI flags on ``show-training-samples``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from funding_sim_lab.storage.repository import fetch_training_samples


FEATURE_COLUMNS: tuple[str, ...] = (
    "funding_rate_long",
    "funding_rate_short",
    "funding_edge",
    "funding_edge_bps",
    "premium_long",
    "premium_short",
    "premium_diff",
    "mark_price_long",
    "mark_price_short",
    "index_price_long",
    "index_price_short",
    "spread_cost_bps_est",
    "volume_24h_long",
    "volume_24h_short",
    "open_interest_long",
    "open_interest_short",
    "funding_interval_hours_long",
    "funding_interval_hours_short",
    # v3 derived features — fully supported by dataset loader (NaN -> 0).
    "open_interest_diff",
    "open_interest_ratio",
    "volume_ratio",
    "mark_index_basis_long",
    "mark_index_basis_short",
    "basis_diff",
    # v4 OI-change features — populated by builder when OI history is available.
    "oi_change_1h_long",
    "oi_change_1h_short",
    "oi_change_diff_1h",
    "oi_change_8h_long",
    "oi_change_8h_short",
    "oi_change_diff_8h",
)

CLASSIFICATION_TARGETS: tuple[str, ...] = (
    "label_positive_1_cycle",
    "label_positive_2_cycles",
    "label_positive_3_cycles",
    "label_positive_4_cycles",
)

# Synthetic median-split targets. Real funding-edge vs fees often makes
# `label_positive_k_cycles` collapse to all-zero on short histories, so we
# also expose a relative ranker: "above-median net PnL at horizon k".
SYNTHETIC_TARGETS: dict[str, str] = {
    "label_pnl_above_median_1_cycle": "label_net_pnl_1_cycle",
    "label_pnl_above_median_2_cycles": "label_net_pnl_2_cycles",
    "label_pnl_above_median_3_cycles": "label_net_pnl_3_cycles",
    "label_pnl_above_median_4_cycles": "label_net_pnl_4_cycles",
}

REGRESSION_TARGETS: tuple[str, ...] = (
    "label_net_pnl_1_cycle",
    "label_net_pnl_2_cycles",
    "label_net_pnl_3_cycles",
    "label_net_pnl_4_cycles",
)


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    sample_weight: np.ndarray
    ts: np.ndarray  # ISO timestamps, one per row, used for time-based split
    pnl: np.ndarray  # realized label_net_pnl_2_cycles for ranking evaluation
    feature_columns: tuple[str, ...]
    target: str
    rows: list[dict]

    def __len__(self) -> int:  # pragma: no cover - trivial
        return int(self.X.shape[0])


def _coerce_float(val) -> float:
    if val is None:
        return 0.0
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    if np.isnan(f):
        return 0.0
    return f


def load_dataset(
    db_url: str,
    target: str = "label_positive_2_cycles",
    *,
    min_quality_score: float | None = None,
    quality_bucket: str | None = None,
    real_real_only: bool = False,
    pnl_column: str = "label_net_pnl_2_cycles",
    limit: int = 100_000,
) -> Dataset:
    """Load a filtered slice of ``training_samples`` as arrays.

    Rows with a NULL target (missing future label) are dropped to keep the
    training matrix well-defined.
    """
    if (
        target not in CLASSIFICATION_TARGETS
        and target not in REGRESSION_TARGETS
        and target not in SYNTHETIC_TARGETS
    ):
        raise ValueError(
            f"Unknown target {target!r}. "
            f"Choose from: "
            f"{CLASSIFICATION_TARGETS + tuple(SYNTHETIC_TARGETS) + REGRESSION_TARGETS}"
        )

    source_col = SYNTHETIC_TARGETS.get(target, target)
    rows = fetch_training_samples(
        db_url,
        limit=limit,
        min_quality_score=min_quality_score,
        quality_bucket=quality_bucket,
        real_real_only=real_real_only,
    )
    kept: list[dict] = [r for r in rows if r.get(source_col) is not None]

    if not kept:
        empty = np.zeros((0, len(FEATURE_COLUMNS)), dtype=np.float64)
        return Dataset(
            X=empty,
            y=np.zeros((0,), dtype=np.float64),
            sample_weight=np.zeros((0,), dtype=np.float64),
            ts=np.array([], dtype=object),
            pnl=np.zeros((0,), dtype=np.float64),
            feature_columns=FEATURE_COLUMNS,
            target=target,
            rows=[],
        )

    X = np.asarray(
        [[_coerce_float(r.get(c)) for c in FEATURE_COLUMNS] for r in kept],
        dtype=np.float64,
    )
    if target in CLASSIFICATION_TARGETS:
        y = np.asarray([int(r[target]) for r in kept], dtype=np.int64)
    elif target in SYNTHETIC_TARGETS:
        pnl_values = np.asarray(
            [_coerce_float(r[source_col]) for r in kept], dtype=np.float64
        )
        median = float(np.median(pnl_values))
        y = (pnl_values > median).astype(np.int64)
    else:
        y = np.asarray([_coerce_float(r[target]) for r in kept], dtype=np.float64)
    sw = np.asarray(
        [_coerce_float(r.get("pair_quality_score") or 0.0) for r in kept],
        dtype=np.float64,
    )
    # Guard against all-zero weights so sklearn can still fit: fall back to 1s.
    if not np.any(sw > 0):
        sw = np.ones_like(sw)
    ts = np.asarray([r["ts"] for r in kept], dtype=object)
    pnl = np.asarray(
        [_coerce_float(r.get(pnl_column) or 0.0) for r in kept], dtype=np.float64
    )
    return Dataset(
        X=X,
        y=y,
        sample_weight=sw,
        ts=ts,
        pnl=pnl,
        feature_columns=FEATURE_COLUMNS,
        target=target,
        rows=kept,
    )


def time_based_split(
    dataset: Dataset, test_fraction: float = 0.2
) -> tuple[Dataset, Dataset]:
    """Chronological split — earliest rows train, latest rows test.

    Rows are sorted by timestamp so no future information leaks into the
    training set even if the input was ordered differently.
    """
    if len(dataset) == 0:
        return dataset, dataset
    order = np.argsort(dataset.ts, kind="stable")
    cut = int(len(dataset) * (1.0 - test_fraction))
    cut = max(1, min(len(dataset) - 1, cut)) if len(dataset) >= 2 else len(dataset)
    train_idx = order[:cut]
    test_idx = order[cut:]

    def _slice(idx: np.ndarray) -> Dataset:
        return Dataset(
            X=dataset.X[idx],
            y=dataset.y[idx],
            sample_weight=dataset.sample_weight[idx],
            ts=dataset.ts[idx],
            pnl=dataset.pnl[idx],
            feature_columns=dataset.feature_columns,
            target=dataset.target,
            rows=[dataset.rows[i] for i in idx],
        )

    return _slice(train_idx), _slice(test_idx)
