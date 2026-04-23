"""Train a baseline model over `training_samples`.

Kept deliberately thin — all filtering and feature selection lives in
``dataset.py`` and all evaluation in ``evaluate.py``. This module only
picks the estimator, fits it with sample_weight, and persists artifacts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from funding_sim_lab.modeling.dataset import (
    CLASSIFICATION_TARGETS,
    REGRESSION_TARGETS,
    SYNTHETIC_TARGETS,
    Dataset,
    load_dataset,
    time_based_split,
)
from funding_sim_lab.modeling.evaluate import evaluate_model


ARTIFACTS_DIR = Path("artifacts/models")
TRAIN_VERSION = "baseline_v1"


@dataclass
class TrainResult:
    model_path: Path
    summary_path: Path
    summary: dict[str, Any]


def _build_classifier(model_kind: str):
    if model_kind == "logistic":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        solver="liblinear",
                        class_weight="balanced",
                    ),
                ),
            ]
        )
    if model_kind == "hgbt":
        return HistGradientBoostingClassifier(
            max_depth=4, max_iter=200, learning_rate=0.1, random_state=42
        )
    raise ValueError(f"Unknown model kind: {model_kind}")


def _fit_with_sample_weight(model, X, y, sample_weight):
    """Pipeline + sample_weight: route to the final step via step__name."""
    if isinstance(model, Pipeline):
        final_name = model.steps[-1][0]
        return model.fit(
            X, y, **{f"{final_name}__sample_weight": sample_weight}
        )
    return model.fit(X, y, sample_weight=sample_weight)


def train_baseline(
    db_url: str,
    *,
    target: str = "label_positive_2_cycles",
    model_kind: str = "logistic",
    min_quality_score: float | None = None,
    quality_bucket: str | None = None,
    real_real_only: bool = False,
    use_sample_weight: bool = True,
    test_fraction: float = 0.2,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
) -> TrainResult:
    """Load data, time-split, fit baseline, evaluate, persist."""
    if target not in CLASSIFICATION_TARGETS and target not in SYNTHETIC_TARGETS:
        if target in REGRESSION_TARGETS:
            raise NotImplementedError(
                "Regression baseline not yet implemented; use a classification "
                f"target from {CLASSIFICATION_TARGETS + tuple(SYNTHETIC_TARGETS)}"
            )
        raise ValueError(f"Unknown target: {target}")

    ds = load_dataset(
        db_url,
        target=target,
        min_quality_score=min_quality_score,
        quality_bucket=quality_bucket,
        real_real_only=real_real_only,
    )
    if len(ds) < 4:
        raise ValueError(
            f"Not enough samples to train a baseline (got {len(ds)}). "
            "Relax filters or run backfill / build-training-samples first."
        )
    train, test = time_based_split(ds, test_fraction=test_fraction)
    if len(np.unique(train.y)) < 2:
        raise ValueError(
            "Training split has only one class; cannot fit classifier. "
            "Relax filters or collect more diverse samples."
        )

    model = _build_classifier(model_kind)
    weights = train.sample_weight if use_sample_weight else np.ones_like(train.y, dtype=np.float64)
    _fit_with_sample_weight(model, train.X, train.y, weights)

    metrics = evaluate_model(model, test, task="classification")

    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{target}__{model_kind}__{ts}"
    model_path = artifacts_dir / f"{base}.joblib"
    summary_path = artifacts_dir / f"{base}.json"
    latest_model = artifacts_dir / "latest.joblib"
    latest_summary = artifacts_dir / "latest.json"

    joblib.dump(
        {
            "model": model,
            "feature_columns": list(ds.feature_columns),
            "target": target,
            "model_kind": model_kind,
            "train_version": TRAIN_VERSION,
        },
        model_path,
    )

    summary = {
        "train_version": TRAIN_VERSION,
        "target": target,
        "model_kind": model_kind,
        "feature_columns": list(ds.feature_columns),
        "filters": {
            "min_quality_score": min_quality_score,
            "quality_bucket": quality_bucket,
            "real_real_only": real_real_only,
        },
        "use_sample_weight": bool(use_sample_weight),
        "n_total": int(len(ds)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_positive_rate": round(float(np.mean(train.y > 0.5)), 4),
        "test_positive_rate": round(float(np.mean(test.y > 0.5)), 4) if len(test) else None,
        "train_weight_sum": round(float(np.sum(weights)), 4),
        "metrics": metrics,
        "model_path": str(model_path),
        "summary_path": str(summary_path),
        "created_at": ts,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    # Refresh "latest" pointers so evaluate-baseline can find the newest run.
    try:
        if latest_model.exists() or latest_model.is_symlink():
            latest_model.unlink()
        if latest_summary.exists() or latest_summary.is_symlink():
            latest_summary.unlink()
    except OSError:
        pass
    joblib.dump(
        {
            "model": model,
            "feature_columns": list(ds.feature_columns),
            "target": target,
            "model_kind": model_kind,
            "train_version": TRAIN_VERSION,
        },
        latest_model,
    )
    latest_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    return TrainResult(model_path=model_path, summary_path=summary_path, summary=summary)


def load_model_bundle(model_path: Path | str) -> dict[str, Any]:
    return joblib.load(Path(model_path))


def evaluate_baseline(
    db_url: str,
    model_path: Path | str | None = None,
    *,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    min_quality_score: float | None = None,
    quality_bucket: str | None = None,
    real_real_only: bool = False,
    test_fraction: float = 0.2,
) -> dict[str, Any]:
    """Re-evaluate a saved baseline on the chronological holdout."""
    path = Path(model_path) if model_path else Path(artifacts_dir) / "latest.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No model artifact at {path}")
    bundle = load_model_bundle(path)
    model = bundle["model"]
    target = bundle["target"]

    ds = load_dataset(
        db_url,
        target=target,
        min_quality_score=min_quality_score,
        quality_bucket=quality_bucket,
        real_real_only=real_real_only,
    )
    _train, test = time_based_split(ds, test_fraction=test_fraction)
    metrics = evaluate_model(model, test, task="classification")
    return {
        "model_path": str(path),
        "target": target,
        "model_kind": bundle.get("model_kind"),
        "n_total": int(len(ds)),
        "n_test": int(len(test)),
        "metrics": metrics,
    }
