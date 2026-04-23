"""Evaluation utilities: ML metrics + trading-oriented top-k ranking metrics."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from funding_sim_lab.modeling.dataset import Dataset


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return None


def _safe_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(average_precision_score(y_true, y_score))
    except ValueError:
        return None


def topk_ranking_metrics(
    y_score: np.ndarray,
    y_true: np.ndarray,
    pnl: np.ndarray,
    ks: tuple[int, ...] = (10, 20, 50),
) -> list[dict[str, Any]]:
    """For each k, sort samples by predicted score descending and report
    avg realized PnL, positive-PnL fraction, and classification hit rate."""
    results: list[dict[str, Any]] = []
    n = len(y_score)
    if n == 0:
        return [{"k": k, "count": 0} for k in ks]
    order = np.argsort(-y_score, kind="stable")
    for k in ks:
        eff_k = int(min(k, n))
        idx = order[:eff_k]
        topk_pnl = pnl[idx]
        topk_y = y_true[idx]
        results.append(
            {
                "k": k,
                "effective_k": eff_k,
                "avg_pnl": round(float(np.mean(topk_pnl)), 8),
                "sum_pnl": round(float(np.sum(topk_pnl)), 8),
                "positive_pnl_fraction": round(
                    float(np.mean(topk_pnl > 0.0)), 4
                ),
                "classification_hit_rate": round(float(np.mean(topk_y > 0.5)), 4),
            }
        )
    return results


def evaluate_model(
    model: Any,
    test: Dataset,
    *,
    task: str = "classification",
    threshold: float = 0.5,
    ks: tuple[int, ...] = (10, 20, 50),
) -> dict[str, Any]:
    """Compute both ML metrics and trading-oriented top-k ranking metrics."""
    if len(test) == 0:
        return {
            "n_test": 0,
            "ml_metrics": {},
            "topk": [{"k": k, "count": 0} for k in ks],
            "task": task,
        }
    X = test.X
    y = test.y
    pnl = test.pnl
    if task == "classification":
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X)[:, 1]
        elif hasattr(model, "decision_function"):
            raw = model.decision_function(X)
            y_score = 1.0 / (1.0 + np.exp(-raw))
        else:
            y_score = model.predict(X).astype(np.float64)
        y_pred = (y_score >= threshold).astype(np.int64)
        ml = {
            "roc_auc": _safe_auc(y, y_score),
            "pr_auc": _safe_pr_auc(y, y_score),
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "precision": round(
                float(precision_score(y, y_pred, zero_division=0.0)), 4
            ),
            "recall": round(float(recall_score(y, y_pred, zero_division=0.0)), 4),
            "positive_rate": round(float(np.mean(y > 0.5)), 4),
        }
    else:
        y_score = model.predict(X).astype(np.float64)
        err = y_score - y
        ml = {
            "mae": round(float(np.mean(np.abs(err))), 8),
            "rmse": round(float(np.sqrt(np.mean(err * err))), 8),
            "mean_y": round(float(np.mean(y)), 8),
        }

    topk = topk_ranking_metrics(y_score, y.astype(np.float64), pnl, ks=ks)
    return {
        "n_test": int(len(test)),
        "ml_metrics": ml,
        "topk": topk,
        "task": task,
    }
