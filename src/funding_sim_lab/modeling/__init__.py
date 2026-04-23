"""Baseline modeling pipeline (v1): dataset loader, trainer, evaluator."""
from funding_sim_lab.modeling.dataset import FEATURE_COLUMNS, load_dataset
from funding_sim_lab.modeling.evaluate import evaluate_model
from funding_sim_lab.modeling.train import train_baseline

__all__ = [
    "FEATURE_COLUMNS",
    "load_dataset",
    "train_baseline",
    "evaluate_model",
]
