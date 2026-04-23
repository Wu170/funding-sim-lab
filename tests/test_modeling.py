"""Tests for the baseline modeling pipeline (no network, no real model tuning)."""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.data.snapshot import MarketSnapshot
from funding_sim_lab.modeling.dataset import (
    FEATURE_COLUMNS,
    load_dataset,
    time_based_split,
)
from funding_sim_lab.modeling.evaluate import evaluate_model, topk_ranking_metrics
from funding_sim_lab.modeling.train import evaluate_baseline, train_baseline
from funding_sim_lab.storage.repository import insert_market_snapshots
from funding_sim_lab.storage.schema import init_db
from funding_sim_lab.training import build_training_samples


# ---------- helpers ----------


@pytest.fixture
def empty_db_url() -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    Path(tmp.name).unlink(missing_ok=True)
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


def _seed_learnable_snapshots(db_url: str, n_timestamps: int = 40) -> None:
    """Seed 2 exchanges across n_timestamps points. Rates are deterministic:
    long_rate < short_rate at roughly half of timestamps and > at the other
    half, producing a roughly balanced binary label with a linear signal."""
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    snaps: list[MarketSnapshot] = []
    for i in range(n_timestamps):
        ts = (base + timedelta(hours=8 * i)).isoformat()
        # Signal cycles through 5 values; large-enough amplitude that
        # realized 2-cycle funding PnL crosses the ~$8 fixed fee threshold
        # in both directions, yielding a roughly balanced 0/1 label.
        signal = (i % 5) / 4.0 - 0.5  # in {-0.5, -0.25, 0.0, 0.25, 0.5}
        long_rate = 0.001 * (1.0 - signal)
        short_rate = 0.001 * (1.0 + signal)
        for ex, rate in (("binance", long_rate), ("bybit", short_rate)):
            snaps.append(
                MarketSnapshot(
                    ts=ts, exchange=ex, symbol="BTCUSDT",
                    canonical_symbol="BTCUSDT", venue_symbol="BTCUSDT",
                    contract_type="perpetual", base_asset="BTC",
                    quote_asset="USDT", settle_asset="USDT",
                    funding_interval_hours=8, funding_rate=rate,
                    mark_price=65000.0 + i, index_price=64990.0 + i,
                    premium=(65000.0 + i - (64990.0 + i)) / (64990.0 + i),
                    bid_ask_spread_bps=1.0, volume_24h=1e9,
                    open_interest=50_000.0, next_funding_time=ts,
                    source_type="real_api", field_completeness_score=1.0,
                    placeholder_fields_json=json.dumps([]),
                    normalization_version="v3_quality_metadata",
                )
            )
    insert_market_snapshots(db_url, snaps)


def _seed_mock_snapshots(db_url: str, n_timestamps: int = 10) -> None:
    base = datetime(2024, 12, 1, tzinfo=timezone.utc)
    snaps: list[MarketSnapshot] = []
    for i in range(n_timestamps):
        ts = (base + timedelta(hours=8 * i)).isoformat()
        for ex in ("mock", "demo"):
            snaps.append(
                MarketSnapshot(
                    ts=ts, exchange=ex, symbol="ETHUSDT",
                    canonical_symbol="ETHUSDT", venue_symbol="ETHUSDT",
                    contract_type="perpetual", base_asset="ETH",
                    quote_asset="USDT", settle_asset="USDT",
                    funding_interval_hours=8, funding_rate=0.00005,
                    mark_price=3400.0, index_price=3400.0, premium=0.0,
                    bid_ask_spread_bps=0.0, volume_24h=0.0,
                    open_interest=None, next_funding_time=ts,
                    source_type="mock",
                    field_completeness_score=round(1 / 6, 4),
                    placeholder_fields_json=json.dumps(
                        ["volume_24h", "open_interest", "bid_ask_spread_bps",
                         "next_funding_time", "index_price"]
                    ),
                    normalization_version="v3_quality_metadata",
                )
            )
    insert_market_snapshots(db_url, snaps)


def _build_samples(db_url: str) -> None:
    build_training_samples(
        db_url, lookahead_cycles=2, alignment_tolerance_seconds=0
    )


# ---------- dataset ----------


def test_load_dataset_shapes(empty_db_url: str) -> None:
    _seed_learnable_snapshots(empty_db_url, n_timestamps=40)
    _build_samples(empty_db_url)
    ds = load_dataset(empty_db_url, target="label_positive_2_cycles")
    assert ds.X.shape[0] > 0
    assert ds.X.shape[1] == len(FEATURE_COLUMNS)
    assert ds.y.shape[0] == ds.X.shape[0]
    assert ds.sample_weight.shape[0] == ds.X.shape[0]
    assert ds.pnl.shape[0] == ds.X.shape[0]
    # sample_weight should equal pair_quality_score => here all >= 0 <= 1
    assert ds.sample_weight.min() >= 0.0 and ds.sample_weight.max() <= 1.0
    # Targets (positive-cycle label) must be 0/1 only.
    assert set(np.unique(ds.y).tolist()).issubset({0, 1})


def test_quality_filtering_changes_sample_count(empty_db_url: str) -> None:
    _seed_learnable_snapshots(empty_db_url, n_timestamps=20)
    _seed_mock_snapshots(empty_db_url, n_timestamps=10)
    _build_samples(empty_db_url)
    all_ds = load_dataset(empty_db_url)
    real_ds = load_dataset(empty_db_url, real_real_only=True)
    assert len(real_ds) <= len(all_ds)
    assert len(real_ds) > 0
    # Mock pairs are present in the full set but dropped by real_real_only.
    assert len(all_ds) > len(real_ds)


def test_time_split_has_no_leakage(empty_db_url: str) -> None:
    _seed_learnable_snapshots(empty_db_url, n_timestamps=40)
    _build_samples(empty_db_url)
    ds = load_dataset(empty_db_url, real_real_only=True)
    train, test = time_based_split(ds, test_fraction=0.25)
    assert len(train) > 0 and len(test) > 0
    assert len(train) + len(test) == len(ds)
    # Every test ts must be >= every train ts (chronological holdout).
    assert train.ts.max() <= test.ts.min()


def test_topk_ranking_metrics() -> None:
    # 5 samples: score order is [s0, s1, s2, s3, s4]; highest score = s4.
    y_score = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
    y_true = np.array([0, 0, 1, 1, 1])
    pnl = np.array([-1.0, -1.0, 2.0, 2.0, 3.0])
    r = topk_ranking_metrics(y_score, y_true.astype(float), pnl, ks=(2, 5))
    top2 = r[0]
    assert top2["k"] == 2
    assert top2["effective_k"] == 2
    # top 2 by score are s4 and s3 -> avg pnl = (3 + 2) / 2
    assert top2["avg_pnl"] == pytest.approx(2.5)
    assert top2["positive_pnl_fraction"] == 1.0
    assert top2["classification_hit_rate"] == 1.0


# ---------- train ----------


def test_train_baseline_uses_sample_weight(empty_db_url: str, tmp_path: Path) -> None:
    _seed_learnable_snapshots(empty_db_url, n_timestamps=40)
    _build_samples(empty_db_url)
    result = train_baseline(
        empty_db_url,
        target="label_positive_2_cycles",
        model_kind="logistic",
        real_real_only=True,
        use_sample_weight=True,
        artifacts_dir=tmp_path,
    )
    assert result.model_path.exists()
    assert result.summary_path.exists()
    s = result.summary
    assert s["target"] == "label_positive_2_cycles"
    assert s["model_kind"] == "logistic"
    assert s["use_sample_weight"] is True
    assert s["feature_columns"] == list(FEATURE_COLUMNS)
    assert s["n_total"] == s["n_train"] + s["n_test"]
    assert s["metrics"]["n_test"] == s["n_test"]
    # latest pointers refreshed
    assert (tmp_path / "latest.joblib").exists()
    assert (tmp_path / "latest.json").exists()


def test_train_baseline_hgbt_runs(empty_db_url: str, tmp_path: Path) -> None:
    _seed_learnable_snapshots(empty_db_url, n_timestamps=40)
    _build_samples(empty_db_url)
    result = train_baseline(
        empty_db_url,
        target="label_positive_2_cycles",
        model_kind="hgbt",
        real_real_only=True,
        use_sample_weight=True,
        artifacts_dir=tmp_path,
    )
    assert "topk" in result.summary["metrics"]
    assert result.summary["metrics"]["topk"]


def test_evaluate_baseline_reads_latest(empty_db_url: str, tmp_path: Path) -> None:
    _seed_learnable_snapshots(empty_db_url, n_timestamps=40)
    _build_samples(empty_db_url)
    train_baseline(
        empty_db_url, target="label_positive_2_cycles",
        model_kind="logistic", real_real_only=True,
        artifacts_dir=tmp_path,
    )
    out = evaluate_baseline(empty_db_url, artifacts_dir=tmp_path)
    assert out["target"] == "label_positive_2_cycles"
    assert out["model_kind"] == "logistic"
    assert out["metrics"]["n_test"] > 0
    assert "roc_auc" in out["metrics"]["ml_metrics"]


def test_train_baseline_rejects_small_dataset(empty_db_url: str, tmp_path: Path) -> None:
    _seed_learnable_snapshots(empty_db_url, n_timestamps=2)
    _build_samples(empty_db_url)
    with pytest.raises(ValueError):
        train_baseline(
            empty_db_url, target="label_positive_2_cycles",
            model_kind="logistic", real_real_only=True,
            artifacts_dir=tmp_path,
        )


# ---------- CLI ----------


def _patch_settings(monkeypatch, db_url: str) -> None:
    from funding_sim_lab import cli as cli_mod

    class _Fake:
        class app:
            pass

    _Fake.app.db_url = db_url
    monkeypatch.setattr(cli_mod, "load_settings", lambda: _Fake())


def test_cli_train_and_evaluate(empty_db_url: str, tmp_path: Path, monkeypatch) -> None:
    _seed_learnable_snapshots(empty_db_url, n_timestamps=40)
    _build_samples(empty_db_url)
    _patch_settings(monkeypatch, empty_db_url)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    r1 = runner.invoke(
        app,
        [
            "train-baseline",
            "--target", "label_positive_2_cycles",
            "--model", "logistic",
            "--real-real-only",
        ],
    )
    assert r1.exit_code == 0, r1.output
    summary = json.loads(r1.output)
    assert summary["n_train"] > 0 and summary["n_test"] > 0
    assert Path(summary["model_path"]).exists()

    r2 = runner.invoke(app, ["evaluate-baseline"])
    assert r2.exit_code == 0, r2.output
    eval_out = json.loads(r2.output)
    assert eval_out["metrics"]["n_test"] > 0
