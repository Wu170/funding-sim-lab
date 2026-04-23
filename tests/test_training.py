from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.ingestion import seed_mock_market_data
from funding_sim_lab.storage.repository import (
    count_training_samples,
    fetch_training_samples,
)
from funding_sim_lab.storage.schema import init_db
from funding_sim_lab.training.builder import build_training_samples
from funding_sim_lab.training.features import build_pair_features, iter_pairs_at_ts
from funding_sim_lab.training.labels import compute_labels


@pytest.fixture
def seeded_db_url() -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    Path(tmp.name).unlink(missing_ok=True)
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    seed_mock_market_data(url, hours=48)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


def _make_snap(ts: str, exchange: str, rate: float) -> dict:
    return {
        "ts": ts,
        "exchange": exchange,
        "canonical_symbol": "BTCUSDT",
        "venue_symbol": "BTCUSDT",
        "funding_rate": rate,
        "mark_price": 65000.0,
        "index_price": 65000.0,
        "premium": 0.0,
        "bid_ask_spread_bps": 2.0,
        "volume_24h": 1_000_000.0,
        "open_interest": None,
        "funding_interval_hours": 8,
    }


def test_iter_pairs_emits_both_orderings() -> None:
    rows = [_make_snap("T", "mock", 0.0001), _make_snap("T", "demo", 0.0005)]
    pairs = list(iter_pairs_at_ts(rows))
    # Two ordered pairs: (mock, demo) and (demo, mock)
    assert len(pairs) == 2
    exch_pairs = {(long["exchange"], short["exchange"]) for long, short in pairs}
    assert exch_pairs == {("mock", "demo"), ("demo", "mock")}


def test_build_pair_features_basic() -> None:
    long = _make_snap("T", "mock", 0.0001)
    short = _make_snap("T", "demo", 0.0005)
    f = build_pair_features(long, short)
    assert f["long_exchange"] == "mock"
    assert f["short_exchange"] == "demo"
    assert f["funding_diff"] == pytest.approx(-0.0004, abs=1e-9)
    assert f["funding_diff_bps"] == pytest.approx(-4.0, abs=1e-6)
    assert f["spread_cost_bps_est"] > 0


def test_compute_labels_all_horizons_present() -> None:
    # Build a synthetic index where all 4 future cycles exist.
    feature = build_pair_features(
        _make_snap("2026-01-01T00:00:00+00:00", "mock", 0.0001),
        _make_snap("2026-01-01T00:00:00+00:00", "demo", 0.0005),
    )
    idx: dict = {}
    for k in range(1, 5):
        ts = f"2026-01-0{1 + (8 * k) // 24}T{(8 * k) % 24:02d}:00:00+00:00"
        idx[(ts, "BTCUSDT", "mock")] = _make_snap(ts, "mock", 0.0001)
        idx[(ts, "BTCUSDT", "demo")] = _make_snap(ts, "demo", 0.0005)
    labels = compute_labels(feature, idx)
    for k in (1, 2, 3, 4):
        key = "label_net_pnl_1_cycle" if k == 1 else f"label_net_pnl_{k}_cycles"
        assert labels[key] is not None
    assert labels["label_best_holding_cycles"] in (1, 2, 3, 4)
    assert labels["data_quality_score"] == 1.0


def test_compute_labels_handles_missing_future() -> None:
    feature = build_pair_features(
        _make_snap("2026-01-01T00:00:00+00:00", "mock", 0.0001),
        _make_snap("2026-01-01T00:00:00+00:00", "demo", 0.0005),
    )
    # Only +8h present; rest missing -> horizons 2..4 should be None.
    idx = {
        ("2026-01-01T08:00:00+00:00", "BTCUSDT", "mock"): _make_snap(
            "2026-01-01T08:00:00+00:00", "mock", 0.0001
        ),
        ("2026-01-01T08:00:00+00:00", "BTCUSDT", "demo"): _make_snap(
            "2026-01-01T08:00:00+00:00", "demo", 0.0005
        ),
    }
    labels = compute_labels(feature, idx)
    assert labels["label_net_pnl_1_cycle"] is not None
    assert labels["label_net_pnl_2_cycles"] is None
    assert labels["label_net_pnl_3_cycles"] is None
    assert labels["label_net_pnl_4_cycles"] is None
    assert labels["label_best_holding_cycles"] == 1
    assert 0.0 < labels["data_quality_score"] < 1.0


def test_build_training_samples_end_to_end(seeded_db_url: str) -> None:
    summary = build_training_samples(seeded_db_url, lookahead_cycles=4)
    assert summary["generated_pairs"] > 0
    assert summary["inserted_samples"] > 0
    assert count_training_samples(seeded_db_url) == summary["inserted_samples"]

    rows = fetch_training_samples(seeded_db_url, limit=5)
    assert len(rows) == 5
    sample = rows[0]
    assert {
        "ts",
        "canonical_symbol",
        "long_exchange",
        "short_exchange",
        "funding_diff",
        "spread_cost_bps_est",
        "label_net_pnl_1_cycle",
        "label_best_holding_cycles",
    } <= set(sample.keys())


def test_build_training_samples_is_idempotent(seeded_db_url: str) -> None:
    first = build_training_samples(seeded_db_url, lookahead_cycles=4)
    second = build_training_samples(seeded_db_url, lookahead_cycles=4)
    assert second["inserted_samples"] == 0
    assert second["generated_pairs"] == first["generated_pairs"]
    assert count_training_samples(seeded_db_url) == first["inserted_samples"]


def test_cli_build_training_samples(seeded_db_url: str, monkeypatch) -> None:
    # Point settings loader to this DB via monkeypatched load_settings
    from funding_sim_lab import cli as cli_mod

    class _Fake:
        class app:
            db_url = seeded_db_url

    monkeypatch.setattr(cli_mod, "load_settings", lambda: _Fake())
    runner = CliRunner()
    result = runner.invoke(app, ["build-training-samples", "--lookahead-cycles", "4"])
    assert result.exit_code == 0, result.output
    assert "inserted_samples" in result.output

    result2 = runner.invoke(app, ["count-training-samples"])
    assert result2.exit_code == 0
    assert "training_samples" in result2.output
