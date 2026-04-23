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


# ---------- phase 5: semantic unification + tolerance alignment ----------


def test_feature_direction_matches_label_direction() -> None:
    """funding_edge (short - long) must share sign with net_pnl when stable."""
    from funding_sim_lab.training.alignment import (
        build_nearest_index,
        make_nearest_lookup,
    )

    long_row = _make_snap("2026-01-01T00:00:00+00:00", "mock", 0.0001)
    short_row = _make_snap("2026-01-01T00:00:00+00:00", "demo", 0.0020)
    feature = build_pair_features(long_row, short_row)
    assert feature["funding_edge"] == pytest.approx(0.0019, abs=1e-9)
    assert feature["funding_edge_bps"] == pytest.approx(19.0, abs=1e-6)
    # legacy funding_diff is the inverse
    assert feature["funding_diff"] == pytest.approx(-feature["funding_edge"], abs=1e-9)

    rows = [long_row, short_row]
    for k in range(1, 5):
        ts = f"2026-01-0{1 + (8 * k) // 24}T{(8 * k) % 24:02d}:00:00+00:00"
        rows.append(_make_snap(ts, "mock", 0.0001))
        rows.append(_make_snap(ts, "demo", 0.0020))
    lookup = make_nearest_lookup(build_nearest_index(rows), tolerance_seconds=0)
    labels = compute_labels(feature, lookup)
    # funding_edge > 0 and dominates cost: all horizons should be positive.
    assert labels["label_net_pnl_1_cycle"] > 0
    assert (
        labels["label_net_pnl_4_cycles"]
        > labels["label_net_pnl_1_cycle"]
    )


def test_tolerance_alignment_pairs_near_timestamps() -> None:
    from funding_sim_lab.training.alignment import iter_pairs_with_tolerance

    rows = [
        _make_snap("2026-01-01T00:00:00+00:00", "mock", 0.0001),
        _make_snap("2026-01-01T00:05:00+00:00", "demo", 0.0005),  # 5 min apart
    ]
    # With 0 tolerance nothing pairs.
    assert list(iter_pairs_with_tolerance(rows, tolerance_seconds=0)) == []
    # With 10 minute tolerance, both orderings pair.
    pairs = list(iter_pairs_with_tolerance(rows, tolerance_seconds=600))
    assert len(pairs) == 2


def test_tolerance_exceeded_does_not_pair() -> None:
    from funding_sim_lab.training.alignment import iter_pairs_with_tolerance

    rows = [
        _make_snap("2026-01-01T00:00:00+00:00", "mock", 0.0001),
        _make_snap("2026-01-01T01:00:00+00:00", "demo", 0.0005),  # 1h apart
    ]
    pairs = list(iter_pairs_with_tolerance(rows, tolerance_seconds=600))
    assert pairs == []


def test_future_label_uses_nearest_snapshot() -> None:
    from funding_sim_lab.training.alignment import (
        build_nearest_index,
        make_nearest_lookup,
    )

    feature = build_pair_features(
        _make_snap("2026-01-01T00:00:00+00:00", "mock", 0.0001),
        _make_snap("2026-01-01T00:00:00+00:00", "demo", 0.0005),
    )
    # Future snapshots are offset by 3 minutes from the exact 8h grid.
    rows = [
        _make_snap("2026-01-01T08:03:00+00:00", "mock", 0.0001),
        _make_snap("2026-01-01T08:03:00+00:00", "demo", 0.0005),
    ]
    index = build_nearest_index(rows)
    # 0 tolerance -> miss (exact future ts is 08:00:00)
    labels_exact = compute_labels(feature, make_nearest_lookup(index, 0))
    assert labels_exact["label_net_pnl_1_cycle"] is None
    # 10-min tolerance -> hit
    labels_tol = compute_labels(feature, make_nearest_lookup(index, 600))
    assert labels_tol["label_net_pnl_1_cycle"] is not None


def test_builder_respects_time_range_filter(seeded_db_url: str) -> None:
    from funding_sim_lab.storage.repository import fetch_snapshots_in_range

    all_rows = fetch_snapshots_in_range(seeded_db_url)
    # Use only the first 8 hours of the dataset.
    sorted_ts = sorted({r["ts"] for r in all_rows})
    end = sorted_ts[7]
    summary = build_training_samples(
        seeded_db_url,
        lookahead_cycles=4,
        end_ts=end,
    )
    # The smaller range must produce strictly fewer pairs than full scan.
    full = build_training_samples(seeded_db_url, lookahead_cycles=4)
    assert summary["generated_pairs"] < full["generated_pairs"]
    assert summary["alignment_method"] == "exact"


def test_cli_new_alignment_options(seeded_db_url: str, monkeypatch) -> None:
    from funding_sim_lab import cli as cli_mod

    class _Fake:
        class app:
            db_url = seeded_db_url

    monkeypatch.setattr(cli_mod, "load_settings", lambda: _Fake())
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "build-training-samples",
            "--lookahead-cycles",
            "4",
            "--alignment-tolerance-seconds",
            "3600",
            "--symbols",
            "BTCUSDT",
            "--exchanges",
            "mock",
            "--exchanges",
            "demo",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "alignment_tolerance_seconds" in result.output
    assert "matched_pairs" in result.output
