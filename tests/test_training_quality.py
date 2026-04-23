"""Tests for the pair-level quality scoring system."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.data.snapshot import MarketSnapshot
from funding_sim_lab.storage.repository import (
    fetch_training_samples,
    insert_market_snapshots,
    training_quality_report,
)
from funding_sim_lab.storage.schema import init_db
from funding_sim_lab.training import build_training_samples
from funding_sim_lab.training.quality import (
    bucket_for_score,
    compute_pair_quality,
    meets_filters,
)


# ---------- helpers ----------


def _row(
    *,
    source_type: str = "real_api",
    completeness: float = 1.0,
    placeholders: list[str] | None = None,
) -> dict:
    return {
        "source_type": source_type,
        "field_completeness_score": completeness,
        "placeholder_fields_json": json.dumps(placeholders or []),
    }


@pytest.fixture
def empty_db_url() -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    Path(tmp.name).unlink(missing_ok=True)
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


# ---------- unit: scoring ----------


def test_score_monotonic_in_completeness() -> None:
    low = compute_pair_quality(
        _row(completeness=0.1667, placeholders=["volume_24h", "open_interest",
             "bid_ask_spread_bps", "next_funding_time", "index_price"]),
        _row(completeness=0.1667, placeholders=["volume_24h", "open_interest",
             "bid_ask_spread_bps", "next_funding_time", "index_price"]),
    )
    high = compute_pair_quality(
        _row(completeness=1.0),
        _row(completeness=1.0),
    )
    assert high["pair_quality_score"] > low["pair_quality_score"]


def test_real_real_beats_mock() -> None:
    real = compute_pair_quality(
        _row(source_type="real_api", completeness=0.1667,
             placeholders=["volume_24h", "open_interest",
                           "bid_ask_spread_bps", "next_funding_time",
                           "index_price"]),
        _row(source_type="real_api", completeness=0.1667,
             placeholders=["volume_24h", "open_interest",
                           "bid_ask_spread_bps", "next_funding_time",
                           "index_price"]),
    )
    mock = compute_pair_quality(
        _row(source_type="mock", completeness=0.1667,
             placeholders=["volume_24h", "open_interest",
                           "bid_ask_spread_bps", "next_funding_time",
                           "index_price"]),
        _row(source_type="real_api", completeness=0.1667,
             placeholders=["volume_24h", "open_interest",
                           "bid_ask_spread_bps", "next_funding_time",
                           "index_price"]),
    )
    assert real["pair_quality_score"] > mock["pair_quality_score"]
    assert real["is_real_real_pair"] is True
    assert mock["is_real_real_pair"] is False


def test_flag_bonuses_boost_score() -> None:
    only_mark = compute_pair_quality(
        _row(completeness=0.1667,
             placeholders=["volume_24h", "open_interest",
                           "bid_ask_spread_bps", "next_funding_time",
                           "index_price"]),
        _row(completeness=0.1667,
             placeholders=["volume_24h", "open_interest",
                           "bid_ask_spread_bps", "next_funding_time",
                           "index_price"]),
    )
    plus_volume = compute_pair_quality(
        _row(completeness=0.3333,
             placeholders=["open_interest", "bid_ask_spread_bps",
                           "next_funding_time", "index_price"]),
        _row(completeness=0.3333,
             placeholders=["open_interest", "bid_ask_spread_bps",
                           "next_funding_time", "index_price"]),
    )
    plus_everything = compute_pair_quality(
        _row(completeness=1.0), _row(completeness=1.0)
    )
    assert only_mark["has_mark_price_both"] is True
    assert only_mark["has_volume_both"] is False
    assert plus_volume["has_volume_both"] is True
    assert plus_everything["has_open_interest_both"] is True
    assert plus_everything["has_spread_both"] is True
    assert (
        plus_everything["pair_quality_score"]
        > plus_volume["pair_quality_score"]
        > only_mark["pair_quality_score"]
    )


def test_bucket_boundaries() -> None:
    assert bucket_for_score(0.75) == "high"
    assert bucket_for_score(0.50) == "high"
    assert bucket_for_score(0.49) == "medium"
    assert bucket_for_score(0.25) == "medium"
    assert bucket_for_score(0.24) == "low"
    assert bucket_for_score(0.0) == "low"


def test_bucket_assignment_consistent_with_score() -> None:
    q = compute_pair_quality(_row(completeness=1.0), _row(completeness=1.0))
    assert q["quality_bucket"] == bucket_for_score(q["pair_quality_score"])


def test_quality_reason_is_explainable() -> None:
    q = compute_pair_quality(
        _row(source_type="mock", completeness=0.3,
             placeholders=["open_interest", "bid_ask_spread_bps"]),
        _row(source_type="real_api", completeness=0.5,
             placeholders=["open_interest", "bid_ask_spread_bps"]),
    )
    reason = json.loads(q["quality_reason_json"])
    assert reason["base_min_completeness"] == 0.3
    assert reason["long_source_type"] == "mock"
    assert "open_interest" in reason["long_placeholders"]
    # mock side halves the score via the non_real_api penalty
    assert "non_real_api_halves_score" in reason["penalties"]
    assert reason["final_score"] == q["pair_quality_score"]


# ---------- integration: builder + filters + persistence ----------


def _seed_two_exchanges(db_url: str, *, real: bool, with_ticker: bool) -> None:
    """Seed 4 snapshots: 2 timestamps * 2 exchanges. When real=True both are
    source_type=real_api; with_ticker=True fills the ticker fields so the
    pair-quality flags fire."""
    src = "real_api" if real else "mock"
    common_placeholders = [] if with_ticker else [
        "volume_24h", "open_interest", "bid_ask_spread_bps",
        "next_funding_time", "index_price",
    ]
    completeness = 1.0 if with_ticker else round(1 / 6, 4)
    snaps = []
    for ts in ("2025-01-01T00:00:00+00:00", "2025-01-01T08:00:00+00:00"):
        for ex, sym in (("binance", "BTCUSDT"), ("bybit", "BTCUSDT")):
            snaps.append(
                MarketSnapshot(
                    ts=ts, exchange=ex, symbol=sym, canonical_symbol=sym,
                    venue_symbol=sym, contract_type="perpetual",
                    base_asset="BTC", quote_asset="USDT", settle_asset="USDT",
                    funding_interval_hours=8,
                    funding_rate=0.0001, mark_price=65000.0, index_price=64990.0,
                    premium=0.00015,
                    bid_ask_spread_bps=1.0 if with_ticker else 0.0,
                    volume_24h=1_000_000_000.0 if with_ticker else 0.0,
                    open_interest=50_000.0 if with_ticker else None,
                    next_funding_time=ts,
                    source_type=src,
                    field_completeness_score=completeness,
                    placeholder_fields_json=json.dumps(common_placeholders),
                    normalization_version="v3_quality_metadata",
                )
            )
    insert_market_snapshots(db_url, snaps)


def test_builder_persists_quality_fields(empty_db_url: str) -> None:
    _seed_two_exchanges(empty_db_url, real=True, with_ticker=True)
    summary = build_training_samples(
        empty_db_url, lookahead_cycles=1, alignment_tolerance_seconds=0
    )
    assert summary["inserted_samples"] == 4  # 2 ts * 2 dirs
    assert "quality_bucket_counts" in summary
    rows = fetch_training_samples(empty_db_url, limit=10)
    assert rows
    for r in rows:
        assert r["pair_quality_score"] is not None
        assert r["quality_bucket"] in {"high", "medium", "low"}
        assert r["is_real_real_pair"] is True
        assert r["has_mark_price_both"] is True
        assert r["has_volume_both"] is True
        assert r["has_open_interest_both"] is True
        assert r["quality_version"] == "v1"
        reason = json.loads(r["quality_reason_json"])
        assert reason["final_score"] == r["pair_quality_score"]


def test_builder_min_quality_filter_drops_low_samples(empty_db_url: str) -> None:
    # Mock data -> non_real_api penalty halves score -> below 0.3.
    _seed_two_exchanges(empty_db_url, real=False, with_ticker=False)
    summary = build_training_samples(
        empty_db_url,
        lookahead_cycles=1,
        alignment_tolerance_seconds=0,
        min_quality_score=0.3,
    )
    assert summary["inserted_samples"] == 0
    assert summary["quality_filtered_out"] == 4
    assert summary["generated_pairs"] == 4


def test_builder_require_real_real(empty_db_url: str) -> None:
    _seed_two_exchanges(empty_db_url, real=False, with_ticker=True)
    summary = build_training_samples(
        empty_db_url,
        lookahead_cycles=1,
        alignment_tolerance_seconds=0,
        require_real_real=True,
    )
    assert summary["inserted_samples"] == 0
    assert summary["quality_filtered_out"] == 4


def test_meets_filters_matrix() -> None:
    sample = {
        "pair_quality_score": 0.6, "quality_bucket": "high",
        "is_real_real_pair": True, "has_mark_price_both": True,
        "has_volume_both": False, "has_open_interest_both": False,
        "has_spread_both": False,
    }
    assert meets_filters(sample, min_quality_score=0.5) is True
    assert meets_filters(sample, min_quality_score=0.7) is False
    assert meets_filters(sample, quality_bucket="high") is True
    assert meets_filters(sample, quality_bucket="low") is False
    assert meets_filters(sample, require_real_real=True) is True
    assert meets_filters(sample, require_volume_both=True) is False


# ---------- repository: report + fetch filters ----------


def test_quality_report_empty(empty_db_url: str) -> None:
    rep = training_quality_report(empty_db_url)
    assert rep["total"] == 0
    assert rep["by_bucket"] == {"high": 0, "medium": 0, "low": 0}


def test_quality_report_and_filtered_fetch(empty_db_url: str) -> None:
    _seed_two_exchanges(empty_db_url, real=True, with_ticker=True)
    build_training_samples(
        empty_db_url, lookahead_cycles=1, alignment_tolerance_seconds=0
    )
    rep = training_quality_report(empty_db_url)
    assert rep["total"] == 4
    assert rep["real_real_pairs"] == 4
    assert rep["has_mark_both"] == 4
    assert rep["has_open_interest_both"] == 4
    # bucket + filter plumbing
    assert sum(rep["by_bucket"].values()) == 4
    assert rep["by_pair"] and rep["by_pair"][0]["avg_quality"] > 0
    assert rep["by_exchange_side"] and "exchange" in rep["by_exchange_side"][0]
    # fetch with quality filter
    high_rows = fetch_training_samples(empty_db_url, limit=10, quality_bucket="high")
    assert high_rows and all(r["quality_bucket"] == "high" for r in high_rows)
    rr_rows = fetch_training_samples(empty_db_url, limit=10, real_real_only=True)
    assert rr_rows and all(r["is_real_real_pair"] for r in rr_rows)


# ---------- CLI ----------


def _patch_settings(monkeypatch, db_url: str) -> None:
    from funding_sim_lab import cli as cli_mod

    class _Fake:
        class app:
            pass

    _Fake.app.db_url = db_url
    monkeypatch.setattr(cli_mod, "load_settings", lambda: _Fake())


def test_cli_training_quality_report_and_show_filters(
    empty_db_url: str, monkeypatch
) -> None:
    _seed_two_exchanges(empty_db_url, real=True, with_ticker=True)
    build_training_samples(
        empty_db_url, lookahead_cycles=1, alignment_tolerance_seconds=0
    )
    _patch_settings(monkeypatch, empty_db_url)
    runner = CliRunner()

    r1 = runner.invoke(app, ["training-quality-report"])
    assert r1.exit_code == 0, r1.output
    payload = json.loads(r1.output)
    assert payload["total"] == 4
    assert "by_pair" in payload

    r2 = runner.invoke(
        app,
        [
            "show-training-samples",
            "--quality-bucket", "high",
            "--real-real-only",
            "--limit", "10",
        ],
    )
    assert r2.exit_code == 0, r2.output
    rows = json.loads(r2.output)
    for row in rows:
        assert row["quality_bucket"] == "high"
        assert row["is_real_real_pair"] is True


def test_cli_build_training_samples_quality_flags_passthrough(
    empty_db_url: str, monkeypatch
) -> None:
    _seed_two_exchanges(empty_db_url, real=False, with_ticker=False)
    _patch_settings(monkeypatch, empty_db_url)
    runner = CliRunner()
    r = runner.invoke(
        app,
        [
            "build-training-samples",
            "--lookahead-cycles", "1",
            "--alignment-tolerance-seconds", "0",
            "--min-quality-score", "0.3",
            "--require-real-real",
        ],
    )
    assert r.exit_code == 0, r.output
    summary = json.loads(r.output)
    assert summary["inserted_samples"] == 0
    assert summary["quality_filtered_out"] == 4
