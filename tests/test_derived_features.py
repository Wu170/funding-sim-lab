"""Tests for v3 derived features (OI diff/ratio, basis, volume ratio)."""
from __future__ import annotations

from funding_sim_lab.training.features import build_pair_features


def _row(exchange: str, *, oi=None, vol=0.0, mark=100.0, index=100.0) -> dict:
    return {
        "ts": "2026-04-23T00:00:00+00:00",
        "exchange": exchange,
        "canonical_symbol": "BTCUSDT",
        "venue_symbol": "BTCUSDT",
        "funding_rate": 0.0001,
        "mark_price": mark,
        "index_price": index,
        "premium": (mark - index) / index if index else 0.0,
        "bid_ask_spread_bps": 1.0,
        "volume_24h": vol,
        "open_interest": oi,
        "funding_interval_hours": 8,
    }


def test_basis_and_derived_features_when_both_sides_real() -> None:
    long_r = _row("binance", oi=100.0, vol=1_000_000.0, mark=101.0, index=100.0)
    short_r = _row("bybit", oi=50.0, vol=500_000.0, mark=99.5, index=100.0)
    feat = build_pair_features(long_r, short_r)
    assert feat["open_interest_diff"] == 50.0
    assert feat["open_interest_ratio"] == 2.0
    assert feat["volume_ratio"] == 2.0
    # basis_long = (101-100)/100 = 0.01 ; basis_short = (99.5-100)/100 = -0.005
    assert feat["mark_index_basis_long"] == 0.01
    assert feat["mark_index_basis_short"] == -0.005
    assert round(feat["basis_diff"], 6) == 0.015


def test_derived_features_are_null_when_oi_missing() -> None:
    long_r = _row("binance", oi=None, vol=1_000_000.0)
    short_r = _row("bybit", oi=100.0, vol=500_000.0)
    feat = build_pair_features(long_r, short_r)
    assert feat["open_interest_diff"] is None
    assert feat["open_interest_ratio"] is None
    # Volume ratio still computable
    assert feat["volume_ratio"] == 2.0


def test_basis_null_when_index_is_zero_placeholder() -> None:
    long_r = _row("binance", mark=100.0, index=0.0)
    short_r = _row("bybit", mark=100.0, index=100.0)
    feat = build_pair_features(long_r, short_r)
    assert feat["mark_index_basis_long"] is None
    # basis_diff falls back to None when either side is null.
    assert feat["basis_diff"] is None


def test_volume_ratio_null_when_zero_placeholder() -> None:
    long_r = _row("binance", vol=0.0)
    short_r = _row("bybit", vol=500_000.0)
    feat = build_pair_features(long_r, short_r)
    assert feat["volume_ratio"] is None
