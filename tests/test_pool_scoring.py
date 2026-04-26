"""Tests for Phase 7a — PoolScore v1 + OpportunityScore v1 + Missing Policy v1."""
from __future__ import annotations

import pytest

from funding_sim_lab.pool.scoring import (
    compute_missing_flags,
    compute_opportunity_score,
    compute_pool_score,
    missing_flag,
    safe_float,
)


# ---------------------------------------------------------------------------
# safe_float / missing_flag
# ---------------------------------------------------------------------------


def test_safe_float_handles_none_and_bad_strings():
    assert safe_float(None) is None
    assert safe_float("") is None
    assert safe_float("   ") is None
    assert safe_float("abc") is None
    assert safe_float("1.5") == 1.5
    assert safe_float(2) == 2.0
    assert safe_float(float("nan")) is None
    assert safe_float(float("inf")) is None
    assert safe_float(None, default=0.0) == 0.0


def test_missing_flag_basic():
    row = {"a": 1, "b": None, "c": ""}
    assert missing_flag(row, "a") == 0
    assert missing_flag(row, "b") == 1
    assert missing_flag(row, "c") == 1
    assert missing_flag(row, "missing_key") == 1


def test_compute_missing_flags_does_not_treat_none_as_zero():
    """Phase 7a invariant: missing OI/volume must NOT be silently treated as 0."""
    row = {
        "canonical_symbol": "BTCUSDT",
        "long_exchange": "bybit",
        "short_exchange": "okx",
        "depth_feasible": True,
        "depth_adjusted_pnl_bps": 50.0,
        "volume_24h_long": None,
        "open_interest_short": None,
        # other fields absent entirely
    }
    flags = compute_missing_flags(row)
    assert flags["volume_24h_long_missing"] is True
    assert flags["volume_24h_short_missing"] is True
    assert flags["open_interest_long_missing"] is True
    assert flags["open_interest_short_missing"] is True


def test_compute_missing_flags_present_values():
    row = {
        "volume_24h_long": 100.0,
        "volume_24h_short": 100.0,
        "open_interest_long": 100.0,
        "open_interest_short": 100.0,
        "funding_interval_long": 8,
        "funding_interval_short": 8,
        "long_depth_top5_notional": 50000.0,
        "short_depth_top5_notional": 50000.0,
        "depth_feasible": True,
    }
    flags = compute_missing_flags(row)
    for k, v in flags.items():
        assert v is False, f"{k} should be False, got {v}"


# ---------------------------------------------------------------------------
# PoolScore — hard filters
# ---------------------------------------------------------------------------


def _good_row(**overrides) -> dict:
    base = {
        "canonical_symbol": "BTCUSDT",
        "long_exchange": "bybit",
        "short_exchange": "okx",
        "depth_feasible": True,
        "depth_adjusted_pnl_bps": 80.0,
        "total_entry_cost_bps": 5.0,
        "notional": 5000.0,
        "long_depth_top5_notional": 50000.0,
        "short_depth_top5_notional": 50000.0,
        "volume_24h_long": 5_000_000.0,
        "volume_24h_short": 5_000_000.0,
        "open_interest_long": 2_000_000.0,
        "open_interest_short": 2_000_000.0,
        "funding_interval_long": 8,
        "funding_interval_short": 8,
        "quality_tier": "A",
    }
    base.update(overrides)
    return base


def test_pool_pass_basic_good_row():
    out = compute_pool_score(_good_row())
    assert out["pool_pass"] is True
    assert out["pool_filter_reasons"] == []
    assert 0.0 <= out["pool_score"] <= 100.0
    assert out["pool_score"] > 60.0


def test_pool_fail_same_exchange():
    out = compute_pool_score(_good_row(long_exchange="bybit", short_exchange="bybit"))
    assert out["pool_pass"] is False
    assert "same_exchange_pair" in out["pool_filter_reasons"]


def test_pool_fail_missing_symbol():
    out = compute_pool_score(_good_row(canonical_symbol=""))
    assert out["pool_pass"] is False
    assert "missing_symbol" in out["pool_filter_reasons"]


def test_pool_fail_status_not_live():
    out = compute_pool_score(_good_row(status="delisted"))
    assert out["pool_pass"] is False
    assert any(r.startswith("status_not_live") for r in out["pool_filter_reasons"])


def test_pool_fail_listing_age():
    out = compute_pool_score(_good_row(listing_age_days=3))
    assert out["pool_pass"] is False
    assert "listing_age_lt_14d" in out["pool_filter_reasons"]


def test_pool_fail_settle_asset_mismatch():
    out = compute_pool_score(_good_row(settle_asset_long="USDT", settle_asset_short="USDC"))
    assert out["pool_pass"] is False
    assert "settle_asset_mismatch" in out["pool_filter_reasons"]


def test_pool_fail_depth_infeasible_keeps_reason():
    row = _good_row(depth_feasible=False)
    out = compute_pool_score(row)
    assert out["pool_pass"] is False
    assert "depth_infeasible" in out["pool_filter_reasons"]


def test_pool_score_penalises_missing_data():
    full = compute_pool_score(_good_row())
    partial = _good_row()
    for f in (
        "volume_24h_long",
        "volume_24h_short",
        "open_interest_long",
        "open_interest_short",
    ):
        partial.pop(f, None)
    partial_out = compute_pool_score(partial)
    assert partial_out["pool_score"] < full["pool_score"]
    flags = partial_out["missing_flags"]
    assert flags["volume_24h_long_missing"] is True
    assert flags["open_interest_long_missing"] is True


def test_pool_score_edge_fallback_chain():
    """edge: depth_adjusted_pnl_bps -> funding_edge_bps -> funding_edge*10000."""
    r1 = _good_row(depth_adjusted_pnl_bps=None, funding_edge_bps=50.0)
    out1 = compute_pool_score(r1)
    assert out1["pool_score_components"]["edge"]["edge_source"] == "funding_edge_bps"
    assert out1["pool_score_components"]["edge"]["edge_bps"] == 50.0

    r2 = _good_row(depth_adjusted_pnl_bps=None, funding_edge=0.0050)
    out2 = compute_pool_score(r2)
    assert out2["pool_score_components"]["edge"]["edge_source"] == "funding_edge_x10000"
    assert out2["pool_score_components"]["edge"]["edge_bps"] == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# OpportunityScore
# ---------------------------------------------------------------------------


def test_opportunity_pass_when_feasible_tier_A_and_pnl_ok():
    row = _good_row(quality_tier="A", depth_adjusted_pnl_bps=80.0, depth_feasible=True)
    out = compute_opportunity_score(row)
    assert out["opportunity_pass"] is True
    assert out["opportunity_filter_reasons"] == []
    assert 0.0 <= out["opportunity_score"] <= 100.0


def test_opportunity_pass_tier_B_at_threshold():
    row = _good_row(quality_tier="B", depth_adjusted_pnl_bps=25.0, depth_feasible=True)
    out = compute_opportunity_score(row)
    assert out["opportunity_pass"] is True


def test_opportunity_fail_when_depth_infeasible():
    row = _good_row(depth_feasible=False)
    out = compute_opportunity_score(row)
    assert out["opportunity_pass"] is False
    assert "depth_not_feasible" in out["opportunity_filter_reasons"]


def test_opportunity_fail_when_pnl_below_min():
    row = _good_row(depth_adjusted_pnl_bps=10.0)
    out = compute_opportunity_score(row)
    assert out["opportunity_pass"] is False
    assert "depth_adjusted_pnl_lt_min" in out["opportunity_filter_reasons"]


def test_opportunity_fail_when_tier_not_AB():
    row = _good_row(quality_tier="C")
    out = compute_opportunity_score(row)
    assert out["opportunity_pass"] is False
    assert any(r.startswith("tier_not_allowed") for r in out["opportunity_filter_reasons"])


def test_opportunity_score_higher_for_higher_pnl():
    low = compute_opportunity_score(_good_row(depth_adjusted_pnl_bps=30.0))
    high = compute_opportunity_score(_good_row(depth_adjusted_pnl_bps=120.0))
    assert high["opportunity_score"] > low["opportunity_score"]


def test_compute_pool_score_handles_empty_input():
    out = compute_pool_score({})
    assert out["pool_pass"] is False
    # Multiple hard-filter reasons should fire on an empty row.
    assert "missing_symbol" in out["pool_filter_reasons"]
    assert "missing_long_exchange" in out["pool_filter_reasons"]
    assert "missing_short_exchange" in out["pool_filter_reasons"]


def test_compute_opportunity_score_handles_empty_input():
    out = compute_opportunity_score({})
    assert out["opportunity_pass"] is False
    assert out["opportunity_score"] >= 0.0
