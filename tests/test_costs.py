"""Tests for the cost model + profile comparison pipeline.

No network, no external APIs.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.costs import (
    CostProfile,
    compute_trade_cost,
    describe_profile,
    get_profile,
    list_profiles,
    rescore_row_under_profile,
)
from funding_sim_lab.costs.rescoring import (
    _avg_spread_component_bps,
    summarise_profile_over_rows,
)
from funding_sim_lab.storage.repository import fetch_training_samples
from funding_sim_lab.storage.schema import init_db
from funding_sim_lab.training import build_training_samples


# ---------- unit tests: cost model ----------


def test_list_profiles_contains_four_builtins() -> None:
    assert set(list_profiles()) == {
        "naive_fixed",
        "vip0_taker",
        "mixed_maker_taker",
        "maker_bias",
    }


def test_describe_profile_returns_structure() -> None:
    d = describe_profile("vip0_taker")
    assert d["name"] == "vip0_taker"
    assert d["taker_fee_bps"]["binance"] == 5.0
    assert d["maker_fee_bps"]["binance"] == 2.0
    assert d["maker_fraction"] == 0.0


def test_naive_fixed_reproduces_legacy_cost() -> None:
    """Legacy formula: total cost = notional * 8 bps / 10_000 = $8 @ 10k."""
    p = get_profile("naive_fixed")
    tc = compute_trade_cost(
        profile=p,
        long_exchange="binance",
        short_exchange="bybit",
        notional=10_000.0,
        spread_bps_long=0.0,
        spread_bps_short=0.0,
        volume_long=1e9,
        volume_short=1e9,
    )
    # 2 bps per side per action, 2 sides, 2 actions => 8 bps round-trip
    assert tc.entry_fee == pytest.approx(4.0, rel=1e-6)
    assert tc.exit_fee == pytest.approx(4.0, rel=1e-6)
    assert tc.spread_cost == 0.0
    assert tc.slippage_cost == 0.0
    assert tc.total_cost == pytest.approx(8.0, rel=1e-6)


def test_vip0_taker_has_higher_cost_than_naive() -> None:
    n = compute_trade_cost(
        get_profile("naive_fixed"), "binance", "bybit", 10_000,
        spread_bps_long=1.0, spread_bps_short=1.0,
        volume_long=1e9, volume_short=1e9,
    )
    v = compute_trade_cost(
        get_profile("vip0_taker"), "binance", "bybit", 10_000,
        spread_bps_long=1.0, spread_bps_short=1.0,
        volume_long=1e9, volume_short=1e9,
    )
    assert v.total_cost > n.total_cost


def test_mixed_maker_taker_cheaper_than_all_taker() -> None:
    base = dict(long_exchange="binance", short_exchange="okx", notional=10_000,
                spread_bps_long=1.0, spread_bps_short=1.0,
                volume_long=1e9, volume_short=1e9)
    t = compute_trade_cost(get_profile("vip0_taker"), **base)
    m = compute_trade_cost(get_profile("mixed_maker_taker"), **base)
    assert m.total_cost < t.total_cost
    mb = compute_trade_cost(get_profile("maker_bias"), **base)
    assert mb.total_cost < m.total_cost


def test_per_exchange_fee_differences_flow_through() -> None:
    """binance (5/2 bps) should cost less than bitunix (6/2 bps) at the same side."""
    p = get_profile("vip0_taker")
    binance_tc = compute_trade_cost(
        p, "binance", "binance", 10_000,
        spread_bps_long=0.0, spread_bps_short=0.0,
        volume_long=1e9, volume_short=1e9,
    )
    bitunix_tc = compute_trade_cost(
        p, "bitunix", "bitunix", 10_000,
        spread_bps_long=0.0, spread_bps_short=0.0,
        volume_long=1e9, volume_short=1e9,
    )
    assert bitunix_tc.total_cost > binance_tc.total_cost


def test_slippage_grows_with_size() -> None:
    p = get_profile("vip0_taker")
    small = compute_trade_cost(
        p, "binance", "bybit", 10_000,
        spread_bps_long=0.0, spread_bps_short=0.0,
        volume_long=1_000_000, volume_short=1_000_000,
    )
    big = compute_trade_cost(
        p, "binance", "bybit", 1_000_000,
        spread_bps_long=0.0, spread_bps_short=0.0,
        volume_long=1_000_000, volume_short=1_000_000,
    )
    assert big.slippage_bps_total > small.slippage_bps_total
    # total cost scales by notional so big > small even after normalising:
    assert (big.total_cost / 1_000_000) > (small.total_cost / 10_000)


def test_fee_only_depends_on_side_not_cycles() -> None:
    """Round-trip cost is paid once regardless of holding horizon — the
    cost model doesn't take cycles at all; ``compute_labels`` controls that.
    """
    p = get_profile("vip0_taker")
    tc = compute_trade_cost(
        p, "binance", "bybit", 10_000,
        spread_bps_long=1.0, spread_bps_short=1.0,
        volume_long=1e9, volume_short=1e9,
    )
    # No cycles parameter exists on the API; this test simply documents it.
    assert tc.total_cost > 0


def test_unknown_profile_raises() -> None:
    with pytest.raises(KeyError):
        get_profile("nope")


# ---------- integration: build_training_samples with cost_profile ----------


def _seed_minimal_snapshots(db_url: str, hours: int = 8) -> None:
    """Seed a small deterministic dataset: two exchanges, two symbols."""
    from datetime import datetime, timedelta, timezone

    from funding_sim_lab.data.snapshot import MarketSnapshot
    from funding_sim_lab.storage.repository import insert_market_snapshots

    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows: list[MarketSnapshot] = []
    for h in range(hours):
        ts = (t0 + timedelta(hours=8 * h)).isoformat()
        nft = (t0 + timedelta(hours=8 * (h + 1))).isoformat()
        for sym in ("BTCUSDT", "ETHUSDT"):
            base_price = 70_000.0 if sym == "BTCUSDT" else 3_500.0
            rows.append(MarketSnapshot(
                ts=ts, exchange="binance", symbol=sym, canonical_symbol=sym,
                venue_symbol=sym, funding_rate=0.0, premium=0.0,
                mark_price=base_price, index_price=base_price,
                bid_ask_spread_bps=1.0, volume_24h=500_000_000.0,
                open_interest=1_000_000.0, funding_interval_hours=8,
                next_funding_time=nft, source_type="real_api",
                field_completeness_score=1.0, placeholder_fields_json="[]",
                normalization_version="v3",
            ))
            rows.append(MarketSnapshot(
                ts=ts, exchange="bybit", symbol=sym, canonical_symbol=sym,
                venue_symbol=sym, funding_rate=0.0003, premium=0.0,
                mark_price=base_price, index_price=base_price,
                bid_ask_spread_bps=2.0, volume_24h=400_000_000.0,
                open_interest=900_000.0, funding_interval_hours=8,
                next_funding_time=nft, source_type="real_api",
                field_completeness_score=1.0, placeholder_fields_json="[]",
                normalization_version="v3",
            ))
    insert_market_snapshots(db_url, rows)


def test_builder_persists_cost_profile_metadata(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'cost.sqlite3'}"
    init_db(db_url)
    _seed_minimal_snapshots(db_url, hours=6)
    summary = build_training_samples(
        db_url=db_url,
        lookahead_cycles=2,
        alignment_tolerance_seconds=0,
        cost_profile="vip0_taker",
        notional=10_000.0,
    )
    assert summary["cost_profile"] == "vip0_taker"
    assert summary["notional_mode"] == "fixed"
    rows = fetch_training_samples(db_url=db_url, limit=10)
    assert rows, "expected samples"
    r = rows[0]
    assert r["label_cost_profile"] == "vip0_taker"
    assert r["label_cost_version"] == "v1"
    assert r["label_notional"] == pytest.approx(10_000.0)
    assert r["label_total_cost"] > 0
    # vip0_taker cost is higher than naive_fixed cost (8) -> >= 8
    assert r["label_total_cost"] > 8.0
    # funding_pnl_2 must be populated for rows where we have two future cycles
    assert (
        r.get("label_funding_pnl_2_cycles") is not None
        or r.get("label_net_pnl_2_cycles") is None
    )


def test_cost_profile_swap_changes_net_pnl(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'cost2.sqlite3'}"
    init_db(db_url)
    _seed_minimal_snapshots(db_url, hours=6)
    build_training_samples(db_url=db_url, lookahead_cycles=2,
                           cost_profile="naive_fixed")
    rows_naive = fetch_training_samples(db_url=db_url, limit=10)
    naive_net = next(
        (r["label_net_pnl_2_cycles"] for r in rows_naive
         if r["label_net_pnl_2_cycles"] is not None),
        None,
    )
    assert naive_net is not None

    # Rebuild under vip0_taker
    init_db(db_url)  # schema only; no truncate needed -- we use a fresh DB
    db_url2 = f"sqlite:///{tmp_path / 'cost2b.sqlite3'}"
    init_db(db_url2)
    _seed_minimal_snapshots(db_url2, hours=6)
    build_training_samples(db_url=db_url2, lookahead_cycles=2,
                           cost_profile="vip0_taker")
    rows_vip = fetch_training_samples(db_url=db_url2, limit=10)
    vip_net = next(
        (r["label_net_pnl_2_cycles"] for r in rows_vip
         if r["label_net_pnl_2_cycles"] is not None),
        None,
    )
    assert vip_net is not None
    # vip0_taker cost > naive_fixed cost, so net_pnl must be strictly smaller
    assert vip_net < naive_net


def test_quality_scaled_notional_reduces_cost_for_low_quality(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'cost3.sqlite3'}"
    init_db(db_url)
    _seed_minimal_snapshots(db_url, hours=6)
    build_training_samples(
        db_url=db_url, lookahead_cycles=2,
        cost_profile="naive_fixed",
        notional=10_000.0, notional_mode="quality_scaled",
    )
    rows = fetch_training_samples(db_url=db_url, limit=50)
    assert rows
    for r in rows:
        q = r["pair_quality_score"] or 0.0
        expected = 10_000.0 * max(0.25, min(1.0, q))
        assert r["label_notional"] == pytest.approx(expected, rel=1e-3)


# ---------- rescoring ----------


def test_avg_spread_component_inverts_legacy_formula() -> None:
    # spread_cost_bps_est = avg_spread + 8
    assert _avg_spread_component_bps({"spread_cost_bps_est": 10.0}) == 2.0
    assert _avg_spread_component_bps({"spread_cost_bps_est": 5.0}) == 0.0
    assert _avg_spread_component_bps({}) == 0.0


def test_rescore_under_higher_cost_lowers_net_pnl(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'resc.sqlite3'}"
    init_db(db_url)
    _seed_minimal_snapshots(db_url, hours=6)
    build_training_samples(db_url=db_url, lookahead_cycles=2,
                           cost_profile="naive_fixed")
    rows = fetch_training_samples(db_url=db_url, limit=20)
    for r in rows:
        if r["label_funding_pnl_2_cycles"] is None:
            continue
        naive_rs = rescore_row_under_profile(r, get_profile("naive_fixed"), horizon=2)
        vip_rs = rescore_row_under_profile(r, get_profile("vip0_taker"), horizon=2)
        # Sanity: rescoring with the same profile reproduces the stored cost
        # within rounding (spread inverted from spread_cost_bps_est only
        # approximately recovers the original avg spread but the relation
        # naive <= vip must hold).
        assert vip_rs["total_cost"] > naive_rs["total_cost"]
        assert vip_rs["net_pnl"] < naive_rs["net_pnl"]
        break  # one row is enough


def test_summarise_profile_over_rows_emits_topk(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'sum.sqlite3'}"
    init_db(db_url)
    _seed_minimal_snapshots(db_url, hours=8)
    build_training_samples(db_url=db_url, lookahead_cycles=2,
                           cost_profile="naive_fixed")
    rows = fetch_training_samples(db_url=db_url, limit=200)
    rows = [r for r in rows if r["label_funding_pnl_2_cycles"] is not None]
    out = summarise_profile_over_rows(rows, "naive_fixed", horizon=2)
    assert out["profile"] == "naive_fixed"
    assert out["n_rows"] > 0
    assert "top_10_avg_pnl" in out
    assert "positive_label_rate" in out


# ---------- CLI ----------


def test_show_cost_profile_cli_lists_all() -> None:
    runner = CliRunner()
    r = runner.invoke(app, ["show-cost-profile"])
    assert r.exit_code == 0, r.output
    import json as _json
    payload = _json.loads(r.stdout)
    names = {p["name"] for p in payload["profiles"]}
    assert "naive_fixed" in names and "vip0_taker" in names


def test_show_cost_profile_cli_single(monkeypatch) -> None:
    runner = CliRunner()
    r = runner.invoke(app, ["show-cost-profile", "--profile", "maker_bias"])
    assert r.exit_code == 0, r.output
    import json as _json
    payload = _json.loads(r.stdout)
    assert payload["name"] == "maker_bias"
    assert payload["maker_fraction"] == 0.8


def test_compare_cost_profiles_cli(tmp_path: Path, monkeypatch) -> None:
    db_url = f"sqlite:///{tmp_path / 'cmp.sqlite3'}"
    init_db(db_url)
    _seed_minimal_snapshots(db_url, hours=8)
    build_training_samples(db_url=db_url, lookahead_cycles=2,
                           cost_profile="naive_fixed")
    # Point the CLI settings at our DB
    from funding_sim_lab import cli as cli_mod
    monkeypatch.setattr(
        cli_mod,
        "load_settings",
        lambda: type("S", (), {"app": type("A", (), {"db_url": db_url})()})(),
    )
    runner = CliRunner()
    r = runner.invoke(app, ["compare-cost-profiles"])
    assert r.exit_code == 0, r.output
    import json as _json
    payload = _json.loads(r.stdout)
    names = {s["profile"] for s in payload["summaries"]}
    assert {"naive_fixed", "vip0_taker", "mixed_maker_taker", "maker_bias"} <= names
    # At least one profile should have positive_label_rate in [0,1]
    for s in payload["summaries"]:
        if "error" not in s:
            assert 0.0 <= s["positive_label_rate"] <= 1.0
