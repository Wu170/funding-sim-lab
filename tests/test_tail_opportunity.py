"""Tests for tail opportunity report: repository helpers and CLI command.

All tests are offline — no network access required.
"""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.storage.repository import (
    build_shortlist,
    by_pair_tail_stats,
    by_symbol_pair_tail_stats,
    by_symbol_tail_stats,
)
from funding_sim_lab.storage.schema import TrainingSampleRow, init_db


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

from sqlalchemy import create_engine


@pytest.fixture
def temp_db_url() -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    Path(tmp.name).unlink(missing_ok=True)
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


def _seed_samples(db_url: str, rows: list[dict]) -> None:
    """Insert TrainingSampleRow records directly for testing."""
    from funding_sim_lab.storage.schema import Base

    engine = create_engine(db_url)
    with Session(engine) as session:
        for r in rows:
            row = TrainingSampleRow(
                ts=r["ts"],
                canonical_symbol=r.get("canonical_symbol", "BTCUSDT"),
                long_exchange=r.get("long_exchange", "binance"),
                short_exchange=r.get("short_exchange", "okx"),
                long_venue_symbol=r.get("long_venue_symbol", "BTCUSDT"),
                short_venue_symbol=r.get("short_venue_symbol", "BTC-USDT-SWAP"),
                funding_rate_long=r.get("funding_rate_long", 0.0001),
                funding_rate_short=r.get("funding_rate_short", 0.0002),
                funding_diff=r.get("funding_diff", 0.0001),
                funding_diff_bps=r.get("funding_diff_bps", 1.0),
                funding_edge=r.get("funding_edge"),
                funding_edge_bps=r.get("funding_edge_bps"),
                premium_long=r.get("premium_long", 0.0),
                premium_short=r.get("premium_short", 0.0),
                premium_diff=r.get("premium_diff", 0.0),
                mark_price_long=r.get("mark_price_long", 50000.0),
                mark_price_short=r.get("mark_price_short", 50000.0),
                index_price_long=r.get("index_price_long", 49990.0),
                index_price_short=r.get("index_price_short", 49990.0),
                spread_cost_bps_est=r.get("spread_cost_bps_est", 2.0),
                label_net_pnl_2_cycles=r.get("label_net_pnl_2_cycles"),
                quality_bucket=r.get("quality_bucket", "medium"),
                is_real_real_pair=r.get("is_real_real_pair", True),
                has_open_interest_both=r.get("has_open_interest_both", False),
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            session.add(row)
        session.commit()


def _make_rows(
    symbol: str,
    long_ex: str,
    short_ex: str,
    edge_bps_values: list[float],
    pnl_values: list[float],
) -> list[dict]:
    rows = []
    for i, (edge, pnl) in enumerate(zip(edge_bps_values, pnl_values)):
        rows.append({
            "ts": f"2026-01-{i + 1:02d}T08:00:00+00:00",
            "canonical_symbol": symbol,
            "long_exchange": long_ex,
            "short_exchange": short_ex,
            "long_venue_symbol": symbol,
            "short_venue_symbol": symbol,
            "funding_edge_bps": edge,
            "label_net_pnl_2_cycles": pnl,
        })
    return rows


# ---------------------------------------------------------------------------
# §一 repository helper: by_symbol_tail_stats
# ---------------------------------------------------------------------------


class TestBySymbolTailStats:
    def test_empty_db_returns_empty_list(self, temp_db_url: str) -> None:
        result = by_symbol_tail_stats(temp_db_url)
        assert result == []

    def test_returns_one_row_per_symbol(self, temp_db_url: str) -> None:
        rows = (
            _make_rows("BTCUSDT", "binance", "okx", [1.0, 2.0, 3.0], [-5.0, -3.0, 10.0])
            + _make_rows("ETHUSDT", "binance", "okx", [0.5, 0.8], [-8.0, -2.0])
        )
        _seed_samples(temp_db_url, rows)
        result = by_symbol_tail_stats(temp_db_url)
        symbols = [r["symbol"] for r in result]
        assert "BTCUSDT" in symbols
        assert "ETHUSDT" in symbols
        assert len(symbols) == len(set(symbols))  # no duplicates

    def test_max_funding_edge_bps_correct(self, temp_db_url: str) -> None:
        rows = _make_rows("BTCUSDT", "binance", "okx", [1.0, 5.0, 3.0], [0.0, 0.0, 0.0])
        _seed_samples(temp_db_url, rows)
        result = by_symbol_tail_stats(temp_db_url)
        btc = next(r for r in result if r["symbol"] == "BTCUSDT")
        assert btc["max_funding_edge_bps"] == pytest.approx(5.0, rel=1e-4)

    def test_p99_funding_edge_bps_present(self, temp_db_url: str) -> None:
        rows = _make_rows("BTCUSDT", "binance", "okx", list(range(1, 101)), [0.0] * 100)
        _seed_samples(temp_db_url, rows)
        result = by_symbol_tail_stats(temp_db_url)
        btc = next(r for r in result if r["symbol"] == "BTCUSDT")
        assert btc["p99_funding_edge_bps"] is not None
        assert btc["p99_funding_edge_bps"] >= btc["p95_funding_edge_bps"]

    def test_positive_label_rate_correct(self, temp_db_url: str) -> None:
        pnl_vals = [10.0, 10.0, -5.0, -5.0]  # 2/4 positive
        rows = _make_rows("ETHUSDT", "binance", "okx", [1.0] * 4, pnl_vals)
        _seed_samples(temp_db_url, rows)
        result = by_symbol_tail_stats(temp_db_url)
        eth = next(r for r in result if r["symbol"] == "ETHUSDT")
        assert eth["positive_label_rate"] == pytest.approx(0.5, rel=1e-4)

    def test_top10_avg_pnl_correct(self, temp_db_url: str) -> None:
        pnl_vals = [float(i) for i in range(1, 21)]  # 1..20
        rows = _make_rows("SOLUSDT", "binance", "okx", [1.0] * 20, pnl_vals)
        _seed_samples(temp_db_url, rows)
        result = by_symbol_tail_stats(temp_db_url)
        sol = next(r for r in result if r["symbol"] == "SOLUSDT")
        # top-10 of 1..20 are 11..20, avg = 15.5
        assert sol["top10_avg_pnl"] == pytest.approx(15.5, rel=1e-4)

    def test_sort_order_descending_by_p99_pnl(self, temp_db_url: str) -> None:
        rows = (
            _make_rows("BTCUSDT", "binance", "okx", [1.0] * 20, list(range(1, 21)))
            + _make_rows("ETHUSDT", "binance", "okx", [1.0] * 5, [-1.0] * 5)
        )
        _seed_samples(temp_db_url, rows)
        result = by_symbol_tail_stats(temp_db_url, sort_by="p99_label_net_pnl_2_cycles")
        assert result[0]["symbol"] == "BTCUSDT"

    def test_limit_respected(self, temp_db_url: str) -> None:
        for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]:
            _seed_samples(temp_db_url, _make_rows(sym, "binance", "okx", [1.0], [5.0]))
        result = by_symbol_tail_stats(temp_db_url, limit=3)
        assert len(result) <= 3

    def test_required_fields_present(self, temp_db_url: str) -> None:
        _seed_samples(
            temp_db_url,
            _make_rows("BTCUSDT", "binance", "okx", [1.0, 2.0], [5.0, -3.0]),
        )
        result = by_symbol_tail_stats(temp_db_url)
        row = result[0]
        for field in [
            "symbol", "sample_count", "max_funding_edge_bps",
            "p99_funding_edge_bps", "p95_funding_edge_bps",
            "max_label_net_pnl_2_cycles", "p99_label_net_pnl_2_cycles",
            "p95_label_net_pnl_2_cycles", "positive_label_rate", "top10_avg_pnl",
        ]:
            assert field in row, f"Missing field: {field}"


# ---------------------------------------------------------------------------
# §二 repository helper: by_pair_tail_stats
# ---------------------------------------------------------------------------


class TestByPairTailStats:
    def test_empty_db_returns_empty_list(self, temp_db_url: str) -> None:
        result = by_pair_tail_stats(temp_db_url)
        assert result == []

    def test_returns_one_row_per_pair(self, temp_db_url: str) -> None:
        rows = (
            _make_rows("BTCUSDT", "binance", "okx", [1.0, 2.0], [5.0, -3.0])
            + _make_rows("BTCUSDT", "binance", "bybit", [1.0, 2.0], [4.0, -2.0])
        )
        _seed_samples(temp_db_url, rows)
        result = by_pair_tail_stats(temp_db_url)
        pairs = [(r["long_exchange"], r["short_exchange"]) for r in result]
        assert ("binance", "okx") in pairs
        assert ("binance", "bybit") in pairs
        assert len(pairs) == len(set(pairs))

    def test_required_fields_present(self, temp_db_url: str) -> None:
        _seed_samples(
            temp_db_url,
            _make_rows("BTCUSDT", "binance", "okx", [1.0, 2.0], [5.0, -3.0]),
        )
        result = by_pair_tail_stats(temp_db_url)
        row = result[0]
        for field in [
            "long_exchange", "short_exchange", "sample_count",
            "max_funding_edge_bps", "p99_funding_edge_bps", "p95_funding_edge_bps",
            "max_label_net_pnl_2_cycles", "p99_label_net_pnl_2_cycles",
            "positive_label_rate", "top10_avg_pnl",
        ]:
            assert field in row, f"Missing field: {field}"

    def test_sort_by_top10_avg_pnl(self, temp_db_url: str) -> None:
        # binance↔okx has better top-10 pnl than binance↔bybit
        rows = (
            _make_rows("BTCUSDT", "binance", "okx", [1.0] * 20, list(range(1, 21)))
            + _make_rows("BTCUSDT", "binance", "bybit", [1.0] * 20, [-float(i) for i in range(1, 21)])
        )
        _seed_samples(temp_db_url, rows)
        result = by_pair_tail_stats(temp_db_url, sort_by="top10_avg_pnl")
        assert result[0]["long_exchange"] == "binance"
        assert result[0]["short_exchange"] == "okx"


# ---------------------------------------------------------------------------
# §三 repository helper: by_symbol_pair_tail_stats
# ---------------------------------------------------------------------------


class TestBySymbolPairTailStats:
    def test_empty_db_returns_empty_list(self, temp_db_url: str) -> None:
        result = by_symbol_pair_tail_stats(temp_db_url)
        assert result == []

    def test_returns_one_row_per_symbol_pair_combo(self, temp_db_url: str) -> None:
        rows = (
            _make_rows("BTCUSDT", "binance", "okx", [1.0, 2.0], [5.0, -3.0])
            + _make_rows("ETHUSDT", "binance", "okx", [1.0, 2.0], [4.0, -2.0])
            + _make_rows("BTCUSDT", "binance", "bybit", [1.0, 2.0], [3.0, -1.0])
        )
        _seed_samples(temp_db_url, rows)
        result = by_symbol_pair_tail_stats(temp_db_url)
        combos = [(r["symbol"], r["long_exchange"], r["short_exchange"]) for r in result]
        assert ("BTCUSDT", "binance", "okx") in combos
        assert ("ETHUSDT", "binance", "okx") in combos
        assert ("BTCUSDT", "binance", "bybit") in combos
        assert len(combos) == len(set(combos))

    def test_required_fields_present(self, temp_db_url: str) -> None:
        _seed_samples(
            temp_db_url,
            _make_rows("BTCUSDT", "binance", "okx", [1.0, 2.0], [5.0, -3.0]),
        )
        result = by_symbol_pair_tail_stats(temp_db_url)
        row = result[0]
        for field in [
            "symbol", "long_exchange", "short_exchange", "sample_count",
            "max_funding_edge_bps", "p99_funding_edge_bps",
            "max_label_net_pnl_2_cycles", "p99_label_net_pnl_2_cycles",
            "positive_label_rate", "top10_avg_pnl",
        ]:
            assert field in row, f"Missing field: {field}"

    def test_high_pnl_combo_ranks_first(self, temp_db_url: str) -> None:
        rows = (
            _make_rows("SOLUSDT", "okx", "bybit", [5.0] * 20, [20.0] * 20)
            + _make_rows("BTCUSDT", "binance", "okx", [1.0] * 20, [-5.0] * 20)
        )
        _seed_samples(temp_db_url, rows)
        result = by_symbol_pair_tail_stats(
            temp_db_url, sort_by="p99_label_net_pnl_2_cycles"
        )
        assert result[0]["symbol"] == "SOLUSDT"
        assert result[0]["long_exchange"] == "okx"


# ---------------------------------------------------------------------------
# §四 build_shortlist
# ---------------------------------------------------------------------------


class TestBuildShortlist:
    def test_empty_db_returns_empty_shortlist(self, temp_db_url: str) -> None:
        result = build_shortlist(temp_db_url, top_k=5)
        assert result["top_symbols"] == []
        assert result["top_pairs"] == []
        assert result["top_symbol_pairs"] == []

    def test_shortlist_limits_to_top_k(self, temp_db_url: str) -> None:
        for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT"]:
            _seed_samples(temp_db_url, _make_rows(sym, "binance", "okx", [1.0], [5.0]))
        result = build_shortlist(temp_db_url, top_k=3)
        assert len(result["top_symbols"]) <= 3

    def test_shortlist_has_sort_by_key(self, temp_db_url: str) -> None:
        result = build_shortlist(temp_db_url, top_k=5)
        assert "sort_by" in result
        assert result["sort_by"] == "p99_label_net_pnl_2_cycles"


# ---------------------------------------------------------------------------
# §五 CLI: tail-opportunity-report
# ---------------------------------------------------------------------------


class TestTailOpportunityCLI:
    def test_command_exists_and_exits_0(self, temp_db_url: str) -> None:
        runner = CliRunner()
        with patch("funding_sim_lab.cli.load_settings") as mock_settings:
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(app, ["tail-opportunity-report"])
        assert result.exit_code == 0, result.output

    def test_output_has_all_sections(self, temp_db_url: str) -> None:
        runner = CliRunner()
        with patch("funding_sim_lab.cli.load_settings") as mock_settings:
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(app, ["tail-opportunity-report"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "by_symbol" in data
        assert "by_pair" in data
        assert "by_symbol_pair" in data
        assert "shortlist" in data

    def test_no_shortlist_flag(self, temp_db_url: str) -> None:
        runner = CliRunner()
        with patch("funding_sim_lab.cli.load_settings") as mock_settings:
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(app, ["tail-opportunity-report", "--no-shortlist"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "shortlist" not in data

    def test_sort_by_custom_field(self, temp_db_url: str) -> None:
        runner = CliRunner()
        with patch("funding_sim_lab.cli.load_settings") as mock_settings:
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(
                app,
                ["tail-opportunity-report", "--sort-by", "max_label_net_pnl_2_cycles"],
            )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["sort_by"] == "max_label_net_pnl_2_cycles"

    def test_top_k_option(self, temp_db_url: str) -> None:
        # Seed 5 symbols
        for i, sym in enumerate(["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]):
            _seed_samples(
                temp_db_url,
                _make_rows(sym, "binance", "okx", [float(i + 1)], [float(i + 1)]),
            )

        runner = CliRunner()
        with patch("funding_sim_lab.cli.load_settings") as mock_settings:
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(
                app, ["tail-opportunity-report", "--top-k", "3"]
            )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert len(data["by_symbol"]) <= 3

    def test_output_with_seeded_data(self, temp_db_url: str) -> None:
        rows = (
            _make_rows("BTCUSDT", "binance", "okx", [1.0, 2.0, 100.0], [-5.0, 20.0, 50.0])
            + _make_rows("SOLUSDT", "bybit", "bitunix", [0.5, 0.6], [-10.0, -8.0])
        )
        _seed_samples(temp_db_url, rows)

        runner = CliRunner()
        with patch("funding_sim_lab.cli.load_settings") as mock_settings:
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(app, ["tail-opportunity-report"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        symbols = [r["symbol"] for r in data["by_symbol"]]
        assert "BTCUSDT" in symbols
        assert "SOLUSDT" in symbols

    def test_by_symbol_sorted_correctly(self, temp_db_url: str) -> None:
        # BTC has high p99 pnl, ETH has low
        rows = (
            _make_rows("BTCUSDT", "binance", "okx", [1.0] * 20, list(range(1, 21)))
            + _make_rows("ETHUSDT", "binance", "okx", [1.0] * 20, [-float(i) for i in range(1, 21)])
        )
        _seed_samples(temp_db_url, rows)

        runner = CliRunner()
        with patch("funding_sim_lab.cli.load_settings") as mock_settings:
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(app, ["tail-opportunity-report", "--no-shortlist"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["by_symbol"][0]["symbol"] == "BTCUSDT"


# ---------------------------------------------------------------------------
# §六 Structural stability tests
# ---------------------------------------------------------------------------


class TestStructuralStability:
    def test_by_symbol_tail_stats_sample_count_correct(
        self, temp_db_url: str
    ) -> None:
        rows = _make_rows("BTCUSDT", "binance", "okx", [1.0, 2.0, 3.0], [5.0, -3.0, 1.0])
        _seed_samples(temp_db_url, rows)
        result = by_symbol_tail_stats(temp_db_url)
        btc = next(r for r in result if r["symbol"] == "BTCUSDT")
        assert btc["sample_count"] == 3

    def test_null_edge_bps_handled_gracefully(self, temp_db_url: str) -> None:
        """Records with NULL funding_edge_bps should not break the percentile calc."""
        rows = [
            {
                "ts": "2026-01-01T08:00:00+00:00",
                "canonical_symbol": "BTCUSDT",
                "long_exchange": "binance",
                "short_exchange": "okx",
                "funding_edge_bps": None,  # explicitly NULL
                "label_net_pnl_2_cycles": 5.0,
            }
        ]
        _seed_samples(temp_db_url, rows)
        result = by_symbol_tail_stats(temp_db_url)
        btc = next((r for r in result if r["symbol"] == "BTCUSDT"), None)
        assert btc is not None
        assert btc["max_funding_edge_bps"] is None

    def test_null_pnl_handled_gracefully(self, temp_db_url: str) -> None:
        rows = [
            {
                "ts": "2026-01-01T08:00:00+00:00",
                "canonical_symbol": "ETHUSDT",
                "long_exchange": "binance",
                "short_exchange": "okx",
                "funding_edge_bps": 2.5,
                "label_net_pnl_2_cycles": None,  # NULL pnl
            }
        ]
        _seed_samples(temp_db_url, rows)
        result = by_symbol_tail_stats(temp_db_url)
        eth = next((r for r in result if r["symbol"] == "ETHUSDT"), None)
        assert eth is not None
        assert eth["max_label_net_pnl_2_cycles"] is None
        assert eth["positive_label_rate"] == 0.0
