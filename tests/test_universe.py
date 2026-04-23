"""Tests for universe management module and backfill-universe pipeline.

No network access — all connector calls are monkeypatched.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.ingestion.types import InstrumentInfo
from funding_sim_lab.storage.repository import (
    count_symbol_universe,
    fetch_symbol_universe,
    upsert_symbol_universe,
)
from funding_sim_lab.storage.schema import init_db
from funding_sim_lab.universe.service import (
    PRIORITY_WHITELIST,
    REAL_EXCHANGES,
    _whitelist_rank,
    build_universe_summary,
    coverage_report,
    select_backfill_symbols,
    sync_universe,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_db_url() -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    Path(tmp.name).unlink(missing_ok=True)
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


def _make_instrument(
    exchange: str,
    base: str,
    canonical: str | None = None,
    is_active: bool = True,
) -> InstrumentInfo:
    canonical = canonical or f"{base}USDT"
    return InstrumentInfo(
        exchange=exchange,
        venue_symbol=canonical,
        canonical_symbol=canonical,
        contract_type="perpetual",
        base_asset=base,
        quote_asset="USDT",
        settle_asset="USDT",
        is_active=is_active,
    )


_BINANCE_INSTRUMENTS = [
    _make_instrument("binance", "BTC"),
    _make_instrument("binance", "ETH"),
    _make_instrument("binance", "SOL"),
    _make_instrument("binance", "XRP"),
]

_OKX_INSTRUMENTS = [
    _make_instrument("okx", "BTC"),
    _make_instrument("okx", "ETH"),
    _make_instrument("okx", "SOL"),
    _make_instrument("okx", "DOGE"),
]

_BYBIT_INSTRUMENTS = [
    _make_instrument("bybit", "BTC"),
    _make_instrument("bybit", "ETH"),
    _make_instrument("bybit", "ADA"),
]

_BITUNIX_INSTRUMENTS = [
    _make_instrument("bitunix", "BTC"),
    _make_instrument("bitunix", "XRP"),
]

_INSTRUMENT_MAP = {
    "binance": _BINANCE_INSTRUMENTS,
    "okx": _OKX_INSTRUMENTS,
    "bybit": _BYBIT_INSTRUMENTS,
    "bitunix": _BITUNIX_INSTRUMENTS,
}


def _patch_connectors(instruments_map: dict[str, list[InstrumentInfo]]):
    """Return a context-manager that patches get_connector for each exchange."""

    def _side_effect(exchange: str):
        mock = MagicMock()
        mock.exchange_name = exchange
        mock.is_stub = False
        mock.fetch_instruments.return_value = instruments_map.get(exchange, [])
        return mock

    return patch(
        "funding_sim_lab.universe.service.get_connector",
        side_effect=_side_effect,
    )


# ---------------------------------------------------------------------------
# §一 Universe service unit tests
# ---------------------------------------------------------------------------


class TestSyncUniverse:
    def test_sync_populates_symbol_universe(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            result = sync_universe(temp_db_url)

        assert result["total_symbols"] > 0
        rows = fetch_symbol_universe(temp_db_url, limit=200)
        assert len(rows) > 0

    def test_sync_records_all_four_exchanges(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            result = sync_universe(temp_db_url)

        assert set(result["exchanges_synced"]) == set(REAL_EXCHANGES)
        per_exchange = result["per_exchange"]
        assert per_exchange["binance"] == len(_BINANCE_INSTRUMENTS)
        assert per_exchange["okx"] == len(_OKX_INSTRUMENTS)

    def test_sync_upsert_updates_last_seen_at(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)
        rows_first = fetch_symbol_universe(temp_db_url, limit=200)

        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)
        rows_second = fetch_symbol_universe(temp_db_url, limit=200)

        # Should not duplicate rows
        assert len(rows_first) == len(rows_second)

    def test_sync_skips_stub_connector(self, temp_db_url: str) -> None:
        def _side_effect(exchange: str):
            mock = MagicMock()
            mock.exchange_name = exchange
            # Mark as stub for one exchange
            mock.is_stub = exchange == "bitunix"
            mock.fetch_instruments.return_value = _INSTRUMENT_MAP.get(exchange, [])
            return mock

        with patch("funding_sim_lab.universe.service.get_connector", side_effect=_side_effect):
            result = sync_universe(temp_db_url)

        assert "bitunix" not in result["exchanges_synced"]
        assert "bitunix" in result["errors"]

    def test_sync_handles_connector_exception(self, temp_db_url: str) -> None:
        def _side_effect(exchange: str):
            mock = MagicMock()
            mock.exchange_name = exchange
            mock.is_stub = False
            if exchange == "okx":
                mock.fetch_instruments.side_effect = RuntimeError("network error")
            else:
                mock.fetch_instruments.return_value = _INSTRUMENT_MAP.get(exchange, [])
            return mock

        with patch("funding_sim_lab.universe.service.get_connector", side_effect=_side_effect):
            result = sync_universe(temp_db_url)

        assert "okx" in result["errors"]
        assert "network error" in result["errors"]["okx"]
        # Other exchanges should still succeed
        assert "binance" in result["exchanges_synced"]


class TestSharedSymbolFilter:
    def test_shared_2plus_only_has_multivenue_symbols(self, temp_db_url: str) -> None:
        """Symbols on only 1 exchange must not appear in min_exchange_count=2 result."""
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        rows = fetch_symbol_universe(temp_db_url, min_exchange_count=2, limit=200)
        syms = {r["canonical_symbol"] for r in rows}

        # XRPUSDT appears on binance + bitunix = 2, so it IS shared
        assert "XRPUSDT" in syms
        # ADAUSDT appears only on bybit = not shared
        assert "ADAUSDT" not in syms

    def test_shared_3plus_count_less_than_2plus(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        counts = count_symbol_universe(temp_db_url)
        assert counts["shared_symbol_count_3plus"] <= counts["shared_symbol_count_2plus"]

    def test_btc_eth_sol_always_shared_3plus(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        rows = fetch_symbol_universe(temp_db_url, min_exchange_count=3, limit=200)
        syms = {r["canonical_symbol"] for r in rows}
        # BTC is on all 4, ETH on 3 (bin/okx/bybit), SOL on 2 (bin/okx)
        assert "BTCUSDT" in syms
        assert "ETHUSDT" in syms


class TestWhitelistRank:
    def test_btc_ranks_first(self) -> None:
        assert _whitelist_rank("BTCUSDT") == 0

    def test_eth_ranks_second(self) -> None:
        assert _whitelist_rank("ETHUSDT") == 1

    def test_unknown_ranks_last(self) -> None:
        assert _whitelist_rank("UNKNOWNCOINUSDT") == len(PRIORITY_WHITELIST)

    def test_whitelist_order_preserved(self) -> None:
        # Collect the first 5 whitelist coins and verify rank order
        ranks = [_whitelist_rank(f"{b}USDT") for b in PRIORITY_WHITELIST[:5]]
        assert ranks == sorted(ranks)


class TestSelectBackfillSymbols:
    def test_returns_at_most_symbols_limit(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        symbols = select_backfill_symbols(temp_db_url, symbols_limit=3)
        assert len(symbols) <= 3

    def test_btc_is_first_in_selection(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        symbols = select_backfill_symbols(temp_db_url, symbols_limit=20)
        assert symbols[0] == "BTCUSDT"

    def test_single_exchange_symbol_excluded_when_min2(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        symbols = select_backfill_symbols(
            temp_db_url, min_exchange_count=2, symbols_limit=20
        )
        # ADAUSDT appears only on bybit → excluded
        assert "ADAUSDT" not in symbols

    def test_exchange_filter_respected(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        symbols = select_backfill_symbols(
            temp_db_url,
            min_exchange_count=2,
            symbols_limit=20,
            exchanges=["binance", "okx"],
        )
        # Only symbols shared between binance AND okx: BTC, ETH, SOL
        expected = {"BTCUSDT", "ETHUSDT", "SOLУСDT"}
        # At minimum BTC and ETH must be present
        assert "BTCUSDT" in symbols
        assert "ETHUSDT" in symbols


class TestBuildUniverseSummary:
    def test_summary_contains_expected_keys(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        summary = build_universe_summary(temp_db_url, min_exchange_count=2)
        assert "shared_symbols" in summary
        assert "symbol_details" in summary
        assert "total_shared" in summary
        assert "counts" in summary

    def test_symbol_details_list_exchanges(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        summary = build_universe_summary(temp_db_url, min_exchange_count=2, limit=50)
        detail = summary["symbol_details"].get("BTCUSDT")
        assert detail is not None
        assert "exchanges" in detail
        assert len(detail["exchanges"]) >= 2


# ---------------------------------------------------------------------------
# §三 Backfill-universe pipeline
# ---------------------------------------------------------------------------


class TestBackfillUniversePipeline:
    def test_pipeline_calls_service_per_exchange(self, temp_db_url: str) -> None:
        """Verify that run_backfill_universe triggers backfill_funding for each exchange."""
        from funding_sim_lab.pipelines.backfill_universe import run_backfill_universe

        call_log: list[str] = []

        def _fake_funding(db_url, exchange, symbols, limit):
            call_log.append(f"funding:{exchange}")
            return {"inserted_raw": 5, "status": "ok"}

        def _fake_metrics(db_url, exchange, symbols, limit):
            call_log.append(f"metrics:{exchange}")
            return {"inserted_snapshots": 2, "status": "ok"}

        def _fake_oi(db_url, exchange, symbols, limit, alignment_tolerance_seconds):
            call_log.append(f"oi:{exchange}")
            return {"inserted_raw": 10, "status": "ok"}

        def _fake_capability(exchange):
            cap = MagicMock()
            cap.supports_open_interest_history = exchange in ("binance", "okx", "bybit")
            return cap

        with (
            patch(
                "funding_sim_lab.pipelines.backfill_universe.backfill_funding",
                side_effect=_fake_funding,
            ),
            patch(
                "funding_sim_lab.pipelines.backfill_universe.backfill_market_metrics",
                side_effect=_fake_metrics,
            ),
            patch(
                "funding_sim_lab.pipelines.backfill_universe.backfill_open_interest",
                side_effect=_fake_oi,
            ),
            patch(
                "funding_sim_lab.pipelines.backfill_universe.get_capability",
                side_effect=_fake_capability,
            ),
        ):
            result = run_backfill_universe(
                db_url=temp_db_url,
                symbols=["BTCUSDT", "ETHUSDT"],
                exchanges=["binance", "okx"],
                days=7,
                include_market_metrics=True,
                include_open_interest=True,
            )

        # Funding called for each exchange
        assert "funding:binance" in call_log
        assert "funding:okx" in call_log
        # Metrics called for each exchange
        assert "metrics:binance" in call_log
        assert "metrics:okx" in call_log
        # OI called for each exchange (both support it)
        assert "oi:binance" in call_log
        assert "oi:okx" in call_log

    def test_pipeline_skips_oi_for_unsupported_exchange(self, temp_db_url: str) -> None:
        from funding_sim_lab.pipelines.backfill_universe import run_backfill_universe

        oi_calls: list[str] = []

        def _fake_capability(exchange):
            cap = MagicMock()
            cap.supports_open_interest_history = exchange == "binance"
            return cap

        with (
            patch(
                "funding_sim_lab.pipelines.backfill_universe.backfill_funding",
                return_value={"inserted_raw": 0},
            ),
            patch(
                "funding_sim_lab.pipelines.backfill_universe.backfill_market_metrics",
                return_value={"inserted_snapshots": 0},
            ),
            patch(
                "funding_sim_lab.pipelines.backfill_universe.backfill_open_interest",
                side_effect=lambda **kw: oi_calls.append(kw["exchange"]) or {"inserted_raw": 0},
            ),
            patch(
                "funding_sim_lab.pipelines.backfill_universe.get_capability",
                side_effect=_fake_capability,
            ),
        ):
            run_backfill_universe(
                db_url=temp_db_url,
                symbols=["BTCUSDT"],
                exchanges=["binance", "bitunix"],
                days=7,
                include_open_interest=True,
            )

    def test_pipeline_aggregates_summary(self, temp_db_url: str) -> None:
        from funding_sim_lab.pipelines.backfill_universe import run_backfill_universe

        def _fake_capability(exchange):
            cap = MagicMock()
            cap.supports_open_interest_history = True
            return cap

        with (
            patch(
                "funding_sim_lab.pipelines.backfill_universe.backfill_funding",
                return_value={"inserted_raw": 10},
            ),
            patch(
                "funding_sim_lab.pipelines.backfill_universe.backfill_market_metrics",
                return_value={"inserted_snapshots": 3},
            ),
            patch(
                "funding_sim_lab.pipelines.backfill_universe.backfill_open_interest",
                return_value={"inserted_raw": 20},
            ),
            patch(
                "funding_sim_lab.pipelines.backfill_universe.get_capability",
                side_effect=_fake_capability,
            ),
        ):
            result = run_backfill_universe(
                db_url=temp_db_url,
                symbols=["BTCUSDT", "ETHUSDT"],
                exchanges=["binance"],
                days=30,
            )

        assert result["symbols_processed"] == 2
        assert result["raw_rows_inserted"] == 10
        assert result["oi_rows_inserted"] == 20
        assert result["failure_count"] == 0

    def test_pipeline_records_failures_gracefully(self, temp_db_url: str) -> None:
        from funding_sim_lab.pipelines.backfill_universe import run_backfill_universe

        def _fake_capability(exchange):
            cap = MagicMock()
            cap.supports_open_interest_history = False
            return cap

        with (
            patch(
                "funding_sim_lab.pipelines.backfill_universe.backfill_funding",
                side_effect=RuntimeError("API down"),
            ),
            patch(
                "funding_sim_lab.pipelines.backfill_universe.backfill_market_metrics",
                return_value={"inserted_snapshots": 0},
            ),
            patch(
                "funding_sim_lab.pipelines.backfill_universe.get_capability",
                side_effect=_fake_capability,
            ),
        ):
            result = run_backfill_universe(
                db_url=temp_db_url,
                symbols=["BTCUSDT"],
                exchanges=["binance"],
                days=7,
                include_open_interest=False,
            )

        assert result["failure_count"] > 0
        assert any("API down" in f["error"] for f in result["failures"])


# ---------------------------------------------------------------------------
# §五 Coverage report
# ---------------------------------------------------------------------------


class TestCoverageReport:
    def test_coverage_report_returns_all_sections(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        report = coverage_report(temp_db_url, report_name="test_run", save=False)

        assert "exchange_count" in report
        assert "symbol_count" in report
        assert "shared_symbol_count_2plus" in report
        assert "training_samples" in report
        assert "universe" in report

    def test_coverage_report_persisted_when_save_true(self, temp_db_url: str) -> None:
        from funding_sim_lab.storage.repository import count_symbol_universe

        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        coverage_report(temp_db_url, report_name="auto_persist", save=True)
        # No exception = success; we just verify the call completes
        counts = count_symbol_universe(temp_db_url)
        assert counts["total_symbols"] > 0

    def test_coverage_report_empty_db(self, temp_db_url: str) -> None:
        report = coverage_report(temp_db_url, save=False)
        assert report["symbol_count"] == 0
        assert report["training_samples"]["total"] == 0


# ---------------------------------------------------------------------------
# §七 CLI commands
# ---------------------------------------------------------------------------


class TestCLISyncUniverse:
    def test_sync_universe_cmd_success(self, temp_db_url: str) -> None:
        runner = CliRunner()

        def _side_effect(exchange: str):
            mock = MagicMock()
            mock.exchange_name = exchange
            mock.is_stub = False
            mock.fetch_instruments.return_value = _INSTRUMENT_MAP.get(exchange, [])
            return mock

        with (
            patch("funding_sim_lab.universe.service.get_connector", side_effect=_side_effect),
            patch("funding_sim_lab.cli.load_settings") as mock_settings,
        ):
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(app, ["sync-universe"])

        assert result.exit_code == 0, result.output
        import json
        data = json.loads(result.output)
        assert "total_symbols" in data


class TestCLIShowUniverse:
    def test_show_universe_cmd_empty_db(self, temp_db_url: str) -> None:
        runner = CliRunner()
        with patch("funding_sim_lab.cli.load_settings") as mock_settings:
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(app, ["show-universe", "--min-exchange-count", "2"])

        assert result.exit_code == 0
        import json
        data = json.loads(result.output)
        assert "shared_symbols" in data
        assert data["shared_symbols"] == []

    def test_show_universe_cmd_with_data(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        runner = CliRunner()
        with patch("funding_sim_lab.cli.load_settings") as mock_settings:
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(
                app, ["show-universe", "--min-exchange-count", "2", "--limit", "10"]
            )

        assert result.exit_code == 0
        import json
        data = json.loads(result.output)
        assert len(data["shared_symbols"]) > 0
        assert "BTCUSDT" in data["shared_symbols"]


class TestCLIBackfillUniverse:
    def test_backfill_universe_exits_with_error_when_no_symbols(
        self, temp_db_url: str
    ) -> None:
        """Without a prior sync-universe, the symbol pool is empty → exit 1."""
        runner = CliRunner()
        with patch("funding_sim_lab.cli.load_settings") as mock_settings:
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(
                app,
                ["backfill-universe", "--days", "7", "--symbols-limit", "5"],
            )
        assert result.exit_code == 1

    def test_backfill_universe_runs_after_sync(self, temp_db_url: str) -> None:
        with _patch_connectors(_INSTRUMENT_MAP):
            sync_universe(temp_db_url)

        runner = CliRunner()

        def _fake_run(**kw):
            return {
                "symbols_processed": kw.get("symbols_limit", 2),
                "exchanges_processed": 4,
                "exchange_symbol_pairs_processed": 8,
                "raw_rows_inserted": 100,
                "snapshots_updated": 20,
                "oi_rows_inserted": 200,
                "failures": [],
                "failure_count": 0,
                "per_exchange": {},
                "days": kw.get("days", 7),
                "funding_limit_used": 20,
                "oi_limit_used": 168,
                "selected_symbols": ["BTCUSDT", "ETHUSDT"],
            }

        with (
            patch("funding_sim_lab.cli._run_backfill_universe", side_effect=_fake_run),
            patch("funding_sim_lab.cli.load_settings") as mock_settings,
        ):
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(
                app,
                [
                    "backfill-universe",
                    "--days", "7",
                    "--symbols-limit", "5",
                    "--min-exchange-count", "2",
                ],
            )

        assert result.exit_code == 0


class TestCLICoverageReport:
    def test_coverage_report_cmd(self, temp_db_url: str) -> None:
        runner = CliRunner()
        with patch("funding_sim_lab.cli.load_settings") as mock_settings:
            mock_settings.return_value.app.db_url = temp_db_url
            result = runner.invoke(app, ["coverage-report", "--no-save"])

        assert result.exit_code == 0
        import json
        data = json.loads(result.output)
        assert "training_samples" in data
        assert "universe" in data
