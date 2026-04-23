"""Tests for the unified depth-level normalisation fix.

Covers:
  1. resolve_supported_levels rules (bitunix min=15, others pass-through)
  2. snapshot_orderbook_depth service uses effective levels, exposes them in output
  3. evaluate-shortlist-depth CLI uses effective levels for bitunix (not raw 10)
  4. effective levels appear in depth_evaluation output
  5. --use-latest-stored-snapshots re-uses stored snapshot instead of live fetch
  6. With correct levels, short_api_error no longer occurs (mocked deep book)
  7. combos_depth_feasible > 0 when both mocked books are deep enough

All tests are offline — no network access.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.ingestion.levels import resolve_supported_levels
from funding_sim_lab.ingestion.types import RawOrderbookSnapshot
from funding_sim_lab.storage.repository import (
    fetch_stored_orderbook_snap,
    insert_orderbook_snapshots,
)
from funding_sim_lab.storage.schema import init_db


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_db_url():
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    Path(tmp.name).unlink(missing_ok=True)
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


def _deep_snap(exchange: str, sym: str = "DOTUSDT", **kw) -> RawOrderbookSnapshot:
    return RawOrderbookSnapshot(
        exchange=exchange,
        venue_symbol=sym,
        ts="2026-04-23T12:00:00+00:00",
        bids=[[1.226, 100_000.0]],
        asks=[[1.227, 100_000.0]],
        levels_requested=kw.get("levels_requested", 15),
        parse_status="ok",
        depth_source="l2_orderbook",
    )


def _error_snap(exchange: str, sym: str = "DOTUSDT") -> RawOrderbookSnapshot:
    return RawOrderbookSnapshot(
        exchange=exchange,
        venue_symbol=sym,
        ts="2026-04-23T12:00:00+00:00",
        bids=[],
        asks=[],
        levels_requested=10,
        parse_status="api_error",
        parse_error="Rate limit exceeded",
        depth_source="none",
    )


# ---------------------------------------------------------------------------
# 1. resolve_supported_levels unit tests
# ---------------------------------------------------------------------------


class TestResolveSupportedLevels:
    def test_bitunix_10_becomes_15(self) -> None:
        assert resolve_supported_levels("bitunix", 10) == 15

    def test_bitunix_5_becomes_15(self) -> None:
        assert resolve_supported_levels("bitunix", 5) == 15

    def test_bitunix_14_becomes_15(self) -> None:
        assert resolve_supported_levels("bitunix", 14) == 15

    def test_bitunix_15_stays_15(self) -> None:
        assert resolve_supported_levels("bitunix", 15) == 15

    def test_bitunix_20_stays_20(self) -> None:
        assert resolve_supported_levels("bitunix", 20) == 20

    def test_bitunix_case_insensitive(self) -> None:
        assert resolve_supported_levels("BITUNIX", 10) == 15
        assert resolve_supported_levels("Bitunix", 10) == 15

    def test_binance_10_stays_10(self) -> None:
        assert resolve_supported_levels("binance", 10) == 10

    def test_okx_10_stays_10(self) -> None:
        assert resolve_supported_levels("okx", 10) == 10

    def test_bybit_10_stays_10(self) -> None:
        assert resolve_supported_levels("bybit", 10) == 10

    def test_unknown_exchange_passes_through(self) -> None:
        assert resolve_supported_levels("someexchange", 7) == 7


# ---------------------------------------------------------------------------
# 2. Service uses effective_levels and exposes levels_effective
# ---------------------------------------------------------------------------


class TestServiceEffectiveLevels:
    def test_bitunix_effective_15_in_output(self, temp_db_url: str) -> None:
        from funding_sim_lab.ingestion.service import snapshot_orderbook_depth

        called_with_levels: list[int] = []

        def fake_fetch(syms, levels=10):
            called_with_levels.append(levels)
            return [_deep_snap("bitunix")]

        mock_conn = MagicMock()
        mock_conn.exchange_name = "bitunix"
        mock_conn.fetch_orderbook_snapshot.side_effect = fake_fetch

        result = snapshot_orderbook_depth(temp_db_url, "bitunix", ["DOTUSDT"],
                                          levels=10, connector=mock_conn)

        assert result["levels_requested"] == 10
        assert result["levels_effective"] == 15
        assert called_with_levels == [15]

    def test_binance_effective_equals_requested(self, temp_db_url: str) -> None:
        from funding_sim_lab.ingestion.service import snapshot_orderbook_depth

        called_with_levels: list[int] = []

        def fake_fetch(syms, levels=10):
            called_with_levels.append(levels)
            return [_deep_snap("binance")]

        mock_conn = MagicMock()
        mock_conn.exchange_name = "binance"
        mock_conn.fetch_orderbook_snapshot.side_effect = fake_fetch

        result = snapshot_orderbook_depth(temp_db_url, "binance", ["DOTUSDT"],
                                          levels=10, connector=mock_conn)

        assert result["levels_requested"] == 10
        assert result["levels_effective"] == 10
        assert called_with_levels == [10]


# ---------------------------------------------------------------------------
# 3. evaluate-shortlist-depth CLI sends levels=15 to bitunix when --levels 10
# ---------------------------------------------------------------------------


class TestEvaluateShortlistEffectiveLevels:
    def _run_cmd(self, temp_db_url: str, long_snap, short_snap, levels: int = 10):
        call_log: list[tuple[str, int]] = []

        def fake_fetch(syms, levels=10):
            # Determine exchange from context via the snap's exchange attribute
            return [short_snap] if short_snap.exchange != "binance" and "bitunix" in short_snap.exchange else [long_snap]

        long_conn = MagicMock()
        long_conn.exchange_name = "binance"
        long_conn.fetch_orderbook_snapshot.side_effect = lambda syms, levels=10: (
            call_log.append(("binance", levels)) or [long_snap]
        )
        short_conn = MagicMock()
        short_conn.exchange_name = "bitunix"
        short_conn.fetch_orderbook_snapshot.side_effect = lambda syms, levels=10: (
            call_log.append(("bitunix", levels)) or [short_snap]
        )

        conn_map = {"binance": long_conn, "bitunix": short_conn}

        with patch("funding_sim_lab.cli.load_settings") as ms, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mgc:
            ms.return_value.app.db_url = temp_db_url
            mgc.side_effect = lambda ex: conn_map[ex]

            runner = CliRunner()
            result = runner.invoke(
                app,
                ["evaluate-shortlist-depth",
                 "--symbols", "DOTUSDT",
                 "--pairs", "binance:bitunix",
                 "--notional", "5000",
                 "--levels", str(levels)],
            )
        return result, call_log

    def test_bitunix_receives_15_when_10_requested(self, temp_db_url: str) -> None:
        """CLI must promote levels=10 → 15 for bitunix short leg."""
        result, call_log = self._run_cmd(
            temp_db_url,
            long_snap=_deep_snap("binance"),
            short_snap=_deep_snap("bitunix"),
            levels=10,
        )
        assert result.exit_code == 0, result.output
        bitunix_calls = [lev for ex, lev in call_log if ex == "bitunix"]
        assert bitunix_calls, "bitunix connector was not called"
        assert all(lev == 15 for lev in bitunix_calls), (
            f"bitunix received levels={bitunix_calls}, expected 15"
        )

    def test_binance_receives_10_unchanged(self, temp_db_url: str) -> None:
        result, call_log = self._run_cmd(
            temp_db_url,
            long_snap=_deep_snap("binance"),
            short_snap=_deep_snap("bitunix"),
            levels=10,
        )
        assert result.exit_code == 0
        binance_calls = [lev for ex, lev in call_log if ex == "binance"]
        assert all(lev == 10 for lev in binance_calls)

    def test_effective_levels_in_output(self, temp_db_url: str) -> None:
        result, _ = self._run_cmd(
            temp_db_url,
            long_snap=_deep_snap("binance"),
            short_snap=_deep_snap("bitunix"),
            levels=10,
        )
        data = json.loads(result.output)
        assert data["levels_requested"] == 10
        de = data["results"][0]["depth_evaluation"]
        assert de["levels_requested"] == 10
        assert de["levels_effective_long"] == 10   # binance: no minimum
        assert de["levels_effective_short"] == 15  # bitunix: minimum 15

    def test_combos_feasible_with_correct_levels(self, temp_db_url: str) -> None:
        """After the fix, a deep mock book at bitunix should yield depth_feasible=True."""
        result, _ = self._run_cmd(
            temp_db_url,
            long_snap=_deep_snap("binance"),
            short_snap=_deep_snap("bitunix"),
            levels=10,
        )
        data = json.loads(result.output)
        assert data["combos_depth_feasible"] == 1, (
            "Expected 1 feasible combo but got: "
            + json.dumps(data["results"][0]["depth_evaluation"], indent=2)
        )

    def test_short_api_error_absent_with_correct_levels(self, temp_db_url: str) -> None:
        """No infeasibility_reason containing 'short_api_error'."""
        result, _ = self._run_cmd(
            temp_db_url,
            long_snap=_deep_snap("binance"),
            short_snap=_deep_snap("bitunix"),
            levels=10,
        )
        data = json.loads(result.output)
        for r in data["results"]:
            reason = r["depth_evaluation"].get("infeasibility_reason") or ""
            assert "short_api_error" not in reason, (
                f"short_api_error still present: {reason}"
            )


# ---------------------------------------------------------------------------
# 4. levels_requested / levels_effective_long / levels_effective_short
#    are present in depth_evaluation for all scenarios
# ---------------------------------------------------------------------------


class TestLevelFieldsInOutput:
    def _invoke(self, temp_db_url: str, long_s, short_s, levels: int = 10):
        conn_map = {}
        for snap in (long_s, short_s):
            m = MagicMock()
            m.exchange_name = snap.exchange
            m.fetch_orderbook_snapshot.return_value = [snap]
            conn_map[snap.exchange] = m

        with patch("funding_sim_lab.cli.load_settings") as ms, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mgc:
            ms.return_value.app.db_url = temp_db_url
            mgc.side_effect = lambda ex: conn_map[ex]
            result = CliRunner().invoke(
                app,
                ["evaluate-shortlist-depth",
                 "--symbols", "DOTUSDT",
                 "--pairs", f"{long_s.exchange}:{short_s.exchange}",
                 "--notional", "5000",
                 "--levels", str(levels)],
            )
        return result

    def test_levels_fields_present_feasible(self, temp_db_url: str) -> None:
        r = self._invoke(temp_db_url, _deep_snap("binance"), _deep_snap("bitunix"))
        data = json.loads(r.output)
        de = data["results"][0]["depth_evaluation"]
        assert "levels_requested" in de
        assert "levels_effective_long" in de
        assert "levels_effective_short" in de

    def test_levels_fields_present_infeasible(self, temp_db_url: str) -> None:
        r = self._invoke(temp_db_url, _deep_snap("binance"), _error_snap("bitunix"))
        data = json.loads(r.output)
        de = data["results"][0]["depth_evaluation"]
        assert de["levels_requested"] == 10
        assert de["levels_effective_long"] == 10
        assert de["levels_effective_short"] == 15


# ---------------------------------------------------------------------------
# 5. --use-latest-stored-snapshots re-uses stored snapshot
# ---------------------------------------------------------------------------


class TestUseStoredSnapshots:
    def test_stored_snap_reused_when_flag_set(self, temp_db_url: str) -> None:
        """When --use-latest-stored-snapshots is set, the connector is NOT called
        if a good stored snapshot exists."""
        stored_snap = _deep_snap("bitunix", levels_requested=15)
        insert_orderbook_snapshots(temp_db_url, [stored_snap])

        long_conn = MagicMock()
        long_conn.exchange_name = "binance"
        long_conn.fetch_orderbook_snapshot.return_value = [_deep_snap("binance")]

        short_conn = MagicMock()
        short_conn.exchange_name = "bitunix"
        short_conn.fetch_orderbook_snapshot.return_value = [_deep_snap("bitunix")]

        with patch("funding_sim_lab.cli.load_settings") as ms, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mgc:
            ms.return_value.app.db_url = temp_db_url
            mgc.side_effect = lambda ex: {"binance": long_conn, "bitunix": short_conn}[ex]

            result = CliRunner().invoke(
                app,
                ["evaluate-shortlist-depth",
                 "--symbols", "DOTUSDT",
                 "--pairs", "binance:bitunix",
                 "--notional", "5000",
                 "--levels", "10",
                 "--use-latest-stored-snapshots"],
            )

        assert result.exit_code == 0, result.output
        # Bitunix connector should NOT have been called (stored snap was reused)
        short_conn.fetch_orderbook_snapshot.assert_not_called()

    def test_live_fetch_used_when_no_stored_snap(self, temp_db_url: str) -> None:
        """When stored snap is absent, falls back to live fetch."""
        long_conn = MagicMock()
        long_conn.exchange_name = "binance"
        long_conn.fetch_orderbook_snapshot.return_value = [_deep_snap("binance")]

        short_conn = MagicMock()
        short_conn.exchange_name = "bitunix"
        short_conn.fetch_orderbook_snapshot.return_value = [_deep_snap("bitunix")]

        with patch("funding_sim_lab.cli.load_settings") as ms, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mgc:
            ms.return_value.app.db_url = temp_db_url
            mgc.side_effect = lambda ex: {"binance": long_conn, "bitunix": short_conn}[ex]

            result = CliRunner().invoke(
                app,
                ["evaluate-shortlist-depth",
                 "--symbols", "DOTUSDT",
                 "--pairs", "binance:bitunix",
                 "--notional", "5000",
                 "--levels", "10",
                 "--use-latest-stored-snapshots"],
            )

        assert result.exit_code == 0, result.output
        # No stored snap → live fetch must have been called
        short_conn.fetch_orderbook_snapshot.assert_called_once()

    def test_stored_snap_fallback_on_api_error(self, temp_db_url: str) -> None:
        """When live returns api_error and stored snap exists, stored is used
        as an automatic fallback (independent of --use-latest-stored-snapshots)."""
        stored_snap = _deep_snap("bitunix", levels_requested=15)
        insert_orderbook_snapshots(temp_db_url, [stored_snap])

        long_conn = MagicMock()
        long_conn.exchange_name = "binance"
        long_conn.fetch_orderbook_snapshot.return_value = [_deep_snap("binance")]

        short_conn = MagicMock()
        short_conn.exchange_name = "bitunix"
        # Live returns error → stored fallback kicks in automatically
        short_conn.fetch_orderbook_snapshot.return_value = [_error_snap("bitunix")]

        with patch("funding_sim_lab.cli.load_settings") as ms, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mgc:
            ms.return_value.app.db_url = temp_db_url
            mgc.side_effect = lambda ex: {"binance": long_conn, "bitunix": short_conn}[ex]

            # NOTE: no --use-latest-stored-snapshots; fallback is unconditional
            result = CliRunner().invoke(
                app,
                ["evaluate-shortlist-depth",
                 "--symbols", "DOTUSDT",
                 "--pairs", "binance:bitunix",
                 "--notional", "5000",
                 "--levels", "10"],
            )

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        # Should be feasible because stored snap has real data
        de = data["results"][0]["depth_evaluation"]
        assert de["depth_feasible"] is True, (
            "Expected stored fallback to yield a feasible combo"
        )
        assert de["short_depth_source_mode"] == "stored_fallback"


# ---------------------------------------------------------------------------
# 6. fetch_stored_orderbook_snap returns None for error rows
# ---------------------------------------------------------------------------


class TestFetchStoredOrderbookSnap:
    def test_returns_none_when_no_row(self, temp_db_url: str) -> None:
        result = fetch_stored_orderbook_snap(temp_db_url, "bitunix", "DOTUSDT")
        assert result is None

    def test_returns_none_for_error_row(self, temp_db_url: str) -> None:
        insert_orderbook_snapshots(temp_db_url, [_error_snap("bitunix")])
        result = fetch_stored_orderbook_snap(temp_db_url, "bitunix", "DOTUSDT")
        assert result is None  # parse_status != "ok" must be excluded

    def test_returns_snap_for_ok_row(self, temp_db_url: str) -> None:
        insert_orderbook_snapshots(temp_db_url, [_deep_snap("bitunix")])
        result = fetch_stored_orderbook_snap(temp_db_url, "bitunix", "DOTUSDT")
        assert result is not None
        assert result.parse_status == "ok"
        assert len(result.bids) > 0

    def test_returns_latest_when_multiple(self, temp_db_url: str) -> None:
        old = RawOrderbookSnapshot(
            exchange="bitunix", venue_symbol="DOTUSDT",
            ts="2026-04-22T10:00:00+00:00",
            bids=[[1.0, 1.0]], asks=[[1.1, 1.0]],
            levels_requested=15, parse_status="ok", depth_source="l2_orderbook",
        )
        new = RawOrderbookSnapshot(
            exchange="bitunix", venue_symbol="DOTUSDT",
            ts="2026-04-23T10:00:00+00:00",
            bids=[[2.0, 1.0]], asks=[[2.1, 1.0]],
            levels_requested=15, parse_status="ok", depth_source="l2_orderbook",
        )
        insert_orderbook_snapshots(temp_db_url, [old, new])
        result = fetch_stored_orderbook_snap(temp_db_url, "bitunix", "DOTUSDT")
        assert result is not None
        assert result.bids[0][0] == pytest.approx(2.0)  # newest
