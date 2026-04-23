"""Tests for the Bitunix (and Bybit) depth-connector fixes.

Covers:
  1. Bitunix code=0 → valid snapshot
  2. Bitunix code≠0 → error snapshot with parse_status="api_error"
  3. Bybit retCode≠0 → error snapshot
  4. Error snapshots are persisted to DB with parse_status column
  5. parse_status / parse_error / depth_source in service per_symbol output
  6. --debug flag adds debug_info to per_symbol
  7. evaluate_pair_depth infeasibility_reason values
  8. evaluate-shortlist-depth CLI shows correct infeasibility_reason

All tests are offline — no network access.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.costs.depth import evaluate_pair_depth
from funding_sim_lab.ingestion.types import RawOrderbookSnapshot
from funding_sim_lab.storage.repository import (
    fetch_latest_orderbook_snapshots,
    insert_orderbook_snapshots,
)
from funding_sim_lab.storage.schema import init_db


# ---------------------------------------------------------------------------
# Fixtures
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


# ---------------------------------------------------------------------------
# 1. Bitunix connector: code=0 → valid snapshot
# ---------------------------------------------------------------------------


class TestBitunixCodeZeroParses:
    def test_valid_response_gives_populated_bids(self) -> None:
        from funding_sim_lab.ingestion.connectors.bitunix import (
            BitunixReferenceConnector,
        )

        fake = {
            "code": 0,
            "data": {
                "bids": [["1.226", "27542.9"], ["1.225", "15142.9"]],
                "asks": [["1.227", "30674.4"], ["1.228", "42768.0"]],
            },
            "msg": "Success",
        }
        conn = BitunixReferenceConnector()
        with patch.object(conn, "_http_get", return_value=fake):
            snaps = conn.fetch_orderbook_snapshot(["DOTUSDT"], levels=5)

        assert len(snaps) == 1
        snap = snaps[0]
        assert snap.parse_status == "ok"
        assert snap.parse_error is None
        assert snap.depth_source == "l2_orderbook"
        assert len(snap.bids) == 2
        assert snap.bids[0][0] == pytest.approx(1.226)

    def test_symbol_sent_uppercase(self) -> None:
        """Connector must uppercase the symbol before sending to the API."""
        from funding_sim_lab.ingestion.connectors.bitunix import (
            BitunixReferenceConnector,
        )

        called_params = {}

        def fake_http_get(path, params=None):
            called_params.update(params or {})
            return {"code": 0, "data": {"bids": [], "asks": []}, "msg": "Success"}

        conn = BitunixReferenceConnector()
        with patch.object(conn, "_http_get", side_effect=fake_http_get):
            conn.fetch_orderbook_snapshot(["dotusdt"], levels=5)

        assert called_params.get("symbol") == "DOTUSDT"


# ---------------------------------------------------------------------------
# 2. Bitunix connector: code≠0 → error snapshot
# ---------------------------------------------------------------------------


class TestBitunixApiErrorCode:
    def _error_response(self, code: int = -1, msg: str = "Too Many Requests") -> dict:
        return {"code": code, "data": None, "msg": msg}

    def test_nonzero_code_produces_error_snapshot(self) -> None:
        from funding_sim_lab.ingestion.connectors.bitunix import (
            BitunixReferenceConnector,
        )

        conn = BitunixReferenceConnector()
        with patch.object(conn, "_http_get", return_value=self._error_response()):
            snaps = conn.fetch_orderbook_snapshot(["DOTUSDT"], levels=10)

        assert len(snaps) == 1
        snap = snaps[0]
        assert snap.parse_status == "api_error"
        assert snap.parse_error is not None
        assert snap.bids == []
        assert snap.asks == []
        assert snap.depth_source == "none"

    def test_error_snap_carries_msg_in_parse_error(self) -> None:
        from funding_sim_lab.ingestion.connectors.bitunix import (
            BitunixReferenceConnector,
        )

        conn = BitunixReferenceConnector()
        with patch.object(
            conn, "_http_get", return_value=self._error_response(code=-1003, msg="Rate limit exceeded")
        ):
            snaps = conn.fetch_orderbook_snapshot(["WIFUSDT"], levels=10)

        assert "Rate limit" in snaps[0].parse_error

    def test_error_snap_raw_payload_has_code(self) -> None:
        from funding_sim_lab.ingestion.connectors.bitunix import (
            BitunixReferenceConnector,
        )

        conn = BitunixReferenceConnector()
        with patch.object(conn, "_http_get", return_value=self._error_response(code=-1)):
            snaps = conn.fetch_orderbook_snapshot(["0GUSDT"], levels=5)

        assert snaps[0].raw_payload.get("code") == -1

    def test_multiple_symbols_one_error_one_ok(self) -> None:
        """One symbol gets an error, the other gets valid data — both stored."""
        from funding_sim_lab.ingestion.connectors.bitunix import (
            BitunixReferenceConnector,
        )

        responses = iter([
            {"code": -1, "data": None, "msg": "Rate limit"},
            {"code": 0, "data": {
                "bids": [["1.226", "100.0"]],
                "asks": [["1.227", "200.0"]],
            }, "msg": "Success"},
        ])

        conn = BitunixReferenceConnector()
        with patch.object(conn, "_http_get", side_effect=lambda *_a, **_kw: next(responses)):
            snaps = conn.fetch_orderbook_snapshot(["DOTUSDT", "WIFUSDT"], levels=5)

        assert len(snaps) == 2
        statuses = {s.venue_symbol: s.parse_status for s in snaps}
        assert statuses["DOTUSDT"] == "api_error"
        assert statuses["WIFUSDT"] == "ok"


# ---------------------------------------------------------------------------
# 3. Bybit connector: retCode≠0 → error snapshot
# ---------------------------------------------------------------------------


class TestBybitApiErrorCode:
    def test_nonzero_retcode_produces_error_snapshot(self) -> None:
        from funding_sim_lab.ingestion.connectors.bybit import (
            BybitReferenceConnector,
        )

        fake = {"retCode": 10001, "retMsg": "Not Authorised", "result": None}
        conn = BybitReferenceConnector()
        with patch.object(conn, "_http_get", return_value=fake):
            snaps = conn.fetch_orderbook_snapshot(["BTCUSDT"], levels=5)

        assert len(snaps) == 1
        snap = snaps[0]
        assert snap.parse_status == "api_error"
        assert "Not Authorised" in snap.parse_error
        assert snap.bids == []
        assert snap.depth_source == "none"

    def test_retcode_zero_parses_correctly(self) -> None:
        from funding_sim_lab.ingestion.connectors.bybit import (
            BybitReferenceConnector,
        )

        fake = {
            "retCode": 0,
            "retMsg": "OK",
            "result": {
                "b": [["30000.0", "1.5"], ["29999.0", "2.0"]],
                "a": [["30001.0", "1.0"], ["30002.0", "3.0"]],
                "seq": 123,
                "ts": 1714000000,
            },
        }
        conn = BybitReferenceConnector()
        with patch.object(conn, "_http_get", return_value=fake):
            snaps = conn.fetch_orderbook_snapshot(["BTCUSDT"], levels=2)

        assert snaps[0].parse_status == "ok"
        assert snaps[0].bids[0][0] == pytest.approx(30000.0)


# ---------------------------------------------------------------------------
# 4. Error snapshots are persisted with parse_status column
# ---------------------------------------------------------------------------


class TestErrorSnapPersistence:
    def test_api_error_snap_stored_in_db(self, temp_db_url: str) -> None:
        snap = RawOrderbookSnapshot(
            exchange="bitunix",
            venue_symbol="DOTUSDT",
            ts="2026-01-01T00:00:00+00:00",
            bids=[],
            asks=[],
            levels_requested=10,
            parse_status="api_error",
            parse_error="Rate limit exceeded",
            depth_source="none",
            raw_payload={"code": -1, "msg": "Rate limit exceeded"},
        )
        n = insert_orderbook_snapshots(temp_db_url, [snap])
        assert n == 1

        rows = fetch_latest_orderbook_snapshots(temp_db_url, exchange="bitunix")
        assert len(rows) == 1
        row = rows[0]
        assert row["best_bid"] is None
        assert row["best_ask"] is None
        assert row["parse_status"] == "api_error"
        assert "Rate limit" in row["parse_error"]
        assert row["depth_source"] == "none"

    def test_ok_snap_stored_with_correct_parse_status(self, temp_db_url: str) -> None:
        snap = RawOrderbookSnapshot(
            exchange="bitunix",
            venue_symbol="WIFUSDT",
            ts="2026-01-01T00:00:00+00:00",
            bids=[[0.18, 1000.0]],
            asks=[[0.181, 800.0]],
            levels_requested=5,
            parse_status="ok",
            depth_source="l2_orderbook",
        )
        insert_orderbook_snapshots(temp_db_url, [snap])
        rows = fetch_latest_orderbook_snapshots(temp_db_url)
        assert rows[0]["parse_status"] == "ok"
        assert rows[0]["best_bid"] == pytest.approx(0.18)
        assert rows[0]["depth_source"] == "l2_orderbook"


# ---------------------------------------------------------------------------
# 5. Service: parse_status / parse_error / depth_source in per_symbol output
# ---------------------------------------------------------------------------


class TestServiceParseStatusOutput:
    def test_ok_snap_has_parse_status_ok(self, temp_db_url: str) -> None:
        from funding_sim_lab.ingestion.service import snapshot_orderbook_depth

        good_snap = RawOrderbookSnapshot(
            exchange="bitunix",
            venue_symbol="DOTUSDT",
            ts="2026-01-02T00:00:00+00:00",
            bids=[[1.226, 10000.0]],
            asks=[[1.227, 10000.0]],
            levels_requested=10,
            parse_status="ok",
            depth_source="l2_orderbook",
        )
        mock_conn = MagicMock()
        mock_conn.exchange_name = "bitunix"
        mock_conn.fetch_orderbook_snapshot.return_value = [good_snap]

        result = snapshot_orderbook_depth(temp_db_url, "bitunix", ["DOTUSDT"],
                                          connector=mock_conn)
        ps = result["per_symbol"][0]
        assert ps["parse_status"] == "ok"
        assert ps["parse_error"] is None
        assert ps["depth_source"] == "l2_orderbook"
        assert ps["best_bid"] == pytest.approx(1.226)

    def test_api_error_snap_has_parse_status_api_error(self, temp_db_url: str) -> None:
        from funding_sim_lab.ingestion.service import snapshot_orderbook_depth

        err_snap = RawOrderbookSnapshot(
            exchange="bitunix",
            venue_symbol="DOTUSDT",
            ts="2026-01-03T00:00:00+00:00",
            bids=[],
            asks=[],
            levels_requested=10,
            parse_status="api_error",
            parse_error="Rate limit exceeded",
            depth_source="none",
        )
        mock_conn = MagicMock()
        mock_conn.exchange_name = "bitunix"
        mock_conn.fetch_orderbook_snapshot.return_value = [err_snap]

        result = snapshot_orderbook_depth(temp_db_url, "bitunix", ["DOTUSDT"],
                                          connector=mock_conn)
        ps = result["per_symbol"][0]
        assert ps["parse_status"] == "api_error"
        assert "Rate limit" in ps["parse_error"]
        assert ps["best_bid"] is None
        assert ps["bid_levels"] == 0


# ---------------------------------------------------------------------------
# 6. --debug flag adds debug_info to per_symbol
# ---------------------------------------------------------------------------


class TestDebugMode:
    def test_debug_false_no_debug_info(self, temp_db_url: str) -> None:
        from funding_sim_lab.ingestion.service import snapshot_orderbook_depth

        snap = RawOrderbookSnapshot(
            exchange="binance",
            venue_symbol="DOTUSDT",
            ts="2026-01-04T00:00:00+00:00",
            bids=[[1.0, 10.0]],
            asks=[[1.001, 10.0]],
            levels_requested=5,
        )
        mock_conn = MagicMock()
        mock_conn.exchange_name = "binance"
        mock_conn.fetch_orderbook_snapshot.return_value = [snap]

        result = snapshot_orderbook_depth(temp_db_url, "binance", ["DOTUSDT"],
                                          connector=mock_conn, debug=False)
        ps = result["per_symbol"][0]
        assert "debug_info" not in ps

    def test_debug_true_adds_debug_info(self, temp_db_url: str) -> None:
        from funding_sim_lab.ingestion.service import snapshot_orderbook_depth

        snap = RawOrderbookSnapshot(
            exchange="binance",
            venue_symbol="DOTUSDT",
            ts="2026-01-05T00:00:00+00:00",
            bids=[[1.0, 10.0]],
            asks=[[1.001, 10.0]],
            levels_requested=5,
            raw_payload={"lastUpdateId": 12345},
        )
        mock_conn = MagicMock()
        mock_conn.exchange_name = "binance"
        mock_conn.fetch_orderbook_snapshot.return_value = [snap]

        result = snapshot_orderbook_depth(temp_db_url, "binance", ["DOTUSDT"],
                                          connector=mock_conn, debug=True)
        ps = result["per_symbol"][0]
        assert "debug_info" in ps
        di = ps["debug_info"]
        assert "raw_payload_keys" in di
        assert "bids_raw_len" in di
        assert di["bids_raw_len"] == 1

    def test_debug_cli_flag_in_output(self, temp_db_url: str) -> None:
        """--debug flag via CLI should produce debug_info in JSON output."""
        snap = RawOrderbookSnapshot(
            exchange="binance",
            venue_symbol="DOTUSDT",
            ts="2026-01-06T00:00:00+00:00",
            bids=[[1.0, 10.0]],
            asks=[[1.001, 10.0]],
            levels_requested=5,
            raw_payload={"lastUpdateId": 99999},
        )
        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.service.get_connector") as mock_gc:
            mock_settings.return_value.app.db_url = temp_db_url
            mock_conn = MagicMock()
            mock_conn.exchange_name = "binance"
            mock_conn.fetch_orderbook_snapshot.return_value = [snap]
            mock_gc.return_value = mock_conn

            runner = CliRunner()
            result = runner.invoke(
                app,
                ["snapshot-depth", "--exchange", "binance",
                 "--symbols", "DOTUSDT", "--levels", "5", "--debug"],
            )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        ps = data["per_symbol"][0]
        assert "debug_info" in ps

    def test_no_debug_cli_flag_no_debug_info(self, temp_db_url: str) -> None:
        """Without --debug, debug_info should be absent from output."""
        snap = RawOrderbookSnapshot(
            exchange="binance",
            venue_symbol="DOTUSDT",
            ts="2026-01-07T00:00:00+00:00",
            bids=[[1.0, 10.0]],
            asks=[[1.001, 10.0]],
            levels_requested=5,
        )
        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.service.get_connector") as mock_gc:
            mock_settings.return_value.app.db_url = temp_db_url
            mock_conn = MagicMock()
            mock_conn.exchange_name = "binance"
            mock_conn.fetch_orderbook_snapshot.return_value = [snap]
            mock_gc.return_value = mock_conn

            runner = CliRunner()
            result = runner.invoke(
                app,
                ["snapshot-depth", "--exchange", "binance",
                 "--symbols", "DOTUSDT", "--levels", "5"],
            )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "debug_info" not in data["per_symbol"][0]


# ---------------------------------------------------------------------------
# 7. evaluate_pair_depth infeasibility_reason values
# ---------------------------------------------------------------------------


class TestInfeasibilityReason:
    def _deep(self, n=100_000.0):
        bids = [[100.0, n]]
        asks = [[100.1, n]]
        return bids, asks

    def _thin(self):
        bids = [[100.0, 0.001]]
        asks = [[100.1, 0.001]]
        return bids, asks

    def test_feasible_has_no_reason(self) -> None:
        bids, asks = self._deep()
        result = evaluate_pair_depth(
            "binance", "DOTUSDT", bids, asks,
            "bitunix", "DOTUSDT", bids, asks,
            target_notional=100.0,
        )
        assert result["depth_feasible"] is True
        assert result["infeasibility_reason"] is None

    def test_empty_long_orderbook_reason(self) -> None:
        bids, asks = self._deep()
        result = evaluate_pair_depth(
            "binance", "DOTUSDT", [], [],
            "bitunix", "DOTUSDT", bids, asks,
            target_notional=5000.0,
        )
        assert result["depth_feasible"] is False
        assert result["infeasibility_reason"] == "empty_long_orderbook"

    def test_empty_short_orderbook_reason(self) -> None:
        bids, asks = self._deep()
        result = evaluate_pair_depth(
            "binance", "DOTUSDT", bids, asks,
            "bitunix", "DOTUSDT", [], [],
            target_notional=5000.0,
        )
        assert result["depth_feasible"] is False
        assert result["infeasibility_reason"] == "empty_short_orderbook"

    def test_both_empty_reason(self) -> None:
        result = evaluate_pair_depth(
            "binance", "DOTUSDT", [], [],
            "bitunix", "DOTUSDT", [], [],
            target_notional=5000.0,
        )
        assert result["infeasibility_reason"] == "empty_orderbook_both_legs"

    def test_insufficient_long_depth_reason(self) -> None:
        thin_b, thin_a = self._thin()  # only $0.1 available
        deep_b, deep_a = self._deep()
        result = evaluate_pair_depth(
            "binance", "DOTUSDT", thin_b, thin_a,
            "bitunix", "DOTUSDT", deep_b, deep_a,
            target_notional=5000.0,
        )
        assert result["depth_feasible"] is False
        assert result["infeasibility_reason"] == "insufficient_long_depth"

    def test_insufficient_short_depth_reason(self) -> None:
        thin_b, thin_a = self._thin()
        deep_b, deep_a = self._deep()
        result = evaluate_pair_depth(
            "binance", "DOTUSDT", deep_b, deep_a,
            "bitunix", "DOTUSDT", thin_b, thin_a,
            target_notional=5000.0,
        )
        assert result["depth_feasible"] is False
        assert result["infeasibility_reason"] == "insufficient_short_depth"

    def test_both_insufficient_reason(self) -> None:
        thin_b, thin_a = self._thin()
        result = evaluate_pair_depth(
            "binance", "DOTUSDT", thin_b, thin_a,
            "bitunix", "DOTUSDT", thin_b, thin_a,
            target_notional=5000.0,
        )
        assert result["depth_feasible"] is False
        assert result["infeasibility_reason"] == "insufficient_depth_both_legs"


# ---------------------------------------------------------------------------
# 8. evaluate-shortlist-depth CLI: api_error snap shows correct reason
# ---------------------------------------------------------------------------


class TestEvaluateShortlistInfeasibilityReason:
    def _make_error_conn(self, exchange: str, sym: str) -> MagicMock:
        """Connector that returns an api_error snapshot (simulating rate-limit)."""
        conn = MagicMock()
        conn.exchange_name = exchange
        err_snap = RawOrderbookSnapshot(
            exchange=exchange,
            venue_symbol=sym,
            ts="2026-01-08T00:00:00+00:00",
            bids=[],
            asks=[],
            levels_requested=10,
            parse_status="api_error",
            parse_error="Rate limit exceeded",
            depth_source="none",
        )
        conn.fetch_orderbook_snapshot.return_value = [err_snap]
        return conn

    def _make_deep_conn(self, exchange: str, sym: str) -> MagicMock:
        conn = MagicMock()
        conn.exchange_name = exchange
        snap = RawOrderbookSnapshot(
            exchange=exchange,
            venue_symbol=sym,
            ts="2026-01-08T00:00:00+00:00",
            bids=[[1.226, 100_000.0]],
            asks=[[1.227, 100_000.0]],
            levels_requested=10,
            parse_status="ok",
            depth_source="l2_orderbook",
        )
        conn.fetch_orderbook_snapshot.return_value = [snap]
        return conn

    def test_api_error_short_leg_shows_reason(self, temp_db_url: str) -> None:
        call_map = {
            "binance": self._make_deep_conn("binance", "DOTUSDT"),
            "bitunix": self._make_error_conn("bitunix", "DOTUSDT"),
        }
        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mock_gc:
            mock_settings.return_value.app.db_url = temp_db_url
            mock_gc.side_effect = lambda ex: call_map[ex]

            runner = CliRunner()
            result = runner.invoke(
                app,
                ["evaluate-shortlist-depth",
                 "--symbols", "DOTUSDT",
                 "--pairs", "binance:bitunix",
                 "--notional", "5000",
                 "--levels", "10"],
            )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["combos_depth_feasible"] == 0
        combo = data["results"][0]
        reason = combo["depth_evaluation"].get("infeasibility_reason", "")
        assert reason and "short" in reason.lower() or "empty" in reason.lower()

    def test_both_api_error_shows_combined_reason(self, temp_db_url: str) -> None:
        call_map = {
            "binance": self._make_error_conn("binance", "DOTUSDT"),
            "bitunix": self._make_error_conn("bitunix", "DOTUSDT"),
        }
        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mock_gc:
            mock_settings.return_value.app.db_url = temp_db_url
            mock_gc.side_effect = lambda ex: call_map[ex]

            runner = CliRunner()
            result = runner.invoke(
                app,
                ["evaluate-shortlist-depth",
                 "--symbols", "DOTUSDT",
                 "--pairs", "binance:bitunix",
                 "--notional", "5000",
                 "--levels", "10"],
            )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["combos_depth_feasible"] == 0
        reason = data["results"][0]["depth_evaluation"].get("infeasibility_reason", "")
        assert reason  # must have a non-empty reason

    def test_deep_book_after_fix_is_feasible(self, temp_db_url: str) -> None:
        """Verify that once the connector returns valid data, it IS feasible."""
        call_map = {
            "binance": self._make_deep_conn("binance", "DOTUSDT"),
            "bitunix": self._make_deep_conn("bitunix", "DOTUSDT"),
        }
        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mock_gc:
            mock_settings.return_value.app.db_url = temp_db_url
            mock_gc.side_effect = lambda ex: call_map[ex]

            runner = CliRunner()
            result = runner.invoke(
                app,
                ["evaluate-shortlist-depth",
                 "--symbols", "DOTUSDT",
                 "--pairs", "binance:bitunix",
                 "--notional", "5000",
                 "--levels", "10"],
            )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["combos_depth_feasible"] == 1
        combo = data["results"][0]
        assert combo["depth_evaluation"]["depth_feasible"] is True
        assert combo["depth_evaluation"]["infeasibility_reason"] is None


# ---------------------------------------------------------------------------
# 9. Schema migration: existing DB gets new columns
# ---------------------------------------------------------------------------


class TestSchemaMigration:
    def test_fresh_db_has_parse_status_column(self, temp_db_url: str) -> None:
        from sqlalchemy import create_engine, text

        engine = create_engine(temp_db_url)
        with engine.connect() as conn:
            cols = {
                row[1]
                for row in conn.execute(
                    text("PRAGMA table_info(raw_orderbook_snapshots)")
                )
            }
        assert "parse_status" in cols
        assert "parse_error" in cols
        assert "depth_source" in cols

    def test_migration_idempotent(self, temp_db_url: str) -> None:
        """Calling init_db twice doesn't raise."""
        init_db(temp_db_url)
        init_db(temp_db_url)  # second call must be safe
