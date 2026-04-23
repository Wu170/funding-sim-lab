"""Tests for L2 depth snapshot pipeline: connectors, storage, cost model, CLI.

All tests are offline — no network access. Connector HTTP calls are
monkeypatched.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.costs.depth import (
    DepthFillResult,
    _cumulative_notional,
    _side_levels,
    evaluate_pair_depth,
    simulate_fill,
)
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


def _make_book(
    best_bid: float = 100.0,
    best_ask: float = 100.1,
    levels: int = 10,
    qty_per_level: float = 10.0,
    exchange: str = "binance",
    venue_symbol: str = "BTCUSDT",
    ts: str = "2026-01-01T00:00:00+00:00",
) -> RawOrderbookSnapshot:
    """Create a simple uniform-depth orderbook for testing."""
    bids = [[best_bid - i * 0.1, qty_per_level] for i in range(levels)]
    asks = [[best_ask + i * 0.1, qty_per_level] for i in range(levels)]
    return RawOrderbookSnapshot(
        exchange=exchange,
        venue_symbol=venue_symbol,
        ts=ts,
        bids=bids,
        asks=asks,
        levels_requested=levels,
        raw_payload={},
    )


# ---------------------------------------------------------------------------
# §一 connector depth snapshot fetch (HTTP monkeypatch)
# ---------------------------------------------------------------------------


class TestBinanceOrderbookSnapshot:
    def test_fetch_returns_snapshot(self) -> None:
        from funding_sim_lab.ingestion.connectors.binance import BinanceReferenceConnector

        fake_response = {
            "lastUpdateId": 12345,
            "bids": [["30000.0", "1.5"], ["29999.0", "2.0"], ["29998.0", "0.5"]],
            "asks": [["30001.0", "1.0"], ["30002.0", "3.0"], ["30003.0", "0.8"]],
        }

        conn = BinanceReferenceConnector()
        with patch.object(conn, "_http_get", return_value=fake_response):
            snaps = conn.fetch_orderbook_snapshot(["BTCUSDT"], levels=3)

        assert len(snaps) == 1
        snap = snaps[0]
        assert snap.exchange == "binance"
        assert snap.venue_symbol == "BTCUSDT"
        assert len(snap.bids) == 3
        assert len(snap.asks) == 3
        assert snap.bids[0][0] == pytest.approx(30000.0)
        assert snap.asks[0][0] == pytest.approx(30001.0)

    def test_fetch_empty_response_returns_empty(self) -> None:
        from funding_sim_lab.ingestion.connectors.binance import BinanceReferenceConnector

        conn = BinanceReferenceConnector()
        with patch.object(conn, "_http_get", return_value=None):
            snaps = conn.fetch_orderbook_snapshot(["BTCUSDT"], levels=5)
        assert snaps == []

    def test_levels_respected(self) -> None:
        from funding_sim_lab.ingestion.connectors.binance import BinanceReferenceConnector

        # Return 20 levels but request only 5
        fake_response = {
            "lastUpdateId": 1,
            "bids": [[str(30000.0 - i), "1.0"] for i in range(20)],
            "asks": [[str(30001.0 + i), "1.0"] for i in range(20)],
        }
        conn = BinanceReferenceConnector()
        with patch.object(conn, "_http_get", return_value=fake_response):
            snaps = conn.fetch_orderbook_snapshot(["BTCUSDT"], levels=5)
        assert len(snaps[0].bids) == 5
        assert len(snaps[0].asks) == 5

    def test_empty_symbol_list_returns_empty(self) -> None:
        from funding_sim_lab.ingestion.connectors.binance import BinanceReferenceConnector

        conn = BinanceReferenceConnector()
        snaps = conn.fetch_orderbook_snapshot([], levels=10)
        assert snaps == []


class TestOKXOrderbookSnapshot:
    def test_fetch_returns_snapshot(self) -> None:
        from funding_sim_lab.ingestion.connectors.okx import OkxReferenceConnector

        fake_response = {
            "data": [{
                "bids": [["30000", "1.5", "0", "1"], ["29999", "2.0", "0", "1"]],
                "asks": [["30001", "1.0", "0", "1"], ["30002", "3.0", "0", "1"]],
                "ts": "1714000000000",
            }]
        }
        conn = OkxReferenceConnector()
        # Ensure _instruments_cache is None so _resolve_venue_symbol uses structural rule
        conn._instruments_cache = None
        with patch.object(conn, "_http_get", return_value=fake_response):
            snaps = conn.fetch_orderbook_snapshot(["BTCUSDT"], levels=2)

        assert len(snaps) == 1
        snap = snaps[0]
        assert snap.exchange == "okx"
        assert len(snap.bids) == 2
        assert snap.bids[0][0] == pytest.approx(30000.0)

    def test_empty_data_returns_empty(self) -> None:
        from funding_sim_lab.ingestion.connectors.okx import OkxReferenceConnector

        fake_response = {"data": []}
        conn = OkxReferenceConnector()
        conn._instruments_cache = None
        with patch.object(conn, "_http_get", return_value=fake_response):
            snaps = conn.fetch_orderbook_snapshot(["BTCUSDT"], levels=5)
        assert snaps == []


class TestBybitOrderbookSnapshot:
    def test_fetch_returns_snapshot(self) -> None:
        from funding_sim_lab.ingestion.connectors.bybit import BybitReferenceConnector

        fake_response = {
            "result": {
                "b": [["30000.0", "1.5"], ["29999.0", "2.0"]],
                "a": [["30001.0", "1.0"], ["30002.0", "3.0"]],
                "seq": 999,
                "ts": 1714000000000,
            }
        }
        conn = BybitReferenceConnector()
        with patch.object(conn, "_http_get", return_value=fake_response):
            snaps = conn.fetch_orderbook_snapshot(["BTCUSDT"], levels=2)

        assert len(snaps) == 1
        snap = snaps[0]
        assert snap.exchange == "bybit"
        assert snap.bids[0][0] == pytest.approx(30000.0)
        assert snap.asks[0][0] == pytest.approx(30001.0)


class TestBitunixOrderbookSnapshot:
    def test_fetch_returns_snapshot(self) -> None:
        from funding_sim_lab.ingestion.connectors.bitunix import BitunixReferenceConnector

        fake_response = {
            "data": {
                "bids": [["30000", "1.5"], ["29999", "2.0"]],
                "asks": [["30001", "1.0"], ["30002", "3.0"]],
                "ts": 1714000000,
            }
        }
        conn = BitunixReferenceConnector()
        with patch.object(conn, "_http_get", return_value=fake_response):
            snaps = conn.fetch_orderbook_snapshot(["BTCUSDT"], levels=2)

        assert len(snaps) == 1
        snap = snaps[0]
        assert snap.exchange == "bitunix"
        assert snap.bids[0][0] == pytest.approx(30000.0)
        assert snap.asks[0][0] == pytest.approx(30001.0)

    def test_missing_data_key_returns_empty(self) -> None:
        from funding_sim_lab.ingestion.connectors.bitunix import BitunixReferenceConnector

        conn = BitunixReferenceConnector()
        with patch.object(conn, "_http_get", return_value={"code": 0}):
            snaps = conn.fetch_orderbook_snapshot(["BTCUSDT"], levels=5)
        # data is empty dict → bids/asks default to [] → snap with empty sides
        assert len(snaps) == 1
        assert snaps[0].bids == []
        assert snaps[0].asks == []


# ---------------------------------------------------------------------------
# §二 raw_orderbook_snapshots DB insert and fetch
# ---------------------------------------------------------------------------


class TestOrderbookSnapshotStorage:
    def test_insert_and_fetch(self, temp_db_url: str) -> None:
        snap = _make_book()
        inserted = insert_orderbook_snapshots(temp_db_url, [snap])
        assert inserted == 1

        rows = fetch_latest_orderbook_snapshots(temp_db_url, exchange="binance")
        assert len(rows) == 1
        row = rows[0]
        assert row["exchange"] == "binance"
        assert row["venue_symbol"] == "BTCUSDT"
        assert row["best_bid"] == pytest.approx(100.0)
        assert row["best_ask"] == pytest.approx(100.1)

    def test_duplicate_ignored(self, temp_db_url: str) -> None:
        snap = _make_book()
        n1 = insert_orderbook_snapshots(temp_db_url, [snap])
        n2 = insert_orderbook_snapshots(temp_db_url, [snap])
        assert n1 == 1
        assert n2 == 0  # duplicate ignored

    def test_spread_bps_computed_correctly(self, temp_db_url: str) -> None:
        # best_bid=100, best_ask=100.2 → spread=0.2, mid=100.1
        # spread_bps = 0.2/100.1*10000 ≈ 19.98
        snap = _make_book(best_bid=100.0, best_ask=100.2)
        insert_orderbook_snapshots(temp_db_url, [snap])
        rows = fetch_latest_orderbook_snapshots(temp_db_url)
        assert rows[0]["spread_bps"] == pytest.approx(19.98, rel=1e-2)

    def test_depth_notional_top1_correct(self, temp_db_url: str) -> None:
        # best_ask=30001, qty=1.5 → top-1 ask notional = 30001*1.5 = 45001.5
        snap = RawOrderbookSnapshot(
            exchange="binance",
            venue_symbol="BTCUSDT",
            ts="2026-01-01T01:00:00+00:00",
            bids=[[30000.0, 1.5]],
            asks=[[30001.0, 1.5]],
            levels_requested=1,
        )
        insert_orderbook_snapshots(temp_db_url, [snap])
        rows = fetch_latest_orderbook_snapshots(temp_db_url)
        assert rows[0]["ask_depth_notional_1"] == pytest.approx(30001.0 * 1.5, rel=1e-4)

    def test_depth_notional_top5_cumulative(self, temp_db_url: str) -> None:
        # 5 ask levels each with qty=1, prices 100.1..100.5
        asks = [[100.1 + i * 0.1, 1.0] for i in range(10)]
        bids = [[100.0 - i * 0.1, 1.0] for i in range(10)]
        snap = RawOrderbookSnapshot(
            exchange="binance",
            venue_symbol="ETHUSDT",
            ts="2026-01-01T02:00:00+00:00",
            bids=bids,
            asks=asks,
            levels_requested=10,
        )
        insert_orderbook_snapshots(temp_db_url, [snap])
        rows = fetch_latest_orderbook_snapshots(temp_db_url, venue_symbol="ETHUSDT")
        expected_top5 = sum(asks[i][0] * asks[i][1] for i in range(5))
        assert rows[0]["ask_depth_notional_5"] == pytest.approx(expected_top5, rel=1e-4)

    def test_filter_by_exchange(self, temp_db_url: str) -> None:
        snap_b = _make_book(exchange="binance", venue_symbol="BTCUSDT",
                            ts="2026-01-01T00:00:00+00:00")
        snap_o = _make_book(exchange="okx", venue_symbol="BTC-USDT-SWAP",
                            ts="2026-01-01T00:00:00+00:00")
        insert_orderbook_snapshots(temp_db_url, [snap_b, snap_o])
        rows_b = fetch_latest_orderbook_snapshots(temp_db_url, exchange="binance")
        assert all(r["exchange"] == "binance" for r in rows_b)
        rows_o = fetch_latest_orderbook_snapshots(temp_db_url, exchange="okx")
        assert all(r["exchange"] == "okx" for r in rows_o)

    def test_empty_book_stored_gracefully(self, temp_db_url: str) -> None:
        snap = RawOrderbookSnapshot(
            exchange="bitunix",
            venue_symbol="DOTUSDT",
            ts="2026-01-01T03:00:00+00:00",
            bids=[],
            asks=[],
            levels_requested=10,
        )
        inserted = insert_orderbook_snapshots(temp_db_url, [snap])
        assert inserted == 1
        rows = fetch_latest_orderbook_snapshots(temp_db_url, exchange="bitunix")
        assert rows[0]["best_bid"] is None
        assert rows[0]["spread_bps"] is None


# ---------------------------------------------------------------------------
# §三 depth aggregation helpers
# ---------------------------------------------------------------------------


class TestDepthAggregationHelpers:
    def test_cumulative_notional_top1(self) -> None:
        levels = [[30000.0, 1.5], [29999.0, 2.0], [29998.0, 0.5]]
        result = _cumulative_notional(levels, 1)
        assert result == pytest.approx(30000.0 * 1.5, rel=1e-6)

    def test_cumulative_notional_top5_less_than_5_levels(self) -> None:
        levels = [[100.0, 1.0], [99.9, 1.0]]
        result = _cumulative_notional(levels, 5)
        assert result == pytest.approx(100.0 + 99.9, rel=1e-6)

    def test_cumulative_notional_empty(self) -> None:
        assert _cumulative_notional([], 5) is None

    def test_side_levels_buy_returns_asks(self) -> None:
        bids = [[100.0, 1.0]]
        asks = [[100.1, 1.0]]
        assert _side_levels(bids, asks, "buy") is asks

    def test_side_levels_sell_returns_bids(self) -> None:
        bids = [[100.0, 1.0]]
        asks = [[100.1, 1.0]]
        assert _side_levels(bids, asks, "sell") is bids


# ---------------------------------------------------------------------------
# §四 depth-aware slippage calculation
# ---------------------------------------------------------------------------


class TestSimulateFill:
    def test_small_notional_filled_from_top_level(self) -> None:
        # Ask at 100.1 with 10 units = $1001 notional available at top
        bids = [[100.0, 10.0]]
        asks = [[100.1, 10.0]]
        result = simulate_fill("binance", "BTCUSDT", "buy", 500.0, bids, asks)
        assert not result.insufficient_depth
        assert result.executable_notional == pytest.approx(500.0, rel=1e-4)
        assert result.expected_fill_price == pytest.approx(100.1, rel=1e-4)
        assert result.slippage_bps == pytest.approx(0.0, abs=1e-4)
        assert result.levels_consumed == 1

    def test_slippage_when_order_spans_multiple_levels(self) -> None:
        # Best ask = 100.0 (10 units = $1000), next ask = 101.0 (10 units = $1010)
        # Filling $1500 → consume all of level 1 ($1000) + $500 from level 2
        bids = [[99.9, 10.0]]
        asks = [[100.0, 10.0], [101.0, 10.0]]
        result = simulate_fill("binance", "BTCUSDT", "buy", 1500.0, bids, asks)
        assert not result.insufficient_depth
        assert result.executable_notional == pytest.approx(1500.0, rel=1e-4)
        # VWAP: 10 units @ 100 + ~4.95 units @ 101 ≈ (1000 + 500) / (10 + 4.95)
        assert result.expected_fill_price > 100.0
        assert result.slippage_bps > 0  # bought above best ask

    def test_insufficient_depth_flag_set(self) -> None:
        # Only $1000 available but we want $5000
        bids = [[100.0, 10.0]]
        asks = [[100.1, 10.0]]  # only 10 units = ~$1001
        result = simulate_fill("binance", "BTCUSDT", "buy", 5000.0, bids, asks)
        assert result.insufficient_depth
        assert result.executable_notional < 5000.0

    def test_sell_side_uses_bids(self) -> None:
        bids = [[100.0, 10.0], [99.9, 10.0]]
        asks = [[100.1, 10.0]]
        result = simulate_fill("binance", "BTCUSDT", "sell", 500.0, bids, asks)
        assert not result.insufficient_depth
        # Selling hits bids → fill at best bid (100.0)
        assert result.expected_fill_price == pytest.approx(100.0, rel=1e-4)
        assert result.slippage_bps == pytest.approx(0.0, abs=1e-4)

    def test_spread_cost_bps_correct(self) -> None:
        # bid=100, ask=100.2 → mid=100.1, half-spread = 0.1, half-spread_bps ≈ 9.99
        bids = [[100.0, 10.0]]
        asks = [[100.2, 10.0]]
        result = simulate_fill("binance", "DOTUSDT", "buy", 100.0, bids, asks)
        expected = (100.2 - 100.0) / (100.1) * 10_000 / 2
        assert result.spread_cost_bps == pytest.approx(expected, rel=1e-3)

    def test_zero_notional_returns_no_fill(self) -> None:
        bids = [[100.0, 10.0]]
        asks = [[100.1, 10.0]]
        result = simulate_fill("binance", "BTCUSDT", "buy", 0.0, bids, asks)
        assert result.executable_notional == 0.0
        assert not result.insufficient_depth  # 0 target → fulfilled

    def test_empty_book_returns_insufficient(self) -> None:
        result = simulate_fill("binance", "BTCUSDT", "buy", 1000.0, [], [])
        assert result.insufficient_depth
        assert result.executable_notional == 0.0

    def test_depth_top1_top5_top10_reported(self) -> None:
        asks = [[100.0 + i * 0.1, 10.0] for i in range(15)]
        bids = [[99.9 - i * 0.1, 10.0] for i in range(15)]
        result = simulate_fill("binance", "BTCUSDT", "buy", 500.0, bids, asks)
        assert result.depth_top1_notional == pytest.approx(100.0 * 10.0, rel=1e-4)
        # top5 cumulative
        expected_top5 = sum((100.0 + i * 0.1) * 10.0 for i in range(5))
        assert result.depth_top5_notional == pytest.approx(expected_top5, rel=1e-4)
        # top10 cumulative
        expected_top10 = sum((100.0 + i * 0.1) * 10.0 for i in range(10))
        assert result.depth_top10_notional == pytest.approx(expected_top10, rel=1e-4)


# ---------------------------------------------------------------------------
# §五 evaluate_pair_depth
# ---------------------------------------------------------------------------


class TestEvaluatePairDepth:
    def _deep_book(
        self,
        best_bid: float,
        best_ask: float,
        qty_per_level: float = 1000.0,
        levels: int = 10,
    ) -> tuple[list[list[float]], list[list[float]]]:
        bids = [[best_bid - i * 0.1, qty_per_level] for i in range(levels)]
        asks = [[best_ask + i * 0.1, qty_per_level] for i in range(levels)]
        return bids, asks

    def test_feasible_for_small_notional(self) -> None:
        bids, asks = self._deep_book(100.0, 100.1)
        result = evaluate_pair_depth(
            "binance", "BTCUSDT", bids, asks,
            "bitunix", "BTCUSDT", bids, asks,
            target_notional=100.0,
        )
        assert result["depth_feasible"] is True
        assert result["total_entry_cost_bps"] >= 0

    def test_infeasible_for_large_notional_thin_book(self) -> None:
        # Only 5 units at best level = ~$500.5 notional at ask
        bids = [[100.0, 5.0]]
        asks = [[100.1, 5.0]]
        result = evaluate_pair_depth(
            "binance", "BTCUSDT", bids, asks,
            "bitunix", "BTCUSDT", bids, asks,
            target_notional=10_000.0,
        )
        assert result["depth_feasible"] is False

    def test_depth_adjusted_pnl_computed(self) -> None:
        bids, asks = self._deep_book(100.0, 100.1)
        result = evaluate_pair_depth(
            "binance", "BTCUSDT", bids, asks,
            "bitunix", "BTCUSDT", bids, asks,
            target_notional=100.0,
            funding_edge_bps=10.0,
        )
        assert result["depth_adjusted_pnl_bps"] is not None
        # depth-adjusted pnl = edge - entry cost → should be less than edge
        assert result["depth_adjusted_pnl_bps"] <= 10.0

    def test_no_funding_edge_pnl_is_none(self) -> None:
        bids, asks = self._deep_book(100.0, 100.1)
        result = evaluate_pair_depth(
            "binance", "BTCUSDT", bids, asks,
            "bitunix", "BTCUSDT", bids, asks,
            target_notional=100.0,
            funding_edge_bps=None,
        )
        assert result["depth_adjusted_pnl_bps"] is None

    def test_output_has_required_keys(self) -> None:
        bids, asks = self._deep_book(100.0, 100.1)
        result = evaluate_pair_depth(
            "binance", "BTCUSDT", bids, asks,
            "bitunix", "BTCUSDT", bids, asks,
            target_notional=1000.0,
        )
        for key in [
            "long_exchange", "short_exchange", "target_notional",
            "depth_feasible", "total_entry_cost_bps",
            "depth_adjusted_pnl_bps", "long_leg", "short_leg",
        ]:
            assert key in result, f"Missing key: {key}"

    def test_long_leg_buys_asks(self) -> None:
        # Long leg buys → hits asks. Best ask = 100.2 with big depth
        bids = [[99.9, 500.0]]
        asks = [[100.2, 500.0]]
        result = evaluate_pair_depth(
            "binance", "BTCUSDT", bids, asks,
            "bitunix", "BTCUSDT", bids, asks,
            target_notional=1000.0,
        )
        assert result["long_leg"]["slippage_bps"] == pytest.approx(0.0, abs=1e-3)

    def test_short_leg_sells_bids(self) -> None:
        bids = [[99.8, 500.0]]
        asks = [[100.2, 500.0]]
        result = evaluate_pair_depth(
            "binance", "BTCUSDT", bids, asks,
            "bitunix", "BTCUSDT", bids, asks,
            target_notional=1000.0,
        )
        assert result["short_leg"]["slippage_bps"] == pytest.approx(0.0, abs=1e-3)


# ---------------------------------------------------------------------------
# §六 snapshot_orderbook_depth service
# ---------------------------------------------------------------------------


class TestSnapshotOrderbookDepthService:
    def test_service_returns_ok_with_monkeypatched_connector(
        self, temp_db_url: str
    ) -> None:
        from funding_sim_lab.ingestion.service import snapshot_orderbook_depth

        fake_snap = _make_book(exchange="binance", venue_symbol="DOTUSDT")
        mock_conn = MagicMock()
        mock_conn.exchange_name = "binance"
        mock_conn.fetch_orderbook_snapshot.return_value = [fake_snap]

        result = snapshot_orderbook_depth(
            temp_db_url, "binance", ["DOTUSDT"], levels=10, connector=mock_conn
        )
        assert result["status"] == "ok"
        assert result["snapshots_fetched"] == 1
        assert result["rows_inserted"] == 1

    def test_service_returns_unsupported_for_stub(self, temp_db_url: str) -> None:
        """Connectors without supports_orderbook_snapshot=True return unsupported."""
        from funding_sim_lab.ingestion.capabilities import get_capability
        from funding_sim_lab.ingestion.service import snapshot_orderbook_depth

        mock_conn = MagicMock()
        mock_conn.exchange_name = "mock"
        cap = get_capability("mock")
        # mock connector doesn't advertise orderbook → we simulate via a
        # connector that raises NotImplementedError
        mock_conn.fetch_orderbook_snapshot.side_effect = NotImplementedError("no book")

        result = snapshot_orderbook_depth(
            temp_db_url, "mock", ["BTCUSDT"], levels=10, connector=mock_conn
        )
        assert result["status"] == "unsupported"

    def test_service_persists_snapshots(self, temp_db_url: str) -> None:
        from funding_sim_lab.ingestion.service import snapshot_orderbook_depth

        snaps = [
            _make_book(exchange="bybit", venue_symbol="DOTUSDT",
                       ts="2026-02-01T00:00:00+00:00"),
            _make_book(exchange="bybit", venue_symbol="WIFUSDT",
                       ts="2026-02-01T00:00:00+00:00",
                       best_bid=0.5, best_ask=0.501),
        ]
        mock_conn = MagicMock()
        mock_conn.exchange_name = "bybit"
        mock_conn.fetch_orderbook_snapshot.return_value = snaps

        result = snapshot_orderbook_depth(
            temp_db_url, "bybit", ["DOTUSDT", "WIFUSDT"], levels=10,
            connector=mock_conn,
        )
        assert result["rows_inserted"] == 2
        rows = fetch_latest_orderbook_snapshots(temp_db_url, exchange="bybit")
        assert len(rows) == 2

    def test_service_per_symbol_output_has_depth_fields(
        self, temp_db_url: str
    ) -> None:
        from funding_sim_lab.ingestion.service import snapshot_orderbook_depth

        fake_snap = _make_book(exchange="okx", venue_symbol="BTC-USDT-SWAP",
                               qty_per_level=50.0)
        mock_conn = MagicMock()
        mock_conn.exchange_name = "okx"
        mock_conn.fetch_orderbook_snapshot.return_value = [fake_snap]

        result = snapshot_orderbook_depth(
            temp_db_url, "okx", ["BTCUSDT"], levels=10, connector=mock_conn
        )
        ps = result["per_symbol"][0]
        for field in [
            "venue_symbol", "best_bid", "best_ask", "spread_bps",
            "bid_depth_notional_1", "ask_depth_notional_1",
            "bid_depth_notional_5", "ask_depth_notional_5",
        ]:
            assert field in ps, f"Missing field: {field}"


# ---------------------------------------------------------------------------
# §七 snapshot-depth CLI command
# ---------------------------------------------------------------------------


class TestSnapshotDepthCLI:
    def test_command_exits_0_with_mocked_connector(self, temp_db_url: str) -> None:
        fake_snap = _make_book(exchange="binance", venue_symbol="DOTUSDT")

        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.service.get_connector") as mock_get_conn:
            mock_settings.return_value.app.db_url = temp_db_url
            mock_conn = MagicMock()
            mock_conn.exchange_name = "binance"
            mock_conn.fetch_orderbook_snapshot.return_value = [fake_snap]
            mock_get_conn.return_value = mock_conn

            runner = CliRunner()
            result = runner.invoke(
                app,
                ["snapshot-depth", "--exchange", "binance",
                 "--symbols", "DOTUSDT", "--levels", "10"],
            )
        assert result.exit_code == 0, result.output

    def test_output_is_valid_json(self, temp_db_url: str) -> None:
        fake_snap = _make_book(exchange="binance", venue_symbol="DOTUSDT")

        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.service.get_connector") as mock_get_conn:
            mock_settings.return_value.app.db_url = temp_db_url
            mock_conn = MagicMock()
            mock_conn.exchange_name = "binance"
            mock_conn.fetch_orderbook_snapshot.return_value = [fake_snap]
            mock_get_conn.return_value = mock_conn

            runner = CliRunner()
            result = runner.invoke(
                app,
                ["snapshot-depth", "--exchange", "binance",
                 "--symbols", "DOTUSDT", "--levels", "10"],
            )
        data = json.loads(result.output)
        assert "per_symbol" in data
        assert data["exchange"] == "binance"

    def test_output_has_per_symbol_depth_fields(self, temp_db_url: str) -> None:
        fake_snap = _make_book(
            exchange="bitunix", venue_symbol="DOTUSDT",
            best_bid=6.5, best_ask=6.51, qty_per_level=10000.0,
        )

        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.service.get_connector") as mock_get_conn:
            mock_settings.return_value.app.db_url = temp_db_url
            mock_conn = MagicMock()
            mock_conn.exchange_name = "bitunix"
            mock_conn.fetch_orderbook_snapshot.return_value = [fake_snap]
            mock_get_conn.return_value = mock_conn

            runner = CliRunner()
            result = runner.invoke(
                app,
                ["snapshot-depth", "--exchange", "bitunix",
                 "--symbols", "DOTUSDT", "--levels", "10"],
            )
        data = json.loads(result.output)
        ps = data["per_symbol"][0]
        assert ps["spread_bps"] is not None
        assert ps["bid_depth_notional_10"] is not None
        assert ps["ask_depth_notional_10"] is not None


# ---------------------------------------------------------------------------
# §八 evaluate-shortlist-depth CLI command
# ---------------------------------------------------------------------------


class TestEvaluateShortlistDepthCLI:
    def _make_connector(self, exchange: str, venue_symbol: str) -> MagicMock:
        conn = MagicMock()
        conn.exchange_name = exchange
        snap = _make_book(
            exchange=exchange,
            venue_symbol=venue_symbol,
            best_bid=6.5,
            best_ask=6.51,
            qty_per_level=100_000.0,  # deep book → feasible
        )
        conn.fetch_orderbook_snapshot.return_value = [snap]
        return conn

    def test_command_exits_0(self, temp_db_url: str) -> None:
        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mock_get_conn:
            mock_settings.return_value.app.db_url = temp_db_url

            def _get(ex):
                return self._make_connector(ex, "DOTUSDT")

            mock_get_conn.side_effect = _get

            runner = CliRunner()
            result = runner.invoke(
                app,
                [
                    "evaluate-shortlist-depth",
                    "--symbols", "DOTUSDT",
                    "--pairs", "binance:bitunix",
                    "--notional", "5000",
                    "--levels", "10",
                ],
            )
        assert result.exit_code == 0, result.output

    def test_output_is_valid_json(self, temp_db_url: str) -> None:
        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mock_get_conn:
            mock_settings.return_value.app.db_url = temp_db_url
            mock_get_conn.side_effect = lambda ex: self._make_connector(ex, "DOTUSDT")

            runner = CliRunner()
            result = runner.invoke(
                app,
                [
                    "evaluate-shortlist-depth",
                    "--symbols", "DOTUSDT",
                    "--pairs", "binance:bitunix",
                    "--notional", "5000",
                    "--levels", "10",
                ],
            )
        data = json.loads(result.output)
        assert "results" in data
        assert "combos_depth_feasible" in data

    def test_feasible_combo_detected_with_deep_book(self, temp_db_url: str) -> None:
        # 100k qty per level at $6.5 → $650k top1 depth → easily fills $5k
        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mock_get_conn:
            mock_settings.return_value.app.db_url = temp_db_url
            mock_get_conn.side_effect = lambda ex: self._make_connector(ex, "DOTUSDT")

            runner = CliRunner()
            result = runner.invoke(
                app,
                [
                    "evaluate-shortlist-depth",
                    "--symbols", "DOTUSDT",
                    "--pairs", "binance:bitunix",
                    "--notional", "5000",
                    "--levels", "10",
                ],
            )
        data = json.loads(result.output)
        assert data["combos_depth_feasible"] == 1
        combo = data["results"][0]
        assert combo["depth_evaluation"]["depth_feasible"] is True

    def test_infeasible_detected_with_thin_book(self, temp_db_url: str) -> None:
        # Only 1 unit at $6.5 → $6.5 top1 depth → cannot fill $5k
        def _thin_conn(ex):
            conn = MagicMock()
            conn.exchange_name = ex
            snap = RawOrderbookSnapshot(
                exchange=ex,
                venue_symbol="WIFUSDT",
                ts="2026-01-01T00:00:00+00:00",
                bids=[[0.5, 1.0]],
                asks=[[0.501, 1.0]],
                levels_requested=10,
            )
            conn.fetch_orderbook_snapshot.return_value = [snap]
            return conn

        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mock_get_conn:
            mock_settings.return_value.app.db_url = temp_db_url
            mock_get_conn.side_effect = _thin_conn

            runner = CliRunner()
            result = runner.invoke(
                app,
                [
                    "evaluate-shortlist-depth",
                    "--symbols", "WIFUSDT",
                    "--pairs", "bybit:bitunix",
                    "--notional", "5000",
                    "--levels", "10",
                ],
            )
        data = json.loads(result.output)
        assert data["combos_depth_feasible"] == 0
        combo = data["results"][0]
        assert combo["depth_evaluation"]["depth_feasible"] is False

    def test_multiple_pairs_sorted_feasible_first(self, temp_db_url: str) -> None:
        call_count = [0]

        def _mixed_conn(ex):
            conn = MagicMock()
            conn.exchange_name = ex
            call_count[0] += 1
            # First 2 calls = binance+bitunix (deep), last 2 = okx+bitunix (thin)
            if ex in ("binance", "bitunix") and call_count[0] <= 4:
                qty = 100_000.0
            else:
                qty = 0.001
            snap = _make_book(exchange=ex, venue_symbol="DOTUSDT", qty_per_level=qty)
            conn.fetch_orderbook_snapshot.return_value = [snap]
            return conn

        with patch("funding_sim_lab.cli.load_settings") as mock_settings, \
             patch("funding_sim_lab.ingestion.registry.get_connector") as mock_get_conn:
            mock_settings.return_value.app.db_url = temp_db_url
            mock_get_conn.side_effect = _mixed_conn

            runner = CliRunner()
            result = runner.invoke(
                app,
                [
                    "evaluate-shortlist-depth",
                    "--symbols", "DOTUSDT",
                    "--pairs", "binance:bitunix",
                    "--pairs", "okx:bitunix",
                    "--notional", "5000",
                    "--levels", "10",
                ],
            )
        data = json.loads(result.output)
        # Output should be sorted feasible-first
        assert data["results"][0]["depth_evaluation"]["depth_feasible"] is True
