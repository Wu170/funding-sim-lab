"""Tests for multi-exchange Open Interest history backfill.

All HTTP I/O is monkeypatched so nothing hits the network.
"""
from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from funding_sim_lab.ingestion.capabilities import get_capability
from funding_sim_lab.ingestion.connectors.binance import BinanceReferenceConnector
from funding_sim_lab.ingestion.connectors.bybit import BybitReferenceConnector
from funding_sim_lab.ingestion.connectors.okx import OkxReferenceConnector
from funding_sim_lab.ingestion.service import (
    backfill_funding,
    backfill_open_interest,
)
from funding_sim_lab.storage.repository import (
    apply_open_interest_to_snapshots,
    count_raw_open_interest_events,
    fetch_all_snapshots,
    insert_raw_open_interest_events,
)
from funding_sim_lab.storage.schema import init_db


@pytest.fixture()
def db_url() -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


# ---------- capability --------------------------------------------------------


def test_oi_history_capability_flags() -> None:
    for name in ("binance", "okx", "bybit"):
        cap = get_capability(name)
        assert cap.supports_open_interest_history is True, name
    assert get_capability("bitunix").supports_open_interest_history is False


# ---------- connector parsers -------------------------------------------------


def test_binance_fetch_open_interest_history(monkeypatch) -> None:
    rows = [
        {"symbol": "BTCUSDT", "sumOpenInterest": "12345.5", "timestamp": 1_700_000_000_000},
        {"symbol": "BTCUSDT", "sumOpenInterest": "12400.0", "timestamp": 1_700_003_600_000},
    ]

    def fake_get(self, path: str, params=None):
        assert path == "/futures/data/openInterestHist"
        assert params["period"] == "1h"
        return rows

    monkeypatch.setattr(BinanceReferenceConnector, "_http_get", fake_get)
    conn = BinanceReferenceConnector()
    points = conn.fetch_open_interest_history(["BTCUSDT"], limit=10)
    assert len(points) == 2
    assert points[0].exchange == "binance"
    assert points[0].venue_symbol == "BTCUSDT"
    assert points[0].open_interest == 12345.5
    # ts parsed as ISO UTC.
    assert points[0].ts.endswith("+00:00")


def test_bybit_fetch_open_interest_history(monkeypatch) -> None:
    payload = {
        "retCode": 0,
        "result": {
            "list": [
                {"openInterest": "5500.1", "timestamp": "1700000000000"},
                {"openInterest": "5600.2", "timestamp": "1700003600000"},
            ]
        },
    }

    def fake_get(self, path, params=None):
        assert path == "/v5/market/open-interest"
        assert params["intervalTime"] == "1h"
        assert params["category"] == "linear"
        return payload

    monkeypatch.setattr(BybitReferenceConnector, "_http_get", fake_get)
    points = BybitReferenceConnector().fetch_open_interest_history(["BTCUSDT"], limit=5)
    assert [p.open_interest for p in points] == [5500.1, 5600.2]
    assert all(p.venue_symbol == "BTCUSDT" for p in points)


def test_okx_fetch_open_interest_history(monkeypatch) -> None:
    # OKX returns [[ts, oi, vol], ...]; we map every point to the instId.
    payload = {
        "code": "0",
        "data": [
            ["1700003600000", "200000", "100"],
            ["1700000000000", "198500", "95"],
        ],
    }
    # Avoid the instruments cache HTTP call.
    instruments_payload = {
        "code": "0",
        "data": [
            {
                "instType": "SWAP",
                "instId": "BTC-USDT-SWAP",
                "baseCcy": "BTC",
                "quoteCcy": "USDT",
                "settleCcy": "USDT",
                "ctType": "linear",
                "state": "live",
            }
        ],
    }

    def fake_get(self, path, params=None):
        if "instruments" in path:
            return instruments_payload
        assert path == "/api/v5/rubik/stat/contracts/open-interest-volume"
        assert params["ccy"] == "BTC"
        assert params["period"] == "1H"
        return payload

    monkeypatch.setattr(OkxReferenceConnector, "_http_get", fake_get)
    points = OkxReferenceConnector().fetch_open_interest_history(
        ["BTCUSDT"], limit=10
    )
    assert len(points) == 2
    assert all(p.venue_symbol == "BTC-USDT-SWAP" for p in points)
    assert points[0].open_interest == 200000


# ---------- raw table dedup ---------------------------------------------------


def test_raw_oi_dedup(db_url: str) -> None:
    from funding_sim_lab.ingestion.types import RawOpenInterestPoint

    pts = [
        RawOpenInterestPoint(
            exchange="binance",
            venue_symbol="BTCUSDT",
            ts="2024-01-01T00:00:00+00:00",
            open_interest=10.0,
        ),
        RawOpenInterestPoint(
            exchange="binance",
            venue_symbol="BTCUSDT",
            ts="2024-01-01T00:00:00+00:00",
            open_interest=10.0,
        ),
        RawOpenInterestPoint(
            exchange="binance",
            venue_symbol="BTCUSDT",
            ts="2024-01-01T01:00:00+00:00",
            open_interest=11.0,
        ),
    ]
    insert_raw_open_interest_events(db_url, pts)
    assert count_raw_open_interest_events(db_url) == 2
    # Second call is a full no-op.
    insert_raw_open_interest_events(db_url, pts)
    assert count_raw_open_interest_events(db_url) == 2


# ---------- apply_open_interest_to_snapshots ---------------------------------


def _funding_event(exchange, sym, ts, rate):
    from funding_sim_lab.ingestion.types import RawFundingEvent

    return RawFundingEvent(
        exchange=exchange,
        venue_symbol=sym,
        ts=ts,
        funding_rate=rate,
        mark_price=None,
        index_price=None,
    )


class _FakeBinance(BinanceReferenceConnector):
    """In-process binance stub returning deterministic funding history."""

    is_stub = False

    def __init__(self, events):
        super().__init__()
        self._events = events

    def fetch_instruments(self):
        from funding_sim_lab.ingestion.types import InstrumentInfo

        return [
            InstrumentInfo(
                exchange="binance",
                venue_symbol="BTCUSDT",
                canonical_symbol="BTCUSDT",
                base_asset="BTC",
                quote_asset="USDT",
                settle_asset="USDT",
            )
        ]

    def fetch_funding_history(self, symbols, limit=100, end_time=None):
        return list(self._events)


def test_backfill_open_interest_updates_snapshots(db_url: str) -> None:
    # Seed two funding-history snapshots with open_interest=NULL.
    events = [
        _funding_event("binance", "BTCUSDT", "2024-01-01T00:00:00+00:00", 0.0001),
        _funding_event("binance", "BTCUSDT", "2024-01-01T08:00:00+00:00", 0.0002),
    ]
    res = backfill_funding(
        db_url=db_url,
        exchange="binance",
        symbols=["BTCUSDT"],
        limit=10,
        connector=_FakeBinance(events),
    )
    assert res["status"] == "ok"

    snaps = fetch_all_snapshots(db_url)
    assert len(snaps) == 2
    # Both OI should be NULL before the OI backfill.
    assert all(s["open_interest"] is None for s in snaps)

    # Build an OI history stub connector.
    class _FakeBinanceWithOI(_FakeBinance):
        def fetch_open_interest_history(self, symbols, limit=100, end_time=None):
            from funding_sim_lab.ingestion.types import RawOpenInterestPoint

            return [
                # Slightly off-exact ts (30min drift) to exercise tolerance.
                RawOpenInterestPoint(
                    exchange="binance", venue_symbol="BTCUSDT",
                    ts="2023-12-31T23:30:00+00:00", open_interest=1000.0,
                ),
                RawOpenInterestPoint(
                    exchange="binance", venue_symbol="BTCUSDT",
                    ts="2024-01-01T07:30:00+00:00", open_interest=1100.0,
                ),
                # Extra point far away — should remain unmatched.
                RawOpenInterestPoint(
                    exchange="binance", venue_symbol="BTCUSDT",
                    ts="2024-02-01T00:00:00+00:00", open_interest=1500.0,
                ),
            ]

    summary = backfill_open_interest(
        db_url=db_url,
        exchange="binance",
        symbols=["BTCUSDT"],
        limit=10,
        alignment_tolerance_seconds=3600,
        connector=_FakeBinanceWithOI(events),
    )
    assert summary["status"] == "ok"
    assert summary["fetched_points"] == 3
    assert summary["matched_snapshots"] == 2
    assert summary["updated_snapshots"] == 2
    assert summary["unmatched_points"] == 1

    snaps = fetch_all_snapshots(db_url)
    ois = sorted(s["open_interest"] for s in snaps)
    assert ois == [1000.0, 1100.0]
    # open_interest should be dropped from placeholders, completeness > before.
    for s in snaps:
        assert "open_interest" not in (s["placeholder_fields_json"] or "")


def test_backfill_open_interest_unsupported_returns_clean_status(db_url: str) -> None:
    # bitunix has supports_open_interest_history=False.
    res = backfill_open_interest(
        db_url=db_url,
        exchange="bitunix",
        symbols=["BTCUSDT"],
        limit=10,
    )
    assert res["status"] == "unsupported"
    assert res["inserted_raw"] == 0
    assert res["updated_snapshots"] == 0


def test_apply_open_interest_does_not_overwrite_existing(db_url: str) -> None:
    # Pre-existing snapshot with open_interest != NULL must remain unchanged.
    from funding_sim_lab.data.snapshot import MarketSnapshot
    from funding_sim_lab.storage.repository import insert_market_snapshots

    insert_market_snapshots(
        db_url,
        [
            MarketSnapshot(
                ts="2024-01-01T00:00:00+00:00",
                exchange="binance",
                symbol="BTCUSDT",
                canonical_symbol="BTCUSDT",
                venue_symbol="BTCUSDT",
                funding_rate=0.0001,
                mark_price=60000.0,
                index_price=60000.0,
                premium=0.0,
                next_funding_time="2024-01-01T08:00:00+00:00",
                open_interest=999.0,
                source_type="real_api",
                placeholder_fields_json="[]",
            )
        ],
    )
    summary = apply_open_interest_to_snapshots(
        db_url=db_url,
        exchange="binance",
        venue_symbol="BTCUSDT",
        points=[("2024-01-01T00:00:00+00:00", 111.0)],
        alignment_tolerance_seconds=60,
    )
    assert summary["matched_snapshots"] == 1
    # updated == 0 because existing OI was non-NULL.
    assert summary["updated_snapshots"] == 0
    snap = fetch_all_snapshots(db_url)[0]
    assert snap["open_interest"] == 999.0
