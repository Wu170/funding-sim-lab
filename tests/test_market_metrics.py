"""Tests for fetch_market_metrics + backfill_market_metrics (no network)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from funding_sim_lab.ingestion import backfill_market_metrics
from funding_sim_lab.ingestion.capabilities import get_capability
from funding_sim_lab.ingestion.connectors.binance import BinanceReferenceConnector
from funding_sim_lab.ingestion.connectors.bitunix import BitunixReferenceConnector
from funding_sim_lab.ingestion.connectors.bybit import BybitReferenceConnector
from funding_sim_lab.ingestion.connectors.okx import OkxReferenceConnector
from funding_sim_lab.storage.repository import (
    count_market_snapshots,
    fetch_market_snapshots,
)
from funding_sim_lab.storage.schema import init_db


@pytest.fixture
def empty_db_url():
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    Path(tmp.name).unlink(missing_ok=True)
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


# ---------- capability matrix ------------------------------------------------


def test_capabilities_advertise_new_flags() -> None:
    # Bybit is the gold standard: full ticker snapshot + OI current + OI history + spread.
    bybit = get_capability("bybit")
    assert bybit.supports_open_interest_current is True
    assert bybit.supports_open_interest_history is True
    assert bybit.supports_ticker_snapshot is True
    assert bybit.supports_spread_snapshot is True
    assert bybit.supports_volume_snapshot is True

    # Bitunix honestly has no OI / spread / index endpoints -> False.
    bitunix = get_capability("bitunix")
    assert bitunix.supports_open_interest_current is False
    assert bitunix.supports_open_interest_history is False
    assert bitunix.supports_spread_snapshot is False
    assert bitunix.supports_volume_snapshot is True

    # Binance / OKX: OI current AND OI history now wired.
    for name in ("binance", "okx"):
        cap = get_capability(name)
        assert cap.supports_open_interest_current is True
        assert cap.supports_open_interest_history is True
        assert cap.supports_ticker_snapshot is True


# ---------- Bybit: one /v5/market/tickers call populates everything ----------


_BYBIT_TICKERS = {
    "retCode": 0,
    "retMsg": "OK",
    "result": {
        "list": [
            {
                "symbol": "BTCUSDT",
                "markPrice": "65200.5",
                "indexPrice": "65210.0",
                "openInterest": "12345.67",
                "turnover24h": "8800000000",
                "fundingRate": "0.0001",
                "bid1Price": "65199.0",
                "ask1Price": "65201.0",
                "nextFundingTime": "1750060800000",
            },
            {
                "symbol": "ETHUSDT",
                "markPrice": "3405.25",
                "indexPrice": "3404.80",
                "openInterest": "55000.0",
                "turnover24h": "2200000000",
                "fundingRate": "0.00008",
                "bid1Price": "3405.0",
                "ask1Price": "3405.5",
                "nextFundingTime": "1750060800000",
            },
        ]
    },
}

_BYBIT_INSTRUMENTS = {
    "retCode": 0,
    "retMsg": "OK",
    "result": {
        "list": [
            {"symbol": "BTCUSDT", "contractType": "LinearPerpetual",
             "status": "Trading", "baseCoin": "BTC", "quoteCoin": "USDT",
             "settleCoin": "USDT"},
            {"symbol": "ETHUSDT", "contractType": "LinearPerpetual",
             "status": "Trading", "baseCoin": "ETH", "quoteCoin": "USDT",
             "settleCoin": "USDT"},
        ]
    },
}


def _bybit_http_stub(self, path, params=None):
    if path.endswith("/instruments-info"):
        return _BYBIT_INSTRUMENTS
    if path.endswith("/tickers"):
        return _BYBIT_TICKERS
    return {"retCode": 0, "retMsg": "OK", "result": {"list": []}}


def test_bybit_fetch_market_metrics_populates_all_fields(monkeypatch) -> None:
    monkeypatch.setattr(
        BybitReferenceConnector, "_http_get", _bybit_http_stub, raising=True
    )
    c = BybitReferenceConnector()
    events = c.fetch_market_metrics(["BTCUSDT", "ETHUSDT"])
    assert len(events) == 2
    by_sym = {ev.venue_symbol: ev for ev in events}
    btc = by_sym["BTCUSDT"]
    assert btc.mark_price == pytest.approx(65200.5)
    assert btc.index_price == pytest.approx(65210.0)
    assert btc.open_interest == pytest.approx(12345.67)
    assert btc.volume_24h == pytest.approx(8800000000.0)
    assert btc.funding_rate == pytest.approx(0.0001)
    # bid/ask spread = (65201 - 65199) / 65200 * 1e4 ≈ 0.3067 bps
    assert btc.bid_ask_spread_bps is not None
    assert 0.29 < btc.bid_ask_spread_bps < 0.32
    assert btc.next_funding_time is not None


def test_bybit_backfill_market_metrics_end_to_end(
    empty_db_url: str, monkeypatch
) -> None:
    monkeypatch.setattr(
        BybitReferenceConnector, "_http_get", _bybit_http_stub, raising=True
    )
    result = backfill_market_metrics(
        db_url=empty_db_url,
        exchange="bybit",
        symbols=["BTCUSDT", "ETHUSDT"],
        limit=5,
    )
    assert result["status"] == "ok"
    assert result["inserted_count"] == 2
    # All 5 fields should be reported complete for every snapshot.
    comp = result["completeness"]
    for field in (
        "mark_price", "index_price", "open_interest",
        "volume_24h", "bid_ask_spread_bps",
    ):
        assert comp[field] == 2, f"{field} completeness should be 2/2"
    assert result["capability"]["supports_open_interest_current"] is True
    assert count_market_snapshots(empty_db_url) == 2

    rows = fetch_market_snapshots(empty_db_url, limit=10)
    for r in rows:
        placeholders = set(json.loads(r["placeholder_fields_json"]))
        assert "open_interest" not in placeholders
        assert "mark_price" not in placeholders
        assert "volume_24h" not in placeholders
        assert "bid_ask_spread_bps" not in placeholders
        assert r["field_completeness_score"] == pytest.approx(1.0)
        assert r["open_interest"] is not None and r["open_interest"] > 0


# ---------- Binance: 4 endpoint combo ----------------------------------------


_BINANCE_PREMIUM = [
    {"symbol": "BTCUSDT", "markPrice": "65000.0", "indexPrice": "64990.0",
     "lastFundingRate": "0.00009", "nextFundingTime": "1750060800000"},
    {"symbol": "ETHUSDT", "markPrice": "3400.0", "indexPrice": "3401.0",
     "lastFundingRate": "0.00005", "nextFundingTime": "1750060800000"},
]
_BINANCE_24H = [
    {"symbol": "BTCUSDT", "quoteVolume": "1234567890"},
    {"symbol": "ETHUSDT", "quoteVolume": "345678901"},
]
_BINANCE_BOOK = [
    {"symbol": "BTCUSDT", "bidPrice": "64999.5", "askPrice": "65000.5"},
    {"symbol": "ETHUSDT", "bidPrice": "3399.9", "askPrice": "3400.1"},
]
_BINANCE_OI = {"BTCUSDT": {"openInterest": "77777.7", "symbol": "BTCUSDT"},
               "ETHUSDT": {"openInterest": "222222.2", "symbol": "ETHUSDT"}}


def _binance_http_stub(self, path, params=None):
    if path == "/fapi/v1/premiumIndex":
        return _BINANCE_PREMIUM
    if path == "/fapi/v1/ticker/24hr":
        return _BINANCE_24H
    if path == "/fapi/v1/ticker/bookTicker":
        return _BINANCE_BOOK
    if path == "/fapi/v1/openInterest":
        return _BINANCE_OI.get((params or {}).get("symbol"), {})
    if path == "/fapi/v1/exchangeInfo":
        return {"symbols": [
            {"symbol": "BTCUSDT", "baseAsset": "BTC", "quoteAsset": "USDT",
             "contractType": "PERPETUAL", "status": "TRADING"},
            {"symbol": "ETHUSDT", "baseAsset": "ETH", "quoteAsset": "USDT",
             "contractType": "PERPETUAL", "status": "TRADING"},
        ]}
    return []


def test_binance_fetch_market_metrics_combines_endpoints(monkeypatch) -> None:
    monkeypatch.setattr(
        BinanceReferenceConnector, "_http_get", _binance_http_stub, raising=True
    )
    c = BinanceReferenceConnector()
    events = c.fetch_market_metrics(["BTCUSDT", "ETHUSDT"])
    assert len(events) == 2
    btc = {ev.venue_symbol: ev for ev in events}["BTCUSDT"]
    assert btc.mark_price == pytest.approx(65000.0)
    assert btc.index_price == pytest.approx(64990.0)
    assert btc.funding_rate == pytest.approx(0.00009)
    assert btc.open_interest == pytest.approx(77777.7)
    assert btc.volume_24h == pytest.approx(1234567890.0)
    assert btc.bid_ask_spread_bps is not None and btc.bid_ask_spread_bps > 0


def test_binance_backfill_market_metrics_end_to_end(
    empty_db_url, monkeypatch
) -> None:
    monkeypatch.setattr(
        BinanceReferenceConnector, "_http_get", _binance_http_stub, raising=True
    )
    result = backfill_market_metrics(
        db_url=empty_db_url,
        exchange="binance",
        symbols=["BTCUSDT", "ETHUSDT"],
    )
    assert result["status"] == "ok"
    assert result["inserted_count"] == 2
    # All core fields should be marked complete.
    comp = result["completeness"]
    assert comp["open_interest"] == 2
    assert comp["mark_price"] == 2
    assert comp["bid_ask_spread_bps"] == 2


# ---------- OKX: 4-endpoint combo --------------------------------------------


def _okx_http_stub(self, path, params=None):
    inst = (params or {}).get("instId", "")
    if path == "/api/v5/public/instruments":
        return {"code": "0", "data": [
            {"instType": "SWAP", "instId": "BTC-USDT-SWAP", "ctType": "linear",
             "settleCcy": "USDT", "quoteCcy": "USDT", "ctValCcy": "BTC",
             "state": "live"},
            {"instType": "SWAP", "instId": "ETH-USDT-SWAP", "ctType": "linear",
             "settleCcy": "USDT", "quoteCcy": "USDT", "ctValCcy": "ETH",
             "state": "live"},
        ]}
    if path == "/api/v5/public/mark-price":
        return {"code": "0", "data": [
            {"instId": inst, "markPx": "65100.0", "idxPx": "65090.0"},
        ]}
    if path == "/api/v5/public/funding-rate":
        return {"code": "0", "data": [
            {"instId": inst, "fundingRate": "0.00007",
             "nextFundingTime": "1750060800000"},
        ]}
    if path == "/api/v5/public/open-interest":
        return {"code": "0", "data": [
            {"instId": inst, "oiCcy": "4321.1", "oi": "432100"},
        ]}
    if path == "/api/v5/market/ticker":
        return {"code": "0", "data": [
            {"instId": inst, "volCcy24h": "777777",
             "bidPx": "65099.5", "askPx": "65100.5"},
        ]}
    return {"code": "0", "data": []}


def test_okx_fetch_market_metrics(monkeypatch) -> None:
    monkeypatch.setattr(
        OkxReferenceConnector, "_http_get", _okx_http_stub, raising=True
    )
    c = OkxReferenceConnector()
    events = c.fetch_market_metrics(["BTCUSDT", "ETHUSDT"])
    assert len(events) == 2
    btc = {ev.venue_symbol: ev for ev in events}["BTC-USDT-SWAP"]
    assert btc.mark_price == pytest.approx(65100.0)
    assert btc.index_price == pytest.approx(65090.0)
    assert btc.open_interest == pytest.approx(4321.1)
    assert btc.volume_24h == pytest.approx(777777.0)
    assert btc.bid_ask_spread_bps is not None and btc.bid_ask_spread_bps > 0


# ---------- Bitunix: partial — OI / index / spread stay placeholders --------


def _bitunix_http_stub(self, path, params=None):
    if path.endswith("/tickers"):
        return {"code": 0, "msg": "Success", "data": [
            {"symbol": "BTCUSDT", "markPrice": "65050.0",
             "quoteVol": "5555555"},
            {"symbol": "ETHUSDT", "markPrice": "3402.0",
             "quoteVol": "1111111"},
        ]}
    if path.endswith("/funding_rate"):
        sym = (params or {}).get("symbol")
        return {"code": 0, "msg": "Success", "data": {
            "symbol": sym, "fundingRate": "0.00006",
            "fundingInterval": 4, "nextFundingTime": "1750060800000",
        }}
    if path.endswith("/trading_pairs"):
        return {"code": 0, "data": [
            {"symbol": "BTCUSDT", "base": "BTC", "quote": "USDT",
             "symbolStatus": "OPEN"},
            {"symbol": "ETHUSDT", "base": "ETH", "quote": "USDT",
             "symbolStatus": "OPEN"},
        ]}
    return {"code": 0, "data": []}


def test_bitunix_fetch_market_metrics_is_honest_partial(monkeypatch) -> None:
    monkeypatch.setattr(
        BitunixReferenceConnector, "_http_get", _bitunix_http_stub, raising=True
    )
    c = BitunixReferenceConnector()
    events = c.fetch_market_metrics(["BTCUSDT", "ETHUSDT"])
    assert len(events) == 2
    btc = {ev.venue_symbol: ev for ev in events}["BTCUSDT"]
    assert btc.mark_price == pytest.approx(65050.0)
    assert btc.volume_24h == pytest.approx(5555555.0)
    assert btc.funding_rate == pytest.approx(0.00006)
    assert btc.funding_interval_hours == 4
    # Honest placeholders:
    assert btc.open_interest is None
    assert btc.index_price is None
    assert btc.bid_ask_spread_bps is None


def test_bitunix_backfill_market_metrics_marks_placeholders(
    empty_db_url, monkeypatch
) -> None:
    monkeypatch.setattr(
        BitunixReferenceConnector, "_http_get", _bitunix_http_stub, raising=True
    )
    result = backfill_market_metrics(
        db_url=empty_db_url, exchange="bitunix", symbols=["BTCUSDT", "ETHUSDT"]
    )
    assert result["status"] == "ok"
    assert result["inserted_count"] == 2
    comp = result["completeness"]
    assert comp["mark_price"] == 2
    assert comp["volume_24h"] == 2
    assert comp["open_interest"] == 0  # honest
    assert comp["bid_ask_spread_bps"] == 0
