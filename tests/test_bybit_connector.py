"""Tests for the Bybit v5 reference connector (no network — HTTP monkeypatched)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.ingestion import backfill_funding
from funding_sim_lab.ingestion.capabilities import get_capability
from funding_sim_lab.ingestion.connectors.binance import BinanceReferenceConnector
from funding_sim_lab.ingestion.connectors.bybit import BybitReferenceConnector
from funding_sim_lab.ingestion.connectors.okx import OkxReferenceConnector
from funding_sim_lab.storage.repository import (
    count_market_snapshots,
    fetch_market_snapshots,
)
from funding_sim_lab.storage.schema import init_db
from funding_sim_lab.training.builder import build_training_samples


# ---------- fixtures ----------


@pytest.fixture
def empty_db_url() -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    Path(tmp.name).unlink(missing_ok=True)
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


# ---------- canned responses ----------

_BYBIT_INSTRUMENTS = {
    "retCode": 0,
    "retMsg": "OK",
    "result": {
        "list": [
            {
                "symbol": "BTCUSDT",
                "contractType": "LinearPerpetual",
                "status": "Trading",
                "baseCoin": "BTC",
                "quoteCoin": "USDT",
                "settleCoin": "USDT",
            },
            {
                "symbol": "ETHUSDT",
                "contractType": "LinearPerpetual",
                "status": "Trading",
                "baseCoin": "ETH",
                "quoteCoin": "USDT",
                "settleCoin": "USDT",
            },
            {
                # Inverse — must be filtered out.
                "symbol": "BTCUSD",
                "contractType": "InversePerpetual",
                "status": "Trading",
                "baseCoin": "BTC",
                "quoteCoin": "USD",
                "settleCoin": "BTC",
            },
        ]
    },
}

_BYBIT_FUNDING_BTC = {
    "retCode": 0,
    "retMsg": "OK",
    "result": {
        "list": [
            {"symbol": "BTCUSDT", "fundingRate": "0.00005",
             "fundingRateTimestamp": "1750003200000"},  # 2025-06-15 16:00 UTC
            {"symbol": "BTCUSDT", "fundingRate": "0.00007",
             "fundingRateTimestamp": "1750032000000"},  # 2025-06-16 00:00 UTC
        ]
    },
}
_BYBIT_FUNDING_ETH = {
    "retCode": 0,
    "retMsg": "OK",
    "result": {
        "list": [
            {"symbol": "ETHUSDT", "fundingRate": "0.00002",
             "fundingRateTimestamp": "1750003200000"},
            {"symbol": "ETHUSDT", "fundingRate": "0.00003",
             "fundingRateTimestamp": "1750032000000"},
        ]
    },
}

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
                "bid1Price": "3405.0",
                "ask1Price": "3405.5",
                "nextFundingTime": "1750060800000",
            },
        ]
    },
}


def _bybit_http_stub(self, path, params=None):
    if path.endswith("/instruments-info"):
        return _BYBIT_INSTRUMENTS
    if path.endswith("/funding/history"):
        sym = (params or {}).get("symbol")
        if sym == "BTCUSDT":
            return _BYBIT_FUNDING_BTC
        if sym == "ETHUSDT":
            return _BYBIT_FUNDING_ETH
        return {"retCode": 0, "retMsg": "OK", "result": {"list": []}}
    if path.endswith("/tickers"):
        return _BYBIT_TICKERS
    return {"retCode": 0, "retMsg": "OK", "result": {"list": []}}


# ---------- unit-level ----------


def test_bybit_capability_is_reference() -> None:
    cap = get_capability("bybit")
    assert cap.status == "reference"
    assert cap.supports_funding_history is True
    assert cap.supports_instruments is True
    assert cap.supports_open_interest is True
    assert cap.requires_auth is False


def test_bybit_symbol_is_already_canonical() -> None:
    c = BybitReferenceConnector()
    assert c.normalize_symbol("btcusdt") == "BTCUSDT"
    assert c.normalize_symbol("ETHUSDT") == "ETHUSDT"


def test_bybit_fetch_instruments_filters_inverse(monkeypatch) -> None:
    monkeypatch.setattr(
        BybitReferenceConnector, "_http_get", _bybit_http_stub, raising=True
    )
    c = BybitReferenceConnector()
    instruments = c.fetch_instruments()
    canonicals = {i.canonical_symbol for i in instruments}
    assert canonicals == {"BTCUSDT", "ETHUSDT"}
    assert all(i.contract_type == "perpetual" for i in instruments)
    assert all(i.venue_symbol == i.canonical_symbol for i in instruments)


def test_bybit_funding_history_enriches_only_latest(monkeypatch) -> None:
    monkeypatch.setattr(
        BybitReferenceConnector, "_http_get", _bybit_http_stub, raising=True
    )
    c = BybitReferenceConnector()
    events = c.fetch_funding_history(["BTCUSDT", "ETHUSDT"], limit=10)
    assert len(events) == 4

    # Exactly one event per symbol (the latest) should carry ticker enrichment.
    enriched = [ev for ev in events if ev.mark_price is not None]
    assert len(enriched) == 2
    by_sym = {ev.venue_symbol: ev for ev in enriched}

    btc = by_sym["BTCUSDT"]
    assert btc.ts > [e.ts for e in events if e.venue_symbol == "BTCUSDT" and e is not btc][0]
    assert btc.mark_price == pytest.approx(65200.5)
    assert btc.index_price == pytest.approx(65210.0)
    assert btc.open_interest == pytest.approx(12345.67)
    assert btc.volume_24h == pytest.approx(8800000000.0)
    # Spread bps = (65201-65199)/((65201+65199)/2) * 1e4 ≈ 0.3067
    assert 0.29 < btc.bid_ask_spread_bps < 0.32
    assert btc.next_funding_time is not None


# ---------- end-to-end ----------


def test_bybit_backfill_end_to_end(empty_db_url: str, monkeypatch) -> None:
    monkeypatch.setattr(
        BybitReferenceConnector, "_http_get", _bybit_http_stub, raising=True
    )
    result = backfill_funding(
        db_url=empty_db_url, exchange="bybit", symbols=["BTCUSDT", "ETHUSDT"], limit=10
    )
    assert result["status"] == "ok"
    assert result["source_type"] == "real_api"
    assert result["inserted_snapshots"] == 4
    assert count_market_snapshots(empty_db_url) == 4

    rows = fetch_market_snapshots(empty_db_url, limit=10)
    # Exactly 2 rows (latest per symbol) should have 0 placeholders for
    # ticker fields — the others keep placeholders.
    enriched_rows = [
        r for r in rows
        if r["mark_price"] and r["mark_price"] > 0 and r["open_interest"] is not None
    ]
    assert len(enriched_rows) == 2
    for r in enriched_rows:
        placeholders = json.loads(r["placeholder_fields_json"])
        assert "mark_price" not in placeholders
        assert "index_price" not in placeholders
        assert "open_interest" not in placeholders
        assert "volume_24h" not in placeholders
        assert "bid_ask_spread_bps" not in placeholders
        assert r["field_completeness_score"] == pytest.approx(1.0)
        assert r["volume_24h"] > 0

    older_rows = [r for r in rows if r["open_interest"] is None]
    assert len(older_rows) == 2
    for r in older_rows:
        placeholders = json.loads(r["placeholder_fields_json"])
        for field in ("mark_price", "index_price", "open_interest",
                      "volume_24h", "bid_ask_spread_bps"):
            assert field in placeholders


# ---------- multi-exchange training ----------


_BINANCE_INFO = {
    "symbols": [
        {"symbol": "BTCUSDT", "baseAsset": "BTC", "quoteAsset": "USDT",
         "contractType": "PERPETUAL", "status": "TRADING"},
        {"symbol": "ETHUSDT", "baseAsset": "ETH", "quoteAsset": "USDT",
         "contractType": "PERPETUAL", "status": "TRADING"},
    ]
}
_BINANCE_FUNDING_BTC = [
    {"symbol": "BTCUSDT", "fundingTime": 1_750_003_200_000,
     "fundingRate": "0.00005", "markPrice": "65000.0"},
    {"symbol": "BTCUSDT", "fundingTime": 1_750_032_000_000,
     "fundingRate": "0.00006", "markPrice": "65100.0"},
]
_BINANCE_FUNDING_ETH = [
    {"symbol": "ETHUSDT", "fundingTime": 1_750_003_200_000,
     "fundingRate": "0.00002", "markPrice": "3400.0"},
    {"symbol": "ETHUSDT", "fundingTime": 1_750_032_000_000,
     "fundingRate": "0.000025", "markPrice": "3410.0"},
]


def _binance_http_stub(self, path, params=None):
    if path.endswith("exchangeInfo"):
        return _BINANCE_INFO
    if path.endswith("fundingRate"):
        sym = (params or {}).get("symbol")
        if sym == "BTCUSDT":
            return _BINANCE_FUNDING_BTC
        if sym == "ETHUSDT":
            return _BINANCE_FUNDING_ETH
    return []


_OKX_INSTRUMENTS = {
    "code": "0", "msg": "",
    "data": [
        {"instType": "SWAP", "instId": "BTC-USDT-SWAP", "ctType": "linear",
         "ctValCcy": "BTC", "settleCcy": "USDT", "quoteCcy": "USDT", "state": "live"},
        {"instType": "SWAP", "instId": "ETH-USDT-SWAP", "ctType": "linear",
         "ctValCcy": "ETH", "settleCcy": "USDT", "quoteCcy": "USDT", "state": "live"},
    ],
}
_OKX_FUNDING = {
    "BTC-USDT-SWAP": {
        "code": "0", "msg": "",
        "data": [
            {"instId": "BTC-USDT-SWAP", "fundingRate": "0.00009",
             "realizedRate": "0.00008", "fundingTime": "1750003200000"},
            {"instId": "BTC-USDT-SWAP", "fundingRate": "0.00011",
             "realizedRate": "0.00010", "fundingTime": "1750032000000"},
        ],
    },
    "ETH-USDT-SWAP": {
        "code": "0", "msg": "",
        "data": [
            {"instId": "ETH-USDT-SWAP", "fundingRate": "0.00004",
             "realizedRate": "0.00003", "fundingTime": "1750003200000"},
            {"instId": "ETH-USDT-SWAP", "fundingRate": "0.00005",
             "realizedRate": "0.000045", "fundingTime": "1750032000000"},
        ],
    },
}


def _okx_http_stub(self, path, params=None):
    if path.endswith("/instruments"):
        return _OKX_INSTRUMENTS
    if path.endswith("/funding-rate-history"):
        return _OKX_FUNDING.get((params or {}).get("instId", ""),
                                 {"code": "0", "msg": "", "data": []})
    return {"code": "0", "msg": "", "data": []}


def test_three_exchange_training_pairs(empty_db_url: str, monkeypatch) -> None:
    monkeypatch.setattr(
        BinanceReferenceConnector, "_http_get", _binance_http_stub, raising=True
    )
    monkeypatch.setattr(
        OkxReferenceConnector, "_http_get", _okx_http_stub, raising=True
    )
    monkeypatch.setattr(
        BybitReferenceConnector, "_http_get", _bybit_http_stub, raising=True
    )
    for ex in ("binance", "okx", "bybit"):
        r = backfill_funding(
            empty_db_url, exchange=ex, symbols=["BTCUSDT", "ETHUSDT"], limit=10
        )
        assert r["status"] == "ok"

    build_training_samples(
        empty_db_url, lookahead_cycles=4, alignment_tolerance_seconds=3600
    )

    from sqlalchemy import create_engine, text

    pair_counts: dict[frozenset[str], int] = {}
    eng = create_engine(empty_db_url)
    with eng.connect() as conn:
        rows = conn.execute(
            text("SELECT long_exchange, short_exchange, COUNT(*) "
                 "FROM training_samples GROUP BY long_exchange, short_exchange")
        ).fetchall()
    for l, s, n in rows:
        pair_counts[frozenset((l, s))] = pair_counts.get(frozenset((l, s)), 0) + n

    assert pair_counts.get(frozenset(("binance", "okx")), 0) > 0
    assert pair_counts.get(frozenset(("binance", "bybit")), 0) > 0
    assert pair_counts.get(frozenset(("okx", "bybit")), 0) > 0


# ---------- CLI ----------


def test_cli_backfill_bybit(empty_db_url: str, monkeypatch) -> None:
    from funding_sim_lab import cli as cli_mod

    monkeypatch.setattr(
        BybitReferenceConnector, "_http_get", _bybit_http_stub, raising=True
    )

    class _Fake:
        class app:
            db_url = empty_db_url

    monkeypatch.setattr(cli_mod, "load_settings", lambda: _Fake())
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "backfill-funding",
            "--exchange", "bybit",
            "--symbols", "BTCUSDT", "ETHUSDT",
            "--limit", "10",
        ],
    )
    assert result.exit_code == 0, result.output
    assert '"source_type": "real_api"' in result.output
    assert '"status": "ok"' in result.output
