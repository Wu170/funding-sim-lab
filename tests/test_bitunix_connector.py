"""Tests for the Bitunix reference connector (no network — HTTP monkeypatched)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.ingestion import backfill_funding, list_connectors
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
from funding_sim_lab.training.builder import build_training_samples


@pytest.fixture
def empty_db_url() -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    Path(tmp.name).unlink(missing_ok=True)
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


# ---------- canned Bitunix responses ----------

_BITUNIX_PAIRS = {
    "code": 0, "msg": "Success",
    "data": [
        {"symbol": "BTCUSDT", "base": "BTC", "quote": "USDT", "symbolStatus": "OPEN"},
        {"symbol": "ETHUSDT", "base": "ETH", "quote": "USDT", "symbolStatus": "OPEN"},
        # Stopped pair — still a perp but we keep it with is_active=False since
        # status != OPEN. Instrument filter keeps the row; status flag differs.
        {"symbol": "OLDUSDT", "base": "OLD", "quote": "USDT", "symbolStatus": "STOP"},
        # Non-USDT-quoted entry — filtered out.
        {"symbol": "BTCBTC", "base": "BTC", "quote": "BTC", "symbolStatus": "OPEN"},
    ],
}

_BITUNIX_FUNDING_BTC = {
    "code": 0, "msg": "Success",
    "data": [
        {"fundingRate": "0.00005", "fundingTime": "1750003200000",
         "markPrice": "65010.0"},
        {"fundingRate": "0.00007", "fundingTime": "1750032000000",
         "markPrice": "65080.0"},
    ],
}
_BITUNIX_FUNDING_ETH = {
    "code": 0, "msg": "Success",
    "data": [
        {"fundingRate": "0.00002", "fundingTime": "1750003200000",
         "markPrice": "3410.0"},
        {"fundingRate": "0.00003", "fundingTime": "1750032000000",
         "markPrice": "3415.0"},
    ],
}

_BITUNIX_TICKERS = {
    "code": 0, "msg": "Success",
    "data": [
        {"symbol": "BTCUSDT", "markPrice": "65100.0", "lastPrice": "65099.0",
         "quoteVol": "9500000000", "baseVol": "145000"},
        {"symbol": "ETHUSDT", "markPrice": "3420.0", "lastPrice": "3419.5",
         "quoteVol": "2500000000", "baseVol": "730000"},
    ],
}

# Current funding endpoint — note `fundingInterval` per symbol (variable).
_BITUNIX_CURRENT = {
    "BTCUSDT": {
        "code": 0, "msg": "Success",
        "data": [{"symbol": "BTCUSDT", "markPrice": "65100", "fundingRate": "0.00008",
                  "fundingInterval": 8, "nextFundingTime": "1750060800000"}],
    },
    "ETHUSDT": {
        "code": 0, "msg": "Success",
        "data": [{"symbol": "ETHUSDT", "markPrice": "3420", "fundingRate": "0.00004",
                  "fundingInterval": 4, "nextFundingTime": "1750060800000"}],
    },
}


def _bitunix_http_stub(self, path, params=None):
    if path.endswith("/trading_pairs"):
        return _BITUNIX_PAIRS
    if path.endswith("/get_funding_rate_history"):
        sym = (params or {}).get("symbol")
        if sym == "BTCUSDT":
            return _BITUNIX_FUNDING_BTC
        if sym == "ETHUSDT":
            return _BITUNIX_FUNDING_ETH
        return {"code": 0, "msg": "Success", "data": []}
    if path.endswith("/tickers"):
        return _BITUNIX_TICKERS
    if path.endswith("/funding_rate"):
        return _BITUNIX_CURRENT.get(
            (params or {}).get("symbol"), {"code": 0, "msg": "Success", "data": []}
        )
    return {"code": 0, "msg": "Success", "data": []}


# ---------- unit-level ----------


def test_bitunix_registered_and_capability_is_reference() -> None:
    assert "bitunix" in {r["exchange"] for r in list_connectors()}
    cap = get_capability("bitunix")
    assert cap.status == "reference"
    assert cap.supports_funding_history is True
    assert cap.supports_mark_price_history is True
    assert cap.supports_instruments is True
    assert cap.funding_interval_mode == "variable"
    assert cap.requires_auth is False


def test_bitunix_symbol_is_canonical() -> None:
    c = BitunixReferenceConnector()
    assert c.normalize_symbol("btcusdt") == "BTCUSDT"


def test_bitunix_fetch_instruments(monkeypatch) -> None:
    monkeypatch.setattr(
        BitunixReferenceConnector, "_http_get", _bitunix_http_stub, raising=True
    )
    c = BitunixReferenceConnector()
    instruments = c.fetch_instruments()
    canonicals = {i.canonical_symbol for i in instruments}
    # Non-USDT quoted pair dropped; stopped pair kept but inactive.
    assert canonicals == {"BTCUSDT", "ETHUSDT", "OLDUSDT"}
    assert all(i.venue_symbol == i.canonical_symbol for i in instruments)
    assert all(i.contract_type == "perpetual" for i in instruments)
    old = next(i for i in instruments if i.canonical_symbol == "OLDUSDT")
    assert old.is_active is False


def test_bitunix_funding_history_has_mark_on_every_row(monkeypatch) -> None:
    monkeypatch.setattr(
        BitunixReferenceConnector, "_http_get", _bitunix_http_stub, raising=True
    )
    c = BitunixReferenceConnector()
    events = c.fetch_funding_history(["BTCUSDT", "ETHUSDT"], limit=10)
    assert len(events) == 4
    # EVERY row has a real mark_price — that is Bitunix's key quality edge.
    assert all(ev.mark_price is not None and ev.mark_price > 0 for ev in events)
    # Per-symbol funding interval learned from current-funding endpoint:
    eth_events = [ev for ev in events if ev.venue_symbol == "ETHUSDT"]
    btc_events = [ev for ev in events if ev.venue_symbol == "BTCUSDT"]
    assert all(ev.funding_interval_hours == 4 for ev in eth_events)
    assert all(ev.funding_interval_hours == 8 for ev in btc_events)
    # Latest event per symbol gets volume + next_funding_time enrichment.
    latest_btc = max(btc_events, key=lambda e: e.ts)
    latest_eth = max(eth_events, key=lambda e: e.ts)
    assert latest_btc.volume_24h == pytest.approx(9500000000.0)
    assert latest_eth.volume_24h == pytest.approx(2500000000.0)
    assert latest_btc.next_funding_time is not None
    assert latest_eth.next_funding_time is not None
    # Older events keep volume / next_funding_time as None.
    older_btc = [ev for ev in btc_events if ev is not latest_btc]
    assert older_btc and all(ev.volume_24h is None for ev in older_btc)


# ---------- end-to-end ----------


def test_bitunix_backfill_end_to_end(empty_db_url: str, monkeypatch) -> None:
    monkeypatch.setattr(
        BitunixReferenceConnector, "_http_get", _bitunix_http_stub, raising=True
    )
    result = backfill_funding(
        db_url=empty_db_url, exchange="bitunix", symbols=["BTCUSDT", "ETHUSDT"], limit=10
    )
    assert result["status"] == "ok"
    assert result["source_type"] == "real_api"
    assert result["inserted_snapshots"] == 4
    assert count_market_snapshots(empty_db_url) == 4

    rows = fetch_market_snapshots(empty_db_url, limit=10)
    # Every row has a real mark_price — no "mark_price" in placeholders.
    for r in rows:
        placeholders = json.loads(r["placeholder_fields_json"])
        assert "mark_price" not in placeholders
        assert r["mark_price"] and r["mark_price"] > 0
        # index_price remains a placeholder everywhere.
        assert "index_price" in placeholders
        # open_interest endpoint is not public -> always placeholder.
        assert "open_interest" in placeholders

    # Per-symbol funding_interval_hours persisted correctly.
    eth_rows = [r for r in rows if r["canonical_symbol"] == "ETHUSDT"]
    btc_rows = [r for r in rows if r["canonical_symbol"] == "BTCUSDT"]
    assert eth_rows and all(r["funding_interval_hours"] == 4 for r in eth_rows)
    assert btc_rows and all(r["funding_interval_hours"] == 8 for r in btc_rows)


# ---------- four-exchange training pair matrix ----------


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
            {"instId": "BTC-USDT-SWAP", "realizedRate": "0.00008",
             "fundingRate": "0.00009", "fundingTime": "1750003200000"},
            {"instId": "BTC-USDT-SWAP", "realizedRate": "0.00010",
             "fundingRate": "0.00011", "fundingTime": "1750032000000"},
        ],
    },
    "ETH-USDT-SWAP": {
        "code": "0", "msg": "",
        "data": [
            {"instId": "ETH-USDT-SWAP", "realizedRate": "0.00003",
             "fundingRate": "0.00004", "fundingTime": "1750003200000"},
            {"instId": "ETH-USDT-SWAP", "realizedRate": "0.000045",
             "fundingRate": "0.00005", "fundingTime": "1750032000000"},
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


_BYBIT_INSTRUMENTS = {
    "retCode": 0, "retMsg": "OK",
    "result": {
        "list": [
            {"symbol": "BTCUSDT", "contractType": "LinearPerpetual",
             "status": "Trading", "baseCoin": "BTC", "quoteCoin": "USDT",
             "settleCoin": "USDT"},
            {"symbol": "ETHUSDT", "contractType": "LinearPerpetual",
             "status": "Trading", "baseCoin": "ETH", "quoteCoin": "USDT",
             "settleCoin": "USDT"},
        ],
    },
}
_BYBIT_FUNDING_BTC = {
    "retCode": 0, "retMsg": "OK",
    "result": {"list": [
        {"symbol": "BTCUSDT", "fundingRate": "0.00004",
         "fundingRateTimestamp": "1750003200000"},
        {"symbol": "BTCUSDT", "fundingRate": "0.00006",
         "fundingRateTimestamp": "1750032000000"},
    ]},
}
_BYBIT_FUNDING_ETH = {
    "retCode": 0, "retMsg": "OK",
    "result": {"list": [
        {"symbol": "ETHUSDT", "fundingRate": "0.00002",
         "fundingRateTimestamp": "1750003200000"},
        {"symbol": "ETHUSDT", "fundingRate": "0.00003",
         "fundingRateTimestamp": "1750032000000"},
    ]},
}
_BYBIT_TICKERS = {
    "retCode": 0, "retMsg": "OK",
    "result": {"list": [
        {"symbol": "BTCUSDT", "markPrice": "65200", "indexPrice": "65210",
         "openInterest": "12000", "turnover24h": "8800000000",
         "bid1Price": "65199", "ask1Price": "65201",
         "nextFundingTime": "1750060800000"},
        {"symbol": "ETHUSDT", "markPrice": "3405", "indexPrice": "3404",
         "openInterest": "55000", "turnover24h": "2200000000",
         "bid1Price": "3404.5", "ask1Price": "3405.5",
         "nextFundingTime": "1750060800000"},
    ]},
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


def test_four_exchange_training_pair_matrix(empty_db_url: str, monkeypatch) -> None:
    monkeypatch.setattr(
        BinanceReferenceConnector, "_http_get", _binance_http_stub, raising=True
    )
    monkeypatch.setattr(
        OkxReferenceConnector, "_http_get", _okx_http_stub, raising=True
    )
    monkeypatch.setattr(
        BybitReferenceConnector, "_http_get", _bybit_http_stub, raising=True
    )
    monkeypatch.setattr(
        BitunixReferenceConnector, "_http_get", _bitunix_http_stub, raising=True
    )

    for ex in ("binance", "okx", "bybit", "bitunix"):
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

    # All three Bitunix-containing pairs must be present.
    assert pair_counts.get(frozenset(("binance", "bitunix")), 0) > 0
    assert pair_counts.get(frozenset(("okx", "bitunix")), 0) > 0
    assert pair_counts.get(frozenset(("bybit", "bitunix")), 0) > 0
    # And the previously-shipped pairs are still there.
    assert pair_counts.get(frozenset(("binance", "okx")), 0) > 0
    assert pair_counts.get(frozenset(("binance", "bybit")), 0) > 0
    assert pair_counts.get(frozenset(("okx", "bybit")), 0) > 0


# ---------- CLI ----------


def test_cli_backfill_bitunix(empty_db_url: str, monkeypatch) -> None:
    from funding_sim_lab import cli as cli_mod

    monkeypatch.setattr(
        BitunixReferenceConnector, "_http_get", _bitunix_http_stub, raising=True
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
            "--exchange", "bitunix",
            "--symbols", "BTCUSDT", "ETHUSDT",
            "--limit", "10",
        ],
    )
    assert result.exit_code == 0, result.output
    assert '"source_type": "real_api"' in result.output
    assert '"status": "ok"' in result.output
