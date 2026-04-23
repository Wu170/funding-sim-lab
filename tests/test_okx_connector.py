"""Tests for the OKX reference connector.

All HTTP is monkeypatched — nothing touches the real network.
"""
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
from funding_sim_lab.ingestion.connectors.okx import (
    OkxReferenceConnector,
    _venue_from_canonical,
)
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


# Two perpetuals + one noise entry the filter should drop (inverse / coin-margined).
_OKX_INSTRUMENTS = {
    "code": "0",
    "msg": "",
    "data": [
        {
            "instType": "SWAP",
            "instId": "BTC-USDT-SWAP",
            "ctType": "linear",
            "ctValCcy": "BTC",
            "settleCcy": "USDT",
            "quoteCcy": "USDT",
            "state": "live",
        },
        {
            "instType": "SWAP",
            "instId": "ETH-USDT-SWAP",
            "ctType": "linear",
            "ctValCcy": "ETH",
            "settleCcy": "USDT",
            "quoteCcy": "USDT",
            "state": "live",
        },
        {
            "instType": "SWAP",
            "instId": "BTC-USD-SWAP",
            "ctType": "inverse",
            "ctValCcy": "USD",
            "settleCcy": "BTC",
            "quoteCcy": "USD",
            "state": "live",
        },
    ],
}

# Timestamps chosen so two consecutive funding windows 8h apart land on clean hours.
_OKX_FUNDING_BTC = {
    "code": "0",
    "msg": "",
    "data": [
        {
            "instId": "BTC-USDT-SWAP",
            "fundingRate": "0.00009",
            "realizedRate": "0.00008",
            "fundingTime": "1750003200000",  # 2025-06-15 16:00:00 UTC
        },
        {
            "instId": "BTC-USDT-SWAP",
            "fundingRate": "0.00011",
            "realizedRate": "0.00010",
            "fundingTime": "1750032000000",  # 2025-06-16 00:00:00 UTC
        },
    ],
}

_OKX_FUNDING_ETH = {
    "code": "0",
    "msg": "",
    "data": [
        {
            "instId": "ETH-USDT-SWAP",
            "fundingRate": "0.00004",
            "realizedRate": "0.00003",
            "fundingTime": "1750003200000",
        }
    ],
}


def _okx_http_stub(self, path, params=None):
    if path.endswith("/instruments"):
        return _OKX_INSTRUMENTS
    if path.endswith("/funding-rate-history"):
        inst_id = (params or {}).get("instId", "")
        if inst_id == "BTC-USDT-SWAP":
            return _OKX_FUNDING_BTC
        if inst_id == "ETH-USDT-SWAP":
            return _OKX_FUNDING_ETH
        return {"code": "0", "msg": "", "data": []}
    return {"code": "0", "msg": "", "data": []}


# ---------- unit-level ----------


def test_okx_capability_is_reference() -> None:
    cap = get_capability("okx")
    assert cap.status == "reference"
    assert cap.supports_funding_history is True
    assert cap.supports_instruments is True
    assert cap.funding_interval_mode == "variable"
    assert cap.requires_auth is False


def test_okx_symbol_translation_roundtrip() -> None:
    c = OkxReferenceConnector()
    assert c.normalize_symbol("BTC-USDT-SWAP") == "BTCUSDT"
    assert c.normalize_symbol("ETH-USDC-SWAP") == "ETHUSDC"
    assert _venue_from_canonical("BTCUSDT") == "BTC-USDT-SWAP"
    assert _venue_from_canonical("ETHUSDC") == "ETH-USDC-SWAP"
    # Already a venue id stays put.
    assert _venue_from_canonical("BTC-USDT-SWAP") == "BTC-USDT-SWAP"
    with pytest.raises(ValueError):
        _venue_from_canonical("WEIRD")


def test_okx_fetch_instruments_filters_inverse(monkeypatch) -> None:
    monkeypatch.setattr(OkxReferenceConnector, "_http_get", _okx_http_stub, raising=True)
    c = OkxReferenceConnector()
    instruments = c.fetch_instruments()
    canonicals = {i.canonical_symbol for i in instruments}
    assert canonicals == {"BTCUSDT", "ETHUSDT"}
    venues = {i.venue_symbol for i in instruments}
    assert venues == {"BTC-USDT-SWAP", "ETH-USDT-SWAP"}
    # All linear USDT-settled.
    assert all(i.settle_asset == "USDT" for i in instruments)
    # Cached on second call.
    _ = c.fetch_instruments()


def test_okx_fetch_funding_history_accepts_canonical(monkeypatch) -> None:
    monkeypatch.setattr(OkxReferenceConnector, "_http_get", _okx_http_stub, raising=True)
    c = OkxReferenceConnector()
    # Prime cache so it uses the registered venue_symbol.
    c.fetch_instruments()
    events = c.fetch_funding_history(["BTCUSDT", "ETHUSDT"], limit=2)
    assert len(events) == 3
    # venue_symbol is the OKX instId form.
    assert all("-SWAP" in ev.venue_symbol for ev in events)
    # realizedRate preferred over fundingRate when both present.
    btc_rates = sorted(ev.funding_rate for ev in events if ev.venue_symbol == "BTC-USDT-SWAP")
    assert btc_rates == [pytest.approx(0.00008), pytest.approx(0.00010)]
    # No mark/index price in OKX funding-history payload.
    assert all(ev.mark_price is None and ev.index_price is None for ev in events)


# ---------- end-to-end via generic backfill ----------


def test_okx_backfill_end_to_end(empty_db_url: str, monkeypatch) -> None:
    monkeypatch.setattr(OkxReferenceConnector, "_http_get", _okx_http_stub, raising=True)
    result = backfill_funding(
        db_url=empty_db_url, exchange="okx", symbols=["BTCUSDT", "ETHUSDT"], limit=10
    )
    assert result["status"] == "ok"
    assert result["source_type"] == "real_api"
    assert result["inserted_snapshots"] == 3
    assert result["inserted_raw"] == 3
    assert count_market_snapshots(empty_db_url) == 3

    rows = fetch_market_snapshots(empty_db_url, limit=10)
    assert {r["exchange"] for r in rows} == {"okx"}
    assert {r["canonical_symbol"] for r in rows} == {"BTCUSDT", "ETHUSDT"}
    # Quality metadata propagates.
    for r in rows:
        assert r["source_type"] == "real_api"
        assert r["normalization_version"] == "v3_quality_metadata"
        placeholders = json.loads(r["placeholder_fields_json"])
        assert "mark_price" in placeholders
        assert "index_price" in placeholders
        # Funding interval captured from connector default.
        assert r["funding_interval_hours"] == 8


# ---------- cross-exchange training sample ----------


# Binance fixtures aligned to the same funding timestamps as OKX so the
# tolerance-aligned builder can pair binance <-> okx.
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


def test_binance_and_okx_pair_in_training_builder(
    empty_db_url: str, monkeypatch
) -> None:
    monkeypatch.setattr(
        BinanceReferenceConnector, "_http_get", _binance_http_stub, raising=True
    )
    monkeypatch.setattr(
        OkxReferenceConnector, "_http_get", _okx_http_stub, raising=True
    )
    r_bin = backfill_funding(
        empty_db_url, exchange="binance", symbols=["BTCUSDT", "ETHUSDT"], limit=10
    )
    r_okx = backfill_funding(
        empty_db_url, exchange="okx", symbols=["BTCUSDT", "ETHUSDT"], limit=10
    )
    assert r_bin["status"] == "ok" and r_okx["status"] == "ok"
    assert r_bin["inserted_snapshots"] == 3
    assert r_okx["inserted_snapshots"] == 3

    summary = build_training_samples(
        empty_db_url, lookahead_cycles=4, alignment_tolerance_seconds=3600
    )
    assert summary["inserted_samples"] > 0
    # Confirm at least one binance<->okx pair is in the DB.
    from sqlalchemy import create_engine, text

    eng = create_engine(empty_db_url)
    with eng.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT long_exchange, short_exchange FROM training_samples "
                "WHERE (long_exchange='binance' AND short_exchange='okx') "
                "OR (long_exchange='okx' AND short_exchange='binance')"
            )
        ).fetchall()
    assert rows, "expected at least one binance<->okx training sample"


# ---------- CLI surface ----------


def test_cli_backfill_okx(empty_db_url: str, monkeypatch) -> None:
    from funding_sim_lab import cli as cli_mod

    monkeypatch.setattr(OkxReferenceConnector, "_http_get", _okx_http_stub, raising=True)

    class _Fake:
        class app:
            db_url = empty_db_url

    monkeypatch.setattr(cli_mod, "load_settings", lambda: _Fake())
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "backfill-funding",
            "--exchange", "okx",
            "--symbols", "BTCUSDT", "ETHUSDT",
            "--limit", "10",
        ],
    )
    assert result.exit_code == 0, result.output
    assert '"source_type": "real_api"' in result.output
    assert '"status": "ok"' in result.output
