"""End-to-end test: backfill funding + market_metrics across two real
connectors, build training samples, and verify OI / volume / mark pair
fields are populated (no longer all-null) and that training_quality_report
reflects the improved completeness.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from funding_sim_lab.ingestion import backfill_funding, backfill_market_metrics
from funding_sim_lab.ingestion.connectors.binance import BinanceReferenceConnector
from funding_sim_lab.ingestion.connectors.bybit import BybitReferenceConnector
from funding_sim_lab.storage.repository import (
    fetch_training_samples,
    training_quality_report,
)
from funding_sim_lab.storage.schema import init_db
from funding_sim_lab.training.builder import build_training_samples


# ---------- stubs (no network) ----------

_BYBIT_INSTR = {
    "retCode": 0, "retMsg": "OK", "result": {"list": [
        {"symbol": "BTCUSDT", "contractType": "LinearPerpetual",
         "status": "Trading", "baseCoin": "BTC", "quoteCoin": "USDT",
         "settleCoin": "USDT"},
    ]},
}
_BYBIT_FUND = {
    "retCode": 0, "retMsg": "OK", "result": {"list": [
        {"symbol": "BTCUSDT", "fundingRate": "0.00005",
         "fundingRateTimestamp": "1750003200000"},
        {"symbol": "BTCUSDT", "fundingRate": "0.00007",
         "fundingRateTimestamp": "1750032000000"},
    ]},
}
_BYBIT_TICK = {
    "retCode": 0, "retMsg": "OK", "result": {"list": [
        {"symbol": "BTCUSDT", "markPrice": "65200.5", "indexPrice": "65210.0",
         "openInterest": "12345.67", "turnover24h": "8800000000",
         "fundingRate": "0.0001", "bid1Price": "65199.0", "ask1Price": "65201.0",
         "nextFundingTime": "1750060800000"},
    ]},
}


def _bybit_stub(self, path, params=None):
    if path.endswith("/instruments-info"): return _BYBIT_INSTR
    if path.endswith("/funding/history"): return _BYBIT_FUND
    if path.endswith("/tickers"): return _BYBIT_TICK
    return {"retCode": 0, "retMsg": "OK", "result": {"list": []}}


_BIN_INFO = {"symbols": [
    {"symbol": "BTCUSDT", "baseAsset": "BTC", "quoteAsset": "USDT",
     "contractType": "PERPETUAL", "status": "TRADING"},
]}
_BIN_FUND = [
    {"symbol": "BTCUSDT", "fundingRate": "0.00004", "fundingTime": 1750003200000},
    {"symbol": "BTCUSDT", "fundingRate": "0.00006", "fundingTime": 1750032000000},
]
_BIN_PREM = [{"symbol": "BTCUSDT", "markPrice": "65000.0",
              "indexPrice": "64990.0", "lastFundingRate": "0.00009",
              "nextFundingTime": "1750060800000"}]
_BIN_24H = [{"symbol": "BTCUSDT", "quoteVolume": "1234567890"}]
_BIN_BOOK = [{"symbol": "BTCUSDT", "bidPrice": "64999.5", "askPrice": "65000.5"}]


def _bin_stub(self, path, params=None):
    if path == "/fapi/v1/exchangeInfo": return _BIN_INFO
    if path == "/fapi/v1/fundingRate": return _BIN_FUND
    if path == "/fapi/v1/premiumIndex": return _BIN_PREM
    if path == "/fapi/v1/ticker/24hr": return _BIN_24H
    if path == "/fapi/v1/ticker/bookTicker": return _BIN_BOOK
    if path == "/fapi/v1/openInterest":
        return {"symbol": "BTCUSDT", "openInterest": "77777.7"}
    return []


@pytest.fixture
def db_url():
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    Path(tmp.name).unlink(missing_ok=True)
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


def test_training_samples_get_real_oi_after_market_metrics_backfill(
    db_url, monkeypatch,
) -> None:
    monkeypatch.setattr(
        BybitReferenceConnector, "_http_get", _bybit_stub, raising=True
    )
    monkeypatch.setattr(
        BinanceReferenceConnector, "_http_get", _bin_stub, raising=True
    )

    # Funding history on both venues.
    backfill_funding(db_url=db_url, exchange="bybit", symbols=["BTCUSDT"], limit=10)
    backfill_funding(db_url=db_url, exchange="binance", symbols=["BTCUSDT"], limit=10)

    # Baseline: building samples now produces rows where OI is missing on both
    # sides (history events have no OI) — has_open_interest_both should be 0.
    before = build_training_samples(
        db_url=db_url, lookahead_cycles=2, alignment_tolerance_seconds=3600
    )
    report_before = training_quality_report(db_url)
    assert report_before["has_open_interest_both"] == 0

    # Now: current-ts market-metrics snapshot. Both connectors report real OI.
    m_bybit = backfill_market_metrics(db_url=db_url, exchange="bybit",
                                      symbols=["BTCUSDT"])
    m_binance = backfill_market_metrics(db_url=db_url, exchange="binance",
                                        symbols=["BTCUSDT"])
    assert m_bybit["completeness"]["open_interest"] == 1
    assert m_binance["completeness"]["open_interest"] == 1

    # Rebuild training samples. The new current-ts rows pair up across venues
    # and produce samples where both sides have real OI.
    after = build_training_samples(
        db_url=db_url, lookahead_cycles=2, alignment_tolerance_seconds=3600
    )
    assert after["generated_pairs"] >= before["generated_pairs"]

    report_after = training_quality_report(db_url)
    assert report_after["has_open_interest_both"] > 0
    assert report_after["has_mark_both"] >= report_before["has_mark_both"]

    # Inspect at least one sample that has both-side OI and verify derived
    # features are populated.
    samples = fetch_training_samples(db_url, limit=500)
    both_oi = [
        s for s in samples
        if s.get("has_open_interest_both") and s.get("open_interest_long")
        is not None and s.get("open_interest_short") is not None
    ]
    assert both_oi, "expected at least one sample with OI on both sides"
    s = both_oi[0]
    assert s["open_interest_diff"] is not None
    assert s["open_interest_ratio"] is not None
    assert s["volume_ratio"] is not None
    assert s["mark_index_basis_long"] is not None
    assert s["mark_index_basis_short"] is not None
    assert s["basis_diff"] is not None
