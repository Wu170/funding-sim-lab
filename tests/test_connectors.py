from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.ingestion import backfill_funding, list_connectors
from funding_sim_lab.ingestion.capabilities import (
    assert_supports,
    get_capability,
    list_capabilities,
)
from funding_sim_lab.ingestion.connectors.binance import BinanceReferenceConnector
from funding_sim_lab.ingestion.connectors.template import HttpConnectorTemplate
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent
from funding_sim_lab.storage.repository import (
    count_market_snapshots,
    fetch_ingestion_runs,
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


# ---------- capability registry ----------


def test_capability_registry_lists_all_connectors() -> None:
    caps = list_capabilities()
    names = {c["exchange_name"] for c in caps}
    # Every registered connector has a capability entry.
    for row in list_connectors():
        assert row["exchange"] in names


def test_capability_lookup_and_assertion() -> None:
    assert get_capability("mock").supports_funding_history is True
    assert get_capability("okx").status == "reference"
    assert get_capability("okx").supports_funding_history is True
    assert get_capability("bybit").status == "reference"
    assert get_capability("bitget").status == "stub"
    ok, _ = assert_supports("mock", "funding_history")
    assert ok
    ok, msg = assert_supports("bitget", "funding_history")
    assert not ok and "bitget" in msg
    ok, msg = assert_supports("nonexistent", "funding_history")
    assert not ok


# ---------- template reusable for stubs ----------


class _FakeTemplate(HttpConnectorTemplate):
    exchange_name = "fake"
    base_url = "http://fake"

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, dict | None]] = []

    def _http_get(self, path, params=None):
        self.calls.append((path, params))
        if path.endswith("/exchangeInfo"):
            return {"symbols": [{"symbol": "BTCUSDT", "baseAsset": "BTC",
                                  "quoteAsset": "USDT", "contractType": "PERPETUAL",
                                  "status": "TRADING"}]}
        if path.endswith("/fundingRate"):
            return [{"symbol": "BTCUSDT", "fundingTime": 1_750_000_000_000,
                     "fundingRate": "0.0001", "markPrice": "65000.0"}]
        return []

    def _instruments_endpoint(self):
        return "/fake/exchangeInfo", None

    def _funding_history_endpoint(self, symbol, limit, end_time):
        return "/fake/fundingRate", {"symbol": symbol, "limit": limit}

    def _to_instruments(self, raw):
        return [
            InstrumentInfo(
                exchange=self.exchange_name,
                venue_symbol=s["symbol"],
                canonical_symbol=s["symbol"],
                base_asset=s["baseAsset"],
                quote_asset=s["quoteAsset"],
                settle_asset="USDT",
            )
            for s in raw.get("symbols", [])
        ]

    def _to_raw_events(self, raw, symbol):
        out = []
        for r in raw:
            out.append(
                RawFundingEvent(
                    exchange=self.exchange_name,
                    venue_symbol=symbol,
                    ts="2026-01-01T00:00:00+00:00",
                    funding_rate=float(r["fundingRate"]),
                    mark_price=float(r["markPrice"]),
                )
            )
        return out


def test_template_reusable_for_new_connector() -> None:
    c = _FakeTemplate()
    instruments = c.fetch_instruments()
    assert [i.canonical_symbol for i in instruments] == ["BTCUSDT"]
    # Second call hits cache — no extra HTTP call.
    _ = c.fetch_instruments()
    assert sum(1 for p, _ in c.calls if "exchangeInfo" in p) == 1
    events = c.fetch_funding_history(["BTCUSDT"], limit=1)
    assert len(events) == 1
    assert events[0].funding_rate == pytest.approx(0.0001)


# ---------- generic backfill ----------


def test_backfill_funding_mock(empty_db_url: str) -> None:
    result = backfill_funding(
        db_url=empty_db_url, exchange="mock", symbols=["BTCUSDT"], limit=5
    )
    assert result["status"] == "ok"
    assert result["source_type"] == "mock"
    assert result["inserted_snapshots"] > 0
    assert result["inserted_raw"] > 0
    assert result["placeholder_field_count"] >= 0
    runs = fetch_ingestion_runs(empty_db_url)
    assert runs and runs[0]["exchange"] == "mock"


def test_backfill_funding_rejects_stub(empty_db_url: str) -> None:
    result = backfill_funding(
        db_url=empty_db_url, exchange="bitget", symbols=["BTCUSDT"], limit=5
    )
    assert result["status"] == "unsupported"
    assert result["inserted_raw"] == 0
    runs = fetch_ingestion_runs(empty_db_url)
    assert runs[0]["status"] == "unsupported"


# ---------- reference connector end-to-end (no network) ----------


_FAKE_EXCHANGE_INFO = {
    "symbols": [
        {"symbol": "BTCUSDT", "baseAsset": "BTC", "quoteAsset": "USDT",
         "contractType": "PERPETUAL", "status": "TRADING"},
        {"symbol": "ETHUSDT", "baseAsset": "ETH", "quoteAsset": "USDT",
         "contractType": "PERPETUAL", "status": "TRADING"},
        {"symbol": "BTCUSD_PERP", "baseAsset": "BTC", "quoteAsset": "USD",
         "contractType": "PERPETUAL", "status": "TRADING"},  # should be filtered
    ]
}

_FAKE_FUNDING = [
    {"symbol": "BTCUSDT", "fundingTime": 1_750_000_000_000,
     "fundingRate": "0.00005", "markPrice": "65000.0"},
    {"symbol": "BTCUSDT", "fundingTime": 1_750_028_800_000,
     "fundingRate": "0.00007", "markPrice": "65100.0"},
]


def _binance_http_stub(self, path, params=None):
    if path.endswith("exchangeInfo"):
        return _FAKE_EXCHANGE_INFO
    if path.endswith("fundingRate"):
        return _FAKE_FUNDING
    return []


def test_binance_reference_end_to_end(empty_db_url: str, monkeypatch) -> None:
    monkeypatch.setattr(
        BinanceReferenceConnector, "_http_get", _binance_http_stub, raising=True
    )
    result = backfill_funding(
        db_url=empty_db_url,
        exchange="binance",
        symbols=["BTCUSDT"],
        limit=2,
    )
    assert result["status"] == "ok"
    assert result["source_type"] == "real_api"
    assert result["inserted_snapshots"] == 2
    assert count_market_snapshots(empty_db_url) == 2

    rows = fetch_market_snapshots(empty_db_url, limit=2)
    assert rows[0]["source_type"] == "real_api"
    assert rows[0]["normalization_version"] == "v3_quality_metadata"
    assert 0.0 <= rows[0]["field_completeness_score"] <= 1.0
    # index_price is absent in Binance funding history -> placeholder set.
    import json as _json
    placeholders = _json.loads(rows[0]["placeholder_fields_json"])
    assert "index_price" in placeholders


# ---------- training builder still works with new metadata ----------


def test_training_builder_consumes_new_metadata(empty_db_url: str, monkeypatch) -> None:
    # Seed from two venues so pairing is possible.
    backfill_funding(
        db_url=empty_db_url, exchange="mock", symbols=["BTCUSDT"], limit=10
    )
    backfill_funding(
        db_url=empty_db_url, exchange="demo", symbols=["BTCUSDT"], limit=10
    )
    summary = build_training_samples(
        empty_db_url, lookahead_cycles=4, alignment_tolerance_seconds=3600
    )
    assert summary["inserted_samples"] > 0


# ---------- CLI ----------


def test_cli_list_connector_capabilities(empty_db_url: str, monkeypatch) -> None:
    from funding_sim_lab import cli as cli_mod

    class _Fake:
        class app:
            db_url = empty_db_url

    monkeypatch.setattr(cli_mod, "load_settings", lambda: _Fake())
    runner = CliRunner()
    result = runner.invoke(app, ["list-connector-capabilities"])
    assert result.exit_code == 0
    assert "supports_funding_history" in result.output
    assert "binance" in result.output


def test_cli_backfill_and_show_runs(empty_db_url: str, monkeypatch) -> None:
    from funding_sim_lab import cli as cli_mod

    class _Fake:
        class app:
            db_url = empty_db_url

    monkeypatch.setattr(cli_mod, "load_settings", lambda: _Fake())
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "backfill-funding",
            "--exchange", "mock",
            "--symbols", "BTCUSDT",
            "--limit", "5",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "inserted_snapshots" in result.output
    assert "source_type" in result.output

    result2 = runner.invoke(app, ["show-ingestion-runs", "--limit", "5"])
    assert result2.exit_code == 0
    assert "mock" in result2.output
