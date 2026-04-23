from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from funding_sim_lab.ingestion import (
    ExchangeConnector,
    backfill_funding,
    get_connector,
    list_connectors,
    register_connector,
    seed_mock_market_data,
)
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent
from funding_sim_lab.normalization.market import normalize_funding_events
from funding_sim_lab.pipelines.rollout import run_demo_rollout
from funding_sim_lab.storage.repository import (
    count_market_snapshots,
    count_raw_funding_events,
    fetch_instruments,
    fetch_market_snapshots,
    insert_raw_funding_events,
)
from funding_sim_lab.storage.schema import init_db


@pytest.fixture
def temp_db_url() -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    Path(tmp.name).unlink(missing_ok=True)
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


# ---------- registry ----------


def test_registry_has_all_connectors() -> None:
    names = {row["exchange"] for row in list_connectors()}
    assert {"mock", "demo", "binance", "okx", "bybit", "bitget", "gate", "hyperliquid"} <= names


def test_registry_get_connector_unknown() -> None:
    with pytest.raises(KeyError):
        get_connector("not_a_real_exchange_xyz")


def test_registry_register_custom_connector() -> None:
    class _Tmp(ExchangeConnector):
        exchange_name = "tmp_custom"
        is_stub = False

        def list_supported_symbols(self):
            return ["BTCUSDT"]

        def fetch_instruments(self):
            return []

        def fetch_funding_history(self, symbols, limit=100, end_time=None):
            return []

    register_connector("tmp_custom", _Tmp)
    assert get_connector("tmp_custom").exchange_name == "tmp_custom"


# ---------- symbol normalization ----------


def test_demo_connector_normalizes_symbol() -> None:
    conn = get_connector("demo")
    assert conn.normalize_symbol("BTCUSDT-PERP") == "BTCUSDT"
    assert conn.normalize_symbol("ethusdt-perp") == "ETHUSDT"


def test_normalization_uses_instrument_mapping() -> None:
    conn = get_connector("demo")
    events = [
        RawFundingEvent(
            exchange="demo",
            venue_symbol="BTCUSDT-PERP",
            ts="2026-01-01T00:00:00+00:00",
            funding_rate=0.0001,
            mark_price=65000.0,
            index_price=65000.0,
            next_funding_time="2026-01-01T08:00:00+00:00",
        )
    ]
    instruments = [
        InstrumentInfo(
            exchange="demo",
            venue_symbol="BTCUSDT-PERP",
            canonical_symbol="BTCUSDT",
        )
    ]
    snaps = normalize_funding_events(conn, events, instruments)
    assert len(snaps) == 1
    assert snaps[0].canonical_symbol == "BTCUSDT"
    assert snaps[0].venue_symbol == "BTCUSDT-PERP"


# ---------- raw events dedup ----------


def test_raw_funding_events_dedup(temp_db_url: str) -> None:
    ev = RawFundingEvent(
        exchange="mock",
        venue_symbol="BTCUSDT",
        ts="2026-01-01T00:00:00+00:00",
        funding_rate=0.0001,
    )
    assert insert_raw_funding_events(temp_db_url, [ev]) == 1
    # Inserting the same event again must be a no-op.
    assert insert_raw_funding_events(temp_db_url, [ev]) == 0
    assert count_raw_funding_events(temp_db_url) == 1


# ---------- generic backfill pipeline ----------


def test_backfill_funding_mock_end_to_end(temp_db_url: str) -> None:
    result = backfill_funding(
        db_url=temp_db_url,
        exchange="mock",
        symbols=["BTCUSDT", "ETHUSDT"],
        limit=10,
    )
    assert result["status"] == "ok"
    assert result["raw_inserted"] == result["normalized_inserted"] == 20
    assert count_market_snapshots(temp_db_url) == 20
    # Instruments registered.
    insts = fetch_instruments(temp_db_url, exchange="mock")
    assert len(insts) == 2


def test_backfill_funding_stub_reports_status(temp_db_url: str) -> None:
    # `bitget` is a capability-declared stub: the framework short-circuits to
    # status=unsupported instead of invoking the connector.
    result = backfill_funding(
        db_url=temp_db_url, exchange="bitget", symbols=["BTCUSDT"], limit=5
    )
    assert result["status"] == "unsupported"
    assert result["raw_inserted"] == 0


# ---------- seeding + multi-exchange rollout ----------


def test_seed_and_rollout_multi_exchange(temp_db_url: str) -> None:
    inserted = seed_mock_market_data(temp_db_url, hours=6)
    # 2 connectors x 2 symbols x 6 hours
    assert inserted == 24
    rows = fetch_market_snapshots(temp_db_url, limit=100)
    exchanges = {r["exchange"] for r in rows}
    assert {"mock", "demo"} <= exchanges
    result = run_demo_rollout(db_url=temp_db_url)
    assert result["data_source"] == "market_snapshots"
    assert result["candidate_count"] >= 1
    assert "selected_symbol" in result


def test_run_demo_rollout_fallback_when_empty(temp_db_url: str) -> None:
    result = run_demo_rollout(db_url=temp_db_url)
    assert result["data_source"] == "hardcoded_fallback"


# ---------- sanity ----------


def test_mock_connector_deterministic() -> None:
    conn = get_connector("mock")
    end = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    a = conn.fetch_funding_history(["BTCUSDT"], limit=5, end_time=end)
    b = conn.fetch_funding_history(["BTCUSDT"], limit=5, end_time=end)
    assert [e.model_dump() for e in a] == [e.model_dump() for e in b]
