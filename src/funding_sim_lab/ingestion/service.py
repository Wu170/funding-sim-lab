"""Generic ingestion pipeline: connector -> raw -> normalized -> storage."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from funding_sim_lab.data.snapshot import MarketSnapshot
from funding_sim_lab.ingestion.base import ExchangeConnector
from funding_sim_lab.ingestion.capabilities import assert_supports, get_capability
from funding_sim_lab.ingestion.registry import get_connector
from funding_sim_lab.normalization.market import normalize_funding_events
from funding_sim_lab.storage.repository import (
    insert_market_snapshots,
    insert_raw_funding_events,
    record_ingestion_run,
    upsert_instruments,
)
from funding_sim_lab.storage.schema import init_db


def _placeholder_field_count(snapshots: list[MarketSnapshot]) -> int:
    total = 0
    for s in snapshots:
        if not s.placeholder_fields_json:
            continue
        try:
            total += len(json.loads(s.placeholder_fields_json))
        except Exception:  # pragma: no cover - defensive
            continue
    return total


def backfill_funding(
    db_url: str,
    exchange: str,
    symbols: list[str],
    limit: int = 100,
    connector: ExchangeConnector | None = None,
) -> dict:
    """Fetch funding history from `exchange`, persist raw + normalized rows,
    and record an ingestion run. Works for any registered connector."""
    init_db(db_url)
    started_at = datetime.now(timezone.utc)

    ok, msg = assert_supports(exchange, "funding_history")
    if not ok:
        record_ingestion_run(
            db_url=db_url,
            exchange=exchange,
            task="backfill_funding",
            symbols=symbols,
            raw_inserted=0,
            normalized_inserted=0,
            started_at=started_at,
            status="unsupported",
            message=msg,
        )
        return {
            "exchange": exchange,
            "status": "unsupported",
            "message": msg,
            "raw_inserted": 0,
            "inserted_raw": 0,
            "inserted_snapshots": 0,
            "skipped_duplicates": 0,
            "placeholder_field_count": 0,
            "source_type": None,
        }

    conn = connector if connector is not None else get_connector(exchange)
    cap = get_capability(conn.exchange_name)
    source_type = (
        cap.exchange_name if cap and cap.status == "mock"
        else ("real_api" if cap and cap.status in ("reference", "production_ready") else "synthetic_fill")
    )

    instruments = []
    try:
        instruments = conn.fetch_instruments()
        upsert_instruments(db_url, instruments)
    except NotImplementedError:
        pass

    try:
        events = conn.fetch_funding_history(symbols=symbols, limit=limit)
    except NotImplementedError as exc:
        record_ingestion_run(
            db_url=db_url,
            exchange=conn.exchange_name,
            task="backfill_funding",
            symbols=symbols,
            raw_inserted=0,
            normalized_inserted=0,
            started_at=started_at,
            status="stub",
            message=str(exc),
        )
        return {
            "exchange": conn.exchange_name,
            "status": "stub",
            "message": str(exc),
            "raw_inserted": 0,
            "inserted_raw": 0,
            "inserted_snapshots": 0,
            "skipped_duplicates": 0,
            "placeholder_field_count": 0,
            "source_type": source_type,
        }

    raw_inserted = insert_raw_funding_events(db_url, events)
    snapshots: list[MarketSnapshot] = normalize_funding_events(conn, events, instruments)
    normalized_inserted = insert_market_snapshots(db_url, snapshots)
    skipped_duplicates = max(0, len(events) - raw_inserted)
    placeholder_count = _placeholder_field_count(snapshots)

    record_ingestion_run(
        db_url=db_url,
        exchange=conn.exchange_name,
        task="backfill_funding",
        symbols=symbols,
        raw_inserted=raw_inserted,
        normalized_inserted=normalized_inserted,
        started_at=started_at,
    )
    return {
        "exchange": conn.exchange_name,
        "status": "ok",
        "source_type": source_type,
        "raw_inserted": raw_inserted,
        "normalized_inserted": normalized_inserted,
        "inserted_raw": raw_inserted,
        "inserted_snapshots": normalized_inserted,
        "skipped_duplicates": skipped_duplicates,
        "placeholder_field_count": placeholder_count,
        "fetched_events": len(events),
    }


def seed_mock_market_data(db_url: str, hours: int = 24) -> int:
    """Seed the DB using mock + demo connectors via the generic pipeline.

    Retained so the `seed-market-data` CLI keeps working. Returns the total
    number of canonical snapshot rows inserted across both venues.
    """
    init_db(db_url)
    total_normalized = 0
    for ex in ("mock", "demo"):
        conn = get_connector(ex)
        result = backfill_funding(
            db_url=db_url,
            exchange=ex,
            symbols=conn.list_supported_symbols(),
            limit=hours,
            connector=conn,
        )
        total_normalized += int(result.get("normalized_inserted", 0))
    return total_normalized


def backfill_market_metrics(
    db_url: str,
    exchange: str,
    symbols: list[str],
    limit: int = 100,
    connector: ExchangeConnector | None = None,
) -> dict:
    """Fetch a **current-ts** market-metrics snapshot from `exchange` and
    persist one canonical ``market_snapshots`` row per symbol.

    Unlike ``backfill_funding`` (which replays historical funding events),
    this pipeline writes *point-in-time* rows whose funding_rate is the
    current predicted/last rate and whose OI / volume / spread come from
    ticker-style endpoints. Funding-history rows remain untouched.

    Returns a dict with ``inserted_snapshots``, ``fetched_events`` and a
    per-field completeness summary describing how many snapshots had each
    optional field populated (not-placeholder).
    """
    init_db(db_url)
    started_at = datetime.now(timezone.utc)
    conn = connector if connector is not None else get_connector(exchange)
    cap = get_capability(conn.exchange_name)

    instruments: list = []
    try:
        instruments = conn.fetch_instruments()
        upsert_instruments(db_url, instruments)
    except NotImplementedError:
        pass

    try:
        events = conn.fetch_market_metrics(symbols=symbols, limit=limit)
    except NotImplementedError as exc:
        record_ingestion_run(
            db_url=db_url,
            exchange=conn.exchange_name,
            task="backfill_market_metrics",
            symbols=symbols,
            raw_inserted=0,
            normalized_inserted=0,
            started_at=started_at,
            status="stub",
            message=str(exc),
        )
        return {
            "exchange": conn.exchange_name,
            "status": "stub",
            "message": str(exc),
            "inserted_count": 0,
            "updated_count": 0,
            "fetched_events": 0,
            "completeness": {},
        }

    snapshots: list[MarketSnapshot] = normalize_funding_events(conn, events, instruments)
    inserted = insert_market_snapshots(db_url, snapshots)
    updated = max(0, len(snapshots) - inserted)

    # Per-field completeness: how many snapshots have the real value.
    field_counts: dict[str, int] = {
        "mark_price": 0,
        "index_price": 0,
        "open_interest": 0,
        "volume_24h": 0,
        "bid_ask_spread_bps": 0,
        "next_funding_time": 0,
    }
    for s in snapshots:
        try:
            placeholders = set(json.loads(s.placeholder_fields_json or "[]"))
        except Exception:
            placeholders = set()
        for field in field_counts:
            if field not in placeholders:
                field_counts[field] += 1

    record_ingestion_run(
        db_url=db_url,
        exchange=conn.exchange_name,
        task="backfill_market_metrics",
        symbols=symbols,
        raw_inserted=0,
        normalized_inserted=inserted,
        started_at=started_at,
    )
    return {
        "exchange": conn.exchange_name,
        "status": "ok",
        "source_type": "real_api" if cap and cap.status in ("reference", "production_ready") else None,
        "inserted_count": inserted,
        "updated_count": updated,
        "fetched_events": len(events),
        "snapshots_normalized": len(snapshots),
        "completeness": field_counts,
        "capability": {
            "supports_open_interest_current": bool(cap and cap.supports_open_interest_current),
            "supports_ticker_snapshot": bool(cap and cap.supports_ticker_snapshot),
            "supports_spread_snapshot": bool(cap and cap.supports_spread_snapshot),
            "supports_volume_snapshot": bool(cap and cap.supports_volume_snapshot),
        } if cap else {},
    }


def _backfill_market_metrics_unused(*_, **__) -> None:  # pragma: no cover
    """Reserved hook for future background refresh jobs."""
    return None
