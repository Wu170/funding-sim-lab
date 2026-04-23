from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import create_engine, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from funding_sim_lab.data.snapshot import MarketSnapshot
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent
from funding_sim_lab.storage.schema import (
    ExchangeInstrumentRow,
    IngestionRunRow,
    MarketSnapshotRow,
    RawFundingEventRow,
    TrainingSampleRow,
)


def _engine(db_url: str):
    return create_engine(db_url, future=True)


def _insert_ignore(session: Session, table, rows: list[dict]) -> int:
    """Dialect-aware 'insert or ignore' for SQLite; row-by-row fallback elsewhere."""
    if not rows:
        return 0
    bind = session.get_bind()
    if bind is not None and bind.dialect.name == "sqlite":
        stmt = sqlite_insert(table).values(rows).prefix_with("OR IGNORE")
        result = session.execute(stmt)
        return int(result.rowcount or 0)
    inserted = 0
    for r in rows:
        try:
            session.execute(table.__table__.insert().values(**r))
            inserted += 1
        except Exception:
            session.rollback()
    return inserted


# ---------- market snapshots (normalized) ----------


def insert_market_snapshots(db_url: str, snapshots: list[MarketSnapshot]) -> int:
    if not snapshots:
        return 0
    engine = _engine(db_url)
    rows = [s.model_dump() for s in snapshots]
    with Session(engine) as session:
        n = _insert_ignore(session, MarketSnapshotRow, rows)
        session.commit()
    return n


def count_market_snapshots(db_url: str) -> int:
    engine = _engine(db_url)
    with Session(engine) as session:
        return int(session.query(MarketSnapshotRow).count())


def fetch_market_snapshots(db_url: str, limit: int = 20) -> list[dict]:
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(MarketSnapshotRow)
            .order_by(MarketSnapshotRow.ts.asc(), MarketSnapshotRow.id.asc())
            .limit(limit)
        )
        return [_row_to_dict(r) for r in session.execute(stmt).scalars().all()]


def fetch_recent_snapshots(db_url: str, limit_rows: int = 1000) -> list[dict]:
    """Most recent rows, descending by ts. Used by the rollout observation builder."""
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(MarketSnapshotRow)
            .order_by(MarketSnapshotRow.ts.desc(), MarketSnapshotRow.id.desc())
            .limit(limit_rows)
        )
        return [_row_to_dict(r) for r in session.execute(stmt).scalars().all()]


def fetch_all_snapshots(db_url: str) -> list[dict]:
    """Stream every snapshot ordered by ts asc. Training builder needs the full range."""
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = select(MarketSnapshotRow).order_by(
            MarketSnapshotRow.ts.asc(), MarketSnapshotRow.id.asc()
        )
        return [_row_to_dict(r) for r in session.execute(stmt).scalars().all()]


def fetch_snapshots_in_range(
    db_url: str,
    start_ts: str | None = None,
    end_ts: str | None = None,
    symbols: list[str] | None = None,
    exchanges: list[str] | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Filtered snapshot query for incremental / bucketed training builds."""
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = select(MarketSnapshotRow)
        if start_ts:
            stmt = stmt.where(MarketSnapshotRow.ts >= start_ts)
        if end_ts:
            stmt = stmt.where(MarketSnapshotRow.ts <= end_ts)
        if symbols:
            wanted = [s.upper() for s in symbols]
            stmt = stmt.where(MarketSnapshotRow.canonical_symbol.in_(wanted))
        if exchanges:
            stmt = stmt.where(
                MarketSnapshotRow.exchange.in_([e.lower() for e in exchanges])
            )
        stmt = stmt.order_by(
            MarketSnapshotRow.ts.asc(), MarketSnapshotRow.id.asc()
        )
        if limit is not None:
            stmt = stmt.limit(limit)
        return [_row_to_dict(r) for r in session.execute(stmt).scalars().all()]


# ---------- raw funding events ----------


def insert_raw_funding_events(db_url: str, events: list[RawFundingEvent]) -> int:
    if not events:
        return 0
    engine = _engine(db_url)
    rows = [
        {
            "exchange": ev.exchange,
            "venue_symbol": ev.venue_symbol,
            "ts": ev.ts,
            "raw_funding_rate": ev.funding_rate,
            "mark_price": ev.mark_price,
            "index_price": ev.index_price,
            "next_funding_time": ev.next_funding_time,
            "funding_interval_hours": ev.funding_interval_hours,
            "raw_payload_json": json.dumps(ev.raw_payload, ensure_ascii=False),
        }
        for ev in events
    ]
    with Session(engine) as session:
        n = _insert_ignore(session, RawFundingEventRow, rows)
        session.commit()
    return n


def count_raw_funding_events(db_url: str) -> int:
    engine = _engine(db_url)
    with Session(engine) as session:
        return int(session.query(RawFundingEventRow).count())


# ---------- instruments ----------


def upsert_instruments(db_url: str, instruments: list[InstrumentInfo]) -> int:
    if not instruments:
        return 0
    engine = _engine(db_url)
    rows = [i.model_dump() for i in instruments]
    with Session(engine) as session:
        n = _insert_ignore(session, ExchangeInstrumentRow, rows)
        session.commit()
    return n


def fetch_instruments(
    db_url: str, exchange: str | None = None, limit: int = 100
) -> list[dict]:
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = select(ExchangeInstrumentRow)
        if exchange:
            stmt = stmt.where(ExchangeInstrumentRow.exchange == exchange.lower())
        stmt = stmt.order_by(
            ExchangeInstrumentRow.exchange.asc(),
            ExchangeInstrumentRow.canonical_symbol.asc(),
        ).limit(limit)
        result = session.execute(stmt).scalars().all()
        return [
            {
                "id": r.id,
                "exchange": r.exchange,
                "venue_symbol": r.venue_symbol,
                "canonical_symbol": r.canonical_symbol,
                "contract_type": r.contract_type,
                "base_asset": r.base_asset,
                "quote_asset": r.quote_asset,
                "settle_asset": r.settle_asset,
                "funding_interval_hours": r.funding_interval_hours,
                "is_active": bool(r.is_active),
            }
            for r in result
        ]


# ---------- ingestion runs ----------


def record_ingestion_run(
    db_url: str,
    exchange: str,
    task: str,
    symbols: list[str],
    raw_inserted: int,
    normalized_inserted: int,
    started_at: datetime,
    status: str = "ok",
    message: str | None = None,
) -> int:
    engine = _engine(db_url)
    row = IngestionRunRow(
        started_at=started_at.isoformat(),
        finished_at=datetime.now(timezone.utc).isoformat(),
        exchange=exchange,
        task=task,
        symbols_json=json.dumps(symbols),
        raw_inserted=raw_inserted,
        normalized_inserted=normalized_inserted,
        status=status,
        message=message,
    )
    with Session(engine) as session:
        session.add(row)
        session.commit()
        return int(row.id)


def fetch_ingestion_runs(db_url: str, limit: int = 20) -> list[dict]:
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(IngestionRunRow)
            .order_by(IngestionRunRow.id.desc())
            .limit(limit)
        )
        rows = session.execute(stmt).scalars().all()
        return [
            {
                "id": r.id,
                "started_at": r.started_at,
                "finished_at": r.finished_at,
                "exchange": r.exchange,
                "task": r.task,
                "symbols": json.loads(r.symbols_json or "[]"),
                "raw_inserted": r.raw_inserted,
                "normalized_inserted": r.normalized_inserted,
                "status": r.status,
                "message": r.message,
            }
            for r in rows
        ]


# ---------- helpers ----------


def _row_to_dict(r: MarketSnapshotRow) -> dict[str, Any]:
    return {
        "id": r.id,
        "ts": r.ts,
        "exchange": r.exchange,
        "symbol": r.symbol,
        "canonical_symbol": r.canonical_symbol,
        "venue_symbol": r.venue_symbol,
        "contract_type": r.contract_type,
        "base_asset": r.base_asset,
        "quote_asset": r.quote_asset,
        "settle_asset": r.settle_asset,
        "funding_interval_hours": r.funding_interval_hours,
        "funding_rate": r.funding_rate,
        "mark_price": r.mark_price,
        "index_price": r.index_price,
        "premium": r.premium,
        "bid_ask_spread_bps": r.bid_ask_spread_bps,
        "volume_24h": r.volume_24h,
        "open_interest": r.open_interest,
        "next_funding_time": r.next_funding_time,
        "source_type": r.source_type,
        "field_completeness_score": r.field_completeness_score,
        "placeholder_fields_json": r.placeholder_fields_json,
        "normalization_version": r.normalization_version,
    }


# ---------- training samples ----------


_TRAINING_SAMPLE_COLUMNS: tuple[str, ...] = (
    "ts",
    "canonical_symbol",
    "long_exchange",
    "short_exchange",
    "long_venue_symbol",
    "short_venue_symbol",
    "funding_rate_long",
    "funding_rate_short",
    "funding_diff",
    "funding_diff_bps",
    "funding_edge",
    "funding_edge_bps",
    "premium_long",
    "premium_short",
    "premium_diff",
    "mark_price_long",
    "mark_price_short",
    "index_price_long",
    "index_price_short",
    "spread_cost_bps_est",
    "volume_24h_long",
    "volume_24h_short",
    "open_interest_long",
    "open_interest_short",
    "funding_interval_hours_long",
    "funding_interval_hours_short",
    "label_net_pnl_1_cycle",
    "label_net_pnl_2_cycles",
    "label_net_pnl_3_cycles",
    "label_net_pnl_4_cycles",
    "label_positive_1_cycle",
    "label_positive_2_cycles",
    "label_positive_3_cycles",
    "label_positive_4_cycles",
    "label_best_holding_cycles",
    "data_quality_score",
    "label_source",
    "alignment_method",
    "alignment_tolerance_seconds",
    "label_horizon_count",
    "is_placeholder_data",
    "feature_version",
    "label_version",
    "created_at",
)


def insert_training_samples(db_url: str, samples: list[dict]) -> int:
    if not samples:
        return 0
    engine = _engine(db_url)
    rows = [
        {col: sample.get(col) for col in _TRAINING_SAMPLE_COLUMNS} for sample in samples
    ]
    with Session(engine) as session:
        n = _insert_ignore(session, TrainingSampleRow, rows)
        session.commit()
    return n


def count_training_samples(db_url: str) -> int:
    engine = _engine(db_url)
    with Session(engine) as session:
        return int(session.query(TrainingSampleRow).count())


def fetch_training_samples(db_url: str, limit: int = 20) -> list[dict]:
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(TrainingSampleRow)
            .order_by(TrainingSampleRow.ts.asc(), TrainingSampleRow.id.asc())
            .limit(limit)
        )
        result = session.execute(stmt).scalars().all()
        return [
            {"id": r.id, **{col: getattr(r, col) for col in _TRAINING_SAMPLE_COLUMNS}}
            for r in result
        ]
