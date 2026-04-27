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
    CoverageReportRow,
    ExchangeInstrumentRow,
    IngestionRunRow,
    MarketSnapshotRow,
    RawFundingEventRow,
    RawOpenInterestEventRow,
    RawOrderbookSnapshotRow,
    SymbolUniverseRow,
    TrainingSampleRow,
)


def _engine(db_url: str):
    return create_engine(db_url, future=True)


def _insert_ignore(session: Session, table, rows: list[dict]) -> int:
    """Dialect-aware 'insert or ignore' for SQLite; chunks to stay within the
    SQLITE_LIMIT_VARIABLE_NUMBER (32766 in SQLite ≥ 3.32, 999 earlier)."""
    if not rows:
        return 0
    bind = session.get_bind()
    if bind is not None and bind.dialect.name == "sqlite":
        # Compute safe chunk size: floor(32000 / n_cols), min 1
        n_cols = max(1, len(rows[0]))
        chunk_size = max(1, 32000 // n_cols)
        total = 0
        for i in range(0, len(rows), chunk_size):
            chunk = rows[i : i + chunk_size]
            stmt = sqlite_insert(table).values(chunk).prefix_with("OR IGNORE")
            result = session.execute(stmt)
            total += int(result.rowcount or 0)
        return total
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


# ---------- raw open-interest events ----------


def insert_raw_open_interest_events(
    db_url: str, points: list, ingestion_run_id: int | None = None
) -> int:
    """Insert RawOpenInterestPoint rows with (exchange, venue_symbol, ts) dedup.

    ``points`` accepts either ``RawOpenInterestPoint`` pydantic instances or
    plain dicts carrying the same keys.
    """
    if not points:
        return 0
    engine = _engine(db_url)
    rows: list[dict] = []
    for p in points:
        pd = p.model_dump() if hasattr(p, "model_dump") else dict(p)
        rows.append(
            {
                "exchange": pd["exchange"],
                "venue_symbol": pd["venue_symbol"],
                "ts": pd["ts"],
                "open_interest": float(pd["open_interest"]),
                "source_type": pd.get("source_type"),
                "ingestion_run_id": ingestion_run_id,
                "raw_payload_json": json.dumps(
                    pd.get("raw_payload") or {}, ensure_ascii=False
                ),
            }
        )
    with Session(engine) as session:
        n = _insert_ignore(session, RawOpenInterestEventRow, rows)
        session.commit()
    return n


def count_raw_open_interest_events(db_url: str) -> int:
    engine = _engine(db_url)
    with Session(engine) as session:
        return int(session.query(RawOpenInterestEventRow).count())


def fetch_raw_open_interest_events(
    db_url: str,
    exchange: str | None = None,
    venue_symbol: str | None = None,
    limit: int | None = None,
) -> list[dict]:
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = select(RawOpenInterestEventRow)
        if exchange:
            stmt = stmt.where(RawOpenInterestEventRow.exchange == exchange.lower())
        if venue_symbol:
            stmt = stmt.where(RawOpenInterestEventRow.venue_symbol == venue_symbol)
        stmt = stmt.order_by(
            RawOpenInterestEventRow.ts.asc(), RawOpenInterestEventRow.id.asc()
        )
        if limit is not None:
            stmt = stmt.limit(limit)
        return [
            {
                "id": r.id,
                "exchange": r.exchange,
                "venue_symbol": r.venue_symbol,
                "ts": r.ts,
                "open_interest": r.open_interest,
                "source_type": r.source_type,
                "ingestion_run_id": r.ingestion_run_id,
            }
            for r in session.execute(stmt).scalars().all()
        ]


def apply_open_interest_to_snapshots(
    db_url: str,
    exchange: str,
    venue_symbol: str,
    points: list[tuple[str, float]],
    alignment_tolerance_seconds: int = 3600,
) -> dict:
    """Align (ts, oi) points to existing ``market_snapshots`` rows and update.

    For every snapshot row matching ``(exchange, venue_symbol)``, pick the
    temporally-nearest OI point inside ``alignment_tolerance_seconds`` and
    set ``open_interest`` (only if currently NULL) plus recompute
    ``field_completeness_score`` / ``placeholder_fields_json`` to drop the
    ``"open_interest"`` placeholder marker.

    Returns a summary dict::

        {
          "matched_snapshots":   <snapshots that got a point>,
          "updated_snapshots":   <subset where open_interest was actually NULL>,
          "unmatched_snapshots": <snapshots with no point within tolerance>,
          "unmatched_points":    <OI points whose nearest snapshot was > tolerance>,
        }
    """
    from datetime import datetime as _dt
    from bisect import bisect_left

    if not points:
        return {
            "matched_snapshots": 0,
            "updated_snapshots": 0,
            "unmatched_snapshots": 0,
            "unmatched_points": 0,
        }

    pts_sorted = sorted(
        [(_dt.fromisoformat(ts), float(oi)) for ts, oi in points],
        key=lambda x: x[0],
    )
    pt_times = [p[0] for p in pts_sorted]
    used_points: set[int] = set()
    tol = int(alignment_tolerance_seconds)

    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(MarketSnapshotRow)
            .where(MarketSnapshotRow.exchange == exchange.lower())
            .where(MarketSnapshotRow.venue_symbol == venue_symbol)
            .order_by(MarketSnapshotRow.ts.asc())
        )
        snaps = session.execute(stmt).scalars().all()
        matched = 0
        updated = 0
        unmatched_snaps = 0
        for snap in snaps:
            target = _dt.fromisoformat(snap.ts)
            i = bisect_left(pt_times, target)
            best_idx: int | None = None
            best_dt: float | None = None
            for cand in (i, i - 1):
                if 0 <= cand < len(pts_sorted):
                    dt = abs((pts_sorted[cand][0] - target).total_seconds())
                    if dt <= tol and (best_dt is None or dt < best_dt):
                        best_dt = dt
                        best_idx = cand
            if best_idx is None:
                unmatched_snaps += 1
                continue
            matched += 1
            used_points.add(best_idx)
            if snap.open_interest is not None:
                continue
            new_oi = pts_sorted[best_idx][1]
            snap.open_interest = new_oi
            # Drop "open_interest" placeholder + recompute completeness.
            try:
                placeholders = set(json.loads(snap.placeholder_fields_json or "[]"))
            except Exception:
                placeholders = set()
            if "open_interest" in placeholders:
                placeholders.discard("open_interest")
                snap.placeholder_fields_json = json.dumps(sorted(placeholders))
            tracked = (
                "mark_price",
                "index_price",
                "bid_ask_spread_bps",
                "volume_24h",
                "open_interest",
                "next_funding_time",
            )
            filled = len(tracked) - len(placeholders & set(tracked))
            snap.field_completeness_score = round(filled / len(tracked), 4)
            updated += 1
        session.commit()
    unmatched_points = max(0, len(pts_sorted) - len(used_points))
    return {
        "matched_snapshots": matched,
        "updated_snapshots": updated,
        "unmatched_snapshots": unmatched_snaps,
        "unmatched_points": unmatched_points,
    }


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
    "open_interest_diff",
    "open_interest_ratio",
    "volume_ratio",
    "mark_index_basis_long",
    "mark_index_basis_short",
    "basis_diff",
    "oi_change_1h_long",
    "oi_change_1h_short",
    "oi_change_diff_1h",
    "oi_change_8h_long",
    "oi_change_8h_short",
    "oi_change_diff_8h",
    "label_net_pnl_1_cycle",
    "label_net_pnl_2_cycles",
    "label_net_pnl_3_cycles",
    "label_net_pnl_4_cycles",
    "label_positive_1_cycle",
    "label_positive_2_cycles",
    "label_positive_3_cycles",
    "label_positive_4_cycles",
    "label_best_holding_cycles",
    "label_funding_pnl_1_cycle",
    "label_funding_pnl_2_cycles",
    "label_funding_pnl_3_cycles",
    "label_funding_pnl_4_cycles",
    "label_cost_profile",
    "label_cost_version",
    "label_notional",
    "label_total_cost",
    "data_quality_score",
    "label_source",
    "alignment_method",
    "alignment_tolerance_seconds",
    "label_horizon_count",
    "is_placeholder_data",
    "feature_version",
    "label_version",
    "created_at",
    # quality v1
    "long_field_completeness_score",
    "short_field_completeness_score",
    "long_source_type",
    "short_source_type",
    "long_placeholder_count",
    "short_placeholder_count",
    "pair_quality_score",
    "quality_bucket",
    "is_real_real_pair",
    "has_mark_price_both",
    "has_volume_both",
    "has_open_interest_both",
    "has_spread_both",
    "quality_version",
    "quality_reason_json",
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


def fetch_training_samples(
    db_url: str,
    limit: int = 20,
    *,
    min_quality_score: float | None = None,
    quality_bucket: str | None = None,
    real_real_only: bool = False,
) -> list[dict]:
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = select(TrainingSampleRow)
        if min_quality_score is not None:
            stmt = stmt.where(
                TrainingSampleRow.pair_quality_score >= float(min_quality_score)
            )
        if quality_bucket is not None:
            stmt = stmt.where(TrainingSampleRow.quality_bucket == quality_bucket)
        if real_real_only:
            stmt = stmt.where(TrainingSampleRow.is_real_real_pair.is_(True))
        stmt = stmt.order_by(
            TrainingSampleRow.pair_quality_score.desc().nullslast()
            if (min_quality_score is not None or quality_bucket is not None)
            else TrainingSampleRow.ts.asc(),
            TrainingSampleRow.id.asc(),
        ).limit(limit)
        result = session.execute(stmt).scalars().all()
        return [
            {"id": r.id, **{col: getattr(r, col) for col in _TRAINING_SAMPLE_COLUMNS}}
            for r in result
        ]


def training_quality_report(db_url: str) -> dict:
    """Return an aggregate view of the quality distribution in training_samples."""
    from sqlalchemy import Integer, cast, func

    engine = _engine(db_url)
    with Session(engine) as session:
        total = int(session.query(TrainingSampleRow).count())
        if total == 0:
            return {
                "total": 0,
                "by_bucket": {"high": 0, "medium": 0, "low": 0},
                "real_real_pairs": 0,
                "has_mark_both": 0,
                "has_volume_both": 0,
                "has_open_interest_both": 0,
                "has_spread_both": 0,
                "by_pair": [],
                "by_exchange_side": [],
                "quality_version": None,
                "tail_stats": {
                    "funding_edge_bps_max": None,
                    "funding_edge_bps_p99": None,
                    "funding_edge_bps_p95": None,
                    "label_net_pnl_2c_max": None,
                    "label_net_pnl_2c_p99": None,
                    "label_net_pnl_2c_p95": None,
                },
                "by_symbol": [],
            }

        bucket_rows = session.execute(
            select(
                TrainingSampleRow.quality_bucket,
                func.count(TrainingSampleRow.id),
            ).group_by(TrainingSampleRow.quality_bucket)
        ).all()
        by_bucket = {"high": 0, "medium": 0, "low": 0}
        for bucket, n in bucket_rows:
            if bucket in by_bucket:
                by_bucket[bucket] = int(n)

        def _count_true(col) -> int:
            return int(
                session.execute(
                    select(func.count(TrainingSampleRow.id)).where(col.is_(True))
                ).scalar_one()
            )

        real_real = _count_true(TrainingSampleRow.is_real_real_pair)
        mark_both = _count_true(TrainingSampleRow.has_mark_price_both)
        vol_both = _count_true(TrainingSampleRow.has_volume_both)
        oi_both = _count_true(TrainingSampleRow.has_open_interest_both)
        sp_both = _count_true(TrainingSampleRow.has_spread_both)

        pair_rows = session.execute(
            select(
                TrainingSampleRow.long_exchange,
                TrainingSampleRow.short_exchange,
                func.count(TrainingSampleRow.id),
                func.avg(TrainingSampleRow.pair_quality_score),
                func.sum(
                    cast(TrainingSampleRow.is_real_real_pair, Integer)
                ),
            )
            .group_by(
                TrainingSampleRow.long_exchange,
                TrainingSampleRow.short_exchange,
            )
            .order_by(func.avg(TrainingSampleRow.pair_quality_score).desc())
        ).all()
        by_pair = [
            {
                "long_exchange": le,
                "short_exchange": se,
                "count": int(n),
                "avg_quality": round(float(avg or 0.0), 4),
                "real_real_count": int(rr or 0),
            }
            for le, se, n, avg, rr in pair_rows
        ]

        # Per-exchange average across all pairs the exchange appears in
        # (union of long-side and short-side rows).
        per_exchange: dict[str, dict[str, float]] = {}
        for side_col in (
            TrainingSampleRow.long_exchange,
            TrainingSampleRow.short_exchange,
        ):
            rows = session.execute(
                select(
                    side_col,
                    func.count(TrainingSampleRow.id),
                    func.avg(TrainingSampleRow.pair_quality_score),
                ).group_by(side_col)
            ).all()
            for ex, n, avg in rows:
                acc = per_exchange.setdefault(ex, {"count": 0, "score_sum": 0.0})
                acc["count"] += int(n)
                acc["score_sum"] += float(avg or 0.0) * int(n)
        by_exchange_side = sorted(
            (
                {
                    "exchange": ex,
                    "appearances": int(v["count"]),
                    "avg_quality": round(v["score_sum"] / v["count"], 4)
                    if v["count"]
                    else 0.0,
                }
                for ex, v in per_exchange.items()
            ),
            key=lambda d: d["avg_quality"],
            reverse=True,
        )

        version = session.execute(
            select(TrainingSampleRow.quality_version)
            .where(TrainingSampleRow.quality_version.is_not(None))
            .limit(1)
        ).scalar_one_or_none()

        # --- tail percentile stats (load into Python; SQLite has no PERCENTILE_CONT) ---
        funding_edge_vals = [
            float(v)
            for (v,) in session.execute(
                select(TrainingSampleRow.funding_edge_bps).where(
                    TrainingSampleRow.funding_edge_bps.is_not(None)
                )
            ).all()
        ]
        pnl_2c_vals = [
            float(v)
            for (v,) in session.execute(
                select(TrainingSampleRow.label_net_pnl_2_cycles).where(
                    TrainingSampleRow.label_net_pnl_2_cycles.is_not(None)
                )
            ).all()
        ]

        def _percentile(values: list[float], p: float) -> float | None:
            if not values:
                return None
            sorted_v = sorted(values)
            idx = (p / 100) * (len(sorted_v) - 1)
            lo = int(idx)
            hi = min(lo + 1, len(sorted_v) - 1)
            frac = idx - lo
            return round(sorted_v[lo] + frac * (sorted_v[hi] - sorted_v[lo]), 6)

        tail_stats: dict[str, Any] = {
            "funding_edge_bps_max": round(max(funding_edge_vals), 6) if funding_edge_vals else None,
            "funding_edge_bps_p99": _percentile(funding_edge_vals, 99),
            "funding_edge_bps_p95": _percentile(funding_edge_vals, 95),
            "label_net_pnl_2c_max": round(max(pnl_2c_vals), 6) if pnl_2c_vals else None,
            "label_net_pnl_2c_p99": _percentile(pnl_2c_vals, 99),
            "label_net_pnl_2c_p95": _percentile(pnl_2c_vals, 95),
        }

        # --- per-symbol breakdown ---
        sym_rows = session.execute(
            select(
                TrainingSampleRow.canonical_symbol,
                func.count(TrainingSampleRow.id),
                func.avg(TrainingSampleRow.funding_edge_bps),
                func.max(TrainingSampleRow.funding_edge_bps),
            ).group_by(TrainingSampleRow.canonical_symbol)
            .order_by(func.avg(TrainingSampleRow.funding_edge_bps).desc())
        ).all()
        by_symbol = [
            {
                "symbol": sym,
                "count": int(n),
                "avg_funding_edge_bps": round(float(avg or 0.0), 4),
                "max_funding_edge_bps": round(float(mx or 0.0), 4),
            }
            for sym, n, avg, mx in sym_rows
        ]

        return {
            "total": total,
            "by_bucket": by_bucket,
            "real_real_pairs": real_real,
            "has_mark_both": mark_both,
            "has_volume_both": vol_both,
            "has_open_interest_both": oi_both,
            "has_spread_both": sp_both,
            "by_pair": by_pair,
            "by_exchange_side": by_exchange_side,
            "quality_version": version,
            "tail_stats": tail_stats,
            "by_symbol": by_symbol,
        }


# ---------- symbol universe ----------


def upsert_symbol_universe(db_url: str, rows: list[dict]) -> int:
    """Insert or replace symbol_universe rows (keyed on exchange + venue_symbol)."""
    if not rows:
        return 0
    engine = _engine(db_url)
    with Session(engine) as session:
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "sqlite":
            stmt = (
                sqlite_insert(SymbolUniverseRow)
                .values(rows)
                .prefix_with("OR REPLACE")
            )
            result = session.execute(stmt)
            session.commit()
            return int(result.rowcount or 0)
        # Fallback: upsert row by row
        inserted = 0
        for r in rows:
            existing = session.execute(
                select(SymbolUniverseRow).where(
                    SymbolUniverseRow.exchange == r["exchange"],
                    SymbolUniverseRow.venue_symbol == r["venue_symbol"],
                )
            ).scalar_one_or_none()
            if existing is None:
                session.add(SymbolUniverseRow(**r))
                inserted += 1
            else:
                for k, v in r.items():
                    if k != "id":
                        setattr(existing, k, v)
        session.commit()
    return inserted


def fetch_symbol_universe(
    db_url: str,
    exchange: str | None = None,
    min_exchange_count: int = 1,
    active_only: bool = True,
    limit: int = 500,
) -> list[dict]:
    """Return symbol_universe rows, optionally filtered.

    ``min_exchange_count`` filters to symbols that appear on at least that
    many exchanges.
    """
    from sqlalchemy import func as _func

    engine = _engine(db_url)
    with Session(engine) as session:
        if min_exchange_count > 1:
            # Find canonical symbols that appear on >= N exchanges
            sub = (
                select(SymbolUniverseRow.canonical_symbol)
                .where(SymbolUniverseRow.is_active.is_(True) if active_only else True)
                .group_by(SymbolUniverseRow.canonical_symbol)
                .having(_func.count(SymbolUniverseRow.exchange) >= min_exchange_count)
                .subquery()
            )
            stmt = select(SymbolUniverseRow).where(
                SymbolUniverseRow.canonical_symbol.in_(
                    select(sub.c.canonical_symbol)
                )
            )
        else:
            stmt = select(SymbolUniverseRow)
        if exchange:
            stmt = stmt.where(SymbolUniverseRow.exchange == exchange.lower())
        if active_only:
            stmt = stmt.where(SymbolUniverseRow.is_active.is_(True))
        stmt = stmt.order_by(
            SymbolUniverseRow.canonical_symbol.asc(),
            SymbolUniverseRow.exchange.asc(),
        ).limit(limit)
        result = session.execute(stmt).scalars().all()
        return [
            {
                "id": r.id,
                "canonical_symbol": r.canonical_symbol,
                "exchange": r.exchange,
                "venue_symbol": r.venue_symbol,
                "is_perpetual": bool(r.is_perpetual),
                "is_active": bool(r.is_active),
                "quote_asset": r.quote_asset,
                "base_asset": r.base_asset,
                "settle_asset": r.settle_asset,
                "last_seen_at": r.last_seen_at,
            }
            for r in result
        ]


def count_symbol_universe(db_url: str) -> dict:
    """Return per-exchange counts + shared-symbol counts."""
    from collections import Counter
    from sqlalchemy import func as _func

    engine = _engine(db_url)
    with Session(engine) as session:
        total_rows = session.query(SymbolUniverseRow).count()

        per_exchange = session.execute(
            select(SymbolUniverseRow.exchange, _func.count(SymbolUniverseRow.id))
            .where(SymbolUniverseRow.is_active.is_(True))
            .group_by(SymbolUniverseRow.exchange)
        ).all()

        # Count exchanges per canonical_symbol
        rows = session.execute(
            select(SymbolUniverseRow.canonical_symbol, SymbolUniverseRow.exchange)
            .where(SymbolUniverseRow.is_active.is_(True))
        ).all()

    sym_exchanges: dict[str, set[str]] = {}
    for sym, exch in rows:
        sym_exchanges.setdefault(sym, set()).add(exch)

    exchange_counts = Counter(len(v) for v in sym_exchanges.values())
    shared_2plus = sum(1 for v in sym_exchanges.values() if len(v) >= 2)
    shared_3plus = sum(1 for v in sym_exchanges.values() if len(v) >= 3)

    return {
        "total_rows": total_rows,
        "total_symbols": len(sym_exchanges),
        "shared_symbol_count_2plus": shared_2plus,
        "shared_symbol_count_3plus": shared_3plus,
        "per_exchange": {ex: int(n) for ex, n in per_exchange},
        "exchange_count_distribution": dict(exchange_counts),
    }


def insert_coverage_report(db_url: str, report: dict) -> int:
    engine = _engine(db_url)
    row = CoverageReportRow(
        report_name=report.get("report_name", "default"),
        generated_at=report.get("generated_at", datetime.now(timezone.utc).isoformat()),
        exchange_count=int(report.get("exchange_count", 0)),
        symbol_count=int(report.get("symbol_count", 0)),
        shared_symbol_count_2plus=int(report.get("shared_symbol_count_2plus", 0)),
        shared_symbol_count_3plus=int(report.get("shared_symbol_count_3plus", 0)),
        details_json=json.dumps(report.get("details", {})),
    )
    with Session(engine) as session:
        session.add(row)
        session.commit()
        return int(row.id)


# ---------- orderbook snapshot helpers ----------


def _depth_notional(levels: list[list[float]], top_n: int) -> float | None:
    """Cumulative notional (price * qty) across the first ``top_n`` levels."""
    if not levels:
        return None
    total = 0.0
    for price, qty in levels[:top_n]:
        total += price * qty
    return round(total, 4)


def _spread_bps(bids: list[list[float]], asks: list[list[float]]) -> float | None:
    if not bids or not asks:
        return None
    best_bid = bids[0][0]
    best_ask = asks[0][0]
    if best_bid <= 0 or best_ask < best_bid:
        return None
    mid = (best_bid + best_ask) / 2.0
    return round((best_ask - best_bid) / mid * 10_000, 4) if mid > 0 else None


def insert_orderbook_snapshots(
    db_url: str,
    snapshots: list,  # list[RawOrderbookSnapshot]
    canonical_symbol_map: dict[str, str] | None = None,
) -> int:
    """Persist a list of RawOrderbookSnapshot to raw_orderbook_snapshots.

    Returns the number of rows newly inserted (duplicates are ignored via
    the unique constraint on exchange+venue_symbol+ts).
    """
    from funding_sim_lab.storage.schema import init_db
    init_db(db_url)
    engine = _engine(db_url)
    rows: list[dict] = []
    for snap in snapshots:
        bids = snap.bids
        asks = snap.asks
        best_bid = bids[0][0] if bids else None
        best_ask = asks[0][0] if asks else None
        canonical = None
        if canonical_symbol_map:
            canonical = canonical_symbol_map.get(snap.venue_symbol)
        rows.append({
            "ts": snap.ts,
            "exchange": snap.exchange,
            "venue_symbol": snap.venue_symbol,
            "canonical_symbol": canonical,
            "levels_requested": snap.levels_requested,
            "bids_json": json.dumps(bids),
            "asks_json": json.dumps(asks),
            "best_bid": best_bid,
            "best_ask": best_ask,
            "spread_bps": _spread_bps(bids, asks),
            "bid_depth_notional_1": _depth_notional(bids, 1),
            "ask_depth_notional_1": _depth_notional(asks, 1),
            "bid_depth_notional_5": _depth_notional(bids, 5),
            "ask_depth_notional_5": _depth_notional(asks, 5),
            "bid_depth_notional_10": _depth_notional(bids, 10),
            "ask_depth_notional_10": _depth_notional(asks, 10),
            "raw_payload_json": json.dumps(snap.raw_payload),
            "parse_status": getattr(snap, "parse_status", "ok"),
            "parse_error": getattr(snap, "parse_error", None),
            "depth_source": getattr(snap, "depth_source", "l2_orderbook"),
        })
    if not rows:
        return 0
    with Session(engine) as session:
        inserted = _insert_ignore(session, RawOrderbookSnapshotRow, rows)
        session.commit()
    return inserted


def fetch_latest_orderbook_snapshots(
    db_url: str,
    exchange: str | None = None,
    canonical_symbol: str | None = None,
    venue_symbol: str | None = None,
    limit: int = 50,
) -> list[dict]:
    """Return the most recent orderbook snapshots, optionally filtered."""
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(RawOrderbookSnapshotRow)
            .order_by(RawOrderbookSnapshotRow.ts.desc())
        )
        if exchange:
            stmt = stmt.where(RawOrderbookSnapshotRow.exchange == exchange)
        if canonical_symbol:
            stmt = stmt.where(RawOrderbookSnapshotRow.canonical_symbol == canonical_symbol)
        if venue_symbol:
            stmt = stmt.where(RawOrderbookSnapshotRow.venue_symbol == venue_symbol)
        stmt = stmt.limit(limit)
        rows = session.execute(stmt).scalars().all()
    return [
        {
            "id": r.id,
            "ts": r.ts,
            "exchange": r.exchange,
            "venue_symbol": r.venue_symbol,
            "canonical_symbol": r.canonical_symbol,
            "levels_requested": r.levels_requested,
            "best_bid": r.best_bid,
            "best_ask": r.best_ask,
            "spread_bps": r.spread_bps,
            "bid_depth_notional_1": r.bid_depth_notional_1,
            "ask_depth_notional_1": r.ask_depth_notional_1,
            "bid_depth_notional_5": r.bid_depth_notional_5,
            "ask_depth_notional_5": r.ask_depth_notional_5,
            "bid_depth_notional_10": r.bid_depth_notional_10,
            "ask_depth_notional_10": r.ask_depth_notional_10,
            "bids_json": r.bids_json,
            "asks_json": r.asks_json,
            "parse_status": getattr(r, "parse_status", "ok"),
            "parse_error": getattr(r, "parse_error", None),
            "depth_source": getattr(r, "depth_source", "l2_orderbook"),
        }
        for r in rows
    ]


def fetch_stored_orderbook_snap(
    db_url: str,
    exchange: str,
    venue_symbol: str,
) -> "RawOrderbookSnapshot | None":
    """Return the most recent *successful* stored snapshot for the given
    exchange + venue_symbol as a :class:`~funding_sim_lab.ingestion.types.RawOrderbookSnapshot`,
    or ``None`` if no suitable row exists.

    Only rows with ``parse_status = 'ok'`` are considered so that stale
    error snapshots are never returned as reusable depth data.
    """
    import json as _json

    from funding_sim_lab.ingestion.types import RawOrderbookSnapshot

    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(RawOrderbookSnapshotRow)
            .where(RawOrderbookSnapshotRow.exchange == exchange)
            .where(RawOrderbookSnapshotRow.venue_symbol == venue_symbol)
            .where(RawOrderbookSnapshotRow.parse_status == "ok")
            .order_by(RawOrderbookSnapshotRow.ts.desc())
            .limit(1)
        )
        row = session.execute(stmt).scalars().first()
    if row is None:
        return None
    try:
        bids = _json.loads(row.bids_json or "[]")
        asks = _json.loads(row.asks_json or "[]")
    except Exception:
        return None
    return RawOrderbookSnapshot(
        exchange=row.exchange,
        venue_symbol=row.venue_symbol,
        ts=row.ts,
        bids=bids,
        asks=asks,
        levels_requested=row.levels_requested or 10,
        parse_status=getattr(row, "parse_status", "ok"),
        parse_error=getattr(row, "parse_error", None),
        depth_source=getattr(row, "depth_source", "l2_orderbook"),
        raw_payload={},
    )


# ---------- tail opportunity helpers ----------


def _pct(values: list[float], p: float) -> float | None:
    """Linear-interpolation percentile (matches numpy default)."""
    if not values:
        return None
    s = sorted(values)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (idx - lo) * (s[hi] - s[lo]), 6)


def _top_k_avg(values: list[float], k: int = 10) -> float | None:
    """Average of the top-k values (highest net_pnl)."""
    if not values:
        return None
    top = sorted(values, reverse=True)[:k]
    return round(sum(top) / len(top), 6)


def _positive_rate(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(1 for v in values if v > 0) / len(values), 6)


def _load_columns(
    session,
    group_cols: list,
    extra_filter=None,
) -> dict[tuple, dict[str, list[float]]]:
    """Load funding_edge_bps and label_net_pnl_2_cycles grouped by *group_cols*.

    Returns ``{group_key: {"edge": [...], "pnl": [...]}}``.
    """
    stmt = select(
        *group_cols,
        TrainingSampleRow.funding_edge_bps,
        TrainingSampleRow.label_net_pnl_2_cycles,
    )
    if extra_filter is not None:
        stmt = stmt.where(extra_filter)
    rows = session.execute(stmt).all()

    groups: dict[tuple, dict[str, list[float]]] = {}
    n_cols = len(group_cols)
    for row in rows:
        key = tuple(row[:n_cols])
        acc = groups.setdefault(key, {"edge": [], "pnl": []})
        edge_val = row[n_cols]
        pnl_val = row[n_cols + 1]
        if edge_val is not None:
            acc["edge"].append(float(edge_val))
        if pnl_val is not None:
            acc["pnl"].append(float(pnl_val))
    return groups


def _build_tail_record(key_dict: dict, edge: list[float], pnl: list[float]) -> dict:
    """Compute all tail metrics for one group and return a merged dict."""
    return {
        **key_dict,
        "sample_count": len(edge) or len(pnl),
        "max_funding_edge_bps": round(max(edge), 6) if edge else None,
        "p99_funding_edge_bps": _pct(edge, 99),
        "p95_funding_edge_bps": _pct(edge, 95),
        "max_label_net_pnl_2_cycles": round(max(pnl), 6) if pnl else None,
        "p99_label_net_pnl_2_cycles": _pct(pnl, 99),
        "p95_label_net_pnl_2_cycles": _pct(pnl, 95),
        "positive_label_rate": _positive_rate(pnl),
        "top10_avg_pnl": _top_k_avg(pnl, 10),
    }


def by_symbol_tail_stats(
    db_url: str,
    sort_by: str = "p99_label_net_pnl_2_cycles",
    limit: int = 50,
) -> list[dict]:
    """Return per-symbol tail statistics from ``training_samples``.

    Each row contains:
    ``symbol``, ``sample_count``, ``max/p99/p95_funding_edge_bps``,
    ``max/p99/p95_label_net_pnl_2_cycles``, ``positive_label_rate``,
    ``top10_avg_pnl``.

    Sorted descending by *sort_by* (default: p99_label_net_pnl_2_cycles).
    """
    engine = _engine(db_url)
    with Session(engine) as session:
        groups = _load_columns(session, [TrainingSampleRow.canonical_symbol])

    records = [
        _build_tail_record({"symbol": key[0]}, v["edge"], v["pnl"])
        for key, v in groups.items()
    ]
    records.sort(key=lambda r: (r.get(sort_by) or -1e9), reverse=True)
    return records[:limit]


def by_pair_tail_stats(
    db_url: str,
    sort_by: str = "p99_label_net_pnl_2_cycles",
    limit: int = 50,
) -> list[dict]:
    """Return per-exchange-pair tail statistics.

    Each row contains:
    ``long_exchange``, ``short_exchange``, ``sample_count``,
    ``max/p99/p95_funding_edge_bps``, ``max/p99/p95_label_net_pnl_2_cycles``,
    ``positive_label_rate``, ``top10_avg_pnl``.

    Sorted descending by *sort_by*.
    """
    engine = _engine(db_url)
    with Session(engine) as session:
        groups = _load_columns(
            session,
            [TrainingSampleRow.long_exchange, TrainingSampleRow.short_exchange],
        )

    records = [
        _build_tail_record(
            {"long_exchange": key[0], "short_exchange": key[1]}, v["edge"], v["pnl"]
        )
        for key, v in groups.items()
    ]
    records.sort(key=lambda r: (r.get(sort_by) or -1e9), reverse=True)
    return records[:limit]


def by_symbol_pair_tail_stats(
    db_url: str,
    sort_by: str = "p99_label_net_pnl_2_cycles",
    limit: int = 100,
) -> list[dict]:
    """Return per-(symbol, exchange-pair) tail statistics.

    Each row contains:
    ``symbol``, ``long_exchange``, ``short_exchange``, ``sample_count``,
    ``max/p99/p95_funding_edge_bps``, ``max/p99/p95_label_net_pnl_2_cycles``,
    ``positive_label_rate``, ``top10_avg_pnl``.

    Sorted descending by *sort_by* (default: p99_label_net_pnl_2_cycles).
    """
    engine = _engine(db_url)
    with Session(engine) as session:
        groups = _load_columns(
            session,
            [
                TrainingSampleRow.canonical_symbol,
                TrainingSampleRow.long_exchange,
                TrainingSampleRow.short_exchange,
            ],
        )

    records = [
        _build_tail_record(
            {
                "symbol": key[0],
                "long_exchange": key[1],
                "short_exchange": key[2],
            },
            v["edge"],
            v["pnl"],
        )
        for key, v in groups.items()
    ]
    records.sort(key=lambda r: (r.get(sort_by) or -1e9), reverse=True)
    return records[:limit]


def build_shortlist(
    db_url: str,
    top_k: int = 10,
) -> dict:
    """Build a shortlist of highest-opportunity symbol/pair/symbol+pair combos.

    Uses ``p99_label_net_pnl_2_cycles`` as the primary signal to avoid
    single-outlier distortion from ``max_*``.

    Returns a dict with keys:
    ``top_symbols``, ``top_pairs``, ``top_symbol_pairs``, each a list of
    ``top_k`` records sorted descending by p99 pnl.
    """
    sym = by_symbol_tail_stats(db_url, sort_by="p99_label_net_pnl_2_cycles", limit=top_k)
    pairs = by_pair_tail_stats(db_url, sort_by="p99_label_net_pnl_2_cycles", limit=top_k)
    sym_pairs = by_symbol_pair_tail_stats(
        db_url, sort_by="p99_label_net_pnl_2_cycles", limit=top_k
    )
    return {
        "sort_by": "p99_label_net_pnl_2_cycles",
        "top_symbols": sym,
        "top_pairs": pairs,
        "top_symbol_pairs": sym_pairs,
    }


# ---------- opportunity snapshots ----------

from funding_sim_lab.storage.schema import OpportunitySnapshotRow


def insert_opportunity_snapshots(db_url: str, rows: list[dict]) -> int:
    """Insert opportunity snapshot rows.  No dedup key — every poll-cycle row
    is kept as a distinct time series point."""
    if not rows:
        return 0
    engine = _engine(db_url)
    with Session(engine) as session:
        for row in rows:
            session.add(OpportunitySnapshotRow(**row))
        session.commit()
        return len(rows)


def fetch_opportunity_snapshots(
    db_url: str,
    symbol: str | None = None,
    long_exchange: str | None = None,
    short_exchange: str | None = None,
    pair: str | None = None,         # "bybit:bitunix" shorthand
    only_feasible: bool = False,
    run_id: str | None = None,
    limit: int = 100,
) -> list[dict]:
    """Return recent opportunity snapshot rows, newest-first."""
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = select(OpportunitySnapshotRow).order_by(
            OpportunitySnapshotRow.ts.desc(), OpportunitySnapshotRow.id.desc()
        )
        if symbol:
            stmt = stmt.where(OpportunitySnapshotRow.canonical_symbol == symbol.upper())
        if pair:
            lo, sh = pair.split(":", 1)
            stmt = stmt.where(OpportunitySnapshotRow.long_exchange == lo.lower())
            stmt = stmt.where(OpportunitySnapshotRow.short_exchange == sh.lower())
        else:
            if long_exchange:
                stmt = stmt.where(OpportunitySnapshotRow.long_exchange == long_exchange.lower())
            if short_exchange:
                stmt = stmt.where(OpportunitySnapshotRow.short_exchange == short_exchange.lower())
        if only_feasible:
            stmt = stmt.where(OpportunitySnapshotRow.depth_feasible.is_(True))
        if run_id:
            stmt = stmt.where(OpportunitySnapshotRow.run_id == run_id)
        stmt = stmt.limit(limit)
        rows = session.execute(stmt).scalars().all()
    return [_opp_row_to_dict(r) for r in rows]


def latest_opportunity_run_id(db_url: str) -> str | None:
    """Return the ``run_id`` of the most recent opportunity_snapshots row."""
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(OpportunitySnapshotRow.run_id)
            .order_by(OpportunitySnapshotRow.ts.desc(), OpportunitySnapshotRow.id.desc())
            .limit(1)
        )
        row = session.execute(stmt).first()
    return row[0] if row else None


def fetch_recent_opportunity_snapshot_runs(db_url: str, limit: int = 20) -> list[dict]:
    """Return recent ``opportunity_snapshots`` runs newest-first.

    Each entry is ``{"run_id": str, "max_ts": str, "row_count": int}``.
    """
    from sqlalchemy import func

    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(
                OpportunitySnapshotRow.run_id,
                func.max(OpportunitySnapshotRow.ts).label("max_ts"),
                func.count(OpportunitySnapshotRow.id).label("row_count"),
            )
            .group_by(OpportunitySnapshotRow.run_id)
            .order_by(func.max(OpportunitySnapshotRow.ts).desc())
            .limit(limit)
        )
        rows = session.execute(stmt).all()
    return [
        {"run_id": r[0], "max_ts": r[1], "row_count": int(r[2])}
        for r in rows
    ]


def fetch_opportunity_snapshots_by_run_ids(
    db_url: str,
    run_ids: list[str],
    limit: int = 50000,
) -> list[dict]:
    """Return all opportunity_snapshots rows whose ``run_id`` is in ``run_ids``."""
    if not run_ids:
        return []
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(OpportunitySnapshotRow)
            .where(OpportunitySnapshotRow.run_id.in_(list(run_ids)))
            .order_by(OpportunitySnapshotRow.ts.desc(), OpportunitySnapshotRow.id.desc())
            .limit(limit)
        )
        rows = session.execute(stmt).scalars().all()
    return [_opp_row_to_dict(r) for r in rows]


def fetch_signal_events_by_run_ids(
    db_url: str,
    run_ids: list[str],
    limit: int = 50000,
) -> list[dict]:
    """Return all signal_events rows whose ``source_run_id`` is in ``run_ids``."""
    if not run_ids:
        return []
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(SignalEventRow)
            .where(SignalEventRow.source_run_id.in_(list(run_ids)))
            .order_by(SignalEventRow.ts.desc(), SignalEventRow.id.desc())
            .limit(limit)
        )
        rows = session.execute(stmt).scalars().all()
    return [_signal_row_to_dict(r) for r in rows]


def _opp_row_to_dict(r: OpportunitySnapshotRow) -> dict:
    return {
        "id": r.id,
        "ts": r.ts,
        "run_id": r.run_id,
        "canonical_symbol": r.canonical_symbol,
        "long_exchange": r.long_exchange,
        "short_exchange": r.short_exchange,
        "funding_edge_bps": r.funding_edge_bps,
        "historical_p99_label_net_pnl_2c": r.historical_p99_label_net_pnl_2c,
        "depth_feasible": bool(r.depth_feasible),
        "depth_adjusted_pnl_bps": r.depth_adjusted_pnl_bps,
        "total_entry_cost_bps": r.total_entry_cost_bps,
        "notional": r.notional,
        "long_levels_consumed": r.long_levels_consumed,
        "short_levels_consumed": r.short_levels_consumed,
        "long_depth_top5_notional": r.long_depth_top5_notional,
        "short_depth_top5_notional": r.short_depth_top5_notional,
        "infeasibility_reason": r.infeasibility_reason,
        "quality_tier": r.quality_tier,
        "pool_score": getattr(r, "pool_score", None),
        "opportunity_score": getattr(r, "opportunity_score", None),
        "pool_pass": (
            bool(r.pool_pass) if getattr(r, "pool_pass", None) is not None else None
        ),
        "opportunity_pass": (
            bool(r.opportunity_pass)
            if getattr(r, "opportunity_pass", None) is not None
            else None
        ),
        "pool_filter_reasons_json": getattr(r, "pool_filter_reasons_json", None),
        "opportunity_filter_reasons_json": getattr(
            r, "opportunity_filter_reasons_json", None
        ),
        "pool_score_components_json": getattr(r, "pool_score_components_json", None),
        "opportunity_score_components_json": getattr(
            r, "opportunity_score_components_json", None
        ),
        "missing_flags_json": getattr(r, "missing_flags_json", None),
        "raw_context_json": r.raw_context_json,
    }


def opportunity_report(
    db_url: str,
    symbol: str | None = None,
    pair: str | None = None,
) -> dict:
    """Aggregate statistics over opportunity_snapshots.

    Returns per (symbol, long_exchange, short_exchange) group:
    - total_snapshots
    - feasible_count
    - feasible_rate
    - tier_a_count / tier_b_count / tier_c_count
    - best_depth_adjusted_pnl_bps
    - median / p95 / p99 depth_adjusted_pnl_bps (feasible only)
    - max_consecutive_feasible
    - max_consecutive_pnl_positive (depth_adjusted_pnl_bps > 0)
    - max_consecutive_pnl_b (depth_adjusted_pnl_bps > 25)
    """
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = select(OpportunitySnapshotRow).order_by(
            OpportunitySnapshotRow.canonical_symbol,
            OpportunitySnapshotRow.long_exchange,
            OpportunitySnapshotRow.short_exchange,
            OpportunitySnapshotRow.ts,
        )
        if symbol:
            stmt = stmt.where(OpportunitySnapshotRow.canonical_symbol == symbol.upper())
        if pair:
            lo, sh = pair.split(":", 1)
            stmt = stmt.where(OpportunitySnapshotRow.long_exchange == lo.lower())
            stmt = stmt.where(OpportunitySnapshotRow.short_exchange == sh.lower())
        rows = session.execute(stmt).scalars().all()

    # Group into (symbol, long_ex, short_ex) → list[row]
    groups: dict[tuple[str, str, str], list] = {}
    for r in rows:
        key = (r.canonical_symbol, r.long_exchange, r.short_exchange)
        groups.setdefault(key, []).append(r)

    def _pct(vals: list[float], p: float) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        idx = (p / 100) * (len(s) - 1)
        lo = int(idx)
        hi = min(lo + 1, len(s) - 1)
        return round(s[lo] + (idx - lo) * (s[hi] - s[lo]), 4)

    def _max_consecutive(flags: list[bool]) -> int:
        best = cur = 0
        for f in flags:
            cur = cur + 1 if f else 0
            best = max(best, cur)
        return best

    summary = []
    for (sym, le, se), grp in groups.items():
        total = len(grp)
        feasible = [r for r in grp if r.depth_feasible]
        feasible_count = len(feasible)
        tier_a = sum(1 for r in grp if r.quality_tier == "A")
        tier_b = sum(1 for r in grp if r.quality_tier == "B")
        tier_c = sum(1 for r in grp if r.quality_tier == "C")
        pnl_vals_feasible = [
            float(r.depth_adjusted_pnl_bps)
            for r in feasible
            if r.depth_adjusted_pnl_bps is not None
        ]
        best_pnl = round(max(pnl_vals_feasible), 4) if pnl_vals_feasible else None
        feasible_flags = [r.depth_feasible for r in grp]
        positive_flags = [
            (r.depth_adjusted_pnl_bps or 0) > 0 for r in grp
        ]
        tier_b_flags = [
            (r.depth_adjusted_pnl_bps or 0) > 25 for r in grp
        ]
        tier_a_flags = [
            (r.depth_adjusted_pnl_bps or 0) >= 100 for r in grp
        ]
        summary.append({
            "canonical_symbol": sym,
            "long_exchange": le,
            "short_exchange": se,
            "total_snapshots": total,
            "feasible_count": feasible_count,
            "feasible_rate": round(feasible_count / total, 4) if total else 0.0,
            "tier_a_count": tier_a,
            "tier_b_count": tier_b,
            "tier_c_count": tier_c,
            "best_depth_adjusted_pnl_bps": best_pnl,
            "median_pnl_bps": _pct(pnl_vals_feasible, 50),
            "p95_pnl_bps": _pct(pnl_vals_feasible, 95),
            "p99_pnl_bps": _pct(pnl_vals_feasible, 99),
            "max_consecutive_feasible": _max_consecutive(feasible_flags),
            "max_consecutive_pnl_positive": _max_consecutive(positive_flags),
            "max_consecutive_pnl_tier_b": _max_consecutive(tier_b_flags),
            "max_consecutive_pnl_tier_a": _max_consecutive(tier_a_flags),
        })

    # Sort by tier_a_count desc, then tier_b_count, then feasible_rate
    summary.sort(key=lambda r: (r["tier_a_count"], r["tier_b_count"], r["feasible_rate"]), reverse=True)
    total_rows = sum(r["total_snapshots"] for r in summary)
    total_feasible = sum(r["feasible_count"] for r in summary)
    return {
        "total_snapshots": total_rows,
        "total_feasible": total_feasible,
        "by_combo": summary,
    }


# ---------- paper positions ----------

from funding_sim_lab.storage.schema import PaperPositionEventRow, PaperPositionRow


def insert_paper_position(db_url: str, row: dict) -> int:
    """Insert a single paper position row and return its id."""
    engine = _engine(db_url)
    with Session(engine) as session:
        obj = PaperPositionRow(**row)
        session.add(obj)
        session.commit()
        session.refresh(obj)
        return int(obj.id)


def fetch_paper_positions(
    db_url: str,
    status: str | None = None,           # "open" / "closed" / "expired"
    symbol: str | None = None,
    pair: str | None = None,             # "bybit:bitunix"
    limit: int = 100,
) -> list[dict]:
    """Return paper positions newest-first."""
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = select(PaperPositionRow).order_by(
            PaperPositionRow.opened_at.desc(), PaperPositionRow.id.desc()
        )
        if status:
            stmt = stmt.where(PaperPositionRow.status == status)
        if symbol:
            stmt = stmt.where(PaperPositionRow.canonical_symbol == symbol.upper())
        if pair:
            lo, sh = pair.split(":", 1)
            stmt = stmt.where(PaperPositionRow.long_exchange == lo.lower())
            stmt = stmt.where(PaperPositionRow.short_exchange == sh.lower())
        stmt = stmt.limit(limit)
        rows = session.execute(stmt).scalars().all()
    return [_paper_row_to_dict(r) for r in rows]


def fetch_open_paper_positions(db_url: str) -> list[dict]:
    return fetch_paper_positions(db_url, status="open", limit=1000)


def update_paper_position(db_url: str, position_id: int, updates: dict) -> bool:
    """Apply field updates to an existing paper position row."""
    engine = _engine(db_url)
    with Session(engine) as session:
        row = session.get(PaperPositionRow, position_id)
        if row is None:
            return False
        for k, v in updates.items():
            setattr(row, k, v)
        session.commit()
    return True


def insert_paper_position_event(db_url: str, event: dict) -> int:
    """Append an audit event for a paper position."""
    engine = _engine(db_url)
    with Session(engine) as session:
        obj = PaperPositionEventRow(**event)
        session.add(obj)
        session.commit()
        session.refresh(obj)
        return int(obj.id)


def fetch_paper_position_events(db_url: str, position_id: int) -> list[dict]:
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(PaperPositionEventRow)
            .where(PaperPositionEventRow.position_id == position_id)
            .order_by(PaperPositionEventRow.ts)
        )
        rows = session.execute(stmt).scalars().all()
    return [
        {
            "id": r.id,
            "position_id": r.position_id,
            "ts": r.ts,
            "event_type": r.event_type,
            "details_json": r.details_json,
        }
        for r in rows
    ]


def _paper_row_to_dict(r: PaperPositionRow) -> dict:
    return {
        "id": r.id,
        "run_id": r.run_id,
        "opened_at": r.opened_at,
        "closed_at": r.closed_at,
        "canonical_symbol": r.canonical_symbol,
        "long_exchange": r.long_exchange,
        "short_exchange": r.short_exchange,
        "entry_notional": r.entry_notional,
        "entry_quality_tier": r.entry_quality_tier,
        "entry_depth_adjusted_pnl_bps": r.entry_depth_adjusted_pnl_bps,
        "entry_funding_edge_bps": r.entry_funding_edge_bps,
        "entry_total_cost_bps": r.entry_total_cost_bps,
        "entry_context_json": r.entry_context_json,
        "status": r.status,
        "planned_holding_cycles": r.planned_holding_cycles,
        "actual_holding_cycles": r.actual_holding_cycles,
        "realized_funding_pnl_bps": r.realized_funding_pnl_bps,
        "realized_exit_cost_bps": r.realized_exit_cost_bps,
        "realized_net_pnl_bps": r.realized_net_pnl_bps,
        "close_reason": r.close_reason,
        "long_funding_rate_at_open": r.long_funding_rate_at_open,
        "short_funding_rate_at_open": r.short_funding_rate_at_open,
        "funding_interval_hours": r.funding_interval_hours,
        "expected_next_funding_at": r.expected_next_funding_at,
        "opportunity_snapshot_id": r.opportunity_snapshot_id,
    }


def paper_position_report(
    db_url: str,
    symbol: str | None = None,
    pair: str | None = None,
) -> dict:
    """Aggregate report over paper positions (all statuses).

    Returns:
      total, open_count, closed_count, expired_count,
      win_rate, avg/median/p95 realized_net_pnl_bps,
      by_combo breakdown,
      pnl_delta stats (entry_expected vs realized)
    """
    all_rows = fetch_paper_positions(db_url, limit=10000)
    if symbol:
        all_rows = [r for r in all_rows if r["canonical_symbol"] == symbol.upper()]
    if pair:
        lo, sh = pair.split(":", 1)
        all_rows = [
            r for r in all_rows
            if r["long_exchange"] == lo.lower() and r["short_exchange"] == sh.lower()
        ]

    def _pct(vals: list[float], p: float) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        idx = (p / 100) * (len(s) - 1)
        lo_i = int(idx)
        hi_i = min(lo_i + 1, len(s) - 1)
        return round(s[lo_i] + (idx - lo_i) * (s[hi_i] - s[lo_i]), 4)

    total = len(all_rows)
    open_count = sum(1 for r in all_rows if r["status"] == "open")
    closed_rows = [r for r in all_rows if r["status"] == "closed"]
    expired_count = sum(1 for r in all_rows if r["status"] == "expired")

    closed_pnl = [
        float(r["realized_net_pnl_bps"])
        for r in closed_rows
        if r["realized_net_pnl_bps"] is not None
    ]
    win_count = sum(1 for v in closed_pnl if v > 0)
    win_rate = round(win_count / len(closed_pnl), 4) if closed_pnl else None

    # entry expected vs realized delta
    deltas = [
        float(r["realized_net_pnl_bps"]) - float(r["entry_depth_adjusted_pnl_bps"])
        for r in closed_rows
        if r["realized_net_pnl_bps"] is not None and r["entry_depth_adjusted_pnl_bps"] is not None
    ]
    avg_delta = round(sum(deltas) / len(deltas), 4) if deltas else None

    # per-combo breakdown
    groups: dict[tuple, list] = {}
    for r in all_rows:
        k = (r["canonical_symbol"], r["long_exchange"], r["short_exchange"])
        groups.setdefault(k, []).append(r)

    by_combo = []
    for (sym, le, se), grp in groups.items():
        c_pnl = [
            float(r["realized_net_pnl_bps"]) for r in grp
            if r["status"] == "closed" and r["realized_net_pnl_bps"] is not None
        ]
        by_combo.append({
            "canonical_symbol": sym,
            "long_exchange": le,
            "short_exchange": se,
            "total": len(grp),
            "open_count": sum(1 for r in grp if r["status"] == "open"),
            "closed_count": sum(1 for r in grp if r["status"] == "closed"),
            "win_count": sum(1 for v in c_pnl if v > 0),
            "win_rate": round(sum(1 for v in c_pnl if v > 0) / len(c_pnl), 4) if c_pnl else None,
            "best_pnl_bps": round(max(c_pnl), 4) if c_pnl else None,
            "avg_pnl_bps": round(sum(c_pnl) / len(c_pnl), 4) if c_pnl else None,
            "median_pnl_bps": _pct(c_pnl, 50),
            "p95_pnl_bps": _pct(c_pnl, 95),
            "avg_entry_expected_pnl_bps": round(
                sum(float(r["entry_depth_adjusted_pnl_bps"]) for r in grp if r["entry_depth_adjusted_pnl_bps"] is not None)
                / max(1, sum(1 for r in grp if r["entry_depth_adjusted_pnl_bps"] is not None)),
                4,
            ),
        })
    by_combo.sort(key=lambda r: (r["win_count"], r.get("avg_pnl_bps") or -9999), reverse=True)

    return {
        "total": total,
        "open_count": open_count,
        "closed_count": len(closed_rows),
        "expired_count": expired_count,
        "win_rate": win_rate,
        "avg_realized_net_pnl_bps": round(sum(closed_pnl) / len(closed_pnl), 4) if closed_pnl else None,
        "median_realized_net_pnl_bps": _pct(closed_pnl, 50),
        "p95_realized_net_pnl_bps": _pct(closed_pnl, 95),
        "avg_entry_vs_realized_delta_bps": avg_delta,
        "by_combo": by_combo,
    }


# ---------- signal events ----------

from funding_sim_lab.storage.schema import SignalEventRow


def insert_signal_event(db_url: str, row: dict) -> int:
    """Insert one signal event row and return its id."""
    engine = _engine(db_url)
    with Session(engine) as session:
        obj = SignalEventRow(**row)
        session.add(obj)
        session.commit()
        session.refresh(obj)
        return int(obj.id)


def signal_event_exists(
    db_url: str,
    source_run_id: str,
    canonical_symbol: str,
    long_exchange: str,
    short_exchange: str,
    signal_type: str,
) -> bool:
    """Return True if a matching (source_run_id, symbol, pair, type) signal exists.

    Used for idempotent generation in :func:`generate_signal_events_from_snapshots`.
    """
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(SignalEventRow.id)
            .where(SignalEventRow.source_run_id == source_run_id)
            .where(SignalEventRow.canonical_symbol == canonical_symbol)
            .where(SignalEventRow.long_exchange == long_exchange)
            .where(SignalEventRow.short_exchange == short_exchange)
            .where(SignalEventRow.signal_type == signal_type)
            .limit(1)
        )
        row = session.execute(stmt).first()
    return row is not None


def fetch_signal_events(
    db_url: str,
    signal_type: str | None = None,
    symbol: str | None = None,
    pair: str | None = None,          # "bybit:bitunix"
    delivery_status: str | None = None,
    limit: int = 100,
) -> list[dict]:
    """Return signal events newest-first."""
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = select(SignalEventRow).order_by(
            SignalEventRow.ts.desc(), SignalEventRow.id.desc()
        )
        if signal_type:
            stmt = stmt.where(SignalEventRow.signal_type == signal_type)
        if symbol:
            stmt = stmt.where(SignalEventRow.canonical_symbol == symbol.upper())
        if pair:
            lo, sh = pair.split(":", 1)
            stmt = stmt.where(SignalEventRow.long_exchange == lo.lower())
            stmt = stmt.where(SignalEventRow.short_exchange == sh.lower())
        if delivery_status:
            stmt = stmt.where(SignalEventRow.delivery_status == delivery_status)
        stmt = stmt.limit(limit)
        rows = session.execute(stmt).scalars().all()
    return [_signal_row_to_dict(r) for r in rows]


def update_signal_event(db_url: str, signal_id: int, updates: dict) -> bool:
    """Apply field updates to an existing signal event (e.g. delivery_status)."""
    engine = _engine(db_url)
    with Session(engine) as session:
        row = session.get(SignalEventRow, signal_id)
        if row is None:
            return False
        for k, v in updates.items():
            setattr(row, k, v)
        session.commit()
    return True


def _signal_row_to_dict(r: SignalEventRow) -> dict:
    return {
        "id": r.id,
        "ts": r.ts,
        "source_run_id": r.source_run_id,
        "canonical_symbol": r.canonical_symbol,
        "long_exchange": r.long_exchange,
        "short_exchange": r.short_exchange,
        "quality_tier": r.quality_tier,
        "funding_edge_bps": r.funding_edge_bps,
        "depth_adjusted_pnl_bps": r.depth_adjusted_pnl_bps,
        "total_entry_cost_bps": r.total_entry_cost_bps,
        "notional": r.notional,
        "depth_feasible": bool(r.depth_feasible),
        "expected_next_funding_at": r.expected_next_funding_at,
        "signal_type": r.signal_type,
        "signal_reason": r.signal_reason,
        "delivery_status": r.delivery_status,
        "sinks_json": r.sinks_json,
        "paper_position_id": r.paper_position_id,
        "payload_json": r.payload_json,
    }


def signal_report(
    db_url: str,
    symbol: str | None = None,
    pair: str | None = None,
) -> dict:
    """Aggregate report over signal_events.

    Returns:
      total, tier_a_count, tier_b_count,
      delivery stats,
      by_combo breakdown (with signal count and paper PnL alignment),
      signals_with_positive_paper_result
    """
    all_rows = fetch_signal_events(db_url, limit=10000)
    if symbol:
        all_rows = [r for r in all_rows if r["canonical_symbol"] == symbol.upper()]
    if pair:
        lo, sh = pair.split(":", 1)
        all_rows = [
            r for r in all_rows
            if r["long_exchange"] == lo.lower() and r["short_exchange"] == sh.lower()
        ]

    total = len(all_rows)
    tier_a = sum(1 for r in all_rows if r["signal_type"] == "tier_a_opportunity")
    tier_b = sum(1 for r in all_rows if r["signal_type"] == "tier_b_opportunity")
    delivered = sum(1 for r in all_rows if r["delivery_status"] == "delivered")
    failed = sum(1 for r in all_rows if r["delivery_status"] == "failed")
    skipped = sum(1 for r in all_rows if r["delivery_status"] == "skipped")

    # per-combo breakdown
    groups: dict[tuple, list] = {}
    for r in all_rows:
        k = (r["canonical_symbol"], r["long_exchange"], r["short_exchange"])
        groups.setdefault(k, []).append(r)

    # Check which signals have associated paper positions with positive PnL
    # We need to join with paper_positions — fetch them separately
    all_paper = fetch_paper_positions(db_url, limit=10000)
    paper_by_id = {p["id"]: p for p in all_paper}

    signals_with_positive_paper = 0
    signals_with_paper_linked = 0
    for r in all_rows:
        pid = r.get("paper_position_id")
        if pid is not None:
            signals_with_paper_linked += 1
            pp = paper_by_id.get(pid)
            if pp and pp.get("realized_net_pnl_bps") is not None and float(pp["realized_net_pnl_bps"]) > 0:
                signals_with_positive_paper += 1

    by_combo = []
    for (sym, le, se), grp in groups.items():
        ta = sum(1 for r in grp if r["signal_type"] == "tier_a_opportunity")
        tb = sum(1 for r in grp if r["signal_type"] == "tier_b_opportunity")
        linked = [
            r for r in grp
            if r.get("paper_position_id") is not None
            and paper_by_id.get(r["paper_position_id"]) is not None
            and paper_by_id[r["paper_position_id"]].get("realized_net_pnl_bps") is not None
        ]
        linked_pnl = [float(paper_by_id[r["paper_position_id"]]["realized_net_pnl_bps"]) for r in linked]
        by_combo.append({
            "canonical_symbol": sym,
            "long_exchange": le,
            "short_exchange": se,
            "total_signals": len(grp),
            "tier_a_count": ta,
            "tier_b_count": tb,
            "avg_depth_adjusted_pnl_bps": round(
                sum(float(r["depth_adjusted_pnl_bps"]) for r in grp if r["depth_adjusted_pnl_bps"] is not None)
                / max(1, sum(1 for r in grp if r["depth_adjusted_pnl_bps"] is not None)), 4
            ) if any(r["depth_adjusted_pnl_bps"] is not None for r in grp) else None,
            "paper_positions_linked": len(linked),
            "avg_paper_pnl_bps": round(sum(linked_pnl) / len(linked_pnl), 4) if linked_pnl else None,
            "paper_win_rate": round(sum(1 for v in linked_pnl if v > 0) / len(linked_pnl), 4) if linked_pnl else None,
        })
    by_combo.sort(key=lambda r: r["total_signals"], reverse=True)

    return {
        "total_signals": total,
        "tier_a_count": tier_a,
        "tier_b_count": tier_b,
        "delivered": delivered,
        "failed": failed,
        "skipped": skipped,
        "signals_with_paper_linked": signals_with_paper_linked,
        "signals_with_positive_paper_result": signals_with_positive_paper,
        "by_combo": by_combo,
    }


# ---------- signal decisions ----------

from funding_sim_lab.storage.schema import SignalDecisionRow


def insert_signal_decision(db_url: str, row: dict) -> int:
    """Insert a new signal decision record; return its id."""
    engine = _engine(db_url)
    with Session(engine) as session:
        obj = SignalDecisionRow(**row)
        session.add(obj)
        session.commit()
        session.refresh(obj)
        return int(obj.id)


def fetch_signal_decisions(
    db_url: str,
    signal_event_id: int | None = None,
    decision_status: str | None = None,
    operator: str | None = None,
    limit: int = 200,
) -> list[dict]:
    """Return signal decision rows newest-first."""
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = select(SignalDecisionRow).order_by(
            SignalDecisionRow.created_at.desc(), SignalDecisionRow.id.desc()
        )
        if signal_event_id is not None:
            stmt = stmt.where(SignalDecisionRow.signal_event_id == signal_event_id)
        if decision_status:
            stmt = stmt.where(SignalDecisionRow.decision_status == decision_status)
        if operator:
            stmt = stmt.where(SignalDecisionRow.operator == operator)
        stmt = stmt.limit(limit)
        rows = session.execute(stmt).scalars().all()
    return [_decision_row_to_dict(r) for r in rows]


def get_latest_signal_decision(db_url: str, signal_event_id: int) -> dict | None:
    """Return the most-recent decision for a signal, or None."""
    rows = fetch_signal_decisions(db_url, signal_event_id=signal_event_id, limit=1)
    return rows[0] if rows else None


def update_signal_decision(db_url: str, decision_id: int, updates: dict) -> bool:
    """Update fields on an existing signal_decisions row."""
    engine = _engine(db_url)
    with Session(engine) as session:
        row = session.get(SignalDecisionRow, decision_id)
        if row is None:
            return False
        for k, v in updates.items():
            setattr(row, k, v)
        session.commit()
    return True


def _decision_row_to_dict(r: SignalDecisionRow) -> dict:
    return {
        "id": r.id,
        "signal_event_id": r.signal_event_id,
        "decision_status": r.decision_status,
        "decision_reason": r.decision_reason,
        "operator": r.operator,
        "created_at": r.created_at,
        "updated_at": r.updated_at,
    }


def fetch_pending_signal_decisions(
    db_url: str,
    symbol: str | None = None,
    pair: str | None = None,
    limit: int = 100,
) -> list[dict]:
    """Return signal events whose latest decision has status 'new',
    enriched with signal event metadata, sorted by tier then pnl.
    """
    # Fetch ALL decisions so we can find the latest per signal
    all_decs = fetch_signal_decisions(db_url, limit=50000)

    # Keep only the latest decision per signal_event_id
    # fetch_signal_decisions returns newest-first, so first occurrence wins
    latest_dec: dict[int, dict] = {}
    for d in all_decs:
        sid = d["signal_event_id"]
        if sid not in latest_dec:
            latest_dec[sid] = d

    # Filter to only 'new' status
    new_decs = [d for d in latest_dec.values() if d["decision_status"] == "new"]

    if not new_decs:
        return []

    # Enrich with signal event data
    engine = _engine(db_url)
    from funding_sim_lab.storage.schema import SignalEventRow

    result: list[dict] = []
    for dec in new_decs:
        with Session(engine) as session:
            sig = session.get(SignalEventRow, dec["signal_event_id"])
            if sig is None:
                continue
            sig_dict = _signal_row_to_dict(sig)

        # Apply symbol/pair filters
        if symbol and sig_dict["canonical_symbol"] != symbol.upper():
            continue
        if pair:
            lo, sh = pair.split(":", 1)
            if sig_dict["long_exchange"] != lo.lower() or sig_dict["short_exchange"] != sh.lower():
                continue

        result.append({**dec, "signal": sig_dict})

    # Sort: tier A first, then by depth_adjusted_pnl_bps desc
    tier_order = {"A": 0, "B": 1}
    result.sort(
        key=lambda r: (
            tier_order.get(r["signal"]["quality_tier"], 99),
            -(r["signal"]["depth_adjusted_pnl_bps"] or 0),
        )
    )
    return result[:limit]


def signal_decision_report(
    db_url: str,
    symbol: str | None = None,
    pair: str | None = None,
) -> dict:
    """Aggregate report over signal_decisions joined with signal_events and paper_positions.

    Returns:
      total_signals, total_decisions, status breakdown,
      approved_with_positive_paper, rejected_with_positive_paper,
      by_combo, by_tier
    """
    all_sigs = fetch_signal_events(db_url, limit=10000)
    if symbol:
        all_sigs = [s for s in all_sigs if s["canonical_symbol"] == symbol.upper()]
    if pair:
        lo, sh = pair.split(":", 1)
        all_sigs = [
            s for s in all_sigs
            if s["long_exchange"] == lo.lower() and s["short_exchange"] == sh.lower()
        ]

    sig_ids = {s["id"] for s in all_sigs}
    sig_by_id = {s["id"]: s for s in all_sigs}

    all_decs = fetch_signal_decisions(db_url, limit=50000)
    # Keep only decisions that relate to signals in scope
    all_decs = [d for d in all_decs if d["signal_event_id"] in sig_ids]

    # Latest decision per signal
    latest_dec: dict[int, dict] = {}
    for d in reversed(all_decs):  # reversed so last wins
        latest_dec[d["signal_event_id"]] = d

    statuses = ["new", "acknowledged", "approved", "rejected", "executed", "expired"]
    status_counts = {s: 0 for s in statuses}
    for d in latest_dec.values():
        status_counts[d["decision_status"]] = status_counts.get(d["decision_status"], 0) + 1

    # Paper positions for PnL alignment
    all_paper = fetch_paper_positions(db_url, limit=10000)
    paper_by_id = {p["id"]: p for p in all_paper}

    approved_with_positive_paper = 0
    rejected_with_positive_paper = 0
    for sig_id, dec in latest_dec.items():
        sig = sig_by_id.get(sig_id, {})
        pid = sig.get("paper_position_id")
        if pid is None:
            continue
        pp = paper_by_id.get(pid)
        if pp is None:
            continue
        pnl = pp.get("realized_net_pnl_bps")
        if pnl is None:
            continue
        positive = float(pnl) > 0
        if dec["decision_status"] in ("approved", "executed") and positive:
            approved_with_positive_paper += 1
        if dec["decision_status"] == "rejected" and positive:
            rejected_with_positive_paper += 1

    # By tier
    tier_groups: dict[str, dict] = {}
    for sig_id, dec in latest_dec.items():
        sig = sig_by_id.get(sig_id, {})
        tier = sig.get("quality_tier", "none")
        if tier not in tier_groups:
            tier_groups[tier] = {"tier": tier, "total": 0, "approved": 0, "rejected": 0, "new": 0}
        tier_groups[tier]["total"] += 1
        st = dec["decision_status"]
        if st in ("approved", "executed"):
            tier_groups[tier]["approved"] += 1
        elif st == "rejected":
            tier_groups[tier]["rejected"] += 1
        elif st in ("new", "acknowledged"):
            tier_groups[tier]["new"] += 1

    # By combo
    combo_groups: dict[tuple, dict] = {}
    for sig_id, dec in latest_dec.items():
        sig = sig_by_id.get(sig_id, {})
        k = (sig.get("canonical_symbol", "?"), sig.get("long_exchange", "?"), sig.get("short_exchange", "?"))
        if k not in combo_groups:
            combo_groups[k] = {"canonical_symbol": k[0], "long_exchange": k[1], "short_exchange": k[2],
                                "total": 0, "approved": 0, "rejected": 0, "new": 0}
        combo_groups[k]["total"] += 1
        st = dec["decision_status"]
        if st in ("approved", "executed"):
            combo_groups[k]["approved"] += 1
        elif st == "rejected":
            combo_groups[k]["rejected"] += 1
        elif st in ("new", "acknowledged"):
            combo_groups[k]["new"] += 1

    by_combo = sorted(combo_groups.values(), key=lambda r: r["approved"], reverse=True)

    return {
        "total_signals": len(all_sigs),
        "total_decisions": len(latest_dec),
        "status_counts": status_counts,
        "approved_with_positive_paper": approved_with_positive_paper,
        "rejected_with_positive_paper": rejected_with_positive_paper,
        "by_tier": sorted(tier_groups.values(), key=lambda r: r["approved"], reverse=True),
        "by_combo": by_combo,
    }


# ---------------------------------------------------------------------------
# candidate_decisions  (Phase A – policy layer)
# ---------------------------------------------------------------------------

from funding_sim_lab.storage.schema import CandidateDecisionRow, SimulationTickRow


def insert_candidate_decision(db_url: str, row: dict) -> int:
    """Insert one candidate_decision row and return the new id."""
    engine = _engine(db_url)
    with Session(engine) as session:
        obj = CandidateDecisionRow(**row)
        session.add(obj)
        session.commit()
        session.refresh(obj)
        return int(obj.id)


def fetch_candidate_decisions(
    db_url: str,
    symbol: str | None = None,
    policy_name: str | None = None,
    limit: int = 100,
) -> list[dict]:
    """Return candidate_decision rows, newest-first."""
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(CandidateDecisionRow)
            .order_by(CandidateDecisionRow.ts.desc(), CandidateDecisionRow.id.desc())
        )
        if symbol:
            stmt = stmt.where(CandidateDecisionRow.canonical_symbol == symbol.upper())
        if policy_name:
            stmt = stmt.where(CandidateDecisionRow.policy_name == policy_name)
        stmt = stmt.limit(limit)
        rows = session.execute(stmt).scalars().all()
    return [_candidate_row_to_dict(r) for r in rows]


def _candidate_row_to_dict(r: CandidateDecisionRow) -> dict:
    return {
        "id": r.id,
        "ts": r.ts,
        # Prefer canonical names; fall back to legacy names
        "canonical_symbol": r.canonical_symbol or r.symbol,
        "long_exchange": r.long_exchange or r.long_venue,
        "short_exchange": r.short_exchange or r.short_venue,
        "score": r.score,
        "quality_tier": r.quality_tier,
        "recommended_holding_cycles": r.recommended_holding_cycles,
        "recommended_notional": r.recommended_notional,
        "decision_reason_json": r.decision_reason_json or r.rationale_json,
        "policy_name": r.policy_name or r.model_version,
        "policy_version": r.policy_version,
        "depth_feasible": r.depth_feasible,
        "experiment_name": r.experiment_name,
        "run_tag": r.run_tag,
        # Legacy fields (for compatibility with old agent code)
        "symbol": r.symbol,
        "long_venue": r.long_venue,
        "short_venue": r.short_venue,
        "model_version": r.model_version,
        "expected_net_pnl_2_cycles": r.expected_net_pnl_2_cycles,
        "loss_probability": r.loss_probability,
        "rationale_json": r.rationale_json,
    }


# ---------------------------------------------------------------------------
# simulation_ticks  (Phase B – orchestrator)
# ---------------------------------------------------------------------------


def insert_simulation_tick(db_url: str, row: dict) -> int:
    """Insert one simulation_tick row and return the new id."""
    engine = _engine(db_url)
    with Session(engine) as session:
        obj = SimulationTickRow(**row)
        session.add(obj)
        session.commit()
        session.refresh(obj)
        return int(obj.id)


def fetch_simulation_ticks(
    db_url: str,
    limit: int = 50,
) -> list[dict]:
    """Return simulation_tick rows, newest-first."""
    engine = _engine(db_url)
    with Session(engine) as session:
        stmt = (
            select(SimulationTickRow)
            .order_by(SimulationTickRow.ts.desc(), SimulationTickRow.id.desc())
            .limit(limit)
        )
        rows = session.execute(stmt).scalars().all()
    return [_tick_row_to_dict(r) for r in rows]


def _tick_row_to_dict(r: SimulationTickRow) -> dict:
    return {
        "id": r.id,
        "tick_id": r.tick_id,
        "ts": r.ts,
        "symbols_json": r.symbols_json,
        "pairs_json": r.pairs_json,
        "opportunities_found": r.opportunities_found,
        "candidates_generated": r.candidates_generated,
        "paper_opened": r.paper_opened,
        "paper_skipped": r.paper_skipped,
        "signals_emitted": r.signals_emitted,
        "elapsed_ms": r.elapsed_ms,
        "policy_name": r.policy_name,
        "policy_version": r.policy_version,
        "summary_json": r.summary_json,
        "experiment_name": r.experiment_name,
        "run_tag": r.run_tag,
    }

