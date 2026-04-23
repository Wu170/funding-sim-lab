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
    apply_open_interest_to_snapshots,
    insert_market_snapshots,
    insert_raw_funding_events,
    insert_raw_open_interest_events,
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
    end_time: datetime | None = None,
) -> dict:
    """Fetch funding history from `exchange`, persist raw + normalized rows,
    and record an ingestion run. Works for any registered connector.

    Parameters
    ----------
    end_time:
        Optional upper bound for the time window.  When provided the
        connector is asked to return events at or before this timestamp
        (i.e. ``fetch_funding_history(..., end_time=end_time)``).  Useful
        for chunked backfill over multi-day windows.
    """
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
        events = conn.fetch_funding_history(symbols=symbols, limit=limit, end_time=end_time)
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


def backfill_open_interest(
    db_url: str,
    exchange: str,
    symbols: list[str],
    limit: int = 100,
    alignment_tolerance_seconds: int = 3600,
    connector: ExchangeConnector | None = None,
    end_time: datetime | None = None,
) -> dict:
    """Fetch OI history, persist raw points, and align them into
    ``market_snapshots``.

    Pipeline steps:

    1. ``connector.fetch_open_interest_history`` — raw time series.
    2. Persist to ``raw_open_interest_events`` with dedup on
       ``(exchange, venue_symbol, ts)``.
    3. Group by venue_symbol and call
       :func:`apply_open_interest_to_snapshots` with the requested
       tolerance (default 1h) so each existing funding-history snapshot
       gets its nearest OI value attached. Placeholder markers and
       completeness scores are recomputed.
    4. Record an ``ingestion_runs`` row.

    Returns a summary dict::

        {
          "inserted_raw":          <new raw_open_interest_events rows>,
          "fetched_points":        <total points returned by connector>,
          "matched_snapshots":     <snapshots successfully paired>,
          "updated_snapshots":     <subset whose open_interest was NULL>,
          "unmatched_snapshots":   <snapshots outside tolerance>,
          "unmatched_points":      <raw points that found no snapshot>,
          "completeness_gain":     <updated_snapshots (proxy metric)>,
        }
    """
    init_db(db_url)
    started_at = datetime.now(timezone.utc)
    conn = connector if connector is not None else get_connector(exchange)
    cap = get_capability(conn.exchange_name)

    # Make sure the instrument cache is warm so per-connector symbol
    # resolution works (OKX needs this for canonical -> instId).
    try:
        conn.fetch_instruments()
    except NotImplementedError:
        pass

    if cap is not None and not cap.supports_open_interest_history:
        msg = f"{conn.exchange_name} does not advertise open-interest history"
        record_ingestion_run(
            db_url=db_url,
            exchange=conn.exchange_name,
            task="backfill_open_interest",
            symbols=symbols,
            raw_inserted=0,
            normalized_inserted=0,
            started_at=started_at,
            status="unsupported",
            message=msg,
        )
        return {
            "exchange": conn.exchange_name,
            "status": "unsupported",
            "message": msg,
            "inserted_raw": 0,
            "fetched_points": 0,
            "matched_snapshots": 0,
            "updated_snapshots": 0,
            "unmatched_snapshots": 0,
            "unmatched_points": 0,
            "completeness_gain": 0,
        }

    try:
        points = conn.fetch_open_interest_history(symbols=symbols, limit=limit, end_time=end_time)
    except NotImplementedError as exc:
        record_ingestion_run(
            db_url=db_url,
            exchange=conn.exchange_name,
            task="backfill_open_interest",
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
            "inserted_raw": 0,
            "fetched_points": 0,
            "matched_snapshots": 0,
            "updated_snapshots": 0,
            "unmatched_snapshots": 0,
            "unmatched_points": 0,
            "completeness_gain": 0,
        }

    inserted_raw = insert_raw_open_interest_events(db_url, points)

    # Align per venue_symbol so OKX's ccy-level series is correctly mapped
    # back to each instId group.
    by_sym: dict[str, list[tuple[str, float]]] = {}
    for p in points:
        by_sym.setdefault(p.venue_symbol, []).append((p.ts, float(p.open_interest)))

    matched = 0
    updated = 0
    unmatched_snaps = 0
    unmatched_pts = 0
    for venue_symbol, pts in by_sym.items():
        summary = apply_open_interest_to_snapshots(
            db_url=db_url,
            exchange=conn.exchange_name,
            venue_symbol=venue_symbol,
            points=pts,
            alignment_tolerance_seconds=alignment_tolerance_seconds,
        )
        matched += summary["matched_snapshots"]
        updated += summary["updated_snapshots"]
        unmatched_snaps += summary["unmatched_snapshots"]
        unmatched_pts += summary["unmatched_points"]

    record_ingestion_run(
        db_url=db_url,
        exchange=conn.exchange_name,
        task="backfill_open_interest",
        symbols=symbols,
        raw_inserted=inserted_raw,
        normalized_inserted=updated,
        started_at=started_at,
    )
    return {
        "exchange": conn.exchange_name,
        "status": "ok",
        "source_type": "real_api" if cap and cap.status in ("reference", "production_ready") else None,
        "inserted_raw": inserted_raw,
        "fetched_points": len(points),
        "matched_snapshots": matched,
        "updated_snapshots": updated,
        "unmatched_snapshots": unmatched_snaps,
        "unmatched_points": unmatched_pts,
        "completeness_gain": updated,
        "alignment_tolerance_seconds": int(alignment_tolerance_seconds),
    }


def snapshot_orderbook_depth(
    db_url: str,
    exchange: str,
    symbols: list[str],
    levels: int = 10,
    connector: ExchangeConnector | None = None,
    debug: bool = False,
) -> dict:
    """Fetch a current L2 depth snapshot, persist to raw_orderbook_snapshots,
    and return a summary dict.

    Parameters
    ----------
    levels:
        Number of price levels per side to request.  The actual value sent
        to the connector may be higher if the exchange enforces a minimum
        (see :func:`~funding_sim_lab.ingestion.levels.resolve_supported_levels`).

    Returns
    -------
    dict with keys:
        exchange, symbols_requested, snapshots_fetched, rows_inserted,
        status, levels_requested, levels_effective, per_symbol
    """
    from funding_sim_lab.ingestion.levels import resolve_supported_levels

    init_db(db_url)
    conn = connector if connector is not None else get_connector(exchange)
    cap = get_capability(conn.exchange_name)

    effective_levels = resolve_supported_levels(conn.exchange_name, levels)

    if cap is not None and not cap.supports_orderbook_snapshot:
        return {
            "exchange": conn.exchange_name,
            "status": "unsupported",
            "message": f"{conn.exchange_name} does not advertise orderbook snapshots",
            "symbols_requested": symbols,
            "levels_requested": levels,
            "levels_effective": effective_levels,
            "snapshots_fetched": 0,
            "rows_inserted": 0,
            "per_symbol": [],
        }

    try:
        snapshots = conn.fetch_orderbook_snapshot(symbols, levels=effective_levels)
    except NotImplementedError as exc:
        return {
            "exchange": conn.exchange_name,
            "status": "unsupported",
            "message": str(exc),
            "symbols_requested": symbols,
            "levels_requested": levels,
            "levels_effective": effective_levels,
            "snapshots_fetched": 0,
            "rows_inserted": 0,
            "per_symbol": [],
        }
    except Exception as exc:
        return {
            "exchange": conn.exchange_name,
            "status": "error",
            "message": str(exc),
            "symbols_requested": symbols,
            "levels_requested": levels,
            "levels_effective": effective_levels,
            "snapshots_fetched": 0,
            "rows_inserted": 0,
            "per_symbol": [],
        }

    from funding_sim_lab.storage.repository import (
        fetch_latest_orderbook_snapshots,
        insert_orderbook_snapshots,
    )

    rows_inserted = insert_orderbook_snapshots(db_url, snapshots)

    per_symbol = []
    for snap in snapshots:
        bids = snap.bids
        asks = snap.asks
        best_bid = bids[0][0] if bids else None
        best_ask = asks[0][0] if asks else None
        spread_bps: float | None = None
        if best_bid and best_ask and best_bid > 0:
            mid = (best_bid + best_ask) / 2.0
            spread_bps = round((best_ask - best_bid) / mid * 10_000, 4)

        def _notional(levels_list, n):
            if not levels_list:
                return None
            total = sum(p * q for p, q in levels_list[:n])
            return round(total, 2)

        entry: dict = {
            "venue_symbol": snap.venue_symbol,
            "ts": snap.ts,
            "best_bid": best_bid,
            "best_ask": best_ask,
            "spread_bps": spread_bps,
            "bid_levels": len(bids),
            "ask_levels": len(asks),
            "parse_status": getattr(snap, "parse_status", "ok"),
            "parse_error": getattr(snap, "parse_error", None),
            "depth_source": getattr(snap, "depth_source", "l2_orderbook"),
            "bid_depth_notional_1": _notional(bids, 1),
            "ask_depth_notional_1": _notional(asks, 1),
            "bid_depth_notional_5": _notional(bids, 5),
            "ask_depth_notional_5": _notional(asks, 5),
            "bid_depth_notional_10": _notional(bids, 10),
            "ask_depth_notional_10": _notional(asks, 10),
        }
        if debug:
            # Include a summary of the raw payload to help diagnose connector issues
            payload = snap.raw_payload or {}
            entry["debug_info"] = {
                "raw_payload_keys": list(payload.keys()),
                "raw_payload_summary": {k: str(v)[:120] for k, v in list(payload.items())[:5]},
                "bids_raw_len": len(bids),
                "asks_raw_len": len(asks),
            }
        per_symbol.append(entry)

    return {
        "exchange": conn.exchange_name,
        "status": "ok",
        "levels_requested": levels,
        "levels_effective": effective_levels,
        "symbols_requested": symbols,
        "snapshots_fetched": len(snapshots),
        "rows_inserted": rows_inserted,
        "per_symbol": per_symbol,
    }
