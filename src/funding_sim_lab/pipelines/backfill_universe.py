"""Batch backfill orchestration pipeline.

Drives the existing per-function ingestion services
(``backfill_funding``, ``backfill_market_metrics``,
``backfill_open_interest``) across a matrix of
symbols × exchanges, translating a ``--days`` window into appropriate
``limit`` values.

Usage example::

    from funding_sim_lab.pipelines.backfill_universe import run_backfill_universe
    summary = run_backfill_universe(
        db_url="sqlite:///funding_sim_lab.sqlite3",
        symbols=["BTCUSDT", "ETHUSDT"],
        exchanges=["binance", "okx", "bybit"],
        days=30,
        include_market_metrics=True,
        include_open_interest=True,
    )
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

from funding_sim_lab.ingestion.capabilities import get_capability
from funding_sim_lab.ingestion.service import (
    backfill_funding,
    backfill_market_metrics,
    backfill_open_interest,
)
from funding_sim_lab.storage.repository import fetch_ingestion_runs
from funding_sim_lab.storage.schema import init_db

# Approximate conversion factors
_FUNDING_EVENTS_PER_DAY = 3   # 8-hour interval → 3 per day
_OI_POINTS_PER_DAY = 24       # 1-hour granularity → 24 per day

# Soft maximum so we don't overwhelm the connector
_MAX_FUNDING_LIMIT = 1000
_MAX_OI_LIMIT = 1000


def _funding_limit(days: int) -> int:
    return min(int(days * _FUNDING_EVENTS_PER_DAY) + 10, _MAX_FUNDING_LIMIT)


def _oi_limit(days: int) -> int:
    return min(int(days * _OI_POINTS_PER_DAY) + 24, _MAX_OI_LIMIT)


def _build_time_windows(
    days: int,
    chunk_hours: int,
    now: datetime | None = None,
) -> list[tuple[datetime, datetime, int]]:
    """Split *days* history into windows of *chunk_hours* hours.

    Returns a list of ``(window_start, window_end, chunk_limit_funding)``
    tuples ordered oldest-first (so we resume from the beginning).

    The final window's ``window_end`` is capped at *now* (or UTC now).
    """
    if now is None:
        now = datetime.now(timezone.utc)
    total_hours = days * 24
    n_chunks = math.ceil(total_hours / chunk_hours)
    windows = []
    for i in range(n_chunks):
        offset_end_hours = total_hours - i * chunk_hours
        offset_start_hours = max(0, offset_end_hours - chunk_hours)
        w_end = now - timedelta(hours=offset_start_hours)
        w_start = now - timedelta(hours=offset_end_hours)
        # events per chunk
        funding_limit = min(
            int(chunk_hours * _FUNDING_EVENTS_PER_DAY / 24) + 5,
            _MAX_FUNDING_LIMIT,
        )
        oi_limit = min(
            int(chunk_hours) + 5,
            _MAX_OI_LIMIT,
        )
        windows.append((w_start, w_end, funding_limit, oi_limit))
    return windows


def _completed_run_keys(db_url: str) -> set[tuple[str, str]]:
    """Return set of (exchange, task) pairs that have status='ok' runs.

    Used by resume logic to detect already-ingested windows.  We fetch
    the latest 2000 runs so we cover any reasonable backfill history.
    """
    runs = fetch_ingestion_runs(db_url, limit=2000)
    return {(r["exchange"], r["task"]) for r in runs if r.get("status") == "ok"}


def run_backfill_universe(
    db_url: str,
    symbols: list[str],
    exchanges: list[str],
    days: int = 30,
    include_market_metrics: bool = True,
    include_open_interest: bool = True,
    alignment_tolerance_seconds: int = 3600,
    progress_callback: Any = None,
    chunk_hours: int | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Backfill all requested data types for every (symbol, exchange) pair.

    The function iterates over exchanges first, batching all symbols into a
    single connector call per exchange per data type.  This reduces
    connector round-trips compared to per-symbol invocations.

    Parameters
    ----------
    db_url:
        SQLAlchemy database URL.
    symbols:
        Canonical symbols to backfill (e.g. ["BTCUSDT", "ETHUSDT"]).
    exchanges:
        Exchange names to backfill (e.g. ["binance", "okx"]).
    days:
        Approximate history window.  Translated to ``limit`` parameters
        for each data type.
    include_market_metrics:
        Whether to call ``backfill_market_metrics`` per exchange.
    include_open_interest:
        Whether to call ``backfill_open_interest`` per exchange.
    alignment_tolerance_seconds:
        Passed to ``backfill_open_interest``.
    progress_callback:
        Optional callable receiving ``(step: str, exchange: str, detail: str)``
        progress events.  Useful for CLI progress printing.
    chunk_hours:
        When set, splits the *days* window into sequential chunks of this
        many hours and calls each ingestion function once per chunk with an
        explicit ``end_time``.  Useful for reliably fetching 30-60d of
        history against exchanges that cap single-call record counts.
    resume:
        When True, chunks that already have a successful ``ingestion_runs``
        record (status='ok') are skipped.  Only meaningful with
        ``chunk_hours``.

    Returns
    -------
    dict with keys:
        symbols_processed, exchange_symbol_pairs_processed, raw_rows_inserted,
        snapshots_updated, oi_rows_inserted, failures, per_exchange
    """
    init_db(db_url)

    fund_limit = _funding_limit(days)
    oi_limit_val = _oi_limit(days)

    total_raw = 0
    total_snapshots = 0
    total_oi = 0
    failures: list[dict] = []
    per_exchange: dict[str, dict[str, Any]] = {}

    def _emit(step: str, exchange: str, detail: str = "") -> None:
        if progress_callback is not None:
            progress_callback(step, exchange, detail)

    # Pre-fetch completed run keys for resume detection
    completed_keys: set[tuple[str, str]] = set()
    if resume and chunk_hours:
        completed_keys = _completed_run_keys(db_url)

    for exch in exchanges:
        exch = exch.lower()
        cap = get_capability(exch)
        supports_oi = cap.supports_open_interest_history if cap else False

        exch_stats: dict[str, Any] = {
            "funding_raw": 0,
            "snapshots_updated": 0,
            "oi_raw": 0,
            "errors": [],
            "chunks_skipped": 0,
        }

        if chunk_hours:
            windows = _build_time_windows(days, chunk_hours)
            total_chunks = len(windows)

            for chunk_idx, (w_start, w_end, f_limit, oi_lim) in enumerate(windows):
                chunk_label = (
                    f"chunk {chunk_idx + 1}/{total_chunks} "
                    f"[{w_start.strftime('%Y-%m-%dT%H')}→{w_end.strftime('%Y-%m-%dT%H')}]"
                )

                # --- chunked funding ---
                run_key = (exch, "backfill_funding")
                if resume and run_key in completed_keys:
                    exch_stats["chunks_skipped"] += 1
                    _emit("funding_skip", exch, chunk_label)
                else:
                    _emit("funding", exch, f"{len(symbols)} symbols {chunk_label} limit={f_limit}")
                    try:
                        result = backfill_funding(
                            db_url=db_url,
                            exchange=exch,
                            symbols=symbols,
                            limit=f_limit,
                            end_time=w_end,
                        )
                        exch_stats["funding_raw"] += int(result.get("inserted_raw", 0))
                        total_raw += int(result.get("inserted_raw", 0))
                    except Exception as exc:  # noqa: BLE001
                        msg = f"backfill_funding({exch}) {chunk_label}: {exc}"
                        exch_stats["errors"].append(msg)
                        failures.append({"exchange": exch, "step": "funding", "error": msg})

                # --- chunked open interest ---
                if include_open_interest and supports_oi:
                    oi_key = (exch, "backfill_open_interest")
                    if resume and oi_key in completed_keys:
                        exch_stats["chunks_skipped"] += 1
                        _emit("open_interest_skip", exch, chunk_label)
                    else:
                        _emit("open_interest", exch, f"{len(symbols)} symbols {chunk_label} limit={oi_lim}")
                        try:
                            result = backfill_open_interest(
                                db_url=db_url,
                                exchange=exch,
                                symbols=symbols,
                                limit=oi_lim,
                                alignment_tolerance_seconds=alignment_tolerance_seconds,
                                end_time=w_end,
                            )
                            exch_stats["oi_raw"] += int(result.get("inserted_raw", 0))
                            total_oi += int(result.get("inserted_raw", 0))
                        except Exception as exc:  # noqa: BLE001
                            msg = f"backfill_open_interest({exch}) {chunk_label}: {exc}"
                            exch_stats["errors"].append(msg)
                            failures.append({"exchange": exch, "step": "open_interest", "error": msg})

            # market metrics once (not chunked — single snapshot)
            if include_market_metrics:
                _emit("market_metrics", exch, f"{len(symbols)} symbols")
                try:
                    result = backfill_market_metrics(
                        db_url=db_url,
                        exchange=exch,
                        symbols=symbols,
                        limit=len(symbols),
                    )
                    exch_stats["snapshots_updated"] = int(result.get("inserted_snapshots", 0))
                    total_snapshots += exch_stats["snapshots_updated"]
                except Exception as exc:  # noqa: BLE001
                    msg = f"backfill_market_metrics({exch}): {exc}"
                    exch_stats["errors"].append(msg)
                    failures.append({"exchange": exch, "step": "market_metrics", "error": msg})

        else:
            # --- non-chunked (original) path ---

            # --- funding ---
            _emit("funding", exch, f"{len(symbols)} symbols limit={fund_limit}")
            try:
                result = backfill_funding(
                    db_url=db_url,
                    exchange=exch,
                    symbols=symbols,
                    limit=fund_limit,
                )
                exch_stats["funding_raw"] = int(result.get("inserted_raw", 0))
                total_raw += exch_stats["funding_raw"]
            except Exception as exc:  # noqa: BLE001
                msg = f"backfill_funding({exch}): {exc}"
                exch_stats["errors"].append(msg)
                failures.append({"exchange": exch, "step": "funding", "error": msg})

            # --- market metrics ---
            if include_market_metrics:
                _emit("market_metrics", exch, f"{len(symbols)} symbols")
                try:
                    result = backfill_market_metrics(
                        db_url=db_url,
                        exchange=exch,
                        symbols=symbols,
                        limit=len(symbols),
                    )
                    exch_stats["snapshots_updated"] = int(
                        result.get("inserted_snapshots", 0)
                    )
                    total_snapshots += exch_stats["snapshots_updated"]
                except Exception as exc:  # noqa: BLE001
                    msg = f"backfill_market_metrics({exch}): {exc}"
                    exch_stats["errors"].append(msg)
                    failures.append({"exchange": exch, "step": "market_metrics", "error": msg})

            # --- open interest ---
            if include_open_interest and supports_oi:
                _emit("open_interest", exch, f"{len(symbols)} symbols limit={oi_limit_val}")
                try:
                    result = backfill_open_interest(
                        db_url=db_url,
                        exchange=exch,
                        symbols=symbols,
                        limit=oi_limit_val,
                        alignment_tolerance_seconds=alignment_tolerance_seconds,
                    )
                    exch_stats["oi_raw"] = int(result.get("inserted_raw", 0))
                    total_oi += exch_stats["oi_raw"]
                except Exception as exc:  # noqa: BLE001
                    msg = f"backfill_open_interest({exch}): {exc}"
                    exch_stats["errors"].append(msg)
                    failures.append({"exchange": exch, "step": "open_interest", "error": msg})
            elif include_open_interest and not supports_oi:
                _emit("open_interest", exch, "skipped — no OI history support")

        per_exchange[exch] = exch_stats

    return {
        "symbols_processed": len(symbols),
        "exchanges_processed": len(exchanges),
        "exchange_symbol_pairs_processed": len(symbols) * len(exchanges),
        "raw_rows_inserted": total_raw,
        "snapshots_updated": total_snapshots,
        "oi_rows_inserted": total_oi,
        "failures": failures,
        "failure_count": len(failures),
        "per_exchange": per_exchange,
        "days": days,
        "funding_limit_used": fund_limit,
        "oi_limit_used": oi_limit_val,
        "chunk_hours": chunk_hours,
        "resume": resume,
    }
