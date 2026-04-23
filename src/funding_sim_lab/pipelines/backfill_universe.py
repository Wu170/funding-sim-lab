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

from typing import Any

from funding_sim_lab.ingestion.capabilities import get_capability
from funding_sim_lab.ingestion.service import (
    backfill_funding,
    backfill_market_metrics,
    backfill_open_interest,
)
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


def run_backfill_universe(
    db_url: str,
    symbols: list[str],
    exchanges: list[str],
    days: int = 30,
    include_market_metrics: bool = True,
    include_open_interest: bool = True,
    alignment_tolerance_seconds: int = 3600,
    progress_callback: Any = None,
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

    for exch in exchanges:
        exch = exch.lower()
        cap = get_capability(exch)
        supports_oi = cap.supports_open_interest_history if cap else False

        exch_stats: dict[str, Any] = {
            "funding_raw": 0,
            "snapshots_updated": 0,
            "oi_raw": 0,
            "errors": [],
        }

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
    }
