"""Universe service: fetch, normalise, and persist exchange instrument lists.

The four real connectors (binance, okx, bybit, bitunix) are always queried;
stub connectors are silently skipped.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from funding_sim_lab.ingestion.registry import get_connector
from funding_sim_lab.storage.repository import (
    count_symbol_universe,
    fetch_symbol_universe,
    insert_coverage_report,
    upsert_symbol_universe,
)
from funding_sim_lab.storage.schema import init_db

# Ordered priority whitelist used as a proxy for "importance" when we must
# cap the symbol pool to N items.
PRIORITY_WHITELIST: list[str] = [
    "BTC",
    "ETH",
    "SOL",
    "XRP",
    "DOGE",
    "ADA",
    "LINK",
    "LTC",
    "BCH",
    "AVAX",
    "DOT",
    "TRX",
    "SUI",
    "TON",
    "ETC",
    "APT",
    "ARB",
    "OP",
    "PEPE",
    "WIF",
]

# Named universe presets for CLI use (--symbols-preset liquid10).
# Values are canonical USDT perpetual symbols.  Only symbols that appear on
# ≥2 real exchanges are included (verified at time of writing; sync-universe
# will show actual coverage).
UNIVERSE_PRESETS: dict[str, list[str]] = {
    "liquid10": [
        "BTCUSDT",
        "ETHUSDT",
        "SOLUSDT",
        "BNBUSDT",
        "XRPUSDT",
        "DOGEUSDT",
        "ADAUSDT",
        "AVAXUSDT",
        "ARBUSDT",
        "OPUSDT",
    ],
    "liquid20": [
        "BTCUSDT",
        "ETHUSDT",
        "SOLUSDT",
        "BNBUSDT",
        "XRPUSDT",
        "DOGEUSDT",
        "ADAUSDT",
        "AVAXUSDT",
        "ARBUSDT",
        "OPUSDT",
        "LINKUSDT",
        "LTCUSDT",
        "BCHUSDT",
        "DOTUSDT",
        "TRXUSDT",
        "SUIUSDT",
        "TONUSDT",
        "APTUSDT",
        "WIFUSDT",
        "PEPEUSDT",
    ],
}


def get_preset_symbols(preset: str) -> list[str]:
    """Return the canonical symbol list for a named preset.

    Raises ``ValueError`` for unknown presets.
    """
    if preset not in UNIVERSE_PRESETS:
        raise ValueError(
            f"Unknown universe preset {preset!r}. "
            f"Available: {sorted(UNIVERSE_PRESETS)}"
        )
    return list(UNIVERSE_PRESETS[preset])

# The four real exchanges (stubs/demo are excluded from universe sync).
REAL_EXCHANGES: list[str] = ["binance", "okx", "bybit", "bitunix"]


def _base_from_canonical(canonical: str) -> str:
    """Best-effort base-asset extraction from a canonical symbol string.

    Strips common quote suffixes.  e.g. ``BTCUSDT`` → ``BTC``,
    ``BTC-USDT-SWAP`` → ``BTC``.
    """
    for suffix in ("USDT", "USDC", "USD", "-USDT", "-USDC", "-USD"):
        if canonical.upper().endswith(suffix.upper()):
            return canonical[: -len(suffix)].rstrip("-").upper()
    return canonical.upper()


def _whitelist_rank(canonical: str) -> int:
    base = _base_from_canonical(canonical)
    try:
        return PRIORITY_WHITELIST.index(base)
    except ValueError:
        return len(PRIORITY_WHITELIST)


def sync_universe(
    db_url: str,
    exchanges: list[str] | None = None,
    prioritize_usdt: bool = True,
) -> dict[str, Any]:
    """Fetch instruments from real connectors and persist to ``symbol_universe``.

    Parameters
    ----------
    db_url:
        SQLAlchemy-compatible database URL.
    exchanges:
        Which exchanges to sync. Defaults to all four real exchanges.
    prioritize_usdt:
        When True, only USDT-denominated perpetuals are kept (recommended
        for cross-exchange comparison since all venues trade USDT pairs).

    Returns
    -------
    dict with keys: exchanges_synced, total_symbols, per_exchange, errors
    """
    init_db(db_url)
    target_exchanges = [e.lower() for e in (exchanges or REAL_EXCHANGES)]
    now_iso = datetime.now(timezone.utc).isoformat()

    errors: dict[str, str] = {}
    per_exchange: dict[str, int] = {}
    total_upserted = 0

    for exch in target_exchanges:
        try:
            conn = get_connector(exch)
        except KeyError as exc:
            errors[exch] = f"connector not found: {exc}"
            continue

        # Skip true stub connectors (they raise NotImplementedError everywhere)
        if getattr(conn, "is_stub", False):
            errors[exch] = "stub connector — skipped"
            continue

        try:
            instruments = conn.fetch_instruments()
        except Exception as exc:  # noqa: BLE001
            errors[exch] = str(exc)
            continue

        rows: list[dict] = []
        for inst in instruments:
            if inst.contract_type != "perpetual":
                continue
            if prioritize_usdt and inst.settle_asset not in (None, "USDT"):
                continue
            rows.append(
                {
                    "canonical_symbol": inst.canonical_symbol,
                    "exchange": inst.exchange,
                    "venue_symbol": inst.venue_symbol,
                    "is_perpetual": True,
                    "is_active": bool(inst.is_active),
                    "quote_asset": inst.quote_asset,
                    "base_asset": inst.base_asset,
                    "settle_asset": inst.settle_asset,
                    "last_seen_at": now_iso,
                }
            )

        n = upsert_symbol_universe(db_url, rows)
        per_exchange[exch] = len(rows)
        total_upserted += n

    counts = count_symbol_universe(db_url)
    return {
        "exchanges_synced": [e for e in target_exchanges if e not in errors],
        "total_symbols": counts["total_symbols"],
        "shared_symbol_count_2plus": counts["shared_symbol_count_2plus"],
        "shared_symbol_count_3plus": counts["shared_symbol_count_3plus"],
        "per_exchange": per_exchange,
        "errors": errors,
        "upserted": total_upserted,
    }


def build_universe_summary(
    db_url: str,
    min_exchange_count: int = 2,
    limit: int = 50,
) -> dict[str, Any]:
    """Return a human-friendly universe summary dict.

    The result includes:
    - ``shared_symbols``: list of canonical symbols appearing on ≥
      ``min_exchange_count`` exchanges, sorted by whitelist priority then alpha.
    - ``symbol_details``: per-symbol dict mapping canonical_symbol →
      {exchanges, venue_symbols}.
    - ``counts``: aggregate stats from ``count_symbol_universe``.
    """
    rows = fetch_symbol_universe(
        db_url, min_exchange_count=min_exchange_count, limit=2000
    )
    counts = count_symbol_universe(db_url)

    # Group by canonical_symbol
    sym_map: dict[str, dict[str, Any]] = {}
    for row in rows:
        sym = row["canonical_symbol"]
        if sym not in sym_map:
            sym_map[sym] = {"exchanges": [], "venue_symbols": {}}
        sym_map[sym]["exchanges"].append(row["exchange"])
        sym_map[sym]["venue_symbols"][row["exchange"]] = row["venue_symbol"]

    # Sort: whitelist rank first, then alpha
    sorted_syms = sorted(sym_map.keys(), key=lambda s: (_whitelist_rank(s), s))
    top_syms = sorted_syms[:limit]

    symbol_details = {
        sym: {
            "exchanges": sorted(sym_map[sym]["exchanges"]),
            "venue_symbols": sym_map[sym]["venue_symbols"],
            "exchange_count": len(sym_map[sym]["exchanges"]),
        }
        for sym in top_syms
    }

    return {
        "shared_symbols": top_syms,
        "symbol_details": symbol_details,
        "total_shared": len(sorted_syms),
        "counts": counts,
        "min_exchange_count": min_exchange_count,
    }


def coverage_report(
    db_url: str,
    report_name: str = "default",
    save: bool = True,
) -> dict[str, Any]:
    """Generate and optionally persist a coverage report.

    The report covers:
    - Universe counts (from ``symbol_universe``)
    - Training sample quality stats (from ``training_samples``)
    - Per-symbol completeness (OI availability, quality bucket distribution)
    - Per-pair OI dual-side availability rate
    - Tail percentile stats (p95/p99 funding_edge_bps and label_net_pnl)
    """
    from funding_sim_lab.storage.repository import (
        by_pair_tail_stats,
        by_symbol_tail_stats,
        training_quality_report,
    )

    init_db(db_url)
    universe_counts = count_symbol_universe(db_url)
    quality = training_quality_report(db_url)

    # --- per-symbol completeness from training_samples ---
    # OI both-side rate per symbol
    sym_oi: dict[str, dict[str, int]] = {}
    for row in quality.get("by_symbol", []):
        sym_oi[row["symbol"]] = {"count": row["count"]}

    # Enrich with p99 stats from by_symbol_tail_stats
    sym_tail = by_symbol_tail_stats(db_url, sort_by="p99_label_net_pnl_2_cycles", limit=200)
    sym_tail_map = {r["symbol"]: r for r in sym_tail}

    per_symbol_completeness = []
    for row in quality.get("by_symbol", []):
        sym = row["symbol"]
        tail = sym_tail_map.get(sym, {})
        per_symbol_completeness.append({
            "symbol": sym,
            "count": row["count"],
            "avg_funding_edge_bps": row.get("avg_funding_edge_bps"),
            "max_funding_edge_bps": row.get("max_funding_edge_bps"),
            "p99_funding_edge_bps": tail.get("p99_funding_edge_bps"),
            "p95_funding_edge_bps": tail.get("p95_funding_edge_bps"),
            "p99_label_net_pnl_2_cycles": tail.get("p99_label_net_pnl_2_cycles"),
            "p95_label_net_pnl_2_cycles": tail.get("p95_label_net_pnl_2_cycles"),
            "positive_label_rate": tail.get("positive_label_rate"),
            "top10_avg_pnl": tail.get("top10_avg_pnl"),
        })

    # --- per-pair OI both-side rate ---
    pair_tail = by_pair_tail_stats(db_url, sort_by="p99_label_net_pnl_2_cycles", limit=100)

    now_iso = datetime.now(timezone.utc).isoformat()
    report: dict[str, Any] = {
        "report_name": report_name,
        "generated_at": now_iso,
        "exchange_count": len(universe_counts["per_exchange"]),
        "symbol_count": universe_counts["total_symbols"],
        "shared_symbol_count_2plus": universe_counts["shared_symbol_count_2plus"],
        "shared_symbol_count_3plus": universe_counts["shared_symbol_count_3plus"],
        "training_samples": {
            "total": quality["total"],
            "by_bucket": quality["by_bucket"],
            "real_real_pairs": quality["real_real_pairs"],
            "has_open_interest_both": quality["has_open_interest_both"],
            "oi_both_rate": (
                round(quality["has_open_interest_both"] / quality["total"], 4)
                if quality["total"]
                else 0.0
            ),
            "has_volume_both": quality["has_volume_both"],
            "has_spread_both": quality["has_spread_both"],
            "by_pair": quality["by_pair"],
            "tail_stats": quality.get("tail_stats", {}),
            "by_symbol": quality.get("by_symbol", []),
        },
        "universe": {
            "per_exchange": universe_counts["per_exchange"],
            "exchange_count_distribution": universe_counts["exchange_count_distribution"],
        },
        "per_symbol_completeness": per_symbol_completeness,
        "per_pair_tail": pair_tail,
    }

    if save:
        insert_coverage_report(
            db_url,
            {
                **report,
                "details": {
                    "training_samples": report["training_samples"],
                    "universe": report["universe"],
                },
            },
        )

    return report


def select_backfill_symbols(
    db_url: str,
    min_exchange_count: int = 2,
    symbols_limit: int = 20,
    exchanges: list[str] | None = None,
) -> list[str]:
    """Return up to ``symbols_limit`` canonical symbols sorted by priority.

    Priority order: whitelist rank, then alphabetical.  Only symbols
    present on ``min_exchange_count`` or more of the requested exchanges
    are returned.
    """
    rows = fetch_symbol_universe(
        db_url, min_exchange_count=min_exchange_count, limit=2000
    )

    if exchanges:
        target = {e.lower() for e in exchanges}
        # re-filter: only rows whose exchange is in the target set
        rows = [r for r in rows if r["exchange"] in target]
        # then re-apply min_exchange_count per symbol
        sym_exch: dict[str, set[str]] = {}
        for r in rows:
            sym_exch.setdefault(r["canonical_symbol"], set()).add(r["exchange"])
        valid_syms = {s for s, exchs in sym_exch.items() if len(exchs) >= min_exchange_count}
        rows = [r for r in rows if r["canonical_symbol"] in valid_syms]

    seen: set[str] = set()
    candidates: list[str] = []
    for row in rows:
        sym = row["canonical_symbol"]
        if sym not in seen:
            seen.add(sym)
            candidates.append(sym)

    # Sort by whitelist priority
    candidates.sort(key=lambda s: (_whitelist_rank(s), s))
    return candidates[:symbols_limit]
