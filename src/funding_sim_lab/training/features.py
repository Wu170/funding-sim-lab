"""Pairwise feature construction across exchanges for a canonical symbol.

A *sample* represents a hypothetical delta-neutral pair: long one venue /
short another at the same timestamp. Both directional orderings of an
exchange pair produce separate samples (they have symmetric labels).
"""
from __future__ import annotations

from typing import Iterable


# Constants kept local so upstream can tune without touching schema.
NOTIONAL: float = 10_000.0
FEE_BPS_ONE_WAY: float = 4.0  # per-side taker fee assumption


def _spread_cost_bps(long_row: dict, short_row: dict) -> float:
    """Estimated round-trip cost in bps: avg spread + 2x one-way fee."""
    spread = (
        float(long_row.get("bid_ask_spread_bps") or 0.0)
        + float(short_row.get("bid_ask_spread_bps") or 0.0)
    ) / 2.0
    return round(spread + 2.0 * FEE_BPS_ONE_WAY, 6)


def _mark_index_basis(row: dict) -> float | None:
    """Return ``(mark - index) / index`` or ``None`` if index is unusable.

    Kept distinct from ``premium`` (which the normalizer writes as 0.0 when
    index was a placeholder) so downstream can tell "basis unknown" from
    "basis measured at 0".
    """
    index = row.get("index_price")
    mark = row.get("mark_price")
    if index in (None, 0, 0.0) or mark is None:
        return None
    try:
        return round((float(mark) - float(index)) / float(index), 8)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _open_interest_features(
    long_row: dict, short_row: dict
) -> tuple[float | None, float | None]:
    oi_l = long_row.get("open_interest")
    oi_s = short_row.get("open_interest")
    if oi_l is None or oi_s is None:
        return None, None
    try:
        oi_l_f = float(oi_l)
        oi_s_f = float(oi_s)
    except (TypeError, ValueError):
        return None, None
    diff = oi_l_f - oi_s_f
    ratio: float | None = None
    if oi_s_f > 0:
        ratio = round(oi_l_f / oi_s_f, 8)
    return round(diff, 6), ratio


def _volume_ratio(long_row: dict, short_row: dict) -> float | None:
    vs = float(short_row.get("volume_24h") or 0.0)
    vl = float(long_row.get("volume_24h") or 0.0)
    if vs <= 0 or vl <= 0:
        return None
    return round(vl / vs, 8)


def build_pair_features(long_row: dict, short_row: dict) -> dict:
    """Build the *current-ts* feature block for a (long, short) pair."""
    long_rate = float(long_row["funding_rate"])
    short_rate = float(short_row["funding_rate"])
    # Unified directional edge: short - long. Positive => long side pays,
    # this pair earns per cycle. `funding_diff` is the legacy inverse field
    # kept for backwards compatibility: funding_diff = -funding_edge.
    funding_edge = short_rate - long_rate
    funding_diff = long_rate - short_rate
    premium_diff = float(long_row["premium"]) - float(short_row["premium"])
    basis_long = _mark_index_basis(long_row)
    basis_short = _mark_index_basis(short_row)
    if basis_long is not None and basis_short is not None:
        basis_diff = round(basis_long - basis_short, 8)
    else:
        basis_diff = None
    oi_diff, oi_ratio = _open_interest_features(long_row, short_row)
    return {
        "ts": long_row["ts"],
        "canonical_symbol": long_row["canonical_symbol"],
        "long_exchange": long_row["exchange"],
        "short_exchange": short_row["exchange"],
        "long_venue_symbol": long_row["venue_symbol"],
        "short_venue_symbol": short_row["venue_symbol"],
        "funding_rate_long": long_rate,
        "funding_rate_short": short_rate,
        "funding_edge": funding_edge,
        "funding_edge_bps": round(funding_edge * 10_000.0, 6),
        "funding_diff": funding_diff,
        "funding_diff_bps": round(funding_diff * 10_000.0, 6),
        "premium_long": float(long_row["premium"]),
        "premium_short": float(short_row["premium"]),
        "premium_diff": premium_diff,
        "mark_price_long": float(long_row["mark_price"]),
        "mark_price_short": float(short_row["mark_price"]),
        "index_price_long": float(long_row["index_price"]),
        "index_price_short": float(short_row["index_price"]),
        "spread_cost_bps_est": _spread_cost_bps(long_row, short_row),
        "volume_24h_long": float(long_row.get("volume_24h") or 0.0),
        "volume_24h_short": float(short_row.get("volume_24h") or 0.0),
        "open_interest_long": long_row.get("open_interest"),
        "open_interest_short": short_row.get("open_interest"),
        "funding_interval_hours_long": int(long_row.get("funding_interval_hours") or 8),
        "funding_interval_hours_short": int(short_row.get("funding_interval_hours") or 8),
        "open_interest_diff": oi_diff,
        "open_interest_ratio": oi_ratio,
        "volume_ratio": _volume_ratio(long_row, short_row),
        "mark_index_basis_long": basis_long,
        "mark_index_basis_short": basis_short,
        "basis_diff": basis_diff,
    }


def iter_pairs_at_ts(rows_at_ts: list[dict]) -> Iterable[tuple[dict, dict]]:
    """Yield every ordered (long, short) pair where long != short, grouped by canonical symbol."""
    by_symbol: dict[str, dict[str, dict]] = {}
    for r in rows_at_ts:
        by_symbol.setdefault(r["canonical_symbol"], {})[r["exchange"]] = r
    for _sym, by_exch in by_symbol.items():
        exchanges = sorted(by_exch.keys())
        if len(exchanges) < 2:
            continue
        for a in exchanges:
            for b in exchanges:
                if a == b:
                    continue
                yield by_exch[a], by_exch[b]
