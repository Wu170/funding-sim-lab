"""Convert raw exchange events into canonical `MarketSnapshot`s.

The normalization layer is the *only* place that knows about venue-specific
field quirks; everything above it reads canonical fields exclusively.
"""
from __future__ import annotations

import json

from funding_sim_lab.data.snapshot import MarketSnapshot
from funding_sim_lab.ingestion.base import ExchangeConnector
from funding_sim_lab.ingestion.capabilities import get_capability
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent
from funding_sim_lab.normalization.symbols import to_canonical


NORMALIZATION_VERSION = "v3_quality_metadata"

# Canonical fields we check for completeness.
_TRACKED_FIELDS: tuple[str, ...] = (
    "mark_price",
    "index_price",
    "bid_ask_spread_bps",
    "volume_24h",
    "open_interest",
    "next_funding_time",
)


def _instruments_by_venue_symbol(
    instruments: list[InstrumentInfo],
) -> dict[str, InstrumentInfo]:
    return {inst.venue_symbol: inst for inst in instruments}


def _infer_source_type(connector: ExchangeConnector) -> str:
    cap = get_capability(connector.exchange_name)
    if cap is None:
        return "real_api" if not getattr(connector, "is_stub", False) else "synthetic_fill"
    if cap.status == "mock":
        return cap.exchange_name  # "mock" or "demo"
    if cap.status in ("reference", "production_ready"):
        return "real_api"
    return "synthetic_fill"


def normalize_funding_events(
    connector: ExchangeConnector,
    events: list[RawFundingEvent],
    instruments: list[InstrumentInfo] | None = None,
) -> list[MarketSnapshot]:
    """Convert raw funding events to canonical market snapshots.

    Missing optional fields (spread, volume, open_interest) are filled with
    safe defaults, and the names of filled fields are recorded in
    `placeholder_fields_json` so downstream training can distinguish real
    from synthesized values.
    """
    inst_map = _instruments_by_venue_symbol(instruments or [])
    source_type = _infer_source_type(connector)
    snapshots: list[MarketSnapshot] = []
    for ev in events:
        inst = inst_map.get(ev.venue_symbol)
        canonical = (
            inst.canonical_symbol if inst else to_canonical(connector, ev.venue_symbol)
        )
        placeholders: list[str] = []

        if ev.mark_price is None:
            placeholders.append("mark_price")
        mark = ev.mark_price if ev.mark_price is not None else 0.0

        if ev.index_price is None:
            placeholders.append("index_price")
        index = ev.index_price if ev.index_price is not None else mark

        premium = 0.0 if not index else round((mark - index) / index, 8)

        # Optional ticker-style enrichment. If the connector attached real
        # values, use them and skip the placeholder marker.
        if ev.bid_ask_spread_bps is None:
            placeholders.append("bid_ask_spread_bps")
            spread_bps = 0.0
        else:
            spread_bps = float(ev.bid_ask_spread_bps)

        if ev.volume_24h is None:
            placeholders.append("volume_24h")
            volume_24h = 0.0
        else:
            volume_24h = float(ev.volume_24h)

        if ev.open_interest is None:
            placeholders.append("open_interest")
            open_interest = None
        else:
            open_interest = float(ev.open_interest)

        if not ev.next_funding_time:
            placeholders.append("next_funding_time")

        filled = len(_TRACKED_FIELDS) - len(set(placeholders) & set(_TRACKED_FIELDS))
        completeness = round(filled / len(_TRACKED_FIELDS), 4)

        snapshots.append(
            MarketSnapshot(
                ts=ev.ts,
                exchange=ev.exchange,
                symbol=canonical,
                canonical_symbol=canonical,
                venue_symbol=ev.venue_symbol,
                contract_type=inst.contract_type if inst else "perpetual",
                base_asset=inst.base_asset if inst else None,
                quote_asset=inst.quote_asset if inst else None,
                settle_asset=inst.settle_asset if inst else None,
                funding_interval_hours=ev.funding_interval_hours,
                funding_rate=ev.funding_rate,
                mark_price=mark,
                index_price=index,
                premium=premium,
                bid_ask_spread_bps=spread_bps,
                volume_24h=volume_24h,
                open_interest=open_interest,
                next_funding_time=ev.next_funding_time or ev.ts,
                source_type=source_type,
                field_completeness_score=completeness,
                placeholder_fields_json=json.dumps(sorted(set(placeholders))),
                normalization_version=NORMALIZATION_VERSION,
            )
        )
    return snapshots
