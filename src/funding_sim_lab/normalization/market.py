"""Convert raw exchange events into canonical `MarketSnapshot`s.

The normalization layer is the *only* place that knows about venue-specific
field quirks; everything above it reads canonical fields exclusively.
"""
from __future__ import annotations

from funding_sim_lab.data.snapshot import MarketSnapshot
from funding_sim_lab.ingestion.base import ExchangeConnector
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent
from funding_sim_lab.normalization.symbols import to_canonical


def _instruments_by_venue_symbol(
    instruments: list[InstrumentInfo],
) -> dict[str, InstrumentInfo]:
    return {inst.venue_symbol: inst for inst in instruments}


def normalize_funding_events(
    connector: ExchangeConnector,
    events: list[RawFundingEvent],
    instruments: list[InstrumentInfo] | None = None,
) -> list[MarketSnapshot]:
    """Convert raw funding events to canonical market snapshots.

    Missing optional fields (spread, volume, open_interest) are filled with
    safe defaults — downstream code should treat them as "unknown/zero".
    """
    inst_map = _instruments_by_venue_symbol(instruments or [])
    snapshots: list[MarketSnapshot] = []
    for ev in events:
        inst = inst_map.get(ev.venue_symbol)
        canonical = (
            inst.canonical_symbol if inst else to_canonical(connector, ev.venue_symbol)
        )
        mark = ev.mark_price if ev.mark_price is not None else 0.0
        index = ev.index_price if ev.index_price is not None else mark
        premium = 0.0 if not index else round((mark - index) / index, 8)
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
                bid_ask_spread_bps=0.0,
                volume_24h=0.0,
                open_interest=None,
                next_funding_time=ev.next_funding_time or ev.ts,
            )
        )
    return snapshots
