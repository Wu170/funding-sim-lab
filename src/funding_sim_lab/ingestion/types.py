"""Shared data types for the ingestion layer.

These types are intentionally exchange-agnostic: connectors return them,
the normalization layer consumes them, and storage persists the raw payloads.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class InstrumentInfo(BaseModel):
    """Metadata describing a single tradable contract on an exchange."""

    exchange: str
    venue_symbol: str
    canonical_symbol: str
    contract_type: str = "perpetual"
    base_asset: str | None = None
    quote_asset: str | None = None
    settle_asset: str | None = None
    funding_interval_hours: int = 8
    is_active: bool = True


class RawFundingEvent(BaseModel):
    """A raw funding rate observation as returned by an exchange.

    `raw_payload` keeps the original shape (exchange-private) so we can
    re-normalize later without re-fetching.

    The ticker-style optional fields (``open_interest``, ``volume_24h``,
    ``bid_ask_spread_bps``) are intentionally ``None`` by default: most
    funding-history endpoints don't include them. Connectors that enrich
    events with a separate ticker call can set them and the normalization
    layer will skip the placeholder marker for those fields.
    """

    exchange: str
    venue_symbol: str
    ts: str  # ISO 8601
    funding_rate: float
    mark_price: float | None = None
    index_price: float | None = None
    next_funding_time: str | None = None
    funding_interval_hours: int = 8
    open_interest: float | None = None
    volume_24h: float | None = None
    bid_ask_spread_bps: float | None = None
    raw_payload: dict[str, Any] = Field(default_factory=dict)


class RawOrderbookSnapshot(BaseModel):
    """A point-in-time L2 order-book snapshot.

    ``bids`` and ``asks`` are lists of ``[price, qty]`` pairs ordered
    best-first (highest bid first, lowest ask first). Connectors should
    include all levels they received; the depth-analysis layer will
    aggregate to top-1/5/10 as needed.
    """

    exchange: str
    venue_symbol: str
    ts: str  # ISO 8601
    bids: list[list[float]]  # [[price, qty], ...]  best-first
    asks: list[list[float]]  # [[price, qty], ...]  best-first
    levels_requested: int = 10
    raw_payload: dict[str, Any] = Field(default_factory=dict)
    # Parsing diagnostics — populated by connectors when API errors occur
    parse_status: str = "ok"  # "ok" | "api_error" | "empty_response" | "parse_error"
    parse_error: str | None = None   # human-readable reason when parse_status != "ok"
    depth_source: str = "l2_orderbook"  # "l2_orderbook" | "none"


class RawOpenInterestPoint(BaseModel):
    """A single historical open-interest observation.

    ``open_interest`` is expressed in the unit the exchange returns (coin
    units for most venues; contracts for some OKX paths). Normalizers keep
    the connector's native unit and rely on per-exchange consistency
    downstream — we only compute cross-exchange OI *ratios* from pairs
    that share the same unit conventionally.
    """

    exchange: str
    venue_symbol: str
    ts: str  # ISO 8601
    open_interest: float
    raw_payload: dict[str, Any] = Field(default_factory=dict)
