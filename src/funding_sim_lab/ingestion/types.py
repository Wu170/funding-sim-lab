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
    """

    exchange: str
    venue_symbol: str
    ts: str  # ISO 8601
    funding_rate: float
    mark_price: float | None = None
    index_price: float | None = None
    next_funding_time: str | None = None
    funding_interval_hours: int = 8
    raw_payload: dict[str, Any] = Field(default_factory=dict)
