from pydantic import BaseModel


class MarketSnapshot(BaseModel):
    """Canonical, exchange-agnostic snapshot used by the training layer.

    All upstream (rollout / policy / training) code should read only from
    these fields. Connector-specific payloads live in `raw_funding_events`.
    """

    ts: str
    exchange: str
    symbol: str  # Kept for backward compatibility; mirrors `canonical_symbol`.
    canonical_symbol: str
    venue_symbol: str
    contract_type: str = "perpetual"
    base_asset: str | None = None
    quote_asset: str | None = None
    settle_asset: str | None = None
    funding_interval_hours: int = 8
    funding_rate: float
    mark_price: float
    index_price: float
    premium: float
    bid_ask_spread_bps: float = 0.0
    volume_24h: float = 0.0
    open_interest: float | None = None
    next_funding_time: str
    # Quality metadata (v3). Optional: legacy callers may omit them.
    source_type: str | None = None  # mock | demo | real_api | backfilled | synthetic_fill
    field_completeness_score: float | None = None  # 0..1
    placeholder_fields_json: str | None = None  # JSON array of field names
    normalization_version: str | None = None
