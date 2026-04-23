"""Connector capability matrix.

Describes what each exchange connector *can* do without requiring a live
instance. The matrix drives CLI listings, backfill pre-checks, and
training-time filtering ("only use data sourced from connectors with
supports_funding_history=True").
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class ConnectorCapability:
    exchange_name: str
    status: str  # stub | mock | reference | production_ready
    supports_funding_history: bool = False
    supports_mark_price_history: bool = False
    supports_index_price_history: bool = False
    supports_instruments: bool = False
    supports_open_interest: bool = False  # legacy: True if OI available in any form
    supports_live_stream: bool = False
    funding_interval_mode: str = "unknown"  # fixed | variable | unknown
    requires_auth: bool = False
    # v4 market-metrics capabilities — only set True if actually implemented.
    supports_open_interest_current: bool = False
    supports_open_interest_history: bool = False
    supports_ticker_snapshot: bool = False
    supports_spread_snapshot: bool = False
    supports_volume_snapshot: bool = False
    # v5 orderbook depth capabilities
    supports_orderbook_snapshot: bool = False
    supports_orderbook_levels: int = 0  # max depth levels available (0 = none)
    notes: str = ""


_CAPABILITIES: dict[str, ConnectorCapability] = {}


def register_capability(cap: ConnectorCapability) -> None:
    _CAPABILITIES[cap.exchange_name.lower()] = cap


def get_capability(exchange: str) -> ConnectorCapability | None:
    return _CAPABILITIES.get(exchange.lower())


def list_capabilities() -> list[dict]:
    return [asdict(_CAPABILITIES[k]) for k in sorted(_CAPABILITIES.keys())]


def capability_matrix() -> dict[str, dict]:
    return {k: asdict(v) for k, v in _CAPABILITIES.items()}


def _bootstrap() -> None:
    for cap in (
        ConnectorCapability(
            exchange_name="mock",
            status="mock",
            supports_funding_history=True,
            supports_mark_price_history=True,
            supports_index_price_history=True,
            supports_instruments=True,
            funding_interval_mode="fixed",
            notes="Deterministic in-memory generator; used for tests and demos.",
        ),
        ConnectorCapability(
            exchange_name="demo",
            status="mock",
            supports_funding_history=True,
            supports_mark_price_history=True,
            supports_index_price_history=True,
            supports_instruments=True,
            funding_interval_mode="fixed",
            notes="Second deterministic venue to exercise cross-exchange paths.",
        ),
        ConnectorCapability(
            exchange_name="binance",
            status="reference",
            supports_funding_history=True,
            supports_mark_price_history=False,
            supports_index_price_history=False,
            supports_instruments=True,
            supports_open_interest=True,
            supports_open_interest_current=True,
            supports_open_interest_history=True,
            supports_ticker_snapshot=True,
            supports_spread_snapshot=True,
            supports_volume_snapshot=True,
            supports_orderbook_snapshot=True,
            supports_orderbook_levels=20,
            supports_live_stream=False,
            funding_interval_mode="variable",
            requires_auth=False,
            notes=(
                "Reference implementation: USDT-M perpetuals via public "
                "/fapi/v1 endpoints. Market-metrics snapshot combines "
                "premiumIndex (mark/index/lastFundingRate), openInterest, "
                "ticker/24hr (volume) and ticker/bookTicker (spread). OI "
                "history uses public /futures/data/openInterestHist. "
                "Orderbook snapshot via /fapi/v1/depth (up to 20 levels)."
            ),
        ),
        ConnectorCapability(
            exchange_name="okx",
            status="reference",
            supports_funding_history=True,
            supports_mark_price_history=False,
            supports_index_price_history=False,
            supports_instruments=True,
            supports_open_interest=True,
            supports_open_interest_current=True,
            supports_open_interest_history=True,
            supports_ticker_snapshot=True,
            supports_spread_snapshot=True,
            supports_volume_snapshot=True,
            supports_orderbook_snapshot=True,
            supports_orderbook_levels=20,
            supports_live_stream=False,
            funding_interval_mode="variable",
            requires_auth=False,
            notes=(
                "Reference implementation: USDT/USDC-margined SWAPs via public "
                "/api/v5 endpoints. Funding history payload has no "
                "mark/index price -> those stay as placeholders. Market-metrics "
                "snapshot uses mark-price, funding-rate, open-interest and "
                "/api/v5/market/ticker (volume + bid/ask). OI history via "
                "/api/v5/rubik/stat/contracts/open-interest-volume (ccy-level "
                "1H series). Orderbook snapshot via /api/v5/market/books (up to 20 levels)."
            ),
        ),
        ConnectorCapability(
            exchange_name="bybit",
            status="reference",
            supports_funding_history=True,
            supports_mark_price_history=False,
            supports_index_price_history=False,
            supports_instruments=True,
            supports_open_interest=True,
            supports_open_interest_current=True,
            supports_open_interest_history=True,
            supports_ticker_snapshot=True,
            supports_spread_snapshot=True,
            supports_volume_snapshot=True,
            supports_orderbook_snapshot=True,
            supports_orderbook_levels=20,
            supports_live_stream=False,
            funding_interval_mode="fixed",
            requires_auth=False,
            notes=(
                "Reference implementation: linear USDT/USDC perps via public "
                "/v5/market/instruments-info, /v5/market/funding/history, and "
                "/v5/market/tickers. A single /v5/market/tickers call yields "
                "mark/index/OI/volume/bid/ask/next_funding_time, which drives "
                "the market-metrics snapshot. OI history via "
                "/v5/market/open-interest?intervalTime=1h. Funding history "
                "still does not carry point-in-time mark/OI, so older rows "
                "remain placeholders. Orderbook snapshot via /v5/market/orderbook."
            ),
        ),
        ConnectorCapability(
            exchange_name="bitunix",
            status="reference",
            supports_funding_history=True,
            supports_mark_price_history=True,
            supports_index_price_history=False,
            supports_instruments=True,
            supports_open_interest=False,
            supports_open_interest_current=False,
            supports_open_interest_history=False,
            supports_ticker_snapshot=True,
            supports_spread_snapshot=False,
            supports_volume_snapshot=True,
            supports_orderbook_snapshot=True,
            supports_orderbook_levels=20,
            supports_live_stream=False,
            funding_interval_mode="variable",
            requires_auth=False,
            notes=(
                "Reference implementation: USDT/USDC linear perps via public "
                "/api/v1/futures/market endpoints. Funding-history payload "
                "carries markPrice on every row. Tickers expose quoteVol + "
                "lastPrice; current funding_rate gives fundingInterval + "
                "nextFundingTime. No public open-interest, index-price or "
                "spread history endpoints -> OI / index stay placeholders. "
                "Orderbook snapshot via /api/v1/futures/market/depth."
            ),
        ),
        ConnectorCapability(
            exchange_name="bitget",
            status="stub",
            funding_interval_mode="fixed",
            notes="Stub.",
        ),
        ConnectorCapability(
            exchange_name="gate",
            status="stub",
            funding_interval_mode="fixed",
            notes="Stub.",
        ),
        ConnectorCapability(
            exchange_name="hyperliquid",
            status="stub",
            funding_interval_mode="variable",
            notes="Stub.",
        ),
    ):
        register_capability(cap)


_bootstrap()


def assert_supports(exchange: str, action: str) -> tuple[bool, str]:
    """Return (ok, message) based on the capability matrix."""
    cap = get_capability(exchange)
    if cap is None:
        return False, f"No capability registered for '{exchange}'."
    if action == "funding_history":
        if not cap.supports_funding_history:
            return (
                False,
                f"Connector '{exchange}' does not advertise funding history (status={cap.status}).",
            )
    return True, ""


def filter_by(**predicates) -> Iterable[ConnectorCapability]:
    for cap in _CAPABILITIES.values():
        if all(getattr(cap, k, None) == v for k, v in predicates.items()):
            yield cap
