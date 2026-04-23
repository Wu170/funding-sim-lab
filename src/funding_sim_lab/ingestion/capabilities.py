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
    supports_open_interest: bool = False
    supports_live_stream: bool = False
    funding_interval_mode: str = "unknown"  # fixed | variable | unknown
    requires_auth: bool = False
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
            supports_open_interest=False,
            supports_live_stream=False,
            funding_interval_mode="variable",
            requires_auth=False,
            notes="Reference implementation: USDT-M perpetuals via public /fapi/v1 endpoints.",
        ),
        ConnectorCapability(
            exchange_name="okx",
            status="reference",
            supports_funding_history=True,
            supports_mark_price_history=False,
            supports_index_price_history=False,
            supports_instruments=True,
            supports_open_interest=False,
            supports_live_stream=False,
            funding_interval_mode="variable",
            requires_auth=False,
            notes=(
                "Reference implementation: USDT/USDC-margined SWAPs via public "
                "/api/v5/public endpoints. Funding history payload has no "
                "mark/index price -> those stay as placeholders."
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
            supports_live_stream=False,
            funding_interval_mode="fixed",
            requires_auth=False,
            notes=(
                "Reference implementation: linear USDT/USDC perps via public "
                "/v5/market/instruments-info, /v5/market/funding/history, and "
                "/v5/market/tickers. Ticker enrichment (mark/index/OI/volume/"
                "spread/next_funding_time) is attached to the LATEST event "
                "per symbol only — older history rows keep those fields as "
                "placeholders so we do not fake point-in-time values."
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
            supports_live_stream=False,
            funding_interval_mode="variable",
            requires_auth=False,
            notes=(
                "Reference implementation: USDT/USDC linear perps via public "
                "/api/v1/futures/market endpoints. Funding-history payload "
                "carries markPrice on every row -> mark_price is real for "
                "ALL rows (not just the latest one). Tickers give quoteVol; "
                "current funding_rate gives per-symbol fundingInterval + "
                "nextFundingTime which we attach to the latest row. No "
                "public open-interest or index-price endpoints."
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
