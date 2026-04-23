"""Exchange-agnostic connector interface.

Every exchange integration implements `ExchangeConnector`. Concrete
connectors may delegate to HTTP APIs, local fixtures, or mock generators.
Methods that a given exchange does not support should raise
`NotImplementedError` so the caller can fall back gracefully.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from funding_sim_lab.ingestion.types import (
    InstrumentInfo,
    RawFundingEvent,
    RawOpenInterestPoint,
    RawOrderbookSnapshot,
)


class ExchangeConnector(ABC):
    """Uniform interface for fetching perpetual market data from any venue."""

    #: Lowercase identifier used by the registry and CLI, e.g. "binance".
    exchange_name: str = ""

    #: True once the connector performs real work; stub connectors keep False.
    is_stub: bool = False

    @abstractmethod
    def list_supported_symbols(self) -> list[str]:
        """Return canonical symbols this connector advertises."""

    @abstractmethod
    def fetch_instruments(self) -> list[InstrumentInfo]:
        """Return instrument metadata for all supported perpetuals."""

    @abstractmethod
    def fetch_funding_history(
        self,
        symbols: list[str],
        limit: int = 100,
        end_time: datetime | None = None,
    ) -> list[RawFundingEvent]:
        """Return recent funding events for the given canonical symbols."""

    def fetch_mark_price_history(
        self,
        symbols: list[str],
        limit: int = 100,
        end_time: datetime | None = None,
    ) -> list[RawFundingEvent]:
        raise NotImplementedError(f"{self.exchange_name} does not provide mark price history")

    def fetch_index_price_history(
        self,
        symbols: list[str],
        limit: int = 100,
        end_time: datetime | None = None,
    ) -> list[RawFundingEvent]:
        raise NotImplementedError(f"{self.exchange_name} does not provide index price history")

    def fetch_market_metrics(
        self,
        symbols: list[str],
        limit: int = 100,
    ) -> list[RawFundingEvent]:
        """Return a **current-timestamp** market-metrics snapshot per symbol.

        Connectors that can hit open-interest / ticker / book endpoints
        emit one RawFundingEvent per symbol carrying as many of
        ``mark_price``, ``index_price``, ``funding_rate``,
        ``open_interest``, ``volume_24h`` and ``bid_ask_spread_bps`` as
        they truly observe. Missing fields stay ``None`` so the
        normalization layer correctly records placeholders.

        Unlike ``fetch_funding_history``, which returns historical
        rate-fixing events, this is a *point-in-time* view intended to
        populate canonical ``market_snapshots`` with enriched pair-level
        features (OI, volume, spread) that funding-history endpoints do
        not expose.

        ``limit`` is accepted for forward compatibility; current-snapshot
        endpoints ignore it.
        """
        raise NotImplementedError(
            f"{self.exchange_name} does not provide market-metrics snapshots"
        )

    def fetch_open_interest_history(
        self,
        symbols: list[str],
        limit: int = 100,
        end_time: datetime | None = None,
    ) -> list[RawOpenInterestPoint]:
        """Return a time series of open-interest points per symbol.

        Connectors that wire a public OI-history endpoint emit one
        :class:`RawOpenInterestPoint` per tick, in the exchange's native
        time granularity (typically 1h). The service layer aligns these
        points to canonical ``market_snapshots`` rows via nearest-match
        within a configurable tolerance.

        Default is ``NotImplementedError`` so the capability matrix and
        the service layer can fall back gracefully.
        """
        raise NotImplementedError(
            f"{self.exchange_name} does not provide open-interest history"
        )

    def fetch_orderbook_snapshot(
        self,
        symbols: list[str],
        levels: int = 10,
    ) -> list[RawOrderbookSnapshot]:
        """Return a current L2 order-book snapshot for each symbol.

        ``levels`` is the number of price levels (depth) requested per
        side; connectors may return fewer if the exchange imposes limits.
        Connectors that genuinely cannot provide L2 depth should raise
        ``NotImplementedError``.
        """
        raise NotImplementedError(
            f"{self.exchange_name} does not provide orderbook snapshots"
        )

    def normalize_symbol(self, raw_symbol: str) -> str:
        """Default identity normalization: concrete connectors can override."""
        return raw_symbol.upper()
