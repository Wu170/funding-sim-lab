"""Exchange-agnostic connector interface.

Every exchange integration implements `ExchangeConnector`. Concrete
connectors may delegate to HTTP APIs, local fixtures, or mock generators.
Methods that a given exchange does not support should raise
`NotImplementedError` so the caller can fall back gracefully.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent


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

    def normalize_symbol(self, raw_symbol: str) -> str:
        """Default identity normalization: concrete connectors can override."""
        return raw_symbol.upper()
