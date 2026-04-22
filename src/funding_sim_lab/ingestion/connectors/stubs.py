"""Stub connectors for real exchanges.

These exist so the registry / CLI can advertise which venues are *known*
even before network integrations are implemented. Each stub raises
`NotImplementedError` on any data-fetch call; replace them with real
implementations when ready.
"""
from __future__ import annotations

from datetime import datetime

from funding_sim_lab.ingestion.base import ExchangeConnector
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent


class _StubBase(ExchangeConnector):
    is_stub = True

    def list_supported_symbols(self) -> list[str]:
        return []

    def fetch_instruments(self) -> list[InstrumentInfo]:
        return []

    def fetch_funding_history(
        self,
        symbols: list[str],
        limit: int = 100,
        end_time: datetime | None = None,
    ) -> list[RawFundingEvent]:
        raise NotImplementedError(
            f"Connector '{self.exchange_name}' is a stub. Implement HTTP client to enable."
        )


class BinanceConnector(_StubBase):
    exchange_name = "binance"


class OkxConnector(_StubBase):
    exchange_name = "okx"


class BybitConnector(_StubBase):
    exchange_name = "bybit"


class BitgetConnector(_StubBase):
    exchange_name = "bitget"


class GateConnector(_StubBase):
    exchange_name = "gate"


class HyperliquidConnector(_StubBase):
    exchange_name = "hyperliquid"
