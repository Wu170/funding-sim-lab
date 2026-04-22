"""Fully-deterministic in-memory connector used for tests and demos.

`MockConnector` is the reference implementation of `ExchangeConnector`. It
generates reproducible funding history for a small universe so we can
exercise the entire raw -> normalized -> training pipeline without touching
the network.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from funding_sim_lab.ingestion.base import ExchangeConnector
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent


_BASE_PRICE: dict[str, float] = {"BTCUSDT": 65000.0, "ETHUSDT": 3200.0}


def _anchor_time() -> datetime:
    return datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


class MockConnector(ExchangeConnector):
    exchange_name = "mock"
    is_stub = False

    _SYMBOLS = ("BTCUSDT", "ETHUSDT")

    def list_supported_symbols(self) -> list[str]:
        return list(self._SYMBOLS)

    def fetch_instruments(self) -> list[InstrumentInfo]:
        return [
            InstrumentInfo(
                exchange=self.exchange_name,
                venue_symbol=s,
                canonical_symbol=s,
                contract_type="perpetual",
                base_asset=s.replace("USDT", ""),
                quote_asset="USDT",
                settle_asset="USDT",
                funding_interval_hours=8,
                is_active=True,
            )
            for s in self._SYMBOLS
        ]

    def normalize_symbol(self, raw_symbol: str) -> str:
        return raw_symbol.upper()

    def fetch_funding_history(
        self,
        symbols: list[str],
        limit: int = 100,
        end_time: datetime | None = None,
    ) -> list[RawFundingEvent]:
        anchor = (end_time or _anchor_time()).replace(minute=0, second=0, microsecond=0)
        want = [s for s in symbols if s in self._SYMBOLS] or list(self._SYMBOLS)
        out: list[RawFundingEvent] = []
        for h in range(limit):
            ts = anchor - timedelta(hours=(limit - 1 - h))
            next_funding = ts + timedelta(hours=8 - (ts.hour % 8))
            for sym in want:
                mark = _BASE_PRICE[sym] * (1.0 + 0.0008 * math.sin(h / 6.0))
                index = _BASE_PRICE[sym] * (1.0 + 0.0006 * math.sin(h / 6.0))
                rate = round(0.0001 * math.sin(h / 8.0 + hash(sym) % 7), 8)
                out.append(
                    RawFundingEvent(
                        exchange=self.exchange_name,
                        venue_symbol=sym,
                        ts=ts.isoformat(),
                        funding_rate=rate,
                        mark_price=round(mark, 4),
                        index_price=round(index, 4),
                        next_funding_time=next_funding.isoformat(),
                        funding_interval_hours=8,
                        raw_payload={
                            "symbol": sym,
                            "fundingRate": rate,
                            "markPrice": round(mark, 4),
                            "fundingTime": int(ts.timestamp() * 1000),
                        },
                    )
                )
        return out
