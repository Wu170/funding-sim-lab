"""A second deterministic connector that simulates a *different* venue.

Having two fully-working connectors lets us exercise multi-exchange
aggregation end-to-end (`DemoConnector` systematically offsets funding
rates and prices vs. `MockConnector`).
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from funding_sim_lab.ingestion.base import ExchangeConnector
from funding_sim_lab.ingestion.types import InstrumentInfo, RawFundingEvent


_BASE_PRICE: dict[str, float] = {"BTCUSDT": 65000.0, "ETHUSDT": 3200.0}


def _anchor_time() -> datetime:
    return datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


class DemoConnector(ExchangeConnector):
    exchange_name = "demo"
    is_stub = False

    _SYMBOLS = ("BTCUSDT", "ETHUSDT")

    def list_supported_symbols(self) -> list[str]:
        return list(self._SYMBOLS)

    def fetch_instruments(self) -> list[InstrumentInfo]:
        return [
            InstrumentInfo(
                exchange=self.exchange_name,
                venue_symbol=f"{s}-PERP",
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
        # Demo venue uses "<SYMBOL>-PERP"; canonical drops the suffix.
        return raw_symbol.upper().replace("-PERP", "")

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
                mark = _BASE_PRICE[sym] * (1.0 + 0.0011 * math.sin(h / 5.0 + 1.3))
                index = _BASE_PRICE[sym] * (1.0 + 0.0006 * math.sin(h / 6.0))
                # Offset to be structurally different from MockConnector.
                rate = round(
                    0.0001 * math.sin(h / 8.0 + hash(sym) % 7) - 0.00006,
                    8,
                )
                venue_sym = f"{sym}-PERP"
                out.append(
                    RawFundingEvent(
                        exchange=self.exchange_name,
                        venue_symbol=venue_sym,
                        ts=ts.isoformat(),
                        funding_rate=rate,
                        mark_price=round(mark, 4),
                        index_price=round(index, 4),
                        next_funding_time=next_funding.isoformat(),
                        funding_interval_hours=8,
                        raw_payload={
                            "instrument": venue_sym,
                            "rate": rate,
                            "time_iso": ts.isoformat(),
                        },
                    )
                )
        return out
