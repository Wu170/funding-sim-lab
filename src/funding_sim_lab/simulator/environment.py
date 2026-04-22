from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SimulatedTrade:
    symbol: str
    long_venue: str
    short_venue: str
    open_price_long: float
    open_price_short: float
    holding_cycles: int
    accrued_funding: float = 0.0
    total_fees: float = 0.0
    total_slippage: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)

    def net_pnl(self) -> float:
        return self.accrued_funding - self.total_fees - self.total_slippage


class FundingSimulationEnvironment:
    def __init__(self, fee_bps: float = 5.0, slippage_bps: float = 3.0) -> None:
        self.fee_bps = fee_bps
        self.slippage_bps = slippage_bps

    def open_trade(
        self,
        symbol: str,
        long_venue: str,
        short_venue: str,
        open_price_long: float,
        open_price_short: float,
        holding_cycles: int,
    ) -> SimulatedTrade:
        trade = SimulatedTrade(
            symbol=symbol,
            long_venue=long_venue,
            short_venue=short_venue,
            open_price_long=open_price_long,
            open_price_short=open_price_short,
            holding_cycles=holding_cycles,
        )
        trade.events.append({"event": "ENTER"})
        return trade

    def settle_cycle(self, trade: SimulatedTrade, long_funding: float, short_funding: float, notional: float) -> None:
        funding_pnl = notional * (short_funding - long_funding)
        fee = notional * (self.fee_bps / 10000.0)
        slippage = notional * (self.slippage_bps / 10000.0)

        trade.accrued_funding += funding_pnl
        trade.total_fees += fee
        trade.total_slippage += slippage
        trade.events.append(
            {
                "event": "FUNDING_SETTLED",
                "funding_pnl": funding_pnl,
                "fee": fee,
                "slippage": slippage,
            }
        )
