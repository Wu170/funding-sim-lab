from pydantic import BaseModel


class MarketSnapshot(BaseModel):
    ts: str
    exchange: str
    symbol: str
    funding_rate: float
    mark_price: float
    index_price: float
    premium: float
    bid_ask_spread_bps: float
    volume_24h: float
    next_funding_time: str
