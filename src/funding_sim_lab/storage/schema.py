from __future__ import annotations

from sqlalchemy import Column, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class MarketSnapshotRow(Base):
    __tablename__ = "market_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ts = Column(String, index=True, nullable=False)
    exchange = Column(String, index=True, nullable=False)
    symbol = Column(String, index=True, nullable=False)
    funding_rate = Column(Float, nullable=False)
    mark_price = Column(Float, nullable=False)
    index_price = Column(Float, nullable=False)
    premium = Column(Float, nullable=False)
    bid_ask_spread_bps = Column(Float, nullable=False)
    volume_24h = Column(Float, nullable=False)
    next_funding_time = Column(String, nullable=False)


class CandidateDecisionRow(Base):
    __tablename__ = "candidate_decisions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ts = Column(String, index=True, nullable=False)
    model_version = Column(String, nullable=False)
    symbol = Column(String, index=True, nullable=False)
    long_venue = Column(String, nullable=False)
    short_venue = Column(String, nullable=False)
    score = Column(Float, nullable=False)
    expected_net_pnl_2_cycles = Column(Float, nullable=False)
    loss_probability = Column(Float, nullable=False)
    recommended_holding_cycles = Column(Integer, nullable=False)
    rationale_json = Column(Text, nullable=False)


class SimulatedTradeRow(Base):
    __tablename__ = "simulated_trades"

    id = Column(Integer, primary_key=True, autoincrement=True)
    sim_trade_id = Column(String, unique=True, nullable=False)
    symbol = Column(String, index=True, nullable=False)
    long_venue = Column(String, nullable=False)
    short_venue = Column(String, nullable=False)
    open_ts = Column(String, nullable=False)
    close_ts = Column(String, nullable=True)
    holding_cycles = Column(Integer, nullable=False)
    total_funding_received = Column(Float, nullable=False, default=0.0)
    total_fees = Column(Float, nullable=False, default=0.0)
    total_slippage = Column(Float, nullable=False, default=0.0)
    net_pnl = Column(Float, nullable=False, default=0.0)
    exit_reason = Column(String, nullable=True)


def init_db(db_url: str) -> None:
    engine = create_engine(db_url, future=True)
    Base.metadata.create_all(engine)
