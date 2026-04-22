from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class MarketSnapshotRow(Base):
    __tablename__ = "market_snapshots"
    __table_args__ = (
        UniqueConstraint(
            "ts", "exchange", "venue_symbol", name="uq_market_snapshots_ts_exch_vsym"
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    ts = Column(String, index=True, nullable=False)
    exchange = Column(String, index=True, nullable=False)
    symbol = Column(String, index=True, nullable=False)
    canonical_symbol = Column(String, index=True, nullable=False)
    venue_symbol = Column(String, nullable=False)
    contract_type = Column(String, nullable=False, default="perpetual")
    base_asset = Column(String, nullable=True)
    quote_asset = Column(String, nullable=True)
    settle_asset = Column(String, nullable=True)
    funding_interval_hours = Column(Integer, nullable=False, default=8)
    funding_rate = Column(Float, nullable=False)
    mark_price = Column(Float, nullable=False)
    index_price = Column(Float, nullable=False)
    premium = Column(Float, nullable=False)
    bid_ask_spread_bps = Column(Float, nullable=False, default=0.0)
    volume_24h = Column(Float, nullable=False, default=0.0)
    open_interest = Column(Float, nullable=True)
    next_funding_time = Column(String, nullable=False)


class ExchangeInstrumentRow(Base):
    __tablename__ = "exchange_instruments"
    __table_args__ = (
        UniqueConstraint("exchange", "venue_symbol", name="uq_instruments_exch_vsym"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    exchange = Column(String, index=True, nullable=False)
    venue_symbol = Column(String, nullable=False)
    canonical_symbol = Column(String, index=True, nullable=False)
    contract_type = Column(String, nullable=False, default="perpetual")
    base_asset = Column(String, nullable=True)
    quote_asset = Column(String, nullable=True)
    settle_asset = Column(String, nullable=True)
    funding_interval_hours = Column(Integer, nullable=False, default=8)
    is_active = Column(Boolean, nullable=False, default=True)


class RawFundingEventRow(Base):
    __tablename__ = "raw_funding_events"
    __table_args__ = (
        UniqueConstraint(
            "exchange", "venue_symbol", "ts", name="uq_raw_funding_exch_vsym_ts"
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    exchange = Column(String, index=True, nullable=False)
    venue_symbol = Column(String, index=True, nullable=False)
    ts = Column(String, index=True, nullable=False)
    raw_funding_rate = Column(Float, nullable=False)
    mark_price = Column(Float, nullable=True)
    index_price = Column(Float, nullable=True)
    next_funding_time = Column(String, nullable=True)
    funding_interval_hours = Column(Integer, nullable=False, default=8)
    raw_payload_json = Column(Text, nullable=False, default="{}")


class IngestionRunRow(Base):
    __tablename__ = "ingestion_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    started_at = Column(String, nullable=False)
    finished_at = Column(String, nullable=True)
    exchange = Column(String, index=True, nullable=False)
    task = Column(String, nullable=False)
    symbols_json = Column(Text, nullable=False, default="[]")
    raw_inserted = Column(Integer, nullable=False, default=0)
    normalized_inserted = Column(Integer, nullable=False, default=0)
    status = Column(String, nullable=False, default="ok")
    message = Column(Text, nullable=True)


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
