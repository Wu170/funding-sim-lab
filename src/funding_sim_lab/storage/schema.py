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
    # Quality metadata (v3)
    source_type = Column(String, nullable=True)
    field_completeness_score = Column(Float, nullable=True)
    placeholder_fields_json = Column(Text, nullable=True)
    normalization_version = Column(String, nullable=True)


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


class RawOpenInterestEventRow(Base):
    __tablename__ = "raw_open_interest_events"
    __table_args__ = (
        UniqueConstraint(
            "exchange", "venue_symbol", "ts", name="uq_raw_oi_exch_vsym_ts"
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    exchange = Column(String, index=True, nullable=False)
    venue_symbol = Column(String, index=True, nullable=False)
    ts = Column(String, index=True, nullable=False)
    open_interest = Column(Float, nullable=False)
    source_type = Column(String, nullable=True)
    ingestion_run_id = Column(Integer, nullable=True, index=True)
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
    # Legacy agent columns — kept for backward compat, filled by to_db_row()
    model_version = Column(String, nullable=False)
    symbol = Column(String, index=True, nullable=False)
    long_venue = Column(String, nullable=False)
    short_venue = Column(String, nullable=False)
    score = Column(Float, nullable=False)
    expected_net_pnl_2_cycles = Column(Float, nullable=False)
    loss_probability = Column(Float, nullable=False)
    recommended_holding_cycles = Column(Integer, nullable=False)
    rationale_json = Column(Text, nullable=False)
    # Phase-A policy layer additions (nullable — existing rows stay intact)
    canonical_symbol = Column(String, index=True, nullable=True)
    long_exchange = Column(String, index=True, nullable=True)
    short_exchange = Column(String, index=True, nullable=True)
    quality_tier = Column(String, nullable=True)
    recommended_notional = Column(Float, nullable=True)
    policy_name = Column(String, index=True, nullable=True)
    policy_version = Column(String, nullable=True)
    depth_feasible = Column(Boolean, nullable=True)
    decision_reason_json = Column(Text, nullable=True)
    # Phase-D experiment tagging
    experiment_name = Column(String, index=True, nullable=True)
    run_tag = Column(String, index=True, nullable=True)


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


class TrainingSampleRow(Base):
    __tablename__ = "training_samples"
    __table_args__ = (
        UniqueConstraint(
            "ts",
            "canonical_symbol",
            "long_exchange",
            "short_exchange",
            name="uq_training_samples_ts_sym_pair",
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)

    # identifiers
    ts = Column(String, index=True, nullable=False)
    canonical_symbol = Column(String, index=True, nullable=False)
    long_exchange = Column(String, index=True, nullable=False)
    short_exchange = Column(String, index=True, nullable=False)
    long_venue_symbol = Column(String, nullable=False)
    short_venue_symbol = Column(String, nullable=False)

    # current features
    funding_rate_long = Column(Float, nullable=False)
    funding_rate_short = Column(Float, nullable=False)
    # funding_diff is kept for backwards compatibility (= funding_rate_long - funding_rate_short
    # = -funding_edge). Prefer funding_edge / funding_edge_bps for training.
    funding_diff = Column(Float, nullable=False)
    funding_diff_bps = Column(Float, nullable=False)
    # Unified directional edge: short_rate - long_rate. Positive => long side pays, pair earns.
    funding_edge = Column(Float, nullable=True)
    funding_edge_bps = Column(Float, nullable=True)
    premium_long = Column(Float, nullable=False)
    premium_short = Column(Float, nullable=False)
    premium_diff = Column(Float, nullable=False)
    mark_price_long = Column(Float, nullable=False)
    mark_price_short = Column(Float, nullable=False)
    index_price_long = Column(Float, nullable=False)
    index_price_short = Column(Float, nullable=False)
    spread_cost_bps_est = Column(Float, nullable=False)
    volume_24h_long = Column(Float, nullable=False, default=0.0)
    volume_24h_short = Column(Float, nullable=False, default=0.0)
    open_interest_long = Column(Float, nullable=True)
    open_interest_short = Column(Float, nullable=True)
    funding_interval_hours_long = Column(Integer, nullable=False, default=8)
    funding_interval_hours_short = Column(Integer, nullable=False, default=8)

    # derived pair features (v3) — null when either side lacks the raw input
    open_interest_diff = Column(Float, nullable=True)
    open_interest_ratio = Column(Float, nullable=True)
    volume_ratio = Column(Float, nullable=True)
    mark_index_basis_long = Column(Float, nullable=True)
    mark_index_basis_short = Column(Float, nullable=True)
    basis_diff = Column(Float, nullable=True)

    # OI change features (v4) — null when the historical lookup is missing
    oi_change_1h_long = Column(Float, nullable=True)
    oi_change_1h_short = Column(Float, nullable=True)
    oi_change_diff_1h = Column(Float, nullable=True)
    oi_change_8h_long = Column(Float, nullable=True)
    oi_change_8h_short = Column(Float, nullable=True)
    oi_change_diff_8h = Column(Float, nullable=True)

    # labels
    label_net_pnl_1_cycle = Column(Float, nullable=True)
    label_net_pnl_2_cycles = Column(Float, nullable=True)
    label_net_pnl_3_cycles = Column(Float, nullable=True)
    label_net_pnl_4_cycles = Column(Float, nullable=True)
    label_positive_1_cycle = Column(Integer, nullable=True)
    label_positive_2_cycles = Column(Integer, nullable=True)
    label_positive_3_cycles = Column(Integer, nullable=True)
    label_positive_4_cycles = Column(Integer, nullable=True)
    label_best_holding_cycles = Column(Integer, nullable=True)

    # funding-only pnl (before cost) — enables cross-profile comparisons
    label_funding_pnl_1_cycle = Column(Float, nullable=True)
    label_funding_pnl_2_cycles = Column(Float, nullable=True)
    label_funding_pnl_3_cycles = Column(Float, nullable=True)
    label_funding_pnl_4_cycles = Column(Float, nullable=True)

    # cost model metadata (v1) — populated by costs.compute_trade_cost
    label_cost_profile = Column(String, nullable=True, index=True)
    label_cost_version = Column(String, nullable=True)
    label_notional = Column(Float, nullable=True)
    label_total_cost = Column(Float, nullable=True)

    # metadata
    data_quality_score = Column(Float, nullable=False, default=1.0)
    label_source = Column(String, nullable=False, default="realized_future_snapshots_v1")
    alignment_method = Column(String, nullable=True)
    alignment_tolerance_seconds = Column(Integer, nullable=True)
    label_horizon_count = Column(Integer, nullable=True)
    is_placeholder_data = Column(Boolean, nullable=True, default=False)
    feature_version = Column(String, nullable=True)
    label_version = Column(String, nullable=True)
    created_at = Column(String, nullable=False)

    # pair-level quality (v1) — populated by training.quality.compute_pair_quality
    long_field_completeness_score = Column(Float, nullable=True)
    short_field_completeness_score = Column(Float, nullable=True)
    long_source_type = Column(String, nullable=True)
    short_source_type = Column(String, nullable=True)
    long_placeholder_count = Column(Integer, nullable=True)
    short_placeholder_count = Column(Integer, nullable=True)
    pair_quality_score = Column(Float, nullable=True, index=True)
    quality_bucket = Column(String, nullable=True, index=True)
    is_real_real_pair = Column(Boolean, nullable=True, default=False)
    has_mark_price_both = Column(Boolean, nullable=True, default=False)
    has_volume_both = Column(Boolean, nullable=True, default=False)
    has_open_interest_both = Column(Boolean, nullable=True, default=False)
    has_spread_both = Column(Boolean, nullable=True, default=False)
    quality_version = Column(String, nullable=True)
    quality_reason_json = Column(Text, nullable=True)


class SymbolUniverseRow(Base):
    """Per-exchange instrument row for universe management.

    Updated by `sync-universe`; differs from `exchange_instruments` by
    tracking ``last_seen_at`` and by being the authoritative source for
    the universe-expansion CLI.
    """

    __tablename__ = "symbol_universe"
    __table_args__ = (
        UniqueConstraint("exchange", "venue_symbol", name="uq_symbol_universe_exch_vsym"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    canonical_symbol = Column(String, index=True, nullable=False)
    exchange = Column(String, index=True, nullable=False)
    venue_symbol = Column(String, nullable=False)
    is_perpetual = Column(Boolean, nullable=False, default=True)
    is_active = Column(Boolean, nullable=False, default=True)
    quote_asset = Column(String, nullable=True)
    base_asset = Column(String, nullable=True)
    settle_asset = Column(String, nullable=True)
    last_seen_at = Column(String, nullable=False)


class CoverageReportRow(Base):
    """Aggregate coverage snapshot written by `coverage-report`."""

    __tablename__ = "coverage_reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    report_name = Column(String, nullable=False)
    generated_at = Column(String, nullable=False, index=True)
    exchange_count = Column(Integer, nullable=False, default=0)
    symbol_count = Column(Integer, nullable=False, default=0)
    shared_symbol_count_2plus = Column(Integer, nullable=False, default=0)
    shared_symbol_count_3plus = Column(Integer, nullable=False, default=0)
    details_json = Column(Text, nullable=True)


class RawOrderbookSnapshotRow(Base):
    """One L2 order-book snapshot captured by ``snapshot-depth``."""

    __tablename__ = "raw_orderbook_snapshots"
    __table_args__ = (
        UniqueConstraint(
            "exchange", "venue_symbol", "ts",
            name="uq_raw_orderbook_exch_vsym_ts",
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    ts = Column(String, index=True, nullable=False)
    exchange = Column(String, index=True, nullable=False)
    venue_symbol = Column(String, index=True, nullable=False)
    canonical_symbol = Column(String, index=True, nullable=True)
    levels_requested = Column(Integer, nullable=False, default=10)

    # Raw side arrays stored as JSON text (best-first price/qty pairs)
    bids_json = Column(Text, nullable=False, default="[]")
    asks_json = Column(Text, nullable=False, default="[]")

    # Aggregated convenience columns — computed at insert time
    best_bid = Column(Float, nullable=True)
    best_ask = Column(Float, nullable=True)
    spread_bps = Column(Float, nullable=True)

    bid_depth_notional_1 = Column(Float, nullable=True)   # top-1 bid depth (USD)
    ask_depth_notional_1 = Column(Float, nullable=True)
    bid_depth_notional_5 = Column(Float, nullable=True)   # top-5 cumulative
    ask_depth_notional_5 = Column(Float, nullable=True)
    bid_depth_notional_10 = Column(Float, nullable=True)  # top-10 cumulative
    ask_depth_notional_10 = Column(Float, nullable=True)

    raw_payload_json = Column(Text, nullable=False, default="{}")
    # Parsing diagnostics — written by connectors on API / parse errors
    parse_status = Column(String, nullable=False, default="ok")
    parse_error = Column(String, nullable=True)
    depth_source = Column(String, nullable=False, default="l2_orderbook")


def _migrate_orderbook_columns(engine) -> None:
    """Non-destructive ALTER TABLE for columns added after initial schema.

    SQLite will raise if the column already exists; we swallow that error so
    this function is safe to call on both fresh and existing databases.
    """
    from sqlalchemy import text

    new_cols = [
        "ALTER TABLE raw_orderbook_snapshots ADD COLUMN parse_status TEXT DEFAULT 'ok'",
        "ALTER TABLE raw_orderbook_snapshots ADD COLUMN parse_error TEXT",
        "ALTER TABLE raw_orderbook_snapshots ADD COLUMN depth_source TEXT DEFAULT 'l2_orderbook'",
    ]
    with engine.connect() as conn:
        for sql in new_cols:
            try:
                conn.execute(text(sql))
                conn.commit()
            except Exception:
                pass  # column already exists


class OpportunitySnapshotRow(Base):
    """One opportunity snapshot written by ``monitor-shortlist``.

    Each row represents a single evaluation of a (symbol, long_exchange,
    short_exchange) triple at a point in time.  The quality_tier field
    summarises whether the opportunity met Tier A / B / C / none thresholds.
    """

    __tablename__ = "opportunity_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ts = Column(String, index=True, nullable=False)
    run_id = Column(String, index=True, nullable=False)
    canonical_symbol = Column(String, index=True, nullable=False)
    long_exchange = Column(String, index=True, nullable=False)
    short_exchange = Column(String, index=True, nullable=False)

    # Funding edge from historical tail stats
    funding_edge_bps = Column(Float, nullable=True)
    historical_p99_label_net_pnl_2c = Column(Float, nullable=True)

    # Depth evaluation
    depth_feasible = Column(Boolean, nullable=False, default=False)
    depth_adjusted_pnl_bps = Column(Float, nullable=True)
    total_entry_cost_bps = Column(Float, nullable=True)
    notional = Column(Float, nullable=False, default=5000.0)
    long_levels_consumed = Column(Integer, nullable=True)
    short_levels_consumed = Column(Integer, nullable=True)
    long_depth_top5_notional = Column(Float, nullable=True)
    short_depth_top5_notional = Column(Float, nullable=True)
    infeasibility_reason = Column(String, nullable=True)

    # Quality classification
    quality_tier = Column(String, nullable=False, default="none")  # A / B / C / none

    # Phase 7a — PoolScore + OpportunityScore (nullable for back-compat)
    pool_score = Column(Float, nullable=True)
    opportunity_score = Column(Float, nullable=True)
    pool_pass = Column(Boolean, nullable=True)
    opportunity_pass = Column(Boolean, nullable=True)
    pool_filter_reasons_json = Column(Text, nullable=True)
    opportunity_filter_reasons_json = Column(Text, nullable=True)
    pool_score_components_json = Column(Text, nullable=True)
    opportunity_score_components_json = Column(Text, nullable=True)
    missing_flags_json = Column(Text, nullable=True)

    # Full depth_evaluation dict for reprocessing
    raw_context_json = Column(Text, nullable=False, default="{}")


def _migrate_opportunity_table(engine) -> None:
    """Create opportunity_snapshots if it does not yet exist.

    ``create_all`` with ``checkfirst=True`` is used so repeated calls are safe.
    """
    OpportunitySnapshotRow.__table__.create(bind=engine, checkfirst=True)

    # Phase 7a — additive migration for older databases.
    from sqlalchemy import text

    new_cols = [
        "ALTER TABLE opportunity_snapshots ADD COLUMN pool_score REAL",
        "ALTER TABLE opportunity_snapshots ADD COLUMN opportunity_score REAL",
        "ALTER TABLE opportunity_snapshots ADD COLUMN pool_pass INTEGER",
        "ALTER TABLE opportunity_snapshots ADD COLUMN opportunity_pass INTEGER",
        "ALTER TABLE opportunity_snapshots ADD COLUMN pool_filter_reasons_json TEXT",
        "ALTER TABLE opportunity_snapshots ADD COLUMN opportunity_filter_reasons_json TEXT",
        "ALTER TABLE opportunity_snapshots ADD COLUMN pool_score_components_json TEXT",
        "ALTER TABLE opportunity_snapshots ADD COLUMN opportunity_score_components_json TEXT",
        "ALTER TABLE opportunity_snapshots ADD COLUMN missing_flags_json TEXT",
    ]
    with engine.connect() as conn:
        for sql in new_cols:
            try:
                conn.execute(text(sql))
                conn.commit()
            except Exception:
                pass  # column already exists


class PaperPositionRow(Base):
    """One virtual (paper) position created by ``paper-open-from-shortlist``.

    Lifecycle:  open → (funding_settled / signal_deteriorated / …) → closed / expired

    PnL fields use bps (basis points) to be consistent with the rest of the
    pipeline.  ``realized_net_pnl`` is the final headline metric:

        realized_net_pnl_bps = realized_funding_pnl_bps − realized_exit_cost_bps
    """

    __tablename__ = "paper_positions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String, index=True, nullable=False)
    opened_at = Column(String, index=True, nullable=False)
    closed_at = Column(String, nullable=True)

    canonical_symbol = Column(String, index=True, nullable=False)
    long_exchange = Column(String, index=True, nullable=False)
    short_exchange = Column(String, index=True, nullable=False)

    entry_notional = Column(Float, nullable=False, default=5000.0)
    entry_quality_tier = Column(String, nullable=False)         # A / B / C / none
    entry_depth_adjusted_pnl_bps = Column(Float, nullable=True)
    entry_funding_edge_bps = Column(Float, nullable=True)
    entry_total_cost_bps = Column(Float, nullable=True)
    entry_context_json = Column(Text, nullable=False, default="{}")

    # status: open / closed / expired
    status = Column(String, index=True, nullable=False, default="open")
    planned_holding_cycles = Column(Integer, nullable=False, default=1)
    actual_holding_cycles = Column(Integer, nullable=True)

    # Realized PnL fields (populated on close)
    realized_funding_pnl_bps = Column(Float, nullable=True)
    realized_exit_cost_bps = Column(Float, nullable=True)
    realized_net_pnl_bps = Column(Float, nullable=True)

    # Reason the position was closed
    close_reason = Column(String, nullable=True)    # funding_settled / signal_deteriorated / …

    # Funding rate captured at open (for expected PnL projection)
    long_funding_rate_at_open = Column(Float, nullable=True)
    short_funding_rate_at_open = Column(Float, nullable=True)
    funding_interval_hours = Column(Integer, nullable=False, default=8)

    # Expected next funding time at open (for auto-close trigger)
    expected_next_funding_at = Column(String, nullable=True)

    # Source opportunity snapshot
    opportunity_snapshot_id = Column(Integer, nullable=True)


class PaperPositionEventRow(Base):
    """Audit log for paper position lifecycle events.

    Events: opened / funding_settled / closed
    """

    __tablename__ = "paper_position_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    position_id = Column(Integer, index=True, nullable=False)
    ts = Column(String, index=True, nullable=False)
    event_type = Column(String, nullable=False)   # opened / funding_settled / closed
    details_json = Column(Text, nullable=False, default="{}")


def _migrate_paper_tables(engine) -> None:
    """Create paper_positions and paper_position_events if not yet present."""
    PaperPositionRow.__table__.create(bind=engine, checkfirst=True)
    PaperPositionEventRow.__table__.create(bind=engine, checkfirst=True)


class SignalEventRow(Base):
    """One standardised signal emitted when a qualifying opportunity is found.

    Signals are read-only records — they are never mutated after creation.
    ``delivery_status`` is set at write time and updated if a webhook is retried.

    Lifecycle: pending → delivered / failed / skipped
    """

    __tablename__ = "signal_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ts = Column(String, index=True, nullable=False)          # ISO-8601 UTC
    source_run_id = Column(String, index=True, nullable=False)

    canonical_symbol = Column(String, index=True, nullable=False)
    long_exchange = Column(String, index=True, nullable=False)
    short_exchange = Column(String, index=True, nullable=False)

    quality_tier = Column(String, nullable=False)            # A / B / C / none
    funding_edge_bps = Column(Float, nullable=True)
    depth_adjusted_pnl_bps = Column(Float, nullable=True)
    total_entry_cost_bps = Column(Float, nullable=True)
    notional = Column(Float, nullable=True)
    depth_feasible = Column(Boolean, nullable=False, default=True)
    expected_next_funding_at = Column(String, nullable=True)

    signal_type = Column(String, nullable=False)             # tier_a_opportunity / tier_b_opportunity
    signal_reason = Column(String, nullable=True)            # human-readable explanation

    # delivery
    delivery_status = Column(String, nullable=False, default="pending")   # pending / delivered / failed / skipped
    sinks_json = Column(Text, nullable=False, default="[]")               # list of sinks attempted

    # link to paper position opened as a result of this signal (optional)
    paper_position_id = Column(Integer, nullable=True, index=True)

    # full opportunity snapshot payload for replay
    payload_json = Column(Text, nullable=False, default="{}")


def _migrate_signal_events(engine) -> None:
    """Create signal_events table if not yet present."""
    SignalEventRow.__table__.create(bind=engine, checkfirst=True)


class SignalDecisionRow(Base):
    """Human-approval record linked to a signal_event.

    One signal can accumulate multiple decision rows (history), but only the
    most-recent row represents the current state.

    Lifecycle: new → acknowledged → approved / rejected → executed / expired
    """

    __tablename__ = "signal_decisions"

    id = Column(Integer, primary_key=True, autoincrement=True)

    signal_event_id = Column(Integer, index=True, nullable=False)

    # new / acknowledged / approved / rejected / executed / expired
    decision_status = Column(String, index=True, nullable=False, default="new")

    decision_reason = Column(Text, nullable=True)
    operator = Column(String, nullable=True)          # human or bot identifier

    created_at = Column(String, index=True, nullable=False)
    updated_at = Column(String, nullable=False)


def _migrate_signal_decisions(engine) -> None:
    """Create signal_decisions table if not yet present."""
    SignalDecisionRow.__table__.create(bind=engine, checkfirst=True)


class SimulationTickRow(Base):
    """One simulation tick — a single pass through the observe→decide→act loop.

    Written by ``run_simulation_tick`` in the orchestrator.
    """

    __tablename__ = "simulation_ticks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tick_id = Column(String, unique=True, nullable=False)
    ts = Column(String, index=True, nullable=False)

    symbols_json = Column(Text, nullable=False, default="[]")
    pairs_json = Column(Text, nullable=False, default="[]")

    opportunities_found = Column(Integer, nullable=False, default=0)
    candidates_generated = Column(Integer, nullable=False, default=0)
    paper_opened = Column(Integer, nullable=False, default=0)
    paper_skipped = Column(Integer, nullable=False, default=0)
    signals_emitted = Column(Integer, nullable=False, default=0)

    elapsed_ms = Column(Float, nullable=True)
    policy_name = Column(String, nullable=True)
    policy_version = Column(String, nullable=True)
    summary_json = Column(Text, nullable=False, default="{}")
    # Phase-D experiment tagging
    experiment_name = Column(String, index=True, nullable=True)
    run_tag = Column(String, index=True, nullable=True)


def _migrate_simulation_ticks(engine) -> None:
    """Create simulation_ticks table if not yet present."""
    SimulationTickRow.__table__.create(bind=engine, checkfirst=True)


def _migrate_candidate_decision_columns(engine) -> None:
    """Add Phase-A policy layer columns to existing candidate_decisions table.

    Safe to call on both fresh and existing databases — failures are swallowed.
    """
    from sqlalchemy import text

    new_cols = [
        "ALTER TABLE candidate_decisions ADD COLUMN canonical_symbol TEXT",
        "ALTER TABLE candidate_decisions ADD COLUMN long_exchange TEXT",
        "ALTER TABLE candidate_decisions ADD COLUMN short_exchange TEXT",
        "ALTER TABLE candidate_decisions ADD COLUMN quality_tier TEXT",
        "ALTER TABLE candidate_decisions ADD COLUMN recommended_notional REAL",
        "ALTER TABLE candidate_decisions ADD COLUMN policy_name TEXT",
        "ALTER TABLE candidate_decisions ADD COLUMN policy_version TEXT",
        "ALTER TABLE candidate_decisions ADD COLUMN depth_feasible INTEGER",
        "ALTER TABLE candidate_decisions ADD COLUMN decision_reason_json TEXT",
        "ALTER TABLE candidate_decisions ADD COLUMN experiment_name TEXT",
        "ALTER TABLE candidate_decisions ADD COLUMN run_tag TEXT",
        "ALTER TABLE simulation_ticks ADD COLUMN experiment_name TEXT",
        "ALTER TABLE simulation_ticks ADD COLUMN run_tag TEXT",
    ]
    with engine.connect() as conn:
        for sql in new_cols:
            try:
                conn.execute(text(sql))
                conn.commit()
            except Exception:
                pass  # column already exists


def init_db(db_url: str) -> None:
    engine = create_engine(db_url, future=True)
    Base.metadata.create_all(engine)
    _migrate_orderbook_columns(engine)
    _migrate_opportunity_table(engine)
    _migrate_paper_tables(engine)
    _migrate_signal_events(engine)
    _migrate_signal_decisions(engine)
    _migrate_candidate_decision_columns(engine)   # Phase A
    _migrate_simulation_ticks(engine)              # Phase B
