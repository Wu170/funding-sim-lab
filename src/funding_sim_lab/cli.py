import json
import time
from typing import List, Optional

import typer

from funding_sim_lab.costs import (
    compare_cost_profiles as _compare_cost_profiles,
    describe_profile as _describe_profile,
    list_profiles as _list_profiles,
)
from funding_sim_lab.costs.profiles import DEFAULT_PROFILE_NAME
from funding_sim_lab.ingestion import backfill_funding as _backfill_funding
from funding_sim_lab.ingestion import backfill_market_metrics as _backfill_market_metrics
from funding_sim_lab.ingestion import backfill_open_interest as _backfill_open_interest
from funding_sim_lab.ingestion import list_connectors as _list_connectors
from funding_sim_lab.ingestion import seed_mock_market_data
from funding_sim_lab.ingestion import snapshot_orderbook_depth as _snapshot_orderbook_depth
from funding_sim_lab.ingestion.capabilities import list_capabilities
from funding_sim_lab.modeling.train import evaluate_baseline as _evaluate_baseline
from funding_sim_lab.modeling.train import train_baseline as _train_baseline
from funding_sim_lab.pipelines.backfill_universe import run_backfill_universe as _run_backfill_universe
from funding_sim_lab.pipelines.rollout import run_demo_rollout
from funding_sim_lab.settings import load_settings
from funding_sim_lab.storage.repository import (
    build_shortlist,
    by_pair_tail_stats,
    by_symbol_pair_tail_stats,
    by_symbol_tail_stats,
    count_market_snapshots,
    count_raw_funding_events,
    count_training_samples,
    fetch_ingestion_runs,
    fetch_instruments,
    fetch_market_snapshots,
    fetch_opportunity_snapshots,
    fetch_paper_positions,
    fetch_training_samples,
    insert_opportunity_snapshots,
    opportunity_report,
    paper_position_report,
    training_quality_report,
)
from funding_sim_lab.training import build_training_samples
from funding_sim_lab.universe import (
    build_universe_summary as _build_universe_summary,
    coverage_report as _coverage_report,
    sync_universe as _sync_universe,
)
from funding_sim_lab.universe.service import (
    REAL_EXCHANGES,
    get_preset_symbols as _get_preset_symbols,
    select_backfill_symbols as _select_backfill_symbols,
)


app = typer.Typer(help="Funding simulation lab CLI")


@app.callback()
def main() -> None:
    """Funding simulation lab CLI."""
    return None


@app.command()
def demo() -> None:
    """Run a tiny demo rollout."""
    result = run_demo_rollout()
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("list-connectors")
def list_connectors_cmd() -> None:
    """Show all registered exchange connectors and their stub status."""
    typer.echo(json.dumps(_list_connectors(), ensure_ascii=False, indent=2))


@app.command("list-connector-capabilities")
def list_connector_capabilities_cmd() -> None:
    """Print the capability matrix for all registered connectors."""
    typer.echo(json.dumps(list_capabilities(), ensure_ascii=False, indent=2))


@app.command("show-ingestion-runs")
def show_ingestion_runs_cmd(
    limit: int = typer.Option(20, "--limit"),
) -> None:
    """Print the most recent ingestion runs as JSON."""
    db_url = load_settings().app.db_url
    typer.echo(
        json.dumps(
            fetch_ingestion_runs(db_url=db_url, limit=limit),
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("list-instruments")
def list_instruments_cmd(
    exchange: Optional[str] = typer.Option(None, "--exchange"),
    limit: int = typer.Option(50, "--limit"),
) -> None:
    """List known instruments, optionally filtered by exchange."""
    db_url = load_settings().app.db_url
    rows = fetch_instruments(db_url, exchange=exchange, limit=limit)
    typer.echo(json.dumps(rows, ensure_ascii=False, indent=2))


@app.command("seed-market-data")
def seed_market_data(
    hours: int = typer.Option(24, "--hours"),
) -> None:
    """Seed DB via built-in mock + demo connectors."""
    db_url = load_settings().app.db_url
    inserted = seed_mock_market_data(db_url=db_url, hours=hours)
    typer.echo(json.dumps({"inserted": inserted, "hours": hours, "db_url": db_url}, indent=2))


@app.command("show-market-data")
def show_market_data(
    limit: int = typer.Option(10, "--limit"),
) -> None:
    """Print the first N canonical market snapshots as JSON."""
    db_url = load_settings().app.db_url
    rows = fetch_market_snapshots(db_url=db_url, limit=limit)
    typer.echo(json.dumps(rows, ensure_ascii=False, indent=2))


@app.command("count-market-data")
def count_market_data() -> None:
    """Print counts for market_snapshots and raw_funding_events tables."""
    db_url = load_settings().app.db_url
    typer.echo(
        json.dumps(
            {
                "market_snapshots": count_market_snapshots(db_url),
                "raw_funding_events": count_raw_funding_events(db_url),
                "db_url": db_url,
            },
            indent=2,
        )
    )


@app.command(
    "backfill-funding",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": False},
)
def backfill_funding_cmd(
    ctx: typer.Context,
    exchange: str = typer.Option(..., "--exchange"),
    symbols: list[str] = typer.Option(..., "--symbols"),
    limit: int = typer.Option(100, "--limit"),
) -> None:
    """Backfill funding history for any registered connector.

    ``--symbols`` accepts one or more symbols. You may pass them as repeated
    flags (``--symbols BTCUSDT --symbols ETHUSDT``), comma-separated
    (``--symbols BTCUSDT,ETHUSDT``), or space-separated after a single flag
    (``--symbols BTCUSDT ETHUSDT``).
    Stub connectors return status=unsupported with a clear message.
    """
    collected: list[str] = []
    for raw in list(symbols) + list(ctx.args):
        for part in str(raw).replace(",", " ").split():
            if part:
                collected.append(part)
    db_url = load_settings().app.db_url
    try:
        result = _backfill_funding(
            db_url=db_url, exchange=exchange, symbols=collected, limit=limit
        )
    except KeyError as exc:
        result = {"status": "error", "message": str(exc)}
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command(
    "backfill-market-metrics",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": False},
)
def backfill_market_metrics_cmd(
    ctx: typer.Context,
    exchange: str = typer.Option(..., "--exchange"),
    symbols: list[str] = typer.Option(..., "--symbols"),
    limit: int = typer.Option(100, "--limit"),
) -> None:
    """Fetch a current-ts OI / ticker / volume / spread snapshot and persist
    one canonical ``market_snapshots`` row per symbol.

    Connectors that don't implement the snapshot return status=stub.
    """
    collected: list[str] = []
    for raw in list(symbols) + list(ctx.args):
        for part in str(raw).replace(",", " ").split():
            if part:
                collected.append(part)
    db_url = load_settings().app.db_url
    try:
        result = _backfill_market_metrics(
            db_url=db_url, exchange=exchange, symbols=collected, limit=limit
        )
    except KeyError as exc:
        result = {"status": "error", "message": str(exc)}
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command(
    "backfill-open-interest",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": False},
)
def backfill_open_interest_cmd(
    ctx: typer.Context,
    exchange: str = typer.Option(..., "--exchange"),
    symbols: list[str] = typer.Option(..., "--symbols"),
    limit: int = typer.Option(100, "--limit"),
    alignment_tolerance_seconds: int = typer.Option(
        3600, "--alignment-tolerance-seconds"
    ),
) -> None:
    """Fetch OI history, persist raw points, and update existing
    ``market_snapshots`` rows in-place with aligned open_interest values.

    Connectors without ``supports_open_interest_history=True`` return
    ``status=unsupported``.
    """
    collected: list[str] = []
    for raw in list(symbols) + list(ctx.args):
        for part in str(raw).replace(",", " ").split():
            if part:
                collected.append(part)
    db_url = load_settings().app.db_url
    try:
        result = _backfill_open_interest(
            db_url=db_url,
            exchange=exchange,
            symbols=collected,
            limit=limit,
            alignment_tolerance_seconds=alignment_tolerance_seconds,
        )
    except KeyError as exc:
        result = {"status": "error", "message": str(exc)}
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("build-training-samples")
def build_training_samples_cmd(
    lookahead_cycles: int = typer.Option(4, "--lookahead-cycles"),
    start_ts: Optional[str] = typer.Option(None, "--start-ts"),
    end_ts: Optional[str] = typer.Option(None, "--end-ts"),
    limit_symbols: Optional[list[str]] = typer.Option(None, "--limit-symbols"),
    symbols: Optional[list[str]] = typer.Option(None, "--symbols"),
    exchanges: Optional[list[str]] = typer.Option(None, "--exchanges"),
    alignment_tolerance_seconds: int = typer.Option(
        0, "--alignment-tolerance-seconds"
    ),
    min_quality_score: Optional[float] = typer.Option(
        None, "--min-quality-score",
        help="Drop samples with pair_quality_score below this threshold.",
    ),
    require_real_real: bool = typer.Option(
        False, "--require-real-real",
        help="Keep only samples where BOTH sides are source_type=real_api.",
    ),
    require_mark_price_both: bool = typer.Option(
        False, "--require-mark-price-both"
    ),
    require_volume_both: bool = typer.Option(False, "--require-volume-both"),
    require_open_interest_both: bool = typer.Option(
        False, "--require-open-interest-both"
    ),
    require_spread_both: bool = typer.Option(False, "--require-spread-both"),
    cost_profile: str = typer.Option(
        DEFAULT_PROFILE_NAME, "--cost-profile",
        help=f"One of {_list_profiles()}. Default {DEFAULT_PROFILE_NAME} reproduces the legacy 4bps assumption.",
    ),
    notional: float = typer.Option(
        10_000.0, "--notional",
        help="Base dollar notional per leg. Effective value depends on --notional-mode.",
    ),
    notional_mode: str = typer.Option(
        "fixed", "--notional-mode",
        help="fixed | quality_scaled. quality_scaled multiplies base notional by pair_quality_score (floor 0.25x).",
    ),
) -> None:
    """Build pairwise training samples from market_snapshots and persist them."""
    db_url = load_settings().app.db_url
    summary = build_training_samples(
        db_url=db_url,
        lookahead_cycles=lookahead_cycles,
        start_ts=start_ts,
        end_ts=end_ts,
        limit_symbols=list(limit_symbols) if limit_symbols else None,
        symbols=list(symbols) if symbols else None,
        exchanges=list(exchanges) if exchanges else None,
        alignment_tolerance_seconds=alignment_tolerance_seconds,
        min_quality_score=min_quality_score,
        require_real_real=require_real_real,
        require_mark_price_both=require_mark_price_both,
        require_volume_both=require_volume_both,
        require_open_interest_both=require_open_interest_both,
        require_spread_both=require_spread_both,
        cost_profile=cost_profile,
        notional=notional,
        notional_mode=notional_mode,
    )
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@app.command("count-training-samples")
def count_training_samples_cmd() -> None:
    """Print the total number of rows in training_samples."""
    db_url = load_settings().app.db_url
    typer.echo(
        json.dumps(
            {"training_samples": count_training_samples(db_url), "db_url": db_url},
            indent=2,
        )
    )


@app.command("show-training-samples")
def show_training_samples_cmd(
    limit: int = typer.Option(10, "--limit"),
    min_quality_score: Optional[float] = typer.Option(None, "--min-quality-score"),
    quality_bucket: Optional[str] = typer.Option(
        None, "--quality-bucket", help="high | medium | low"
    ),
    real_real_only: bool = typer.Option(False, "--real-real-only"),
) -> None:
    """Print training samples as JSON, with optional quality filters."""
    db_url = load_settings().app.db_url
    rows = fetch_training_samples(
        db_url=db_url,
        limit=limit,
        min_quality_score=min_quality_score,
        quality_bucket=quality_bucket,
        real_real_only=real_real_only,
    )
    typer.echo(json.dumps(rows, ensure_ascii=False, indent=2))


@app.command("training-quality-report")
def training_quality_report_cmd() -> None:
    """Print an aggregate quality distribution over training_samples."""
    db_url = load_settings().app.db_url
    typer.echo(
        json.dumps(training_quality_report(db_url), ensure_ascii=False, indent=2)
    )


@app.command("train-baseline")
def train_baseline_cmd(
    target: str = typer.Option(
        "label_positive_2_cycles", "--target",
        help="Classification target column on training_samples.",
    ),
    model: str = typer.Option(
        "logistic", "--model", help="logistic | hgbt"
    ),
    min_quality_score: Optional[float] = typer.Option(None, "--min-quality-score"),
    quality_bucket: Optional[str] = typer.Option(
        None, "--quality-bucket", help="high | medium | low"
    ),
    real_real_only: bool = typer.Option(False, "--real-real-only"),
    use_sample_weight: bool = typer.Option(
        True, "--use-sample-weight/--no-use-sample-weight",
        help="Use pair_quality_score as sample_weight during fit.",
    ),
    test_fraction: float = typer.Option(0.2, "--test-fraction"),
) -> None:
    """Train a baseline classifier on training_samples and save artifacts."""
    db_url = load_settings().app.db_url
    result = _train_baseline(
        db_url=db_url,
        target=target,
        model_kind=model,
        min_quality_score=min_quality_score,
        quality_bucket=quality_bucket,
        real_real_only=real_real_only,
        use_sample_weight=use_sample_weight,
        test_fraction=test_fraction,
    )
    typer.echo(json.dumps(result.summary, ensure_ascii=False, indent=2))


@app.command("evaluate-baseline")
def evaluate_baseline_cmd(
    model_path: Optional[str] = typer.Option(
        None, "--model-path",
        help="Path to a saved .joblib bundle. Defaults to artifacts/models/latest.joblib.",
    ),
    min_quality_score: Optional[float] = typer.Option(None, "--min-quality-score"),
    quality_bucket: Optional[str] = typer.Option(None, "--quality-bucket"),
    real_real_only: bool = typer.Option(False, "--real-real-only"),
    test_fraction: float = typer.Option(0.2, "--test-fraction"),
) -> None:
    """Re-evaluate the latest (or a given) baseline model on the holdout split."""
    db_url = load_settings().app.db_url
    result = _evaluate_baseline(
        db_url=db_url,
        model_path=model_path,
        min_quality_score=min_quality_score,
        quality_bucket=quality_bucket,
        real_real_only=real_real_only,
        test_fraction=test_fraction,
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("compare-baselines")
def compare_baselines_cmd(
    target: str = typer.Option("label_positive_2_cycles", "--target"),
    model: str = typer.Option("logistic", "--model"),
) -> None:
    """Train three baselines (all real / quality>=0.25 / bucket=high) and compare."""
    db_url = load_settings().app.db_url
    configs = [
        {"name": "A_real_only", "real_real_only": True,
         "min_quality_score": None, "quality_bucket": None},
        {"name": "B_mid_plus_quality", "real_real_only": True,
         "min_quality_score": 0.25, "quality_bucket": None},
        {"name": "C_high_bucket", "real_real_only": True,
         "min_quality_score": None, "quality_bucket": "high"},
    ]
    runs = []
    for cfg in configs:
        try:
            r = _train_baseline(
                db_url=db_url, target=target, model_kind=model,
                min_quality_score=cfg["min_quality_score"],
                quality_bucket=cfg["quality_bucket"],
                real_real_only=cfg["real_real_only"],
                use_sample_weight=True,
            )
            runs.append({"config": cfg["name"], "summary": r.summary})
        except Exception as exc:  # noqa: BLE001  (report-and-continue)
            runs.append({"config": cfg["name"], "error": str(exc)})
    typer.echo(json.dumps({"runs": runs}, ensure_ascii=False, indent=2))


@app.command("show-cost-profile")
def show_cost_profile_cmd(
    profile: Optional[str] = typer.Option(
        None, "--profile", help="Profile name. Omit to list all profiles.",
    ),
) -> None:
    """Print cost-profile parameters (fees / slippage / notes) as JSON."""
    if profile is None:
        typer.echo(
            json.dumps(
                {
                    "profiles": [_describe_profile(name) for name in _list_profiles()],
                    "default": DEFAULT_PROFILE_NAME,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    typer.echo(json.dumps(_describe_profile(profile), ensure_ascii=False, indent=2))


@app.command("compare-cost-profiles")
def compare_cost_profiles_cmd(
    horizon: int = typer.Option(2, "--horizon-cycles"),
    min_quality_score: Optional[float] = typer.Option(
        None, "--min-quality-score"
    ),
    real_real_only: bool = typer.Option(False, "--real-real-only"),
) -> None:
    """Re-score existing training_samples under every cost profile and
    compare positive-rate / top-k PnL."""
    db_url = load_settings().app.db_url
    typer.echo(
        json.dumps(
            _compare_cost_profiles(
                db_url=db_url,
                horizon=horizon,
                min_quality_score=min_quality_score,
                real_real_only=real_real_only,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("sync-universe")
def sync_universe_cmd(
    exchanges: Optional[list[str]] = typer.Option(
        None, "--exchanges",
        help="Exchanges to sync. Defaults to all four real exchanges.",
    ),
    usdt_only: bool = typer.Option(
        True, "--usdt-only/--no-usdt-only",
        help="Keep only USDT-denominated perpetuals.",
    ),
) -> None:
    """Fetch instruments from real connectors and update the symbol_universe table."""
    db_url = load_settings().app.db_url
    result = _sync_universe(
        db_url=db_url,
        exchanges=list(exchanges) if exchanges else None,
        prioritize_usdt=usdt_only,
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("show-universe")
def show_universe_cmd(
    min_exchange_count: int = typer.Option(
        2, "--min-exchange-count",
        help="Minimum number of exchanges a symbol must appear on.",
    ),
    limit: int = typer.Option(30, "--limit", help="Maximum symbols to display."),
) -> None:
    """Show canonical symbols shared across multiple exchanges."""
    db_url = load_settings().app.db_url
    result = _build_universe_summary(
        db_url=db_url,
        min_exchange_count=min_exchange_count,
        limit=limit,
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command(
    "backfill-universe",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": False},
)
def backfill_universe_cmd(
    ctx: typer.Context,
    days: int = typer.Option(30, "--days", help="Approximate history window in days."),
    symbols_limit: int = typer.Option(
        20, "--symbols-limit",
        help="Maximum number of symbols to backfill (sorted by priority whitelist).",
    ),
    min_exchange_count: int = typer.Option(
        2, "--min-exchange-count",
        help="Minimum exchanges a symbol must share to be selected.",
    ),
    exchanges: Optional[list[str]] = typer.Option(
        None, "--exchanges",
        help="Exchanges to backfill. Defaults to all four real exchanges.",
    ),
    include_market_metrics: bool = typer.Option(
        True, "--include-market-metrics/--no-market-metrics",
    ),
    include_open_interest: bool = typer.Option(
        True, "--include-open-interest/--no-open-interest",
    ),
    alignment_tolerance_seconds: int = typer.Option(
        3600, "--alignment-tolerance-seconds",
    ),
    symbols_override: Optional[list[str]] = typer.Option(
        None, "--symbols",
        help="Override auto-selected symbols with an explicit list.",
    ),
    symbols_preset: Optional[str] = typer.Option(
        None, "--symbols-preset",
        help="Named symbol preset to use (e.g. 'liquid10', 'liquid20'). "
             "Overrides --symbols and auto-selection.",
    ),
    chunk_hours: Optional[int] = typer.Option(
        None, "--chunk-hours",
        help="Split the history window into chunks of this many hours. "
             "Useful for reliable large-scale backfill (e.g. 24 or 48).",
    ),
    resume: bool = typer.Option(
        False, "--resume/--no-resume",
        help="Skip exchange/task pairs that already have a successful ingestion run.",
    ),
) -> None:
    """Batch-backfill funding / metrics / OI for the shared symbol universe.

    Symbols are auto-selected from the universe DB (run sync-universe first),
    sorted by the priority whitelist, capped at --symbols-limit.

    Use --symbols-preset liquid10 (or liquid20) to pick a named symbol set.
    Use --chunk-hours 24 --resume for reliable multi-day backfill with restart
    support.
    """
    db_url = load_settings().app.db_url
    target_exchanges = [e.lower() for e in (list(exchanges) if exchanges else REAL_EXCHANGES)]

    if symbols_preset:
        try:
            selected_symbols = _get_preset_symbols(symbols_preset)
        except ValueError as exc:
            typer.echo(json.dumps({"error": str(exc)}, indent=2))
            raise typer.Exit(code=1) from exc
    elif symbols_override:
        collected: list[str] = []
        for raw in list(symbols_override) + list(ctx.args):
            for part in str(raw).replace(",", " ").split():
                if part:
                    collected.append(part)
        selected_symbols = collected
    else:
        selected_symbols = _select_backfill_symbols(
            db_url=db_url,
            min_exchange_count=min_exchange_count,
            symbols_limit=symbols_limit,
            exchanges=target_exchanges,
        )

    if not selected_symbols:
        typer.echo(
            json.dumps(
                {
                    "error": "No symbols found. Run `sync-universe` first, then retry.",
                    "symbols_limit": symbols_limit,
                    "min_exchange_count": min_exchange_count,
                },
                indent=2,
            )
        )
        raise typer.Exit(code=1)

    chunk_info = f" chunk_hours={chunk_hours}" if chunk_hours else ""
    resume_info = " resume=True" if resume else ""
    typer.echo(
        f"[backfill-universe] Selected {len(selected_symbols)} symbols "
        f"across {len(target_exchanges)} exchanges ({days}d window{chunk_info}{resume_info})"
    )

    def _progress(step: str, exchange: str, detail: str) -> None:
        typer.echo(f"  [{exchange}] {step}: {detail}")

    summary = _run_backfill_universe(
        db_url=db_url,
        symbols=selected_symbols,
        exchanges=target_exchanges,
        days=days,
        include_market_metrics=include_market_metrics,
        include_open_interest=include_open_interest,
        alignment_tolerance_seconds=alignment_tolerance_seconds,
        progress_callback=_progress,
        chunk_hours=chunk_hours,
        resume=resume,
    )
    summary["selected_symbols"] = selected_symbols
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@app.command("coverage-report")
def coverage_report_cmd(
    report_name: str = typer.Option("default", "--report-name"),
    save: bool = typer.Option(True, "--save/--no-save", help="Persist the report to DB."),
) -> None:
    """Print a coverage report: universe counts + training sample quality."""
    db_url = load_settings().app.db_url
    result = _coverage_report(db_url=db_url, report_name=report_name, save=save)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("tail-opportunity-report")
def tail_opportunity_report_cmd(
    sort_by: str = typer.Option(
        "p99_label_net_pnl_2_cycles",
        "--sort-by",
        help=(
            "Field to sort by. Options: p99_label_net_pnl_2_cycles, "
            "max_label_net_pnl_2_cycles, p99_funding_edge_bps, "
            "positive_label_rate, top10_avg_pnl."
        ),
    ),
    top_k: int = typer.Option(
        10,
        "--top-k",
        help="Number of top records to show per dimension.",
    ),
    shortlist: bool = typer.Option(
        True,
        "--shortlist/--no-shortlist",
        help="Include shortlist (top symbols/pairs/symbol-pairs) in output.",
    ),
) -> None:
    """Tail opportunity report: which symbol/pair/combo drives the fat tail.

    Outputs three sections:
      by_symbol       — per-symbol tail stats sorted by --sort-by
      by_pair         — per exchange-pair tail stats sorted by --sort-by
      by_symbol_pair  — per (symbol, exchange-pair) stats sorted by --sort-by

    When --shortlist is enabled (default), also outputs a shortlist of the
    top symbols, pairs, and combos by p99_label_net_pnl_2_cycles — intended
    as the decision surface for whether to proceed with L2-depth data.
    """
    db_url = load_settings().app.db_url

    result: dict = {
        "sort_by": sort_by,
        "top_k": top_k,
        "by_symbol": by_symbol_tail_stats(db_url, sort_by=sort_by, limit=top_k),
        "by_pair": by_pair_tail_stats(db_url, sort_by=sort_by, limit=top_k),
        "by_symbol_pair": by_symbol_pair_tail_stats(db_url, sort_by=sort_by, limit=top_k),
    }

    if shortlist:
        sl = build_shortlist(db_url, top_k=top_k)
        result["shortlist"] = sl

    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command(
    "snapshot-depth",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": False},
)
def snapshot_depth_cmd(
    ctx: typer.Context,
    exchange: str = typer.Option(..., "--exchange", help="Exchange name (binance|okx|bybit|bitunix)."),
    symbols: list[str] = typer.Option(..., "--symbols", help="One or more canonical symbols."),
    levels: int = typer.Option(10, "--levels", help="Number of depth levels per side to fetch."),
    debug: bool = typer.Option(False, "--debug", help="Include raw-payload debug info in output."),
) -> None:
    """Fetch and persist an L2 depth snapshot for the given exchange + symbols.

    Symbols can be repeated (``--symbols DOTUSDT --symbols WIFUSDT``) or
    comma/space-separated after a single flag.

    Outputs a JSON summary including best_bid, best_ask, spread_bps,
    and cumulative bid/ask notional at top-1/5/10 levels.
    """
    collected: list[str] = []
    for raw in list(symbols) + list(ctx.args):
        for part in str(raw).replace(",", " ").split():
            if part:
                collected.append(part)
    db_url = load_settings().app.db_url
    try:
        result = _snapshot_orderbook_depth(
            db_url=db_url, exchange=exchange, symbols=collected, levels=levels,
            debug=debug,
        )
    except KeyError as exc:
        result = {"status": "error", "message": str(exc)}
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command(
    "evaluate-shortlist-depth",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": False},
)
def evaluate_shortlist_depth_cmd(
    ctx: typer.Context,
    symbols: list[str] = typer.Option(
        ..., "--symbols",
        help="Canonical symbols to evaluate (e.g. DOTUSDT 0GUSDT WIFUSDT).",
    ),
    pairs: list[str] = typer.Option(
        ..., "--pairs",
        help="Exchange pairs in long:short format (e.g. binance:bitunix bybit:bitunix).",
    ),
    notional: float = typer.Option(
        5000.0, "--notional", help="Target notional in USD per leg."
    ),
    levels: int = typer.Option(
        10, "--levels", help="Number of depth levels to fetch and analyse."
    ),
    use_stored: bool = typer.Option(
        False, "--use-latest-stored-snapshots",
        help=(
            "Re-use the most recent stored orderbook snapshot from the DB instead of "
            "issuing a live request.  Useful to avoid re-triggering rate-limits when a "
            "recent snapshot already exists."
        ),
    ),
) -> None:
    """Evaluate shortlist symbol+pair combos for depth feasibility.

    For each (symbol, long_exchange, short_exchange) combination:
      1. Fetches live L2 depth from both exchanges (or reuses stored snapshots
         when --use-latest-stored-snapshots is set).
      2. Runs the depth-aware fill simulation for --notional USD.
      3. Computes depth-adjusted expected_pnl vs latest funding_edge_bps.

    Outputs JSON with per-combo feasibility flags and cost breakdown.
    Exchange-specific minimum level counts are applied automatically
    (e.g. Bitunix enforces a minimum of 15 regardless of --levels).

    Example::

        funding-sim-lab evaluate-shortlist-depth \\
            --symbols DOTUSDT 0GUSDT WIFUSDT \\
            --pairs binance:bitunix bybit:bitunix okx:bitunix \\
            --notional 5000
    """
    from funding_sim_lab.costs.depth import evaluate_pair_depth
    from funding_sim_lab.ingestion.levels import resolve_supported_levels
    from funding_sim_lab.ingestion.registry import get_connector
    from funding_sim_lab.storage.repository import by_symbol_pair_tail_stats, fetch_stored_orderbook_snap

    # Normalize symbols / pairs input
    sym_list: list[str] = []
    for raw in list(symbols) + list(ctx.args):
        for part in str(raw).replace(",", " ").split():
            if part and ":" not in part:
                sym_list.append(part.upper())

    pair_list: list[tuple[str, str]] = []
    for raw in list(pairs) + list(ctx.args):
        for part in str(raw).replace(",", " ").split():
            if ":" in part:
                lo, sh = part.split(":", 1)
                pair_list.append((lo.lower(), sh.lower()))

    db_url = load_settings().app.db_url

    # Load tail stats for funding_edge reference (p99 as proxy for expected edge)
    tail = by_symbol_pair_tail_stats(db_url, sort_by="p99_label_net_pnl_2_cycles", limit=500)
    # Build lookup: (symbol, long_ex, short_ex) -> p99_pnl, max_edge
    tail_map = {
        (r["symbol"], r["long_exchange"], r["short_exchange"]): r
        for r in tail
    }

    results = []
    errors: list[str] = []

    def _fetch_snap(exchange: str, sym: str):
        """Return (snap_or_None, source) where source is 'live' | 'stored' | 'stored_fallback'."""
        eff = resolve_supported_levels(exchange, levels)
        if use_stored:
            stored = fetch_stored_orderbook_snap(db_url, exchange, sym)
            if stored is not None:
                return stored, "stored"
        try:
            conn = get_connector(exchange)
            snaps = conn.fetch_orderbook_snapshot([sym], levels=eff)
        except Exception as exc:
            errors.append(f"{exchange}/{sym}: {exc}")
            # No snap at all — try stored as last-resort fallback
            fallback = fetch_stored_orderbook_snap(db_url, exchange, sym)
            if fallback is not None:
                return fallback, "stored_fallback"
            return None, "live"
        snap = snaps[0] if snaps else None
        # If live fetch yielded an error snap, fall back to stored regardless of flag
        if snap is not None and getattr(snap, "parse_status", "ok") != "ok":
            fallback = fetch_stored_orderbook_snap(db_url, exchange, sym)
            if fallback is not None:
                return fallback, "stored_fallback"
        return snap, "live"

    for sym in sym_list:
        for long_ex, short_ex in pair_list:
            long_eff = resolve_supported_levels(long_ex, levels)
            short_eff = resolve_supported_levels(short_ex, levels)

            long_snap, long_source = _fetch_snap(long_ex, sym)
            short_snap, short_source = _fetch_snap(short_ex, sym)

            # Look up historical tail stats
            hist = tail_map.get((sym, long_ex, short_ex))
            hist_edge = hist.get("max_funding_edge_bps") if hist else None
            hist_p99_pnl = hist.get("p99_label_net_pnl_2_cycles") if hist else None

            # Run depth evaluation
            long_parse_status = getattr(long_snap, "parse_status", "ok") if long_snap else "no_snapshot"
            short_parse_status = getattr(short_snap, "parse_status", "ok") if short_snap else "no_snapshot"

            if long_snap and short_snap:
                depth_eval = evaluate_pair_depth(
                    long_exchange=long_ex,
                    long_venue_symbol=long_snap.venue_symbol,
                    long_bids=long_snap.bids,
                    long_asks=long_snap.asks,
                    short_exchange=short_ex,
                    short_venue_symbol=short_snap.venue_symbol,
                    short_bids=short_snap.bids,
                    short_asks=short_snap.asks,
                    target_notional=notional,
                    funding_edge_bps=hist_edge,
                )
                # If parse_status indicates an error, annotate infeasibility_reason
                if not depth_eval.get("depth_feasible") and depth_eval.get("infeasibility_reason") in (
                    None, "empty_long_orderbook", "empty_short_orderbook", "empty_orderbook_both_legs"
                ):
                    if long_parse_status != "ok" and short_parse_status != "ok":
                        depth_eval["infeasibility_reason"] = (
                            f"api_error_both_legs: long={getattr(long_snap,'parse_error','?')} "
                            f"short={getattr(short_snap,'parse_error','?')}"
                        )
                    elif long_parse_status != "ok":
                        depth_eval["infeasibility_reason"] = (
                            f"long_api_error: {getattr(long_snap,'parse_error','?')}"
                        )
                    elif short_parse_status != "ok":
                        depth_eval["infeasibility_reason"] = (
                            f"short_api_error: {getattr(short_snap,'parse_error','?')}"
                        )
            else:
                # One or both snapshots missing entirely
                if long_snap is None and short_snap is None:
                    infeas = "missing_both_depth"
                elif long_snap is None:
                    infeas = "missing_long_depth"
                else:
                    infeas = "missing_short_depth"
                depth_eval = {
                    "long_exchange": long_ex,
                    "short_exchange": short_ex,
                    "depth_feasible": False,
                    "infeasibility_reason": infeas,
                    "long_data_available": long_snap is not None,
                    "long_parse_status": long_parse_status,
                    "short_data_available": short_snap is not None,
                    "short_parse_status": short_parse_status,
                }

            # Annotate with level info
            depth_eval["levels_requested"] = levels
            depth_eval["levels_effective_long"] = long_eff
            depth_eval["levels_effective_short"] = short_eff
            depth_eval["long_depth_source_mode"] = long_source
            depth_eval["short_depth_source_mode"] = short_source

            results.append({
                "symbol": sym,
                "long_exchange": long_ex,
                "short_exchange": short_ex,
                "historical_max_funding_edge_bps": hist_edge,
                "historical_p99_label_net_pnl_2c": hist_p99_pnl,
                "depth_evaluation": depth_eval,
            })

            # Persist live snapshots if we got them
            if long_snap and long_source == "live":
                try:
                    from funding_sim_lab.storage.repository import insert_orderbook_snapshots
                    insert_orderbook_snapshots(db_url, [long_snap])
                except Exception:
                    pass
            if short_snap and short_source == "live":
                try:
                    from funding_sim_lab.storage.repository import insert_orderbook_snapshots
                    insert_orderbook_snapshots(db_url, [short_snap])
                except Exception:
                    pass

    # Sort by depth_feasible desc, then by depth_adjusted_pnl desc
    def _sort_key(r: dict) -> tuple:
        de = r.get("depth_evaluation", {})
        feasible = de.get("depth_feasible", False)
        adj_pnl = de.get("depth_adjusted_pnl_bps") or -9999.0
        return (int(feasible), adj_pnl)

    results.sort(key=_sort_key, reverse=True)

    output = {
        "notional": notional,
        "levels_requested": levels,
        "symbols_evaluated": sym_list,
        "pairs_evaluated": [f"{lo}:{sh}" for lo, sh in pair_list],
        "combos_total": len(results),
        "combos_depth_feasible": sum(
            1 for r in results if r.get("depth_evaluation", {}).get("depth_feasible")
        ),
        "results": results,
    }
    if errors:
        output["errors"] = errors

    typer.echo(json.dumps(output, ensure_ascii=False, indent=2))


@app.command("monitor-shortlist")
def monitor_shortlist_cmd(
    symbols: list[str] = typer.Option(
        ["WIFUSDT", "DOTUSDT", "0GUSDT"], "--symbols", help="Symbols to monitor"
    ),
    pairs: list[str] = typer.Option(
        ["bybit:bitunix", "binance:bitunix", "okx:bitunix"],
        "--pairs",
        help="Exchange pairs as long:short",
    ),
    notional: float = typer.Option(5000.0, "--notional", help="Target notional per trade"),
    levels: int = typer.Option(15, "--levels", help="Orderbook depth levels"),
    iterations: int = typer.Option(20, "--iterations", help="Number of poll iterations"),
    sleep_seconds: int = typer.Option(30, "--sleep-seconds", help="Seconds between iterations"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Poll shortlist symbols for depth+funding opportunities N times."""
    from funding_sim_lab.monitor.shortlist import run_monitor_iteration
    import uuid as _uuid

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    run_id = str(_uuid.uuid4())
    sym_list = [s.upper() for s in symbols]
    pair_list = [tuple(p.split(":", 1)) for p in pairs]

    typer.echo(
        json.dumps(
            {
                "run_id": run_id,
                "symbols": sym_list,
                "pairs": pairs,
                "iterations": iterations,
                "sleep_seconds": sleep_seconds,
            },
            indent=2,
        )
    )

    for i in range(iterations):
        result = run_monitor_iteration(
            db_url=_db_url,
            symbols=sym_list,
            pairs=pair_list,
            notional=notional,
            levels=levels,
            run_id=run_id,
        )
        summary = {
            "iteration": i + 1,
            "ts": result["ts"],
            "combos_evaluated": result["combos_evaluated"],
            "combos_feasible": result["combos_feasible"],
            "tier_a": result["tier_a"],
            "tier_b": result["tier_b"],
            "tier_c": result["tier_c"],
            "top_opportunity": result["top_opportunity"],
        }
        typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))

        if i < iterations - 1:
            time.sleep(sleep_seconds)

    typer.echo(json.dumps({"status": "done", "run_id": run_id}))


@app.command("show-opportunity-snapshots")
def show_opportunity_snapshots_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol", help="Filter by canonical symbol"),
    pair: Optional[str] = typer.Option(None, "--pair", help="Filter by 'long:short' pair"),
    only_feasible: bool = typer.Option(False, "--only-feasible", help="Show only feasible rows"),
    limit: int = typer.Option(50, "--limit", help="Max rows to return"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Display stored opportunity snapshots."""
    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    from funding_sim_lab.storage.schema import init_db
    init_db(_db_url)

    rows = fetch_opportunity_snapshots(
        _db_url,
        symbol=symbol,
        pair=pair,
        only_feasible=only_feasible,
        limit=limit,
    )
    output = {
        "count": len(rows),
        "filters": {
            "symbol": symbol,
            "pair": pair,
            "only_feasible": only_feasible,
        },
        "snapshots": rows,
    }
    typer.echo(json.dumps(output, ensure_ascii=False, indent=2))


@app.command("opportunity-report")
def opportunity_report_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol", help="Filter by symbol"),
    pair: Optional[str] = typer.Option(None, "--pair", help="Filter by 'long:short' pair"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Aggregate quality report across all stored opportunity snapshots."""
    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    from funding_sim_lab.storage.schema import init_db
    init_db(_db_url)

    report = opportunity_report(_db_url, symbol=symbol, pair=pair)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# Paper execution commands
# ---------------------------------------------------------------------------


@app.command("paper-open-from-shortlist")
def paper_open_from_shortlist_cmd(
    symbols: list[str] = typer.Option(
        ["WIFUSDT", "DOTUSDT"],
        "--symbols",
        help="Symbols to consider (default: WIFUSDT, DOTUSDT)",
    ),
    pairs: list[str] = typer.Option(
        ["bybit:bitunix", "binance:bitunix", "okx:bitunix"],
        "--pairs",
        help="Exchange pairs as long:short",
    ),
    tiers: list[str] = typer.Option(
        ["A", "B"],
        "--tiers",
        help="Allowed quality tiers",
    ),
    notional: float = typer.Option(5000.0, "--notional"),
    planned_cycles: int = typer.Option(1, "--planned-cycles"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Open paper positions from the most recent opportunity snapshots."""
    from funding_sim_lab.paper.engine import open_from_opportunity_snapshots
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    pair_list = [tuple(p.split(":", 1)) for p in pairs]
    result = open_from_opportunity_snapshots(
        db_url=_db_url,
        symbols=[s.upper() for s in symbols],
        pairs=pair_list,
        allowed_tiers=tiers,
        notional=notional,
        planned_holding_cycles=planned_cycles,
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("paper-step")
def paper_step_cmd(
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Advance open paper positions; close those past their funding deadline."""
    from funding_sim_lab.paper.engine import advance_paper_positions
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    result = advance_paper_positions(_db_url)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("show-paper-positions")
def show_paper_positions_cmd(
    status: Optional[str] = typer.Option(None, "--status", help="open / closed / expired"),
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair", help="long:short"),
    limit: int = typer.Option(50, "--limit"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Display paper positions."""
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    rows = fetch_paper_positions(
        _db_url, status=status, symbol=symbol, pair=pair, limit=limit
    )
    typer.echo(
        json.dumps(
            {"count": len(rows), "filters": {"status": status, "symbol": symbol, "pair": pair}, "positions": rows},
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("paper-report")
def paper_report_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair", help="long:short"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Aggregate PnL report for all paper positions."""
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    report = paper_position_report(_db_url, symbol=symbol, pair=pair)
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# Shadow runner commands
# ---------------------------------------------------------------------------


@app.command("run-shadow-loop")
def run_shadow_loop_cmd(
    symbols: list[str] = typer.Option(
        ["WIFUSDT", "DOTUSDT"],
        "--symbols",
        help="Symbols to monitor and trade (default: WIFUSDT, DOTUSDT)",
    ),
    pairs: list[str] = typer.Option(
        ["bybit:bitunix", "binance:bitunix", "okx:bitunix"],
        "--pairs",
        help="Exchange pairs as long:short",
    ),
    tiers: list[str] = typer.Option(
        ["A", "B"],
        "--tiers",
        help="Allowed quality tiers",
    ),
    notional: float = typer.Option(5000.0, "--notional"),
    levels: int = typer.Option(15, "--levels"),
    poll_seconds: float = typer.Option(30.0, "--poll-seconds"),
    iterations: int = typer.Option(100, "--iterations"),
    max_open_positions: Optional[int] = typer.Option(None, "--max-open-positions"),
    min_pnl_bps: Optional[float] = typer.Option(
        None, "--min-depth-adjusted-pnl-bps",
        help="Minimum depth-adjusted pnl (bps) to open a position",
    ),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Continuous shadow execution loop: monitor → open → step, repeated N times."""
    from funding_sim_lab.shadow.runner import run_shadow_loop
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    pair_list = [tuple(p.split(":", 1)) for p in pairs]
    sym_list = [s.upper() for s in symbols]

    def _print_iter(summary: dict) -> None:
        typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))

    run_shadow_loop(
        db_url=_db_url,
        symbols=sym_list,
        pairs=pair_list,
        allowed_tiers=tiers,
        notional=notional,
        levels=levels,
        poll_seconds=poll_seconds,
        iterations=iterations,
        max_open_positions=max_open_positions,
        min_depth_adjusted_pnl_bps=min_pnl_bps,
        on_iteration=_print_iter,
    )


@app.command("shadow-status")
def shadow_status_cmd(
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Show current shadow execution status: open / imminent / recently closed / PnL."""
    from funding_sim_lab.shadow.runner import shadow_status
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    typer.echo(json.dumps(shadow_status(_db_url), ensure_ascii=False, indent=2))


@app.command("shadow-report")
def shadow_report_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair", help="long:short"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Full shadow execution report with per-combo recommendations."""
    from funding_sim_lab.shadow.runner import shadow_report
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    typer.echo(json.dumps(shadow_report(_db_url, symbol=symbol, pair=pair), ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# Signal bridge commands
# ---------------------------------------------------------------------------


@app.command("emit-signals-once")
def emit_signals_once_cmd(
    symbols: Optional[List[str]] = typer.Option(None, "--symbols", help="Symbols to monitor"),
    pairs: Optional[List[str]] = typer.Option(None, "--pairs", help="Exchange pairs (long:short)"),
    tiers: Optional[List[str]] = typer.Option(None, "--tiers", help="Allowed quality tiers (A,B)"),
    notional: float = typer.Option(5000.0, "--notional"),
    levels: int = typer.Option(15, "--levels"),
    sinks: Optional[List[str]] = typer.Option(None, "--sink", help="Sinks: db, stdout, webhook"),
    webhook_url: Optional[str] = typer.Option(None, "--webhook-url"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Run one monitoring pass and emit qualifying signals."""
    from funding_sim_lab.signals.bridge import emit_signals_once
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    _symbols = symbols or []
    _pairs = [tuple(p.split(":", 1)) for p in (pairs or [])]
    _tiers = tiers or ["A", "B"]
    _sinks = sinks or ["db", "stdout"]

    result = emit_signals_once(
        db_url=_db_url,
        symbols=_symbols,
        pairs=_pairs,
        allowed_tiers=_tiers,
        notional=notional,
        levels=levels,
        sinks=_sinks,
        webhook_url=webhook_url,
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("run-signal-bridge")
def run_signal_bridge_cmd(
    symbols: Optional[List[str]] = typer.Option(None, "--symbols"),
    pairs: Optional[List[str]] = typer.Option(None, "--pairs", help="Exchange pairs (long:short)"),
    tiers: Optional[List[str]] = typer.Option(None, "--tiers"),
    notional: float = typer.Option(5000.0, "--notional"),
    levels: int = typer.Option(15, "--levels"),
    poll_seconds: float = typer.Option(30.0, "--poll-seconds"),
    iterations: int = typer.Option(100, "--iterations"),
    cooldown_seconds: float = typer.Option(0.0, "--cooldown-seconds"),
    sinks: Optional[List[str]] = typer.Option(None, "--sink"),
    webhook_url: Optional[str] = typer.Option(None, "--webhook-url"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Run the signal bridge loop continuously."""
    from funding_sim_lab.signals.bridge import run_signal_bridge
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    _symbols = symbols or []
    _pairs = [tuple(p.split(":", 1)) for p in (pairs or [])]
    _tiers = tiers or ["A", "B"]
    _sinks = sinks or ["db", "stdout"]

    summaries = run_signal_bridge(
        db_url=_db_url,
        symbols=_symbols,
        pairs=_pairs,
        allowed_tiers=_tiers,
        notional=notional,
        levels=levels,
        poll_seconds=poll_seconds,
        iterations=iterations,
        cooldown_seconds=cooldown_seconds,
        sinks=_sinks,
        webhook_url=webhook_url,
    )
    typer.echo(json.dumps(summaries, ensure_ascii=False, indent=2))


@app.command("generate-signal-events")
def generate_signal_events_cmd(
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Source run_id of opportunity_snapshots."),
    latest_run: bool = typer.Option(True, "--latest-run/--no-latest-run", help="Use latest opportunity_snapshots run when --run-id is absent."),
    min_opportunity_score: float = typer.Option(50.0, "--min-opportunity-score", help="Threshold for high_score_observe signals."),
    include_high_score_observe: bool = typer.Option(
        True,
        "--include-high-score-observe/--no-include-high-score-observe",
        help="Whether to also emit high_score_observe signals (pool_pass, opportunity_pass=false).",
    ),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Generate observe-only signal_events from opportunity_snapshots.

    Phase 7f: read-only relative to the trading path — never opens a paper
    position, never auto-submits, never places real orders.
    """
    from funding_sim_lab.monitor.shortlist import generate_signal_events_from_snapshots
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    summary = generate_signal_events_from_snapshots(
        _db_url,
        run_id=run_id,
        latest_run=latest_run,
        min_opportunity_score=min_opportunity_score,
        include_high_score_observe=include_high_score_observe,
    )
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@app.command("observation-report")
def observation_report_cmd(
    latest_runs: int = typer.Option(20, "--latest-runs", help="Number of recent runs to aggregate."),
    min_pool_score: float = typer.Option(0.0, "--min-pool-score"),
    min_opportunity_score: float = typer.Option(0.0, "--min-opportunity-score"),
    output_json: Optional[str] = typer.Option(None, "--output-json", help="Write report JSON to PATH (in addition to stdout)."),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Generate a read-only observation + calibration report (Phase 7g)."""
    from pathlib import Path as _Path

    from funding_sim_lab.monitor.observation_report import generate_observation_report
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    report = generate_observation_report(
        _db_url,
        latest_runs=latest_runs,
        min_pool_score=min_pool_score,
        min_opportunity_score=min_opportunity_score,
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if output_json:
        out_path = _Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    typer.echo(payload)


@app.command("show-signal-events")
def show_signal_events_cmd(
    signal_type: Optional[str] = typer.Option(None, "--signal-type"),
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair", help="long:short"),
    status: Optional[str] = typer.Option(None, "--status"),
    limit: int = typer.Option(50, "--limit"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Display signal events from the database."""
    from funding_sim_lab.storage.repository import fetch_signal_events
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    rows = fetch_signal_events(
        _db_url,
        signal_type=signal_type,
        symbol=symbol,
        pair=pair,
        delivery_status=status,
        limit=limit,
    )
    typer.echo(json.dumps(rows, ensure_ascii=False, indent=2))


@app.command("signal-report")
def signal_report_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair", help="long:short"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Aggregate report on signal events, with paper position PnL linkage."""
    from funding_sim_lab.storage.repository import signal_report
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    typer.echo(json.dumps(signal_report(_db_url, symbol=symbol, pair=pair), ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# Signal decision / manual approval commands
# ---------------------------------------------------------------------------


@app.command("show-pending-signals")
def show_pending_signals_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair", help="long:short"),
    limit: int = typer.Option(50, "--limit"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """List signals waiting for a human decision, sorted by tier then PnL."""
    from funding_sim_lab.signals.receiver import consume_from_db
    from funding_sim_lab.storage.repository import fetch_pending_signal_decisions
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    # Auto-create decision rows for any signals that don't have one yet
    consume_from_db(_db_url)

    rows = fetch_pending_signal_decisions(_db_url, symbol=symbol, pair=pair, limit=limit)
    typer.echo(json.dumps(rows, ensure_ascii=False, indent=2))


@app.command("ack-signal")
def ack_signal_cmd(
    signal_id: int = typer.Option(..., "--signal-id"),
    operator: str = typer.Option("operator", "--operator"),
    reason: Optional[str] = typer.Option(None, "--reason"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Acknowledge a signal — mark that an operator has seen it."""
    from funding_sim_lab.signals.receiver import acknowledge_signal
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    result = acknowledge_signal(_db_url, signal_id, operator=operator, reason=reason)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("approve-signal")
def approve_signal_cmd(
    signal_id: int = typer.Option(..., "--signal-id"),
    operator: str = typer.Option("operator", "--operator"),
    reason: Optional[str] = typer.Option(None, "--reason"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Approve a signal — clear it for potential execution."""
    from funding_sim_lab.signals.receiver import approve_signal
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    result = approve_signal(_db_url, signal_id, operator=operator, reason=reason)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("reject-signal")
def reject_signal_cmd(
    signal_id: int = typer.Option(..., "--signal-id"),
    operator: str = typer.Option("operator", "--operator"),
    reason: Optional[str] = typer.Option(None, "--reason"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Reject a signal — it will not proceed to execution."""
    from funding_sim_lab.signals.receiver import reject_signal
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    result = reject_signal(_db_url, signal_id, operator=operator, reason=reason)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("signal-decision-report")
def signal_decision_report_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair", help="long:short"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Aggregate report: signals, decisions, and paper PnL alignment."""
    from funding_sim_lab.storage.repository import signal_decision_report
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    typer.echo(
        json.dumps(
            signal_decision_report(_db_url, symbol=symbol, pair=pair),
            ensure_ascii=False,
            indent=2,
        )
    )


# ---------------------------------------------------------------------------
# Approved-signal → paper execution commands
# ---------------------------------------------------------------------------


@app.command("show-approved-signals")
def show_approved_signals_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair", help="long:short"),
    limit: int = typer.Option(50, "--limit"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Show signals that have been approved and are awaiting execution."""
    from funding_sim_lab.storage.repository import (
        fetch_signal_decisions,
        fetch_signal_events,
    )
    from funding_sim_lab.storage.schema import SignalEventRow, init_db
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    # Fetch latest-approved decisions (not yet executed)
    all_decs = fetch_signal_decisions(_db_url, decision_status="approved", limit=limit * 5)
    # De-dup: latest per signal_event_id
    latest: dict[int, dict] = {}
    for d in all_decs:
        sid = d["signal_event_id"]
        if sid not in latest:
            latest[sid] = d

    # Remove already-executed ones
    exec_decs = fetch_signal_decisions(_db_url, limit=100000)
    executed_sids: set[int] = {
        d["signal_event_id"] for d in exec_decs
        if d["decision_status"] in ("executed", "executed_skipped")
    }
    pending_exec = {sid: d for sid, d in latest.items() if sid not in executed_sids}

    # Enrich with signal data
    engine = create_engine(_db_url, future=True)
    rows = []
    for sid, dec in pending_exec.items():
        from funding_sim_lab.storage.repository import _signal_row_to_dict
        with Session(engine) as session:
            sig = session.get(SignalEventRow, sid)
            if sig is None:
                continue
            sig_dict = _signal_row_to_dict(sig)
        if symbol and sig_dict["canonical_symbol"] != symbol.upper():
            continue
        if pair:
            lo, sh = pair.split(":", 1)
            if sig_dict["long_exchange"] != lo.lower() or sig_dict["short_exchange"] != sh.lower():
                continue
        rows.append({**dec, "signal": sig_dict})

    rows.sort(
        key=lambda r: (
            {"A": 0, "B": 1}.get(r["signal"]["quality_tier"], 99),
            -(r["signal"]["depth_adjusted_pnl_bps"] or 0),
        )
    )
    typer.echo(json.dumps(rows[:limit], ensure_ascii=False, indent=2))


@app.command("execute-approved-signals")
def execute_approved_signals_cmd(
    tiers: Optional[List[str]] = typer.Option(None, "--tiers", help="Allowed tiers, e.g. A B"),
    max_open_positions: Optional[int] = typer.Option(None, "--max-open-positions"),
    notional: float = typer.Option(5000.0, "--notional"),
    planned_holding_cycles: int = typer.Option(1, "--planned-holding-cycles"),
    operator: str = typer.Option("executor", "--operator"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Execute paper positions for all approved signals."""
    from funding_sim_lab.signals.executor import execute_approved_signals
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    _tiers = tiers or ["A", "B"]
    result = execute_approved_signals(
        db_url=_db_url,
        allowed_tiers=_tiers,
        max_open_positions=max_open_positions,
        notional=notional,
        planned_holding_cycles=planned_holding_cycles,
        operator=operator,
        dry_run=dry_run,
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("execution-report")
def execution_report_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair", help="long:short"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Aggregate report: approved signals → paper executions → PnL outcomes."""
    from funding_sim_lab.signals.executor import execution_report
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    typer.echo(json.dumps(execution_report(_db_url, symbol=symbol, pair=pair), ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# Phase A — Decision Policy Layer
# ---------------------------------------------------------------------------


@app.command("decide-candidates-once")
def decide_candidates_once_cmd(
    policy: str = typer.Option("rule_based", "--policy", help="rule_based | model_policy"),
    tiers: Optional[List[str]] = typer.Option(None, "--tiers", help="Allowed tiers (e.g. A B)"),
    symbols: Optional[List[str]] = typer.Option(None, "--symbols", help="Filter by canonical symbols"),
    pairs: Optional[List[str]] = typer.Option(None, "--pairs", help="Filter by long:short pairs"),
    notional: float = typer.Option(5000.0, "--notional"),
    top_k: int = typer.Option(20, "--top-k"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Run decision policy on latest opportunity snapshots and persist candidate_decisions."""
    from funding_sim_lab.policy.model_policy import ModelPolicy
    from funding_sim_lab.policy.rule_policy import RuleBasedPolicy
    from funding_sim_lab.storage.repository import (
        fetch_opportunity_snapshots,
        insert_candidate_decision,
    )
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    _tiers = tuple(tiers) if tiers else ("A", "B")
    if policy == "model_policy":
        _policy = ModelPolicy(allowed_tiers=_tiers, top_k=top_k, recommended_notional=notional)
    else:
        _policy = RuleBasedPolicy(allowed_tiers=_tiers, top_k=top_k, recommended_notional=notional)

    # Collect opportunity snapshots
    all_opps: list[dict] = []
    if symbols:
        for sym in symbols:
            all_opps.extend(fetch_opportunity_snapshots(_db_url, symbol=sym, limit=200))
    else:
        all_opps = fetch_opportunity_snapshots(_db_url, limit=500)

    if pairs:
        pair_set = set()
        for p in pairs:
            lo, sh = p.split(":", 1)
            pair_set.add((lo.lower(), sh.lower()))
        all_opps = [
            o for o in all_opps
            if ((o.get("long_exchange") or "").lower(), (o.get("short_exchange") or "").lower()) in pair_set
        ]

    decisions = _policy.decide(all_opps)
    written_ids = []
    for dec in decisions:
        did = insert_candidate_decision(_db_url, dec.to_db_row())
        written_ids.append(did)

    typer.echo(json.dumps({
        "policy_name": _policy.policy_name,
        "policy_version": _policy.policy_version,
        "opportunities_evaluated": len(all_opps),
        "candidates_generated": len(decisions),
        "written_ids": written_ids,
        "top5": [
            {
                "symbol": d.canonical_symbol,
                "pair": f"{d.long_exchange}:{d.short_exchange}",
                "tier": d.quality_tier,
                "score": round(d.score, 2),
            }
            for d in decisions[:5]
        ],
    }, ensure_ascii=False, indent=2))


@app.command("show-candidate-decisions")
def show_candidate_decisions_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair", help="long:short"),
    policy: Optional[str] = typer.Option(None, "--policy", help="Filter by policy_name"),
    limit: int = typer.Option(20, "--limit"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Show candidate decisions from the policy layer."""
    from funding_sim_lab.storage.repository import fetch_candidate_decisions
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    rows = fetch_candidate_decisions(_db_url, symbol=symbol, policy_name=policy, limit=limit)

    # Apply pair filter
    if pair:
        lo, sh = pair.split(":", 1)
        rows = [
            r for r in rows
            if r.get("long_exchange") == lo.lower() and r.get("short_exchange") == sh.lower()
        ]

    typer.echo(json.dumps(rows, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# Phase B — Simulation Orchestrator
# ---------------------------------------------------------------------------


@app.command("run-simulation-tick")
def run_simulation_tick_cmd(
    policy: str = typer.Option("rule_based", "--policy"),
    tiers: Optional[List[str]] = typer.Option(None, "--tiers"),
    symbols: Optional[List[str]] = typer.Option(None, "--symbols"),
    pairs: Optional[List[str]] = typer.Option(None, "--pairs"),
    notional: float = typer.Option(5000.0, "--notional"),
    top_k: int = typer.Option(20, "--top-k"),
    open_paper: bool = typer.Option(False, "--open-paper"),
    max_open_positions: Optional[int] = typer.Option(None, "--max-open-positions"),
    experiment_name: str = typer.Option("default", "--experiment-name", help="Experiment label"),
    run_tag: str = typer.Option("", "--run-tag", help="Run tag for this tick"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Run one full simulation tick (observe → decide → act)."""
    from funding_sim_lab.orchestrator.runner import run_simulation_tick
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    result = run_simulation_tick(
        db_url=_db_url,
        symbols=symbols or None,
        pairs=pairs or None,
        policy_name=policy,
        allowed_tiers=tuple(tiers) if tiers else ("A", "B"),
        notional=notional,
        top_k=top_k,
        open_paper=open_paper,
        max_open_positions=max_open_positions,
        experiment_name=experiment_name,
        run_tag=run_tag,
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("run-simulation-loop")
def run_simulation_loop_cmd(
    iterations: int = typer.Option(3, "--iterations"),
    policy: str = typer.Option("rule_based", "--policy"),
    tiers: Optional[List[str]] = typer.Option(None, "--tiers"),
    symbols: Optional[List[str]] = typer.Option(None, "--symbols"),
    pairs: Optional[List[str]] = typer.Option(None, "--pairs"),
    notional: float = typer.Option(5000.0, "--notional"),
    top_k: int = typer.Option(20, "--top-k"),
    open_paper: bool = typer.Option(False, "--open-paper"),
    max_open_positions: Optional[int] = typer.Option(None, "--max-open-positions"),
    delay_seconds: float = typer.Option(0.0, "--delay-seconds"),
    experiment_name: str = typer.Option("default", "--experiment-name", help="Experiment label"),
    run_tag: str = typer.Option("", "--run-tag", help="Run tag for this loop"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Run multiple simulation ticks in sequence."""
    from funding_sim_lab.orchestrator.runner import run_simulation_loop
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    result = run_simulation_loop(
        db_url=_db_url,
        iterations=iterations,
        delay_seconds=delay_seconds,
        symbols=symbols or None,
        pairs=pairs or None,
        policy_name=policy,
        allowed_tiers=tuple(tiers) if tiers else ("A", "B"),
        notional=notional,
        top_k=top_k,
        open_paper=open_paper,
        max_open_positions=max_open_positions,
        experiment_name=experiment_name,
        run_tag=run_tag,
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("show-simulation-ticks")
def show_simulation_ticks_cmd(
    limit: int = typer.Option(20, "--limit"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Show the most recent simulation ticks."""
    from funding_sim_lab.storage.repository import fetch_simulation_ticks
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    typer.echo(json.dumps(fetch_simulation_ticks(_db_url, limit=limit), ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# Phase C — Shadow Comparison Reports
# ---------------------------------------------------------------------------


@app.command("shadow-comparison-report")
def shadow_comparison_report_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Side-by-side comparison: signal_events baseline vs candidate_decisions policy."""
    from funding_sim_lab.reports.shadow_comparison import shadow_comparison_report
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    typer.echo(
        json.dumps(
            shadow_comparison_report(_db_url, symbol=symbol, pair=pair),
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("candidate-overlap-report")
def candidate_overlap_report_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Venn diagram: which combos appear in signal_events vs candidate_decisions."""
    from funding_sim_lab.reports.shadow_comparison import candidate_overlap_report
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    typer.echo(
        json.dumps(
            candidate_overlap_report(_db_url, symbol=symbol, pair=pair),
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("decision-vs-paper-report")
def decision_vs_paper_report_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Show which candidate decisions were realized as paper positions and their PnL."""
    from funding_sim_lab.reports.shadow_comparison import decision_vs_paper_report
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    typer.echo(
        json.dumps(
            decision_vs_paper_report(_db_url, symbol=symbol, pair=pair),
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("shadow-summary-report")
def shadow_summary_report_cmd(
    window: str = typer.Option("1d", "--window", help="Rolling window: 1d | 7d"),
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Rolling-window shadow summary report (1d or 7d)."""
    from funding_sim_lab.reports.shadow_summary import shadow_summary_report
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    try:
        result = shadow_summary_report(_db_url, window=window, symbol=symbol, pair=pair)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)

    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("policy-calibration-report")
def policy_calibration_report_cmd(
    symbol: Optional[str] = typer.Option(None, "--symbol"),
    pair: Optional[str] = typer.Option(None, "--pair"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Offline parameter sweep for RuleBasedPolicy — no DB writes."""
    from funding_sim_lab.calibration.policy_calibration import policy_calibration_report
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    result = policy_calibration_report(_db_url, symbol=symbol, pair=pair)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command("show-policy-experiments")
def show_policy_experiments_cmd(
    limit: int = typer.Option(20, "--limit"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Show distinct (policy_name, policy_version, experiment_name, run_tag) combos."""
    from funding_sim_lab.storage.repository import fetch_simulation_ticks
    from funding_sim_lab.storage.schema import init_db

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    ticks = fetch_simulation_ticks(_db_url, limit=limit * 10)
    seen: list[dict] = []
    combos: set[tuple] = set()
    for t in ticks:
        key = (
            t.get("policy_name") or "",
            t.get("policy_version") or "",
            t.get("experiment_name") or "",
            t.get("run_tag") or "",
        )
        if key not in combos:
            combos.add(key)
            seen.append(
                {
                    "policy_name": key[0],
                    "policy_version": key[1],
                    "experiment_name": key[2],
                    "run_tag": key[3],
                }
            )
        if len(seen) >= limit:
            break

    typer.echo(json.dumps(seen, ensure_ascii=False, indent=2))


@app.command("tag-experiment")
def tag_experiment_cmd(
    tick_id: Optional[str] = typer.Option(None, "--tick-id"),
    experiment_name: str = typer.Option(..., "--experiment-name"),
    run_tag: str = typer.Option("", "--run-tag"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
) -> None:
    """Retroactively tag a simulation tick with an experiment name and run tag."""
    from funding_sim_lab.storage.repository import fetch_simulation_ticks
    from funding_sim_lab.storage.schema import SimulationTickRow, init_db
    from sqlalchemy.orm import Session
    from funding_sim_lab.storage.repository import _engine  # type: ignore[attr-defined]

    settings = load_settings()
    _db_url = db_url or settings.app.db_url
    init_db(_db_url)

    engine = _engine(_db_url)
    updated = 0
    with Session(engine) as session:
        stmt = session.query(SimulationTickRow)
        if tick_id:
            stmt = stmt.filter(SimulationTickRow.tick_id == tick_id)
        rows = stmt.all()
        for row in rows:
            row.experiment_name = experiment_name
            row.run_tag = run_tag
            updated += 1
        session.commit()

    typer.echo(json.dumps({"updated": updated, "experiment_name": experiment_name, "run_tag": run_tag}))


if __name__ == "__main__":
    app()
