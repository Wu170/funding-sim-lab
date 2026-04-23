import json
from typing import Optional

import typer

from funding_sim_lab.ingestion import backfill_funding as _backfill_funding
from funding_sim_lab.ingestion import list_connectors as _list_connectors
from funding_sim_lab.ingestion import seed_mock_market_data
from funding_sim_lab.ingestion.capabilities import list_capabilities
from funding_sim_lab.pipelines.rollout import run_demo_rollout
from funding_sim_lab.settings import load_settings
from funding_sim_lab.storage.repository import (
    count_market_snapshots,
    count_raw_funding_events,
    count_training_samples,
    fetch_ingestion_runs,
    fetch_instruments,
    fetch_market_snapshots,
    fetch_training_samples,
    training_quality_report,
)
from funding_sim_lab.training import build_training_samples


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


if __name__ == "__main__":
    app()
