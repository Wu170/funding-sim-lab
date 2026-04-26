"""Tests for Phase 7f — generate observe-only signal_events from snapshots."""
from __future__ import annotations

import json
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.monitor.shortlist import generate_signal_events_from_snapshots
from funding_sim_lab.storage.repository import (
    fetch_signal_events,
    insert_opportunity_snapshots,
)
from funding_sim_lab.storage.schema import init_db


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_db_url():
    tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
    tmp.close()
    Path(tmp.name).unlink(missing_ok=True)
    url = f"sqlite:///{tmp.name}"
    init_db(url)
    yield url
    Path(tmp.name).unlink(missing_ok=True)


def _snap(
    *,
    run_id: str,
    symbol: str = "BTCUSDT",
    long_ex: str = "bybit",
    short_ex: str = "okx",
    tier: str = "A",
    feasible: bool = True,
    pnl: float = 80.0,
    pool_pass: bool | None = True,
    opp_pass: bool | None = True,
    pool_score: float = 75.0,
    opp_score: float = 80.0,
    notional: float = 500.0,
    raw_context: dict | None = None,
) -> dict:
    ts = datetime.now(timezone.utc).isoformat()
    raw = raw_context if raw_context is not None else {"expected_next_funding_at": "2026-04-26T16:00:00+00:00"}
    return {
        "ts": ts,
        "run_id": run_id,
        "canonical_symbol": symbol,
        "long_exchange": long_ex,
        "short_exchange": short_ex,
        "funding_edge_bps": 90.0,
        "historical_p99_label_net_pnl_2c": None,
        "depth_feasible": feasible,
        "depth_adjusted_pnl_bps": pnl,
        "total_entry_cost_bps": 5.0,
        "notional": notional,
        "long_levels_consumed": 3,
        "short_levels_consumed": 3,
        "long_depth_top5_notional": 50000.0,
        "short_depth_top5_notional": 50000.0,
        "infeasibility_reason": None,
        "quality_tier": tier,
        "pool_score": pool_score,
        "opportunity_score": opp_score,
        "pool_pass": pool_pass,
        "opportunity_pass": opp_pass,
        "pool_filter_reasons_json": "[]",
        "opportunity_filter_reasons_json": "[]",
        "pool_score_components_json": "{}",
        "opportunity_score_components_json": "{}",
        "missing_flags_json": "{}",
        "raw_context_json": json.dumps(raw),
    }


# ---------------------------------------------------------------------------
# Function-level tests
# ---------------------------------------------------------------------------


def test_opportunity_pass_generates_signal_event(temp_db_url):
    rid = str(uuid.uuid4())
    insert_opportunity_snapshots(
        temp_db_url,
        [_snap(run_id=rid, symbol="BTCUSDT", tier="A", opp_pass=True, pool_pass=True)],
    )
    summary = generate_signal_events_from_snapshots(temp_db_url, latest_run=True)
    assert summary["run_id"] == rid
    assert summary["inserted_count"] == 1
    assert summary["opportunity_pass_count"] == 1
    assert summary["high_score_observe_count"] == 0

    rows = fetch_signal_events(temp_db_url)
    assert len(rows) == 1
    r = rows[0]
    assert r["signal_type"] == "opportunity_pass"
    assert r["delivery_status"] == "skipped"
    assert r["paper_position_id"] is None
    assert r["canonical_symbol"] == "BTCUSDT"
    assert r["expected_next_funding_at"] == "2026-04-26T16:00:00+00:00"
    payload = json.loads(r["payload_json"])
    assert payload["opportunity_pass"] is True
    assert payload["pool_score"] == 75.0


def test_idempotent_rerun_does_not_duplicate(temp_db_url):
    rid = str(uuid.uuid4())
    insert_opportunity_snapshots(
        temp_db_url,
        [_snap(run_id=rid, symbol="BTCUSDT", tier="A", opp_pass=True)],
    )
    s1 = generate_signal_events_from_snapshots(temp_db_url, latest_run=True)
    s2 = generate_signal_events_from_snapshots(temp_db_url, latest_run=True)

    assert s1["inserted_count"] == 1
    assert s2["inserted_count"] == 0
    assert s2["duplicate_count"] == 1
    assert len(fetch_signal_events(temp_db_url)) == 1


def test_high_score_observe_emitted_when_pool_pass_and_score_above_threshold(temp_db_url):
    rid = str(uuid.uuid4())
    insert_opportunity_snapshots(
        temp_db_url,
        [
            _snap(
                run_id=rid,
                symbol="ETHUSDT",
                tier="B",
                pool_pass=True,
                opp_pass=False,
                opp_score=70.0,
            )
        ],
    )
    summary = generate_signal_events_from_snapshots(
        temp_db_url, latest_run=True, min_opportunity_score=50.0
    )
    assert summary["inserted_count"] == 1
    assert summary["high_score_observe_count"] == 1
    rows = fetch_signal_events(temp_db_url)
    assert rows[0]["signal_type"] == "high_score_observe"


def test_high_score_observe_skipped_when_disabled(temp_db_url):
    rid = str(uuid.uuid4())
    insert_opportunity_snapshots(
        temp_db_url,
        [
            _snap(
                run_id=rid,
                tier="A",
                pool_pass=True,
                opp_pass=False,
                opp_score=70.0,
            )
        ],
    )
    summary = generate_signal_events_from_snapshots(
        temp_db_url, latest_run=True, include_high_score_observe=False
    )
    assert summary["inserted_count"] == 0


def test_depth_infeasible_does_not_generate(temp_db_url):
    rid = str(uuid.uuid4())
    insert_opportunity_snapshots(
        temp_db_url,
        [_snap(run_id=rid, feasible=False, opp_pass=False, pool_pass=True, opp_score=90.0)],
    )
    summary = generate_signal_events_from_snapshots(temp_db_url, latest_run=True)
    assert summary["inserted_count"] == 0
    assert summary["selected_count"] == 0


def test_tier_C_does_not_generate_opportunity_pass_signal(temp_db_url):
    rid = str(uuid.uuid4())
    # Even with opp_pass flag, tier=C should be filtered out by the generator.
    insert_opportunity_snapshots(
        temp_db_url,
        [_snap(run_id=rid, tier="C", opp_pass=True, pool_pass=True)],
    )
    summary = generate_signal_events_from_snapshots(temp_db_url, latest_run=True)
    assert summary["inserted_count"] == 0


def test_tier_none_does_not_generate(temp_db_url):
    rid = str(uuid.uuid4())
    insert_opportunity_snapshots(
        temp_db_url,
        [_snap(run_id=rid, tier="none", opp_pass=True, pool_pass=True)],
    )
    summary = generate_signal_events_from_snapshots(temp_db_url, latest_run=True)
    assert summary["inserted_count"] == 0


def test_does_not_create_paper_positions(temp_db_url):
    """Phase 7f invariant: signal generation must NOT open paper positions."""
    rid = str(uuid.uuid4())
    insert_opportunity_snapshots(
        temp_db_url,
        [_snap(run_id=rid, tier="A", opp_pass=True, pool_pass=True)],
    )
    generate_signal_events_from_snapshots(temp_db_url, latest_run=True)

    from funding_sim_lab.storage.repository import fetch_paper_positions

    positions = fetch_paper_positions(temp_db_url)
    assert positions == []
    # And the inserted signal must have paper_position_id == None.
    rows = fetch_signal_events(temp_db_url)
    assert rows[0]["paper_position_id"] is None


def test_only_latest_run_processed(temp_db_url):
    old_rid = "old-run"
    new_rid = "new-run"
    # Insert old then new with distinct ts to ensure deterministic ordering.
    old = _snap(run_id=old_rid, symbol="OLDUSDT", tier="A", opp_pass=True)
    old["ts"] = "2026-01-01T00:00:00+00:00"
    new = _snap(run_id=new_rid, symbol="NEWUSDT", tier="A", opp_pass=True)
    new["ts"] = "2026-04-26T00:00:00+00:00"
    insert_opportunity_snapshots(temp_db_url, [old, new])

    summary = generate_signal_events_from_snapshots(temp_db_url, latest_run=True)
    assert summary["run_id"] == new_rid
    rows = fetch_signal_events(temp_db_url)
    assert len(rows) == 1
    assert rows[0]["canonical_symbol"] == "NEWUSDT"


def test_explicit_run_id_param_overrides_latest(temp_db_url):
    a = "run-a"
    b = "run-b"
    sa = _snap(run_id=a, symbol="AUSDT", tier="A", opp_pass=True)
    sa["ts"] = "2026-01-01T00:00:00+00:00"
    sb = _snap(run_id=b, symbol="BUSDT", tier="A", opp_pass=True)
    sb["ts"] = "2026-04-26T00:00:00+00:00"
    insert_opportunity_snapshots(temp_db_url, [sa, sb])
    summary = generate_signal_events_from_snapshots(temp_db_url, run_id=a, latest_run=False)
    assert summary["run_id"] == a
    assert summary["inserted_count"] == 1


def test_empty_db_returns_zero_summary(temp_db_url):
    summary = generate_signal_events_from_snapshots(temp_db_url, latest_run=True)
    assert summary["inserted_count"] == 0
    assert summary["selected_count"] == 0
    assert summary["run_id"] is None


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


runner = CliRunner()


def test_cli_generate_signal_events_summary(temp_db_url):
    rid = str(uuid.uuid4())
    insert_opportunity_snapshots(
        temp_db_url,
        [_snap(run_id=rid, tier="A", opp_pass=True, pool_pass=True)],
    )
    result = runner.invoke(
        app, ["generate-signal-events", "--latest-run", "--db-url", temp_db_url]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["run_id"] == rid
    assert payload["inserted_count"] == 1
    assert payload["opportunity_pass_count"] == 1
    assert "duplicate_count" in payload
    assert "high_score_observe_count" in payload
