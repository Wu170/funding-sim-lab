"""Tests for Phase 16: approved-signal → paper execution bridge.

Covers:
  1.  approved signal opens a paper position
  2.  same signal not executed twice (idempotency)
  3.  open position for same combo → skipped (executed_skipped)
  4.  executed decision row written with paper_position_id
  5.  execution_report aggregates correctly
  6.  --dry-run does not write anything
  7.  tier filter skips disallowed tiers
  8.  max_open_positions cap respected
  9.  depth_feasible=False signal is skipped
  10. CLI: execute-approved-signals
  11. CLI: show-approved-signals
  12. CLI: execution-report
  13. execution with paper PnL linkage in report

All tests are offline — no network calls.
"""
from __future__ import annotations

import json
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.paper.engine import open_paper_position
from funding_sim_lab.signals.executor import (
    execute_approved_signals,
    execution_report,
)
from funding_sim_lab.signals.receiver import (
    approve_signal,
    create_decision_for_signal,
)
from funding_sim_lab.storage.repository import (
    fetch_open_paper_positions,
    fetch_signal_decisions,
    insert_signal_event,
)
from funding_sim_lab.storage.schema import init_db


# ---------------------------------------------------------------------------
# Fixtures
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


def _signal_row(
    symbol="WIFUSDT",
    tier="A",
    pnl=200.0,
    le="bybit",
    se="bitunix",
    feasible=True,
) -> dict:
    ts = datetime.now(timezone.utc).isoformat()
    ctx = json.dumps({"funding_interval_hours": 8})
    return {
        "ts": ts,
        "source_run_id": str(uuid.uuid4()),
        "canonical_symbol": symbol,
        "long_exchange": le,
        "short_exchange": se,
        "quality_tier": tier,
        "funding_edge_bps": pnl + 10,
        "depth_adjusted_pnl_bps": pnl,
        "total_entry_cost_bps": 5.0,
        "notional": 5000.0,
        "depth_feasible": feasible,
        "expected_next_funding_at": ts,
        "signal_type": "tier_a_opportunity" if tier == "A" else "tier_b_opportunity",
        "signal_reason": "test",
        "delivery_status": "delivered",
        "sinks_json": json.dumps(["db"]),
        "paper_position_id": None,
        "payload_json": ctx,
    }


def _approved_signal(db_url, **kwargs) -> int:
    """Insert a signal and approve it; returns signal_event_id."""
    sid = insert_signal_event(db_url, _signal_row(**kwargs))
    create_decision_for_signal(db_url, sid)
    approve_signal(db_url, sid, operator="test")
    return sid


# ---------------------------------------------------------------------------
# Core execute_approved_signals
# ---------------------------------------------------------------------------


def test_approved_signal_opens_paper_position(temp_db_url):
    sid = _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    result = execute_approved_signals(temp_db_url, allowed_tiers=("A", "B"))
    assert result["executed"] == 1
    open_pos = fetch_open_paper_positions(temp_db_url)
    assert len(open_pos) == 1
    assert open_pos[0]["canonical_symbol"] == "WIFUSDT"


def test_executed_decision_written(temp_db_url):
    sid = _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    execute_approved_signals(temp_db_url)
    decs = fetch_signal_decisions(temp_db_url, signal_event_id=sid)
    statuses = [d["decision_status"] for d in decs]
    assert "executed" in statuses


def test_paper_position_id_linked(temp_db_url):
    """signal_events.paper_position_id must be set after execution."""
    from funding_sim_lab.storage.repository import fetch_signal_events
    sid = _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    execute_approved_signals(temp_db_url)
    sigs = fetch_signal_events(temp_db_url, limit=10)
    assert sigs[0]["paper_position_id"] is not None


def test_idempotency_no_duplicate_execution(temp_db_url):
    """Running execute_approved_signals twice does not open a second position."""
    sid = _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    execute_approved_signals(temp_db_url)
    result2 = execute_approved_signals(temp_db_url)
    assert result2["skipped_already_executed"] == 1
    open_pos = fetch_open_paper_positions(temp_db_url)
    assert len(open_pos) == 1


def test_open_position_same_combo_skipped(temp_db_url):
    """If an open paper position already exists for the combo, skip."""
    # Manually open a position
    opp = {
        "canonical_symbol": "WIFUSDT", "long_exchange": "bybit", "short_exchange": "bitunix",
        "quality_tier": "A", "depth_feasible": True, "depth_adjusted_pnl_bps": 200.0,
        "funding_edge_bps": 210.0, "total_entry_cost_bps": 5.0, "notional": 5000.0,
        "raw_context_json": json.dumps({"funding_interval_hours": 8}), "id": None,
    }
    open_paper_position(temp_db_url, opp)

    sid = _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    result = execute_approved_signals(temp_db_url)
    assert result["skipped_open_position_exists"] == 1
    # Still only one open position
    assert len(fetch_open_paper_positions(temp_db_url)) == 1


def test_tier_filter_skips_disallowed(temp_db_url):
    """Tier B signal not executed when allowed_tiers=('A',)."""
    sid = _approved_signal(temp_db_url, symbol="DOTUSDT", tier="B", pnl=50.0)
    result = execute_approved_signals(temp_db_url, allowed_tiers=("A",))
    assert result["skipped_tier"] == 1
    assert result["executed"] == 0


def test_max_open_positions_cap(temp_db_url):
    """When max_open_positions=1 and one is already open, second is skipped."""
    sid1 = _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    sid2 = _approved_signal(temp_db_url, symbol="DOTUSDT", tier="A", pnl=150.0)
    result = execute_approved_signals(temp_db_url, max_open_positions=1)
    assert result["executed"] == 1
    assert result["skipped_max_positions"] == 1


def test_not_feasible_signal_skipped(temp_db_url):
    sid = _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0, feasible=False)
    result = execute_approved_signals(temp_db_url)
    assert result["skipped_not_feasible"] == 1
    assert result["executed"] == 0


def test_dry_run_no_writes(temp_db_url):
    sid = _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    result = execute_approved_signals(temp_db_url, dry_run=True)
    assert result["dry_run"] is True
    assert result["executed"] == 1  # would-execute count
    # No actual paper positions created
    assert len(fetch_open_paper_positions(temp_db_url)) == 0
    # No 'executed' decision rows
    decs = fetch_signal_decisions(temp_db_url, signal_event_id=sid)
    statuses = [d["decision_status"] for d in decs]
    assert "executed" not in statuses


# ---------------------------------------------------------------------------
# execution_report
# ---------------------------------------------------------------------------


def test_execution_report_empty(temp_db_url):
    report = execution_report(temp_db_url)
    assert report["total_approved"] == 0
    assert report["total_executed"] == 0
    assert report["executed_outcomes"] == []


def test_execution_report_after_execution(temp_db_url):
    sid = _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    execute_approved_signals(temp_db_url)
    report = execution_report(temp_db_url)
    assert report["total_executed"] == 1
    assert len(report["executed_outcomes"]) == 1
    assert report["executed_outcomes"][0]["paper_status"] == "open"


def test_execution_report_skipped_counted(temp_db_url):
    # Open existing position
    opp = {
        "canonical_symbol": "DOTUSDT", "long_exchange": "bybit", "short_exchange": "bitunix",
        "quality_tier": "B", "depth_feasible": True, "depth_adjusted_pnl_bps": 50.0,
        "funding_edge_bps": 60.0, "total_entry_cost_bps": 5.0, "notional": 5000.0,
        "raw_context_json": json.dumps({"funding_interval_hours": 8}), "id": None,
    }
    open_paper_position(temp_db_url, opp)

    sid = _approved_signal(temp_db_url, symbol="DOTUSDT", tier="B", le="bybit", se="bitunix", pnl=50.0)
    result = execute_approved_signals(temp_db_url)
    assert result["skipped_open_position_exists"] == 1
    report = execution_report(temp_db_url)
    assert report["total_skipped"] == 1


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------

runner = CliRunner()


def test_cli_execute_approved_signals_empty(temp_db_url):
    result = runner.invoke(
        app,
        ["execute-approved-signals", "--db-url", temp_db_url, "--tiers", "A", "--tiers", "B"],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["executed"] == 0


def test_cli_execute_approved_signals_with_data(temp_db_url):
    _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    result = runner.invoke(
        app,
        ["execute-approved-signals", "--db-url", temp_db_url, "--tiers", "A", "--tiers", "B"],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["executed"] == 1


def test_cli_execute_dry_run(temp_db_url):
    _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    result = runner.invoke(
        app,
        ["execute-approved-signals", "--db-url", temp_db_url, "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["dry_run"] is True
    assert data["executed"] == 1
    assert len(fetch_open_paper_positions(temp_db_url)) == 0


def test_cli_show_approved_signals_empty(temp_db_url):
    result = runner.invoke(app, ["show-approved-signals", "--db-url", temp_db_url])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert isinstance(data, list)
    assert len(data) == 0


def test_cli_show_approved_signals_with_data(temp_db_url):
    sid = _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    result = runner.invoke(app, ["show-approved-signals", "--db-url", temp_db_url])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert len(data) == 1
    assert data[0]["signal"]["canonical_symbol"] == "WIFUSDT"


def test_cli_show_approved_signals_excludes_executed(temp_db_url):
    """After execution, approved signals should no longer appear as pending."""
    sid = _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    execute_approved_signals(temp_db_url)
    result = runner.invoke(app, ["show-approved-signals", "--db-url", temp_db_url])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert len(data) == 0


def test_cli_execution_report_empty(temp_db_url):
    result = runner.invoke(app, ["execution-report", "--db-url", temp_db_url])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["total_executed"] == 0


def test_cli_execution_report_with_data(temp_db_url):
    _approved_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    execute_approved_signals(temp_db_url)
    result = runner.invoke(app, ["execution-report", "--db-url", temp_db_url])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["total_executed"] == 1
    assert len(data["executed_outcomes"]) == 1
