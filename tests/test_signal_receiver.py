"""Tests for Phase 15: signal receiver / manual approval layer.

Covers:
  1.  signal decision default creation (status=new)
  2.  ack-signal transition: new → acknowledged
  3.  approve-signal transition: acknowledged → approved
  4.  reject-signal transition: new → rejected
  5.  show-pending-signals filters correctly
  6.  signal-decision-report aggregates correctly
  7.  signal + paper result linkage in decision report
  8.  duplicate decision history is preserved (new row each time)
  9.  invalid transition raises ValueError
  10. auto_create_decisions skips signals that already have a decision
  11. recommend_decision returns 'approve' for priority symbols
  12. recommend_decision returns 'needs_review' for watchlist symbols
  13. CLI: show-pending-signals
  14. CLI: ack-signal
  15. CLI: approve-signal
  16. CLI: reject-signal
  17. CLI: signal-decision-report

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
from funding_sim_lab.signals.bridge import emit_signals
from funding_sim_lab.signals.receiver import (
    acknowledge_signal,
    approve_signal,
    auto_create_decisions,
    consume_from_db,
    create_decision_for_signal,
    expire_signal,
    recommend_decision,
    reject_signal,
)
from funding_sim_lab.storage.repository import (
    fetch_pending_signal_decisions,
    fetch_signal_decisions,
    fetch_signal_events,
    insert_signal_event,
    signal_decision_report,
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
) -> dict:
    ts = datetime.now(timezone.utc).isoformat()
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
        "depth_feasible": True,
        "expected_next_funding_at": ts,
        "signal_type": "tier_a_opportunity" if tier == "A" else "tier_b_opportunity",
        "signal_reason": "test",
        "delivery_status": "delivered",
        "sinks_json": json.dumps(["db"]),
        "paper_position_id": None,
        "payload_json": "{}",
    }


def _insert_signal(db_url, **kwargs) -> int:
    return insert_signal_event(db_url, _signal_row(**kwargs))


# ---------------------------------------------------------------------------
# Unit: create_decision_for_signal
# ---------------------------------------------------------------------------


def test_create_decision_default_status(temp_db_url):
    sid = _insert_signal(temp_db_url)
    did = create_decision_for_signal(temp_db_url, sid)
    assert did > 0
    rows = fetch_signal_decisions(temp_db_url, signal_event_id=sid)
    assert len(rows) == 1
    assert rows[0]["decision_status"] == "new"
    assert rows[0]["signal_event_id"] == sid


def test_create_decision_preserves_history(temp_db_url):
    sid = _insert_signal(temp_db_url)
    did1 = create_decision_for_signal(temp_db_url, sid)
    did2 = create_decision_for_signal(temp_db_url, sid)
    assert did1 != did2
    rows = fetch_signal_decisions(temp_db_url, signal_event_id=sid)
    assert len(rows) == 2


# ---------------------------------------------------------------------------
# Unit: transitions
# ---------------------------------------------------------------------------


def test_acknowledge_signal(temp_db_url):
    sid = _insert_signal(temp_db_url)
    create_decision_for_signal(temp_db_url, sid)
    result = acknowledge_signal(temp_db_url, sid, operator="alice")
    assert result["decision_status"] == "acknowledged"
    assert result["operator"] == "alice"


def test_approve_signal(temp_db_url):
    sid = _insert_signal(temp_db_url)
    create_decision_for_signal(temp_db_url, sid)
    acknowledge_signal(temp_db_url, sid, operator="bob")
    result = approve_signal(temp_db_url, sid, operator="bob", reason="looks good")
    assert result["decision_status"] == "approved"
    assert result["decision_reason"] == "looks good"


def test_reject_signal(temp_db_url):
    sid = _insert_signal(temp_db_url)
    create_decision_for_signal(temp_db_url, sid)
    result = reject_signal(temp_db_url, sid, operator="carol", reason="not convinced")
    assert result["decision_status"] == "rejected"


def test_approve_directly_from_new(temp_db_url):
    """Approving from 'new' is allowed (skip ack step)."""
    sid = _insert_signal(temp_db_url)
    create_decision_for_signal(temp_db_url, sid)
    result = approve_signal(temp_db_url, sid, operator="dave")
    assert result["decision_status"] == "approved"


def test_invalid_transition_raises(temp_db_url):
    sid = _insert_signal(temp_db_url)
    create_decision_for_signal(temp_db_url, sid)
    reject_signal(temp_db_url, sid, operator="eve")
    with pytest.raises(ValueError):
        # Cannot ack after rejection
        acknowledge_signal(temp_db_url, sid, operator="eve")


# ---------------------------------------------------------------------------
# Unit: auto_create_decisions
# ---------------------------------------------------------------------------


def test_auto_create_decisions_skips_existing(temp_db_url):
    sid1 = _insert_signal(temp_db_url, symbol="WIFUSDT")
    sid2 = _insert_signal(temp_db_url, symbol="DOTUSDT")
    # Create decision for sid1 already
    create_decision_for_signal(temp_db_url, sid1)

    created = auto_create_decisions(temp_db_url)
    # Only sid2 should get a new decision
    assert len(created) == 1
    rows = fetch_signal_decisions(temp_db_url, signal_event_id=sid2)
    assert len(rows) == 1


def test_auto_create_decisions_idempotent(temp_db_url):
    sid = _insert_signal(temp_db_url)
    auto_create_decisions(temp_db_url)
    auto_create_decisions(temp_db_url)
    rows = fetch_signal_decisions(temp_db_url, signal_event_id=sid)
    assert len(rows) == 1  # Not duplicated


# ---------------------------------------------------------------------------
# Unit: recommend_decision
# ---------------------------------------------------------------------------


def test_recommend_priority_symbol_approve():
    sig = {
        "canonical_symbol": "WIFUSDT",
        "quality_tier": "A",
        "depth_feasible": True,
        "depth_adjusted_pnl_bps": 150.0,
    }
    assert recommend_decision(sig) == "approve"


def test_recommend_priority_symbol_below_threshold():
    sig = {
        "canonical_symbol": "WIFUSDT",
        "quality_tier": "A",
        "depth_feasible": True,
        "depth_adjusted_pnl_bps": 10.0,
    }
    assert recommend_decision(sig) == "needs_review"


def test_recommend_watchlist_symbol():
    sig = {
        "canonical_symbol": "0GUSDT",
        "quality_tier": "A",
        "depth_feasible": True,
        "depth_adjusted_pnl_bps": 200.0,
    }
    assert recommend_decision(sig) == "needs_review"


def test_recommend_dotusdt_approve():
    sig = {
        "canonical_symbol": "DOTUSDT",
        "quality_tier": "B",
        "depth_feasible": True,
        "depth_adjusted_pnl_bps": 30.0,
    }
    assert recommend_decision(sig) == "approve"


# ---------------------------------------------------------------------------
# Unit: fetch_pending_signal_decisions
# ---------------------------------------------------------------------------


def test_fetch_pending_returns_new_decisions(temp_db_url):
    sid = _insert_signal(temp_db_url, symbol="WIFUSDT")
    create_decision_for_signal(temp_db_url, sid)
    rows = fetch_pending_signal_decisions(temp_db_url)
    assert len(rows) == 1
    assert rows[0]["decision_status"] == "new"
    assert rows[0]["signal"]["canonical_symbol"] == "WIFUSDT"


def test_fetch_pending_excludes_approved(temp_db_url):
    sid = _insert_signal(temp_db_url, symbol="WIFUSDT")
    create_decision_for_signal(temp_db_url, sid)
    approve_signal(temp_db_url, sid, operator="test")
    rows = fetch_pending_signal_decisions(temp_db_url)
    assert len(rows) == 0


def test_fetch_pending_symbol_filter(temp_db_url):
    sid1 = _insert_signal(temp_db_url, symbol="WIFUSDT")
    sid2 = _insert_signal(temp_db_url, symbol="DOTUSDT")
    create_decision_for_signal(temp_db_url, sid1)
    create_decision_for_signal(temp_db_url, sid2)
    rows = fetch_pending_signal_decisions(temp_db_url, symbol="WIFUSDT")
    assert len(rows) == 1
    assert rows[0]["signal"]["canonical_symbol"] == "WIFUSDT"


def test_fetch_pending_sorted_by_tier_then_pnl(temp_db_url):
    sid_a = _insert_signal(temp_db_url, symbol="WIFUSDT", tier="A", pnl=200.0)
    sid_b = _insert_signal(temp_db_url, symbol="DOTUSDT", tier="B", pnl=50.0)
    create_decision_for_signal(temp_db_url, sid_a)
    create_decision_for_signal(temp_db_url, sid_b)
    rows = fetch_pending_signal_decisions(temp_db_url)
    assert rows[0]["signal"]["quality_tier"] == "A"


# ---------------------------------------------------------------------------
# Unit: signal_decision_report
# ---------------------------------------------------------------------------


def test_decision_report_empty(temp_db_url):
    report = signal_decision_report(temp_db_url)
    assert report["total_signals"] == 0
    assert report["total_decisions"] == 0
    assert report["status_counts"]["approved"] == 0


def test_decision_report_counts(temp_db_url):
    sid1 = _insert_signal(temp_db_url, symbol="WIFUSDT", tier="A")
    sid2 = _insert_signal(temp_db_url, symbol="DOTUSDT", tier="B")
    sid3 = _insert_signal(temp_db_url, symbol="0GUSDT", tier="B")

    create_decision_for_signal(temp_db_url, sid1)
    create_decision_for_signal(temp_db_url, sid2)
    create_decision_for_signal(temp_db_url, sid3)

    approve_signal(temp_db_url, sid1, operator="op1")
    reject_signal(temp_db_url, sid2, operator="op1")

    report = signal_decision_report(temp_db_url)
    assert report["total_signals"] == 3
    assert report["status_counts"]["approved"] == 1
    assert report["status_counts"]["rejected"] == 1
    assert report["status_counts"]["new"] == 1


def test_decision_report_by_tier(temp_db_url):
    sid_a = _insert_signal(temp_db_url, symbol="WIFUSDT", tier="A")
    sid_b = _insert_signal(temp_db_url, symbol="DOTUSDT", tier="B")
    create_decision_for_signal(temp_db_url, sid_a)
    create_decision_for_signal(temp_db_url, sid_b)
    approve_signal(temp_db_url, sid_a, operator="x")
    report = signal_decision_report(temp_db_url)
    by_tier = {r["tier"]: r for r in report["by_tier"]}
    assert by_tier["A"]["approved"] == 1
    assert by_tier["B"]["approved"] == 0


def test_decision_report_symbol_filter(temp_db_url):
    sid1 = _insert_signal(temp_db_url, symbol="WIFUSDT", tier="A")
    sid2 = _insert_signal(temp_db_url, symbol="DOTUSDT", tier="B")
    create_decision_for_signal(temp_db_url, sid1)
    create_decision_for_signal(temp_db_url, sid2)
    report = signal_decision_report(temp_db_url, symbol="WIFUSDT")
    assert report["total_signals"] == 1


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------

runner = CliRunner()


def test_cli_show_pending_signals_empty(temp_db_url):
    result = runner.invoke(app, ["show-pending-signals", "--db-url", temp_db_url])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert isinstance(data, list)


def test_cli_show_pending_signals_with_data(temp_db_url):
    sid = _insert_signal(temp_db_url, symbol="WIFUSDT")
    result = runner.invoke(app, ["show-pending-signals", "--db-url", temp_db_url])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert len(data) == 1
    assert data[0]["signal"]["canonical_symbol"] == "WIFUSDT"


def test_cli_ack_signal(temp_db_url):
    sid = _insert_signal(temp_db_url, symbol="WIFUSDT")
    create_decision_for_signal(temp_db_url, sid)
    result = runner.invoke(
        app,
        ["ack-signal", "--db-url", temp_db_url, "--signal-id", str(sid), "--operator", "vscode"],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["decision_status"] == "acknowledged"
    assert data["operator"] == "vscode"


def test_cli_approve_signal(temp_db_url):
    sid = _insert_signal(temp_db_url, symbol="DOTUSDT")
    create_decision_for_signal(temp_db_url, sid)
    result = runner.invoke(
        app,
        [
            "approve-signal",
            "--db-url", temp_db_url,
            "--signal-id", str(sid),
            "--operator", "vscode",
            "--reason", "tier A feasible",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["decision_status"] == "approved"
    assert data["decision_reason"] == "tier A feasible"


def test_cli_reject_signal(temp_db_url):
    sid = _insert_signal(temp_db_url, symbol="0GUSDT")
    create_decision_for_signal(temp_db_url, sid)
    result = runner.invoke(
        app,
        [
            "reject-signal",
            "--db-url", temp_db_url,
            "--signal-id", str(sid),
            "--operator", "vscode",
            "--reason", "watchlist only",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["decision_status"] == "rejected"


def test_cli_signal_decision_report_empty(temp_db_url):
    result = runner.invoke(app, ["signal-decision-report", "--db-url", temp_db_url])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["total_signals"] == 0


def test_cli_signal_decision_report_with_data(temp_db_url):
    sid1 = _insert_signal(temp_db_url, symbol="WIFUSDT", tier="A")
    sid2 = _insert_signal(temp_db_url, symbol="DOTUSDT", tier="B")
    create_decision_for_signal(temp_db_url, sid1)
    create_decision_for_signal(temp_db_url, sid2)
    approve_signal(temp_db_url, sid1, operator="op")
    result = runner.invoke(app, ["signal-decision-report", "--db-url", temp_db_url])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["status_counts"]["approved"] == 1
    assert data["status_counts"]["new"] == 1
