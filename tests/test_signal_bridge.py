"""Tests for Phase 14: signal bridge / webhook output layer.

Covers:
  1.  Tier A opp → tier_a_opportunity signal emitted
  2.  Tier B opp → tier_b_opportunity signal emitted
  3.  Below threshold → no signal
  4.  Depth not feasible → no signal
  5.  Cooldown within a batch → not re-emitted
  6.  Webhook failure (mock 500) → delivery_status=failed, no exception
  7.  DB sink writes to signal_events table
  8.  Stdout sink prints JSON
  9.  signal_report aggregates correctly
  10. signal-to-paper-position linkage (paper_position_id set)
  11. CLI: show-signal-events
  12. CLI: signal-report
  13. CLI: emit-signals-once
  14. CLI: run-signal-bridge (2 iterations, poll_seconds=0)
  15. classify_signal edge cases
  16. insert / fetch / update round-trip

All tests are offline — no network calls.
"""
from __future__ import annotations

import json
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.signals.bridge import (
    classify_signal,
    emit_signals,
    emit_signals_once,
    link_signal_to_paper_position,
    run_signal_bridge,
)
from funding_sim_lab.storage.repository import (
    fetch_signal_events,
    insert_opportunity_snapshots,
    insert_signal_event,
    signal_report,
    update_signal_event,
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


def _opp(
    symbol="WIFUSDT",
    tier="A",
    pnl=200.0,
    feasible=True,
    le="bybit",
    se="bitunix",
    edge=210.0,
    cost=5.0,
    notional=5000.0,
) -> dict:
    return {
        "canonical_symbol": symbol,
        "long_exchange": le,
        "short_exchange": se,
        "quality_tier": tier,
        "depth_adjusted_pnl_bps": pnl,
        "depth_feasible": feasible,
        "funding_edge_bps": edge,
        "total_entry_cost_bps": cost,
        "notional": notional,
        "raw_context_json": json.dumps({"funding_interval_hours": 8}),
    }


def _stub_monitor_result():
    return {
        "run_id": str(uuid.uuid4()),
        "ts": datetime.now(timezone.utc).isoformat(),
        "combos_evaluated": 2,
        "combos_feasible": 2,
        "tier_a": 1,
        "tier_b": 1,
        "results": [],
        "errors": [],
    }


# ---------------------------------------------------------------------------
# Unit: classify_signal
# ---------------------------------------------------------------------------


def test_classify_tier_a():
    sig, reason = classify_signal(_opp(tier="A", pnl=100.0))
    assert sig == "tier_a_opportunity"
    assert reason is not None


def test_classify_tier_a_below_threshold():
    sig, _ = classify_signal(_opp(tier="A", pnl=99.9))
    assert sig is None


def test_classify_tier_b():
    sig, reason = classify_signal(_opp(tier="B", pnl=25.0))
    assert sig == "tier_b_opportunity"
    assert reason is not None


def test_classify_tier_b_below_threshold():
    sig, _ = classify_signal(_opp(tier="B", pnl=24.9))
    assert sig is None


def test_classify_not_feasible():
    sig, _ = classify_signal(_opp(tier="A", pnl=500.0, feasible=False))
    assert sig is None


def test_classify_unknown_tier():
    sig, _ = classify_signal(_opp(tier="C", pnl=999.0))
    assert sig is None


# ---------------------------------------------------------------------------
# Unit: emit_signals — DB sink
# ---------------------------------------------------------------------------


def test_emit_signals_db_sink(temp_db_url):
    opps = [_opp(tier="A", pnl=200.0), _opp(tier="B", pnl=30.0, symbol="DOTUSDT")]
    emitted = emit_signals(temp_db_url, opps, sinks=("db",))
    assert len(emitted) == 2
    rows = fetch_signal_events(temp_db_url, limit=10)
    assert len(rows) == 2
    types = {r["signal_type"] for r in rows}
    assert "tier_a_opportunity" in types
    assert "tier_b_opportunity" in types


def test_emit_signals_delivery_status_delivered(temp_db_url):
    emit_signals(temp_db_url, [_opp(tier="A", pnl=200.0)], sinks=("db",))
    rows = fetch_signal_events(temp_db_url, limit=10)
    assert rows[0]["delivery_status"] == "delivered"


def test_emit_signals_stdout_sink(temp_db_url, capsys):
    emit_signals(temp_db_url, [_opp(tier="A", pnl=150.0)], sinks=("stdout",))
    captured = capsys.readouterr()
    parsed = json.loads(captured.out.strip())
    assert parsed["signal_type"] == "tier_a_opportunity"


def test_emit_signals_no_signal_below_threshold(temp_db_url):
    opps = [_opp(tier="A", pnl=50.0), _opp(tier="B", pnl=10.0, symbol="DOTUSDT")]
    emitted = emit_signals(temp_db_url, opps, sinks=("db",))
    assert len(emitted) == 0
    rows = fetch_signal_events(temp_db_url, limit=10)
    assert len(rows) == 0


def test_emit_signals_tier_filter(temp_db_url):
    """If only tier A is allowed, tier B opps are skipped."""
    opps = [_opp(tier="A", pnl=200.0), _opp(tier="B", pnl=30.0, symbol="DOTUSDT")]
    emitted = emit_signals(temp_db_url, opps, sinks=("db",), allowed_tiers=("A",))
    assert len(emitted) == 1
    assert emitted[0]["signal_type"] == "tier_a_opportunity"


# ---------------------------------------------------------------------------
# Cooldown within a batch
# ---------------------------------------------------------------------------


def test_emit_signals_cooldown_within_batch(temp_db_url):
    """Same combo appearing twice in one call → only first emitted."""
    opps = [
        _opp(tier="A", pnl=200.0),
        _opp(tier="A", pnl=200.0),   # duplicate combo
    ]
    cooldown: set = set()
    emitted = emit_signals(temp_db_url, opps, sinks=("db",), cooldown_combos=cooldown)
    assert len(emitted) == 1


# ---------------------------------------------------------------------------
# Webhook sink
# ---------------------------------------------------------------------------


def test_emit_signals_webhook_success(temp_db_url):
    """Successful webhook call → delivery_status = delivered."""
    with patch("funding_sim_lab.signals.bridge._sink_webhook", return_value="delivered"):
        emitted = emit_signals(
            temp_db_url,
            [_opp(tier="A", pnl=200.0)],
            sinks=("db", "webhook"),
            webhook_url="http://mock.test/signal",
        )
    assert emitted[0]["delivery_status"] == "pending"  # initial; update happens after
    rows = fetch_signal_events(temp_db_url, limit=10)
    assert rows[0]["delivery_status"] == "delivered"


def test_emit_signals_webhook_failure(temp_db_url):
    """Webhook failure → delivery_status=failed, no exception raised."""
    with patch("funding_sim_lab.signals.bridge._sink_webhook", return_value="failed"):
        emitted = emit_signals(
            temp_db_url,
            [_opp(tier="A", pnl=200.0)],
            sinks=("db", "webhook"),
            webhook_url="http://mock.test/signal",
        )
    # Must not raise
    rows = fetch_signal_events(temp_db_url, limit=10)
    assert rows[0]["delivery_status"] == "failed"


# ---------------------------------------------------------------------------
# signal_report aggregates
# ---------------------------------------------------------------------------


def test_signal_report_empty(temp_db_url):
    report = signal_report(temp_db_url)
    assert report["total_signals"] == 0
    assert report["tier_a_count"] == 0
    assert report["tier_b_count"] == 0
    assert report["by_combo"] == []


def test_signal_report_counts(temp_db_url):
    emit_signals(
        temp_db_url,
        [
            _opp(tier="A", pnl=200.0),
            _opp(tier="B", pnl=30.0, symbol="DOTUSDT"),
        ],
        sinks=("db",),
    )
    report = signal_report(temp_db_url)
    assert report["total_signals"] == 2
    assert report["tier_a_count"] == 1
    assert report["tier_b_count"] == 1
    assert len(report["by_combo"]) == 2


def test_signal_report_symbol_filter(temp_db_url):
    emit_signals(
        temp_db_url,
        [
            _opp(tier="A", pnl=200.0, symbol="WIFUSDT"),
            _opp(tier="B", pnl=30.0, symbol="DOTUSDT"),
        ],
        sinks=("db",),
    )
    report = signal_report(temp_db_url, symbol="WIFUSDT")
    assert report["total_signals"] == 1
    assert report["tier_a_count"] == 1


# ---------------------------------------------------------------------------
# paper_position_id linkage
# ---------------------------------------------------------------------------


def test_link_signal_to_paper_position(temp_db_url):
    emit_signals(temp_db_url, [_opp(tier="A", pnl=200.0)], sinks=("db",))
    rows = fetch_signal_events(temp_db_url, limit=10)
    assert rows[0]["paper_position_id"] is None
    link_signal_to_paper_position(temp_db_url, rows[0]["id"], 99)
    rows2 = fetch_signal_events(temp_db_url, limit=10)
    assert rows2[0]["paper_position_id"] == 99


# ---------------------------------------------------------------------------
# insert/fetch/update round-trip
# ---------------------------------------------------------------------------


def test_insert_fetch_update_round_trip(temp_db_url):
    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "source_run_id": "test-run-001",
        "canonical_symbol": "WIFUSDT",
        "long_exchange": "bybit",
        "short_exchange": "bitunix",
        "quality_tier": "A",
        "funding_edge_bps": 210.0,
        "depth_adjusted_pnl_bps": 200.0,
        "total_entry_cost_bps": 5.0,
        "notional": 5000.0,
        "depth_feasible": True,
        "expected_next_funding_at": datetime.now(timezone.utc).isoformat(),
        "signal_type": "tier_a_opportunity",
        "signal_reason": "test reason",
        "delivery_status": "pending",
        "sinks_json": json.dumps(["db"]),
        "paper_position_id": None,
        "payload_json": "{}",
    }
    sid = insert_signal_event(temp_db_url, row)
    assert sid > 0

    fetched = fetch_signal_events(temp_db_url, limit=10)
    assert len(fetched) == 1
    assert fetched[0]["id"] == sid

    ok = update_signal_event(temp_db_url, sid, {"delivery_status": "delivered"})
    assert ok is True
    fetched2 = fetch_signal_events(temp_db_url, limit=10)
    assert fetched2[0]["delivery_status"] == "delivered"


# ---------------------------------------------------------------------------
# emit_signals_once
# ---------------------------------------------------------------------------


def _patch_monitor_and_snapshots(temp_db_url, snaps):
    """Patch run_monitor_iteration and pre-seed snapshots."""
    insert_opportunity_snapshots(temp_db_url, snaps)


def test_emit_signals_once(temp_db_url):
    """emit_signals_once with pre-seeded snapshots returns expected summary."""
    snaps = [
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": "seed",
            "canonical_symbol": "WIFUSDT",
            "long_exchange": "bybit",
            "short_exchange": "bitunix",
            "depth_feasible": True,
            "depth_adjusted_pnl_bps": 200.0,
            "total_entry_cost_bps": 5.0,
            "funding_edge_bps": 210.0,
            "quality_tier": "A",
            "notional": 5000.0,
            "raw_context_json": json.dumps({"funding_interval_hours": 8}),
        }
    ]
    insert_opportunity_snapshots(temp_db_url, snaps)

    monitor_mock = MagicMock(return_value=_stub_monitor_result())
    with patch(
        "funding_sim_lab.monitor.shortlist.run_monitor_iteration", monitor_mock
    ):
        result = emit_signals_once(
            db_url=temp_db_url,
            symbols=["WIFUSDT"],
            pairs=[("bybit", "bitunix")],
            allowed_tiers=("A", "B"),
            sinks=("db",),
        )
    assert "run_id" in result
    assert result["emitted"] >= 1
    assert result["tier_a"] >= 1


# ---------------------------------------------------------------------------
# run_signal_bridge
# ---------------------------------------------------------------------------


def test_run_signal_bridge_iterations(temp_db_url):
    """run_signal_bridge runs specified iterations and returns summaries."""
    snaps = [
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": "seed",
            "canonical_symbol": "WIFUSDT",
            "long_exchange": "bybit",
            "short_exchange": "bitunix",
            "depth_feasible": True,
            "depth_adjusted_pnl_bps": 200.0,
            "total_entry_cost_bps": 5.0,
            "funding_edge_bps": 210.0,
            "quality_tier": "A",
            "notional": 5000.0,
            "raw_context_json": json.dumps({"funding_interval_hours": 8}),
        }
    ]
    insert_opportunity_snapshots(temp_db_url, snaps)

    monitor_mock = MagicMock(return_value=_stub_monitor_result())
    with patch(
        "funding_sim_lab.monitor.shortlist.run_monitor_iteration", monitor_mock
    ):
        summaries = run_signal_bridge(
            db_url=temp_db_url,
            symbols=["WIFUSDT"],
            pairs=[("bybit", "bitunix")],
            allowed_tiers=("A", "B"),
            sinks=("db",),
            iterations=2,
            poll_seconds=0,
        )
    assert len(summaries) == 2
    for s in summaries:
        assert "run_id" in s
        assert "iteration" in s


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------

runner = CliRunner()


def test_cli_show_signal_events_empty(temp_db_url):
    result = runner.invoke(app, ["show-signal-events", "--db-url", temp_db_url, "--limit", "10"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert isinstance(data, list)
    assert len(data) == 0


def test_cli_show_signal_events_with_data(temp_db_url):
    emit_signals(temp_db_url, [_opp(tier="A", pnl=200.0)], sinks=("db",))
    result = runner.invoke(app, ["show-signal-events", "--db-url", temp_db_url, "--limit", "10"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert len(data) == 1
    assert data[0]["signal_type"] == "tier_a_opportunity"


def test_cli_signal_report_empty(temp_db_url):
    result = runner.invoke(app, ["signal-report", "--db-url", temp_db_url])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["total_signals"] == 0


def test_cli_signal_report_with_data(temp_db_url):
    emit_signals(
        temp_db_url,
        [_opp(tier="A", pnl=200.0), _opp(tier="B", pnl=30.0, symbol="DOTUSDT")],
        sinks=("db",),
    )
    result = runner.invoke(app, ["signal-report", "--db-url", temp_db_url])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["total_signals"] == 2
    assert data["tier_a_count"] == 1


def test_cli_emit_signals_once(temp_db_url):
    snaps = [
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": "seed",
            "canonical_symbol": "WIFUSDT",
            "long_exchange": "bybit",
            "short_exchange": "bitunix",
            "depth_feasible": True,
            "depth_adjusted_pnl_bps": 200.0,
            "total_entry_cost_bps": 5.0,
            "funding_edge_bps": 210.0,
            "quality_tier": "A",
            "notional": 5000.0,
            "raw_context_json": json.dumps({"funding_interval_hours": 8}),
        }
    ]
    insert_opportunity_snapshots(temp_db_url, snaps)
    monitor_mock = MagicMock(return_value=_stub_monitor_result())
    with patch(
        "funding_sim_lab.monitor.shortlist.run_monitor_iteration", monitor_mock
    ):
        result = runner.invoke(
            app,
            [
                "emit-signals-once",
                "--db-url", temp_db_url,
                "--symbols", "WIFUSDT",
                "--pairs", "bybit:bitunix",
                "--tiers", "A",
                "--tiers", "B",
                "--sink", "db",
            ],
        )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "run_id" in data
    assert "emitted" in data


def test_cli_run_signal_bridge(temp_db_url):
    snaps = [
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": "seed",
            "canonical_symbol": "WIFUSDT",
            "long_exchange": "bybit",
            "short_exchange": "bitunix",
            "depth_feasible": True,
            "depth_adjusted_pnl_bps": 200.0,
            "total_entry_cost_bps": 5.0,
            "funding_edge_bps": 210.0,
            "quality_tier": "A",
            "notional": 5000.0,
            "raw_context_json": json.dumps({"funding_interval_hours": 8}),
        }
    ]
    insert_opportunity_snapshots(temp_db_url, snaps)
    monitor_mock = MagicMock(return_value=_stub_monitor_result())
    with patch(
        "funding_sim_lab.monitor.shortlist.run_monitor_iteration", monitor_mock
    ):
        result = runner.invoke(
            app,
            [
                "run-signal-bridge",
                "--db-url", temp_db_url,
                "--symbols", "WIFUSDT",
                "--pairs", "bybit:bitunix",
                "--tiers", "A",
                "--tiers", "B",
                "--iterations", "2",
                "--poll-seconds", "0",
                "--sink", "db",
            ],
        )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert isinstance(data, list)
    assert len(data) == 2
