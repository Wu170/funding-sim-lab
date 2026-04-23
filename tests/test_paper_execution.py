"""Tests for Phase 12: paper execution pipeline.

Covers:
  1. Tier A / B snapshot → paper position opened
  2. Tier C / none → not opened
  3. Infeasible snapshot → not opened
  4. open_paper_position fields populated correctly
  5. close_paper_position PnL calculation
  6. advance_paper_positions closes past-deadline positions
  7. advance_paper_positions leaves future positions open
  8. paper_position_report aggregates correctly
  9. paper-open-from-shortlist CLI
  10. paper-step CLI
  11. show-paper-positions CLI (no filter / by status / by symbol / by pair)
  12. paper-report CLI
  13. Empty DB → stable CLI output
  14. source_run_id consistent across one open-from-shortlist call
  15. Event log: opened + funding_settled + closed events recorded

All tests are offline — no network access.
"""
from __future__ import annotations

import json
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.paper.engine import (
    advance_paper_positions,
    close_paper_position,
    open_from_opportunity_snapshots,
    open_paper_position,
    paper_position_report,
)
from funding_sim_lab.storage.repository import (
    fetch_paper_position_events,
    fetch_paper_positions,
    insert_opportunity_snapshots,
    insert_paper_position,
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
    sym="WIFUSDT",
    le="bybit",
    se="bitunix",
    tier="A",
    pnl=200.0,
    edge=50.0,
    cost=10.0,
    feasible=True,
    opp_id=1,
):
    return {
        "id": opp_id,
        "ts": "2026-04-23T12:00:00+00:00",
        "run_id": "run-test",
        "canonical_symbol": sym,
        "long_exchange": le,
        "short_exchange": se,
        "depth_feasible": feasible,
        "depth_adjusted_pnl_bps": pnl,
        "total_entry_cost_bps": cost,
        "funding_edge_bps": edge,
        "quality_tier": tier,
        "raw_context_json": json.dumps({"funding_interval_hours": 8}),
        "notional": 5000.0,
        "historical_p99_label_net_pnl_2c": None,
        "long_levels_consumed": 3,
        "short_levels_consumed": 2,
        "long_depth_top5_notional": None,
        "short_depth_top5_notional": None,
        "infeasibility_reason": None,
    }


def _seed_opportunity(db_url, **kw):
    opp = _opp(**kw)
    insert_opportunity_snapshots(db_url, [{
        "ts": opp["ts"],
        "run_id": opp["run_id"],
        "canonical_symbol": opp["canonical_symbol"],
        "long_exchange": opp["long_exchange"],
        "short_exchange": opp["short_exchange"],
        "depth_feasible": opp["depth_feasible"],
        "depth_adjusted_pnl_bps": opp["depth_adjusted_pnl_bps"],
        "total_entry_cost_bps": opp["total_entry_cost_bps"],
        "funding_edge_bps": opp["funding_edge_bps"],
        "quality_tier": opp["quality_tier"],
        "notional": opp["notional"],
        "raw_context_json": opp["raw_context_json"],
    }])
    return opp


# ---------------------------------------------------------------------------
# 1. open_paper_position entry rules
# ---------------------------------------------------------------------------


class TestOpenPaperPosition:
    def test_tier_a_opens_position(self, temp_db_url):
        opp = _opp(tier="A")
        pos = open_paper_position(temp_db_url, opp)
        assert pos is not None
        assert pos["entry_quality_tier"] == "A"
        assert pos["status"] == "open"

    def test_tier_b_opens_position(self, temp_db_url):
        opp = _opp(tier="B", pnl=50.0)
        pos = open_paper_position(temp_db_url, opp)
        assert pos is not None
        assert pos["entry_quality_tier"] == "B"

    def test_tier_c_skipped(self, temp_db_url):
        opp = _opp(tier="C", pnl=10.0)
        pos = open_paper_position(temp_db_url, opp)
        assert pos is None

    def test_tier_none_skipped(self, temp_db_url):
        opp = _opp(tier="none", pnl=2.0)
        pos = open_paper_position(temp_db_url, opp)
        assert pos is None

    def test_infeasible_skipped(self, temp_db_url):
        opp = _opp(tier="A", feasible=False)
        pos = open_paper_position(temp_db_url, opp)
        assert pos is None

    def test_required_fields_populated(self, temp_db_url):
        opp = _opp(tier="A", pnl=200.0, edge=50.0, cost=10.0)
        pos = open_paper_position(temp_db_url, opp, notional=5000.0)
        assert pos["canonical_symbol"] == "WIFUSDT"
        assert pos["long_exchange"] == "bybit"
        assert pos["short_exchange"] == "bitunix"
        assert pos["entry_notional"] == 5000.0
        assert pos["entry_depth_adjusted_pnl_bps"] == pytest.approx(200.0)
        assert pos["entry_funding_edge_bps"] == pytest.approx(50.0)
        assert pos["entry_total_cost_bps"] == pytest.approx(10.0)
        assert pos["expected_next_funding_at"] is not None

    def test_expected_next_funding_is_8h_later(self, temp_db_url):
        opp = _opp()
        pos = open_paper_position(temp_db_url, opp)
        opened = datetime.fromisoformat(pos["opened_at"])
        expected = datetime.fromisoformat(pos["expected_next_funding_at"])
        diff_hours = (expected - opened).total_seconds() / 3600
        assert diff_hours == pytest.approx(8.0, abs=0.1)

    def test_opened_event_written(self, temp_db_url):
        opp = _opp()
        pos = open_paper_position(temp_db_url, opp)
        events = fetch_paper_position_events(temp_db_url, pos["id"])
        assert any(e["event_type"] == "opened" for e in events)

    def test_custom_allowed_tiers(self, temp_db_url):
        """Tier C allowed when custom allowed_tiers=('A','B','C')."""
        opp = _opp(tier="C", pnl=10.0)
        pos = open_paper_position(temp_db_url, opp, allowed_tiers=("A", "B", "C"))
        assert pos is not None

    def test_run_id_passed_through(self, temp_db_url):
        opp = _opp()
        rid = "custom-run-xyz"
        pos = open_paper_position(temp_db_url, opp, run_id=rid)
        assert pos["run_id"] == rid


# ---------------------------------------------------------------------------
# 2. close_paper_position PnL calculation
# ---------------------------------------------------------------------------


class TestClosePaperPosition:
    def _open_pos(self, db_url, edge=50.0, cost=10.0, pnl_bps=200.0):
        opp = _opp(edge=edge, cost=cost, pnl=pnl_bps)
        return open_paper_position(db_url, opp)

    def test_net_pnl_edge_minus_cost(self, temp_db_url):
        pos = self._open_pos(temp_db_url, edge=50.0, cost=10.0)
        closed = close_paper_position(temp_db_url, pos, actual_holding_cycles=1)
        # funding_pnl = 50 * 1 = 50, exit_cost = 10, net = 40
        assert closed["realized_funding_pnl_bps"] == pytest.approx(50.0)
        assert closed["realized_exit_cost_bps"] == pytest.approx(10.0)
        assert closed["realized_net_pnl_bps"] == pytest.approx(40.0)

    def test_holding_2_cycles(self, temp_db_url):
        pos = self._open_pos(temp_db_url, edge=50.0, cost=10.0)
        closed = close_paper_position(temp_db_url, pos, actual_holding_cycles=2)
        assert closed["realized_funding_pnl_bps"] == pytest.approx(100.0)
        assert closed["realized_net_pnl_bps"] == pytest.approx(90.0)

    def test_override_funding_pnl(self, temp_db_url):
        pos = self._open_pos(temp_db_url, edge=50.0, cost=10.0)
        closed = close_paper_position(
            temp_db_url, pos, override_funding_pnl_bps=30.0
        )
        assert closed["realized_funding_pnl_bps"] == pytest.approx(30.0)
        assert closed["realized_net_pnl_bps"] == pytest.approx(20.0)

    def test_status_becomes_closed(self, temp_db_url):
        pos = self._open_pos(temp_db_url)
        closed = close_paper_position(temp_db_url, pos)
        assert closed["status"] == "closed"
        assert closed["closed_at"] is not None

    def test_close_reason_stored(self, temp_db_url):
        pos = self._open_pos(temp_db_url)
        closed = close_paper_position(temp_db_url, pos, close_reason="signal_deteriorated")
        assert closed["close_reason"] == "signal_deteriorated"

    def test_closed_event_written(self, temp_db_url):
        pos = self._open_pos(temp_db_url)
        close_paper_position(temp_db_url, pos)
        events = fetch_paper_position_events(temp_db_url, pos["id"])
        assert any(e["event_type"] == "closed" for e in events)

    def test_negative_pnl_when_cost_exceeds_edge(self, temp_db_url):
        pos = self._open_pos(temp_db_url, edge=5.0, cost=20.0)
        closed = close_paper_position(temp_db_url, pos)
        assert closed["realized_net_pnl_bps"] < 0

    def test_fallback_to_depth_adjusted_pnl_when_no_edge(self, temp_db_url):
        """When entry_funding_edge_bps is None, fall back to depth_adjusted_pnl."""
        opp = _opp(edge=None, pnl=80.0, cost=5.0)
        pos = open_paper_position(temp_db_url, opp)
        closed = close_paper_position(temp_db_url, pos)
        assert closed["realized_funding_pnl_bps"] == pytest.approx(80.0)
        assert closed["realized_net_pnl_bps"] == pytest.approx(75.0)


# ---------------------------------------------------------------------------
# 3. advance_paper_positions
# ---------------------------------------------------------------------------


class TestAdvancePaperPositions:
    def _open_pos_with_funding_at(self, db_url, next_funding_at: str, edge=50.0, cost=5.0):
        opp = _opp(edge=edge, cost=cost)
        pos = open_paper_position(db_url, opp)
        # Patch the expected_next_funding_at directly
        from funding_sim_lab.storage.repository import update_paper_position
        update_paper_position(db_url, pos["id"], {"expected_next_funding_at": next_funding_at})
        pos["expected_next_funding_at"] = next_funding_at
        return pos

    def test_past_deadline_closes_position(self, temp_db_url):
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        self._open_pos_with_funding_at(temp_db_url, past)
        result = advance_paper_positions(temp_db_url)
        assert result["closed"] == 1
        assert result["still_open"] == 0

    def test_future_deadline_leaves_open(self, temp_db_url):
        future = (datetime.now(timezone.utc) + timedelta(hours=8)).isoformat()
        self._open_pos_with_funding_at(temp_db_url, future)
        result = advance_paper_positions(temp_db_url)
        assert result["closed"] == 0
        assert result["still_open"] == 1

    def test_closed_position_has_correct_reason(self, temp_db_url):
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        pos = self._open_pos_with_funding_at(temp_db_url, past)
        advance_paper_positions(temp_db_url)
        rows = fetch_paper_positions(temp_db_url, status="closed")
        assert len(rows) == 1
        assert rows[0]["close_reason"] == "funding_settled"

    def test_funding_settled_event_written(self, temp_db_url):
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        pos = self._open_pos_with_funding_at(temp_db_url, past)
        advance_paper_positions(temp_db_url)
        events = fetch_paper_position_events(temp_db_url, pos["id"])
        event_types = [e["event_type"] for e in events]
        assert "funding_settled" in event_types
        assert "closed" in event_types

    def test_now_override_deterministic(self, temp_db_url):
        """With now override: position with funding at T+1h doesn't close if now=T."""
        t = datetime(2026, 4, 23, 12, 0, 0, tzinfo=timezone.utc)
        future = (t + timedelta(hours=1)).isoformat()
        self._open_pos_with_funding_at(temp_db_url, future)
        result = advance_paper_positions(temp_db_url, now=t)
        assert result["closed"] == 0

    def test_mixed_positions_partial_close(self, temp_db_url):
        now = datetime.now(timezone.utc)
        past = (now - timedelta(hours=1)).isoformat()
        future = (now + timedelta(hours=8)).isoformat()
        self._open_pos_with_funding_at(temp_db_url, past)
        self._open_pos_with_funding_at(temp_db_url, future)
        result = advance_paper_positions(temp_db_url)
        assert result["closed"] == 1
        assert result["still_open"] == 1


# ---------------------------------------------------------------------------
# 4. open_from_opportunity_snapshots
# ---------------------------------------------------------------------------


class TestOpenFromOpportunitySnapshots:
    def test_opens_for_eligible_combos(self, temp_db_url):
        _seed_opportunity(temp_db_url, tier="A", sym="WIFUSDT", le="bybit", se="bitunix")
        _seed_opportunity(temp_db_url, tier="B", sym="DOTUSDT", le="bybit", se="bitunix")
        result = open_from_opportunity_snapshots(temp_db_url)
        assert result["opened"] == 2

    def test_tier_c_skipped(self, temp_db_url):
        _seed_opportunity(temp_db_url, tier="C", sym="0GUSDT", le="bybit", se="bitunix")
        result = open_from_opportunity_snapshots(temp_db_url)
        assert result["opened"] == 0
        assert result["skipped_tier"] == 1

    def test_infeasible_skipped(self, temp_db_url):
        _seed_opportunity(temp_db_url, tier="A", feasible=False, sym="WIFUSDT", le="bybit", se="bitunix")
        result = open_from_opportunity_snapshots(temp_db_url)
        assert result["opened"] == 0
        assert result["skipped_infeasible"] == 1

    def test_symbol_filter(self, temp_db_url):
        _seed_opportunity(temp_db_url, tier="A", sym="WIFUSDT", le="bybit", se="bitunix")
        _seed_opportunity(temp_db_url, tier="A", sym="DOTUSDT", le="bybit", se="bitunix")
        result = open_from_opportunity_snapshots(temp_db_url, symbols=["WIFUSDT"])
        assert result["opened"] == 1
        pos = fetch_paper_positions(temp_db_url)
        assert all(p["canonical_symbol"] == "WIFUSDT" for p in pos)

    def test_pair_filter(self, temp_db_url):
        _seed_opportunity(temp_db_url, tier="A", sym="WIFUSDT", le="bybit", se="bitunix")
        _seed_opportunity(temp_db_url, tier="A", sym="WIFUSDT", le="binance", se="bitunix")
        result = open_from_opportunity_snapshots(
            temp_db_url, pairs=[("bybit", "bitunix")]
        )
        assert result["opened"] == 1

    def test_run_id_consistent(self, temp_db_url):
        _seed_opportunity(temp_db_url, tier="A", sym="WIFUSDT", le="bybit", se="bitunix")
        _seed_opportunity(temp_db_url, tier="B", sym="DOTUSDT", le="bybit", se="bitunix")
        run_id = "run-consistent-xyz"
        open_from_opportunity_snapshots(temp_db_url, run_id=run_id)
        positions = fetch_paper_positions(temp_db_url)
        assert all(p["run_id"] == run_id for p in positions)

    def test_empty_snapshots_opens_zero(self, temp_db_url):
        result = open_from_opportunity_snapshots(temp_db_url)
        assert result["opened"] == 0


# ---------------------------------------------------------------------------
# 5. paper_position_report
# ---------------------------------------------------------------------------


class TestPaperPositionReport:
    def _seed_closed(self, db_url, net_pnl: float = 40.0, sym="WIFUSDT", tier="A", edge=50.0, cost=10.0):
        opp = _opp(sym=sym, tier=tier, edge=edge, cost=cost)
        pos = open_paper_position(db_url, opp)
        close_paper_position(db_url, pos)

    def test_empty_db_stable(self, temp_db_url):
        report = paper_position_report(temp_db_url)
        assert report["total"] == 0
        assert report["by_combo"] == []

    def test_totals_correct(self, temp_db_url):
        for _ in range(3):
            self._seed_closed(temp_db_url)
        report = paper_position_report(temp_db_url)
        assert report["total"] == 3
        assert report["closed_count"] == 3
        assert report["open_count"] == 0

    def test_win_rate_all_positive(self, temp_db_url):
        # edge=50, cost=10 → net=40 > 0
        for _ in range(4):
            self._seed_closed(temp_db_url, net_pnl=40.0)
        report = paper_position_report(temp_db_url)
        assert report["win_rate"] == pytest.approx(1.0)

    def test_win_rate_mixed(self, temp_db_url):
        # 2 positive (edge=50, cost=10) + 2 negative (edge=5, cost=20)
        for _ in range(2):
            self._seed_closed(temp_db_url, net_pnl=40.0, edge=50.0, cost=10.0)
        for _ in range(2):
            self._seed_closed(temp_db_url, net_pnl=-15.0, edge=5.0, cost=20.0)
        report = paper_position_report(temp_db_url)
        assert report["win_rate"] == pytest.approx(0.5)

    def test_by_combo_present(self, temp_db_url):
        _seed_opportunity(temp_db_url, tier="A", sym="WIFUSDT", le="bybit", se="bitunix")
        _seed_opportunity(temp_db_url, tier="B", sym="DOTUSDT", le="binance", se="bitunix")
        open_from_opportunity_snapshots(temp_db_url)
        report = paper_position_report(temp_db_url)
        combos = {(c["canonical_symbol"], c["long_exchange"]) for c in report["by_combo"]}
        assert ("WIFUSDT", "bybit") in combos
        assert ("DOTUSDT", "binance") in combos

    def test_filter_by_symbol(self, temp_db_url):
        self._seed_closed(temp_db_url, net_pnl=40.0, sym="WIFUSDT")
        self._seed_closed(temp_db_url, net_pnl=20.0, sym="DOTUSDT")
        report = paper_position_report(temp_db_url, symbol="WIFUSDT")
        assert all(c["canonical_symbol"] == "WIFUSDT" for c in report["by_combo"])


# ---------------------------------------------------------------------------
# 6. CLI commands
# ---------------------------------------------------------------------------


class TestPaperCLI:
    def _seed_snapshots(self, db_url):
        insert_opportunity_snapshots(db_url, [
            {
                "ts": "2026-04-23T12:00:00+00:00",
                "run_id": "run-seed",
                "canonical_symbol": "WIFUSDT",
                "long_exchange": "bybit",
                "short_exchange": "bitunix",
                "depth_feasible": True,
                "depth_adjusted_pnl_bps": 200.0,
                "total_entry_cost_bps": 10.0,
                "funding_edge_bps": 50.0,
                "quality_tier": "A",
                "notional": 5000.0,
                "raw_context_json": json.dumps({"funding_interval_hours": 8}),
            },
            {
                "ts": "2026-04-23T12:00:00+00:00",
                "run_id": "run-seed",
                "canonical_symbol": "DOTUSDT",
                "long_exchange": "bybit",
                "short_exchange": "bitunix",
                "depth_feasible": True,
                "depth_adjusted_pnl_bps": 50.0,
                "total_entry_cost_bps": 5.0,
                "funding_edge_bps": 15.0,
                "quality_tier": "B",
                "notional": 5000.0,
                "raw_context_json": json.dumps({"funding_interval_hours": 8}),
            },
        ])

    def test_paper_open_opens_positions(self, temp_db_url):
        self._seed_snapshots(temp_db_url)
        runner = CliRunner()
        result = runner.invoke(
            app,
            ["paper-open-from-shortlist", "--tiers", "A", "--tiers", "B",
             "--symbols", "WIFUSDT", "--symbols", "DOTUSDT",
             "--pairs", "bybit:bitunix", "--db-url", temp_db_url],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["opened"] == 2

    def test_paper_open_tier_filter(self, temp_db_url):
        self._seed_snapshots(temp_db_url)
        runner = CliRunner()
        result = runner.invoke(
            app,
            ["paper-open-from-shortlist", "--tiers", "A",
             "--pairs", "bybit:bitunix", "--db-url", temp_db_url],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["opened"] == 1  # only WIFUSDT Tier A

    def test_show_paper_positions_all(self, temp_db_url):
        self._seed_snapshots(temp_db_url)
        runner = CliRunner()
        runner.invoke(
            app,
            ["paper-open-from-shortlist", "--tiers", "A", "--tiers", "B",
             "--pairs", "bybit:bitunix", "--db-url", temp_db_url],
        )
        result = runner.invoke(app, ["show-paper-positions", "--db-url", temp_db_url])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["count"] == 2

    def test_show_paper_positions_filter_status(self, temp_db_url):
        self._seed_snapshots(temp_db_url)
        runner = CliRunner()
        runner.invoke(
            app,
            ["paper-open-from-shortlist", "--tiers", "A", "--tiers", "B",
             "--pairs", "bybit:bitunix", "--db-url", temp_db_url],
        )
        result = runner.invoke(
            app, ["show-paper-positions", "--status", "open", "--db-url", temp_db_url]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["count"] == 2
        for pos in data["positions"]:
            assert pos["status"] == "open"

    def test_show_paper_positions_filter_symbol(self, temp_db_url):
        self._seed_snapshots(temp_db_url)
        runner = CliRunner()
        runner.invoke(
            app,
            ["paper-open-from-shortlist", "--tiers", "A", "--tiers", "B",
             "--pairs", "bybit:bitunix", "--db-url", temp_db_url],
        )
        result = runner.invoke(
            app,
            ["show-paper-positions", "--symbol", "WIFUSDT", "--db-url", temp_db_url],
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["count"] == 1
        assert data["positions"][0]["canonical_symbol"] == "WIFUSDT"

    def test_paper_step_closes_past_positions(self, temp_db_url):
        self._seed_snapshots(temp_db_url)
        runner = CliRunner()
        runner.invoke(
            app,
            ["paper-open-from-shortlist", "--tiers", "A", "--tiers", "B",
             "--pairs", "bybit:bitunix", "--db-url", temp_db_url],
        )
        # Backdate expected_next_funding_at to force closure
        from funding_sim_lab.storage.repository import (
            fetch_paper_positions,
            update_paper_position,
        )
        positions = fetch_paper_positions(temp_db_url, status="open")
        from datetime import datetime, timedelta, timezone
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        for p in positions:
            update_paper_position(temp_db_url, p["id"], {"expected_next_funding_at": past})

        result = runner.invoke(app, ["paper-step", "--db-url", temp_db_url])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["closed"] == 2

    def test_paper_step_empty_db(self, temp_db_url):
        runner = CliRunner()
        result = runner.invoke(app, ["paper-step", "--db-url", temp_db_url])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["checked"] == 0

    def test_paper_report_empty_db(self, temp_db_url):
        runner = CliRunner()
        result = runner.invoke(app, ["paper-report", "--db-url", temp_db_url])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["total"] == 0
        assert data["by_combo"] == []

    def test_paper_report_after_close(self, temp_db_url):
        self._seed_snapshots(temp_db_url)
        runner = CliRunner()
        # Open
        runner.invoke(
            app,
            ["paper-open-from-shortlist", "--tiers", "A", "--tiers", "B",
             "--pairs", "bybit:bitunix", "--db-url", temp_db_url],
        )
        # Backdate + step
        from funding_sim_lab.storage.repository import (
            fetch_paper_positions,
            update_paper_position,
        )
        from datetime import datetime, timedelta, timezone
        positions = fetch_paper_positions(temp_db_url, status="open")
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        for p in positions:
            update_paper_position(temp_db_url, p["id"], {"expected_next_funding_at": past})
        runner.invoke(app, ["paper-step", "--db-url", temp_db_url])

        result = runner.invoke(app, ["paper-report", "--db-url", temp_db_url])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["closed_count"] == 2
        assert data["win_rate"] is not None
        # Both should be profitable (edge > cost)
        assert data["win_rate"] == pytest.approx(1.0)
