"""Tests for Phase A (Policy Layer), Phase B (Orchestrator), Phase C (Shadow Comparison).

All tests are fully offline — no network calls.

Coverage:
 1.  CandidateDecision.to_db_row() structure
 2.  RuleBasedPolicy: tier gating
 3.  RuleBasedPolicy: feasibility gating
 4.  RuleBasedPolicy: min-pnl gating
 5.  RuleBasedPolicy: dedup per combo
 6.  RuleBasedPolicy: top-k limit
 7.  RuleBasedPolicy: empty opportunities
 8.  ModelPolicy: falls back to rule policy when no model
 9.  ModelPolicy: annotates model_status
10.  policy.decide() output structure is stable
11.  insert_candidate_decision persists to DB
12.  fetch_candidate_decisions reads from DB (with filters)
13.  run_simulation_tick — empty DB runs without error
14.  run_simulation_tick — candidates generated and written
15.  run_simulation_tick — simulation_tick row written
16.  run_simulation_loop — N ticks
17.  shadow_comparison_report — empty DB
18.  shadow_comparison_report — with data
19.  candidate_overlap_report — empty DB
20.  candidate_overlap_report — with overlap
21.  decision_vs_paper_report — empty DB
22.  decision_vs_paper_report — realized linkage
23.  CLI: decide-candidates-once empty
24.  CLI: decide-candidates-once with data
25.  CLI: show-candidate-decisions
26.  CLI: run-simulation-tick
27.  CLI: run-simulation-loop --iterations 3
28.  CLI: show-simulation-ticks
29.  CLI: shadow-comparison-report
30.  CLI: candidate-overlap-report
31.  CLI: decision-vs-paper-report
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
from funding_sim_lab.orchestrator.runner import run_simulation_loop, run_simulation_tick
from funding_sim_lab.policy.base import CandidateDecision
from funding_sim_lab.policy.model_policy import ModelPolicy
from funding_sim_lab.policy.rule_policy import RuleBasedPolicy
from funding_sim_lab.reports.shadow_comparison import (
    candidate_overlap_report,
    decision_vs_paper_report,
    shadow_comparison_report,
)
from funding_sim_lab.storage.repository import (
    fetch_candidate_decisions,
    fetch_simulation_ticks,
    insert_candidate_decision,
    insert_opportunity_snapshots,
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
    le="bybit",
    se="bitunix",
    tier="A",
    feasible=True,
    pnl=200.0,
) -> dict:
    ts = datetime.now(timezone.utc).isoformat()
    return {
        "ts": ts,
        "run_id": str(uuid.uuid4()),
        "canonical_symbol": symbol,
        "long_exchange": le,
        "short_exchange": se,
        "funding_edge_bps": pnl + 10,
        "depth_feasible": feasible,
        "depth_adjusted_pnl_bps": pnl,
        "total_entry_cost_bps": 5.0,
        "notional": 5000.0,
        "quality_tier": tier,
        "raw_context_json": "{}",
        "historical_p99_label_net_pnl_2c": None,
        "long_levels_consumed": None,
        "short_levels_consumed": None,
        "long_depth_top5_notional": None,
        "short_depth_top5_notional": None,
        "infeasibility_reason": None,
    }


def _seed_opps(db_url, rows=None) -> None:
    if rows is None:
        rows = [
            _opp("WIFUSDT", "bybit", "bitunix", "A", True, 200.0),
            _opp("DOTUSDT", "bybit", "bitunix", "B", True, 50.0),
            _opp("0GUSDT", "binance", "bitunix", "A", True, 150.0),
        ]
    insert_opportunity_snapshots(db_url, rows)


# ---------------------------------------------------------------------------
# Policy unit tests
# ---------------------------------------------------------------------------


def test_candidate_decision_to_db_row_structure():
    dec = CandidateDecision(
        ts="2026-01-01T00:00:00+00:00",
        canonical_symbol="WIFUSDT",
        long_exchange="bybit",
        short_exchange="bitunix",
        score=200.0,
        quality_tier="A",
        recommended_holding_cycles=1,
        recommended_notional=5000.0,
        decision_reason_json='{"k":"v"}',
        policy_name="rule_based",
        policy_version="1.0.0",
    )
    row = dec.to_db_row()
    # Legacy columns present
    assert row["symbol"] == "WIFUSDT"
    assert row["long_venue"] == "bybit"
    assert row["short_venue"] == "bitunix"
    assert row["model_version"] == "rule_based@1.0.0"
    # New policy columns
    assert row["canonical_symbol"] == "WIFUSDT"
    assert row["policy_name"] == "rule_based"
    assert row["quality_tier"] == "A"
    assert row["recommended_notional"] == 5000.0


def test_rule_policy_tier_gating():
    policy = RuleBasedPolicy(allowed_tiers=("A",))
    opps = [
        _opp("WIFUSDT", tier="A", pnl=200.0),
        _opp("DOTUSDT", tier="B", pnl=100.0),
    ]
    decisions = policy.decide(opps)
    assert len(decisions) == 1
    assert decisions[0].canonical_symbol == "WIFUSDT"


def test_rule_policy_feasibility_gating():
    policy = RuleBasedPolicy(require_depth_feasible=True)
    opps = [
        _opp("WIFUSDT", feasible=True, pnl=200.0),
        _opp("DOTUSDT", feasible=False, pnl=300.0),
    ]
    decisions = policy.decide(opps)
    assert all(d.depth_feasible for d in decisions)
    assert len(decisions) == 1


def test_rule_policy_min_pnl_gating():
    policy = RuleBasedPolicy(min_depth_adjusted_pnl_bps=100.0)
    opps = [
        _opp("WIFUSDT", pnl=200.0),
        _opp("DOTUSDT", tier="B", pnl=50.0),
    ]
    decisions = policy.decide(opps)
    assert all(d.score >= 100.0 for d in decisions)


def test_rule_policy_combo_dedup():
    policy = RuleBasedPolicy()
    opps = [
        _opp("WIFUSDT", "bybit", "bitunix", "A", True, 200.0),
        _opp("WIFUSDT", "bybit", "bitunix", "A", True, 180.0),  # same combo
    ]
    decisions = policy.decide(opps)
    assert len(decisions) == 1
    assert decisions[0].score == 200.0  # highest PnL wins


def test_rule_policy_top_k_limit():
    policy = RuleBasedPolicy(top_k=2)
    opps = [
        _opp(f"SYM{i}USDT", pnl=float(100 + i)) for i in range(5)
    ]
    decisions = policy.decide(opps)
    assert len(decisions) == 2


def test_rule_policy_empty_opportunities():
    policy = RuleBasedPolicy()
    assert policy.decide([]) == []


def test_model_policy_fallback_when_no_model():
    policy = ModelPolicy()
    assert not policy.model_loaded
    opps = [_opp("WIFUSDT", pnl=200.0)]
    decisions = policy.decide(opps)
    assert len(decisions) == 1
    reason = json.loads(decisions[0].decision_reason_json)
    assert reason.get("model_status") == "fallback_to_rule_policy"


def test_model_policy_policy_name():
    policy = ModelPolicy()
    opps = [_opp("WIFUSDT", pnl=200.0)]
    decisions = policy.decide(opps)
    assert decisions[0].policy_name == "model_policy"


def test_rule_policy_output_structure_stable():
    policy = RuleBasedPolicy()
    opps = [_opp("WIFUSDT", pnl=200.0)]
    dec = policy.decide(opps)[0]
    assert dec.ts
    assert dec.canonical_symbol == "WIFUSDT"
    assert dec.long_exchange == "bybit"
    assert dec.short_exchange == "bitunix"
    assert isinstance(dec.score, float)
    assert dec.quality_tier in ("A", "B", "C", "none")
    assert isinstance(dec.recommended_holding_cycles, int)
    assert isinstance(dec.recommended_notional, float)
    assert dec.policy_name
    assert dec.policy_version


# ---------------------------------------------------------------------------
# Repository tests (candidate_decisions + simulation_ticks)
# ---------------------------------------------------------------------------


def test_insert_and_fetch_candidate_decision(temp_db_url):
    policy = RuleBasedPolicy()
    dec = policy.decide([_opp("WIFUSDT", pnl=200.0)])[0]
    row = dec.to_db_row()
    did = insert_candidate_decision(temp_db_url, row)
    assert did > 0

    rows = fetch_candidate_decisions(temp_db_url)
    assert len(rows) == 1
    assert rows[0]["canonical_symbol"] == "WIFUSDT"
    assert rows[0]["policy_name"] == "rule_based"


def test_fetch_candidate_decisions_symbol_filter(temp_db_url):
    policy = RuleBasedPolicy()
    for sym in ["WIFUSDT", "DOTUSDT"]:
        dec = policy.decide([_opp(sym, pnl=200.0)])[0]
        insert_candidate_decision(temp_db_url, dec.to_db_row())

    rows = fetch_candidate_decisions(temp_db_url, symbol="WIFUSDT")
    assert all(r["canonical_symbol"] == "WIFUSDT" for r in rows)


# ---------------------------------------------------------------------------
# Orchestrator tests
# ---------------------------------------------------------------------------


def test_simulation_tick_empty_db(temp_db_url):
    result = run_simulation_tick(temp_db_url)
    assert result["opportunities_found"] == 0
    assert result["candidates_generated"] == 0
    assert "tick_id" in result


def test_simulation_tick_generates_candidates(temp_db_url):
    _seed_opps(temp_db_url)
    result = run_simulation_tick(temp_db_url)
    assert result["opportunities_found"] == 3
    assert result["candidates_generated"] == 3
    assert len(result["candidate_decision_ids"]) == 3


def test_simulation_tick_writes_tick_record(temp_db_url):
    _seed_opps(temp_db_url)
    run_simulation_tick(temp_db_url)
    ticks = fetch_simulation_ticks(temp_db_url)
    assert len(ticks) == 1
    assert ticks[0]["candidates_generated"] == 3


def test_simulation_loop_n_ticks(temp_db_url):
    _seed_opps(temp_db_url)
    result = run_simulation_loop(temp_db_url, iterations=3)
    assert result["iterations"] == 3
    assert len(result["ticks"]) == 3
    assert result["total_candidates_generated"] == 9  # 3 opps × 3 ticks
    ticks = fetch_simulation_ticks(temp_db_url)
    assert len(ticks) == 3


# ---------------------------------------------------------------------------
# Shadow comparison report tests
# ---------------------------------------------------------------------------


def test_shadow_comparison_empty_db(temp_db_url):
    report = shadow_comparison_report(temp_db_url)
    assert report["baseline_pipeline"]["total_candidates"] == 0
    assert report["sim_lab_policy"]["total_candidates"] == 0
    assert report["paper_pnl_summary"]["count"] == 0


def test_shadow_comparison_with_data(temp_db_url):
    _seed_opps(temp_db_url)
    run_simulation_tick(temp_db_url)

    report = shadow_comparison_report(temp_db_url)
    # Policy layer has candidates
    assert report["sim_lab_policy"]["total_candidates"] == 3
    assert report["sim_lab_policy"]["tier_a_count"] == 2


def test_candidate_overlap_empty_db(temp_db_url):
    report = candidate_overlap_report(temp_db_url)
    assert report["total_signal_combos"] == 0
    assert report["total_candidate_combos"] == 0
    assert report["overlap_count"] == 0


def test_candidate_overlap_with_data(temp_db_url):
    """After decide, the sim-lab policy combos appear in the overlap report."""
    _seed_opps(temp_db_url)
    run_simulation_tick(temp_db_url)

    report = candidate_overlap_report(temp_db_url)
    # No signal_events seeded → all combos are sim_lab_policy_only
    assert report["total_signal_combos"] == 0
    assert report["total_candidate_combos"] == 3
    assert report["overlap_count"] == 0
    assert len(report["sim_lab_policy_only"]) == 3


def test_decision_vs_paper_empty_db(temp_db_url):
    report = decision_vs_paper_report(temp_db_url)
    assert report["total_unique_decision_combos"] == 0
    assert report["realized_in_paper"] == 0


def test_decision_vs_paper_unrealized(temp_db_url):
    """Decisions with no matching paper position appear in unrealized."""
    _seed_opps(temp_db_url)
    run_simulation_tick(temp_db_url)

    report = decision_vs_paper_report(temp_db_url)
    assert report["unrealized_decisions"] == 3
    assert report["realized_in_paper"] == 0
    assert report["realization_rate"] == 0.0


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------

runner = CliRunner()


def test_cli_decide_candidates_empty(temp_db_url):
    result = runner.invoke(app, ["decide-candidates-once", "--db-url", temp_db_url])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["candidates_generated"] == 0


def test_cli_decide_candidates_with_data(temp_db_url):
    _seed_opps(temp_db_url)
    result = runner.invoke(app, ["decide-candidates-once", "--db-url", temp_db_url])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["candidates_generated"] == 3
    assert data["policy_name"] == "rule_based"


def test_cli_show_candidate_decisions(temp_db_url):
    _seed_opps(temp_db_url)
    runner.invoke(app, ["decide-candidates-once", "--db-url", temp_db_url])
    result = runner.invoke(app, ["show-candidate-decisions", "--db-url", temp_db_url])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert len(data) == 3


def test_cli_run_simulation_tick(temp_db_url):
    _seed_opps(temp_db_url)
    result = runner.invoke(app, ["run-simulation-tick", "--db-url", temp_db_url])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["candidates_generated"] == 3
    assert "tick_id" in data


def test_cli_run_simulation_loop(temp_db_url):
    _seed_opps(temp_db_url)
    result = runner.invoke(
        app, ["run-simulation-loop", "--db-url", temp_db_url, "--iterations", "3"]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["iterations"] == 3
    assert data["total_candidates_generated"] == 9


def test_cli_show_simulation_ticks(temp_db_url):
    _seed_opps(temp_db_url)
    runner.invoke(app, ["run-simulation-tick", "--db-url", temp_db_url])
    result = runner.invoke(app, ["show-simulation-ticks", "--db-url", temp_db_url])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert len(data) == 1
    assert data[0]["candidates_generated"] == 3


def test_cli_shadow_comparison_report(temp_db_url):
    _seed_opps(temp_db_url)
    runner.invoke(app, ["run-simulation-tick", "--db-url", temp_db_url])
    result = runner.invoke(app, ["shadow-comparison-report", "--db-url", temp_db_url])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "baseline_pipeline" in data
    assert "sim_lab_policy" in data
    assert data["sim_lab_policy"]["total_candidates"] == 3


def test_cli_candidate_overlap_report(temp_db_url):
    _seed_opps(temp_db_url)
    runner.invoke(app, ["run-simulation-tick", "--db-url", temp_db_url])
    result = runner.invoke(app, ["candidate-overlap-report", "--db-url", temp_db_url])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "overlap_count" in data
    assert "in_both" in data


def test_cli_decision_vs_paper_report(temp_db_url):
    _seed_opps(temp_db_url)
    runner.invoke(app, ["run-simulation-tick", "--db-url", temp_db_url])
    result = runner.invoke(app, ["decision-vs-paper-report", "--db-url", temp_db_url])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "realization_rate" in data
    assert "policy_performance" in data


# ---------------------------------------------------------------------------
# Phase 7a — opportunity_score-aware ranking
# ---------------------------------------------------------------------------


def _opp_with_scores(symbol, opp_score=None, pnl=200.0, tier="A"):
    row = _opp(symbol=symbol, tier=tier, feasible=True, pnl=pnl)
    if opp_score is not None:
        row["opportunity_score"] = opp_score
    row["pool_score"] = 75.0
    row["pool_pass"] = True
    row["opportunity_pass"] = True
    return row


def test_rule_policy_sorts_by_opportunity_score_when_present():
    """Phase 7a: when opportunity_score is available, ranking uses it first."""
    policy = RuleBasedPolicy()
    opps = [
        # Higher pnl but lower opportunity_score
        _opp_with_scores("HIGHPNL", opp_score=40.0, pnl=300.0),
        # Lower pnl but higher opportunity_score
        _opp_with_scores("HIGHOPP", opp_score=95.0, pnl=80.0),
    ]
    decisions = policy.decide(opps)
    assert decisions[0].canonical_symbol == "HIGHOPP"
    assert decisions[1].canonical_symbol == "HIGHPNL"
    # Headline score should equal opportunity_score when present.
    assert decisions[0].score == 95.0


def test_rule_policy_falls_back_to_pnl_without_opportunity_score():
    """Phase 7a: legacy rows without opportunity_score still sort by pnl."""
    policy = RuleBasedPolicy()
    opps = [
        _opp("LOW", pnl=80.0),
        _opp("HIGH", pnl=300.0),
    ]
    decisions = policy.decide(opps)
    assert decisions[0].canonical_symbol == "HIGH"
    assert decisions[0].score == 300.0


def test_rule_policy_decision_reason_includes_phase7a_fields():
    policy = RuleBasedPolicy()
    opp = _opp_with_scores("BTCUSDT", opp_score=88.0, pnl=120.0)
    opp["pool_filter_reasons"] = []
    opp["opportunity_filter_reasons"] = []
    opp["missing_flags"] = {"volume_24h_long_missing": False}
    dec = policy.decide([opp])[0]
    reason = json.loads(dec.decision_reason_json)
    assert reason["pool_score"] == 75.0
    assert reason["opportunity_score"] == 88.0
    assert reason["pool_pass"] is True
    assert reason["opportunity_pass"] is True
    assert "missing_flags" in reason


def test_model_policy_metadata_phase7a():
    policy = ModelPolicy()
    opps = [_opp_with_scores("BTCUSDT", opp_score=88.0, pnl=120.0)]
    dec = policy.decide(opps)[0]
    reason = json.loads(dec.decision_reason_json)
    assert reason["model_loaded"] is False
    assert reason["fallback_to_rule_policy"] is True
    assert reason["pool_score_available"] is True
    assert reason["opportunity_score_available"] is True


def test_opportunity_snapshots_round_trip_with_phase7a_columns(temp_db_url):
    """Writing opp rows with new score columns must not break legacy fields."""
    from funding_sim_lab.storage.repository import (
        fetch_opportunity_snapshots,
        insert_opportunity_snapshots,
    )

    row = _opp("BTCUSDT", pnl=120.0, tier="A")
    row.update({
        "pool_score": 70.5,
        "opportunity_score": 88.0,
        "pool_pass": True,
        "opportunity_pass": True,
        "pool_filter_reasons_json": "[]",
        "opportunity_filter_reasons_json": "[]",
        "pool_score_components_json": "{}",
        "opportunity_score_components_json": "{}",
        "missing_flags_json": "{}",
    })
    insert_opportunity_snapshots(temp_db_url, [row])
    fetched = fetch_opportunity_snapshots(temp_db_url)
    assert fetched
    f = fetched[0]
    # Legacy fields preserved.
    assert f["canonical_symbol"] == "BTCUSDT"
    assert f["depth_adjusted_pnl_bps"] == 120.0
    assert f["quality_tier"] == "A"
    # New fields surfaced.
    assert f["pool_score"] == 70.5
    assert f["opportunity_score"] == 88.0
    assert f["pool_pass"] is True
    assert f["opportunity_pass"] is True
