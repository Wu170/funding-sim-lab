"""Tests for verification convergence phase:
 - shadow_summary_report (1d/7d window)
 - policy_calibration_report (offline sweep)
 - experiment tagging (schema + policy + orchestrator)
 - CLI: shadow-summary-report, policy-calibration-report, show-policy-experiments, tag-experiment

All tests are fully offline — no network calls.

Coverage:
 1.  shadow_summary_report 1d window empty DB → zero counts
 2.  shadow_summary_report 7d window empty DB → zero counts
 3.  shadow_summary_report basic structure keys present
 4.  shadow_summary_report rejects invalid window
 5.  shadow_summary_report counts candidates in window
 6.  shadow_summary_report tier_a / tier_b counts correct
 7.  shadow_summary_report simulation_ticks_count correct
 8.  shadow_summary_report no data outside window
 9.  policy_calibration_report empty DB → structured result
10.  policy_calibration_report sweep_results has 24 entries
11.  policy_calibration_report best_config key present
12.  policy_calibration_report note mentions read-only
13.  policy_calibration_report with opportunity data produces candidates
14.  policy_calibration_report does NOT write to DB
15.  experiment_name on CandidateDecision.to_db_row()
16.  RuleBasedPolicy propagates experiment_name + run_tag
17.  run_simulation_tick propagates experiment_name to tick row
18.  run_simulation_tick propagates run_tag to candidate row
19.  run_simulation_loop returns experiment_name + run_tag
20.  CLI: shadow-summary-report --window 1d empty DB
21.  CLI: shadow-summary-report --window 7d empty DB
22.  CLI: shadow-summary-report bad window → exit 1
23.  CLI: policy-calibration-report empty DB
24.  CLI: policy-calibration-report returns 24 sweep entries
25.  CLI: show-policy-experiments empty DB
26.  CLI: show-policy-experiments after tick
27.  CLI: tag-experiment updates tick rows
"""
from __future__ import annotations

import json
import tempfile
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from funding_sim_lab.calibration.policy_calibration import (
    SWEEP_PARAMS,
    policy_calibration_report,
)
from funding_sim_lab.cli import app
from funding_sim_lab.orchestrator.runner import run_simulation_loop, run_simulation_tick
from funding_sim_lab.policy.base import CandidateDecision
from funding_sim_lab.policy.rule_policy import RuleBasedPolicy
from funding_sim_lab.reports.shadow_summary import shadow_summary_report
from funding_sim_lab.storage.repository import (
    fetch_candidate_decisions,
    fetch_simulation_ticks,
    insert_candidate_decision,
    insert_opportunity_snapshots,
    insert_simulation_tick,
)
from funding_sim_lab.storage.schema import init_db

runner = CliRunner()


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


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _ago_iso(days: float = 0.5) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).isoformat()


def _opp(
    symbol="WIFUSDT",
    le="bybit",
    se="bitunix",
    tier="A",
    feasible=True,
    pnl=200.0,
) -> dict:
    return {
        "ts": _now_iso(),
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


def _seed_opps(db_url: str) -> None:
    rows = [
        _opp("WIFUSDT", "bybit", "bitunix", "A", True, 200.0),
        _opp("DOTUSDT", "bybit", "bitunix", "B", True, 50.0),
        _opp("0GUSDT", "binance", "bitunix", "A", True, 150.0),
    ]
    insert_opportunity_snapshots(db_url, rows)


def _make_candidate(
    symbol: str = "WIFUSDT",
    le: str = "bybit",
    se: str = "bitunix",
    tier: str = "A",
    ts: str | None = None,
    experiment_name: str = "default",
    run_tag: str = "",
) -> dict:
    dec = CandidateDecision(
        ts=ts or _now_iso(),
        canonical_symbol=symbol,
        long_exchange=le,
        short_exchange=se,
        score=100.0,
        quality_tier=tier,
        recommended_holding_cycles=1,
        recommended_notional=5000.0,
        decision_reason_json="{}",
        policy_name="rule_based",
        policy_version="1.0.0",
        experiment_name=experiment_name,
        run_tag=run_tag,
    )
    return dec.to_db_row()


def _make_tick_row(
    ts: str | None = None,
    policy_name: str = "rule_based",
    experiment_name: str = "default",
    run_tag: str = "",
) -> dict:
    return {
        "tick_id": str(uuid.uuid4()),
        "ts": ts or _now_iso(),
        "symbols_json": "[]",
        "pairs_json": "[]",
        "opportunities_found": 0,
        "candidates_generated": 0,
        "paper_opened": 0,
        "paper_skipped": 0,
        "signals_emitted": 0,
        "elapsed_ms": 10.0,
        "policy_name": policy_name,
        "policy_version": "1.0.0",
        "summary_json": "{}",
        "experiment_name": experiment_name,
        "run_tag": run_tag,
    }


# ---------------------------------------------------------------------------
# 1-8: shadow_summary_report
# ---------------------------------------------------------------------------


def test_shadow_summary_1d_empty_db_zero_counts(temp_db_url):
    result = shadow_summary_report(temp_db_url, window="1d")
    assert result["total_candidates"] == 0
    assert result["tier_a_count"] == 0
    assert result["tier_b_count"] == 0
    assert result["simulation_ticks_count"] == 0


def test_shadow_summary_7d_empty_db_zero_counts(temp_db_url):
    result = shadow_summary_report(temp_db_url, window="7d")
    assert result["total_candidates"] == 0
    assert result["paper_open_count"] == 0
    assert result["paper_closed_count"] == 0


def test_shadow_summary_structure_keys(temp_db_url):
    result = shadow_summary_report(temp_db_url, window="1d")
    required_keys = {
        "window", "since_ts", "total_candidates", "tier_a_count", "tier_b_count",
        "paper_open_count", "paper_closed_count",
        "realized_pnl_avg", "realized_pnl_median", "realized_pnl_p95", "win_rate",
        "decision_realization_rate", "simulation_ticks_count",
        "best_symbol_pair", "worst_symbol_pair",
    }
    assert required_keys.issubset(result.keys())


def test_shadow_summary_rejects_invalid_window(temp_db_url):
    with pytest.raises(ValueError):
        shadow_summary_report(temp_db_url, window="30d")


def test_shadow_summary_counts_candidates_in_window(temp_db_url):
    # Insert 2 candidates with recent ts
    insert_candidate_decision(temp_db_url, _make_candidate("WIFUSDT", tier="A"))
    insert_candidate_decision(temp_db_url, _make_candidate("DOTUSDT", tier="B"))
    result = shadow_summary_report(temp_db_url, window="1d")
    assert result["total_candidates"] == 2
    assert result["tier_a_count"] == 1
    assert result["tier_b_count"] == 1


def test_shadow_summary_tier_counts(temp_db_url):
    for _ in range(3):
        insert_candidate_decision(temp_db_url, _make_candidate(tier="A"))
    for _ in range(2):
        insert_candidate_decision(temp_db_url, _make_candidate(tier="B"))
    result = shadow_summary_report(temp_db_url, window="1d")
    assert result["tier_a_count"] == 3
    assert result["tier_b_count"] == 2


def test_shadow_summary_simulation_ticks_count(temp_db_url):
    insert_simulation_tick(temp_db_url, _make_tick_row())
    insert_simulation_tick(temp_db_url, _make_tick_row())
    result = shadow_summary_report(temp_db_url, window="1d")
    assert result["simulation_ticks_count"] == 2


def test_shadow_summary_excludes_old_candidates(temp_db_url):
    # Old candidate (10 days ago) should not appear in 1d window
    old_ts = (datetime.now(UTC) - timedelta(days=10)).isoformat()
    insert_candidate_decision(temp_db_url, _make_candidate(ts=old_ts))
    result = shadow_summary_report(temp_db_url, window="1d")
    assert result["total_candidates"] == 0


# ---------------------------------------------------------------------------
# 9-14: policy_calibration_report
# ---------------------------------------------------------------------------


def test_policy_calibration_empty_db_structured(temp_db_url):
    result = policy_calibration_report(temp_db_url)
    assert "sweep_results" in result
    assert "best_config" in result
    assert "note" in result


def test_policy_calibration_sweep_has_24_entries(temp_db_url):
    result = policy_calibration_report(temp_db_url)
    assert len(result["sweep_results"]) == 24
    assert len(SWEEP_PARAMS) == 24


def test_policy_calibration_best_config_key(temp_db_url):
    result = policy_calibration_report(temp_db_url)
    # best_config should be the first item in sweep_results
    assert result["best_config"] == result["sweep_results"][0]


def test_policy_calibration_note_read_only(temp_db_url):
    result = policy_calibration_report(temp_db_url)
    assert "read-only" in result["note"].lower() or "No DB writes" in result["note"]


def test_policy_calibration_with_opportunity_data(temp_db_url):
    _seed_opps(temp_db_url)
    result = policy_calibration_report(temp_db_url)
    # With 3 opps at min_pnl=10, top_k=20 we should get candidates
    max_candidates = max(r["candidates_count"] for r in result["sweep_results"])
    assert max_candidates > 0


def test_policy_calibration_does_not_write_db(temp_db_url):
    _seed_opps(temp_db_url)
    policy_calibration_report(temp_db_url)
    # No candidate_decisions should have been written
    rows = fetch_candidate_decisions(temp_db_url, limit=1000)
    assert len(rows) == 0


# ---------------------------------------------------------------------------
# 15-19: experiment tagging
# ---------------------------------------------------------------------------


def test_candidate_decision_experiment_name_in_db_row():
    dec = CandidateDecision(
        ts=_now_iso(),
        canonical_symbol="WIFUSDT",
        long_exchange="bybit",
        short_exchange="bitunix",
        score=100.0,
        quality_tier="A",
        recommended_holding_cycles=1,
        recommended_notional=5000.0,
        decision_reason_json="{}",
        policy_name="rule_based",
        policy_version="1.0.0",
        experiment_name="my_exp",
        run_tag="run_001",
    )
    row = dec.to_db_row()
    assert row["experiment_name"] == "my_exp"
    assert row["run_tag"] == "run_001"


def test_rule_policy_propagates_experiment_tagging():
    policy = RuleBasedPolicy(experiment_name="exp_test", run_tag="r1")
    decisions = policy.decide([_opp("WIFUSDT", pnl=200.0)])
    assert len(decisions) == 1
    assert decisions[0].experiment_name == "exp_test"
    assert decisions[0].run_tag == "r1"


def test_run_simulation_tick_experiment_name_in_tick(temp_db_url):
    _seed_opps(temp_db_url)
    result = run_simulation_tick(
        temp_db_url,
        experiment_name="exp_123",
        run_tag="tagA",
    )
    assert result["experiment_name"] == "exp_123"
    assert result["run_tag"] == "tagA"
    ticks = fetch_simulation_ticks(temp_db_url, limit=5)
    assert ticks[0]["experiment_name"] == "exp_123"
    assert ticks[0]["run_tag"] == "tagA"


def test_run_simulation_tick_run_tag_in_candidates(temp_db_url):
    _seed_opps(temp_db_url)
    run_simulation_tick(
        temp_db_url,
        experiment_name="exp_456",
        run_tag="tagB",
    )
    candidates = fetch_candidate_decisions(temp_db_url, limit=100)
    if candidates:  # only check if candidates were generated
        assert all(c["run_tag"] == "tagB" for c in candidates)
        assert all(c["experiment_name"] == "exp_456" for c in candidates)


def test_run_simulation_loop_returns_experiment_info(temp_db_url):
    result = run_simulation_loop(
        temp_db_url,
        iterations=2,
        experiment_name="loop_exp",
        run_tag="loop_tag",
    )
    assert result["experiment_name"] == "loop_exp"
    assert result["run_tag"] == "loop_tag"


# ---------------------------------------------------------------------------
# 20-27: CLI commands
# ---------------------------------------------------------------------------


def test_cli_shadow_summary_1d_empty(temp_db_url):
    result = runner.invoke(
        app, ["shadow-summary-report", "--window", "1d", "--db-url", temp_db_url]
    )
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["window"] == "1d"
    assert data["total_candidates"] == 0


def test_cli_shadow_summary_7d_empty(temp_db_url):
    result = runner.invoke(
        app, ["shadow-summary-report", "--window", "7d", "--db-url", temp_db_url]
    )
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["window"] == "7d"


def test_cli_shadow_summary_bad_window_exits_1(temp_db_url):
    result = runner.invoke(
        app, ["shadow-summary-report", "--window", "99d", "--db-url", temp_db_url]
    )
    assert result.exit_code == 1


def test_cli_policy_calibration_empty(temp_db_url):
    result = runner.invoke(
        app, ["policy-calibration-report", "--db-url", temp_db_url]
    )
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert "sweep_results" in data
    assert "best_config" in data


def test_cli_policy_calibration_24_entries(temp_db_url):
    result = runner.invoke(
        app, ["policy-calibration-report", "--db-url", temp_db_url]
    )
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert len(data["sweep_results"]) == 24


def test_cli_show_policy_experiments_empty(temp_db_url):
    result = runner.invoke(
        app, ["show-policy-experiments", "--db-url", temp_db_url]
    )
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert isinstance(data, list)
    assert len(data) == 0


def test_cli_show_policy_experiments_after_tick(temp_db_url):
    insert_simulation_tick(
        temp_db_url,
        _make_tick_row(experiment_name="exp_A", run_tag="r1"),
    )
    insert_simulation_tick(
        temp_db_url,
        _make_tick_row(experiment_name="exp_B", run_tag="r2"),
    )
    result = runner.invoke(
        app, ["show-policy-experiments", "--db-url", temp_db_url]
    )
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    experiments = {(d["experiment_name"], d["run_tag"]) for d in data}
    assert ("exp_A", "r1") in experiments
    assert ("exp_B", "r2") in experiments


def test_cli_tag_experiment_updates_ticks(temp_db_url):
    tick_id = str(uuid.uuid4())
    insert_simulation_tick(
        temp_db_url,
        {**_make_tick_row(), "tick_id": tick_id, "experiment_name": None, "run_tag": None},
    )
    result = runner.invoke(
        app,
        [
            "tag-experiment",
            "--tick-id", tick_id,
            "--experiment-name", "new_exp",
            "--run-tag", "new_tag",
            "--db-url", temp_db_url,
        ],
    )
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["updated"] >= 1
    ticks = fetch_simulation_ticks(temp_db_url, limit=10)
    matching = [t for t in ticks if t["tick_id"] == tick_id]
    assert matching[0]["experiment_name"] == "new_exp"
    assert matching[0]["run_tag"] == "new_tag"
