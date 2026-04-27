"""Tests for Phase 7g — observation_report."""
from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.monitor.observation_report import generate_observation_report
from funding_sim_lab.monitor.shortlist import generate_signal_events_from_snapshots
from funding_sim_lab.storage.repository import (
    fetch_paper_positions,
    insert_opportunity_snapshots,
)
from funding_sim_lab.storage.schema import init_db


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
    ts: str,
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
    pool_filter_reasons: list | None = None,
    opp_filter_reasons: list | None = None,
    missing_flags: dict | None = None,
) -> dict:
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
        "pool_filter_reasons_json": json.dumps(pool_filter_reasons or []),
        "opportunity_filter_reasons_json": json.dumps(opp_filter_reasons or []),
        "pool_score_components_json": "{}",
        "opportunity_score_components_json": "{}",
        "missing_flags_json": json.dumps(missing_flags or {}),
        "raw_context_json": "{}",
    }


# ---------------------------------------------------------------------------


def test_empty_db_returns_empty_summary(temp_db_url):
    report = generate_observation_report(temp_db_url)
    assert report["run_summary"] == []
    assert report["latest_run_detail"]["total_candidates"] == 0
    assert report["signal_summary"]["total_signal_events"] == 0
    # Should not crash and should still produce calibration_hints structure.
    assert "conclusion_cn" in report["calibration_hints"]
    assert "warnings_cn" in report["calibration_hints"]
    assert "next_actions_cn" in report["calibration_hints"]


def test_multi_run_aggregation(temp_db_url):
    rid_a, rid_b = "run-a", "run-b"
    rows = [
        _snap(run_id=rid_a, ts="2026-04-25T00:00:00+00:00", symbol="BTCUSDT", tier="A"),
        _snap(run_id=rid_a, ts="2026-04-25T00:00:01+00:00", symbol="ETHUSDT", tier="B",
              opp_pass=False, pool_pass=True, opp_score=40.0),
        _snap(run_id=rid_b, ts="2026-04-26T00:00:00+00:00", symbol="SOLUSDT", tier="A"),
    ]
    insert_opportunity_snapshots(temp_db_url, rows)

    report = generate_observation_report(temp_db_url, latest_runs=20)
    assert len(report["run_summary"]) == 2
    # Newest run first (rid_b).
    assert report["run_summary"][0]["run_id"] == rid_b
    assert report["run_summary"][0]["count"] == 1
    assert report["run_summary"][1]["run_id"] == rid_a
    assert report["run_summary"][1]["count"] == 2
    assert report["run_summary"][1]["pool_pass_count"] == 2
    assert report["run_summary"][1]["opportunity_pass_count"] == 1


def test_latest_run_detail_pool_pass_opp_pass_missing_flags(temp_db_url):
    rid = "latest"
    rows = [
        _snap(
            run_id=rid,
            ts="2026-04-26T00:00:00+00:00",
            symbol="BTCUSDT",
            tier="A",
            pool_pass=True,
            opp_pass=True,
            missing_flags={"volume_24h_long_missing": True},
        ),
        _snap(
            run_id=rid,
            ts="2026-04-26T00:00:01+00:00",
            symbol="ETHUSDT",
            tier="B",
            pool_pass=True,
            opp_pass=False,
            opp_score=40.0,
            opp_filter_reasons=["depth_adjusted_pnl_lt_min"],
            missing_flags={"open_interest_short_missing": True, "volume_24h_long_missing": True},
        ),
        _snap(
            run_id=rid,
            ts="2026-04-26T00:00:02+00:00",
            symbol="SOLUSDT",
            tier="C",
            pool_pass=False,
            opp_pass=False,
            opp_score=10.0,
            pool_filter_reasons=["listing_age_lt_14d"],
        ),
    ]
    insert_opportunity_snapshots(temp_db_url, rows)
    report = generate_observation_report(temp_db_url)
    detail = report["latest_run_detail"]
    assert detail["run_id"] == rid
    assert detail["total_candidates"] == 3
    assert detail["pool_pass_count"] == 2
    assert detail["opportunity_pass_count"] == 1
    assert len(detail["opportunity_pass_candidates"]) == 1
    assert detail["opportunity_pass_candidates"][0]["canonical_symbol"] == "BTCUSDT"
    # missing_flag_counts aggregation
    assert detail["missing_flag_counts"]["volume_24h_long_missing"] == 2
    assert detail["missing_flag_counts"]["open_interest_short_missing"] == 1
    # rejected_reason_counts aggregation
    assert detail["rejected_reason_counts"]["listing_age_lt_14d"] == 1
    assert detail["rejected_reason_counts"]["depth_adjusted_pnl_lt_min"] == 1


def test_signal_events_appear_in_signal_summary(temp_db_url):
    rid = str(uuid.uuid4())
    insert_opportunity_snapshots(
        temp_db_url,
        [_snap(run_id=rid, ts="2026-04-26T00:00:00+00:00", tier="A", opp_pass=True)],
    )
    gen = generate_signal_events_from_snapshots(temp_db_url, latest_run=True)
    assert gen["inserted_count"] == 1

    report = generate_observation_report(temp_db_url)
    assert report["signal_summary"]["total_signal_events"] == 1
    assert report["signal_summary"]["signal_type_counts"].get("opportunity_pass") == 1
    assert report["signal_summary"]["delivery_status_counts"].get("skipped") == 1
    assert report["latest_run_detail"]["signal_event_count"] == 1
    # latest_signals echoes core fields.
    assert report["signal_summary"]["latest_signals"][0]["signal_type"] == "opportunity_pass"


def test_no_signal_events_does_not_crash(temp_db_url):
    rid = "no-signals"
    insert_opportunity_snapshots(
        temp_db_url,
        [_snap(run_id=rid, ts="2026-04-26T00:00:00+00:00", tier="C",
               pool_pass=False, opp_pass=False, opp_score=5.0)],
    )
    report = generate_observation_report(temp_db_url)
    assert report["signal_summary"]["total_signal_events"] == 0
    assert report["latest_run_detail"]["signal_event_count"] == 0
    assert report["calibration_hints"]["conclusion_cn"]


def test_calibration_hints_does_not_mutate_db(temp_db_url):
    """Calibration hints are advisory only — DB row counts must not change."""
    from funding_sim_lab.storage.repository import fetch_opportunity_snapshots

    rid = "advisory"
    insert_opportunity_snapshots(
        temp_db_url,
        [
            _snap(run_id=rid, ts="2026-04-26T00:00:00+00:00", symbol=f"S{i}",
                  tier="B", pool_pass=True, opp_pass=False, opp_score=40.0)
            for i in range(6)
        ],
    )
    before = len(fetch_opportunity_snapshots(temp_db_url, limit=1000))
    report = generate_observation_report(temp_db_url)
    after = len(fetch_opportunity_snapshots(temp_db_url, limit=1000))

    assert before == after == 6
    # And no paper positions created.
    assert fetch_paper_positions(temp_db_url) == []
    # Advisory text present.
    hints = report["calibration_hints"]["hints"]
    assert isinstance(hints, list)
    # With pool_pass=6 and opp_pass=0 we expect a "阈值过严" hint.
    assert any("阈值" in h or "opportunity" in h for h in hints)


def test_paper_positions_not_created(temp_db_url):
    rid = "no-paper"
    insert_opportunity_snapshots(
        temp_db_url,
        [_snap(run_id=rid, ts="2026-04-26T00:00:00+00:00", tier="A", opp_pass=True)],
    )
    generate_observation_report(temp_db_url)
    assert fetch_paper_positions(temp_db_url) == []


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


runner = CliRunner()


def test_cli_observation_report_writes_output_json(temp_db_url, tmp_path):
    rid = "cli-run"
    insert_opportunity_snapshots(
        temp_db_url,
        [_snap(run_id=rid, ts="2026-04-26T00:00:00+00:00", tier="A", opp_pass=True)],
    )
    out_path = tmp_path / "reports" / "observation_report.json"
    result = runner.invoke(
        app,
        [
            "observation-report",
            "--latest-runs",
            "5",
            "--db-url",
            temp_db_url,
            "--output-json",
            str(out_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert "run_summary" in data
    assert "latest_run_detail" in data
    assert "signal_summary" in data
    assert "calibration_hints" in data
    # stdout also contains JSON.
    parsed = json.loads(result.output)
    assert parsed["latest_run_detail"]["run_id"] == rid
