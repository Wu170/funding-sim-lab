"""Tests for Phase 11: opportunity_snapshots, monitor-shortlist, quality tiers.

Covers:
  1. classify_tier thresholds (A≥100, B≥25, C≥5, none<5 / infeasible)
  2. run_monitor_iteration: writes N_combos rows per iteration, correct fields
  3. source_run_id consistent across rows in one run
  4. quality_tier set correctly in DB rows
  5. monitor-shortlist CLI: runs iterations, writes rows, prints output
  6. time.sleep called (iterations-1) times
  7. show-opportunity-snapshots CLI: no filter, filter by symbol, by pair, only-feasible
  8. opportunity-report CLI: aggregates correctly
  9. Empty DB / all infeasible: stable CLI output
  10. Consecutive streak counting

All tests are offline — no network access.
"""
from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from funding_sim_lab.cli import app
from funding_sim_lab.ingestion.types import RawOrderbookSnapshot
from funding_sim_lab.monitor.shortlist import classify_tier, run_monitor_iteration
from funding_sim_lab.storage.repository import (
    fetch_opportunity_snapshots,
    insert_opportunity_snapshots,
    opportunity_report,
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


def _deep_snap(exchange: str, sym: str = "WIFUSDT", price: float = 2.50) -> RawOrderbookSnapshot:
    return RawOrderbookSnapshot(
        exchange=exchange,
        venue_symbol=sym,
        ts="2026-04-23T12:00:00+00:00",
        bids=[[price - 0.001, 999_999.0]],
        asks=[[price + 0.001, 999_999.0]],
        levels_requested=15,
        parse_status="ok",
        depth_source="l2_orderbook",
    )


def _make_connectors(exchanges: list[str], sym: str = "WIFUSDT") -> dict:
    """Return mock connectors dict with deep order books for each exchange."""
    conns: dict[str, MagicMock] = {}
    for ex in exchanges:
        m = MagicMock()
        m.fetch_orderbook_snapshot = MagicMock(return_value=[_deep_snap(ex, sym)])
        conns[ex] = m
    return conns


# ---------------------------------------------------------------------------
# 1. classify_tier
# ---------------------------------------------------------------------------


class TestClassifyTier:
    def test_tier_a_at_100(self):
        assert classify_tier(100.0) == "A"

    def test_tier_a_above_100(self):
        assert classify_tier(200.0) == "A"

    def test_tier_b_at_25(self):
        assert classify_tier(25.0) == "B"

    def test_tier_b_below_100(self):
        assert classify_tier(99.0) == "B"

    def test_tier_c_at_5(self):
        assert classify_tier(5.0) == "C"

    def test_tier_c_below_25(self):
        assert classify_tier(24.9) == "C"

    def test_none_below_5(self):
        assert classify_tier(4.9) == "none"

    def test_none_on_zero(self):
        assert classify_tier(0.0) == "none"

    def test_none_on_negative(self):
        assert classify_tier(-10.0) == "none"

    def test_none_on_null(self):
        assert classify_tier(None) == "none"


# ---------------------------------------------------------------------------
# 2. run_monitor_iteration: row count and field integrity
# ---------------------------------------------------------------------------


class TestRunMonitorIteration:
    def test_writes_one_row_per_combo(self, temp_db_url):
        symbols = ["WIFUSDT"]
        pairs = [("bybit", "bitunix"), ("binance", "bitunix")]
        conns = _make_connectors(["bybit", "bitunix", "binance"])

        run_id = str(uuid.uuid4())
        result = run_monitor_iteration(
            db_url=temp_db_url,
            symbols=symbols,
            pairs=pairs,
            notional=5000.0,
            levels=15,
            run_id=run_id,
            connectors=conns,
        )

        assert result["combos_evaluated"] == len(symbols) * len(pairs)
        rows = fetch_opportunity_snapshots(temp_db_url)
        assert len(rows) == len(symbols) * len(pairs)

    def test_run_id_consistent_across_rows(self, temp_db_url):
        symbols = ["WIFUSDT", "DOTUSDT"]
        pairs = [("bybit", "bitunix")]
        conns = {}
        for ex in ["bybit", "bitunix"]:
            for sym in symbols:
                m = MagicMock()
                m.fetch_orderbook_snapshot = MagicMock(return_value=[_deep_snap(ex, sym)])
                conns.setdefault(ex, m)

        run_id = "test-run-abc"
        run_monitor_iteration(
            db_url=temp_db_url,
            symbols=symbols,
            pairs=pairs,
            run_id=run_id,
            connectors=conns,
        )

        rows = fetch_opportunity_snapshots(temp_db_url)
        assert len(rows) == 2
        assert all(r["run_id"] == run_id for r in rows)

    def test_required_fields_present(self, temp_db_url):
        symbols = ["WIFUSDT"]
        pairs = [("bybit", "bitunix")]
        conns = _make_connectors(["bybit", "bitunix"])

        run_monitor_iteration(
            db_url=temp_db_url,
            symbols=symbols,
            pairs=pairs,
            notional=5000.0,
            levels=15,
            connectors=conns,
        )

        rows = fetch_opportunity_snapshots(temp_db_url)
        assert len(rows) == 1
        row = rows[0]
        for field in [
            "ts", "run_id", "canonical_symbol", "long_exchange", "short_exchange",
            "depth_feasible", "quality_tier", "notional", "raw_context_json",
        ]:
            assert field in row, f"Missing field: {field}"
        assert row["canonical_symbol"] == "WIFUSDT"
        assert row["long_exchange"] == "bybit"
        assert row["short_exchange"] == "bitunix"
        assert row["notional"] == 5000.0

    def test_feasible_when_deep_books(self, temp_db_url):
        conns = _make_connectors(["bybit", "bitunix"])

        result = run_monitor_iteration(
            db_url=temp_db_url,
            symbols=["WIFUSDT"],
            pairs=[("bybit", "bitunix")],
            notional=5000.0,
            levels=15,
            connectors=conns,
        )

        assert result["combos_feasible"] >= 1

    def test_infeasible_when_both_snaps_missing(self, temp_db_url):
        """No connectors → no live snap, no stored snap → infeasible."""
        no_conns: dict = {}

        def _raise_conn(exchange):
            raise RuntimeError("no connector")

        with patch("funding_sim_lab.monitor.shortlist.get_connector", side_effect=_raise_conn):
            result = run_monitor_iteration(
                db_url=temp_db_url,
                symbols=["WIFUSDT"],
                pairs=[("bybit", "bitunix")],
                notional=5000.0,
                levels=15,
            )

        assert result["combos_feasible"] == 0
        rows = fetch_opportunity_snapshots(temp_db_url)
        assert rows[0]["depth_feasible"] is False

    def test_quality_tier_a_when_pnl_high(self, temp_db_url):
        """With large funding edge, tier should be A."""
        # We mock by_symbol_pair_tail_stats to return a huge edge
        conns = _make_connectors(["bybit", "bitunix"])
        big_edge = [{"symbol": "WIFUSDT", "long_exchange": "bybit", "short_exchange": "bitunix",
                     "max_funding_edge_bps": 500.0, "p99_label_net_pnl_2_cycles": 499.0}]

        with patch(
            "funding_sim_lab.monitor.shortlist.by_symbol_pair_tail_stats",
            return_value=big_edge,
        ):
            run_monitor_iteration(
                db_url=temp_db_url,
                symbols=["WIFUSDT"],
                pairs=[("bybit", "bitunix")],
                notional=5000.0,
                levels=15,
                connectors=conns,
            )

        rows = fetch_opportunity_snapshots(temp_db_url)
        assert rows[0]["quality_tier"] == "A"

    def test_multiple_iterations_accumulate_rows(self, temp_db_url):
        conns = _make_connectors(["bybit", "bitunix"])
        N = 3
        for _ in range(N):
            run_monitor_iteration(
                db_url=temp_db_url,
                symbols=["WIFUSDT"],
                pairs=[("bybit", "bitunix")],
                connectors=conns,
            )

        rows = fetch_opportunity_snapshots(temp_db_url, limit=100)
        assert len(rows) == N


# ---------------------------------------------------------------------------
# 3. monitor-shortlist CLI
# ---------------------------------------------------------------------------


class TestMonitorShortlistCLI:
    def _patch_connectors(self, exchanges=None, sym="WIFUSDT"):
        """Return a patch context for get_connector in the monitor module."""
        if exchanges is None:
            exchanges = ["bybit", "bitunix"]
        conns = {}
        for ex in exchanges:
            m = MagicMock()
            m.fetch_orderbook_snapshot = MagicMock(return_value=[_deep_snap(ex, sym)])
            conns[ex] = m

        def _get_conn(exchange):
            if exchange in conns:
                return conns[exchange]
            raise RuntimeError(f"no mock connector for {exchange}")

        return patch("funding_sim_lab.monitor.shortlist.get_connector", side_effect=_get_conn), conns

    def test_cli_runs_and_writes_rows(self, temp_db_url):
        runner = CliRunner()
        ctx, _ = self._patch_connectors()

        with ctx, patch("time.sleep"):
            result = runner.invoke(
                app,
                [
                    "monitor-shortlist",
                    "--symbols", "WIFUSDT",
                    "--pairs", "bybit:bitunix",
                    "--iterations", "3",
                    "--sleep-seconds", "1",
                    "--db-url", temp_db_url,
                ],
            )

        assert result.exit_code == 0, result.output
        rows = fetch_opportunity_snapshots(temp_db_url, limit=100)
        assert len(rows) == 3

    def test_sleep_called_n_minus_1_times(self, temp_db_url):
        runner = CliRunner()
        ctx, _ = self._patch_connectors()
        call_count = {"n": 0}

        def _mock_sleep(s):
            call_count["n"] += 1

        with ctx, patch("time.sleep", side_effect=_mock_sleep):
            result = runner.invoke(
                app,
                [
                    "monitor-shortlist",
                    "--symbols", "WIFUSDT",
                    "--pairs", "bybit:bitunix",
                    "--iterations", "4",
                    "--sleep-seconds", "1",
                    "--db-url", temp_db_url,
                ],
            )

        assert result.exit_code == 0, result.output
        assert call_count["n"] == 3  # N-1 sleeps

    def test_cli_output_has_run_id(self, temp_db_url):
        runner = CliRunner()
        ctx, _ = self._patch_connectors()

        with ctx, patch("time.sleep"):
            result = runner.invoke(
                app,
                [
                    "monitor-shortlist",
                    "--symbols", "WIFUSDT",
                    "--pairs", "bybit:bitunix",
                    "--iterations", "1",
                    "--db-url", temp_db_url,
                ],
            )

        assert result.exit_code == 0
        # First JSON block has run_id
        first_block = json.loads(result.output.strip().split("\n}\n")[0] + "\n}")
        assert "run_id" in first_block

    def test_multi_symbol_multi_pair_rows(self, temp_db_url):
        runner = CliRunner()
        conns_dict: dict[str, MagicMock] = {}

        def _get_conn(exchange):
            if exchange not in conns_dict:
                m = MagicMock()
                conns_dict[exchange] = m
            return conns_dict[exchange]

        def _flex_fetch(args, levels=15):
            sym = args[0] if args else "WIFUSDT"
            ex = next(
                (e for e, m in conns_dict.items() if m.fetch_orderbook_snapshot.called),
                "bybit"
            )
            return [_deep_snap(ex, sym)]

        # Simpler: use side_effect that creates the snap on the fly
        def _make_fetch(exchange):
            def _fetch(args, levels=15):
                sym = args[0] if args else "WIFUSDT"
                return [_deep_snap(exchange, sym)]
            return _fetch

        def _get_conn2(exchange):
            m = MagicMock()
            m.fetch_orderbook_snapshot = MagicMock(side_effect=_make_fetch(exchange))
            return m

        with (
            patch("funding_sim_lab.monitor.shortlist.get_connector", side_effect=_get_conn2),
            patch("time.sleep"),
        ):
            result = runner.invoke(
                app,
                [
                    "monitor-shortlist",
                    "--symbols", "WIFUSDT",
                    "--symbols", "DOTUSDT",
                    "--pairs", "bybit:bitunix",
                    "--pairs", "binance:bitunix",
                    "--iterations", "2",
                    "--db-url", temp_db_url,
                ],
            )

        assert result.exit_code == 0, result.output
        rows = fetch_opportunity_snapshots(temp_db_url, limit=200)
        # 2 symbols × 2 pairs × 2 iterations = 8
        assert len(rows) == 8


# ---------------------------------------------------------------------------
# 4. show-opportunity-snapshots CLI
# ---------------------------------------------------------------------------


class TestShowOpportunitySnapshotsCLI:
    def _seed(self, db_url, count=5):
        rows = [
            {
                "ts": f"2026-04-23T12:0{i}:00+00:00",
                "run_id": "run-seed",
                "canonical_symbol": "WIFUSDT" if i < 3 else "DOTUSDT",
                "long_exchange": "bybit",
                "short_exchange": "bitunix",
                "depth_feasible": i % 2 == 0,
                "depth_adjusted_pnl_bps": float(i * 30),
                "total_entry_cost_bps": 5.0,
                "notional": 5000.0,
                "quality_tier": "A" if i >= 3 else "C",
                "raw_context_json": "{}",
            }
            for i in range(count)
        ]
        insert_opportunity_snapshots(db_url, rows)

    def test_shows_all_rows_by_default(self, temp_db_url):
        self._seed(temp_db_url, 5)
        runner = CliRunner()
        result = runner.invoke(
            app, ["show-opportunity-snapshots", "--db-url", temp_db_url]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["count"] == 5

    def test_filter_by_symbol(self, temp_db_url):
        self._seed(temp_db_url, 5)
        runner = CliRunner()
        result = runner.invoke(
            app, ["show-opportunity-snapshots", "--symbol", "WIFUSDT", "--db-url", temp_db_url]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["count"] == 3
        for snap in data["snapshots"]:
            assert snap["canonical_symbol"] == "WIFUSDT"

    def test_filter_by_pair(self, temp_db_url):
        self._seed(temp_db_url, 5)
        runner = CliRunner()
        result = runner.invoke(
            app, ["show-opportunity-snapshots", "--pair", "bybit:bitunix", "--db-url", temp_db_url]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["count"] == 5  # all rows match pair

    def test_filter_only_feasible(self, temp_db_url):
        self._seed(temp_db_url, 5)  # i=0,2,4 are feasible
        runner = CliRunner()
        result = runner.invoke(
            app, ["show-opportunity-snapshots", "--only-feasible", "--db-url", temp_db_url]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["count"] == 3
        for snap in data["snapshots"]:
            assert snap["depth_feasible"] is True

    def test_empty_db_returns_zero_count(self, temp_db_url):
        runner = CliRunner()
        result = runner.invoke(
            app, ["show-opportunity-snapshots", "--db-url", temp_db_url]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["count"] == 0

    def test_limit_respected(self, temp_db_url):
        self._seed(temp_db_url, 5)
        runner = CliRunner()
        result = runner.invoke(
            app, ["show-opportunity-snapshots", "--limit", "2", "--db-url", temp_db_url]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["count"] == 2


# ---------------------------------------------------------------------------
# 5. opportunity-report CLI
# ---------------------------------------------------------------------------


class TestOpportunityReportCLI:
    def _seed(self, db_url):
        rows = [
            {
                "ts": f"2026-04-23T12:0{i}:00+00:00",
                "run_id": "run-report",
                "canonical_symbol": "WIFUSDT",
                "long_exchange": "bybit",
                "short_exchange": "bitunix",
                "depth_feasible": True,
                "depth_adjusted_pnl_bps": float(v),
                "total_entry_cost_bps": 5.0,
                "notional": 5000.0,
                "quality_tier": tier,
                "raw_context_json": "{}",
            }
            for i, (v, tier) in enumerate([
                (110.0, "A"),
                (50.0, "B"),
                (10.0, "C"),
                (10.0, "C"),
                (2.0, "none"),
            ])
        ]
        insert_opportunity_snapshots(db_url, rows)

    def test_report_totals_correct(self, temp_db_url):
        self._seed(temp_db_url)
        runner = CliRunner()
        result = runner.invoke(
            app, ["opportunity-report", "--db-url", temp_db_url]
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["total_snapshots"] == 5
        assert data["total_feasible"] == 5
        assert len(data["by_combo"]) == 1
        combo = data["by_combo"][0]
        assert combo["tier_a_count"] == 1
        assert combo["tier_b_count"] == 1
        assert combo["tier_c_count"] == 2
        assert combo["feasible_count"] == 5
        assert combo["feasible_rate"] == 1.0

    def test_best_pnl_correct(self, temp_db_url):
        self._seed(temp_db_url)
        runner = CliRunner()
        result = runner.invoke(
            app, ["opportunity-report", "--db-url", temp_db_url]
        )
        data = json.loads(result.output)
        combo = data["by_combo"][0]
        assert combo["best_depth_adjusted_pnl_bps"] == pytest.approx(110.0)

    def test_empty_db_stable(self, temp_db_url):
        runner = CliRunner()
        result = runner.invoke(
            app, ["opportunity-report", "--db-url", temp_db_url]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["total_snapshots"] == 0
        assert data["by_combo"] == []

    def test_filter_by_symbol(self, temp_db_url):
        self._seed(temp_db_url)
        # add DOTUSDT rows
        insert_opportunity_snapshots(temp_db_url, [
            {
                "ts": "2026-04-23T13:00:00+00:00",
                "run_id": "run2",
                "canonical_symbol": "DOTUSDT",
                "long_exchange": "bybit",
                "short_exchange": "bitunix",
                "depth_feasible": True,
                "depth_adjusted_pnl_bps": 30.0,
                "total_entry_cost_bps": 3.0,
                "notional": 5000.0,
                "quality_tier": "B",
                "raw_context_json": "{}",
            }
        ])
        runner = CliRunner()
        result = runner.invoke(
            app, ["opportunity-report", "--symbol", "WIFUSDT", "--db-url", temp_db_url]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert all(c["canonical_symbol"] == "WIFUSDT" for c in data["by_combo"])


# ---------------------------------------------------------------------------
# 6. Consecutive streak counting
# ---------------------------------------------------------------------------


class TestConsecutiveStreaks:
    def _make_rows(self, feasible_flags: list[bool], pnl_vals: list[float]) -> list[dict]:
        rows = []
        for i, (feasible, pnl) in enumerate(zip(feasible_flags, pnl_vals)):
            rows.append({
                "ts": f"2026-04-23T12:0{i}:00+00:00",
                "run_id": "run-streak",
                "canonical_symbol": "WIFUSDT",
                "long_exchange": "bybit",
                "short_exchange": "bitunix",
                "depth_feasible": feasible,
                "depth_adjusted_pnl_bps": pnl,
                "total_entry_cost_bps": 5.0,
                "notional": 5000.0,
                "quality_tier": "A" if pnl >= 100 else "none",
                "raw_context_json": "{}",
            })
        return rows

    def test_max_consecutive_feasible(self, temp_db_url):
        flags = [True, True, False, True, True, True]
        pnls = [50.0, 60.0, 0.0, 70.0, 80.0, 90.0]
        insert_opportunity_snapshots(temp_db_url, self._make_rows(flags, pnls))
        report = opportunity_report(temp_db_url)
        combo = report["by_combo"][0]
        assert combo["max_consecutive_feasible"] == 3

    def test_max_consecutive_pnl_positive(self, temp_db_url):
        flags = [True, True, True, True]
        pnls = [10.0, -5.0, 20.0, 30.0]
        insert_opportunity_snapshots(temp_db_url, self._make_rows(flags, pnls))
        report = opportunity_report(temp_db_url)
        combo = report["by_combo"][0]
        assert combo["max_consecutive_pnl_positive"] == 2

    def test_max_consecutive_tier_b(self, temp_db_url):
        flags = [True, True, True, True, True]
        pnls = [30.0, 40.0, 5.0, 60.0, 70.0]
        insert_opportunity_snapshots(temp_db_url, self._make_rows(flags, pnls))
        report = opportunity_report(temp_db_url)
        combo = report["by_combo"][0]
        assert combo["max_consecutive_pnl_tier_b"] == 2


# ---------------------------------------------------------------------------
# 7. Opportunity row schema: insert + fetch round-trip
# ---------------------------------------------------------------------------


class TestOpportunityRowRoundtrip:
    def test_insert_and_fetch(self, temp_db_url):
        row = {
            "ts": "2026-04-24T10:00:00+00:00",
            "run_id": "abc123",
            "canonical_symbol": "0GUSDT",
            "long_exchange": "okx",
            "short_exchange": "bitunix",
            "funding_edge_bps": 15.5,
            "historical_p99_label_net_pnl_2c": 12.0,
            "depth_feasible": True,
            "depth_adjusted_pnl_bps": 25.5,
            "total_entry_cost_bps": 4.0,
            "notional": 5000.0,
            "long_levels_consumed": 3,
            "short_levels_consumed": 2,
            "long_depth_top5_notional": 100000.0,
            "short_depth_top5_notional": 80000.0,
            "infeasibility_reason": None,
            "quality_tier": "B",
            "raw_context_json": '{"depth_feasible": true}',
        }
        n = insert_opportunity_snapshots(temp_db_url, [row])
        assert n == 1

        rows = fetch_opportunity_snapshots(temp_db_url)
        assert len(rows) == 1
        r = rows[0]
        assert r["canonical_symbol"] == "0GUSDT"
        assert r["long_exchange"] == "okx"
        assert r["short_exchange"] == "bitunix"
        assert r["depth_feasible"] is True
        assert r["depth_adjusted_pnl_bps"] == pytest.approx(25.5)
        assert r["quality_tier"] == "B"
        assert r["long_levels_consumed"] == 3
        assert r["long_depth_top5_notional"] == pytest.approx(100000.0)
        assert r["raw_context_json"] == '{"depth_feasible": true}'

    def test_multiple_rows_insert(self, temp_db_url):
        rows = [
            {
                "ts": f"2026-04-24T10:0{i}:00+00:00",
                "run_id": "run-x",
                "canonical_symbol": "WIFUSDT",
                "long_exchange": "bybit",
                "short_exchange": "bitunix",
                "depth_feasible": True,
                "notional": 5000.0,
                "quality_tier": "none",
                "raw_context_json": "{}",
            }
            for i in range(5)
        ]
        n = insert_opportunity_snapshots(temp_db_url, rows)
        assert n == 5
        fetched = fetch_opportunity_snapshots(temp_db_url, limit=10)
        assert len(fetched) == 5
