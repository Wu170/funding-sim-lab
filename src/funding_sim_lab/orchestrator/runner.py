"""Simulation orchestrator — project main loop.

``run_simulation_tick`` encodes one full iteration of the observe → decide → act loop:

  1. Read latest ``opportunity_snapshots`` from the DB.
  2. Invoke the selected decision ``policy.decide(opportunities)``.
  3. Persist the resulting ``CandidateDecision`` rows to ``candidate_decisions``.
  4. (Optionally) open paper positions for the top decisions.
  5. Persist a ``SimulationTickRow`` audit record.
  6. Return a tick summary dict.

``run_simulation_loop`` runs N ticks in sequence and returns an aggregate summary.

Design constraints
------------------
- Never touches real exchange APIs.
- All state is persisted to the configured SQLite DB.
- Each tick is self-contained and idempotent at the tick level.
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Sequence


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_simulation_tick(
    db_url: str,
    symbols: Sequence[str] | None = None,
    pairs: Sequence[str] | None = None,
    policy_name: str = "rule_based",
    allowed_tiers: Sequence[str] = ("A", "B"),
    notional: float = 5000.0,
    top_k: int = 20,
    open_paper: bool = False,
    max_open_positions: int | None = None,
    experiment_name: str = "default",
    run_tag: str = "",
) -> dict:
    """Run one full simulation tick.

    Parameters
    ----------
    db_url:
        SQLite (or other SQLAlchemy) DB URL.
    symbols:
        If given, filter opportunity snapshots to these canonical symbols.
    pairs:
        If given ("bybit:bitunix"), filter to these long:short pairs.
    policy_name:
        ``"rule_based"`` (default) or ``"model_policy"``.
    allowed_tiers:
        Tier gating passed to the policy (default: A + B).
    notional:
        Recommended notional in USD.
    top_k:
        Maximum number of candidate decisions the policy may emit.
    open_paper:
        When True, open paper positions for the top decisions that pass
        the combo-dedup check.
    max_open_positions:
        Hard cap on total open paper positions (only used when
        ``open_paper=True``).

    Returns
    -------
    dict with keys: tick_id, ts, policy_name, policy_version,
    opportunities_found, candidates_generated, paper_opened, paper_skipped,
    elapsed_ms, candidate_decision_ids.
    """
    from funding_sim_lab.policy.model_policy import ModelPolicy
    from funding_sim_lab.policy.rule_policy import RuleBasedPolicy
    from funding_sim_lab.storage.repository import (
        fetch_open_paper_positions,
        fetch_opportunity_snapshots,
        insert_candidate_decision,
        insert_simulation_tick,
    )
    from funding_sim_lab.storage.schema import init_db

    init_db(db_url)

    tick_id = str(uuid.uuid4())
    t0 = time.monotonic()
    ts = _now_iso()

    # --- Select policy ---
    _allowed_tiers = tuple(allowed_tiers)
    if policy_name == "model_policy":
        policy = ModelPolicy(
            allowed_tiers=_allowed_tiers,
            top_k=top_k,
            recommended_notional=notional,
            experiment_name=experiment_name,
            run_tag=run_tag,
        )
    else:
        policy = RuleBasedPolicy(
            allowed_tiers=_allowed_tiers,
            top_k=top_k,
            recommended_notional=notional,
            experiment_name=experiment_name,
            run_tag=run_tag,
        )

    # --- 1. Collect latest opportunity snapshots ---
    all_opps: list[dict] = []
    if symbols:
        for sym in symbols:
            sym_opps = fetch_opportunity_snapshots(db_url, symbol=sym, limit=200)
            all_opps.extend(sym_opps)
    else:
        all_opps = fetch_opportunity_snapshots(db_url, limit=500)

    # Pair filter
    if pairs:
        pair_set: set[tuple[str, str]] = set()
        for p in pairs:
            lo, sh = p.split(":", 1)
            pair_set.add((lo.lower(), sh.lower()))
        all_opps = [
            o for o in all_opps
            if (
                (o.get("long_exchange") or "").lower(),
                (o.get("short_exchange") or "").lower(),
            ) in pair_set
        ]

    opportunities_found = len(all_opps)

    # --- 2. Generate candidate decisions ---
    decisions = policy.decide(all_opps)
    candidates_generated = len(decisions)

    # --- 3. Persist candidate decisions ---
    written_ids: list[int] = []
    for dec in decisions:
        did = insert_candidate_decision(db_url, dec.to_db_row())
        written_ids.append(did)

    # --- 4. Optionally open paper positions ---
    paper_opened = 0
    paper_skipped = 0

    if open_paper and decisions:
        from funding_sim_lab.paper.engine import open_paper_position

        open_positions = fetch_open_paper_positions(db_url)
        open_combos: set[tuple[str, str, str]] = {
            (p["canonical_symbol"], p["long_exchange"], p["short_exchange"])
            for p in open_positions
        }
        open_count = len(open_positions)
        run_id = tick_id

        for dec in decisions:
            if max_open_positions is not None and open_count >= max_open_positions:
                paper_skipped += len(decisions) - paper_opened - paper_skipped
                break

            combo = (dec.canonical_symbol, dec.long_exchange, dec.short_exchange)
            if combo in open_combos:
                paper_skipped += 1
                continue

            try:
                reason_data = json.loads(dec.decision_reason_json)
            except Exception:
                reason_data = {}

            opp_row = {
                "canonical_symbol": dec.canonical_symbol,
                "long_exchange": dec.long_exchange,
                "short_exchange": dec.short_exchange,
                "quality_tier": dec.quality_tier,
                "depth_feasible": dec.depth_feasible,
                "depth_adjusted_pnl_bps": dec.score,
                "funding_edge_bps": reason_data.get("funding_edge_bps"),
                "total_entry_cost_bps": reason_data.get("total_entry_cost_bps"),
                "notional": dec.recommended_notional,
                "raw_context_json": "{}",
                "id": None,
            }

            pos = open_paper_position(
                db_url=db_url,
                opportunity_row=opp_row,
                run_id=run_id,
                notional=dec.recommended_notional,
                planned_holding_cycles=dec.recommended_holding_cycles,
                allowed_tiers=list(_allowed_tiers),
            )

            if pos is not None:
                paper_opened += 1
                open_combos.add(combo)
                open_count += 1
            else:
                paper_skipped += 1

    elapsed_ms = (time.monotonic() - t0) * 1000

    summary = {
        "tick_id": tick_id,
        "ts": ts,
        "policy_name": policy.policy_name,
        "policy_version": policy.policy_version,
        "opportunities_found": opportunities_found,
        "candidates_generated": candidates_generated,
        "paper_opened": paper_opened,
        "paper_skipped": paper_skipped,
        "elapsed_ms": round(elapsed_ms, 2),
        "candidate_decision_ids": written_ids,
        "experiment_name": experiment_name,
        "run_tag": run_tag,
    }

    # --- 5. Persist tick record ---
    tick_row = {
        "tick_id": tick_id,
        "ts": ts,
        "symbols_json": json.dumps(list(symbols) if symbols else []),
        "pairs_json": json.dumps(list(pairs) if pairs else []),
        "opportunities_found": opportunities_found,
        "candidates_generated": candidates_generated,
        "paper_opened": paper_opened,
        "paper_skipped": paper_skipped,
        "signals_emitted": 0,
        "elapsed_ms": elapsed_ms,
        "policy_name": policy.policy_name,
        "policy_version": policy.policy_version,
        "summary_json": json.dumps(summary),
        "experiment_name": experiment_name,
        "run_tag": run_tag,
    }
    insert_simulation_tick(db_url, tick_row)

    return summary


def run_simulation_loop(
    db_url: str,
    iterations: int = 3,
    delay_seconds: float = 0.0,
    **tick_kwargs,
) -> dict:
    """Run multiple simulation ticks in sequence.

    Parameters
    ----------
    db_url:
        SQLite DB URL.
    iterations:
        Number of ticks to run.
    delay_seconds:
        Sleep between ticks (default 0 — no delay).
    **tick_kwargs:
        Passed through to ``run_simulation_tick``.

    Returns
    -------
    dict with keys: iterations, ticks (list), total_candidates_generated,
    total_paper_opened, total_elapsed_ms, experiment_name, run_tag.
    """
    from funding_sim_lab.storage.schema import init_db

    init_db(db_url)

    ticks: list[dict] = []
    for i in range(iterations):
        tick = run_simulation_tick(db_url, **tick_kwargs)
        ticks.append(tick)
        if delay_seconds > 0 and i < iterations - 1:
            time.sleep(delay_seconds)

    return {
        "iterations": iterations,
        "ticks": ticks,
        "total_candidates_generated": sum(t["candidates_generated"] for t in ticks),
        "total_paper_opened": sum(t["paper_opened"] for t in ticks),
        "total_elapsed_ms": round(sum(t["elapsed_ms"] for t in ticks), 2),
        "experiment_name": tick_kwargs.get("experiment_name", "default"),
        "run_tag": tick_kwargs.get("run_tag", ""),
    }
