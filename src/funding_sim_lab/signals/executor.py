"""Signal executor — approved-signal → paper execution bridge.

This module is the final gate in the semi-automatic pipeline:

  emit_signals  →  manual approve  →  execute_approved_signals  →  paper engine

It is deliberately **paper-only**.  No real exchange API is ever touched.

Key guarantees
--------------
1. **Idempotent** — same ``signal_event_id`` can only produce one paper position.
2. **No duplicate open positions** — if an open paper position already exists
   for the same (symbol, long_exchange, short_exchange) combo, the signal is
   skipped.
3. **Dry-run mode** — pass ``dry_run=True`` to see what *would* be executed
   without writing anything.
4. **Tier filter** — only signals in ``allowed_tiers`` are executed.
5. **Max-open-positions cap** — refuse to open more than ``max_open_positions``
   concurrent paper positions.

State transitions triggered here
----------------------------------
  approved  →  executed         (paper position opened)
  approved  →  executed_skipped (position already exists / idempotency)
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Sequence

from funding_sim_lab.paper.engine import open_paper_position
from funding_sim_lab.signals.receiver import _now_iso
from funding_sim_lab.storage.repository import (
    fetch_open_paper_positions,
    fetch_signal_decisions,
    fetch_signal_events,
    get_latest_signal_decision,
    insert_signal_decision,
    update_signal_event,
)
from funding_sim_lab.storage.schema import SignalEventRow, init_db


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_signal_event(db_url: str, signal_event_id: int) -> dict | None:
    """Fetch a single signal_event by id."""
    from sqlalchemy.orm import Session
    from sqlalchemy import create_engine

    engine = create_engine(db_url, future=True)
    with Session(engine) as session:
        row = session.get(SignalEventRow, signal_event_id)
        if row is None:
            return None
        from funding_sim_lab.storage.repository import _signal_row_to_dict
        return _signal_row_to_dict(row)


def _opp_from_signal(signal: dict) -> dict:
    """Reconstruct a minimal opportunity-snapshot-like dict from a signal event.

    The signal's ``payload_json`` stores the full context; we merge it with
    the signal's top-level fields so that ``open_paper_position`` has everything
    it needs.
    """
    try:
        ctx = json.loads(signal.get("payload_json") or "{}")
    except Exception:
        ctx = {}

    return {
        "canonical_symbol": signal["canonical_symbol"],
        "long_exchange": signal["long_exchange"],
        "short_exchange": signal["short_exchange"],
        "quality_tier": signal["quality_tier"],
        "depth_feasible": signal.get("depth_feasible", True),
        "depth_adjusted_pnl_bps": signal.get("depth_adjusted_pnl_bps"),
        "funding_edge_bps": signal.get("funding_edge_bps"),
        "total_entry_cost_bps": signal.get("total_entry_cost_bps"),
        "notional": signal.get("notional"),
        "raw_context_json": signal.get("payload_json") or "{}",
        # signal event id as the synthetic snapshot id for traceability
        "id": signal.get("id"),
    }


def _record_decision(
    db_url: str,
    signal_event_id: int,
    status: str,
    operator: str,
    reason: str,
) -> None:
    ts = _now_iso()
    insert_signal_decision(db_url, {
        "signal_event_id": signal_event_id,
        "decision_status": status,
        "decision_reason": reason,
        "operator": operator,
        "created_at": ts,
        "updated_at": ts,
    })


# ---------------------------------------------------------------------------
# Core execution function
# ---------------------------------------------------------------------------


def execute_approved_signals(
    db_url: str,
    allowed_tiers: Sequence[str] = ("A", "B"),
    max_open_positions: int | None = None,
    notional: float = 5000.0,
    planned_holding_cycles: int = 1,
    operator: str = "executor",
    dry_run: bool = False,
) -> dict:
    """Read all 'approved' signals and open paper positions for qualifying ones.

    Returns a summary dict::

        {
            "dry_run": bool,
            "executed": int,
            "skipped_already_executed": int,
            "skipped_open_position_exists": int,
            "skipped_max_positions": int,
            "skipped_tier": int,
            "skipped_not_feasible": int,
            "details": [{"signal_event_id": ..., "outcome": ..., "reason": ...}]
        }
    """
    init_db(db_url)

    # Gather all latest-approved signals
    all_decs = fetch_signal_decisions(db_url, decision_status="approved", limit=10000)
    # De-dup: keep only the latest decision per signal (approved wins over older ones)
    # fetch returns newest-first → first occurrence per signal_event_id is the latest
    latest_approved: dict[int, dict] = {}
    for d in all_decs:
        sid = d["signal_event_id"]
        if sid not in latest_approved:
            latest_approved[sid] = d

    # Current open paper positions — for duplicate-combo guard
    open_positions = fetch_open_paper_positions(db_url)
    open_combos: set[tuple[str, str, str]] = {
        (p["canonical_symbol"], p["long_exchange"], p["short_exchange"])
        for p in open_positions
    }
    open_count = len(open_positions)

    # Signals that have already been executed (status = executed / executed_skipped)
    executed_sids: set[int] = set()
    all_decs_all = fetch_signal_decisions(db_url, limit=100000)
    for d in all_decs_all:
        if d["decision_status"] in ("executed", "executed_skipped"):
            executed_sids.add(d["signal_event_id"])

    run_id = str(uuid.uuid4())
    executed = 0
    skipped_already_executed = 0
    skipped_open = 0
    skipped_max = 0
    skipped_tier = 0
    skipped_feasible = 0
    details: list[dict] = []

    for sid, dec in latest_approved.items():
        # 1. Idempotency — already executed?
        if sid in executed_sids:
            skipped_already_executed += 1
            details.append({"signal_event_id": sid, "outcome": "skipped_already_executed",
                             "reason": "idempotency — already executed"})
            continue

        # Fetch the signal event
        signal = _get_signal_event(db_url, sid)
        if signal is None:
            details.append({"signal_event_id": sid, "outcome": "skipped_missing_signal",
                             "reason": "signal_event not found"})
            continue

        # 2. Tier filter
        if signal.get("quality_tier") not in allowed_tiers:
            skipped_tier += 1
            details.append({"signal_event_id": sid, "outcome": "skipped_tier",
                             "reason": f"tier {signal.get('quality_tier')!r} not in allowed_tiers"})
            continue

        # 3. Depth feasibility
        if not signal.get("depth_feasible", True):
            skipped_feasible += 1
            details.append({"signal_event_id": sid, "outcome": "skipped_not_feasible",
                             "reason": "depth_feasible=False"})
            continue

        combo = (signal["canonical_symbol"], signal["long_exchange"], signal["short_exchange"])

        # 4. No duplicate open position for same combo
        if combo in open_combos:
            skipped_open += 1
            details.append({"signal_event_id": sid, "outcome": "executed_skipped",
                             "reason": f"open position already exists for {combo}"})
            if not dry_run:
                _record_decision(db_url, sid, "executed_skipped", operator,
                                 f"open position already exists for {combo}")
            continue

        # 5. Max-open-positions cap
        if max_open_positions is not None and open_count >= max_open_positions:
            skipped_max += 1
            details.append({"signal_event_id": sid, "outcome": "skipped_max_positions",
                             "reason": f"max_open_positions={max_open_positions} reached"})
            continue

        # All checks passed — execute (or dry-run)
        opp = _opp_from_signal(signal)

        if dry_run:
            details.append({
                "signal_event_id": sid,
                "outcome": "would_execute",
                "reason": f"dry_run=True: would open {combo[0]} {combo[1]}:{combo[2]}",
            })
            executed += 1
            open_combos.add(combo)
            open_count += 1
            continue

        pos = open_paper_position(
            db_url=db_url,
            opportunity_row=opp,
            run_id=run_id,
            notional=notional,
            planned_holding_cycles=planned_holding_cycles,
            allowed_tiers=list(allowed_tiers),
        )

        if pos is None:
            # open_paper_position returned None (tier check or feasibility check failed)
            skipped_feasible += 1
            details.append({"signal_event_id": sid, "outcome": "skipped_not_feasible",
                             "reason": "open_paper_position returned None"})
            continue

        position_id = pos["id"]
        executed += 1
        open_combos.add(combo)
        open_count += 1

        # Update signal_events.paper_position_id for traceability
        update_signal_event(db_url, sid, {"paper_position_id": position_id})

        # Insert an 'executed' decision row
        _record_decision(
            db_url, sid, "executed", operator,
            f"paper_position_id={position_id} opened for {combo[0]} {combo[1]}:{combo[2]}"
        )

        details.append({
            "signal_event_id": sid,
            "outcome": "executed",
            "paper_position_id": position_id,
            "symbol": combo[0],
            "long_exchange": combo[1],
            "short_exchange": combo[2],
        })

    return {
        "dry_run": dry_run,
        "run_id": run_id,
        "executed": executed,
        "skipped_already_executed": skipped_already_executed,
        "skipped_open_position_exists": skipped_open,
        "skipped_max_positions": skipped_max,
        "skipped_tier": skipped_tier,
        "skipped_not_feasible": skipped_feasible,
        "details": details,
    }


# ---------------------------------------------------------------------------
# execution_report — aggregate view
# ---------------------------------------------------------------------------


def execution_report(
    db_url: str,
    symbol: str | None = None,
    pair: str | None = None,
) -> dict:
    """Aggregate report linking signal decisions → paper positions → PnL.

    Returns summary of approved signals that were executed and their outcomes.
    """
    from funding_sim_lab.storage.repository import (
        fetch_paper_positions,
        fetch_signal_events,
        fetch_signal_decisions,
    )

    init_db(db_url)

    # Collect all executed decisions
    all_decs = fetch_signal_decisions(db_url, limit=100000)

    # Latest decision per signal
    latest_dec: dict[int, dict] = {}
    for d in reversed(all_decs):
        latest_dec[d["signal_event_id"]] = d

    executed_sids = {
        sid for sid, d in latest_dec.items()
        if d["decision_status"] in ("executed",)
    }
    skipped_sids = {
        sid for sid, d in latest_dec.items()
        if d["decision_status"] == "executed_skipped"
    }
    approved_sids = {
        sid for sid, d in latest_dec.items()
        if d["decision_status"] in ("approved", "executed", "executed_skipped")
    }

    # Fetch signal events to get paper_position_id links
    all_signals = fetch_signal_events(db_url, limit=10000)
    sig_by_id = {s["id"]: s for s in all_signals}

    if symbol:
        sig_by_id = {k: v for k, v in sig_by_id.items()
                     if v["canonical_symbol"] == symbol.upper()}
    if pair:
        lo, sh = pair.split(":", 1)
        sig_by_id = {k: v for k, v in sig_by_id.items()
                     if v["long_exchange"] == lo.lower() and v["short_exchange"] == sh.lower()}

    # Paper positions
    all_paper = fetch_paper_positions(db_url, limit=10000)
    paper_by_id = {p["id"]: p for p in all_paper}

    # Build executed outcome rows
    outcome_rows: list[dict] = []
    approved_with_positive = 0
    approved_with_negative = 0
    approved_pending_close = 0

    for sid in executed_sids & set(sig_by_id.keys()):
        sig = sig_by_id[sid]
        pid = sig.get("paper_position_id")
        pp = paper_by_id.get(pid) if pid else None
        pnl = float(pp["realized_net_pnl_bps"]) if pp and pp.get("realized_net_pnl_bps") is not None else None
        status = pp["status"] if pp else "missing"
        if pnl is not None:
            if pnl > 0:
                approved_with_positive += 1
            else:
                approved_with_negative += 1
        elif status == "open":
            approved_pending_close += 1

        outcome_rows.append({
            "signal_event_id": sid,
            "canonical_symbol": sig["canonical_symbol"],
            "long_exchange": sig["long_exchange"],
            "short_exchange": sig["short_exchange"],
            "quality_tier": sig["quality_tier"],
            "depth_adjusted_pnl_bps_at_signal": sig["depth_adjusted_pnl_bps"],
            "paper_position_id": pid,
            "paper_status": status,
            "realized_net_pnl_bps": pnl,
        })

    outcome_rows.sort(key=lambda r: (r["realized_net_pnl_bps"] or 0), reverse=True)

    return {
        "total_approved": len(approved_sids & set(sig_by_id.keys())),
        "total_executed": len(executed_sids & set(sig_by_id.keys())),
        "total_skipped": len(skipped_sids & set(sig_by_id.keys())),
        "approved_with_positive_paper_pnl": approved_with_positive,
        "approved_with_negative_paper_pnl": approved_with_negative,
        "approved_pending_close": approved_pending_close,
        "executed_outcomes": outcome_rows,
    }
