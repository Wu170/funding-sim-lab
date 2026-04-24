"""Paper (shadow) execution engine.

Core responsibilities:
  - ``open_paper_position``:  Create a virtual position from an opportunity
    snapshot row.  Uses entry depth cost from the snapshot; does NOT call
    the exchange API.
  - ``advance_paper_positions``:  Called once per poll cycle.  Checks whether
    each open position has passed its ``expected_next_funding_at`` deadline and,
    if so, resolves it via ``close_paper_position``.
  - ``close_paper_position``:  Marks a position as closed.  Realised PnL is
    computed as::

        realized_funding_pnl_bps = funding_edge_bps × actual_holding_cycles
        realized_exit_cost_bps   = entry_total_cost_bps   (symmetric exit)
        realized_net_pnl_bps     = realized_funding_pnl_bps − realized_exit_cost_bps

    In the first version, exit cost mirrors entry cost (no separate exit depth
    fetch) to keep the paper loop self-contained.  The engine can be extended
    later to re-evaluate depth at close time.
  - ``paper_position_report``:  Delegates to the repository aggregate.

No real exchange API calls are made anywhere in this module.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Sequence

from funding_sim_lab.storage.repository import (
    fetch_open_paper_positions,
    fetch_opportunity_snapshots,
    insert_paper_position,
    insert_paper_position_event,
    paper_position_report as _repo_report,
    update_paper_position,
)
from funding_sim_lab.storage.schema import init_db


# ---------------------------------------------------------------------------
# Entry rules
# ---------------------------------------------------------------------------

# Which tiers are allowed to open by default
DEFAULT_ALLOWED_TIERS: frozenset[str] = frozenset({"A", "B"})


def _allowed(tier: str, allowed_tiers: Sequence[str]) -> bool:
    return tier in allowed_tiers


# ---------------------------------------------------------------------------
# open_paper_position
# ---------------------------------------------------------------------------


def open_paper_position(
    db_url: str,
    opportunity_row: dict,
    run_id: str | None = None,
    notional: float = 5000.0,
    planned_holding_cycles: int = 1,
    allowed_tiers: Sequence[str] = ("A", "B"),
) -> dict | None:
    """Create one paper position from an opportunity snapshot.

    Returns the created position dict, or ``None`` if the tier does not
    qualify or depth is not feasible.
    """
    init_db(db_url)

    tier = opportunity_row.get("quality_tier", "none")
    if not _allowed(tier, allowed_tiers):
        return None
    if not opportunity_row.get("depth_feasible", False):
        return None

    if run_id is None:
        run_id = str(uuid.uuid4())

    opened_at = datetime.now(timezone.utc).isoformat()

    # Derive expected next funding time from entry context if available
    ctx: dict = {}
    try:
        ctx = json.loads(opportunity_row.get("raw_context_json") or "{}")
    except Exception:
        pass

    funding_interval_hours = int(ctx.get("funding_interval_hours") or 8)

    # Expected next funding = opened_at + funding_interval_hours
    opened_dt = datetime.fromisoformat(opened_at)
    expected_next = (opened_dt + timedelta(hours=funding_interval_hours)).isoformat()

    row = {
        "run_id": run_id,
        "opened_at": opened_at,
        "closed_at": None,
        "canonical_symbol": opportunity_row["canonical_symbol"],
        "long_exchange": opportunity_row["long_exchange"],
        "short_exchange": opportunity_row["short_exchange"],
        "entry_notional": notional,
        "entry_quality_tier": tier,
        "entry_depth_adjusted_pnl_bps": opportunity_row.get("depth_adjusted_pnl_bps"),
        "entry_funding_edge_bps": opportunity_row.get("funding_edge_bps"),
        "entry_total_cost_bps": opportunity_row.get("total_entry_cost_bps"),
        "entry_context_json": opportunity_row.get("raw_context_json") or "{}",
        "status": "open",
        "planned_holding_cycles": planned_holding_cycles,
        "actual_holding_cycles": None,
        "realized_funding_pnl_bps": None,
        "realized_exit_cost_bps": None,
        "realized_net_pnl_bps": None,
        "close_reason": None,
        "long_funding_rate_at_open": ctx.get("long_funding_rate"),
        "short_funding_rate_at_open": ctx.get("short_funding_rate"),
        "funding_interval_hours": funding_interval_hours,
        "expected_next_funding_at": expected_next,
        "opportunity_snapshot_id": opportunity_row.get("id"),
    }

    position_id = insert_paper_position(db_url, row)

    insert_paper_position_event(db_url, {
        "position_id": position_id,
        "ts": opened_at,
        "event_type": "opened",
        "details_json": json.dumps({
            "tier": tier,
            "entry_depth_adjusted_pnl_bps": row["entry_depth_adjusted_pnl_bps"],
            "entry_funding_edge_bps": row["entry_funding_edge_bps"],
            "entry_total_cost_bps": row["entry_total_cost_bps"],
        }),
    })

    return {"id": position_id, **row}


# ---------------------------------------------------------------------------
# close_paper_position
# ---------------------------------------------------------------------------


def close_paper_position(
    db_url: str,
    position: dict,
    close_reason: str = "funding_settled",
    actual_holding_cycles: int | None = None,
    override_funding_pnl_bps: float | None = None,
) -> dict:
    """Close an open paper position and compute realised PnL.

    PnL model (first version — symmetric cost, no separate exit depth fetch)
    -----------------------------------------------------------------------
    realized_funding_pnl_bps:
        If ``override_funding_pnl_bps`` is given, use it directly.
        Otherwise: ``funding_edge_bps × actual_holding_cycles``
        Falls back to ``entry_depth_adjusted_pnl_bps`` if no edge stored.

    realized_exit_cost_bps:
        Mirror of ``entry_total_cost_bps`` (same spread + slippage assumed
        on exit).

    realized_net_pnl_bps:
        ``realized_funding_pnl_bps − realized_exit_cost_bps``
    """
    init_db(db_url)
    holding = actual_holding_cycles if actual_holding_cycles is not None else 1

    edge = position.get("entry_funding_edge_bps")
    entry_cost = position.get("entry_total_cost_bps") or 0.0

    if override_funding_pnl_bps is not None:
        funding_pnl = override_funding_pnl_bps
    elif edge is not None:
        funding_pnl = round(float(edge) * holding, 6)
    else:
        # No edge info — fall back to depth_adjusted_pnl as proxy
        funding_pnl = round(
            float(position.get("entry_depth_adjusted_pnl_bps") or 0.0), 6
        )

    exit_cost = round(float(entry_cost), 6)
    net_pnl = round(funding_pnl - exit_cost, 6)

    closed_at = datetime.now(timezone.utc).isoformat()
    updates = {
        "status": "closed",
        "closed_at": closed_at,
        "actual_holding_cycles": holding,
        "realized_funding_pnl_bps": funding_pnl,
        "realized_exit_cost_bps": exit_cost,
        "realized_net_pnl_bps": net_pnl,
        "close_reason": close_reason,
    }
    update_paper_position(db_url, position["id"], updates)

    insert_paper_position_event(db_url, {
        "position_id": position["id"],
        "ts": closed_at,
        "event_type": "closed",
        "details_json": json.dumps({
            "close_reason": close_reason,
            "realized_funding_pnl_bps": funding_pnl,
            "realized_exit_cost_bps": exit_cost,
            "realized_net_pnl_bps": net_pnl,
            "actual_holding_cycles": holding,
        }),
    })

    return {**position, **updates}


# ---------------------------------------------------------------------------
# advance_paper_positions
# ---------------------------------------------------------------------------


def advance_paper_positions(
    db_url: str,
    now: datetime | None = None,
) -> dict:
    """Inspect all open positions.

    For each one:
    - If ``expected_next_funding_at`` ≤ now → close with reason
      ``funding_settled`` and record a ``funding_settled`` event first.
    - Otherwise → leave open, record nothing.

    Parameters
    ----------
    now:
        Override "current time" for deterministic testing.

    Returns
    -------
    dict  ``{checked, closed, still_open}``
    """
    init_db(db_url)
    if now is None:
        now = datetime.now(timezone.utc)

    positions = fetch_open_paper_positions(db_url)
    closed_count = 0
    still_open = 0

    for pos in positions:
        next_ts = pos.get("expected_next_funding_at")
        if next_ts is None:
            still_open += 1
            continue
        try:
            next_dt = datetime.fromisoformat(next_ts)
        except ValueError:
            still_open += 1
            continue
        # Ensure tz-aware comparison
        if next_dt.tzinfo is None:
            next_dt = next_dt.replace(tzinfo=timezone.utc)

        if now >= next_dt:
            # Emit funding_settled event first
            insert_paper_position_event(db_url, {
                "position_id": pos["id"],
                "ts": now.isoformat(),
                "event_type": "funding_settled",
                "details_json": json.dumps({
                    "settled_at": now.isoformat(),
                    "expected_next_funding_at": next_ts,
                }),
            })
            close_paper_position(db_url, pos, close_reason="funding_settled")
            closed_count += 1
        else:
            still_open += 1

    return {
        "checked": len(positions),
        "closed": closed_count,
        "still_open": still_open,
    }


# ---------------------------------------------------------------------------
# open_from_opportunity_snapshots
# ---------------------------------------------------------------------------


def open_from_opportunity_snapshots(
    db_url: str,
    symbols: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
    allowed_tiers: Sequence[str] = ("A", "B"),
    notional: float = 5000.0,
    planned_holding_cycles: int = 1,
    run_id: str | None = None,
    limit_per_combo: int = 1,
    max_open_positions: int | None = None,
    min_depth_adjusted_pnl_bps: float | None = None,
) -> dict:
    """Read the latest opportunity snapshots and open paper positions where eligible.

    For each (symbol, long_ex, short_ex) combo satisfying the filter:
      - Fetches up to ``limit_per_combo`` recent snapshots.
      - Opens a position for the most recent qualifying row.

    Risk controls (first version):
      - ``max_open_positions``: global cap on concurrent open positions.
      - ``min_depth_adjusted_pnl_bps``: minimum depth-adjusted PnL threshold.
      - Cooldown: if the combo already has an open position, skip it.

    Returns ``{opened, skipped_tier, skipped_infeasible, skipped_cooldown,
               skipped_max_positions, skipped_min_pnl, position_ids}``.
    """
    init_db(db_url)
    if run_id is None:
        run_id = str(uuid.uuid4())

    sym_filter = [s.upper() for s in symbols] if symbols else None
    opened: list[int] = []
    skipped_tier = 0
    skipped_infeasible = 0
    skipped_cooldown = 0
    skipped_max_positions = 0
    skipped_min_pnl = 0

    # Build a set of combos that already have an open position (cooldown)
    existing_open = fetch_open_paper_positions(db_url)
    open_combos: set[tuple[str, str, str]] = {
        (p["canonical_symbol"], p["long_exchange"], p["short_exchange"])
        for p in existing_open
    }
    current_open_count = len(existing_open)

    # Collect candidate snapshots
    snap_rows = fetch_opportunity_snapshots(db_url, limit=500)

    # Group by combo, pick most recent per combo
    seen: set[tuple[str, str, str]] = set()
    for snap in snap_rows:
        sym = snap["canonical_symbol"]
        le = snap["long_exchange"]
        se = snap["short_exchange"]
        key = (sym, le, se)

        if key in seen:
            continue

        # Apply symbol filter
        if sym_filter and sym not in sym_filter:
            continue

        # Apply pair filter
        if pairs:
            if (le, se) not in pairs:
                continue

        seen.add(key)

        tier = snap.get("quality_tier", "none")
        feasible = snap.get("depth_feasible", False)

        if not feasible:
            skipped_infeasible += 1
            continue
        if not _allowed(tier, allowed_tiers):
            skipped_tier += 1
            continue

        # Cooldown: skip if combo already has open position
        if key in open_combos:
            skipped_cooldown += 1
            continue

        # min_depth_adjusted_pnl_bps filter
        if min_depth_adjusted_pnl_bps is not None:
            pnl = snap.get("depth_adjusted_pnl_bps")
            if pnl is None or float(pnl) < min_depth_adjusted_pnl_bps:
                skipped_min_pnl += 1
                continue

        # max_open_positions global cap
        if max_open_positions is not None and current_open_count >= max_open_positions:
            skipped_max_positions += 1
            continue

        pos = open_paper_position(
            db_url=db_url,
            opportunity_row=snap,
            run_id=run_id,
            notional=notional,
            planned_holding_cycles=planned_holding_cycles,
            allowed_tiers=allowed_tiers,
        )
        if pos is not None:
            opened.append(pos["id"])
            open_combos.add(key)
            current_open_count += 1

    return {
        "run_id": run_id,
        "opened": len(opened),
        "skipped_tier": skipped_tier,
        "skipped_infeasible": skipped_infeasible,
        "skipped_cooldown": skipped_cooldown,
        "skipped_max_positions": skipped_max_positions,
        "skipped_min_pnl": skipped_min_pnl,
        "position_ids": opened,
    }


# ---------------------------------------------------------------------------
# paper_position_report  (thin wrapper)
# ---------------------------------------------------------------------------


def paper_position_report(
    db_url: str,
    symbol: str | None = None,
    pair: str | None = None,
) -> dict:
    """Return aggregate PnL report — delegates to repository."""
    init_db(db_url)
    return _repo_report(db_url, symbol=symbol, pair=pair)
