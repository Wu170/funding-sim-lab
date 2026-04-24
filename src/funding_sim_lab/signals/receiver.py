"""Signal receiver / manual approval layer.

This module sits between signal emission (bridge.py) and any downstream
execution.  It enforces a human-in-the-loop gate:

  emit_signals  →  create_decision("new")
                →  operator: ack / approve / reject
                →  (future) executor reads "approved" decisions

Priority rules (first version)
--------------------------------
- WIFUSDT, DOTUSDT  — auto-recommend approve when tier A/B + depth_feasible
- 0GUSDT            — demote to "needs review"
- All others follow generic classify_decision logic

Statuses
---------
  new          — just created, no human action yet
  acknowledged — operator has seen it
  approved     — operator cleared it for execution
  rejected     — operator blocked it
  executed     — downstream executor consumed it
  expired      — deadline passed without action
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

from funding_sim_lab.storage.repository import (
    fetch_pending_signal_decisions,
    fetch_signal_decisions,
    fetch_signal_events,
    get_latest_signal_decision,
    insert_signal_decision,
    update_signal_decision,
)
from funding_sim_lab.storage.schema import init_db

# ---------------------------------------------------------------------------
# Priority symbols (configurable)
# ---------------------------------------------------------------------------

_PRIORITY_SYMBOLS = {"WIFUSDT", "DOTUSDT"}
_WATCHLIST_SYMBOLS = {"0GUSDT"}

# ---------------------------------------------------------------------------
# Decision creation
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_decision_for_signal(
    db_url: str,
    signal_event_id: int,
    operator: str = "system",
    reason: str | None = None,
) -> int:
    """Create a new ``new`` decision for the given signal; return decision id.

    If a decision already exists for this signal (any status), a new row is
    still inserted so the full audit trail is preserved.
    """
    init_db(db_url)
    ts = _now_iso()
    row = {
        "signal_event_id": signal_event_id,
        "decision_status": "new",
        "decision_reason": reason,
        "operator": operator,
        "created_at": ts,
        "updated_at": ts,
    }
    return insert_signal_decision(db_url, row)


def auto_create_decisions(
    db_url: str,
    signal_ids: list[int] | None = None,
    operator: str = "system",
) -> list[int]:
    """Create ``new`` decision rows for signals that don't yet have one.

    When ``signal_ids`` is None all signals without any decision are processed.
    Returns list of newly created decision ids.
    """
    init_db(db_url)

    # Fetch all existing decisions to know which signals already have one
    all_decs = fetch_signal_decisions(db_url, limit=50000)
    already_decided: set[int] = {d["signal_event_id"] for d in all_decs}

    if signal_ids is None:
        all_signals = fetch_signal_events(db_url, limit=10000)
        signal_ids = [s["id"] for s in all_signals if s["id"] not in already_decided]
    else:
        signal_ids = [sid for sid in signal_ids if sid not in already_decided]

    created: list[int] = []
    for sid in signal_ids:
        did = create_decision_for_signal(db_url, sid, operator=operator)
        created.append(did)
    return created


# ---------------------------------------------------------------------------
# Transition helpers
# ---------------------------------------------------------------------------


def _transition(
    db_url: str,
    signal_id: int,
    new_status: str,
    operator: str,
    reason: str | None,
    allowed_from: set[str],
) -> dict:
    """Internal helper: transition latest decision for signal to new_status.

    Creates a new decision row so the history is immutable.
    Returns the created decision dict.
    """
    init_db(db_url)
    existing = get_latest_signal_decision(db_url, signal_id)
    if existing is not None and existing["decision_status"] not in allowed_from:
        raise ValueError(
            f"Cannot transition signal {signal_id} "
            f"from {existing['decision_status']!r} to {new_status!r}."
        )
    ts = _now_iso()
    row = {
        "signal_event_id": signal_id,
        "decision_status": new_status,
        "decision_reason": reason,
        "operator": operator,
        "created_at": ts,
        "updated_at": ts,
    }
    did = insert_signal_decision(db_url, row)
    row["id"] = did
    return row


def acknowledge_signal(
    db_url: str,
    signal_id: int,
    operator: str = "operator",
    reason: str | None = None,
) -> dict:
    """Mark a signal as acknowledged (operator has seen it)."""
    return _transition(
        db_url, signal_id, "acknowledged", operator, reason,
        allowed_from={"new", "acknowledged"},
    )


def approve_signal(
    db_url: str,
    signal_id: int,
    operator: str = "operator",
    reason: str | None = None,
) -> dict:
    """Approve a signal for potential execution."""
    return _transition(
        db_url, signal_id, "approved", operator, reason,
        allowed_from={"new", "acknowledged", "approved"},
    )


def reject_signal(
    db_url: str,
    signal_id: int,
    operator: str = "operator",
    reason: str | None = None,
) -> dict:
    """Reject a signal — it will not proceed to execution."""
    return _transition(
        db_url, signal_id, "rejected", operator, reason,
        allowed_from={"new", "acknowledged", "approved", "rejected"},
    )


def expire_signal(
    db_url: str,
    signal_id: int,
    operator: str = "system",
    reason: str | None = None,
) -> dict:
    """Mark a signal as expired (deadline passed)."""
    return _transition(
        db_url, signal_id, "expired", operator, reason,
        allowed_from={"new", "acknowledged"},
    )


# ---------------------------------------------------------------------------
# Recommendation helper (first-version human-approval rules)
# ---------------------------------------------------------------------------


def recommend_decision(signal: dict) -> str:
    """Return 'approve' or 'needs_review' based on priority rules.

    Rules:
    - Priority symbols (WIFUSDT, DOTUSDT) + tier A/B + feasible + pnl >= 25 → approve
    - Everything else → needs_review
    """
    sym = signal.get("canonical_symbol", "")
    tier = signal.get("quality_tier", "none")
    feasible = bool(signal.get("depth_feasible", False))
    pnl = float(signal.get("depth_adjusted_pnl_bps") or 0)

    if sym in _PRIORITY_SYMBOLS and tier in ("A", "B") and feasible and pnl >= 25:
        return "approve"
    return "needs_review"


# ---------------------------------------------------------------------------
# consume_from_db — DB-pull consumer
# ---------------------------------------------------------------------------


def consume_from_db(
    db_url: str,
    operator: str = "system",
    auto_create: bool = True,
) -> dict:
    """Pull newly emitted signals from the DB and create decision records.

    Returns a summary of how many decisions were created.
    """
    init_db(db_url)
    created_ids: list[int] = []
    if auto_create:
        created_ids = auto_create_decisions(db_url, operator=operator)
    return {
        "operator": operator,
        "decisions_created": len(created_ids),
        "decision_ids": created_ids,
    }
