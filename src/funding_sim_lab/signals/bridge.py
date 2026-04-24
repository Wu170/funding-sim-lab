"""Signal bridge — converts qualifying opportunity snapshots into signal events
and fans them out to one or more sinks.

Sinks
-----
- **db**: persist to ``signal_events`` table via the repository layer.
- **stdout**: print JSON to stdout.
- **webhook**: HTTP POST to a user-supplied URL.  Failures are caught and
  recorded as ``delivery_status=failed``; they never abort the main flow.

Signal trigger rules (first version)
--------------------------------------
  Tier A:   quality_tier == "A"  AND  depth_feasible  AND  depth_adjusted_pnl_bps >= 100
  Tier B:   quality_tier == "B"  AND  depth_feasible  AND  depth_adjusted_pnl_bps >= 25

Cooldown
--------
Within a single ``emit_signals`` call a combo that already produced a signal is
NOT re-signalled.  Across calls, ``already_open`` logic (optional) suppresses
signals when an open paper position exists for the combo.

Paper position linking
----------------------
When ``paper_position_id`` is supplied for a signal (by the caller), the
``signal_events`` row is updated with the link so that later analysis can
correlate signal quality with realised PnL.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Callable, Sequence

from funding_sim_lab.storage.repository import (
    fetch_open_paper_positions,
    fetch_signal_events,
    insert_signal_event,
    update_signal_event,
)
from funding_sim_lab.storage.schema import init_db


# ---------------------------------------------------------------------------
# Signal classification
# ---------------------------------------------------------------------------

_TIER_RULES: dict[str, tuple[str, float]] = {
    "A": ("tier_a_opportunity", 100.0),
    "B": ("tier_b_opportunity", 25.0),
}


def classify_signal(opportunity: dict) -> tuple[str | None, str | None]:
    """Return (signal_type, signal_reason) or (None, None) if no signal fires.

    Parameters
    ----------
    opportunity:
        A dict with at least ``quality_tier``, ``depth_feasible``,
        ``depth_adjusted_pnl_bps``.
    """
    tier = opportunity.get("quality_tier", "none")
    feasible = bool(opportunity.get("depth_feasible", False))
    pnl = opportunity.get("depth_adjusted_pnl_bps")

    if not feasible:
        return None, None
    if tier not in _TIER_RULES:
        return None, None

    signal_type, threshold = _TIER_RULES[tier]
    if pnl is None or float(pnl) < threshold:
        return None, None

    reason = (
        f"tier={tier} depth_adjusted_pnl={pnl:.2f}bps "
        f"(threshold={threshold}bps) feasible=True"
    )
    return signal_type, reason


# ---------------------------------------------------------------------------
# Sink implementations
# ---------------------------------------------------------------------------


def _sink_stdout(signal: dict) -> str:
    """Print the signal as JSON and return 'delivered'."""
    print(json.dumps(signal, ensure_ascii=False))
    return "delivered"


def _sink_db(db_url: str, signal: dict) -> tuple[str, int | None]:
    """Persist the signal to the DB; returns (status, signal_id)."""
    row = {k: v for k, v in signal.items() if k != "id"}
    sid = insert_signal_event(db_url, row)
    return "delivered", sid


def _sink_webhook(url: str, signal: dict, timeout: float = 5.0) -> str:
    """POST the signal payload to ``url``; return 'delivered' or 'failed'.

    Never raises — errors are caught so the main flow is not interrupted.
    """
    try:
        import urllib.request

        payload = json.dumps(signal, ensure_ascii=False).encode()
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            _ = resp.read()
        return "delivered"
    except Exception:
        return "failed"


# ---------------------------------------------------------------------------
# Core emit function
# ---------------------------------------------------------------------------


def emit_signals(
    db_url: str,
    opportunities: list[dict],
    sinks: Sequence[str] = ("db", "stdout"),
    webhook_url: str | None = None,
    source_run_id: str | None = None,
    allowed_tiers: Sequence[str] = ("A", "B"),
    skip_if_open_position: bool = False,
    cooldown_combos: set[tuple[str, str, str]] | None = None,
) -> list[dict]:
    """Evaluate ``opportunities`` and fan out qualifying signals to ``sinks``.

    Parameters
    ----------
    sinks:
        Any subset of ``{"db", "stdout", "webhook"}``.
    webhook_url:
        Required when ``"webhook"`` is in ``sinks``.
    skip_if_open_position:
        When True, any combo that currently has an open paper position is
        emitted with ``delivery_status=skipped`` instead.
    cooldown_combos:
        Set of (symbol, long_ex, short_ex) tuples already signalled in the
        current batch.  Updated in-place as signals are emitted.

    Returns
    -------
    list[dict]  Each emitted signal (whether delivered, skipped, or failed).
    """
    init_db(db_url)

    if source_run_id is None:
        source_run_id = str(uuid.uuid4())
    if cooldown_combos is None:
        cooldown_combos = set()

    # Build open-position set if needed
    open_combos: set[tuple[str, str, str]] = set()
    if skip_if_open_position:
        for pos in fetch_open_paper_positions(db_url):
            open_combos.add(
                (pos["canonical_symbol"], pos["long_exchange"], pos["short_exchange"])
            )

    ts_now = datetime.now(timezone.utc).isoformat()
    emitted: list[dict] = []

    for opp in opportunities:
        tier = opp.get("quality_tier", "none")
        if tier not in allowed_tiers:
            continue

        signal_type, signal_reason = classify_signal(opp)
        if signal_type is None:
            continue

        sym = opp["canonical_symbol"]
        le = opp["long_exchange"]
        se = opp["short_exchange"]
        combo = (sym, le, se)

        # Cooldown within batch
        if combo in cooldown_combos:
            continue
        cooldown_combos.add(combo)

        # Expected next funding
        ctx: dict = {}
        try:
            ctx = json.loads(opp.get("raw_context_json") or "{}")
        except Exception:
            pass
        funding_interval = int(ctx.get("funding_interval_hours") or 8)
        expected_next = (
            datetime.fromisoformat(ts_now)
            + timedelta(hours=funding_interval)
        ).isoformat()

        delivery_status = "pending"
        if skip_if_open_position and combo in open_combos:
            delivery_status = "skipped"

        signal = {
            "ts": ts_now,
            "source_run_id": source_run_id,
            "canonical_symbol": sym,
            "long_exchange": le,
            "short_exchange": se,
            "quality_tier": tier,
            "funding_edge_bps": opp.get("funding_edge_bps"),
            "depth_adjusted_pnl_bps": opp.get("depth_adjusted_pnl_bps"),
            "total_entry_cost_bps": opp.get("total_entry_cost_bps"),
            "notional": opp.get("notional"),
            "depth_feasible": bool(opp.get("depth_feasible", True)),
            "expected_next_funding_at": expected_next,
            "signal_type": signal_type,
            "signal_reason": signal_reason,
            "delivery_status": delivery_status,
            "sinks_json": json.dumps(list(sinks)),
            "paper_position_id": None,
            "payload_json": opp.get("raw_context_json") or "{}",
        }

        signal_id: int | None = None
        sinks_done: list[str] = []

        if delivery_status == "skipped":
            # Still persist to DB for audit trail, but mark as skipped
            if "db" in sinks:
                _, signal_id = _sink_db(db_url, signal)
                sinks_done.append("db:skipped")
        else:
            # Fan out to each sink
            final_status = "delivered"
            for sink in sinks:
                if sink == "db":
                    status, signal_id = _sink_db(db_url, signal)
                    sinks_done.append(f"db:{status}")
                elif sink == "stdout":
                    status = _sink_stdout(signal)
                    sinks_done.append(f"stdout:{status}")
                elif sink == "webhook":
                    if webhook_url:
                        status = _sink_webhook(webhook_url, signal)
                        sinks_done.append(f"webhook:{status}")
                        if status == "failed":
                            final_status = "failed"
                    else:
                        sinks_done.append("webhook:skipped_no_url")

            # Update DB delivery_status if we wrote there and had a failure
            if "db" in sinks and signal_id is not None and final_status != "delivered":
                update_signal_event(
                    db_url, signal_id,
                    {"delivery_status": final_status,
                     "sinks_json": json.dumps(sinks_done)},
                )
            elif "db" in sinks and signal_id is not None:
                update_signal_event(
                    db_url, signal_id,
                    {"delivery_status": "delivered",
                     "sinks_json": json.dumps(sinks_done)},
                )

        signal["_signal_id"] = signal_id
        signal["_sinks_done"] = sinks_done
        emitted.append(signal)

    return emitted


# ---------------------------------------------------------------------------
# Link a signal to a paper position after the fact
# ---------------------------------------------------------------------------


def link_signal_to_paper_position(
    db_url: str, signal_id: int, paper_position_id: int
) -> None:
    """Update signal_events.paper_position_id for post-open correlation."""
    update_signal_event(db_url, signal_id, {"paper_position_id": paper_position_id})


# ---------------------------------------------------------------------------
# emit_signals_once  — one-shot: monitor → classify → emit
# ---------------------------------------------------------------------------


def emit_signals_once(
    db_url: str,
    symbols: list[str],
    pairs: list[tuple[str, str]],
    allowed_tiers: Sequence[str] = ("A", "B"),
    notional: float = 5000.0,
    levels: int = 15,
    sinks: Sequence[str] = ("db", "stdout"),
    webhook_url: str | None = None,
    connectors: dict | None = None,
    skip_if_open_position: bool = False,
) -> dict:
    """Run one monitor iteration and emit signals for qualifying opportunities.

    Returns summary: ``{run_id, emitted, tier_a, tier_b, skipped, signals}``.
    """
    from funding_sim_lab.monitor.shortlist import run_monitor_iteration

    run_id = str(uuid.uuid4())
    monitor_result = run_monitor_iteration(
        db_url=db_url,
        symbols=symbols,
        pairs=pairs,
        notional=notional,
        levels=levels,
        run_id=run_id,
        connectors=connectors,
    )

    # Collect qualifying results from monitor
    results = monitor_result.get("results", [])
    # Also pull latest snapshots from DB for this run to get full rows
    from funding_sim_lab.storage.repository import fetch_opportunity_snapshots
    latest_snaps = fetch_opportunity_snapshots(db_url, limit=500)
    # pick most recent per combo (snapshots ordered newest-first)
    seen: set[tuple[str, str, str]] = set()
    candidates: list[dict] = []
    for snap in latest_snaps:
        key = (snap["canonical_symbol"], snap["long_exchange"], snap["short_exchange"])
        if key in seen:
            continue
        seen.add(key)
        # Apply symbol/pair filters
        if snap["canonical_symbol"] not in [s.upper() for s in symbols]:
            continue
        if pairs and (snap["long_exchange"], snap["short_exchange"]) not in pairs:
            continue
        candidates.append(snap)

    cooldown: set[tuple[str, str, str]] = set()
    emitted = emit_signals(
        db_url=db_url,
        opportunities=candidates,
        sinks=sinks,
        webhook_url=webhook_url,
        source_run_id=run_id,
        allowed_tiers=allowed_tiers,
        skip_if_open_position=skip_if_open_position,
        cooldown_combos=cooldown,
    )

    tier_a = sum(1 for s in emitted if s.get("signal_type") == "tier_a_opportunity")
    tier_b = sum(1 for s in emitted if s.get("signal_type") == "tier_b_opportunity")
    skipped = sum(1 for s in emitted if s.get("delivery_status") == "skipped")

    return {
        "run_id": run_id,
        "emitted": len(emitted),
        "tier_a": tier_a,
        "tier_b": tier_b,
        "skipped": skipped,
        "monitor_combos_evaluated": monitor_result.get("combos_evaluated", 0),
        "monitor_combos_feasible": monitor_result.get("combos_feasible", 0),
        "signals": [
            {k: v for k, v in s.items() if not k.startswith("_")}
            for s in emitted
        ],
    }


# ---------------------------------------------------------------------------
# run_signal_bridge — continuous loop
# ---------------------------------------------------------------------------


def run_signal_bridge(
    db_url: str,
    symbols: list[str],
    pairs: list[tuple[str, str]],
    allowed_tiers: Sequence[str] = ("A", "B"),
    notional: float = 5000.0,
    levels: int = 15,
    poll_seconds: float = 30.0,
    iterations: int = 100,
    cooldown_seconds: float = 0.0,
    sinks: Sequence[str] = ("db", "stdout"),
    webhook_url: str | None = None,
    connectors: dict | None = None,
    on_iteration: object | None = None,
) -> list[dict]:
    """Run ``iterations`` passes of emit_signals_once.

    ``cooldown_seconds`` is kept for API compatibility but the per-batch
    cooldown (same combo not re-signalled within one call) is always active.
    Between batches the full combo set resets so fresh data can re-signal.

    Returns list of per-iteration summary dicts.
    """
    import time

    init_db(db_url)
    summaries: list[dict] = []

    for i in range(iterations):
        result = emit_signals_once(
            db_url=db_url,
            symbols=symbols,
            pairs=pairs,
            allowed_tiers=allowed_tiers,
            notional=notional,
            levels=levels,
            sinks=sinks,
            webhook_url=webhook_url,
            connectors=connectors,
        )
        result["iteration"] = i + 1
        summaries.append(result)
        if on_iteration is not None:
            on_iteration(result)
        if i < iterations - 1 and poll_seconds > 0:
            time.sleep(poll_seconds)

    return summaries
