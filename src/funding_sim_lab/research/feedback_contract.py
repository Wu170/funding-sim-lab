"""Independent research-only consumer for funding-rate CandidateEvidence v1.

This code does not read exchanges, databases, or order/approval systems.
The only emitted result is an insufficient-data research observation.
A JSON SHA256 checksum detects changed payload bytes after canonicalization;
it is NOT an authenticated exchange signature or a trust grant.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping

EVIDENCE_SCHEMA = "candidate_evidence_v1"
FEEDBACK_SCHEMA = "research_feedback_v1"
MAX_AGE_MS = 15 * 60 * 1000
_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_EVIDENCE_KEYS = {"schema", "research_only", "ready_for_trading", "identity",
                  "provenance", "position", "settlements", "evidence_sha256"}
_IDENTITY_KEYS = {"candidate_id", "candidate_id_kind", "fingerprint",
                  "canonical_symbol", "short_exchange", "long_exchange",
                  "short_native_contract_id", "long_native_contract_id"}
_PROVENANCE_KEYS = {"refresh_batch_id", "source_generated_at_ms",
                    "funding_rate_sha", "sim_lab_sha", "source_capture_verified"}
_POSITION_KEYS = {"notional_per_leg_usdt", "quantity_units"}
_EVENT_KEYS = {"next_settlement_time_ms", "interval_hours", "rate_decimal_fraction",
               "rate_kind", "rate_source_field", "schedule_independently_verified"}
_QUANTITY_KEYS = {"unit", "source", "contract_multiplier"}
_VENUES = {"binance", "okx", "bitunix"}


class InvalidResearchEvidence(ValueError):
    pass


def _check(ok: bool, code: str) -> None:
    if not ok:
        raise InvalidResearchEvidence(code)


def _json_hash(payload: Mapping[str, Any]) -> str:
    try:
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True,
            allow_nan=False, separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise InvalidResearchEvidence("MALFORMED_JSON_EVIDENCE") from exc
    return hashlib.sha256(encoded).hexdigest()


def _finite(value: Any, low: float, high: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return False
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return False
    return math.isfinite(number) and low <= number <= high


def _ms(value: Any) -> bool:
    return (type(value) is int and 1_600_000_000_000
            <= value <= 4_000_000_000_000)


def _filled(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value.strip()) <= 160


def validate_candidate_evidence(payload: Mapping[str, Any], *, now_ms: int) -> dict:
    """Strictly verify evidence identity/shape/freshness, never make forecasts."""
    _check(isinstance(payload, Mapping) and set(payload) == _EVIDENCE_KEYS,
           "EVIDENCE_SHAPE")
    _check(payload["schema"] == EVIDENCE_SCHEMA
           and payload["research_only"] is True
           and payload["ready_for_trading"] is False, "EVIDENCE_BOUNDARY")
    digest = payload["evidence_sha256"]
    _check(isinstance(digest, str) and _HEX64.fullmatch(digest) is not None
           and _json_hash({k: v for k, v in payload.items()
                           if k != "evidence_sha256"}) == digest,
           "EVIDENCE_DIGEST_MISMATCH")
    identity, provenance, position = (
        payload["identity"], payload["provenance"], payload["position"])
    _check(isinstance(identity, dict) and set(identity) == _IDENTITY_KEYS,
           "IDENTITY_SHAPE")
    _check(isinstance(provenance, dict) and set(provenance) == _PROVENANCE_KEYS,
           "PROVENANCE_SHAPE")
    _check(isinstance(position, dict) and set(position) == _POSITION_KEYS,
           "POSITION_SHAPE")
    _check(_filled(identity["candidate_id"])
           and identity["candidate_id"].startswith("research:")
           and identity["candidate_id_kind"] == "derived_research_only_not_trade_id"
           and isinstance(identity["fingerprint"], str)
           and _HEX64.fullmatch(identity["fingerprint"]) is not None
           and _filled(identity["canonical_symbol"])
           and all(_filled(identity[s + "_native_contract_id"])
                   for s in ("short", "long")), "IDENTITY_NOT_VERIFIED")
    venues = {side: identity[side + "_exchange"] for side in ("short", "long")}
    _check(all(isinstance(venue, str) and venue in _VENUES
               for venue in venues.values())
           and venues["short"] != venues["long"], "INVALID_DIRECTION")
    _check(_filled(provenance["refresh_batch_id"])
           and provenance["source_capture_verified"] is True
           and all(isinstance(provenance[field], str)
                   and _HEX40.fullmatch(provenance[field]) is not None
                   for field in ("funding_rate_sha", "sim_lab_sha")),
           "UNPINNED_SOURCE")
    asof = provenance["source_generated_at_ms"]
    _check(_ms(now_ms) and _ms(asof) and 0 <= now_ms - asof <= MAX_AGE_MS,
           "STALE_OR_FUTURE_SOURCE")
    _check(_finite(position["notional_per_leg_usdt"], 0.000001, 10_000_000),
           "INVALID_NOTIONAL")
    quantities = position["quantity_units"]
    _check(isinstance(quantities, dict) and set(quantities) == {"short", "long"},
           "MISSING_QUANTITY_UNITS")
    for side in ("short", "long"):
        q = quantities[side]
        _check(isinstance(q, dict) and set(q) == _QUANTITY_KEYS,
               "QUANTITY_SHAPE_" + side)
        _check(q["unit"] in ("contracts", "base_asset")
               and _filled(q["source"])
               and q["source"].lower() not in ("unknown", "fallback",
                                               "assumed", "synthetic")
               and _finite(q["contract_multiplier"], 0.000000000001, 1_000_000),
               "UNVERIFIED_QUANTITY_" + side)
    events = payload["settlements"]
    _check(isinstance(events, dict) and set(events) == {"short", "long"},
           "EVENTS_SHAPE")
    for side in ("short", "long"):
        event = events[side]
        _check(isinstance(event, dict) and set(event) == _EVENT_KEYS,
               "EVENT_SHAPE_" + side)
        _check(_ms(event["next_settlement_time_ms"])
               and event["next_settlement_time_ms"] > asof
               and _finite(event["interval_hours"], 0.000001, 24)
               and _finite(event["rate_decimal_fraction"], -0.05, 0.05)
               and event["rate_kind"] in ("forecast_unverified",
                                         "current_indicative")
               and _filled(event["rate_source_field"])
               and event["schedule_independently_verified"] is False,
               "UNVERIFIED_EVENT_" + side)
    # Bind derived identity to all actual sources, direction and units.
    # A resealed JSON envelope with altered native IDs is still invalid.
    seed = {
        "symbol": identity["canonical_symbol"],
        "short_exchange": venues["short"],
        "long_exchange": venues["long"],
        "batch": provenance["refresh_batch_id"],
    }
    fingerprint = _json_hash({
        **seed,
        "native": {
            "short": identity["short_native_contract_id"],
            "long": identity["long_native_contract_id"],
        },
        "settlements": events,
        "quantity_units": quantities,
        "notional_usdt": position["notional_per_leg_usdt"],
    })
    _check(identity["candidate_id"] == "research:" + _json_hash(seed)[:24]
           and identity["fingerprint"] == fingerprint,
           "RESEALED_IDENTITY_FINGERPRINT_MISMATCH")
    # Return a deep-copy projection, not an alias to mutable input.
    return json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False))


def build_research_feedback(payload: Mapping[str, Any], *, created_at_ms: int) -> dict:
    """No simulated performance or score: v1 is a safe protocol handshake."""
    ev = validate_candidate_evidence(payload, now_ms=created_at_ms)
    analysis = {
        "status": "insufficient_data",
        "historical_samples": 0,
        "oos_validated": False,
        "risk_score": None,
        "missing_reasons": [
            "INDEPENDENT_SETTLEMENT_HISTORY_NOT_ATTESTED",
            "ROUND_TRIP_FEES_AND_FILLS_NOT_ATTESTED",
            "PURGED_OUT_OF_SAMPLE_NOT_ATTESTED",
        ],
    }
    result = {
        "schema": FEEDBACK_SCHEMA, "research_only": True,
        "ready_for_trading": False,
        "identity": ev["identity"],
        "provenance": ev["provenance"],
        "evidence_sha256": ev["evidence_sha256"],
        "created_at_ms": created_at_ms,
        "analysis": analysis,
    }
    result["feedback_sha256"] = _json_hash(result)
    return result
