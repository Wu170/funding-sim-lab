"""Standalone research-feedback interoperability fixtures (no broker I/O)."""
import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from funding_sim_lab.research.feedback_contract import (
    InvalidResearchEvidence, build_research_feedback, validate_candidate_evidence,
)

T = 1_800_000_000_000


def seal(data):
    return {**data, "evidence_sha256": hashlib.sha256(json.dumps(
        data, ensure_ascii=False, sort_keys=True, allow_nan=False,
        separators=(",", ":")).encode()).hexdigest()}


def _hash(obj):
    return hashlib.sha256(json.dumps(
        obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
        separators=(",", ":")).encode()).hexdigest()


def fixture():
    identity = {
        "candidate_id": "research:1234567890abcdef12345678",
        "candidate_id_kind": "derived_research_only_not_trade_id",
        "fingerprint": "f" * 64,
        "canonical_symbol": "BTC-USDT",
        "short_exchange": "binance", "long_exchange": "okx",
        "short_native_contract_id": "BTCUSDT",
        "long_native_contract_id": "BTC-USDT-SWAP",
    }
    events = {
        "short": {
            "next_settlement_time_ms": T + 3_600_000,
            "interval_hours": "4.0",
            "rate_decimal_fraction": "0.0002",
            "rate_kind": "forecast_unverified",
            "rate_source_field": "predictedFundingRate",
            "schedule_independently_verified": False,
        },
        "long": {
            "next_settlement_time_ms": T + 7_200_000,
            "interval_hours": "8.0",
            "rate_decimal_fraction": "0.0001",
            "rate_kind": "current_indicative",
            "rate_source_field": "fundingRate",
            "schedule_independently_verified": False,
        },
    }
    seed = {
        "symbol": identity["canonical_symbol"],
        "short_exchange": identity["short_exchange"],
        "long_exchange": identity["long_exchange"],
        "batch": "batch-001",
    }
    identity["candidate_id"] = "research:" + _hash(seed)[:24]
    identity["fingerprint"] = _hash({
        **seed,
        "native": {"short": identity["short_native_contract_id"],
                   "long": identity["long_native_contract_id"]},
        "settlements": events,
        "quantity_units": {
            "short": {"unit": "base_asset", "source": "verified_binance_metadata",
                      "contract_multiplier": "1"},
            "long": {"unit": "contracts", "source": "verified_okx_instruments",
                     "contract_multiplier": "0.01"},
        },
        "notional_usdt": "1000.0",
    })
    return seal({
        "schema": "candidate_evidence_v1", "research_only": True,
        "ready_for_trading": False,
        "identity": identity,
        "provenance": {
            "refresh_batch_id": "batch-001", "source_generated_at_ms": T,
            "funding_rate_sha": "a" * 40, "sim_lab_sha": "b" * 40,
            "source_capture_verified": True,
        },
        "position": {
            "notional_per_leg_usdt": "1000.0",
            "quantity_units": {
                "short": {"unit": "base_asset", "source": "verified_binance_metadata",
                          "contract_multiplier": "1"},
                "long": {"unit": "contracts", "source": "verified_okx_instruments",
                         "contract_multiplier": "0.01"},
            },
        },
        "settlements": events,
    })


class FeedbackTests(unittest.TestCase):
    def test_known_good_evidence(self):
        ev = fixture()
        validated = validate_candidate_evidence(ev, now_ms=T + 1000)
        self.assertEqual(validated, ev)
        self.assertIsNot(validated, ev)

    def test_observation_not_trade_or_fake_backtest(self):
        fb = build_research_feedback(fixture(), created_at_ms=T + 1000)
        self.assertEqual(fb["analysis"]["status"], "insufficient_data")
        self.assertFalse(fb["analysis"]["oos_validated"])
        self.assertIsNone(fb["analysis"]["risk_score"])
        self.assertFalse(fb["ready_for_trading"])
        self.assertNotIn("live_submit_allowed", fb)
        self.assertNotIn("expected_net_usdt", fb)

    def test_wrong_batch_direction_units_or_hash(self):
        for group, field, value in [
            ("provenance", "refresh_batch_id", ""),
            ("identity", "long_exchange", "binance"),
            ("identity", "short_native_contract_id", ""),
        ]:
            ev = fixture()
            ev[group][field] = value
            ev = seal({k: v for k, v in ev.items() if k != "evidence_sha256"})
            with self.subTest(group=group, field=field), self.assertRaises(InvalidResearchEvidence):
                build_research_feedback(ev, created_at_ms=T + 1000)
        ev = fixture()
        ev["position"]["quantity_units"]["short"]["unit"] = "unknown"
        ev = seal({k: v for k, v in ev.items() if k != "evidence_sha256"})
        with self.assertRaises(InvalidResearchEvidence):
            build_research_feedback(ev, created_at_ms=T + 1000)
        ev = fixture()
        ev["evidence_sha256"] = "0" * 64
        with self.assertRaises(InvalidResearchEvidence):
            build_research_feedback(ev, created_at_ms=T + 1000)

    def test_resealed_identity_is_rejected(self):
        ev = fixture()
        ev["identity"]["short_native_contract_id"] = "WRONG-NATIVE"
        ev = seal({k: v for k, v in ev.items() if k != "evidence_sha256"})
        with self.assertRaises(InvalidResearchEvidence):
            build_research_feedback(ev, created_at_ms=T + 1000)

    def test_unhashable_exchange_is_rejected(self):
        ev = fixture()
        ev["identity"]["short_exchange"] = {"bad": "venue"}
        ev = seal({k: v for k, v in ev.items() if k != "evidence_sha256"})
        with self.assertRaises(InvalidResearchEvidence):
            build_research_feedback(ev, created_at_ms=T + 1000)

    def test_stale_future_and_permission_injection(self):
        ev = fixture()
        with self.assertRaises(InvalidResearchEvidence):
            build_research_feedback(ev, created_at_ms=T + 900_001)
        with self.assertRaises(InvalidResearchEvidence):
            build_research_feedback(ev, created_at_ms=T - 1)
        ev = fixture()
        ev["auto_submit_allowed"] = True
        with self.assertRaises(InvalidResearchEvidence):
            build_research_feedback(ev, created_at_ms=T + 1000)

    def test_bad_decimal_and_rate_provenance(self):
        ev = fixture()
        ev["settlements"]["short"]["rate_decimal_fraction"] = "nan"
        ev = seal({k: v for k, v in ev.items() if k != "evidence_sha256"})
        with self.assertRaises(InvalidResearchEvidence):
            build_research_feedback(ev, created_at_ms=T + 1000)
        ev = fixture()
        ev["settlements"]["long"]["rate_source_field"] = ""
        ev = seal({k: v for k, v in ev.items() if k != "evidence_sha256"})
        with self.assertRaises(InvalidResearchEvidence):
            build_research_feedback(ev, created_at_ms=T + 1000)


if __name__ == "__main__":
    unittest.main()
