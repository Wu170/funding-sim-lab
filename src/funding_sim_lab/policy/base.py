"""Base types for the decision policy layer.

All policies produce ``CandidateDecision`` objects, which are then
persisted to the ``candidate_decisions`` table and consumed by the
orchestrator and report layers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class CandidateDecision:
    """Unified output structure for all decision policies.

    Fields
    ------
    ts                      ISO-8601 UTC timestamp of decision generation.
    canonical_symbol        e.g. "WIFUSDT"
    long_exchange           e.g. "bybit"
    short_exchange          e.g. "bitunix"
    score                   Primary ranking score (depth_adjusted_pnl_bps).
    quality_tier            "A" / "B" / "C" / "none"
    recommended_holding_cycles   How many funding cycles to hold.
    recommended_notional    USD notional recommended for this trade.
    decision_reason_json    JSON string with evidence / intermediate values.
    policy_name             Identifier of the policy that generated this.
    policy_version          Semver string for reproducibility.
    depth_feasible          Whether depth analysis passed.
    """

    ts: str
    canonical_symbol: str
    long_exchange: str
    short_exchange: str
    score: float
    quality_tier: str
    recommended_holding_cycles: int
    recommended_notional: float
    decision_reason_json: str
    policy_name: str
    policy_version: str
    depth_feasible: bool = True
    experiment_name: str = "default"
    run_tag: str = ""

    def to_db_row(self) -> dict:
        """Convert to a dict suitable for inserting into ``candidate_decisions``.

        Fills both the legacy ``symbol/long_venue/short_venue`` columns
        (used by the old agent layer) and the new canonical columns.
        """
        return {
            # Legacy columns — required NOT NULL in existing schema
            "ts": self.ts,
            "model_version": f"{self.policy_name}@{self.policy_version}",
            "symbol": self.canonical_symbol,
            "long_venue": self.long_exchange,
            "short_venue": self.short_exchange,
            "score": self.score,
            "expected_net_pnl_2_cycles": self.score,
            "loss_probability": 0.0,
            "recommended_holding_cycles": self.recommended_holding_cycles,
            "rationale_json": self.decision_reason_json,
            # New Phase-A columns
            "canonical_symbol": self.canonical_symbol,
            "long_exchange": self.long_exchange,
            "short_exchange": self.short_exchange,
            "quality_tier": self.quality_tier,
            "recommended_notional": self.recommended_notional,
            "policy_name": self.policy_name,
            "policy_version": self.policy_version,
            "depth_feasible": self.depth_feasible,
            "decision_reason_json": self.decision_reason_json,
            # Phase-D experiment tagging
            "experiment_name": self.experiment_name,
            "run_tag": self.run_tag,
        }


class BasePolicy:
    """Abstract base class for all decision policies."""

    policy_name: str = "base"
    policy_version: str = "0.0.0"

    def decide(self, opportunities: list[dict]) -> list[CandidateDecision]:
        """Process a list of opportunity dicts and return ranked decisions.

        Parameters
        ----------
        opportunities:
            List of opportunity_snapshot dicts from ``fetch_opportunity_snapshots``.
            Keys used: canonical_symbol, long_exchange, short_exchange,
            quality_tier, depth_feasible, depth_adjusted_pnl_bps,
            funding_edge_bps, total_entry_cost_bps, id.

        Returns
        -------
        List of ``CandidateDecision``, best-first.
        """
        raise NotImplementedError

    @staticmethod
    def _now_iso() -> str:
        return _now_iso()
