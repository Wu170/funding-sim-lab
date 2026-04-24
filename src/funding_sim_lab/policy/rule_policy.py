"""Rule-based decision policy.

Scores opportunities by depth-adjusted PnL with tier + feasibility gating.
This reproduces the core logic from the existing shortlist/emit_signals pipeline
in a unified, testable policy interface.
"""
from __future__ import annotations

import json

from funding_sim_lab.policy.base import BasePolicy, CandidateDecision


class RuleBasedPolicy(BasePolicy):
    """Rule-based policy — scores candidates purely by measurable signals.

    Rules (applied in order):
    1. ``quality_tier`` must be in ``allowed_tiers`` (gating).
    2. ``depth_feasible`` must be True when ``require_depth_feasible=True`` (gating).
    3. ``depth_adjusted_pnl_bps`` must exceed ``min_depth_adjusted_pnl_bps`` (gating).
    4. Candidates are ranked by ``depth_adjusted_pnl_bps`` descending.
    5. De-duplicated by (canonical_symbol, long_exchange, short_exchange).
    6. Top-K returned.

    Holding-cycle recommendation:
    - Tier A  → 1 cycle  (high-confidence, collect once)
    - Tier B  → 2 cycles (moderate confidence, give more runway)
    """

    policy_name = "rule_based"
    policy_version = "1.0.0"

    def __init__(
        self,
        allowed_tiers: tuple[str, ...] = ("A", "B"),
        min_depth_adjusted_pnl_bps: float = 10.0,
        require_depth_feasible: bool = True,
        top_k: int = 20,
        recommended_notional: float = 5000.0,
        experiment_name: str = "default",
        run_tag: str = "",
    ):
        self.allowed_tiers = tuple(allowed_tiers)
        self.min_depth_adjusted_pnl_bps = min_depth_adjusted_pnl_bps
        self.require_depth_feasible = require_depth_feasible
        self.top_k = top_k
        self.recommended_notional = recommended_notional
        self.experiment_name = experiment_name
        self.run_tag = run_tag

    def decide(self, opportunities: list[dict]) -> list[CandidateDecision]:
        ts = self._now_iso()
        results: list[CandidateDecision] = []
        seen_combos: set[tuple[str, str, str]] = set()

        # Sort by score descending; break ties by snapshot id (stability)
        sorted_opps = sorted(
            opportunities,
            key=lambda r: (
                float(r.get("depth_adjusted_pnl_bps") or 0),
                -(r.get("id") or 0),
            ),
            reverse=True,
        )

        for opp in sorted_opps:
            if len(results) >= self.top_k:
                break

            symbol = (opp.get("canonical_symbol") or "").upper()
            long_ex = (opp.get("long_exchange") or "").lower()
            short_ex = (opp.get("short_exchange") or "").lower()
            tier = opp.get("quality_tier") or "none"
            feasible = bool(opp.get("depth_feasible", False))
            pnl = float(opp.get("depth_adjusted_pnl_bps") or 0)

            # --- Gating ---
            if tier not in self.allowed_tiers:
                continue
            if self.require_depth_feasible and not feasible:
                continue
            if pnl < self.min_depth_adjusted_pnl_bps:
                continue

            combo = (symbol, long_ex, short_ex)
            if combo in seen_combos:
                continue
            seen_combos.add(combo)

            reason = {
                "policy": self.policy_name,
                "version": self.policy_version,
                "depth_adjusted_pnl_bps": pnl,
                "quality_tier": tier,
                "depth_feasible": feasible,
                "funding_edge_bps": opp.get("funding_edge_bps"),
                "total_entry_cost_bps": opp.get("total_entry_cost_bps"),
                "opportunity_snapshot_id": opp.get("id"),
                "filters": {
                    "allowed_tiers": list(self.allowed_tiers),
                    "min_depth_adjusted_pnl_bps": self.min_depth_adjusted_pnl_bps,
                    "require_depth_feasible": self.require_depth_feasible,
                },
            }

            holding_cycles = 1 if tier == "A" else 2

            results.append(
                CandidateDecision(
                    ts=ts,
                    canonical_symbol=symbol,
                    long_exchange=long_ex,
                    short_exchange=short_ex,
                    score=pnl,
                    quality_tier=tier,
                    recommended_holding_cycles=holding_cycles,
                    recommended_notional=self.recommended_notional,
                    decision_reason_json=json.dumps(reason),
                    policy_name=self.policy_name,
                    policy_version=self.policy_version,
                    depth_feasible=feasible,
                    experiment_name=self.experiment_name,
                    run_tag=self.run_tag,
                )
            )

        return results
