from __future__ import annotations

from .base import CandidateDecision, PolicyAgent


class DemoPolicyAgent(PolicyAgent):
    """
    占位实现：
    当前用简单规则模拟一个“策略体”接口，
    后续可以替换成 LLM + ranking model 的混合策略。
    """

    def rank_candidates(self, observations: list[dict]) -> list[CandidateDecision]:
        ranked = sorted(
            observations,
            key=lambda x: (x.get("funding_edge", 0.0) - x.get("cost_bps", 0.0)),
            reverse=True,
        )

        decisions: list[CandidateDecision] = []
        for row in ranked[:5]:
            decisions.append(
                CandidateDecision(
                    symbol=row["symbol"],
                    long_venue=row["long_venue"],
                    short_venue=row["short_venue"],
                    score=float(row.get("funding_edge", 0.0)),
                    expected_net_pnl_2_cycles=float(row.get("expected_net_pnl_2_cycles", 0.0)),
                    loss_probability=float(row.get("loss_probability", 0.25)),
                    recommended_holding_cycles=int(row.get("recommended_holding_cycles", 2)),
                    rationale=["demo_rule_ranker"],
                )
            )
        return decisions
