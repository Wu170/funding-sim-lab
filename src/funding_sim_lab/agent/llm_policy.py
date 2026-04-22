from __future__ import annotations

from .base import CandidateDecision, PolicyAgent


class DemoPolicyAgent(PolicyAgent):
    """
    占位实现：
    当前用简单规则模拟一个“策略体”接口，
    后续可以替换成 LLM + ranking model 的混合策略。
    """

    def rank_candidates(self, observations: list[dict]) -> list[CandidateDecision]:
        def net_edge_bps(row: dict) -> float:
            funding_edge_decimal = float(row.get("funding_edge", 0.0))
            cost_bps = float(row.get("cost_bps", 0.0))
            funding_edge_bps = funding_edge_decimal * 10000.0
            return funding_edge_bps - cost_bps

        ranked = sorted(
            observations,
            key=net_edge_bps,
            reverse=True,
        )

        decisions: list[CandidateDecision] = []
        for row in ranked[:5]:
            decisions.append(
                CandidateDecision(
                    symbol=row["symbol"],
                    long_venue=row["long_venue"],
                    short_venue=row["short_venue"],
                    score=net_edge_bps(row),
                    expected_net_pnl_2_cycles=float(row.get("expected_net_pnl_2_cycles", 0.0)),
                    loss_probability=float(row.get("loss_probability", 0.25)),
                    recommended_holding_cycles=int(row.get("recommended_holding_cycles", 2)),
                    rationale=["demo_rule_ranker", "unit_normalized_to_bps"],
                )
            )
        return decisions
