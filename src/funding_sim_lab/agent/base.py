from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CandidateDecision:
    symbol: str
    long_venue: str
    short_venue: str
    score: float
    expected_net_pnl_2_cycles: float
    loss_probability: float
    recommended_holding_cycles: int
    rationale: list[str]


class PolicyAgent:
    def rank_candidates(self, observations: list[dict]) -> list[CandidateDecision]:
        raise NotImplementedError
