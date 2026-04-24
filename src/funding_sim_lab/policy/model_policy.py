"""ML model-based decision policy.

Currently a **stub** that wraps ``RuleBasedPolicy`` and annotates decisions
with the model status.  When a trained model artifact is available at
``model_path``, it will be loaded and used to re-rank candidates.

This structure keeps the policy interface stable while allowing the model
integration to be dropped in without changing callers.
"""
from __future__ import annotations

import json

from funding_sim_lab.policy.base import BasePolicy, CandidateDecision
from funding_sim_lab.policy.rule_policy import RuleBasedPolicy


class ModelPolicy(BasePolicy):
    """ML model-based decision policy (stub + rule fallback).

    When ``model_path`` is provided and the model loads successfully, it will
    be used to score candidates.  Otherwise falls back to ``RuleBasedPolicy``
    and annotates each decision with ``model_status=fallback_to_rule_policy``.
    """

    policy_name = "model_policy"
    policy_version = "0.1.0"

    def __init__(
        self,
        model_path: str | None = None,
        fallback_policy: BasePolicy | None = None,
        allowed_tiers: tuple[str, ...] = ("A", "B"),
        top_k: int = 20,
        recommended_notional: float = 5000.0,
        experiment_name: str = "default",
        run_tag: str = "",
    ):
        self._model = None
        self.experiment_name = experiment_name
        self.run_tag = run_tag
        self._fallback = fallback_policy or RuleBasedPolicy(
            allowed_tiers=allowed_tiers,
            top_k=top_k,
            recommended_notional=recommended_notional,
            experiment_name=experiment_name,
            run_tag=run_tag,
        )
        self._top_k = top_k
        self._recommended_notional = recommended_notional

        if model_path:
            try:
                import joblib  # type: ignore[import]
                self._model = joblib.load(model_path)
            except Exception:
                self._model = None

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    def decide(self, opportunities: list[dict]) -> list[CandidateDecision]:
        """Score opportunities; fall back to rule policy when no model loaded."""
        if self._model is None:
            base = self._fallback.decide(opportunities)
            results: list[CandidateDecision] = []
            for d in base:
                reason = json.loads(d.decision_reason_json)
                reason["model_status"] = "fallback_to_rule_policy"
                reason["policy"] = self.policy_name
                results.append(
                    CandidateDecision(
                        ts=d.ts,
                        canonical_symbol=d.canonical_symbol,
                        long_exchange=d.long_exchange,
                        short_exchange=d.short_exchange,
                        score=d.score,
                        quality_tier=d.quality_tier,
                        recommended_holding_cycles=d.recommended_holding_cycles,
                        recommended_notional=d.recommended_notional,
                        decision_reason_json=json.dumps(reason),
                        policy_name=self.policy_name,
                        policy_version=self.policy_version,
                        depth_feasible=d.depth_feasible,
                        experiment_name=self.experiment_name,
                        run_tag=self.run_tag,
                    )
                )
            return results

        # --- Model-scored path (placeholder for future ML integration) ---
        # TODO: extract features from opportunities, call model.predict_proba,
        #       re-rank by model score instead of rule score.
        return self._fallback.decide(opportunities)
