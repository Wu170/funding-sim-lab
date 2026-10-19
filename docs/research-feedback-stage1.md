# CandidateEvidence / ResearchFeedback v1 (Stage 1)

This is a research-only protocol consumer. Call
`funding_sim_lab.research.feedback_contract.build_research_feedback(evidence, created_at_ms=...)`
for a verified, fresh, frozen candidate from funding-rate.

The consumer independently checks schema/identity/native symbols/direction, pinned
40-hex SHAs, refresh batch, source capture provenance, quantity unit and multiplier
provenance, indicative discrete settlement leg timestamps, data freshness and
canonical JSON SHA256 consistency. SHA256 is **not** origin attestation.

The only v1 output is `insufficient_data` with `oos_validated=false`,
`risk_score=null`, `ready_for_trading=false`; this deliberately does not
backfill missing research with zero, synthetic history or imagined ML scores.

This implementation does not run background jobs, alter the worker, load
private keys, change DB tables, train a model, alter ProfitModel or authorize
orders. Later historical/OOS research scoring requires a new reviewed schema,
genuine independently time-aligned settlement labels and separate tests.
