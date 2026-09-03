# Experiment ledger

The ledger is append-only dynamic research state. It belongs under a run or experiment directory, not in the skill.

## Candidate record

Each proposal should retain:

- experiment and candidate IDs
- UTC creation time
- source Git commit and dirty-tree marker
- controller schema version, canonical content hash, and artifact path
- parent controller ID/hash
- the exact mechanically computed JSON change set or `null` for a seed
- hypothesis and predicted measurable effect
- proposer type (`codex_agent`, `codex_oracle`, `api_thinker`, `human`, or
  baseline)
- model/provider/revision, decoding settings, prompt version, and exact context
  hash when a model proposed it
- validation result and controller complexity

Codex-assisted authoring may not expose the exact model revision, reasoning
setting, or complete conversation/repository context. Record an explicit
unavailable marker rather than inferring those values. Because that context
cannot be frozen, the Codex proposer condition is an engineering aid, not a
reproducible or attribution-eligible model experiment.

## Evaluation record

Append rather than overwrite. Exploratory Codex-loop evaluations retain the
candidate/run/controller/manifest hashes, exact episode artifact hashes,
execution cohort, metric vectors/medians, coverage, and timing-integrity status.
They explicitly set `formal_evaluation: false`.

A formal evaluation additionally requires:

- frozen candidate and incumbent hashes
- predeclared episode budget, pairing, seeds/initialization controls, metric
  definition, and promotion rule
- per-episode artifact paths and integrity/coverage status
- per-metric paired results and uncertainty
- decision (`promote`, `reject`, or `inconclusive`) with machine-readable reason
- representative transition traces around progress and failure

## Context construction

The evaluated thinker receives a bounded projection of the ledger, not arbitrary
repository access. Include exact parent controller data, hypotheses, mutations,
comparable outcomes, and selected transition evidence. Do not give only prose
summaries or omit rejected controller contents: that makes credit assignment and
avoidance of repeated failures impossible.

Hash the serialized thinker input and raw output. If history is truncated, record the selection rule and included record IDs.
