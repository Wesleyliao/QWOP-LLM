# Policy-distillation population loop

This is the default operational contract for `$qwop-fsm-research`. The checked-in
protocol is `experiments/codex-fsm-policy-distillation-v1/protocol.json`. It
uses demonstrations from a frozen pretrained QWOP-RL Kuro ACER checkpoint as an
external behavioral prior. This condition is not pure context-only discovery.

Dynamic `ledger.jsonl`, `candidates/`, `drafts/`, `teacher*/`, and
`populations/` directories persist only in this checkout and are ignored by
Git. The protocol pins the authoritative source and artifact hashes. Never
substitute another run, checkpoint, or digest merely because its filename is
similar.

Before a specialized authoring session, recommend the strongest Codex coding
model and a high reasoning setting available to the user. That is a session
choice, not repository-wide configuration.

## Verify the teacher, then start from status

Run from the repository root:

```bash
.venv/bin/python main.py verify-fsm-teacher \
  --experiment-dir experiments/codex-fsm-policy-distillation-v1

.venv/bin/python main.py codex-fsm-status \
  --experiment-dir experiments/codex-fsm-policy-distillation-v1
```

The verifier must report `verified: true`, `train_digest_recomputed: true`,
and `heldout_used: false`. It cross-checks the protocol, run summary, manifest,
checkpoint identity, derived evidence, per-episode hashes, splits, and a fresh
train-only digest. Stop if it fails; never repair a mismatch by changing a
pinned hash or substituting a different artifact during an authoring session.

Obey `next_action`. Use this experiment directory explicitly on every status,
registration, and ingestion command; otherwise the CLI's legacy-v1 default
addresses a different ledger.

- `author_seed`: copy the exact pinned bootstrap to the emitted draft path,
  validate it, and register it as a baseline without an improvement claim.
- `await_evaluation`, `await_incumbent_reference`, `choose_run`,
  `choose_incumbent_reference`, `ingest_run`, and `recover_selection`: follow
  the general status semantics in `codex-authoring-loop.md`, but add this
  experiment directory to commands that do not already contain it.
- `author_child`: use the population process below before registering one
  finalist.

Do not author batch drafts while a candidate is pending. Do not run the game
unless the user has explicitly authorized live execution in the current
request.

## Teacher evidence boundary

At `author_child`, read `teacher_prior` and `offline_population` from the
protocol. Require the exact source run, evidence file, and train digest named
there. Hash-verifying population analysis reloads every source episode before
scoring. If a pinned local artifact is absent or mismatched, stop and report
the missing path; do not fall back to the FastDQN diagnostics, malformed Kuro
runs, the legacy FSM campaign, or an unpinned checkpoint.

Use only:

- train episodes to construct guard hints, controller structure, and generated
  lasso baselines;
- validation episodes to rank and reject offline hypotheses;
- no held-out episode during iterative authoring, ranking, synthesis, or live
  candidate selection.

The digest contains action frequencies, dwell distributions, per-action
feature ranges, run-length phases, outcomes, and ranked one-feature guard
hints. Guard hints are correlations on teacher states, not causal facts. A
counterfactual replay does not expose what observations the candidate would
visit after taking different actions.

## Author four bounded drafts

Read the selected parent, its manifest, the named live evaluation, relevant
bounded replay windows, recent rejected mutations, and the train digest. State
one measurable bottleneck for the iteration. Create four schema-valid drafts,
each with a short role and hypothesis:

1. a conservative local mutation of the parent;
2. a guarded phase change grounded in a supported teacher switch hint;
3. a different phase or recovery structure addressing the same bottleneck;
4. a simplification or timing alternative that tests whether less structure is
   sufficient.

These drafts are an offline design population, not four ledger candidates.
Keep them under the emitted experiment's ignored `drafts/` workspace. Avoid
four cosmetic versions of the same idea. Validate each with:

```bash
.venv/bin/python main.py validate-controller <draft-path>
```

For changed guards, targets, or recovery structure, replay synthetic
observations through every changed path before population scoring.

## Expand, score, and consolidate

Build one immutable population directory named for the next candidate ID. Pass
all four drafts with repeated `--authored` arguments:

```bash
.venv/bin/python main.py build-fsm-population \
  --parent <selected-parent-controller> \
  --expert-run <protocol-pinned-source-run> \
  --expected-expert-run-summary-sha256 7267296cf3fab8325fc85d78cdb42eb77be226c9014196487a795026f58108d2 \
  --authored <draft-1> \
  --authored <draft-2> \
  --authored <draft-3> \
  --authored <draft-4> \
  --max-candidates 64 \
  --output-dir experiments/codex-fsm-policy-distillation-v1/populations/<next-candidate-id>
```

The builder scores every explicit draft before its deterministic `-1/+1`
timing neighbors, interleaves neighborhoods so one hypothesis cannot consume
the budget, and consolidates mechanical variants that produce identical
train-and-validation action traces. It ranks validation macro-F1, switch-F1,
accuracy, segment-duration error, and complexity in that order. It never reads
held-out episodes.

Inspect at least the top three, their train-versus-validation stability,
per-action errors, state/edge coverage, exact mutation from the live parent,
and replay-equivalent variants. Reject a high-ranked result when its apparent
gain depends on unsupported rare switches, unvisited states, or obvious
teacher-state covariate shift.

Select or synthesize exactly one finalist. Prefer a single interpretable
change-set from the live parent; combining several top drafts weakens credit
assignment and requires an explicit mechanism. The offline rank is a screen,
not a game-performance claim. Validate the final artifact again and perform
targeted synthetic replay when required.

## Register and hand off one live finalist

Register only the finalist, using the parent candidate ID and evidence
evaluation ID emitted by status:

```bash
.venv/bin/python main.py register-codex-fsm <final-draft-path> \
  --parent-candidate-id <selected-parent-id> \
  --evidence-evaluation-id <latest-evaluation-id> \
  --hypothesis '<measurable hypothesis>' \
  --predicted-metric net_distance_m \
  --predicted-direction increase \
  --mechanism '<causal mechanism>' \
  --experiment-dir experiments/codex-fsm-policy-distillation-v1
```

Record exposed proposer model/reasoning metadata when available; never guess
it. Return the exact visible-browser `run_command` emitted by registration.
Only one finalist consumes the three-episode live budget. After the run, use
offline ingestion, query status again, and repeat the population loop from the
selected development incumbent.

## Interpretation

The tracked teacher-derived lasso bootstrap is an open-loop symbolic baseline,
not the end state. The research target is a smaller or more robust guarded FSM
that retains the teacher's running phase vocabulary under its own induced
state distribution. Live repeated evidence decides whether that happened.
