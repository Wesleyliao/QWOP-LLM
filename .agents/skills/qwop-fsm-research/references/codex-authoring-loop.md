# Codex authoring loop

This is the operational contract for the default `$qwop-fsm-research`
invocation. The checked-in experiment is
`experiments/codex-fsm-authoring-v1/protocol.json`; its dynamic `ledger.jsonl`,
`drafts/`, and `candidates/` directories persist locally and are ignored by
Git. They are available to later Codex sessions only in the same checkout; a
fresh clone, worktree, or remote task does not inherit them.

Run every documented command with the repository root as the working
directory. Repo-local skill discovery may work from a nested directory, but
the copyable user commands intentionally assume the root.

Before starting a specialized authoring session, recommend that the user select
the strongest Codex coding model and a high reasoning setting available to
their account. This is a user/session choice, not repository configuration; do
not change the model used for ordinary development or block progress when the
product does not expose a selector.

## Start from status

Always run this read-only command before reasoning about a candidate:

```bash
.venv/bin/python main.py codex-fsm-status
```

Do not infer the parent from filenames. Use the exact
`development_incumbent_candidate_id`, `evidence_evaluation_id`, artifact paths,
and next candidate ID returned by status.

If the user explicitly names a run directory, treat it as the intended
candidate run but still inspect status before ingestion. For a same-cohort run,
ingest it with:

```bash
.venv/bin/python main.py ingest-codex-fsm-run --run-dir runs/<run-id>
```

If that run reveals a cohort change, do not execute the simple command above.
Follow the emitted incumbent-reference action and eventually use the exact
two-run ingestion command containing both `--run-dir` and
`--incumbent-run-dir`.

Ingestion is offline. It verifies the candidate/controller/manifest hashes, a
clean top-level completion marker, exactly three requested and completed
episodes, per-episode summary/event hashes, full FSM tick coverage, finite
metrics, action-application timing, and the runtime/game/execution cohort.
Action timing is recorded only after `set_action` returns: ingestion checks
every applied timestamp and lateness, every inter-action interval, and the
final action-to-terminal-observation hold against the protocol's quality
bounds. It then appends immutable `evaluation` and exploratory `selection`
records.

When status emits `await_incumbent_reference`, return its exact run command for
the unchanged incumbent; do not author another candidate. After that run,
status emits either an `ingest_run` command containing both `--run-dir` and
`--incumbent-run-dir`, or `choose_incumbent_reference` when more than one valid
reference exists. In the ambiguous case, ask the user which incumbent run to
use rather than choosing silently.

## Author exactly one candidate

For `author_seed`, copy the exact pinned `bootstrap_controller_path` reported by
status to the returned draft path; do not invent a different first behavior.
Create the ignored draft directory if it is absent. The registrar replaces the
controller identity. The hypothesis describes a reproducible bootstrap
measurement, not an improvement.

For `author_child`:

1. Read the selected parent controller and its manifest.
2. Read the named evaluation's three episode summaries and relevant bounded
   windows from `events.jsonl`.
3. Review recent rejected mutations in status so the same failed idea is not
   repeated.
4. Choose one likely bottleneck and state one predicted measurable effect.
5. Prefer one small behavioral change. Structural changes are allowed when the
   evidence specifically motivates them, but keep credit assignment clear.
6. Write one schema-valid declarative controller to the returned ignored draft
   path. The registrar assigns the authoritative `controller_id`.
7. Validate it offline. If the draft changes a guard, timeout, or transition
   target, replay targeted synthetic observations through every changed path.
   Additional replay is optional for key-mask or duration-only changes. Do not
   launch the environment.

Register a seed with:

```bash
.venv/bin/python main.py register-codex-fsm <draft-path> \
  --hypothesis '<measurable hypothesis>' \
  --predicted-metric net_distance_m \
  --predicted-direction unknown \
  --mechanism '<causal mechanism>'
```

Register a child with the two identifiers emitted by status:

```bash
.venv/bin/python main.py register-codex-fsm <draft-path> \
  --parent-candidate-id <selected-parent-id> \
  --evidence-evaluation-id <latest-evaluation-id> \
  --hypothesis '<measurable hypothesis>' \
  --predicted-metric net_distance_m \
  --predicted-direction increase \
  --mechanism '<causal mechanism>'
```

Pass arguments as separate shell arguments or quote them safely. Registration
validates/canonicalizes the controller, computes the exact parent diff, rejects
duplicate behavior/repeated mutations, freezes a manifest, appends the ledger,
and emits `run_argv` plus a copyable `run_command`. It performs no live run and
no model API call.

If the Codex product exposes the exact model revision or reasoning setting to
the session, also pass `--proposer-model` and
`--proposer-reasoning-effort`. Otherwise omit them; the registrar records that
the values were not exposed rather than inventing provenance. The registrar
cannot freeze the full conversation or every repository detail Codex used, so
this proposer condition remains non-reproducible and attribution-ineligible.

## Hand off evaluation

Return the registrar/status `run_command` exactly. It intentionally omits
`--headless`, opens a visible browser when the user runs it, disables expensive
per-tick screenshots, and makes no model API request:

```bash
.venv/bin/python main.py fsm \
  --controller <frozen-controller> \
  --experiment-manifest <frozen-manifest> \
  --episodes 3 --max-episode-secs 30 --runs-dir runs --no-frames
```

Do not execute this command unless the user explicitly authorizes live game
execution in the current request. One visual smoke episode is diagnostic only;
it does not satisfy the three-episode iteration gate.

## Selection semantics

The development rule lexicographically compares median net distance, maximum
forward distance, distance AUC, then survival using the protocol's exploratory
minimum delta for each metric, and only compares identical
FSM-execution/game/environment cohorts. A worse child remains in history and
can inform the next hypothesis, while the next child's parent remains the
selected development incumbent. Differences inside every delta keep the
incumbent.

If a pending child's run reveals a different execution cohort, do not make that
child the new incumbent. Re-run the unchanged development incumbent under the
child's cohort as a re-baseline measurement, without an improvement claim,
before selecting the child. The child and unchanged-incumbent reference must
both pass the normal completion, replay, timing, and cohort checks. If the
workspace cannot produce that re-baseline action, stop rather than make a
cross-cohort selection.

This is an exploratory optimization heuristic. `formal_incumbent` remains null
until a future protocol predeclares matched comparisons and a
variance-calibrated promotion margin.

## Preserve a successful incumbent

The ignored ledger, candidates, and raw runs are working memory, not a durable
repository result. Before cleaning the checkout, moving to another machine, or
ending a successful campaign, explicitly ask for a promotion/export review.
There is currently no dedicated export command. That review should copy the
canonical selected controller into a reviewed tracked location under
`controllers/`, curate its immutable manifest and evaluation summary under
`experiments/`, verify the recorded hashes, and leave the raw `runs/` artifacts
untouched. Until that review is complete, the same checkout is the only
authoritative home of the evolving history.
