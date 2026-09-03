---
name: qwop-fsm-research
description: Design, implement, validate, and analyze bounded finite-state QWOP controllers and their offline research workflow. Use only when explicitly invoked for controller or controller-DSL research; do not use for general repository maintenance or for editing this skill itself.
---

# QWOP FSM Research

Build a reproducible outer-loop controller-synthesis system: a thinker proposes a typed controller artifact, and a deterministic local interpreter executes it at the game clock.

## Default invocation: advance the policy-assisted population loop

When the user invokes this skill without a narrower request, treat it as:

> Advance the QWOP-RL-teacher-assisted Codex FSM experiment by one
> evidence-backed, population-screened step.

Codex is the outer-loop author in this mode. No Gemini, OpenAI API, or other
application-level model call is needed; the frozen Kuro ACER demonstrations are
local evidence, not a model call on the control path. Read
[references/policy-distillation-loop.md](references/policy-distillation-loop.md),
then start by running the reference's read-only teacher verifier followed by:

```bash
.venv/bin/python main.py codex-fsm-status \
  --experiment-dir experiments/codex-fsm-policy-distillation-v1
```

Obey its `next_action` exactly:

- `author_seed`: clone and register the protocol-pinned teacher-derived
  bootstrap controller. Make no improvement claim.
- `ingest_run` or `recover_selection`: run the emitted offline ingestion command, then query status again.
- `choose_run`: stop and ask the user which complete matching run to ingest. Do not guess.
- `await_evaluation`: create nothing. Return the emitted visible-browser run command exactly.
- `await_incumbent_reference`: create nothing. Return the emitted command to
  re-run the unchanged incumbent in the pending child's cohort.
- `choose_incumbent_reference`: stop and ask the user which complete matching
  incumbent re-run to use. Do not guess.
- `author_child`: run the four-draft offline population workflow in the policy
  distillation reference, synthesize or select exactly one finalist, register
  only that finalist, then return its run command.

Never register a second candidate while one is pending. Unregistered batch
drafts are offline hypotheses, not experiment candidates. Never treat an
interrupted, partial, malformed, hash-mismatched, or wrong-budget run as
learning evidence. Never inspect the teacher's held-out episodes during the
iterative loop.
The append-only ledger and frozen candidate/run artifacts are persistent memory
between Codex sessions in the same checkout; do not copy mutable results into
this skill.

## Select the relevant material

- For the controller DSL, interpreter, validation, or a controller candidate, read [references/controller-schema.md](references/controller-schema.md).
- For state features or transition semantics, also read [references/observation-contract.md](references/observation-contract.md).
- For experiment design, promotion, or comparison, read [references/evaluation-protocol.md](references/evaluation-protocol.md).
- For thinker context, provenance, or research history, read [references/experiment-ledger.md](references/experiment-ledger.md).
- For iterative Codex authoring, always read
  [references/policy-distillation-loop.md](references/policy-distillation-loop.md)
  plus the controller schema, observation contract, evaluation protocol, and
  experiment ledger references. Read
  [references/codex-authoring-loop.md](references/codex-authoring-loop.md) only
  when the user explicitly asks to continue the legacy one-draft
  `codex-fsm-authoring-v1` lineage.

Read only the references required by the current task.

## Controller engineering workflow

1. Inspect the working tree, existing controller artifacts, relevant tests, and
   the exact saved evidence in scope. Preserve unrelated changes.
2. State the controller hypothesis and identify whether the work changes the
   DSL/runtime, a candidate controller, or the evaluation protocol.
3. Prefer the smallest schema-valid change that tests the hypothesis. Candidate
   evolution should normally be one explicit mutation from a named parent.
4. Keep candidate behavior declarative and bounded. Do not generate arbitrary
   Python or JavaScript as a controller.
5. Execute control locally and deterministically. The LLM may propose a
   controller between evaluations but must not sit in the 100 ms action path.
6. Validate every draft with
   `.venv/bin/python main.py validate-controller <path>`. If a draft changes a
   guard, timeout, or transition target, replay targeted synthetic trajectories
   through each changed path before registration. For key-mask or duration-only
   changes, additional synthetic replay is optional.
7. Do not launch the game, browser, Selenium, or an API request without explicit
   authorization in the current user request.
8. Report the artifact changed, the hypothesis, offline verification, and what
   a later live experiment would establish.

## Optional isolated API-thinker condition

This is separate from the default Codex authoring loop. Use it only when the
user explicitly asks to study an application-level context-only/API thinker.
For those proposals, use the checked-in offline protocol rather than inventing
a new prompt or response parser:

1. Freeze a request with `.venv/bin/python main.py prepare-thinker-request --experiment-dir <dir> --request-id <id>`. Omit `--parent` for a complete seed proposal; include a provenance-approved parent for one replacement mutation.
2. Select history only through repeated `--evidence-record-id` arguments. Do not copy repository notes, this skill, Codex analysis, or prior-assisted records into the request.
3. If model settings are known, freeze them with `--transport-config`; never put credentials in that file. The prepare command does not call an API.
4. Preserve the exact raw response, then run `.venv/bin/python main.py compile-thinker-response --experiment-dir <dir> --request-id <id> --response <path>`.
5. Treat a manually supplied response as unverified and non-attributable. Do not relabel it as an API-thinker result.
6. Keep the hash-chained ledger append-only. Do not hand-edit a candidate or ledger record after compilation.

## Research boundary

Codex-assisted controller construction is a prior-assisted engineering oracle
or upper-bound study. Its deterministic winner is only a development incumbent,
not a formal promotion. Codex can see source code, tests, prior runs, and human
messages, so this workflow is not evidence that an application-level thinker
learned purely from game context. The Codex product may not expose the exact
model revision, reasoning setting, or full conversational authoring context.
Record unavailable values honestly; this condition is not reproducible or
attribution-eligible. For a context-only claim, freeze and log the evaluated
thinker's allowed input and require it to emit the same schema-valid controller
format without repository access.

Keep mutable experiment history in run/ledger artifacts, never in this skill. Keep successful gait examples out of the evaluated thinker's discovery context unless the experiment is explicitly prior-assisted.
