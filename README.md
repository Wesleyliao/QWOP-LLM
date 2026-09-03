# QWOP-LLM

A research harness for constructing QWOP controllers with an LLM as an
outer-loop thinker—either from frozen context alone or with an explicitly
labeled pretrained-policy prior. The thinker proposes a bounded JSON
finite-state controller, while a deterministic local interpreter owns the 100
ms real-time loop. The earlier latency-tolerant vision planner remains
available as a legacy comparison condition.

## Architecture

```
main.py                 CLI entry point
src/qwop_llm/
  config.py             timings, action space, models, paths
  environment.py        Chrome/Selenium adapter: CDP keys, screenshots,
                        intro-overlay dismissal, engine-running probe
  state_features.py     pure body-state -> finite controller feature contract
  fsm.py                strict controller DSL validator + deterministic runtime
  fsm_runner.py         local pre-action observe/act/trace episode loop
  thinker_protocol.py   frozen context + strict seed/single-mutation compiler
  experiment_ledger.py append-only, hash-chained research history
  codex_fsm_workflow.py offline candidate registry, run verifier, lineage,
                        and iterative development selection
  legacy_policy.py     safe NumPy ports of hash-pinned QWOP-RL DQN/ACER models
  expert_runner.py     local pretrained-policy trajectory recorder
  demo_analysis.py     strict trajectory verification, digests, FSM replay
  population.py        multi-draft screening, perturbation, consolidation
  provenance.py         exact runtime source snapshots and game/runtime hashes
  controller_schema.json machine-readable v1 controller shape
  scheduler.py          absolute-slot action queue, stale-plan rejection,
                        hold/noop fallback, request cadence
  observation.py        frame ring; athlete-cropped annotated panes
  actor.py              multimodal client; macro-action plan parsing
  macros.py             macro vocabulary -> deterministic 100 ms expansion
  recorder.py           runs/<id>/ JSONL event streams, frames, summaries
  learner.py            after-episode candidate policy drafting
  arena.py              incumbent/challenger promotion gate, policy log
  runner.py             asyncio coordination, latency-adaptive timing
prompts/                actor.txt, learner.txt, neutral FSM thinker v1
schemas/                strict thinker proposal envelope
controllers/            versioned JSON FSM artifacts
experiments/            frozen protocols, curated manifests, dynamic ledgers
game/                   bundled QWOP-RL game assets
host_game.py            standalone game server (the harness hosts its own)
tests/                  unit tests (scheduler, parsing, macros, arena, ...)
```

The legacy realtime model never sends individual keys. It returns a plan of macro-actions
(`DRIVE_A`, `DRIVE_B`, `CALF_A`, `CALF_B`, `COAST`); each expands locally into
five 100 ms control slots. One 10-macro plan covers 5 seconds of play, so a
request every few seconds keeps near-full coverage even with 1-4 s model
latency, and free-tier rate limits stop being the binding constraint.

## Install

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Requires Chrome; chromedriver is managed by Selenium Manager. macOS: a visible
Chrome window is used by default (headless breaks this game engine's timing;
the `--headless` flag is experimental).

## Finite-state controller path

Validate a controller completely offline:

```bash
.venv/bin/python main.py validate-controller controllers/seed-neutral.json
```

The checked-in seed is deliberately a no-op discovery seed, not a hidden QWOP
solution. A valid controller contains only states, supported key masks, bounded
state durations, ordered numeric guards, and timeout destinations. Unknown
fields, code-like expressions, unsupported features, unreachable states, and
unbounded structures are rejected before play.

When live browser execution is intentionally authorized, run the frozen local
controller with:

```bash
.venv/bin/python main.py fsm \
  --controller controllers/seed-neutral.json --episodes 1
```

For an attributable run, also pass a matching `--experiment-manifest`. Every
FSM run reserves a collision-free directory, freezes the exact controller and
small runtime source tree, records runtime/game hashes, and redacts API keys
from configuration artifacts. In this implementation every run remains marked
non-attributable even if a manifest requests eligibility: a future typed
verifier must validate the experiment protocol, ledger chain, prompt,
transport, and controller identity before that flag can become true.

This command launches Chrome but makes no model API calls. Each event records a
pre-action feature mapping, an optional action-start frame, the keys selected
for the following 100 ms interval, the FSM state/counter, and any guard/timeout
transition. The next event is the resulting scalar observation for the
preceding action. If that result ends the episode, the complete final feature
mapping is retained as `terminal_observation` in `summary.json` instead.

Body-state controllers are a privileged-state experiment, not a pixels-only
result. Foot support features are kinematic lower-foot candidates rather than
collision sensors, and raw body-angle direction has not yet been calibrated.

## Codex FSM loop (no API key)

This is the default way to have Codex itself distill and iteratively improve an
FSM from the frozen `Kuro_Acer_39hr_self30hr` demonstrations. For the
specialized authoring session, select the strongest Codex coding model and a
high reasoning setting available to your account. That is a user/session
choice; the repository does not pin a model or change the defaults used for
ordinary development. Open this repository in Codex and enter:

```text
$qwop-fsm-research Advance the Codex-assisted FSM experiment.
```

That explicit skill invocation uses
`experiments/codex-fsm-policy-distillation-v1`. This checkout has a hash-pinned
12-episode deterministic Kuro corpus split into 8 train, 2 validation, and 2
sealed held-out episodes. On the first invocation Codex validates and registers
the tracked 24-state teacher-lasso bootstrap. On later invocations it does one
of four things:

Before inspecting status or authoring, the workflow runs a read-only teacher
verifier. It checks the protocol-pinned run summary, checkpoint, manifest,
episode hashes, evidence file, and split declarations, then recomputes the
train-only digest. A mismatch stops the workflow instead of silently falling
back to a similarly named checkpoint or run.

- returns the existing candidate's command if it has not completed evaluation;
- ingests one unambiguous completed run, authors four bounded offline drafts,
  ranks those drafts and `-1/+1` timing neighbors on frozen teacher states,
  consolidates replay-equivalent variants, and registers one live finalist;
- requests an unchanged-incumbent re-run when a candidate was measured in a new
  execution cohort;
- asks which run to use if multiple matching completed runs make the choice ambiguous.

Codex does not call Gemini, OpenAI, or another application API in this loop, and
the skill forbids itself from launching Chrome without explicit authorization.
It ends by returning a command like this for you to run visibly:

```bash
.venv/bin/python main.py fsm \
  --controller experiments/codex-fsm-policy-distillation-v1/candidates/codex-fsm-0001/controller.json \
  --experiment-manifest experiments/codex-fsm-policy-distillation-v1/candidates/codex-fsm-0001/manifest.json \
  --episodes 3 --max-episode-secs 30 --runs-dir runs --no-frames
```

The command prints its exact `runs/<run-id>` directory. After it finishes, use
the same skill prompt again. If auto-detection is ambiguous, name the printed
path explicitly:

```text
$qwop-fsm-research Advance the experiment using runs/<run-id>.
```

The workspace enforces one pending live challenger at a time. Candidates are
frozen under `experiments/codex-fsm-policy-distillation-v1/candidates/`; a
hash-chained ledger records parentage, exact diffs, hypotheses, run hashes,
metrics, and selection decisions. Interrupted or partial runs do not unlock a
new proposal. Each valid evaluation is exactly three episodes, and development
selection prioritizes median net distance before maximum distance, distance
AUC, and survival so a motionless survivor does not become the objective.
Small differences inside predeclared exploratory deltas keep the incumbent
instead of promoting on floating-point noise.

The browser is still visible with `--no-frames`; that flag only disables
synchronous per-tick PNG capture, which can disturb the 100 ms controller
clock. Timing is measured after each `set_action` call actually returns. The
offline verifier checks applied timestamps and lateness, inter-action spacing,
and the final action-to-terminal-observation hold; it rejects runs whose tick
overrun fraction, p95 schedule lateness, or p95 absolute interval error exceeds
the frozen protocol bounds.

If a pending run reveals a new runtime/game/browser/environment execution
cohort, the loop re-runs the unchanged development incumbent under that cohort
before selection. The offline ingestion command then binds the candidate run
to that same-cohort incumbent reference. It must not select a mutated child by
comparing it with an incumbent measured under the old cohort.

The selected controller is deliberately called a *development incumbent*, not
a formally proven winner. Formal promotion would require a separately frozen
matched evaluation and a variance-calibrated margin. Also, this workflow is
explicitly policy- and prior-assisted: Codex can read the repository, saved
Kuro behavior, and prior evidence, so it is a distillation/engineering study
rather than proof of context-only learning.
Codex may also be unable to expose its exact model revision, reasoning setting,
or complete conversational authoring context. Missing values are recorded
honestly, but the Codex proposer condition is therefore not reproducible or
attribution-eligible.

The dynamic ledger, candidates, and raw runs are ignored by Git and persist
only in the same checkout. A fresh clone, worktree, remote task, or cleaned
workspace will not inherit them. Before cleaning or moving a successful
campaign, explicitly ask for a promotion/export review. There is currently no
dedicated export command: the review should copy the canonical selected
controller into a tracked location under `controllers/`, curate its immutable
manifest and evaluation summary under `experiments/`, verify the hashes, and
leave raw `runs/` artifacts untouched.

If a newly added repo-local skill is not visible in an already-open Codex
session, restart the session once so it reloads `.agents/skills/`.

The underlying offline workspace commands are useful for inspection and
debugging:

```bash
.venv/bin/python main.py verify-fsm-teacher \
  --experiment-dir experiments/codex-fsm-policy-distillation-v1
.venv/bin/python main.py codex-fsm-status \
  --experiment-dir experiments/codex-fsm-policy-distillation-v1
.venv/bin/python main.py ingest-codex-fsm-run --run-dir runs/<run-id> \
  --experiment-dir experiments/codex-fsm-policy-distillation-v1
```

## Optional isolated API-thinker protocol

This is a separate research condition, not a prerequisite for the Codex loop
above. Use it only when evaluating a hosted/application-level model whose input
must be limited to frozen context. That thinker receives a neutral prompt, the
exact controller and observation contracts, an explicit objective, an optional
frozen parent, and only the ordered ledger records named on the command line.
Prior-assisted or unmarked evidence fails closed.

Prepare a parentless request when the thinker should construct a complete seed
FSM:

```bash
.venv/bin/python main.py prepare-thinker-request \
  --experiment-dir experiments/context-only-body-state-v1 \
  --request-id seed-001
```

Or supply `--parent <controller.json>` to request exactly one mechanically
verified replacement. Add prior results only with repeated
`--evidence-record-id <id>` flags, in the exact desired order. An optional
`--transport-config model.json` freezes provider, powerful thinker model,
revision, and decoding metadata; credentials are forbidden. This command
writes canonical `prompt.txt`, `context.json`, and provider-neutral
`request.json`, but deliberately makes no API request.

After saving the model's exact raw response bytes, compile it offline:

```bash
.venv/bin/python main.py compile-thinker-response \
  --experiment-dir experiments/context-only-body-state-v1 \
  --request-id seed-001 \
  --response /path/to/raw-response.json
```

The compiler accepts only one strict JSON object. For a parentless request it
validates one complete controller; for a parent request it verifies the parent
hash, expected old value, evidence IDs/order, and one allowlisted JSON Pointer
replacement before invoking the authoritative FSM validator. Raw rejected
responses and reasons are retained. Accepted candidates include exact parent,
hypothesis, predicted effect, controller content/hash, context/output hashes,
and compiler provenance in `ledger.jsonl`.

The v1 experiment protocol pins the exact neutral prompt version and SHA-256.
Preparation rejects custom prompt bytes, while compilation reconciles the
frozen prompt, context, request, transport, metadata, protocol hash, and the
hash-chained request ledger record before reading a response. Mutable
`ledger.jsonl`, `thinker_requests/`, and `candidates/` paths are ignored local
workspaces; deliberately copy reviewed immutable artifacts into a curated
location when they are ready to preserve.

The current commands do not prove API provenance: manually supplied responses
are labeled `unverified_external_response`, are not attribution-eligible, and
are rejected as parents/evidence for a later context-only request. A transport
adapter must consume the frozen `request.json`, capture the response itself,
and append verified provider/model/usage provenance before the candidate may
enter that condition's history. Version 1 mutation proposals cannot add/remove
states or transitions; structural credit-assignment needs a future explicit
mutation version rather than an unlogged full rewrite.

## Legacy realtime actor

Both roles default to `gemini-3.7-flash` with pinned thinking levels
(`reasoning_effort`, Google's OpenAI-compat mapping of Gemini thinking):
the actor runs `low` — 3.7 otherwise defaults to medium, which turns each
plan into a slow request — and the learner runs `medium`. The API key is
taken from `QWOP_LLM_API_KEY`, `GOOGLE_API_KEY`, `GEMINI_API_KEY`, or
`OPENAI_API_KEY` (in that order); keyless local servers work with no key at
all.

```bash
# Google Gemini free tier — this is the default configuration, so just:
export GOOGLE_API_KEY=...
.venv/bin/python main.py run --episodes 6 --max-episode-secs 30

# Cost baseline to A/B against (cheaper; disable thinking explicitly):
.venv/bin/python main.py run --episodes 10 \
  --actor-model gemini-3.5-flash-lite --actor-reasoning-effort none

# Local (ollama/LM Studio/llama.cpp OpenAI-compatible server), no key needed
.venv/bin/python main.py run --episodes 5 \
  --api-base-url http://127.0.0.1:11434/v1/ --actor-model qwen2.5vl:7b \
  --actor-reasoning-effort none
```

Useful flags: `--no-learning` (fixed policy), `--no-frames` (skip PNGs;
incompatible with learning), `--plan-every-ms` (actor request cadence,
default 4000 ms; one request is in flight at a time), `--plan-delay-ms`
(plan start floor — the runner also raises the delay automatically above
observed p95 latency, starting from `--latency-prior-ms`, default 2000),
`--eval-episodes` (paired rounds per side in the arena), `--max-episode-secs`,
`--actor-reasoning-effort` / `--learner-reasoning-effort` (low/medium/high;
pass `none` to omit the field entirely), `--game-port`, `--headless`,
`--chrome-binary`.

## Vocabulary baseline

Before trusting LLM results, establish what the macro vocabulary achieves
mechanically: `baseline` plays episodes driven by random macro sequences
with no model involved.

```bash
.venv/bin/python main.py baseline --episodes 10 --seed 0 --max-episode-secs 60

# Strong null hypothesis: one fixed macro rhythm repeated forever
.venv/bin/python main.py baseline --episodes 5 --loop "DRIVE_A,DRIVE_B"

# Hill-climb short loops (length <= 3 recommended): measures the
# vocabulary's mechanical ceiling without spending API tokens
.venv/bin/python main.py search --loop-length 2 --candidates 12 --episodes 2
```

It prints per-episode distances and writes `baseline_summary.json` (mean net,
best max) under `runs/<timestamp>-baseline-s<seed>/`. If random sequences
already reach distance X, an LLM result below X says nothing about the
policy text — compare against X before crediting the model.

## Learning protocol

1. Episode 1 runs with the seed policy (`POLICY.md` if present, else neutral).
2. The learner drafts a challenger policy from that episode's evidence
   (metrics + best-progress window + final-second screenshots) *and the
   experiment history*: the tail of `policy_log.jsonl` (which challengers
   were tried, their median scores, promoted or reverted), so it stops
   re-proposing failed ideas.
3. The arena then plays up to `--eval-episodes` (default 2) *paired rounds*:
   each round is one incumbent episode followed by one challenger episode,
   so both sides are scored over equal numbers of fresh, same-era episodes.
4. After every round the medians are compared. If either side leads by
   more than `--promotion-margin` meters, the decision fires immediately
   (early stop). If the budget runs out without a decisive edge, the
   incumbent is kept — promotion requires proof, not a coin flip.
5. Repeat. Episodes with low plan coverage are excluded from both windows
   and replayed; they never consume a round.

Set `--promotion-margin` from your baseline spread
(`baseline_summary.json` reports the per-episode distribution), not from
intuition: with 1–3 episode windows, a margin below that spread promotes
on noise.

Every version lives under `runs/<run_id>/policies/vNNN.md`, decisions are
appended to `runs/<run_id>/policy_log.jsonl`, and the live policy is
`runs/<run_id>/POLICY.md` — the repo-level file is only a seed, so runs never
contaminate each other. Episodes whose plan coverage
(`planned_tick_fraction` in `summary.json`) falls below the gate are excluded
from learning entirely.

### Reading results honestly

Run the vocabulary baselines first. If `search` finds a fixed macro loop
that beats the LLM actor's median distance — likely; early experiments
already found one — the realtime vision layer is not adding control
information at these latencies, and the interesting experiment becomes
"policy-as-program": have the learner emit a deterministic loop instead of
prose and A/B it against live re-planning through the same arena.

## Artifacts

```
runs/<run_id>/
  config.json                exact configuration used
  controller.json            exact canonical FSM, when using `fsm`
  controller_manifest.json   controller/protocol/source hashes
  experiment_manifest.json   frozen candidate lineage, when supplied
  fsm_run_summary.json       requested/completed episodes, completion status,
                             episode hashes, and metric medians for FSM runs
  source_snapshot/           exact source on the frozen FSM execution path
  POLICY.md                  live policy (run-local)
  policies/vNNN.md           every policy version
  policy_log.jsonl           drafts, evaluations, promotions, reverts
  episodes/NNNN/
    summary.json             distances, terminal reason, request stats,
                             planned_tick_fraction, latency p50/p95 (episode)
                             plus rolling run-wide p95
    events.jsonl             one record per 100 ms tick (action, source,
                             keys, state, frame path)
    actor_requests.jsonl     sent/completed/failed/rejected/canceled per
                             request with latency, token usage, raw response,
                             reject reason
    frames/NNNNNN.png        per-tick screenshots
    learner_input.json       evidence windows shown to the learner
    learner_output.json      learner response and validation result
```

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

The unit suite uses fake environments and synthetic trajectories. Do not run
commands or tests that launch `QWOPEnvironment`, Chrome, or the game unless live
execution is explicitly intended.

## Repo-local Codex workflow

Normal engineering remains the default, so the same Codex window can edit and
improve this harness without entering controller optimization. Invoke
`$qwop-fsm-research` explicitly only when you want the candidate workflow. Its
maintained schema, observation, evaluation, and ledger guidance lives under
`.agents/skills/qwop-fsm-research/`; dynamic candidate knowledge remains in
ignored experiment/run artifacts rather than becoming persistent agent
instructions.

## Known limitations

- Headless Chrome breaks this engine's fixed-timestep loop (sim time races
  wall time); use a visible window.
- The bundled game spawns the runner in a collapsed pose; distances are
  measured from that settle point.
- The actor sees three cropped panes plus scalar state, not a continuous
  video; fast transients between frames are invisible to it.
- The FSM runtime and observation contract are offline-tested but have not yet
  been evaluated against a live episode in this implementation pass.
- The Codex iteration registry, completion gate, lineage, and selection logic
  are offline-tested, but no candidate has yet completed the live three-episode
  loop in this implementation pass.
- The thinker protocol/compiler is offline-tested, but no provider transport,
  model response, or automatic incumbent/challenger FSM evaluation has run.
