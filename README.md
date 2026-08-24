# QWOP-LLM

A realtime harness that lets a hosted vision LLM learn to play QWOP through
in-context learning — no fine-tuning. The game runs at a fixed 100 ms action
clock; the model plans macro-actions ahead of time so network latency never
blocks the game. After each episode a learner reviews the evidence and drafts
a strategy update, which is only promoted after beating the incumbent policy
over matched evaluation episodes.

## Architecture

```
main.py                 CLI entry point
src/qwop_llm/
  config.py             timings, action space, models, paths
  environment.py        Chrome/Selenium adapter: CDP keys, screenshots,
                        intro-overlay dismissal, engine-running probe
  scheduler.py          absolute-slot action queue, stale-plan rejection,
                        hold/noop fallback, request cadence
  observation.py        frame ring; athlete-cropped annotated panes
  actor.py              multimodal client; macro-action plan parsing
  macros.py             macro vocabulary -> deterministic 100 ms expansion
  recorder.py           runs/<id>/ JSONL event streams, frames, summaries
  learner.py            after-episode candidate policy drafting
  arena.py              incumbent/challenger promotion gate, policy log
  runner.py             asyncio coordination, latency-adaptive timing
prompts/                actor.txt, learner.txt
game/                   bundled QWOP-RL game assets
host_game.py            standalone game server (the harness hosts its own)
tests/                  unit tests (scheduler, parsing, macros, arena, ...)
```

The model never sends individual keys. It returns a plan of macro-actions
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

## Run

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

## Known limitations

- Headless Chrome breaks this engine's fixed-timestep loop (sim time races
  wall time); use a visible window.
- The bundled game spawns the runner in a collapsed pose; distances are
  measured from that settle point.
- The actor sees three cropped panes plus scalar state, not a continuous
  video; fast transients between frames are invisible to it.
