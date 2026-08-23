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

Any OpenAI-compatible chat-completions endpoint works. The API key is taken
from `QWOP_LLM_API_KEY`, `OPENAI_API_KEY`, or `GOOGLE_API_KEY`; keyless local
servers work with no key at all.

```bash
# Google Gemini free tier (generous enough at the default macro cadence)
export GOOGLE_API_KEY=...
.venv/bin/python main.py run --episodes 6 \
  --actor-model gemini-3.5-flash-lite \
  --learner-model gemini-3.1-flash-lite \
  --api-base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
  --plan-every-ms 4000 --max-episode-secs 30

# OpenAI
export OPENAI_API_KEY=...
.venv/bin/python main.py run --episodes 10

# Local (ollama/LM Studio/llama.cpp OpenAI-compatible server), no key needed
.venv/bin/python main.py run --episodes 5 \
  --api-base-url http://127.0.0.1:11434/v1/ --actor-model qwen2.5vl:7b
```

Useful flags: `--no-learning` (fixed policy), `--no-frames` (skip PNGs;
incompatible with learning), `--plan-delay-ms` (plan start floor — the runner
raises this automatically above observed p95 latency), `--eval-episodes`
(challenger evaluation window), `--max-episode-secs`, `--game-port`,
`--headless`, `--chrome-binary`.

## Learning protocol

1. Episode 1 runs with the seed policy (`POLICY.md` if present, else neutral).
2. The learner drafts a challenger policy from that episode's evidence
   (metrics + best-progress window + final-second screenshots).
3. The next `--eval-episodes` (default 2) episodes run the challenger.
4. The challenger is promoted only if its mean `net_distance` beats the
   incumbent's by `--promotion-margin` meters; otherwise it is reverted.
5. Repeat.

Every version lives under `runs/<run_id>/policies/vNNN.md`, decisions are
appended to `runs/<run_id>/policy_log.jsonl`, and the live policy is
`runs/<run_id>/POLICY.md` — the repo-level file is only a seed, so runs never
contaminate each other. Episodes whose plan coverage
(`planned_tick_fraction` in `summary.json`) falls below the gate are excluded
from learning entirely.

## Artifacts

```
runs/<run_id>/
  config.json                exact configuration used
  POLICY.md                  live policy (run-local)
  policies/vNNN.md           every policy version
  policy_log.jsonl           drafts, evaluations, promotions, reverts
  episodes/NNNN/
    summary.json             distances, terminal reason, request stats,
                             planned_tick_fraction, latency p95
    events.jsonl             one record per 100 ms tick (action, source,
                             keys, state, frame path)
    actor_requests.jsonl     sent/completed/failed/rejected per request
                             with latency, raw response, reject reason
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
