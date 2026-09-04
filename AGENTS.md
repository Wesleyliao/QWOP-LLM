# QWOP-LLM Repository Instructions

## Default mode

- Treat ordinary software engineering as the default: inspect the current tree, preserve unrelated changes, implement the requested scope, and run proportionate offline tests.
- Enter the specialized controller-research workflow only when the user explicitly invokes `$qwop-fsm-research`.
- Editing `.agents/skills/qwop-fsm-research/` is ordinary skill maintenance. Do not invoke the skill merely because its files are being edited.

## Execution boundary

- Never launch Chrome, Selenium, the bundled game, `main.py fsm`, `main.py run`, `main.py baseline`, `main.py search`, or any paid/model API request unless the user explicitly authorizes live execution in the current request.
- Unit tests, static validation, parsers, saved-artifact analysis, and synthetic trajectory replay are offline and may run normally.
- Read API credentials only through the application's environment-variable path. Never print, persist, or copy credentials into prompts, fixtures, configuration, or reports.
- Preserve raw artifacts under `runs/`; do not rewrite or delete prior runs during analysis.

## Architecture boundaries

- The hosted LLM is an outer-loop thinker that proposes a bounded, declarative controller artifact.
- A local deterministic interpreter owns the real-time 100 ms action loop. No network call belongs on its control path.
- Controller candidates may choose only the supported QWOP key mask and typed transition language; they must not contain arbitrary executable code or rewrite the runtime.
- Keep runtime code in `src/qwop_llm/`, controller artifacts in `controllers/`, experiment definitions and curated results in `experiments/`, and raw output in `runs/`.
- Dynamic `ledger.jsonl`, `drafts/`, `thinker_requests/`, and `candidates/` paths below an experiment directory are ignored local workspaces. They persist only in the same checkout. Promote reviewed, immutable results deliberately instead of treating a working history as repository configuration.
- Keep mutable champions, histories, and episode results out of `AGENTS.md` and skill references.

## Research integrity

- Distinguish Codex-assisted engineering from the evaluated context-only thinker. Codex can inspect the repository; the evaluated thinker may receive only its frozen, logged experiment context.
- Record the source commit, controller hash, schema version, model and decoding settings, prompt version, exact mutation, and evaluation result for comparative experiments.
- For specialized Codex authoring, prefer the strongest available coding model and a high reasoning setting as a user/session choice. Do not pin that choice repository-wide or change the default for ordinary development.
- If Codex does not expose its exact model revision, reasoning setting, or full conversational context, record that limitation instead of guessing. Such proposals remain non-reproducible and ineligible for attribution claims.
- Do not change the harness, controller schema, prompt, and candidate simultaneously when attributing an improvement.
- Treat examples containing known QWOP gait knowledge as a prior-assisted condition, not pure discovery.

## Offline verification

- Full offline suite: `.venv/bin/python -m pytest tests/ -q`
- Prefer focused test files while iterating, followed by the full offline suite before handoff.
- Tests that instantiate `QWOPEnvironment`, Selenium, or the game are live tests even when launched through pytest; do not run them without explicit authorization.
