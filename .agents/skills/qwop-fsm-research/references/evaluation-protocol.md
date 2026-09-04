# Evaluation protocol

## Offline gate

Before live play, require strict schema validation, canonical serialization,
and deterministic interpreter tests. For controller DSL/runtime releases,
require all of the following:

1. Strict schema validation and canonical serialization.
2. Deterministic replay: identical controller and observations produce identical actions and transition traces.
3. Reset, minimum-duration, timeout, guard-priority, malformed-condition, and unknown-feature tests.
4. Synthetic trajectories covering each state and transition, including recovery paths.
5. A controller complexity report: states, transitions, condition nodes, reachable states, and key masks.

For each generated candidate, validation is mandatory. If a candidate changes
a guard, timeout, or transition target, targeted synthetic replay through every
changed path is also mandatory. Additional replay is optional for key-mask or
duration-only changes. The registrar labels schema-only validation honestly; it
does not pretend every candidate edge was covered automatically. Offline
success establishes implementation correctness, not QWOP performance.

## Live evaluation gate

Live browser/game or model execution requires explicit user authorization. When authorized, separate exploration from evaluation:

- Exploration proposes named candidates with a parent, one hypothesis-driven change set, and a predicted effect. Prefer one small mutation; record every computed diff operation when a structural change is justified.
- Evaluation freezes the controller and thinker. It does not generate new actions or edits during an episode.
- Treat an action as applied only after the environment's `set_action` call
  returns. Persist and verify each applied timestamp and schedule lateness,
  each inter-action interval, and the final action-to-terminal-observation
  hold. Derive tick overruns only from persisted action applications beyond
  the declared tolerance, and reject runs that exceed any predeclared timing
  gate.
- Formal comparisons use matched, repeated incumbent/challenger episodes. The
  Codex authoring v1 loop instead records a clearly labeled exploratory
  development selection from one complete three-episode candidate run; it must
  not call that a formal promotion.
- Set promotion thresholds using measured fixed-controller/reset variance.
- Preserve failures and low-coverage runs; exclude them only by a predeclared rule.

## Metrics

Use a staged report rather than terminal distance alone:

1. Execution validity and controller coverage.
2. Upright survival time.
3. Forward-distance area under the trajectory.
4. Maximum forward distance and milestones.
5. Terminal/net distance.
6. Fall/recovery onset and controller state at failure.

Always compare against no-op, random actions, deterministic short loops, and a non-LLM search baseline at comparable episode budgets.

## Attribution

Change one experimental layer at a time: runtime/schema, thinker prompt/context, controller mutation, or evaluation rule. A run with source changes during evaluation is exploratory and cannot support a clean promotion claim.
