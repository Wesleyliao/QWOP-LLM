# Controller schema

## Purpose

The controller artifact is data, not executable source. It must be small enough for a thinker to reason about, strict enough to validate before play, deterministic under replay, and expressive enough for timed gait phases and pose-triggered recovery.

## Version 1 shape

```json
{
  "schema_version": 1,
  "controller_id": "candidate-001",
  "tick_ms": 100,
  "initial_state": "phase_a",
  "states": {
    "phase_a": {
      "keys": ["q"],
      "min_ticks": 2,
      "max_ticks": 5,
      "transitions": [
        {
          "to": "phase_b",
          "when": {
            "feature": "pose.left_foot_ahead",
            "op": ">=",
            "value": 1.0
          }
        }
      ],
      "timeout_state": "phase_b"
    },
    "phase_b": {
      "keys": [],
      "min_ticks": 1,
      "max_ticks": 3,
      "transitions": [],
      "timeout_state": "phase_a"
    }
  }
}
```

This is a structural illustration, not a recommended gait.

## Invariants

- `schema_version` is exactly `1` until a migration is deliberately introduced.
- `controller_id` is a 1-128 character stable identifier. Content hashing is recorded separately.
- `tick_ms` is exactly `100` in version 1.
- State names are unique non-empty identifiers, and `initial_state` names an existing state.
- `keys` is duplicate-free, order-insensitive, and canonicalized in `q`, `w`, `o`, `p` order. Version 1 accepts only the existing runtime masks: `qw`, `qo`, `qp`, `q`, `wo`, `wp`, `w`, `op`, `o`, `p`, and no keys.
- `min_ticks` and `max_ticks` are bounded positive integers with `min_ticks <= max_ticks`.
- `timeout_state` names an existing state and guarantees progress when no guard fires.
- Transitions are evaluated in listed order after `min_ticks`; the first true guard wins. At `max_ticks`, `timeout_state` wins.
- All transition targets exist. Every condition is finite, typed, depth-bounded, and references an allowed observation feature.
- Unknown fields are rejected so misspellings do not silently change behavior.

Version 1 limits are: 1-32 states, 0-16 transitions per state, 1-1000 for each tick bound, at most 8 children in an `all`/`any` group, condition depth at most 4, at most 128 condition nodes across the controller, and at most 64 KiB of canonical JSON. State names match `^[A-Za-z][A-Za-z0-9_-]{0,63}$`.

## Conditions

A leaf comparison has exactly:

```json
{"feature": "pose.torso_angle", "op": ">", "value": 0.35}
```

Supported comparison operators are `<`, `<=`, `>`, `>=`, `==`, and `!=`.

Boolean composition uses exactly one of these shapes:

```json
{"all": [<condition>, <condition>]}
{"any": [<condition>, <condition>]}
{"not": <condition>}
```

Empty `all`/`any` groups, non-finite thresholds, excessive nesting, and unsupported features are invalid. Timing belongs in `min_ticks`/`max_ticks`, rather than a second timing expression language.

## Exact tick semantics

`state_tick` is the number of complete 100 ms intervals already emitted in the current state. It starts at `0` on reset and on every transition, including a self-transition.

At the beginning of each control tick, using the newly read pre-action observation:

1. If `state_tick >= max_ticks`, transition to `timeout_state`.
2. Otherwise, if `state_tick >= min_ticks`, evaluate guards in listed order and take the first true guard.
3. A transition changes state, resets `state_tick` to `0`, and does not recursively evaluate the destination state on the same tick.
4. Emit the selected state's key mask for one interval, record the trace, then increment `state_tick` by one.

Consequently, a state emits at least `min_ticks` and at most `max_ticks` intervals. Timeout has priority at the maximum boundary. Conditions always inspect state from before the emitted action, never the result of that same action.

## Complexity ordering

When a task asks for the “smallest” controller without another definition, compare the tuple `(state count, transition count, condition-node count, canonical JSON bytes)` lexicographically.

## Normative implementation

The checked-in machine-readable shape at `src/qwop_llm/controller_schema.json` and strict semantic validator in `src/qwop_llm/fsm.py` are authoritative. Validate artifacts through `main.py validate-controller`; this reference explains semantics but must not become a second validator. If the prose and runtime disagree, stop and reconcile them before producing candidates.

## Runtime result

For each tick, the interpreter returns the current key mask plus trace metadata: controller ID, state name, state tick, selected transition if any, and whether it was guard- or timeout-driven. Reset returns exactly to `initial_state` with a fresh state-tick counter.
