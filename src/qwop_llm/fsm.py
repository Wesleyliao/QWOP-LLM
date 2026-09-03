"""Bounded, deterministic finite-state controllers for QWOP.

The controller format is deliberately data-only.  This module never evaluates
controller-provided source code: it validates a small JSON language, compiles
it into immutable records, and interprets those records once per control tick.

Version 1's tick order is important.  A newly read observation may cause one
pre-action transition, the destination state's action is emitted immediately,
and only then is its ``state_tick`` incremented.  Destination transitions are
never evaluated recursively during the same tick.  ``cycle_count`` is runtime
metadata: it increments on every transition into ``initial_state`` (including
a self-transition) and resets to zero with the rest of the machine.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Literal

from .config import ACTION_KEYS


SCHEMA_VERSION = 1
TICK_MS = 100
MAX_STATES = 32
MAX_TRANSITIONS_PER_STATE = 16
MAX_TICKS = 1000
MAX_CONDITION_CHILDREN = 8
MAX_CONDITION_DEPTH = 4
MAX_CONDITION_NODES = 128
MAX_CANONICAL_BYTES = 64 * 1024

STATE_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
QWOP_KEY_ORDER = "qwop"
COMPARISON_OPERATORS = frozenset(("<", "<=", ">", ">=", "==", "!="))

_ROOT_FIELDS = frozenset(
    ("schema_version", "controller_id", "tick_ms", "initial_state", "states")
)
_STATE_FIELDS = frozenset(
    ("keys", "min_ticks", "max_ticks", "transitions", "timeout_state")
)
_TRANSITION_FIELDS = frozenset(("to", "when"))
_LEAF_FIELDS = frozenset(("feature", "op", "value"))


@dataclass(frozen=True)
class ValidationIssue:
    """One validation failure, located with a JSONPath-like path."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


class ControllerValidationError(ValueError):
    """Raised when a controller artifact violates the version 1 contract."""

    def __init__(self, issues: Collection[ValidationIssue] | ValidationIssue | str):
        if isinstance(issues, str):
            normalized = (ValidationIssue("$", issues),)
        elif isinstance(issues, ValidationIssue):
            normalized = (issues,)
        else:
            normalized = tuple(issues)
        if not normalized:
            normalized = (ValidationIssue("$", "invalid controller"),)
        self.issues = normalized
        detail = "\n".join(f"  - {issue}" for issue in normalized)
        super().__init__(f"controller validation failed:\n{detail}")


class ObservationError(ValueError):
    """Raised when a tick observation is missing, malformed, or non-finite."""


@dataclass(frozen=True)
class Condition:
    """A compiled condition node from the bounded condition language."""

    kind: Literal["comparison", "all", "any", "not"]
    feature: str | None = None
    op: str | None = None
    value: int | float | None = None
    children: tuple[Condition, ...] = ()

    def evaluate(self, observation: Mapping[str, int | float]) -> bool:
        if self.kind == "all":
            return all(child.evaluate(observation) for child in self.children)
        if self.kind == "any":
            return any(child.evaluate(observation) for child in self.children)
        if self.kind == "not":
            return not self.children[0].evaluate(observation)

        # Validation guarantees that comparison fields are populated.
        assert self.feature is not None
        assert self.op is not None
        expected = self.value
        try:
            actual = observation[self.feature]
        except KeyError as exc:
            raise ObservationError(
                f"missing feature required by controller: {self.feature!r}"
            ) from exc

        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            raise ObservationError(
                f"feature {self.feature!r} must be numeric; "
                f"got {type(actual).__name__}"
            )

        if self.op == "<":
            return actual < expected  # type: ignore[operator]
        if self.op == "<=":
            return actual <= expected  # type: ignore[operator]
        if self.op == ">":
            return actual > expected  # type: ignore[operator]
        if self.op == ">=":
            return actual >= expected  # type: ignore[operator]
        if self.op == "==":
            return actual == expected
        if self.op == "!=":
            return actual != expected
        raise AssertionError(f"unvalidated comparison operator: {self.op!r}")

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "comparison":
            return {"feature": self.feature, "op": self.op, "value": self.value}
        if self.kind == "not":
            return {"not": self.children[0].to_dict()}
        return {self.kind: [child.to_dict() for child in self.children]}

    @property
    def node_count(self) -> int:
        return 1 + sum(child.node_count for child in self.children)


@dataclass(frozen=True)
class TransitionSpec:
    to: str
    when: Condition

    def to_dict(self) -> dict[str, Any]:
        return {"to": self.to, "when": self.when.to_dict()}


@dataclass(frozen=True)
class StateSpec:
    name: str
    keys: tuple[str, ...]
    action_index: int
    min_ticks: int
    max_ticks: int
    transitions: tuple[TransitionSpec, ...]
    timeout_state: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "keys": list(self.keys),
            "min_ticks": self.min_ticks,
            "max_ticks": self.max_ticks,
            "transitions": [transition.to_dict() for transition in self.transitions],
            "timeout_state": self.timeout_state,
        }


@dataclass(frozen=True)
class ControllerSpec:
    """An immutable, fully validated version 1 controller."""

    schema_version: int
    controller_id: str
    tick_ms: int
    initial_state: str
    states: Mapping[str, StateSpec]
    referenced_features: frozenset[str]
    transition_count: int
    condition_node_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "controller_id": self.controller_id,
            "tick_ms": self.tick_ms,
            "initial_state": self.initial_state,
            "states": {
                name: state.to_dict()
                for name, state in self.states.items()
            },
        }

    @property
    def canonical_json(self) -> str:
        return canonical_json(self)

    @property
    def sha256(self) -> str:
        return controller_sha256(self)

    @property
    def complexity(self) -> tuple[int, int, int, int]:
        """Normative lexicographic complexity tuple for version 1."""

        return (
            len(self.states),
            self.transition_count,
            self.condition_node_count,
            len(self.canonical_json.encode("utf-8")),
        )

    def save(self, path: str | Path) -> None:
        save_controller(self, path)


@dataclass(frozen=True)
class TransitionTrace:
    """The single pre-action transition selected for a control tick."""

    kind: Literal["guard", "timeout"]
    from_state: str
    to_state: str
    from_state_tick: int
    transition_index: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "from_state_tick": self.from_state_tick,
            "transition_index": self.transition_index,
        }


@dataclass(frozen=True)
class TickResult:
    """Action and replay trace produced for one complete control interval."""

    controller_id: str
    action_index: int
    keys: tuple[str, ...]
    state_name: str
    state_tick: int
    total_tick: int
    cycle_count: int
    transition: TransitionTrace | None

    def trace_dict(self) -> dict[str, Any]:
        return {
            "controller_id": self.controller_id,
            "action_index": self.action_index,
            "keys": list(self.keys),
            "state_name": self.state_name,
            "state_tick": self.state_tick,
            "total_tick": self.total_tick,
            "cycle_count": self.cycle_count,
            "transition": self.transition.to_dict() if self.transition else None,
        }


def _canonical_dumps(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def canonical_json(controller: ControllerSpec | Mapping[str, Any]) -> str:
    """Return deterministic UTF-8 JSON text with sorted, compact object keys.

    A mapping is serialized syntactically as supplied.  For semantic
    normalization (notably QWOP key ordering), validate it first and pass the
    returned :class:`ControllerSpec`.
    """

    value: Any = (
        controller.to_dict() if isinstance(controller, ControllerSpec) else controller
    )
    if not isinstance(value, Mapping):
        raise TypeError("controller must be a ControllerSpec or mapping")
    try:
        return _canonical_dumps(value)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ControllerValidationError(
            f"controller must contain only JSON-compatible finite values ({exc})"
        ) from exc


def controller_sha256(controller: ControllerSpec | Mapping[str, Any]) -> str:
    """SHA-256 of :func:`canonical_json`, returned as lowercase hex."""

    return hashlib.sha256(canonical_json(controller).encode("utf-8")).hexdigest()


def save_controller(controller: ControllerSpec, path: str | Path) -> None:
    """Write a validated controller in canonical form, without extra bytes."""

    if not isinstance(controller, ControllerSpec):
        raise TypeError("save_controller requires a validated ControllerSpec")
    Path(path).write_text(controller.canonical_json, encoding="utf-8")


class _DuplicateKeyError(ValueError):
    pass


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value!r}")


def load_controller(
    source: Mapping[str, Any] | str | Path,
    *,
    allowed_features: Collection[str],
) -> ControllerSpec:
    """Load and validate a controller mapping or UTF-8 JSON file.

    Strings are treated as filesystem paths, never as executable code or
    implicit JSON snippets.  Use ``json.loads`` explicitly when in-memory JSON
    text is desired, then pass the resulting mapping.
    """

    if isinstance(source, Mapping):
        data = source
    elif isinstance(source, (str, Path)):
        path = Path(source)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ControllerValidationError(
                ValidationIssue("$", f"cannot read controller file {path}: {exc}")
            ) from exc
        try:
            data = json.loads(
                text,
                object_pairs_hook=_object_without_duplicate_keys,
                parse_constant=_reject_json_constant,
            )
        except (
            json.JSONDecodeError,
            _DuplicateKeyError,
            ValueError,
            RecursionError,
        ) as exc:
            if isinstance(exc, json.JSONDecodeError):
                detail = f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
            else:
                detail = f"invalid JSON: {exc}"
            raise ControllerValidationError(ValidationIssue("$", detail)) from exc
    else:
        raise TypeError("source must be a controller mapping or filesystem path")
    return validate_controller(data, allowed_features=allowed_features)


class _Validator:
    def __init__(self, allowed_features: Collection[str]):
        try:
            allowed = frozenset(allowed_features)
        except TypeError as exc:
            raise TypeError("allowed_features must be a collection of strings") from exc
        if any(not isinstance(name, str) or not name for name in allowed):
            raise ValueError("allowed_features must contain only non-empty strings")
        self.allowed_features = allowed
        self.issues: list[ValidationIssue] = []
        self.referenced_features: set[str] = set()
        self.condition_node_count = 0

    def fail(self, path: str, message: str) -> None:
        self.issues.append(ValidationIssue(path, message))

    def exact_fields(
        self,
        value: Mapping[str, Any],
        expected: frozenset[str],
        path: str,
    ) -> None:
        keys = set(value)
        for field in sorted(expected - keys):
            self.fail(path, f"missing required field {field!r}")
        for field in sorted(keys - expected, key=repr):
            self.fail(path, f"unknown field {field!r}")

    def condition(self, value: Any, path: str, depth: int = 1) -> Condition | None:
        self.condition_node_count += 1
        if depth > MAX_CONDITION_DEPTH:
            self.fail(path, f"condition depth exceeds maximum {MAX_CONDITION_DEPTH}")
            return None
        if not isinstance(value, Mapping):
            self.fail(path, "condition must be an object")
            return None

        keys = set(value)
        if keys & _LEAF_FIELDS:
            self.exact_fields(value, _LEAF_FIELDS, path)
            if keys != _LEAF_FIELDS:
                return None
            feature = value["feature"]
            op = value["op"]
            threshold = value["value"]
            valid = True
            if not isinstance(feature, str) or not feature:
                self.fail(f"{path}.feature", "must be a non-empty string")
                valid = False
            elif feature not in self.allowed_features:
                self.fail(
                    f"{path}.feature",
                    f"unsupported feature {feature!r}; it is not in the runtime allowlist",
                )
                valid = False
            else:
                self.referenced_features.add(feature)
            if not isinstance(op, str) or op not in COMPARISON_OPERATORS:
                self.fail(
                    f"{path}.op",
                    f"must be one of {sorted(COMPARISON_OPERATORS)!r}",
                )
                valid = False
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                self.fail(f"{path}.value", "must be a finite number")
                valid = False
            elif isinstance(threshold, float) and not math.isfinite(threshold):
                self.fail(f"{path}.value", "must be finite")
                valid = False
            if not valid:
                return None
            return Condition(
                kind="comparison", feature=feature, op=op, value=threshold
            )

        operators = keys & {"all", "any", "not"}
        if len(operators) != 1 or len(keys) != 1:
            self.fail(
                path,
                "condition must be exactly one comparison, 'all', 'any', or 'not' shape",
            )
            return None
        kind = next(iter(operators))
        child_value = value[kind]
        if kind == "not":
            child = self.condition(child_value, f"{path}.not", depth + 1)
            if child is None:
                return None
            return Condition(kind="not", children=(child,))

        if not isinstance(child_value, list):
            self.fail(f"{path}.{kind}", "must be an array of conditions")
            return None
        if not 1 <= len(child_value) <= MAX_CONDITION_CHILDREN:
            self.fail(
                f"{path}.{kind}",
                f"must contain 1-{MAX_CONDITION_CHILDREN} conditions",
            )
            return None
        children: list[Condition] = []
        valid = True
        for index, child_value_item in enumerate(child_value):
            child = self.condition(
                child_value_item, f"{path}.{kind}[{index}]", depth + 1
            )
            if child is None:
                valid = False
            else:
                children.append(child)
        if not valid:
            return None
        return Condition(kind=kind, children=tuple(children))  # type: ignore[arg-type]

    def transition(self, value: Any, path: str) -> TransitionSpec | None:
        if not isinstance(value, Mapping):
            self.fail(path, "transition must be an object")
            return None
        self.exact_fields(value, _TRANSITION_FIELDS, path)
        if set(value) != _TRANSITION_FIELDS:
            return None
        target = value["to"]
        valid = True
        if not isinstance(target, str) or not STATE_NAME_RE.fullmatch(target):
            self.fail(f"{path}.to", "must be a valid state name")
            valid = False
        condition = self.condition(value["when"], f"{path}.when")
        if condition is None:
            valid = False
        if not valid:
            return None
        return TransitionSpec(to=target, when=condition)

    def state(self, name: str, value: Any, path: str) -> StateSpec | None:
        if not isinstance(value, Mapping):
            self.fail(path, "state must be an object")
            return None
        self.exact_fields(value, _STATE_FIELDS, path)
        if set(value) != _STATE_FIELDS:
            return None
        valid = True

        raw_keys = value["keys"]
        keys: tuple[str, ...] = ()
        action_index = -1
        if not isinstance(raw_keys, list):
            self.fail(f"{path}.keys", "must be an array")
            valid = False
        else:
            bad_keys = [
                key
                for key in raw_keys
                if not isinstance(key, str) or key not in QWOP_KEY_ORDER
            ]
            if bad_keys:
                self.fail(
                    f"{path}.keys",
                    f"contains unsupported keys {bad_keys!r}; allowed keys are q, w, o, p",
                )
                valid = False
            string_keys = [key for key in raw_keys if isinstance(key, str)]
            if len(string_keys) != len(set(string_keys)):
                self.fail(f"{path}.keys", "must not contain duplicate keys")
                valid = False
            if len(raw_keys) > len(QWOP_KEY_ORDER):
                self.fail(f"{path}.keys", "may contain at most four keys")
                valid = False
            if all(isinstance(key, str) and key in QWOP_KEY_ORDER for key in raw_keys):
                key_set = frozenset(raw_keys)
                keys = tuple(key for key in QWOP_KEY_ORDER if key in key_set)
                action_by_mask = {
                    frozenset(action): index for index, action in enumerate(ACTION_KEYS)
                }
                if key_set not in action_by_mask:
                    mask = "".join(keys) or "none"
                    self.fail(
                        f"{path}.keys",
                        f"key mask {mask!r} is not in the supported action space",
                    )
                    valid = False
                else:
                    action_index = action_by_mask[key_set]

        min_ticks = value["min_ticks"]
        max_ticks = value["max_ticks"]
        for field_name, tick_value in (
            ("min_ticks", min_ticks),
            ("max_ticks", max_ticks),
        ):
            if type(tick_value) is not int or not 1 <= tick_value <= MAX_TICKS:
                self.fail(
                    f"{path}.{field_name}",
                    f"must be an integer from 1 to {MAX_TICKS}",
                )
                valid = False
        if (
            type(min_ticks) is int
            and type(max_ticks) is int
            and min_ticks > max_ticks
        ):
            self.fail(f"{path}.min_ticks", "must be less than or equal to max_ticks")
            valid = False

        raw_transitions = value["transitions"]
        transitions: list[TransitionSpec] = []
        if not isinstance(raw_transitions, list):
            self.fail(f"{path}.transitions", "must be an array")
            valid = False
        else:
            if len(raw_transitions) > MAX_TRANSITIONS_PER_STATE:
                self.fail(
                    f"{path}.transitions",
                    f"may contain at most {MAX_TRANSITIONS_PER_STATE} transitions",
                )
                valid = False
            for index, raw_transition in enumerate(raw_transitions):
                transition = self.transition(
                    raw_transition, f"{path}.transitions[{index}]"
                )
                if transition is None:
                    valid = False
                else:
                    transitions.append(transition)

        timeout_state = value["timeout_state"]
        if not isinstance(timeout_state, str) or not STATE_NAME_RE.fullmatch(timeout_state):
            self.fail(f"{path}.timeout_state", "must be a valid state name")
            valid = False

        if not valid:
            return None
        return StateSpec(
            name=name,
            keys=keys,
            action_index=action_index,
            min_ticks=min_ticks,
            max_ticks=max_ticks,
            transitions=tuple(transitions),
            timeout_state=timeout_state,
        )


def validate_controller(
    data: Mapping[str, Any],
    *,
    allowed_features: Collection[str],
) -> ControllerSpec:
    """Strictly validate and compile a version 1 controller mapping."""

    validator = _Validator(allowed_features)
    if not isinstance(data, Mapping):
        raise ControllerValidationError(ValidationIssue("$", "controller must be an object"))

    # This both defines the byte-count representation and rejects values that
    # are not representable in strict JSON (including NaN and Infinity).
    try:
        raw_canonical = _canonical_dumps(data)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ControllerValidationError(
            ValidationIssue(
                "$", f"must contain only JSON-compatible finite values ({exc})"
            )
        ) from exc
    if raw_canonical and len(raw_canonical.encode("utf-8")) > MAX_CANONICAL_BYTES:
        validator.fail(
            "$",
            f"canonical JSON exceeds {MAX_CANONICAL_BYTES} bytes",
        )

    validator.exact_fields(data, _ROOT_FIELDS, "$")

    schema_version = data.get("schema_version")
    if "schema_version" in data and (
        type(schema_version) is not int or schema_version != SCHEMA_VERSION
    ):
        validator.fail("$.schema_version", f"must be exactly {SCHEMA_VERSION}")

    controller_id = data.get("controller_id")
    if "controller_id" in data and (
        not isinstance(controller_id, str) or not 1 <= len(controller_id) <= 128
    ):
        validator.fail("$.controller_id", "must be a string of 1-128 characters")

    tick_ms = data.get("tick_ms")
    if "tick_ms" in data and (type(tick_ms) is not int or tick_ms != TICK_MS):
        validator.fail("$.tick_ms", f"must be exactly {TICK_MS}")

    initial_state = data.get("initial_state")
    if "initial_state" in data and (
        not isinstance(initial_state, str) or not STATE_NAME_RE.fullmatch(initial_state)
    ):
        validator.fail("$.initial_state", "must be a valid state name")

    raw_states = data.get("states")
    compiled_states: dict[str, StateSpec] = {}
    declared_names: set[str] = set()
    if "states" in data:
        if not isinstance(raw_states, Mapping):
            validator.fail("$.states", "must be an object")
        else:
            if not 1 <= len(raw_states) <= MAX_STATES:
                validator.fail("$.states", f"must contain 1-{MAX_STATES} states")
            for raw_name, raw_state in raw_states.items():
                if not isinstance(raw_name, str) or not STATE_NAME_RE.fullmatch(raw_name):
                    validator.fail(
                        f"$.states[{raw_name!r}]",
                        "state name must match ^[A-Za-z][A-Za-z0-9_-]{0,63}$",
                    )
                    continue
                declared_names.add(raw_name)
                state = validator.state(raw_name, raw_state, f"$.states.{raw_name}")
                if state is not None:
                    compiled_states[raw_name] = state

    if isinstance(initial_state, str) and declared_names and initial_state not in declared_names:
        validator.fail("$.initial_state", f"unknown state {initial_state!r}")

    # Target and graph checks need the complete set of declared names, but do
    # not depend on every state's local fields compiling successfully.
    for name, state in compiled_states.items():
        if state.timeout_state not in declared_names:
            validator.fail(
                f"$.states.{name}.timeout_state",
                f"unknown state {state.timeout_state!r}",
            )
        for index, transition in enumerate(state.transitions):
            if transition.to not in declared_names:
                validator.fail(
                    f"$.states.{name}.transitions[{index}].to",
                    f"unknown state {transition.to!r}",
                )

    if validator.condition_node_count > MAX_CONDITION_NODES:
        validator.fail(
            "$.states",
            f"controller has {validator.condition_node_count} condition nodes; "
            f"maximum is {MAX_CONDITION_NODES}",
        )

    graph_ready = (
        isinstance(initial_state, str)
        and initial_state in compiled_states
        and declared_names == set(compiled_states)
        and all(
            state.timeout_state in declared_names
            and all(transition.to in declared_names for transition in state.transitions)
            for state in compiled_states.values()
        )
    )
    if graph_ready:
        reachable = {initial_state}
        frontier = [initial_state]
        while frontier:
            name = frontier.pop()
            state = compiled_states[name]
            targets = [state.timeout_state]
            targets.extend(transition.to for transition in state.transitions)
            for target in targets:
                if target not in reachable:
                    reachable.add(target)
                    frontier.append(target)
        unreachable = sorted(declared_names - reachable)
        if unreachable:
            validator.fail(
                "$.states",
                f"unreachable states from initial_state {initial_state!r}: {unreachable!r}",
            )

    if validator.issues:
        raise ControllerValidationError(validator.issues)

    # All required fields and types are known here; casts would only obscure
    # the one-to-one relationship with the validated JSON.
    spec = ControllerSpec(
        schema_version=schema_version,
        controller_id=controller_id,
        tick_ms=tick_ms,
        initial_state=initial_state,
        states=MappingProxyType(dict(compiled_states)),
        referenced_features=frozenset(validator.referenced_features),
        transition_count=sum(len(state.transitions) for state in compiled_states.values()),
        condition_node_count=validator.condition_node_count,
    )
    # Key arrays are semantically sets and are normalized to q,w,o,p order.
    # Confirm the normalized artifact still honors the same byte limit.
    if len(spec.canonical_json.encode("utf-8")) > MAX_CANONICAL_BYTES:
        raise ControllerValidationError(
            ValidationIssue("$", f"canonical JSON exceeds {MAX_CANONICAL_BYTES} bytes")
        )
    return spec


class FiniteStateController:
    """Deterministic interpreter for a validated :class:`ControllerSpec`."""

    def __init__(self, spec: ControllerSpec):
        if not isinstance(spec, ControllerSpec):
            raise TypeError("FiniteStateController requires a validated ControllerSpec")
        self.spec = spec
        self.reset()

    @classmethod
    def load(
        cls,
        source: Mapping[str, Any] | str | Path,
        *,
        allowed_features: Collection[str],
    ) -> FiniteStateController:
        return cls(load_controller(source, allowed_features=allowed_features))

    @property
    def state_name(self) -> str:
        return self._state_name

    @property
    def state_tick(self) -> int:
        return self._state_tick

    @property
    def total_tick(self) -> int:
        return self._total_tick

    @property
    def cycle_count(self) -> int:
        return self._cycle_count

    def reset(self) -> None:
        """Return exactly to the initial state with fresh counters."""

        self._state_name = self.spec.initial_state
        self._state_tick = 0
        self._total_tick = 0
        self._cycle_count = 0

    def _validate_observation(self, observation: Mapping[str, Any]) -> None:
        if not isinstance(observation, Mapping):
            raise ObservationError("observation must be a mapping")
        for feature, value in observation.items():
            if not isinstance(feature, str) or not feature:
                raise ObservationError("observation feature names must be non-empty strings")
            if type(value) is int:
                continue
            if type(value) is float and math.isfinite(value):
                continue
            raise ObservationError(
                f"feature {feature!r} must be a finite int or float; "
                f"got {value!r}"
            )
        for feature in self.spec.referenced_features:
            if feature not in observation:
                raise ObservationError(
                    f"missing feature required by controller: {feature!r}"
                )

    def step(self, observation: Mapping[str, int | float]) -> TickResult:
        """Select and emit one action using the normative pre-action order."""

        self._validate_observation(observation)
        source_state = self.spec.states[self._state_name]
        transition_trace: TransitionTrace | None = None

        if self._state_tick >= source_state.max_ticks:
            target = source_state.timeout_state
            transition_trace = TransitionTrace(
                kind="timeout",
                from_state=source_state.name,
                to_state=target,
                from_state_tick=self._state_tick,
                transition_index=None,
            )
        elif self._state_tick >= source_state.min_ticks:
            target = ""
            for index, transition in enumerate(source_state.transitions):
                if transition.when.evaluate(observation):
                    target = transition.to
                    transition_trace = TransitionTrace(
                        kind="guard",
                        from_state=source_state.name,
                        to_state=target,
                        from_state_tick=self._state_tick,
                        transition_index=index,
                    )
                    break
        else:
            target = ""

        if transition_trace is not None:
            self._state_name = target
            self._state_tick = 0
            if target == self.spec.initial_state:
                self._cycle_count += 1

        emitted_state = self.spec.states[self._state_name]
        emitted_state_tick = self._state_tick
        result = TickResult(
            controller_id=self.spec.controller_id,
            action_index=emitted_state.action_index,
            keys=emitted_state.keys,
            state_name=emitted_state.name,
            state_tick=emitted_state_tick,
            total_tick=self._total_tick,
            cycle_count=self._cycle_count,
            transition=transition_trace,
        )
        self._state_tick += 1
        self._total_tick += 1
        return result


# Concise alias for call sites and research notebooks.
FSMController = FiniteStateController


__all__ = [
    "COMPARISON_OPERATORS",
    "ControllerSpec",
    "ControllerValidationError",
    "FSMController",
    "FiniteStateController",
    "MAX_CANONICAL_BYTES",
    "MAX_CONDITION_CHILDREN",
    "MAX_CONDITION_DEPTH",
    "MAX_CONDITION_NODES",
    "MAX_STATES",
    "MAX_TICKS",
    "MAX_TRANSITIONS_PER_STATE",
    "ObservationError",
    "SCHEMA_VERSION",
    "StateSpec",
    "TICK_MS",
    "TickResult",
    "TransitionSpec",
    "TransitionTrace",
    "ValidationIssue",
    "canonical_json",
    "controller_sha256",
    "load_controller",
    "save_controller",
    "validate_controller",
]
