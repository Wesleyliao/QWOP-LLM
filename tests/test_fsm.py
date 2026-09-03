"""Offline contract tests for the bounded QWOP finite-state controller."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from qwop_llm.config import ACTION_KEYS
from qwop_llm.fsm import (
    ControllerValidationError,
    FSMController,
    FiniteStateController,
    MAX_CANONICAL_BYTES,
    ObservationError,
    canonical_json,
    controller_sha256,
    load_controller,
    validate_controller,
)


FEATURES = {"pose.x", "pose.y", "pose.ready"}


def comparison(
    feature: str = "pose.x", op: str = ">", value: int | float = 0.0
) -> dict:
    return {"feature": feature, "op": op, "value": value}


def state(
    keys: list[str],
    *,
    min_ticks: int = 1,
    max_ticks: int = 2,
    transitions: list[dict] | None = None,
    timeout_state: str,
) -> dict:
    return {
        "keys": keys,
        "min_ticks": min_ticks,
        "max_ticks": max_ticks,
        "transitions": transitions or [],
        "timeout_state": timeout_state,
    }


def valid_controller() -> dict:
    return {
        "schema_version": 1,
        "controller_id": "unit-controller",
        "tick_ms": 100,
        "initial_state": "phase_a",
        "states": {
            "phase_a": state(
                ["w", "q"],
                min_ticks=2,
                max_ticks=4,
                transitions=[{"to": "phase_b", "when": comparison()}],
                timeout_state="phase_b",
            ),
            "phase_b": state(
                [], min_ticks=1, max_ticks=2, timeout_state="phase_a"
            ),
        },
    }


def assert_invalid(controller: dict, message: str) -> None:
    with pytest.raises(ControllerValidationError, match=message):
        validate_controller(controller, allowed_features=FEATURES)


def test_schema_file_is_valid_json_and_encodes_v1_closed_objects():
    schema_path = Path(__file__).parents[1] / "src/qwop_llm/controller_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    assert schema["$schema"].endswith("2020-12/schema")
    assert schema["properties"]["schema_version"] == {"const": 1}
    assert schema["properties"]["tick_ms"] == {"const": 100}
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["state"]["additionalProperties"] is False
    assert schema["$defs"]["transition"]["additionalProperties"] is False
    assert schema["$defs"]["comparison"]["properties"]["value"] == {
        "type": "number"
    }


def test_schema_key_masks_exactly_match_runtime_with_order_insensitive_pairs():
    schema_path = Path(__file__).parents[1] / "src/qwop_llm/controller_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    schema_masks = schema["$defs"]["state"]["properties"]["keys"]["enum"]
    assert {frozenset(mask) for mask in schema_masks} == {
        frozenset(mask) for mask in ACTION_KEYS
    }
    assert all(len(mask) == len(set(mask)) for mask in schema_masks)
    for mask in ACTION_KEYS:
        if len(mask) == 2:
            assert list(mask) in schema_masks
            assert list(reversed(mask)) in schema_masks


def test_load_mapping_compiles_immutable_normalized_spec():
    source = valid_controller()
    spec = load_controller(source, allowed_features=FEATURES)

    assert spec.controller_id == "unit-controller"
    assert spec.schema_version == 1
    assert spec.tick_ms == 100
    assert spec.referenced_features == frozenset({"pose.x"})
    assert spec.states["phase_a"].keys == ("q", "w")
    assert spec.states["phase_a"].action_index == ACTION_KEYS.index("qw")
    assert spec.states["phase_b"].action_index == ACTION_KEYS.index("")
    assert spec.complexity[:3] == (2, 1, 1)

    source["states"]["phase_a"]["keys"] = ["p"]
    assert spec.states["phase_a"].keys == ("q", "w")
    with pytest.raises(TypeError):
        spec.states["new"] = spec.states["phase_a"]


def test_load_save_canonical_round_trip_and_hash(tmp_path):
    source = valid_controller()
    spec = validate_controller(source, allowed_features=FEATURES)
    path = tmp_path / "controller.json"
    spec.save(path)

    text = path.read_text(encoding="utf-8")
    assert text == spec.canonical_json
    assert "\n" not in text
    assert controller_sha256(spec) == hashlib.sha256(text.encode()).hexdigest()
    assert len(spec.sha256) == 64
    reloaded = load_controller(path, allowed_features=FEATURES)
    assert reloaded.to_dict() == spec.to_dict()
    assert reloaded.sha256 == spec.sha256


def test_load_wraps_invalid_utf8_as_controller_validation_error(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(ControllerValidationError, match="cannot read controller"):
        load_controller(path, allowed_features=FEATURES)


def test_recursive_mapping_is_rejected_at_controller_boundary():
    recursive: dict = {}
    recursive["self"] = recursive

    with pytest.raises(ControllerValidationError, match="JSON-compatible"):
        validate_controller(recursive, allowed_features=FEATURES)


def test_canonical_json_ignores_object_insertion_order():
    source = valid_controller()
    reordered = {
        "states": source["states"],
        "initial_state": source["initial_state"],
        "tick_ms": source["tick_ms"],
        "controller_id": source["controller_id"],
        "schema_version": source["schema_version"],
    }
    assert canonical_json(source) == canonical_json(reordered)
    assert controller_sha256(source) == controller_sha256(reordered)


def test_exact_minimum_tick_and_pre_action_guard_semantics():
    actor = FiniteStateController(
        validate_controller(valid_controller(), allowed_features=FEATURES)
    )

    first = actor.step({"pose.x": 1.0})
    second = actor.step({"pose.x": 1.0})
    transition_tick = actor.step({"pose.x": 1.0})

    assert [(first.state_name, first.state_tick), (second.state_name, second.state_tick)] == [
        ("phase_a", 0),
        ("phase_a", 1),
    ]
    assert first.transition is second.transition is None
    assert transition_tick.state_name == "phase_b"
    assert transition_tick.state_tick == 0
    assert transition_tick.action_index == ACTION_KEYS.index("")
    assert transition_tick.transition is not None
    assert transition_tick.transition.kind == "guard"
    assert transition_tick.transition.from_state == "phase_a"
    assert transition_tick.transition.to_state == "phase_b"
    assert transition_tick.transition.from_state_tick == 2
    assert transition_tick.transition.transition_index == 0
    assert actor.state_tick == 1


def test_timeout_has_priority_at_maximum_boundary():
    actor = FSMController(validate_controller(valid_controller(), allowed_features=FEATURES))

    emitted = [actor.step({"pose.x": 0.0}) for _ in range(4)]
    assert [(tick.state_name, tick.state_tick) for tick in emitted] == [
        ("phase_a", 0),
        ("phase_a", 1),
        ("phase_a", 2),
        ("phase_a", 3),
    ]

    # Although the guard is now true, state_tick == max_ticks means timeout wins.
    result = actor.step({"pose.x": 1.0})
    assert result.state_name == "phase_b"
    assert result.state_tick == 0
    assert result.transition is not None
    assert result.transition.kind == "timeout"
    assert result.transition.transition_index is None
    assert result.transition.from_state_tick == 4


def test_ordered_guards_choose_first_true_transition():
    artifact = valid_controller()
    artifact["states"]["phase_c"] = state(
        ["p"], min_ticks=1, max_ticks=1, timeout_state="phase_a"
    )
    artifact["states"]["phase_a"]["min_ticks"] = 1
    artifact["states"]["phase_a"]["transitions"] = [
        {"to": "phase_b", "when": comparison("pose.x", ">", 0)},
        {"to": "phase_c", "when": comparison("pose.y", ">", 0)},
    ]
    actor = FSMController(validate_controller(artifact, allowed_features=FEATURES))

    actor.step({"pose.x": 1.0, "pose.y": 1.0})
    result = actor.step({"pose.x": 1.0, "pose.y": 1.0})

    assert result.state_name == "phase_b"
    assert result.transition is not None
    assert result.transition.transition_index == 0


def test_destination_is_not_evaluated_recursively_on_transition_tick():
    artifact = valid_controller()
    artifact["states"]["phase_a"]["min_ticks"] = 1
    artifact["states"]["phase_b"]["transitions"] = [
        {"to": "phase_a", "when": comparison("pose.x", ">", 0)}
    ]
    actor = FSMController(validate_controller(artifact, allowed_features=FEATURES))

    actor.step({"pose.x": 1.0})
    result = actor.step({"pose.x": 1.0})

    assert result.state_name == "phase_b"
    assert result.state_tick == 0
    assert result.transition is not None
    assert result.transition.from_state == "phase_a"
    assert actor.state_name == "phase_b"
    assert actor.state_tick == 1


def test_self_transition_resets_counter_and_cycle_memory():
    artifact = valid_controller()
    artifact["states"] = {
        "phase_a": state(
            ["q"],
            min_ticks=1,
            max_ticks=3,
            transitions=[{"to": "phase_a", "when": comparison()}],
            timeout_state="phase_a",
        )
    }
    actor = FSMController(validate_controller(artifact, allowed_features=FEATURES))

    actor.step({"pose.x": 1})
    result = actor.step({"pose.x": 1})

    assert result.state_name == "phase_a"
    assert result.state_tick == 0
    assert result.cycle_count == 1
    assert result.transition is not None and result.transition.kind == "guard"
    assert actor.state_tick == 1


def test_timeout_cycle_and_reset_clear_all_runtime_memory():
    actor = FSMController(validate_controller(valid_controller(), allowed_features=FEATURES))
    for _ in range(5):
        actor.step({"pose.x": 0})
    assert actor.state_name == "phase_b"
    assert actor.total_tick == 5
    for _ in range(2):
        actor.step({"pose.x": 0})
    back = actor.step({"pose.x": 0})
    assert back.state_name == "phase_a"
    assert back.cycle_count == 1

    actor.reset()
    assert actor.state_name == "phase_a"
    assert actor.state_tick == actor.total_tick == actor.cycle_count == 0


def test_trace_is_json_serializable_and_records_emitted_tick():
    actor = FSMController(validate_controller(valid_controller(), allowed_features=FEATURES))
    result = actor.step({"pose.x": 0})
    trace = result.trace_dict()

    assert json.loads(json.dumps(trace)) == trace
    assert trace == {
        "controller_id": "unit-controller",
        "action_index": ACTION_KEYS.index("qw"),
        "keys": ["q", "w"],
        "state_name": "phase_a",
        "state_tick": 0,
        "total_tick": 0,
        "cycle_count": 0,
        "transition": None,
    }


def test_all_any_not_conditions_are_safe_and_deterministic():
    artifact = valid_controller()
    artifact["states"]["phase_a"]["min_ticks"] = 1
    artifact["states"]["phase_a"]["transitions"][0]["when"] = {
        "all": [
            comparison("pose.x", ">", 0),
            {
                "any": [
                    comparison("pose.y", "<", 0),
                    {"not": comparison("pose.ready", "==", 1.0)},
                ]
            },
        ]
    }
    actor = FSMController(validate_controller(artifact, allowed_features=FEATURES))

    actor.step({"pose.x": 1, "pose.y": 2, "pose.ready": 1})
    stayed = actor.step({"pose.x": 1, "pose.y": 2, "pose.ready": 1})
    assert stayed.state_name == "phase_a"
    moved = actor.step({"pose.x": 1, "pose.y": -1, "pose.ready": 1})
    assert moved.state_name == "phase_b"
    assert moved.transition is not None and moved.transition.kind == "guard"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c.update({"schema_version": 2}), r"schema_version.*exactly 1"),
        (lambda c: c.update({"tick_ms": 50}), r"tick_ms.*exactly 100"),
        (lambda c: c.update({"controller_id": ""}), r"controller_id.*1-128"),
        (lambda c: c.update({"surprise": 1}), r"unknown field 'surprise'"),
        (
            lambda c: c["states"]["phase_a"].update({"max_tick": 4}),
            r"unknown field 'max_tick'",
        ),
        (
            lambda c: c["states"]["phase_a"]["transitions"][0].update(
                {"priority": 1}
            ),
            r"unknown field 'priority'",
        ),
        (
            lambda c: c["states"]["phase_a"]["transitions"][0]["when"].update(
                {"epsilon": 0.1}
            ),
            r"unknown field 'epsilon'",
        ),
        (
            lambda c: c.update({"initial_state": "missing"}),
            r"initial_state.*unknown state 'missing'",
        ),
        (
            lambda c: c["states"]["phase_a"].update({"timeout_state": "missing"}),
            r"timeout_state.*unknown state 'missing'",
        ),
        (
            lambda c: c["states"]["phase_a"]["transitions"][0].update(
                {"to": "missing"}
            ),
            r"transitions\[0\]\.to.*unknown state 'missing'",
        ),
    ],
)
def test_rejects_version_shape_and_target_errors(mutate, message):
    artifact = valid_controller()
    mutate(artifact)
    assert_invalid(artifact, message)


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        (["q", "q"], "duplicate"),
        (["x"], "unsupported keys"),
        ([1], "unsupported keys"),
        (["q", "w", "o"], "not in the supported action space"),
    ],
)
def test_rejects_invalid_or_unrepresentable_key_masks(keys, message):
    artifact = valid_controller()
    artifact["states"]["phase_a"]["keys"] = keys
    assert_invalid(artifact, message)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("min_ticks", 0, "integer from 1 to 1000"),
        ("min_ticks", True, "integer from 1 to 1000"),
        ("max_ticks", 1001, "integer from 1 to 1000"),
        ("max_ticks", 1.5, "integer from 1 to 1000"),
    ],
)
def test_rejects_invalid_tick_bounds(field, value, message):
    artifact = valid_controller()
    artifact["states"]["phase_a"][field] = value
    assert_invalid(artifact, message)


def test_rejects_min_greater_than_max():
    artifact = valid_controller()
    artifact["states"]["phase_a"].update(min_ticks=5, max_ticks=4)
    assert_invalid(artifact, "less than or equal")


@pytest.mark.parametrize(
    ("condition", "message"),
    [
        (comparison("secret.feature"), "not in the runtime allowlist"),
        (comparison(op="contains"), "must be one of"),
        (comparison(value=float("nan")), "finite"),
        (comparison(value=float("inf")), "finite"),
        (comparison(value=True), "finite number"),
        ({"all": []}, "must contain 1-8"),
        ({"any": [comparison()] * 9}, "must contain 1-8"),
        ({"sometimes": comparison()}, "exactly one comparison"),
        ({"not": comparison(), "all": [comparison()]}, "exactly one"),
    ],
)
def test_rejects_unsafe_or_unbounded_conditions(condition, message):
    artifact = valid_controller()
    artifact["states"]["phase_a"]["transitions"][0]["when"] = condition
    assert_invalid(artifact, message)


def test_condition_depth_four_is_valid_but_five_is_rejected():
    depth_four = {"not": {"not": {"not": comparison()}}}
    artifact = valid_controller()
    artifact["states"]["phase_a"]["transitions"][0]["when"] = depth_four
    validate_controller(artifact, allowed_features=FEATURES)

    depth_five = {"not": depth_four}
    artifact["states"]["phase_a"]["transitions"][0]["when"] = depth_five
    assert_invalid(artifact, "condition depth exceeds maximum 4")


def test_rejects_more_than_sixteen_transitions_in_a_state():
    artifact = valid_controller()
    artifact["states"]["phase_a"]["transitions"] = [
        {"to": "phase_b", "when": comparison(value=index)}
        for index in range(17)
    ]
    assert_invalid(artifact, "at most 16 transitions")


def test_rejects_more_than_128_condition_nodes_total():
    names = [f"s{index}" for index in range(9)]
    artifact = {
        "schema_version": 1,
        "controller_id": "too-many-condition-nodes",
        "tick_ms": 100,
        "initial_state": names[0],
        "states": {},
    }
    for index, name in enumerate(names):
        target = names[(index + 1) % len(names)]
        artifact["states"][name] = state(
            [],
            transitions=[
                {"to": target, "when": comparison(value=guard)}
                for guard in range(16)
            ],
            timeout_state=target,
        )
    assert_invalid(artifact, "144 condition nodes; maximum is 128")


def test_rejects_more_than_32_states():
    artifact = valid_controller()
    artifact["states"] = {}
    for index in range(33):
        name = f"s{index}"
        target = f"s{(index + 1) % 33}"
        artifact["states"][name] = state([], timeout_state=target)
    artifact["initial_state"] = "s0"
    assert_invalid(artifact, "must contain 1-32 states")


def test_rejects_structurally_unreachable_state():
    artifact = valid_controller()
    artifact["states"]["orphan"] = state([], timeout_state="orphan")
    assert_invalid(artifact, r"unreachable states.*'orphan'")


def test_transition_edge_counts_for_reachability_even_if_guard_may_be_false():
    artifact = valid_controller()
    artifact["states"]["phase_a"]["timeout_state"] = "phase_a"
    artifact["states"]["phase_b"]["timeout_state"] = "phase_b"
    # phase_b remains structurally reachable through the declared guard edge.
    validate_controller(artifact, allowed_features=FEATURES)


def test_rejects_canonical_artifact_larger_than_64_kib():
    huge_feature = "pose." + ("x" * MAX_CANONICAL_BYTES)
    artifact = valid_controller()
    artifact["states"]["phase_a"]["transitions"][0]["when"] = comparison(
        huge_feature
    )
    with pytest.raises(ControllerValidationError, match="canonical JSON exceeds 65536"):
        validate_controller(artifact, allowed_features=FEATURES | {huge_feature})


def test_load_rejects_duplicate_json_keys_and_nonfinite_constants(tmp_path):
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(ControllerValidationError, match="duplicate object key"):
        load_controller(duplicate, allowed_features=FEATURES)

    nonfinite = tmp_path / "nonfinite.json"
    nonfinite.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ControllerValidationError, match="non-finite JSON number"):
        load_controller(nonfinite, allowed_features=FEATURES)


@pytest.mark.parametrize(
    ("observation", "message"),
    [
        ({}, "missing feature"),
        ({"pose.x": float("nan")}, "finite int or float"),
        ({"pose.x": float("inf")}, "finite int or float"),
        ({"pose.x": True}, "finite int or float"),
        ({"pose.x": "1"}, "finite int or float"),
        ({"pose.x": 1, "": 2}, "non-empty strings"),
    ],
)
def test_step_rejects_malformed_observations_before_action(observation, message):
    actor = FSMController(validate_controller(valid_controller(), allowed_features=FEATURES))
    with pytest.raises(ObservationError, match=message):
        actor.step(observation)
    assert actor.total_tick == 0
    assert actor.state_tick == 0


def test_step_rejects_non_mapping_observation():
    actor = FSMController(validate_controller(valid_controller(), allowed_features=FEATURES))
    with pytest.raises(ObservationError, match="must be a mapping"):
        actor.step([])


def test_no_condition_controller_accepts_empty_numeric_mapping():
    artifact = valid_controller()
    artifact["states"] = {"idle": state([], timeout_state="idle")}
    artifact["initial_state"] = "idle"
    actor = FSMController(validate_controller(artifact, allowed_features=set()))
    assert actor.step({}).action_index == ACTION_KEYS.index("")


def test_validation_rejects_code_like_operator_without_executing_it(tmp_path):
    marker = tmp_path / "must-not-exist"
    artifact = valid_controller()
    artifact["states"]["phase_a"]["transitions"][0]["when"]["op"] = (
        f"__import__('pathlib').Path({str(marker)!r}).touch()"
    )
    assert_invalid(artifact, "must be one of")
    assert not marker.exists()


def test_validation_error_contains_json_path_and_can_report_multiple_issues():
    artifact = valid_controller()
    artifact["schema_version"] = 7
    artifact["tick_ms"] = 99
    artifact["states"]["phase_a"]["keys"] = ["z"]

    with pytest.raises(ControllerValidationError) as caught:
        validate_controller(artifact, allowed_features=FEATURES)

    paths = {issue.path for issue in caught.value.issues}
    assert "$.schema_version" in paths
    assert "$.tick_ms" in paths
    assert "$.states.phase_a.keys" in paths
    assert "controller validation failed" in str(caught.value)


def test_loader_reports_json_line_and_column(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{\n  not-json\n}", encoding="utf-8")
    with pytest.raises(ControllerValidationError, match=r"line 2, column"):
        load_controller(path, allowed_features=FEATURES)


def test_loader_does_not_treat_string_as_inline_json():
    with pytest.raises(ControllerValidationError, match="cannot read controller file"):
        load_controller(json.dumps(valid_controller()), allowed_features=FEATURES)


def test_invalid_allowed_feature_registry_is_rejected():
    with pytest.raises(ValueError, match="non-empty strings"):
        validate_controller(valid_controller(), allowed_features={""})
    with pytest.raises(TypeError, match="collection of strings"):
        validate_controller(valid_controller(), allowed_features=None)


def test_finite_state_controller_requires_validated_spec():
    with pytest.raises(TypeError, match="validated ControllerSpec"):
        FSMController(valid_controller())


def test_input_mapping_may_be_deepcopied_without_affecting_canonical_identity():
    artifact = valid_controller()
    clone = deepcopy(artifact)
    first = validate_controller(artifact, allowed_features=FEATURES)
    second = validate_controller(clone, allowed_features=FEATURES)
    assert first.canonical_json == second.canonical_json
    assert first.sha256 == second.sha256
