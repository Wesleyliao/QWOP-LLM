"""Offline tests for the privileged body-state observation contract."""

import json
import math
from types import SimpleNamespace

import pytest

import qwop_llm.environment as environment_module
from qwop_llm.environment import BrowserObservation, GameState, QWOPEnvironment
from qwop_llm.state_features import (
    BODY_PARTS,
    JOINTS,
    STATE_FEATURES,
    build_state_features,
    state_feature_contract,
)


def _part(
    *, angle: float = 0.0, x: float = 0.0, y: float = 0.0,
    vx: float = 0.0, vy: float = 0.0,
) -> dict[str, float]:
    return {
        "angle": angle,
        "position_x": x,
        "position_y": y,
        "linear_velocity_x": vx,
        "linear_velocity_y": vy,
    }


def _complete_body() -> dict:
    body = {browser_name: _part() for browser_name, _ in BODY_PARTS}
    body.update(
        {
            "torso": _part(angle=math.pi + 0.2, x=10.0, y=-2.0, vx=3.0, vy=4.0),
            "leftFoot": _part(x=14.0, y=8.0, vx=5.0, vy=6.0),
            "rightFoot": _part(x=8.0, y=7.7, vx=2.0, vy=3.0),
            "joints": {"leftHip": math.pi + 0.4},
        }
    )
    return body


def test_browser_names_match_the_bundled_globalbodystate_contract():
    assert {name for name, _ in BODY_PARTS} == {
        "torso", "head", "rightArm", "leftArm", "rightThigh", "leftThigh",
        "rightCalf", "leftCalf", "rightFoot", "leftFoot", "rightForearm",
        "leftForearm",
    }
    assert {name for name, _ in JOINTS} == {
        "neck", "rightShoulder", "leftShoulder", "rightElbow", "leftElbow",
        "rightHip", "leftHip", "rightKnee", "leftKnee", "rightAnkle",
        "leftAnkle",
    }


def test_machine_readable_feature_contract_is_exact_and_neutral():
    contract = state_feature_contract()

    assert contract["allowed_features"] == sorted(STATE_FEATURES)
    assert set(contract["pose_features"]) == {
        feature for feature in STATE_FEATURES if feature.startswith("pose.")
    }
    assert "never collision" in contract["support_warning"]
    assert "not pose-calibrated" in contract["coordinates"]["angles"]
    assert json.loads(json.dumps(contract, allow_nan=False)) == contract


def test_builder_emits_exact_registry_and_relative_pose_semantics():
    features = build_state_features(_complete_body())

    assert set(features) == STATE_FEATURES
    assert all(isinstance(value, float) and math.isfinite(value)
               for value in features.values())
    assert features["torso.angle"] == pytest.approx(-math.pi + 0.2)
    assert features["joint.left_hip"] == pytest.approx(-math.pi + 0.4)
    assert features["left_foot.rel_x"] == pytest.approx(4.0)
    assert features["left_foot.rel_y"] == pytest.approx(10.0)
    assert features["left_foot.rel_vx"] == pytest.approx(2.0)
    assert features["left_foot.rel_vy"] == pytest.approx(2.0)

    # +x is forward, +y is downward.  The feet are within the documented
    # 0.5-unit tolerance, so both are support candidates (not contact flags).
    assert features["pose.foot_separation_x"] == pytest.approx(6.0)
    assert features["pose.foot_height_delta"] == pytest.approx(0.3)
    assert features["pose.torso_height"] == pytest.approx(10.0)
    assert features["pose.left_leg_extension"] == pytest.approx(math.hypot(4.0, 10.0))
    assert features["pose.left_foot_ahead"] == 1.0
    assert features["pose.right_foot_ahead"] == 0.0
    assert features["pose.left_support"] == 1.0
    assert features["pose.right_support"] == 1.0
    assert features["pose.double_support"] == 1.0
    assert features["pose.support_x"] == pytest.approx(1.0)
    assert features["pose.torso_support_offset_x"] == pytest.approx(-1.0)


def test_support_is_only_a_lower_foot_candidate():
    body = _complete_body()
    body["rightFoot"]["position_y"] = 6.0

    features = build_state_features(body)

    assert features["pose.left_support"] == 1.0
    assert features["pose.right_support"] == 0.0
    assert features["pose.double_support"] == 0.0
    # This remains true even if both feet are actually airborne: the browser
    # hook contains no authoritative collision/contact signal.
    assert features["pose.support_x"] == pytest.approx(4.0)


def test_angular_velocity_uses_shortest_wrap_and_game_time():
    previous = build_state_features({"torso": _part(angle=math.pi - 0.1)})
    current = build_state_features(
        {"torso": _part(angle=-math.pi + 0.1)},
        previous_features=previous,
        dt_s=0.2,
    )

    assert current["torso.angular_velocity"] == pytest.approx(1.0)
    assert current["pose.torso_angular_velocity"] == pytest.approx(1.0)


def test_malformed_and_overflowing_inputs_have_finite_zero_fallbacks():
    malformed = {
        "torso": {
            "angle": float("nan"),
            "position_x": float("inf"),
            "position_y": "not-a-number",
            "linear_velocity_x": None,
            "linear_velocity_y": float("-inf"),
        },
        "leftFoot": _part(x=1e308, y=1e308),
        "rightFoot": _part(x=-1e308, y=-1e308),
        "joints": {"neck": float("nan")},
    }
    features = build_state_features(
        malformed,
        previous_features={"torso.angle": float("nan")},
        dt_s=float("inf"),
    )

    assert set(features) == STATE_FEATURES
    assert all(math.isfinite(value) for value in features.values())
    assert features["torso.angle"] == 0.0
    assert features["torso.x"] == 0.0
    assert features["torso.rel_x"] == 0.0
    assert features["head.rel_x"] == 0.0
    assert features["joint.neck"] == 0.0
    assert features["pose.foot_separation_x"] == 0.0  # overflow fallback
    assert features["torso.angular_velocity"] == 0.0


def test_boolean_browser_values_are_malformed_not_numeric_one():
    features = build_state_features({"torso": _part(x=True, vx=False)})

    assert features["torso.x"] == 0.0
    assert features["torso.vx"] == 0.0


def test_game_state_legacy_constructor_remains_usable_and_hashable():
    state = GameState(1.0, 2.0, 3.0, 4.0, False, False)

    assert state.features == {}
    assert hash(state) == hash(GameState(1.0, 2.0, 3.0, 4.0, False, False))


class _SequenceDriver:
    def __init__(self, samples):
        self.samples = iter(samples)

    def execute_script(self, _script):
        return next(self.samples)


def _environment_without_browser(samples) -> QWOPEnvironment:
    environment = QWOPEnvironment.__new__(QWOPEnvironment)
    environment.config = SimpleNamespace(max_episode_secs=30.0)
    environment._driver = _SequenceDriver(samples)
    environment._previous_features = None
    environment._previous_score_time = None
    return environment


def test_read_state_resets_angular_history_when_game_time_regresses():
    environment = _environment_without_browser(
        [
            [{"scoreTime": 1.0}, {"torso": _part(angle=math.pi - 0.1)}],
            [{"scoreTime": 1.2}, {"torso": _part(angle=-math.pi + 0.1)}],
            [{"scoreTime": 0.1}, {"torso": _part(angle=1.0)}],
        ]
    )

    assert environment.read_state().features["torso.angular_velocity"] == 0.0
    assert environment.read_state().features["torso.angular_velocity"] == pytest.approx(1.0)
    assert environment.read_state().features["torso.angular_velocity"] == 0.0


def test_read_observation_retains_raw_values_from_the_same_browser_sample():
    raw_game = {"score": 7.5, "scoreTime": 1.25, "gameOver": 0}
    raw_body = {"torso": _part(x=12.0, y=-3.0)}
    environment = _environment_without_browser([[raw_game, raw_body]])

    observation = environment.read_observation()

    assert isinstance(observation, BrowserObservation)
    assert observation.raw_game_state == raw_game
    assert observation.raw_body_state == raw_body
    assert observation.state.score == 7.5
    assert observation.state.torso_x == 12.0
    assert observation.state.torso_y == -3.0


def test_first_control_read_after_reset_has_no_readiness_velocity(monkeypatch):
    environment = _environment_without_browser(
        [
            [{"scoreTime": 0.1}, {"torso": _part(angle=0.25)}],  # reset poll
            [{"scoreTime": 0.2}, {"torso": _part(angle=1.25)}],  # control read
        ]
    )
    environment.release_all_keys = lambda: None
    environment._send_key = lambda _key, _down: None
    environment._ensure_running = lambda: None
    monkeypatch.setattr(environment_module.time, "sleep", lambda _seconds: None)

    environment.reset()
    state = environment.read_state()

    assert state.features["torso.angular_velocity"] == 0.0


def test_legacy_policy_reset_uses_one_100ms_hold_without_motion_probe(monkeypatch):
    environment = _environment_without_browser(
        [[{"scoreTime": 0.1}, {"torso": _part(angle=0.25)}]]
    )
    sent = []
    sleeps = []
    environment.release_all_keys = lambda: sent.append(("release", False))
    environment._send_key = lambda key, down: sent.append((key, down))
    environment._ensure_running = lambda: (_ for _ in ()).throw(
        AssertionError("legacy reset must not run the 400 ms passive probe")
    )
    monkeypatch.setattr(
        environment_module.time, "sleep", lambda seconds: sleeps.append(seconds)
    )

    environment.reset_legacy_policy()

    assert sent == [
        ("release", False),
        ("r", True),
        (" ", True),
        (" ", False),
        ("r", False),
    ]
    assert sleeps == [0.1]
    assert environment._previous_features is None
    assert environment._previous_score_time is None
