"""Pure observation feature contract for deterministic QWOP controllers.

The browser exposes a nested ``globalbodystate`` object.  This module turns one
snapshot into the finite, flat numeric mapping consumed by the FSM runtime and
offline replay.  It deliberately has no Selenium or environment dependency so
schema validation can import the authoritative feature registry safely.

Coordinate conventions come directly from the bundled game: positive ``x`` is
toward the finish and positive ``y`` is downward.  Body angles are raw Box2D
body angles wrapped to ``[-pi, pi]``; their sign is not calibrated as forward
or backward lean.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


# (browser/globalbodystate name, stable controller feature prefix)
BODY_PARTS: tuple[tuple[str, str], ...] = (
    ("torso", "torso"),
    ("head", "head"),
    ("rightArm", "right_arm"),
    ("leftArm", "left_arm"),
    ("rightThigh", "right_thigh"),
    ("leftThigh", "left_thigh"),
    ("rightCalf", "right_calf"),
    ("leftCalf", "left_calf"),
    ("rightFoot", "right_foot"),
    ("leftFoot", "left_foot"),
    ("rightForearm", "right_forearm"),
    ("leftForearm", "left_forearm"),
)

# (browser/globalbodystate.joints name, stable controller feature suffix)
JOINTS: tuple[tuple[str, str], ...] = (
    ("neck", "neck"),
    ("rightShoulder", "right_shoulder"),
    ("leftShoulder", "left_shoulder"),
    ("rightElbow", "right_elbow"),
    ("leftElbow", "left_elbow"),
    ("rightHip", "right_hip"),
    ("leftHip", "left_hip"),
    ("rightKnee", "right_knee"),
    ("leftKnee", "left_knee"),
    ("rightAnkle", "right_ankle"),
    ("leftAnkle", "left_ankle"),
)

_BODY_FIELDS: tuple[tuple[str, str], ...] = (
    ("angle", "angle"),
    ("position_x", "x"),
    ("position_y", "y"),
    ("linear_velocity_x", "vx"),
    ("linear_velocity_y", "vy"),
)

_BODY_FEATURE_SUFFIXES: tuple[str, ...] = (
    "angle",
    "angular_velocity",
    "x",
    "y",
    "vx",
    "vy",
    "rel_x",
    "rel_y",
    "rel_vx",
    "rel_vy",
)

POSE_FEATURES: frozenset[str] = frozenset(
    {
        "pose.foot_separation_x",
        "pose.foot_separation_abs",
        "pose.foot_height_delta",
        "pose.torso_height",
        "pose.left_leg_extension",
        "pose.right_leg_extension",
        "pose.left_foot_ahead",
        "pose.right_foot_ahead",
        "pose.left_support",
        "pose.right_support",
        "pose.double_support",
        "pose.support_x",
        "pose.torso_support_offset_x",
        "pose.torso_angle",
        "pose.torso_angular_velocity",
        "pose.torso_vx",
        "pose.torso_vy",
    }
)

POSE_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "pose.foot_separation_x": "left foot x minus right foot x; positive means the left foot is farther forward",
    "pose.foot_separation_abs": "absolute horizontal foot separation",
    "pose.foot_height_delta": "left foot y minus right foot y; positive means the left foot is lower",
    "pose.torso_height": "lower-foot y minus torso y; a kinematic height proxy",
    "pose.left_leg_extension": "straight-line torso-center to left-foot-center distance",
    "pose.right_leg_extension": "straight-line torso-center to right-foot-center distance",
    "pose.left_foot_ahead": "1 when left-foot x is greater than right-foot x, otherwise 0",
    "pose.right_foot_ahead": "1 when right-foot x is greater than left-foot x, otherwise 0",
    "pose.left_support": "kinematic candidate: 1 when the left foot is within 0.5 vertical units of the lower foot; not ground contact",
    "pose.right_support": "kinematic candidate: 1 when the right foot is within 0.5 vertical units of the lower foot; not ground contact",
    "pose.double_support": "1 when both feet meet the support-candidate heuristic; not ground contact",
    "pose.support_x": "support-candidate centroid x relative to torso; positive is ahead",
    "pose.torso_support_offset_x": "torso x relative to support-candidate centroid; inverse of pose.support_x",
    "pose.torso_angle": "raw torso body angle wrapped to [-pi, pi]; sign is not calibrated as forward/backward lean",
    "pose.torso_angular_velocity": "shortest wrapped torso-angle difference per second of game time",
    "pose.torso_vx": "torso horizontal velocity; positive is toward the finish",
    "pose.torso_vy": "torso vertical velocity; positive is downward",
}

SUPPORT_HEIGHT_TOLERANCE = 0.5

# Normative registry for controller-schema validation.  The builder checks its
# result against this set, preventing validator/runtime drift.
STATE_FEATURES: frozenset[str] = frozenset(
    {
        f"{part}.{suffix}"
        for _, part in BODY_PARTS
        for suffix in _BODY_FEATURE_SUFFIXES
    }
    | {f"joint.{joint}" for _, joint in JOINTS}
    | POSE_FEATURES
)


def state_feature_contract() -> dict[str, Any]:
    """Return the exact, JSON-serializable thinker observation contract.

    The descriptions are deliberately neutral mechanics, not gait advice.
    Returning a fresh object lets request artifacts freeze and hash it without
    giving callers mutable access to module-level registries.
    """

    return {
        "contract_version": 1,
        "source": "privileged_globalbodystate",
        "observation_phase": "pre_action",
        "coordinates": {
            "x": "physics units; positive toward the finish",
            "y": "physics units; positive downward",
            "angles": "raw body angles in radians wrapped to [-pi, pi]; zero and sign are not pose-calibrated",
            "angular_velocity_clock": "game scoreTime, using shortest wrapped angle difference",
        },
        "invalid_value_policy": "missing, malformed, non-finite, and overflowed values become finite 0.0",
        "support_warning": "support fields are relative foot-height candidates, never collision or ground-contact sensors",
        "body_parts": [feature_name for _, feature_name in BODY_PARTS],
        "body_feature_suffixes": {
            "angle": "wrapped raw body angle in radians",
            "angular_velocity": "wrapped angle difference per second of game time",
            "x": "absolute horizontal position",
            "y": "absolute vertical position",
            "vx": "absolute horizontal velocity",
            "vy": "absolute vertical velocity",
            "rel_x": "part x minus torso x",
            "rel_y": "part y minus torso y",
            "rel_vx": "part vx minus torso vx",
            "rel_vy": "part vy minus torso vy",
        },
        "joints": [feature_name for _, feature_name in JOINTS],
        "joint_units": "raw joint angle in radians wrapped to [-pi, pi]",
        "pose_features": dict(sorted(POSE_FEATURE_DESCRIPTIONS.items())),
        "allowed_features": sorted(STATE_FEATURES),
    }


def _coerce_finite(value: Any) -> tuple[float, bool]:
    """Return a finite float and whether it came from valid finite input."""
    # JSON booleans are numbers in Python, but a browser flag in a body-state
    # numeric slot is malformed input, not the physical value 0 or 1.
    if isinstance(value, bool):
        return 0.0, False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0, False
    if not math.isfinite(number):
        return 0.0, False
    return number, True


def finite_float(value: Any) -> float:
    """Public boundary coercion shared by ``QWOPEnvironment.read_state``."""
    return _coerce_finite(value)[0]


def _wrap_angle(angle: float) -> float:
    """Represent a finite angle on [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def build_state_features(
    body_state: Mapping[str, Any] | None,
    *,
    previous_features: Mapping[str, float] | None = None,
    dt_s: float | None = None,
) -> dict[str, float]:
    """Flatten one ``globalbodystate`` snapshot into controller features.

    Raw ``x``/``y`` and ``vx``/``vy`` retain the game's physics units.  The
    ``rel_*`` variants subtract the torso and are zero when either required
    source value is missing.  Angular velocities use the shortest wrapped
    angle difference over positive game time, never wall time, and are zero
    when no valid previous sample is supplied.

    The game hook has no foot-ground collision flag.  A foot's
    ``pose.*_support`` value is therefore only a support *candidate*: it is 1
    when that foot lies within 0.5 physics units vertically of the lower foot.
    This deliberately says nothing about whether either foot is on the track.
    ``pose.support_x`` is the candidate centroid relative to the torso
    (positive means the candidate is ahead); ``pose.torso_support_offset_x``
    is its inverse.  ``pose.foot_height_delta`` is left ``y`` minus right
    ``y``, so a positive value means the left foot is lower.  Each
    ``pose.*_leg_extension`` is the straight-line torso-center-to-foot-center
    distance, not an anatomical joint-chain length.

    Missing, malformed, NaN, infinite, and overflowed derived values all use
    the finite fallback ``0.0``.
    """
    body: Mapping[str, Any] = body_state if isinstance(body_state, Mapping) else {}
    features: dict[str, float] = {}
    valid: dict[str, bool] = {}
    elapsed_s, elapsed_valid = _coerce_finite(dt_s)

    for browser_name, feature_name in BODY_PARTS:
        raw_part = body.get(browser_name, {})
        part = raw_part if isinstance(raw_part, Mapping) else {}
        for browser_field, short_field in _BODY_FIELDS:
            value, is_valid = _coerce_finite(part.get(browser_field))
            if short_field == "angle":
                value = _wrap_angle(value)
            key = f"{feature_name}.{short_field}"
            features[key] = value
            valid[key] = is_valid

        omega = 0.0
        angle_key = f"{feature_name}.angle"
        if (
            valid[angle_key]
            and previous_features is not None
            and elapsed_valid
            and elapsed_s > 1e-9
        ):
            previous_angle, previous_valid = _coerce_finite(
                previous_features.get(angle_key)
            )
            if previous_valid:
                delta = _wrap_angle(features[angle_key] - previous_angle)
                omega = delta / elapsed_s
        features[f"{feature_name}.angular_velocity"] = finite_float(omega)

    for _, feature_name in BODY_PARTS:
        for source_suffix, relative_suffix, torso_suffix in (
            ("x", "rel_x", "x"),
            ("y", "rel_y", "y"),
            ("vx", "rel_vx", "vx"),
            ("vy", "rel_vy", "vy"),
        ):
            source_key = f"{feature_name}.{source_suffix}"
            torso_key = f"torso.{torso_suffix}"
            relative = (
                features[source_key] - features[torso_key]
                if valid[source_key] and valid[torso_key]
                else 0.0
            )
            features[f"{feature_name}.{relative_suffix}"] = finite_float(relative)

    raw_joints = body.get("joints", {})
    joints = raw_joints if isinstance(raw_joints, Mapping) else {}
    for browser_name, feature_name in JOINTS:
        value, is_valid = _coerce_finite(joints.get(browser_name))
        features[f"joint.{feature_name}"] = _wrap_angle(value) if is_valid else 0.0

    left_x = features["left_foot.x"]
    left_y = features["left_foot.y"]
    right_x = features["right_foot.x"]
    right_y = features["right_foot.y"]
    feet_valid = all(
        valid[name]
        for name in ("left_foot.x", "left_foot.y", "right_foot.x", "right_foot.y")
    )
    lower_y = max(left_y, right_y)
    left_support = float(
        feet_valid and left_y >= lower_y - SUPPORT_HEIGHT_TOLERANCE
    )
    right_support = float(
        feet_valid and right_y >= lower_y - SUPPORT_HEIGHT_TOLERANCE
    )
    support_positions: list[float] = []
    if left_support:
        support_positions.append(left_x)
    if right_support:
        support_positions.append(right_x)
    support_rel_x = (
        sum(support_positions) / len(support_positions) - features["torso.x"]
        if support_positions and valid["torso.x"]
        else 0.0
    )

    foot_separation_x = left_x - right_x if feet_valid else 0.0
    foot_height_delta = left_y - right_y if feet_valid else 0.0
    torso_height = (
        lower_y - features["torso.y"]
        if feet_valid and valid["torso.y"]
        else 0.0
    )
    features.update(
        {
            "pose.foot_separation_x": foot_separation_x,
            "pose.foot_separation_abs": abs(foot_separation_x),
            "pose.foot_height_delta": foot_height_delta,
            "pose.torso_height": torso_height,
            "pose.left_leg_extension": (
                math.hypot(
                    features["left_foot.rel_x"], features["left_foot.rel_y"]
                )
                if valid["left_foot.x"]
                and valid["left_foot.y"]
                and valid["torso.x"]
                and valid["torso.y"]
                else 0.0
            ),
            "pose.right_leg_extension": (
                math.hypot(
                    features["right_foot.rel_x"], features["right_foot.rel_y"]
                )
                if valid["right_foot.x"]
                and valid["right_foot.y"]
                and valid["torso.x"]
                and valid["torso.y"]
                else 0.0
            ),
            "pose.left_foot_ahead": float(feet_valid and left_x > right_x),
            "pose.right_foot_ahead": float(feet_valid and right_x > left_x),
            "pose.left_support": left_support,
            "pose.right_support": right_support,
            "pose.double_support": left_support * right_support,
            "pose.support_x": support_rel_x,
            "pose.torso_support_offset_x": -support_rel_x,
            "pose.torso_angle": features["torso.angle"],
            "pose.torso_angular_velocity": features["torso.angular_velocity"],
            "pose.torso_vx": features["torso.vx"],
            "pose.torso_vy": features["torso.vy"],
        }
    )

    # Subtraction and summation can overflow even when each source browser
    # value is finite.  Re-apply the boundary guarantee after all derivations.
    for name, value in features.items():
        features[name] = finite_float(value)

    if features.keys() != STATE_FEATURES:
        missing = sorted(STATE_FEATURES - features.keys())
        unexpected = sorted(features.keys() - STATE_FEATURES)
        raise RuntimeError(
            f"state feature registry mismatch: missing={missing}, "
            f"unexpected={unexpected}"
        )
    return features
