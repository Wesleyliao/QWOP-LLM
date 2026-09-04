"""Offline gates for safe inference from QWOP-RL's legacy DQN archive."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from qwop_llm import legacy_policy
from qwop_llm.legacy_policy import (
    ACTION_COUNT,
    LAYER_NORM_EPSILON,
    LEGACY_BODY_FIELDS,
    LEGACY_BODY_PARTS,
    LEGACY_JOINTS,
    LEGACY_OUTER_KEYS,
    LegacyACERPolicy,
    LegacyDQNPolicy,
    LegacyPolicyError,
    OBSERVATION_SIZE,
    legacy_observation,
)


ROOT = Path(__file__).parents[1]


def _numpy():
    return pytest.importorskip(
        "numpy", reason="legacy checkpoint inference has an optional NumPy runtime"
    )


def _checkpoint_arrays(np):
    arrays = {
        name: np.zeros(shape, dtype=np.float32)
        for name, shape in legacy_policy._PARAMETER_SHAPES
    }
    arrays["deepq/eps:0"] = np.array(0.001, dtype=np.float32)

    for model_root in ("deepq/model", "deepq/target_q_func/model"):
        for branch in ("action_value", "state_value"):
            prefix = f"{model_root}/{branch}"
            arrays[f"{prefix}/LayerNorm/gamma:0"].fill(1.0)
            arrays[f"{prefix}/LayerNorm_1/gamma:0"].fill(1.0)
            # A two-coordinate antisymmetric signal makes both normalization
            # stages analytically tractable without calling production code.
            arrays[f"{prefix}/fully_connected/weights:0"][0, 0] = 1.0
            arrays[f"{prefix}/fully_connected/weights:0"][0, 1] = -1.0
            arrays[f"{prefix}/fully_connected_1/weights:0"][0, 0] = 1.0
            arrays[f"{prefix}/fully_connected_1/weights:0"][0, 1] = -1.0

        action_output = arrays[f"{model_root}/action_value/fully_connected_2/weights:0"]
        action_output[0, :] = np.arange(ACTION_COUNT, dtype=np.float32) - 5.0
        arrays[f"{model_root}/state_value/fully_connected_2/weights:0"][0, 0] = 0.5
    return arrays


def _write_checkpoint(
    path: Path,
    *,
    mutate_arrays=None,
    extra_outer_member: bool = False,
) -> str:
    np = _numpy()
    arrays = _checkpoint_arrays(np)
    if mutate_arrays is not None:
        mutate_arrays(arrays)

    inner_bytes = io.BytesIO()
    with zipfile.ZipFile(inner_bytes, "w", compression=zipfile.ZIP_STORED) as inner:
        for name in legacy_policy._PARAMETER_NAMES:
            encoded = io.BytesIO()
            np.save(encoded, arrays[name], allow_pickle=False)
            inner.writestr(f"{name}.npy", encoded.getvalue())

    data = {
        "double_q": True,
        "observation_space": {"shape": [OBSERVATION_SIZE], "dtype": "float32"},
        "action_space": {"n": ACTION_COUNT},
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as outer:
        outer.writestr("data", json.dumps(data, sort_keys=True))
        outer.writestr("parameter_list", json.dumps(legacy_policy._PARAMETER_NAMES))
        outer.writestr("parameters", inner_bytes.getvalue())
        if extra_outer_member:
            outer.writestr("unexpected", b"no")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_acer_checkpoint(path: Path) -> str:
    np = _numpy()
    arrays = {
        name: np.zeros(shape, dtype=np.float32)
        for name, shape in legacy_policy._ACER_PARAMETER_SHAPES
    }
    arrays["model/shared_fc0/w:0"][0, 0] = 1.0
    arrays["model/shared_fc1/w:0"][0, 0] = 1.0
    coefficients = np.arange(ACTION_COUNT, dtype=np.float32) - 5.0
    arrays["model/pi/w:0"][0, :] = coefficients / 10.0
    arrays["model/q/w:0"][0, :] = coefficients
    arrays["model/vf/w:0"][0, 0] = 0.5

    inner_bytes = io.BytesIO()
    with zipfile.ZipFile(inner_bytes, "w", compression=zipfile.ZIP_STORED) as inner:
        for name in legacy_policy._ACER_PARAMETER_NAMES:
            encoded = io.BytesIO()
            np.save(encoded, arrays[name], allow_pickle=False)
            inner.writestr(f"{name}.npy", encoded.getvalue())
    data = {
        "observation_space": {"shape": [OBSERVATION_SIZE], "dtype": "float32"},
        "action_space": {"n": ACTION_COUNT},
        "policy_kwargs": {"net_arch": [256, 128]},
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as outer:
        outer.writestr("data", json.dumps(data, sort_keys=True))
        outer.writestr(
            "parameter_list", json.dumps(legacy_policy._ACER_PARAMETER_NAMES)
        )
        outer.writestr("parameters", inner_bytes.getvalue())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _raw_body_state() -> dict:
    body: dict[str, dict[str, float]] = {}
    for part_index, part_name in enumerate(LEGACY_BODY_PARTS):
        body[part_name] = {
            field_name: float(part_index * 100 + field_index)
            for field_index, field_name in enumerate(LEGACY_BODY_FIELDS)
        }
    body["torso"]["angle"] = 4.0 * math.pi  # legacy input did not wrap angles
    body["torso"]["position_x"] = 7.5
    body["joints"] = {
        joint_name: float(1000 + index)
        for index, joint_name in enumerate(LEGACY_JOINTS)
    }
    return body


def test_import_does_not_import_or_require_numpy():
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import qwop_llm.legacy_policy; "
            "assert 'numpy' not in sys.modules",
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_legacy_observation_preserves_frozen_order_and_torso_normalization():
    raw = _raw_body_state()
    observation = legacy_observation(raw)

    assert len(observation) == OBSERVATION_SIZE
    assert LEGACY_OUTER_KEYS[:3] == ("head", "joints", "leftArm")
    assert observation[0] == raw["head"]["angle"]
    assert observation[1] == raw["head"]["linear_velocity_x"]
    assert observation[3] == pytest.approx(
        raw["head"]["position_x"] - 7.5
    )
    assert observation[5 : 5 + len(LEGACY_JOINTS)] == tuple(
        raw["joints"][name] for name in LEGACY_JOINTS
    )
    left_arm_start = 5 + len(LEGACY_JOINTS)
    assert observation[left_arm_start] == raw["leftArm"]["angle"]

    torso_start = OBSERVATION_SIZE - len(LEGACY_BODY_FIELDS)
    assert observation[torso_start] == pytest.approx(4.0 * math.pi)
    assert observation[torso_start + 3] == 0.0  # torso x minus itself
    assert observation[torso_start + 4] == raw["torso"]["position_y"]


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), True, "1.0"])
def test_legacy_observation_rejects_invalid_browser_values(invalid):
    raw = _raw_body_state()
    raw["rightCalf"]["linear_velocity_y"] = invalid
    with pytest.raises(LegacyPolicyError, match="rightCalf.linear_velocity_y"):
        legacy_observation(raw)


def test_loader_and_forward_match_independent_dueling_layernorm_fixture(tmp_path):
    np = _numpy()
    checkpoint = tmp_path / "fixture.zip"
    sha256 = _write_checkpoint(checkpoint)
    policy = LegacyDQNPolicy.load(checkpoint, expected_sha256=sha256.upper())

    observation = [0.0] * OBSERVATION_SIZE
    observation[0] = 1.0
    prediction = policy.predict(observation)

    # Independent scalar derivation for the deliberately sparse fixture:
    # each LayerNorm input is [x, -x, 0, ...], so its mean is exactly zero
    # and its population variance is 2*x^2/width.  ReLU keeps only +x.
    hidden_1 = 1.0 / math.sqrt(2.0 / 256.0 + LAYER_NORM_EPSILON)
    hidden_2 = hidden_1 / math.sqrt(
        2.0 * hidden_1 * hidden_1 / 128.0 + LAYER_NORM_EPSILON
    )
    coefficients = tuple(float(index - 5) for index in range(ACTION_COUNT))
    advantages = tuple(hidden_2 * coefficient for coefficient in coefficients)
    advantage_mean = sum(advantages) / ACTION_COUNT
    state_value = hidden_2 * 0.5
    expected = tuple(
        state_value + advantage - advantage_mean for advantage in advantages
    )

    np.testing.assert_allclose(prediction.q_values, expected, rtol=2e-6, atol=2e-6)
    assert prediction.action_index == 10
    assert policy.predict_raw(_raw_body_state()).action_index in range(ACTION_COUNT)

    assert policy.checkpoint_sha256 == sha256
    metadata = policy.metadata
    assert metadata == {
        "format": "stable_baselines_2_dueling_dqn_zip",
        "checkpoint_sha256": sha256,
        "observation_size": 71,
        "action_count": 11,
        "hidden_layers": [256, 128],
        "parameter_dtype": "float32",
        "dueling": True,
        "layer_norm": True,
        "layer_norm_epsilon": 1e-12,
        "deterministic": True,
        "saved_exploration_epsilon": pytest.approx(0.001),
    }
    metadata["hidden_layers"].append(999)
    assert policy.metadata["hidden_layers"] == [256, 128]


def test_loader_rejects_wrong_hash_and_unknown_outer_member(tmp_path):
    checkpoint = tmp_path / "fixture.zip"
    _write_checkpoint(checkpoint)
    with pytest.raises(LegacyPolicyError, match="SHA-256 mismatch"):
        LegacyDQNPolicy.load(checkpoint, expected_sha256="0" * 64)

    extra_checkpoint = tmp_path / "extra.zip"
    _write_checkpoint(extra_checkpoint, extra_outer_member=True)
    with pytest.raises(LegacyPolicyError, match="too many members|member mismatch"):
        LegacyDQNPolicy.load(extra_checkpoint)


def test_loader_rejects_wrong_shape_and_nonfinite_parameter(tmp_path):
    np = _numpy()
    wrong_shape = tmp_path / "wrong-shape.zip"

    def change_shape(arrays):
        arrays["deepq/model/action_value/fully_connected_2/biases:0"] = np.zeros(
            (ACTION_COUNT + 1,), dtype=np.float32
        )

    _write_checkpoint(wrong_shape, mutate_arrays=change_shape)
    with pytest.raises(LegacyPolicyError, match="has shape"):
        LegacyDQNPolicy.load(wrong_shape)

    nonfinite = tmp_path / "nonfinite.zip"

    def add_nan(arrays):
        arrays["deepq/model/state_value/fully_connected/biases:0"][0] = np.nan

    _write_checkpoint(nonfinite, mutate_arrays=add_nan)
    with pytest.raises(LegacyPolicyError, match="non-finite"):
        LegacyDQNPolicy.load(nonfinite)


def test_predict_rejects_invalid_observations(tmp_path):
    checkpoint = tmp_path / "fixture.zip"
    _write_checkpoint(checkpoint)
    policy = LegacyDQNPolicy.load(checkpoint)

    with pytest.raises(LegacyPolicyError, match="shape"):
        policy.predict([0.0] * (OBSERVATION_SIZE - 1))
    invalid = [0.0] * OBSERVATION_SIZE
    invalid[4] = float("nan")
    with pytest.raises(LegacyPolicyError, match="non-finite"):
        policy.predict(invalid)
    with pytest.raises(LegacyPolicyError, match="real numbers"):
        policy.predict(["0"] * OBSERVATION_SIZE)


def test_acer_forward_softmax_and_seeded_sampling_match_independent_fixture(tmp_path):
    np = _numpy()
    checkpoint = tmp_path / "acer.zip"
    sha256 = _write_acer_checkpoint(checkpoint)
    observation = [0.0] * OBSERVATION_SIZE
    observation[0] = 2.0

    deterministic = LegacyACERPolicy.load(
        checkpoint,
        expected_sha256=sha256,
        deterministic=True,
        seed=123,
    )
    prediction = deterministic.predict(observation)
    coefficients = tuple(float(index - 5) for index in range(ACTION_COUNT))
    expected_logits = tuple(value * 0.2 for value in coefficients)
    normalizer = sum(math.exp(value) for value in expected_logits)
    expected_probabilities = tuple(
        math.exp(value) / normalizer for value in expected_logits
    )
    np.testing.assert_allclose(prediction.policy_logits, expected_logits, rtol=2e-6)
    np.testing.assert_allclose(
        prediction.action_probabilities,
        expected_probabilities,
        rtol=2e-6,
    )
    np.testing.assert_allclose(
        prediction.q_values,
        tuple(value * 2.0 for value in coefficients),
        rtol=2e-6,
    )
    assert prediction.state_value == pytest.approx(1.0)
    assert prediction.action_index == 10
    assert prediction.sample_uniform is None

    stochastic_a = LegacyACERPolicy.load(checkpoint, seed=123)
    stochastic_b = LegacyACERPolicy.load(checkpoint, seed=123)
    sequence_a = [stochastic_a.predict(observation) for _ in range(8)]
    sequence_b = [stochastic_b.predict(observation) for _ in range(8)]
    assert [item.action_index for item in sequence_a] == [
        item.action_index for item in sequence_b
    ]
    assert [item.sample_uniform for item in sequence_a] == [
        item.sample_uniform for item in sequence_b
    ]
    assert sequence_a[0].sample_uniform == pytest.approx(
        float(np.random.default_rng(123).random())
    )
    assert stochastic_a.metadata["selection"] == (
        "seeded_numpy_inverse_cdf_categorical"
    )
    assert stochastic_a.metadata["tensorflow_rng_bit_exact"] is False


def test_real_kuro_acer_checkpoint_loads_under_its_hash_pin():
    checkpoint = Path(
        "/Users/wesleyliao/QWOP-RL/models/Kuro_Acer_39hr_self30hr.zip"
    )
    if not checkpoint.is_file():
        pytest.skip("optional sibling QWOP-RL checkpoint is absent")
    policy = LegacyACERPolicy.load(
        checkpoint,
        expected_sha256=(
            "21f4b11dd1c6bbfcacddbe016575ec39d0b396a41d4cf3a822270906482179c1"
        ),
        seed=0,
    )

    prediction = policy.predict([0.0] * OBSERVATION_SIZE)

    assert prediction.action_index in range(ACTION_COUNT)
    assert len(prediction.policy_logits) == ACTION_COUNT
    assert len(prediction.action_probabilities) == ACTION_COUNT
    assert sum(prediction.action_probabilities) == pytest.approx(1.0)
    assert all(math.isfinite(value) for value in prediction.q_values)
