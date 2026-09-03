"""Safe inference adapters for legacy QWOP-RL DQN and ACER checkpoints.

QWOP-RL saved its Stable-Baselines 2 model as a zip containing JSON metadata,
an ordered parameter-name list, and a nested zip of ``.npy`` arrays.  Loading
the model through Stable-Baselines would execute a cloudpickled policy class
and require Python 3.7, TensorFlow 1.x, Gym, and Stable-Baselines.  This module
instead accepts only the exact finite tensor contracts used by QWOP-RL and
evaluates those networks with NumPy.

NumPy is deliberately imported only by :meth:`LegacyDQNPolicy.load`.  Merely
importing this module therefore does not add a numerical runtime dependency to
ordinary repository tooling.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import math
from numbers import Real
import stat
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any


OBSERVATION_SIZE = 71
ACTION_COUNT = 11
HIDDEN_LAYERS = (256, 128)
LAYER_NORM_EPSILON = 1e-12

# Historical ChromeDriver transport order observed by QWOP-RL.  Although the
# JavaScript object was constructed in a different order, the Selenium stack
# used by the project returned object keys alphabetically.  ``env.py`` then
# flattened Python ``dict.values()`` directly, so this transport detail became
# part of the trained model's input contract.
LEGACY_OUTER_KEYS: tuple[str, ...] = (
    "head",
    "joints",
    "leftArm",
    "leftCalf",
    "leftFoot",
    "leftForearm",
    "leftThigh",
    "rightArm",
    "rightCalf",
    "rightFoot",
    "rightForearm",
    "rightThigh",
    "torso",
)
LEGACY_BODY_PARTS: tuple[str, ...] = (
    "head",
    "leftArm",
    "leftCalf",
    "leftFoot",
    "leftForearm",
    "leftThigh",
    "rightArm",
    "rightCalf",
    "rightFoot",
    "rightForearm",
    "rightThigh",
    "torso",
)
LEGACY_BODY_FIELDS: tuple[str, ...] = (
    "angle",
    "linear_velocity_x",
    "linear_velocity_y",
    "position_x",
    "position_y",
)
LEGACY_JOINTS: tuple[str, ...] = (
    "leftAnkle",
    "leftElbow",
    "leftHip",
    "leftKnee",
    "leftShoulder",
    "neck",
    "rightAnkle",
    "rightElbow",
    "rightHip",
    "rightKnee",
    "rightShoulder",
)

_OUTER_MEMBERS = frozenset({"data", "parameters", "parameter_list"})
_MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
_MAX_OUTER_MEMBER_BYTES = 12 * 1024 * 1024
_MAX_ARRAY_MEMBER_BYTES = 4 * 1024 * 1024
_MAX_PARAMETER_MEMBERS = 128
_ALLOWED_COMPRESSION = frozenset({zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED})


class LegacyPolicyError(ValueError):
    """The legacy checkpoint or observation violates the frozen contract."""


class LegacyPolicyDependencyError(RuntimeError):
    """The optional numerical dependency required for inference is absent."""


@dataclass(frozen=True, slots=True)
class LegacyPrediction:
    """One local legacy-policy decision and its auditable network outputs."""

    action_index: int
    q_values: tuple[float, ...]
    policy_logits: tuple[float, ...] = ()
    action_probabilities: tuple[float, ...] = ()
    state_value: float | None = None
    sample_uniform: float | None = None


def _branch_parameter_shapes(
    prefix: str, *, output_width: int
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    return (
        (f"{prefix}/fully_connected/weights:0", (OBSERVATION_SIZE, 256)),
        (f"{prefix}/fully_connected/biases:0", (256,)),
        (f"{prefix}/LayerNorm/beta:0", (256,)),
        (f"{prefix}/LayerNorm/gamma:0", (256,)),
        (f"{prefix}/fully_connected_1/weights:0", (256, 128)),
        (f"{prefix}/fully_connected_1/biases:0", (128,)),
        (f"{prefix}/LayerNorm_1/beta:0", (128,)),
        (f"{prefix}/LayerNorm_1/gamma:0", (128,)),
        (f"{prefix}/fully_connected_2/weights:0", (128, output_width)),
        (f"{prefix}/fully_connected_2/biases:0", (output_width,)),
    )


_PARAMETER_SHAPES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("deepq/eps:0", ()),
    *_branch_parameter_shapes("deepq/model/action_value", output_width=ACTION_COUNT),
    *_branch_parameter_shapes("deepq/model/state_value", output_width=1),
    *_branch_parameter_shapes(
        "deepq/target_q_func/model/action_value", output_width=ACTION_COUNT
    ),
    *_branch_parameter_shapes("deepq/target_q_func/model/state_value", output_width=1),
)
_PARAMETER_NAMES = tuple(name for name, _ in _PARAMETER_SHAPES)

_ACER_PARAMETER_SHAPES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("model/shared_fc0/w:0", (OBSERVATION_SIZE, 256)),
    ("model/shared_fc0/b:0", (256,)),
    ("model/shared_fc1/w:0", (256, 128)),
    ("model/shared_fc1/b:0", (128,)),
    ("model/vf/w:0", (128, 1)),
    ("model/vf/b:0", (1,)),
    ("model/pi/w:0", (128, ACTION_COUNT)),
    ("model/pi/b:0", (ACTION_COUNT,)),
    ("model/q/w:0", (128, ACTION_COUNT)),
    ("model/q/b:0", (ACTION_COUNT,)),
)
_ACER_PARAMETER_NAMES = tuple(name for name, _ in _ACER_PARAMETER_SHAPES)


def _require_numpy() -> Any:
    try:
        return importlib.import_module("numpy")
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        raise LegacyPolicyDependencyError(
            "legacy QWOP-RL inference requires NumPy at runtime"
        ) from exc


def _finite_number(value: Any, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise LegacyPolicyError(f"{location} must be a finite number")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise LegacyPolicyError(f"{location} must be a finite number") from exc
    if not math.isfinite(number):
        raise LegacyPolicyError(f"{location} must be finite")
    return number


def _required_mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LegacyPolicyError(f"{location} must be an object")
    return value


def legacy_observation(raw_body_state: Mapping[str, Any]) -> tuple[float, ...]:
    """Convert ``globalbodystate`` to QWOP-RL's exact 71-value input.

    QWOP-RL subtracted the torso's absolute x position from every body-part x
    position and then flattened the nested dictionaries returned by its
    historical ChromeDriver.  That transport returned both levels in
    alphabetical key order, including placing ``joints`` between ``head`` and
    ``leftArm``.  This explicit mapping freezes that accidental but essential
    model contract.  Angles remain raw and unwrapped, as they did in training.
    """

    body = _required_mapping(raw_body_state, "globalbodystate")
    torso = _required_mapping(body.get("torso"), "globalbodystate.torso")
    torso_x = _finite_number(
        torso.get("position_x"), "globalbodystate.torso.position_x"
    )

    values: list[float] = []
    joints = _required_mapping(body.get("joints"), "globalbodystate.joints")
    for outer_name in LEGACY_OUTER_KEYS:
        if outer_name == "joints":
            for joint_name in LEGACY_JOINTS:
                values.append(
                    _finite_number(
                        joints.get(joint_name),
                        f"globalbodystate.joints.{joint_name}",
                    )
                )
            continue

        part_name = outer_name
        part = _required_mapping(body.get(part_name), f"globalbodystate.{part_name}")
        for field_name in LEGACY_BODY_FIELDS:
            value = _finite_number(
                part.get(field_name),
                f"globalbodystate.{part_name}.{field_name}",
            )
            if field_name == "position_x":
                value -= torso_x
            values.append(value)

    if len(values) != OBSERVATION_SIZE:  # guards future constant edits
        raise RuntimeError(
            f"legacy observation registry produced {len(values)} values, "
            f"expected {OBSERVATION_SIZE}"
        )
    return tuple(values)


def _reject_json_constant(token: str) -> None:
    raise LegacyPolicyError(f"checkpoint JSON contains non-finite value {token}")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LegacyPolicyError(f"checkpoint JSON contains duplicate key {key!r}")
        result[key] = value
    return result


def _load_json(payload: bytes, location: str) -> Any:
    try:
        text = payload.decode("utf-8", errors="strict")
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_unique_json_object,
        )
    except LegacyPolicyError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LegacyPolicyError(f"{location} is not strict UTF-8 JSON") from exc


def _validated_infos(
    archive: zipfile.ZipFile,
    *,
    expected_names: frozenset[str],
    location: str,
    maximum_members: int,
    maximum_total_bytes: int,
) -> dict[str, zipfile.ZipInfo]:
    infos = archive.infolist()
    if len(infos) > maximum_members:
        raise LegacyPolicyError(f"{location} has too many members")
    names = [info.filename for info in infos]
    if len(names) != len(set(names)):
        raise LegacyPolicyError(f"{location} contains duplicate member names")
    if set(names) != expected_names:
        missing = sorted(expected_names - set(names))
        unexpected = sorted(set(names) - expected_names)
        raise LegacyPolicyError(
            f"{location} member mismatch: missing={missing}, "
            f"unexpected={unexpected}"
        )
    if sum(info.file_size for info in infos) > maximum_total_bytes:
        raise LegacyPolicyError(f"{location} exceeds the total size limit")
    result: dict[str, zipfile.ZipInfo] = {}
    for info in infos:
        if info.is_dir() or info.flag_bits & 0x1:
            raise LegacyPolicyError(
                f"{location} member {info.filename!r} is a directory or encrypted"
            )
        if info.compress_type not in _ALLOWED_COMPRESSION:
            raise LegacyPolicyError(
                f"{location} member {info.filename!r} uses unsupported compression"
            )
        result[info.filename] = info
    return result


def _read_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    maximum_bytes: int,
    location: str,
) -> bytes:
    if info.file_size < 0 or info.file_size > maximum_bytes:
        raise LegacyPolicyError(
            f"{location} member {info.filename!r} exceeds the size limit"
        )
    try:
        payload = archive.read(info)
    except BadZipfileError as exc:
        raise LegacyPolicyError(
            f"could not read {location} member {info.filename!r}"
        ) from exc
    if len(payload) != info.file_size:
        raise LegacyPolicyError(
            f"{location} member {info.filename!r} has inconsistent size"
        )
    return payload


# zipfile.BadZipFile changed names long ago; the tuple keeps exception handling
# explicit and makes the read helper easy to audit.
BadZipfileError = (
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    EOFError,
    OSError,
    RuntimeError,
)


def _validate_metadata(data: Any) -> None:
    root = _required_mapping(data, "checkpoint data")
    observation = _required_mapping(
        root.get("observation_space"), "checkpoint data.observation_space"
    )
    action = _required_mapping(root.get("action_space"), "checkpoint data.action_space")
    if root.get("double_q") is not True:
        raise LegacyPolicyError("checkpoint is not the expected Double-DQN model")
    if observation.get("shape") != [OBSERVATION_SIZE]:
        raise LegacyPolicyError(
            f"checkpoint observation shape must be [{OBSERVATION_SIZE}]"
        )
    if observation.get("dtype") != "float32":
        raise LegacyPolicyError("checkpoint observation dtype must be float32")
    if action.get("n") != ACTION_COUNT:
        raise LegacyPolicyError(f"checkpoint action count must be {ACTION_COUNT}")


def _validate_acer_metadata(data: Any) -> None:
    root = _required_mapping(data, "checkpoint data")
    observation = _required_mapping(
        root.get("observation_space"), "checkpoint data.observation_space"
    )
    action = _required_mapping(root.get("action_space"), "checkpoint data.action_space")
    if observation.get("shape") != [OBSERVATION_SIZE]:
        raise LegacyPolicyError(
            f"checkpoint observation shape must be [{OBSERVATION_SIZE}]"
        )
    if observation.get("dtype") != "float32":
        raise LegacyPolicyError("checkpoint observation dtype must be float32")
    if action.get("n") != ACTION_COUNT:
        raise LegacyPolicyError(f"checkpoint action count must be {ACTION_COUNT}")
    policy_kwargs = _required_mapping(
        root.get("policy_kwargs"), "checkpoint data.policy_kwargs"
    )
    if policy_kwargs.get("net_arch") != list(HIDDEN_LAYERS):
        raise LegacyPolicyError(
            f"ACER checkpoint net_arch must be {list(HIDDEN_LAYERS)!r}"
        )


def _load_array(np: Any, payload: bytes, name: str, shape: tuple[int, ...]) -> Any:
    stream = io.BytesIO(payload)
    try:
        array = np.load(stream, allow_pickle=False)
    except Exception as exc:
        raise LegacyPolicyError(f"parameter {name!r} is not a safe .npy array") from exc
    if stream.tell() != len(payload):
        raise LegacyPolicyError(f"parameter {name!r} has trailing data")
    if array.dtype != np.dtype("float32"):
        raise LegacyPolicyError(f"parameter {name!r} must have dtype float32")
    if tuple(array.shape) != shape:
        raise LegacyPolicyError(
            f"parameter {name!r} has shape {tuple(array.shape)}, expected {shape}"
        )
    if not bool(np.isfinite(array).all()):
        raise LegacyPolicyError(f"parameter {name!r} contains non-finite values")
    frozen = np.array(array, dtype=np.float32, order="C", copy=True)
    frozen.setflags(write=False)
    return frozen


@dataclass(frozen=True, slots=True)
class LegacyDQNPolicy:
    """Validated deterministic inference for QWOP-RL's dueling DQN."""

    checkpoint_sha256: str
    _parameters: Mapping[str, Any] = field(repr=False)
    _exploration_epsilon: float = field(repr=False)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> "LegacyDQNPolicy":
        """Load a hash-pinnable Stable-Baselines 2 checkpoint without pickle."""

        checkpoint = Path(path)
        try:
            file_stat = checkpoint.lstat()
        except OSError as exc:
            raise LegacyPolicyError(
                f"checkpoint is not readable: {checkpoint}"
            ) from exc
        if stat.S_ISLNK(file_stat.st_mode) or not stat.S_ISREG(file_stat.st_mode):
            raise LegacyPolicyError("checkpoint must be a regular non-symlink file")
        if file_stat.st_size > _MAX_CHECKPOINT_BYTES:
            raise LegacyPolicyError("checkpoint exceeds the size limit")
        try:
            checkpoint_bytes = checkpoint.read_bytes()
        except OSError as exc:
            raise LegacyPolicyError(
                f"checkpoint is not readable: {checkpoint}"
            ) from exc
        if len(checkpoint_bytes) != file_stat.st_size:
            raise LegacyPolicyError("checkpoint changed while it was being read")

        checkpoint_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str):
                raise LegacyPolicyError("expected_sha256 must be 64 hexadecimal digits")
            normalized_expected = expected_sha256.lower()
            if len(normalized_expected) != 64 or any(
                c not in "0123456789abcdef" for c in normalized_expected
            ):
                raise LegacyPolicyError("expected_sha256 must be 64 hexadecimal digits")
            if checkpoint_sha256 != normalized_expected:
                raise LegacyPolicyError(
                    "checkpoint SHA-256 mismatch: "
                    f"expected {normalized_expected}, got {checkpoint_sha256}"
                )

        try:
            with zipfile.ZipFile(io.BytesIO(checkpoint_bytes)) as outer:
                outer_infos = _validated_infos(
                    outer,
                    expected_names=_OUTER_MEMBERS,
                    location="checkpoint archive",
                    maximum_members=len(_OUTER_MEMBERS),
                    maximum_total_bytes=_MAX_CHECKPOINT_BYTES,
                )
                data_bytes = _read_member(
                    outer,
                    outer_infos["data"],
                    maximum_bytes=_MAX_OUTER_MEMBER_BYTES,
                    location="checkpoint archive",
                )
                list_bytes = _read_member(
                    outer,
                    outer_infos["parameter_list"],
                    maximum_bytes=_MAX_OUTER_MEMBER_BYTES,
                    location="checkpoint archive",
                )
                parameters_bytes = _read_member(
                    outer,
                    outer_infos["parameters"],
                    maximum_bytes=_MAX_OUTER_MEMBER_BYTES,
                    location="checkpoint archive",
                )
        except LegacyPolicyError:
            raise
        except BadZipfileError as exc:
            raise LegacyPolicyError("checkpoint is not a valid zip archive") from exc

        metadata = _load_json(data_bytes, "checkpoint data")
        _validate_metadata(metadata)
        parameter_list = _load_json(list_bytes, "checkpoint parameter_list")
        if parameter_list != list(_PARAMETER_NAMES):
            raise LegacyPolicyError(
                "checkpoint parameter_list does not match the QWOP DQN contract"
            )

        np = _require_numpy()
        expected_array_names = frozenset(f"{name}.npy" for name in _PARAMETER_NAMES)
        try:
            with zipfile.ZipFile(io.BytesIO(parameters_bytes)) as parameter_archive:
                parameter_infos = _validated_infos(
                    parameter_archive,
                    expected_names=expected_array_names,
                    location="parameter archive",
                    maximum_members=_MAX_PARAMETER_MEMBERS,
                    maximum_total_bytes=_MAX_OUTER_MEMBER_BYTES,
                )
                arrays: dict[str, Any] = {}
                for name, shape in _PARAMETER_SHAPES:
                    member_name = f"{name}.npy"
                    payload = _read_member(
                        parameter_archive,
                        parameter_infos[member_name],
                        maximum_bytes=_MAX_ARRAY_MEMBER_BYTES,
                        location="parameter archive",
                    )
                    arrays[name] = _load_array(np, payload, name, shape)
        except LegacyPolicyError:
            raise
        except BadZipfileError as exc:
            raise LegacyPolicyError("parameters is not a valid zip archive") from exc

        epsilon = float(arrays["deepq/eps:0"])
        return cls(
            checkpoint_sha256=checkpoint_sha256,
            _parameters=MappingProxyType(arrays),
            _exploration_epsilon=epsilon,
        )

    @property
    def metadata(self) -> dict[str, Any]:
        """Return a fresh JSON-safe description for run provenance."""

        return {
            "format": "stable_baselines_2_dueling_dqn_zip",
            "checkpoint_sha256": self.checkpoint_sha256,
            "observation_size": OBSERVATION_SIZE,
            "action_count": ACTION_COUNT,
            "hidden_layers": list(HIDDEN_LAYERS),
            "parameter_dtype": "float32",
            "dueling": True,
            "layer_norm": True,
            "layer_norm_epsilon": LAYER_NORM_EPSILON,
            "deterministic": True,
            "saved_exploration_epsilon": self._exploration_epsilon,
        }

    @staticmethod
    def _layer_norm(np: Any, values: Any, beta: Any, gamma: Any) -> Any:
        # tensorflow.contrib.layers.layer_norm normalizes axes [1:] for this
        # rank-2 MLP tensor and calls batch_normalization with epsilon 1e-12.
        mean = np.mean(values, axis=1, keepdims=True, dtype=np.float32)
        centered = values - mean
        variance = np.mean(
            np.multiply(centered, centered),
            axis=1,
            keepdims=True,
            dtype=np.float32,
        )
        normalized = centered / np.sqrt(variance + np.float32(LAYER_NORM_EPSILON))
        return normalized * gamma + beta

    def _branch(self, np: Any, observation: Any, prefix: str) -> Any:
        parameters = self._parameters
        hidden = observation
        for layer_number, layer_name in enumerate(
            ("fully_connected", "fully_connected_1")
        ):
            norm_name = "LayerNorm" if layer_number == 0 else "LayerNorm_1"
            hidden = (
                hidden @ parameters[f"{prefix}/{layer_name}/weights:0"]
                + parameters[f"{prefix}/{layer_name}/biases:0"]
            )
            hidden = self._layer_norm(
                np,
                hidden,
                parameters[f"{prefix}/{norm_name}/beta:0"],
                parameters[f"{prefix}/{norm_name}/gamma:0"],
            )
            hidden = np.maximum(hidden, np.float32(0.0))
        return (
            hidden @ parameters[f"{prefix}/fully_connected_2/weights:0"]
            + parameters[f"{prefix}/fully_connected_2/biases:0"]
        )

    def q_values(self, observation: Sequence[float]) -> tuple[float, ...]:
        """Evaluate one 71-value observation with TensorFlow-compatible math."""

        np = _require_numpy()
        try:
            vector = np.asarray(observation)
        except Exception as exc:
            raise LegacyPolicyError("observation must be a numeric sequence") from exc
        if vector.dtype.kind not in "iuf":
            raise LegacyPolicyError("observation must contain only real numbers")
        if tuple(vector.shape) != (OBSERVATION_SIZE,):
            raise LegacyPolicyError(
                f"observation shape must be ({OBSERVATION_SIZE},), "
                f"got {tuple(vector.shape)}"
            )
        vector = np.asarray(vector, dtype=np.float32).reshape(1, OBSERVATION_SIZE)
        if not bool(np.isfinite(vector).all()):
            raise LegacyPolicyError("observation contains non-finite values")

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            action_scores = self._branch(np, vector, "deepq/model/action_value")
            state_score = self._branch(np, vector, "deepq/model/state_value")
            centered_actions = action_scores - np.mean(
                action_scores, axis=1, keepdims=True, dtype=np.float32
            )
            q_values = state_score + centered_actions
        if not bool(np.isfinite(q_values).all()):
            raise LegacyPolicyError("network produced non-finite Q values")
        return tuple(float(value) for value in q_values[0])

    def predict(self, observation: Sequence[float]) -> LegacyPrediction:
        """Return the first maximum-Q action, matching deterministic DQN.step."""

        q_values = self.q_values(observation)
        action_index = max(range(ACTION_COUNT), key=q_values.__getitem__)
        return LegacyPrediction(action_index=action_index, q_values=q_values)

    def predict_raw(self, raw_body_state: Mapping[str, Any]) -> LegacyPrediction:
        """Convert one browser body snapshot and return its DQN decision."""

        return self.predict(legacy_observation(raw_body_state))


@dataclass(slots=True)
class LegacyACERPolicy:
    """Validated local inference for QWOP-RL's discrete ACER policy.

    Stable-Baselines actor-critic ``predict`` is stochastic by default.  This
    port therefore uses a recorded NumPy seed and inverse-CDF categorical draw
    unless ``deterministic=True`` is requested explicitly.  The distribution
    matches the frozen softmax policy; the NumPy random stream is not claimed
    to be bit-identical to TensorFlow's historical RNG.
    """

    checkpoint_sha256: str
    _parameters: Mapping[str, Any] = field(repr=False)
    _deterministic: bool = field(repr=False)
    _seed: int = field(repr=False)
    _rng: Any = field(repr=False)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
        deterministic: bool = False,
        seed: int = 0,
    ) -> "LegacyACERPolicy":
        """Load the exact QWOP ACER tensor contract without deserialization."""

        if type(deterministic) is not bool:
            raise LegacyPolicyError("deterministic must be a bool")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise LegacyPolicyError("seed must be an integer in [0, 2**64)")
        checkpoint = Path(path)
        try:
            file_stat = checkpoint.lstat()
        except OSError as exc:
            raise LegacyPolicyError(
                f"checkpoint is not readable: {checkpoint}"
            ) from exc
        if stat.S_ISLNK(file_stat.st_mode) or not stat.S_ISREG(file_stat.st_mode):
            raise LegacyPolicyError("checkpoint must be a regular non-symlink file")
        if file_stat.st_size > _MAX_CHECKPOINT_BYTES:
            raise LegacyPolicyError("checkpoint exceeds the size limit")
        try:
            checkpoint_bytes = checkpoint.read_bytes()
        except OSError as exc:
            raise LegacyPolicyError(
                f"checkpoint is not readable: {checkpoint}"
            ) from exc
        if len(checkpoint_bytes) != file_stat.st_size:
            raise LegacyPolicyError("checkpoint changed while it was being read")

        checkpoint_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str):
                raise LegacyPolicyError("expected_sha256 must be 64 hexadecimal digits")
            normalized_expected = expected_sha256.lower()
            if len(normalized_expected) != 64 or any(
                char not in "0123456789abcdef" for char in normalized_expected
            ):
                raise LegacyPolicyError("expected_sha256 must be 64 hexadecimal digits")
            if checkpoint_sha256 != normalized_expected:
                raise LegacyPolicyError(
                    "checkpoint SHA-256 mismatch: "
                    f"expected {normalized_expected}, got {checkpoint_sha256}"
                )

        try:
            with zipfile.ZipFile(io.BytesIO(checkpoint_bytes)) as outer:
                outer_infos = _validated_infos(
                    outer,
                    expected_names=_OUTER_MEMBERS,
                    location="checkpoint archive",
                    maximum_members=len(_OUTER_MEMBERS),
                    maximum_total_bytes=_MAX_CHECKPOINT_BYTES,
                )
                data_bytes = _read_member(
                    outer,
                    outer_infos["data"],
                    maximum_bytes=_MAX_OUTER_MEMBER_BYTES,
                    location="checkpoint archive",
                )
                list_bytes = _read_member(
                    outer,
                    outer_infos["parameter_list"],
                    maximum_bytes=_MAX_OUTER_MEMBER_BYTES,
                    location="checkpoint archive",
                )
                parameters_bytes = _read_member(
                    outer,
                    outer_infos["parameters"],
                    maximum_bytes=_MAX_OUTER_MEMBER_BYTES,
                    location="checkpoint archive",
                )
        except LegacyPolicyError:
            raise
        except BadZipfileError as exc:
            raise LegacyPolicyError("checkpoint is not a valid zip archive") from exc

        metadata = _load_json(data_bytes, "checkpoint data")
        _validate_acer_metadata(metadata)
        parameter_list = _load_json(list_bytes, "checkpoint parameter_list")
        if parameter_list != list(_ACER_PARAMETER_NAMES):
            raise LegacyPolicyError(
                "checkpoint parameter_list does not match the QWOP ACER contract"
            )

        np = _require_numpy()
        expected_array_names = frozenset(
            f"{name}.npy" for name in _ACER_PARAMETER_NAMES
        )
        try:
            with zipfile.ZipFile(io.BytesIO(parameters_bytes)) as parameter_archive:
                parameter_infos = _validated_infos(
                    parameter_archive,
                    expected_names=expected_array_names,
                    location="parameter archive",
                    maximum_members=_MAX_PARAMETER_MEMBERS,
                    maximum_total_bytes=_MAX_OUTER_MEMBER_BYTES,
                )
                arrays: dict[str, Any] = {}
                for name, shape in _ACER_PARAMETER_SHAPES:
                    member_name = f"{name}.npy"
                    payload = _read_member(
                        parameter_archive,
                        parameter_infos[member_name],
                        maximum_bytes=_MAX_ARRAY_MEMBER_BYTES,
                        location="parameter archive",
                    )
                    arrays[name] = _load_array(np, payload, name, shape)
        except LegacyPolicyError:
            raise
        except BadZipfileError as exc:
            raise LegacyPolicyError("parameters is not a valid zip archive") from exc

        return cls(
            checkpoint_sha256=checkpoint_sha256,
            _parameters=MappingProxyType(arrays),
            _deterministic=deterministic,
            _seed=seed,
            _rng=np.random.default_rng(seed),
        )

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "format": "stable_baselines_2_discrete_acer_zip",
            "algorithm": "acer",
            "checkpoint_sha256": self.checkpoint_sha256,
            "observation_size": OBSERVATION_SIZE,
            "action_count": ACTION_COUNT,
            "hidden_layers": list(HIDDEN_LAYERS),
            "activation": "relu",
            "parameter_dtype": "float32",
            "selection": (
                "argmax_policy_logits"
                if self._deterministic
                else "seeded_numpy_inverse_cdf_categorical"
            ),
            "deterministic": self._deterministic,
            "sampling_seed": self._seed,
            "tensorflow_rng_bit_exact": False,
        }

    def _outputs(
        self, observation: Sequence[float]
    ) -> tuple[
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, ...],
        float,
    ]:
        np = _require_numpy()
        try:
            vector = np.asarray(observation)
        except Exception as exc:
            raise LegacyPolicyError("observation must be a numeric sequence") from exc
        if vector.dtype.kind not in "iuf":
            raise LegacyPolicyError("observation must contain only real numbers")
        if tuple(vector.shape) != (OBSERVATION_SIZE,):
            raise LegacyPolicyError(
                f"observation shape must be ({OBSERVATION_SIZE},), "
                f"got {tuple(vector.shape)}"
            )
        hidden = np.asarray(vector, dtype=np.float32).reshape(1, OBSERVATION_SIZE)
        if not bool(np.isfinite(hidden).all()):
            raise LegacyPolicyError("observation contains non-finite values")
        parameters = self._parameters
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            hidden = np.maximum(
                hidden @ parameters["model/shared_fc0/w:0"]
                + parameters["model/shared_fc0/b:0"],
                np.float32(0.0),
            )
            hidden = np.maximum(
                hidden @ parameters["model/shared_fc1/w:0"]
                + parameters["model/shared_fc1/b:0"],
                np.float32(0.0),
            )
            logits_array = (
                hidden @ parameters["model/pi/w:0"]
                + parameters["model/pi/b:0"]
            )[0]
            q_array = (
                hidden @ parameters["model/q/w:0"]
                + parameters["model/q/b:0"]
            )[0]
            value_array = (
                hidden @ parameters["model/vf/w:0"]
                + parameters["model/vf/b:0"]
            )[0]
            shifted = logits_array - np.max(logits_array)
            exponentials = np.exp(shifted)
            probability_array = exponentials / np.sum(
                exponentials, dtype=np.float32
            )
        for name, values in (
            ("policy logits", logits_array),
            ("action probabilities", probability_array),
            ("Q values", q_array),
            ("state value", value_array),
        ):
            if not bool(np.isfinite(values).all()):
                raise LegacyPolicyError(f"network produced non-finite {name}")
        logits = tuple(float(value) for value in logits_array)
        probabilities = tuple(float(value) for value in probability_array)
        q_values = tuple(float(value) for value in q_array)
        state_value = float(value_array[0])
        return logits, probabilities, q_values, state_value

    def predict(self, observation: Sequence[float]) -> LegacyPrediction:
        logits, probabilities, q_values, state_value = self._outputs(observation)
        sample_uniform: float | None = None
        if self._deterministic:
            action_index = max(range(ACTION_COUNT), key=logits.__getitem__)
        else:
            sample_uniform = float(self._rng.random())
            cumulative = 0.0
            action_index = ACTION_COUNT - 1
            for index, probability in enumerate(probabilities):
                cumulative += probability
                if sample_uniform < cumulative:
                    action_index = index
                    break
        return LegacyPrediction(
            action_index=action_index,
            q_values=q_values,
            policy_logits=logits,
            action_probabilities=probabilities,
            state_value=state_value,
            sample_uniform=sample_uniform,
        )

    def predict_raw(self, raw_body_state: Mapping[str, Any]) -> LegacyPrediction:
        return self.predict(legacy_observation(raw_body_state))


__all__ = [
    "ACTION_COUNT",
    "HIDDEN_LAYERS",
    "LAYER_NORM_EPSILON",
    "LEGACY_BODY_FIELDS",
    "LEGACY_BODY_PARTS",
    "LEGACY_JOINTS",
    "LEGACY_OUTER_KEYS",
    "LegacyACERPolicy",
    "LegacyDQNPolicy",
    "LegacyPolicyDependencyError",
    "LegacyPolicyError",
    "LegacyPrediction",
    "OBSERVATION_SIZE",
    "legacy_observation",
]
