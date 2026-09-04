"""Offline population search around expert demonstrations.

The population stage amortizes one Codex reasoning pass over several
hypotheses and cheap deterministic timing neighbors.  It does *not* launch the
game and it never interprets replay scores as live performance: all candidates
are evaluated counterfactually on the same frozen teacher observations, then a
single synthesized candidate can proceed to the normal live gate.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .demo_analysis import (
    DemoAnalysisError,
    ExpertRun,
    build_demonstration_digest,
    generate_open_loop_lasso_candidates,
    generate_timing_perturbations,
    load_expert_run,
    score_controller_on_teacher_states,
)
from .fsm import ControllerSpec, ControllerValidationError, load_controller
from .provenance import canonical_sha256, sha256_bytes
from .state_features import STATE_FEATURES


POPULATION_VERSION = 2
TEACHER_PROTOCOL_MAX_JSON_BYTES = 4 * 1024 * 1024
TEACHER_SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "heldout")

# A bounded mechanically described view for the outer-loop author.  Raw traces
# remain in runs/ and are never pasted wholesale into the skill or a prompt.
DEFAULT_DIGEST_FEATURES: tuple[str, ...] = (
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
    "joint.left_hip",
    "joint.right_hip",
    "joint.left_knee",
    "joint.right_knee",
    "joint.left_ankle",
    "joint.right_ankle",
    "left_thigh.angle",
    "right_thigh.angle",
    "left_calf.angle",
    "right_calf.angle",
    "left_foot.rel_x",
    "right_foot.rel_x",
    "left_foot.rel_y",
    "right_foot.rel_y",
)


class PopulationError(ValueError):
    """Population input or immutable workspace state is invalid."""


class _DuplicateJsonKey(ValueError):
    pass


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise _DuplicateJsonKey(f"duplicate object key {key!r}")
        value[key] = item
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value!r}")


def _strict_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number {value!r}")
    return number


def _read_strict_json_object(path: Path, *, label: str) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink():
        raise PopulationError(f"{label} must not be a symlink: {path}")
    try:
        if not path.is_file():
            raise PopulationError(f"{label} is not a regular file: {path}")
        size = path.stat().st_size
        if size > TEACHER_PROTOCOL_MAX_JSON_BYTES:
            raise PopulationError(
                f"{label} exceeds {TEACHER_PROTOCOL_MAX_JSON_BYTES} bytes: {path}"
            )
        raw = path.read_bytes()
    except OSError as exc:
        raise PopulationError(f"could not read {label} {path}: {exc}") from exc
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
            parse_float=_strict_json_float,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise PopulationError(f"{label} is not strict UTF-8 JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise PopulationError(f"{label} must be a JSON object")
    return value, raw


def _require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise PopulationError(f"{label} must be a lowercase SHA-256 hex digest")
    return value


def _normalized_splits(value: Any, *, label: str) -> dict[str, list[int]]:
    if not isinstance(value, Mapping) or set(value) != set(TEACHER_SPLIT_NAMES):
        raise PopulationError(
            f"{label} must contain exactly train, validation, and heldout"
        )
    result: dict[str, list[int]] = {}
    seen: set[int] = set()
    for name in TEACHER_SPLIT_NAMES:
        episode_ids = value[name]
        if not isinstance(episode_ids, (list, tuple)):
            raise PopulationError(f"{label}.{name} must be an episode array")
        if any(type(item) is not int or item < 1 for item in episode_ids):
            raise PopulationError(
                f"{label}.{name} must contain positive integer episode IDs"
            )
        normalized = list(episode_ids)
        if normalized != sorted(normalized) or len(normalized) != len(set(normalized)):
            raise PopulationError(
                f"{label}.{name} episode IDs must be sorted and unique"
            )
        overlap = seen.intersection(normalized)
        if overlap:
            raise PopulationError(
                f"{label} assigns episodes to more than one split: {sorted(overlap)}"
            )
        seen.update(normalized)
        result[name] = normalized
    return result


def _ensure_no_symlink_path(root: Path, relative: Path, *, label: str) -> None:
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise PopulationError(f"{label} traverses a symlink: {current}")


def _safe_repository_path(root: Path, value: Any, *, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise PopulationError(f"{label} must be a non-empty relative path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise PopulationError(f"unsafe {label}: {value!r}")
    _ensure_no_symlink_path(root, relative, label=label)
    candidate = root / relative
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise PopulationError(f"{label} escapes the repository: {value!r}") from exc
    return resolved


def _resolve_within_repository(
    root: Path,
    value: Any,
    *,
    label: str,
    relative_base: Path | None = None,
) -> Path:
    """Resolve an evidence reference, accepting historical absolute paths.

    Protocol paths always use :func:`_safe_repository_path`.  Derived evidence
    created by early versions stored absolute paths, so those references remain
    valid only when they resolve to the same pinned repository artifact.
    """

    if not isinstance(value, str) or not value:
        raise PopulationError(f"{label} must be a non-empty path")
    supplied = Path(value)
    if ".." in supplied.parts:
        raise PopulationError(f"unsafe {label}: {value!r}")
    candidate = supplied if supplied.is_absolute() else (relative_base or root) / supplied
    try:
        resolved = candidate.resolve()
        relative = resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise PopulationError(f"{label} escapes the repository: {value!r}") from exc
    _ensure_no_symlink_path(root, relative, label=label)
    return resolved


def _expect_equal(actual: Any, expected: Any, *, label: str) -> None:
    if actual != expected:
        raise PopulationError(f"{label} does not match the pinned teacher")


def _canonical_bytes(value: Any) -> bytes:
    try:
        return (
            json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise PopulationError(f"population value is not canonical JSON: {exc}") from exc


def _write_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(_canonical_bytes(value))
    except FileExistsError as exc:
        raise PopulationError(f"refusing to overwrite {path}") from exc


def _load_spec(value: ControllerSpec | Mapping[str, Any] | str | Path) -> ControllerSpec:
    if isinstance(value, ControllerSpec):
        return value
    try:
        return load_controller(value, allowed_features=STATE_FEATURES)
    except ControllerValidationError as exc:
        raise PopulationError(str(exc)) from exc


def _behavior_sha256(spec: ControllerSpec) -> str:
    value = spec.to_dict()
    value["controller_id"] = "population-behavior"
    return canonical_sha256(value)


def _json_diff(parent: Any, child: Any, path: str = "") -> list[dict[str, Any]]:
    if parent == child:
        return []
    if isinstance(parent, dict) and isinstance(child, dict):
        changes: list[dict[str, Any]] = []
        for key in sorted(set(parent) | set(child)):
            child_path = f"{path}/{key.replace('~', '~0').replace('/', '~1')}"
            if key not in parent:
                changes.append({"op": "add", "path": child_path, "value": child[key]})
            elif key not in child:
                changes.append({"op": "remove", "path": child_path, "old": parent[key]})
            else:
                changes.extend(_json_diff(parent[key], child[key], child_path))
        return changes
    return [{"op": "replace", "path": path or "/", "old": parent, "value": child}]


def _ranking_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    validation = record["scores"]["validation"]
    complexity = record["complexity"]
    return (
        -float(validation["macro_f1"]),
        -float(validation["switches"]["f1"]),
        -float(validation["accuracy"]),
        float(validation["segment_duration_mae_ticks"]),
        int(complexity["states"]),
        int(complexity["transitions"]),
        int(complexity["condition_nodes"]),
        int(complexity["canonical_bytes"]),
        str(record["behavior_sha256"]),
    )


def initialize_teacher_evidence(
    run_dir: str | Path,
    evidence_dir: str | Path,
    *,
    feature_names: Sequence[str] = DEFAULT_DIGEST_FEATURES,
) -> dict[str, Any]:
    """Bind one complete expert run and freeze a bounded train-only digest."""

    run = load_expert_run(run_dir)
    destination = Path(evidence_dir)
    if destination.exists():
        raise PopulationError(f"refusing to overwrite evidence directory {destination}")
    destination.mkdir(parents=True)

    selected = [name for name in feature_names if name in run.feature_names]
    digest = build_demonstration_digest(
        run,
        split="train",
        feature_names=selected,
    )
    digest_path = destination / "train_digest.json"
    _write_new(digest_path, digest)
    source_summary = run.summary
    manifest_path = run.run_dir / "expert_manifest.json"
    if not manifest_path.is_file():
        raise PopulationError("expert run is missing expert_manifest.json")
    manifest_sha256 = sha256_bytes(manifest_path.read_bytes())
    declared_manifest_sha256 = source_summary.get("expert_manifest_sha256")
    if declared_manifest_sha256 != manifest_sha256:
        raise PopulationError("expert manifest hash does not match run summary")

    evidence = {
        "teacher_evidence_version": POPULATION_VERSION,
        "condition": "external_rl_policy_demonstration_assisted",
        "attribution_eligible": False,
        "source_run_dir": str(run.run_dir),
        "source_expert_run_summary_sha256": run.summary_sha256,
        "source_expert_manifest_sha256": manifest_sha256,
        "checkpoint_sha256": source_summary.get("checkpoint_sha256"),
        "episodes": [
            {
                "episode": episode.number,
                "split": next(
                    name for name, ids in run.splits.items() if episode.number in ids
                ),
                "events_path": str(episode.events_path),
                "events_sha256": episode.events_sha256,
                "summary_path": str(episode.summary_path),
                "summary_sha256": episode.summary_sha256,
            }
            for episode in run.episodes
        ],
        "splits": {name: list(ids) for name, ids in run.splits.items()},
        "train_digest_path": "train_digest.json",
        "train_digest_sha256": sha256_bytes(digest_path.read_bytes()),
        "heldout_policy": (
            "heldout episodes are excluded from iterative population search; "
            "use only for a predeclared final audit"
        ),
        "claim_scope": (
            "The teacher is an external behavioral prior. Replay scores are "
            "counterfactual imitation diagnostics, not live game performance."
        ),
    }
    evidence_path = destination / "evidence.json"
    _write_new(evidence_path, evidence)
    return {
        "evidence_dir": str(destination),
        "evidence_path": str(evidence_path),
        "evidence_sha256": sha256_bytes(evidence_path.read_bytes()),
        "train_digest_path": str(digest_path),
        "train_digest_sha256": sha256_bytes(digest_path.read_bytes()),
        "episodes": len(run.episodes),
        "api_called": False,
        "live_run": False,
    }


def verify_teacher_protocol(
    experiment_dir: str | Path,
    *,
    repository_root: str | Path | None = None,
) -> dict[str, Any]:
    """Cross-check one protocol's complete frozen teacher provenance offline.

    This is an integrity operation, not an analysis split.  The expert loader
    hashes every declared episode artifact, including the sealed held-out
    files, but this function returns no observations and derives/recomputes
    evidence only from the training split.
    """

    root = Path.cwd().resolve() if repository_root is None else Path(repository_root).resolve()
    if not root.is_dir():
        raise PopulationError(f"repository root is not a directory: {root}")

    requested_experiment = Path(experiment_dir)
    if requested_experiment.is_absolute():
        try:
            resolved_experiment = requested_experiment.resolve()
            experiment_relative = resolved_experiment.relative_to(root)
        except (OSError, ValueError) as exc:
            raise PopulationError(
                f"experiment directory escapes the repository: {experiment_dir}"
            ) from exc
        _ensure_no_symlink_path(
            root, experiment_relative, label="experiment directory"
        )
    else:
        resolved_experiment = _safe_repository_path(
            root, str(requested_experiment), label="experiment directory"
        )
    if not resolved_experiment.is_dir():
        raise PopulationError(
            f"experiment directory is not a directory: {resolved_experiment}"
        )

    protocol_path = resolved_experiment / "protocol.json"
    protocol, _protocol_raw = _read_strict_json_object(
        protocol_path, label="teacher experiment protocol"
    )
    if protocol.get("protocol_version") != 1:
        raise PopulationError("teacher experiment protocol_version must be exactly 1")
    experiment_id = protocol.get("experiment_id")
    if not isinstance(experiment_id, str) or not experiment_id:
        raise PopulationError("teacher experiment requires a non-empty experiment_id")
    teacher = protocol.get("teacher_prior")
    if not isinstance(teacher, Mapping):
        raise PopulationError("teacher experiment requires a teacher_prior object")
    if teacher.get("condition") != "external_rl_policy_demonstration_assisted":
        raise PopulationError("teacher_prior condition is not the external-policy condition")
    if teacher.get("attribution_eligible") is not False:
        raise PopulationError("teacher_prior must be explicitly attribution-ineligible")
    if teacher.get("known_gait_prior") is not True:
        raise PopulationError("teacher_prior must explicitly declare known_gait_prior")
    for field in ("policy", "policy_kind", "selection"):
        if not isinstance(teacher.get(field), str) or not teacher[field]:
            raise PopulationError(f"teacher_prior.{field} must be a non-empty string")
    if type(teacher.get("deterministic")) is not bool:
        raise PopulationError("teacher_prior.deterministic must be boolean")

    source_summary_sha256 = _require_sha256(
        teacher.get("source_expert_run_summary_sha256"),
        label="teacher_prior.source_expert_run_summary_sha256",
    )
    source_manifest_sha256 = _require_sha256(
        teacher.get("source_expert_manifest_sha256"),
        label="teacher_prior.source_expert_manifest_sha256",
    )
    checkpoint_sha256 = _require_sha256(
        teacher.get("checkpoint_sha256"),
        label="teacher_prior.checkpoint_sha256",
    )
    evidence_sha256 = _require_sha256(
        teacher.get("evidence_sha256"), label="teacher_prior.evidence_sha256"
    )
    digest_sha256 = _require_sha256(
        teacher.get("train_digest_sha256"),
        label="teacher_prior.train_digest_sha256",
    )
    source_run_dir = _safe_repository_path(
        root, teacher.get("source_run_dir"), label="teacher_prior.source_run_dir"
    )
    evidence_path = _safe_repository_path(
        root, teacher.get("evidence_path"), label="teacher_prior.evidence_path"
    )
    digest_path = _safe_repository_path(
        root,
        teacher.get("train_digest_path"),
        label="teacher_prior.train_digest_path",
    )
    for label, path in (
        ("teacher_prior.evidence_path", evidence_path),
        ("teacher_prior.train_digest_path", digest_path),
    ):
        try:
            path.relative_to(resolved_experiment)
        except ValueError as exc:
            raise PopulationError(f"{label} must remain inside the experiment") from exc

    try:
        run = load_expert_run(source_run_dir)
    except DemoAnalysisError as exc:
        raise PopulationError(str(exc)) from exc
    _expect_equal(
        run.summary_sha256,
        source_summary_sha256,
        label="expert run summary SHA-256",
    )
    _expect_equal(
        run.summary.get("expert_run_summary_version"),
        2,
        label="expert run summary version",
    )
    _expect_equal(
        run.summary.get("checkpoint_sha256"),
        checkpoint_sha256,
        label="expert run checkpoint SHA-256",
    )

    protocol_splits = _normalized_splits(
        teacher.get("splits"), label="teacher_prior.splits"
    )
    run_splits = {name: list(run.splits[name]) for name in TEACHER_SPLIT_NAMES}
    _expect_equal(run_splits, protocol_splits, label="expert run episode splits")
    all_split_ids = sorted(
        episode for episode_ids in protocol_splits.values() for episode in episode_ids
    )
    _expect_equal(
        all_split_ids,
        [episode.number for episode in run.episodes],
        label="teacher split coverage",
    )

    manifest_path = source_run_dir / "expert_manifest.json"
    manifest, manifest_raw = _read_strict_json_object(
        manifest_path, label="expert manifest"
    )
    _expect_equal(
        manifest.get("expert_manifest_version"), 2, label="expert manifest version"
    )
    _expect_equal(
        sha256_bytes(manifest_raw),
        source_manifest_sha256,
        label="expert manifest SHA-256",
    )
    _expect_equal(
        run.summary.get("expert_manifest_sha256"),
        source_manifest_sha256,
        label="expert run declared manifest SHA-256",
    )
    if manifest.get("condition") != teacher.get("condition"):
        raise PopulationError("expert manifest condition does not match teacher_prior")
    if manifest.get("attribution_eligible") is not False:
        raise PopulationError("expert manifest must be attribution-ineligible")
    _expect_equal(
        manifest.get("requested_episodes"),
        len(run.episodes),
        label="expert manifest requested episode count",
    )
    manifest_splits = _normalized_splits(
        manifest.get("split_by_episode"), label="expert manifest split_by_episode"
    )
    _expect_equal(manifest_splits, protocol_splits, label="expert manifest splits")
    manifest_teacher = manifest.get("teacher")
    if not isinstance(manifest_teacher, Mapping):
        raise PopulationError("expert manifest requires a teacher object")
    for field in ("checkpoint_sha256", "policy_kind", "selection", "deterministic"):
        _expect_equal(
            manifest_teacher.get(field),
            teacher.get(field),
            label=f"expert manifest teacher.{field}",
        )
    policy_name = teacher["policy"]
    checkpoint_original_path = manifest_teacher.get("checkpoint_original_path")
    if not isinstance(policy_name, str) or not policy_name:
        raise PopulationError("teacher_prior.policy must be a non-empty string")
    if (
        not isinstance(checkpoint_original_path, str)
        or Path(checkpoint_original_path).name != f"{policy_name}.zip"
    ):
        raise PopulationError(
            "expert manifest checkpoint name does not match teacher_prior.policy"
        )

    split_by_episode = {
        episode: split
        for split, episode_ids in protocol_splits.items()
        for episode in episode_ids
    }
    top_episode_entries = run.summary.get("episodes")
    assert isinstance(top_episode_entries, list)
    for episode, entry in zip(run.episodes, top_episode_entries, strict=True):
        if "split" in entry:
            _expect_equal(
                entry["split"],
                split_by_episode[episode.number],
                label=f"expert run episode {episode.number} split",
            )

    evidence, evidence_raw = _read_strict_json_object(
        evidence_path, label="teacher evidence"
    )
    _expect_equal(
        sha256_bytes(evidence_raw), evidence_sha256, label="teacher evidence SHA-256"
    )
    _expect_equal(
        evidence.get("teacher_evidence_version"),
        POPULATION_VERSION,
        label="teacher evidence version",
    )
    _expect_equal(
        evidence.get("condition"), teacher.get("condition"), label="teacher evidence condition"
    )
    if evidence.get("attribution_eligible") is not False:
        raise PopulationError("teacher evidence must be attribution-ineligible")
    for field, expected in (
        ("source_expert_run_summary_sha256", source_summary_sha256),
        ("source_expert_manifest_sha256", source_manifest_sha256),
        ("checkpoint_sha256", checkpoint_sha256),
    ):
        _expect_equal(
            evidence.get(field), expected, label=f"teacher evidence {field}"
        )
    evidence_source_run = _resolve_within_repository(
        root,
        evidence.get("source_run_dir"),
        label="teacher evidence source_run_dir",
    )
    _expect_equal(
        evidence_source_run, source_run_dir, label="teacher evidence source run"
    )
    evidence_splits = _normalized_splits(
        evidence.get("splits"), label="teacher evidence splits"
    )
    _expect_equal(evidence_splits, protocol_splits, label="teacher evidence splits")

    evidence_episodes = evidence.get("episodes")
    if not isinstance(evidence_episodes, list) or len(evidence_episodes) != len(
        run.episodes
    ):
        raise PopulationError("teacher evidence episodes do not match the expert run")
    for episode, entry in zip(run.episodes, evidence_episodes, strict=True):
        if not isinstance(entry, Mapping):
            raise PopulationError(
                f"teacher evidence episode {episode.number} must be an object"
            )
        for field, expected in (
            ("episode", episode.number),
            ("split", split_by_episode[episode.number]),
            ("events_sha256", episode.events_sha256),
            ("summary_sha256", episode.summary_sha256),
        ):
            _expect_equal(
                entry.get(field),
                expected,
                label=f"teacher evidence episode {episode.number} {field}",
            )
        events_reference = _resolve_within_repository(
            root,
            entry.get("events_path"),
            label=f"teacher evidence episode {episode.number} events_path",
            relative_base=source_run_dir,
        )
        summary_reference = _resolve_within_repository(
            root,
            entry.get("summary_path"),
            label=f"teacher evidence episode {episode.number} summary_path",
            relative_base=source_run_dir,
        )
        _expect_equal(
            events_reference,
            episode.events_path.resolve(),
            label=f"teacher evidence episode {episode.number} events path",
        )
        _expect_equal(
            summary_reference,
            episode.summary_path.resolve(),
            label=f"teacher evidence episode {episode.number} summary path",
        )

    evidence_digest_reference = _resolve_within_repository(
        root,
        evidence.get("train_digest_path"),
        label="teacher evidence train_digest_path",
        relative_base=evidence_path.parent,
    )
    _expect_equal(
        evidence_digest_reference, digest_path, label="teacher evidence train digest path"
    )
    _expect_equal(
        evidence.get("train_digest_sha256"),
        digest_sha256,
        label="teacher evidence train digest SHA-256",
    )

    digest, digest_raw = _read_strict_json_object(
        digest_path, label="teacher train digest"
    )
    _expect_equal(
        sha256_bytes(digest_raw), digest_sha256, label="teacher train digest SHA-256"
    )
    _expect_equal(digest.get("digest_version"), 2, label="teacher train digest version")
    _expect_equal(
        digest.get("source_expert_run_summary_sha256"),
        source_summary_sha256,
        label="teacher train digest source run",
    )
    _expect_equal(
        digest.get("requested_split"), "train", label="teacher digest requested split"
    )
    _expect_equal(
        digest.get("episode_ids"),
        protocol_splits["train"],
        label="teacher train digest episodes",
    )
    digest_splits = _normalized_splits(
        digest.get("splits"), label="teacher train digest splits"
    )
    _expect_equal(digest_splits, protocol_splits, label="teacher train digest splits")

    selected_features = [
        name for name in DEFAULT_DIGEST_FEATURES if name in run.feature_names
    ]
    try:
        recomputed_digest = build_demonstration_digest(
            run, split="train", feature_names=selected_features
        )
    except DemoAnalysisError as exc:
        raise PopulationError(str(exc)) from exc
    _expect_equal(
        digest, recomputed_digest, label="recomputed train-only teacher digest"
    )
    _expect_equal(
        sha256_bytes(_canonical_bytes(recomputed_digest)),
        digest_sha256,
        label="canonical recomputed teacher digest SHA-256",
    )

    return {
        "verified": True,
        "experiment_id": experiment_id,
        "protocol_path": protocol_path.relative_to(root).as_posix(),
        "teacher_policy": policy_name,
        "source_expert_run_summary_sha256": source_summary_sha256,
        "source_expert_manifest_sha256": source_manifest_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "evidence_sha256": evidence_sha256,
        "train_digest_sha256": digest_sha256,
        "verified_episode_count": len(run.episodes),
        "verified_split_counts": {
            name: len(protocol_splits[name]) for name in TEACHER_SPLIT_NAMES
        },
        "train_digest_recomputed": True,
        "heldout_integrity_checked": True,
        "heldout_used": False,
        "heldout_content_returned": False,
        "api_called": False,
        "live_run": False,
    }


def build_population(
    parent_controller: ControllerSpec | Mapping[str, Any] | str | Path,
    expert_run: ExpertRun | str | Path,
    authored_controllers: Iterable[
        ControllerSpec | Mapping[str, Any] | str | Path
    ] = (),
    *,
    expected_expert_run_summary_sha256: str | None = None,
    include_timing_perturbations: bool = True,
    timing_deltas: Sequence[int] = (-1, 1),
    teacher_lasso_candidates: int = 0,
    max_candidates: int = 32,
) -> dict[str, Any]:
    """Score a diverse bounded population without consulting held-out data."""

    if type(max_candidates) is not int or not 1 <= max_candidates <= 128:
        raise PopulationError("max_candidates must be an integer from 1 to 128")
    if (
        type(teacher_lasso_candidates) is not int
        or not 0 <= teacher_lasso_candidates <= 128
    ):
        raise PopulationError(
            "teacher_lasso_candidates must be an integer from 0 to 128"
        )
    run = expert_run if isinstance(expert_run, ExpertRun) else load_expert_run(expert_run)
    if expected_expert_run_summary_sha256 is not None:
        expected_summary_sha256 = _require_sha256(
            expected_expert_run_summary_sha256,
            label="expected_expert_run_summary_sha256",
        )
        if run.summary_sha256 != expected_summary_sha256:
            raise PopulationError(
                "expert run summary SHA-256 does not match the pinned teacher"
            )
    parent = _load_spec(parent_controller)
    base_sources: list[tuple[str, ControllerSpec]] = [("parent", parent)]
    for index, controller in enumerate(authored_controllers, start=1):
        base_sources.append(
            (f"codex_authored_{index:02d}", _load_spec(controller))
        )
    if teacher_lasso_candidates:
        try:
            lassos = generate_open_loop_lasso_candidates(
                run,
                split="train",
                max_candidates=teacher_lasso_candidates,
            )
        except DemoAnalysisError as exc:
            raise PopulationError(str(exc)) from exc
        base_sources.extend(
            (f"teacher_train_lasso_{index:03d}", _load_spec(controller))
            for index, controller in enumerate(lassos, start=1)
        )

    # Score every explicitly reasoned-about hypothesis before any mechanical
    # neighbor.  Then interleave the neighborhoods so a candidate cap cannot
    # spend the whole budget perturbing only the parent while ignoring the
    # authored alternatives.
    sources: list[tuple[str, ControllerSpec]] = list(base_sources)

    if include_timing_perturbations:
        neighborhoods: list[tuple[str, list[ControllerSpec]]] = []
        for base_source, base_spec in base_sources:
            try:
                variants = generate_timing_perturbations(
                    base_spec,
                    deltas=timing_deltas,
                    max_candidates=max_candidates,
                )
            except DemoAnalysisError as exc:
                raise PopulationError(str(exc)) from exc
            neighborhoods.append(
                (base_source, [_load_spec(value) for value in variants])
            )
        for offset in range(
            max((len(variants) for _source, variants in neighborhoods), default=0)
        ):
            for base_source, variants in neighborhoods:
                if offset < len(variants):
                    sources.append(
                        (
                            "deterministic_timing_perturbation_of_"
                            f"{base_source}_{offset + 1:03d}",
                            variants[offset],
                        )
                    )

    parent_behavior = _behavior_sha256(parent)
    parent_value = parent.to_dict()
    records: list[dict[str, Any]] = []
    seen_structural: set[str] = set()
    seen_replay: dict[str, dict[str, Any]] = {}
    structural_duplicates = 0
    replay_equivalent_perturbations = 0
    for source, spec in sources:
        behavior_sha256 = _behavior_sha256(spec)
        if behavior_sha256 in seen_structural:
            structural_duplicates += 1
            continue
        seen_structural.add(behavior_sha256)
        value = spec.to_dict()
        mutation_parent = json.loads(json.dumps(parent_value, allow_nan=False))
        mutation_child = json.loads(json.dumps(value, allow_nan=False))
        mutation_parent["controller_id"] = "population-behavior"
        mutation_child["controller_id"] = "population-behavior"
        try:
            train_score = score_controller_on_teacher_states(
                spec, run, split="train"
            )
            validation_score = score_controller_on_teacher_states(
                spec, run, split="validation"
            )
        except DemoAnalysisError as exc:
            raise PopulationError(str(exc)) from exc
        replay_behavior_sha256 = canonical_sha256(
            {
                "train": train_score["predicted_action_trace_sha256"],
                "validation": validation_score[
                    "predicted_action_trace_sha256"
                ],
            }
        )
        is_mechanical = source.startswith(
            "deterministic_timing_perturbation_of_"
        )
        replay_equivalent = seen_replay.get(replay_behavior_sha256)
        if is_mechanical and replay_equivalent is not None:
            replay_equivalent["replay_equivalent_sources"].append(
                {
                    "source": source,
                    "controller_sha256": spec.sha256,
                    "behavior_sha256": behavior_sha256,
                }
            )
            replay_equivalent_perturbations += 1
            continue
        record = {
            "source": source,
            "controller": value,
            "controller_id": spec.controller_id,
            "controller_sha256": spec.sha256,
            "behavior_sha256": behavior_sha256,
            "replay_behavior_sha256": replay_behavior_sha256,
            "replay_equivalent_sources": [],
            "is_parent_behavior": behavior_sha256 == parent_behavior,
            "mutation_from_parent": _json_diff(mutation_parent, mutation_child),
            "complexity": {
                "states": spec.complexity[0],
                "transitions": spec.complexity[1],
                "condition_nodes": spec.complexity[2],
                "canonical_bytes": spec.complexity[3],
            },
            "scores": {
                "train": train_score,
                "validation": validation_score,
            },
        }
        records.append(record)
        seen_replay.setdefault(replay_behavior_sha256, record)
        if len(records) >= max_candidates:
            break

    ranked = sorted(records, key=_ranking_key)
    for rank, record in enumerate(ranked, start=1):
        record["validation_rank"] = rank
    return {
        "population_version": POPULATION_VERSION,
        "evidence_kind": "counterfactual_fsm_replay_on_teacher_states",
        "environment_performance_claim": False,
        "source_expert_run_summary_sha256": run.summary_sha256,
        "parent_controller_sha256": parent.sha256,
        "parent_behavior_sha256": parent_behavior,
        "candidate_count": len(ranked),
        "deduplication": {
            "structural_duplicates": structural_duplicates,
            "replay_equivalent_mechanical_perturbations": (
                replay_equivalent_perturbations
            ),
            "policy": (
                "Exact structural duplicates are removed. Mechanical timing "
                "perturbations with identical train+validation action traces "
                "are consolidated into the first explicit behavior; authored "
                "hypotheses remain distinct even when observationally equivalent."
            ),
        },
        "search_splits": ["train", "validation"],
        "teacher_lasso_candidates_requested": teacher_lasso_candidates,
        "heldout_used": False,
        "ranking": (
            "validation lexicographic: macro_f1, switch_f1, accuracy, "
            "negative segment-duration MAE, then lower complexity"
        ),
        "warning": (
            "Teacher-state replay has covariate shift and cannot establish live "
            "QWOP performance. Register only a synthesized finalist for live evaluation."
        ),
        "candidates": ranked,
    }


def write_population(
    population: Mapping[str, Any], output_dir: str | Path
) -> dict[str, Any]:
    """Freeze candidate controllers and a ranked report without overwriting."""

    destination = Path(output_dir)
    if destination.exists():
        raise PopulationError(f"refusing to overwrite population directory {destination}")
    candidates = population.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise PopulationError("population must contain at least one candidate")
    destination.mkdir(parents=True)
    report = json.loads(json.dumps(population, allow_nan=False))
    for index, record in enumerate(report["candidates"], start=1):
        controller = record.pop("controller", None)
        if not isinstance(controller, dict):
            raise PopulationError(f"population candidate {index} lacks a controller")
        path = destination / f"candidate-{index:03d}.json"
        _write_new(path, controller)
        record["controller_path"] = path.name
        record["controller_artifact_sha256"] = sha256_bytes(path.read_bytes())
    report_path = destination / "population.json"
    _write_new(report_path, report)
    return {
        "population_dir": str(destination),
        "report_path": str(report_path),
        "report_sha256": sha256_bytes(report_path.read_bytes()),
        "candidate_count": len(report["candidates"]),
        "best_candidate_path": str(
            destination / report["candidates"][0]["controller_path"]
        ),
        "heldout_used": False,
        "api_called": False,
        "live_run": False,
    }


__all__ = [
    "DEFAULT_DIGEST_FEATURES",
    "POPULATION_VERSION",
    "PopulationError",
    "build_population",
    "initialize_teacher_evidence",
    "verify_teacher_protocol",
    "write_population",
]
