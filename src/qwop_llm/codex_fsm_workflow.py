"""Offline workspace for iterative, Codex-authored QWOP controllers.

This module is intentionally outside the real-time control path.  It freezes
one candidate at a time, ingests only completed FSM runs, and projects the
append-only history into the next action for the repository-local Codex skill.
It never imports :mod:`qwop_llm.fsm_runner`, Selenium, or an API client.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
from statistics import median
from typing import Any

from .experiment_ledger import ExperimentLedger
from .fsm import ControllerSpec, FSMController, load_controller
from .provenance import (
    canonical_sha256,
    collect_fsm_execution_provenance,
    collect_source_provenance,
    sha256_bytes,
)
from .state_features import STATE_FEATURES


WORKFLOW_VERSION = 1
CONDITION = "codex_agent_repository_assisted_v1"
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENT_DIR = _REPOSITORY_ROOT / "experiments/codex-fsm-authoring-v1"
DEFAULT_RUNS_DIR = _REPOSITORY_ROOT / "runs"
METRICS = (
    "net_distance_m",
    "max_forward_distance_m",
    "distance_auc_m_s",
    "upright_survival_s",
)
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_EVENT_BYTES = 64 * 1024 * 1024
MAX_EVENT_RECORDS = 10_000
MAX_RUN_DIRECTORIES = 10_000
MAX_SOURCE_FILE_BYTES = 8 * 1024 * 1024
_CANDIDATE_RE = re.compile(r"^codex-fsm-(\d{4})$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class CodexFSMWorkflowError(ValueError):
    """Raised when iterative workspace state is invalid or ambiguous."""


class _DuplicateKeyError(ValueError):
    pass


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value!r}")


def _strict_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number {value!r}")
    return number


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, child in pairs:
        if key in value:
            raise _DuplicateKeyError(f"duplicate object key {key!r}")
        value[key] = child
    return value


def _read_bytes(path: Path, *, label: str, limit: int) -> bytes:
    if path.is_symlink():
        raise CodexFSMWorkflowError(f"{label} must not be a symlink: {path}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise CodexFSMWorkflowError(f"cannot read {label} {path}: {exc}") from exc
    if len(raw) > limit:
        raise CodexFSMWorkflowError(f"{label} exceeds {limit} bytes: {path}")
    return raw


def _read_json_object(path: Path, *, label: str, limit: int = MAX_JSON_BYTES) -> dict:
    raw = _read_bytes(path, label=label, limit=limit)
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_strict_float,
        )
    except (UnicodeError, json.JSONDecodeError, _DuplicateKeyError, ValueError) as exc:
        raise CodexFSMWorkflowError(f"invalid {label} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CodexFSMWorkflowError(f"{label} root must be a JSON object: {path}")
    return value


def _canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise CodexFSMWorkflowError(f"value is not canonical JSON: {exc}") from exc


def _write_new(path: Path, value: Mapping[str, Any] | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, bytes) else _canonical_bytes(value)
    try:
        with path.open("xb") as stream:
            stream.write(raw)
    except FileExistsError as exc:
        raise CodexFSMWorkflowError(f"refusing to overwrite {path}") from exc


def _repo_root() -> Path:
    return _REPOSITORY_ROOT


def _display_path(path: Path, *, root: Path | None = None) -> str:
    resolved = path.resolve()
    base = (root or _repo_root()).resolve()
    try:
        return resolved.relative_to(base).as_posix()
    except ValueError:
        return str(resolved)


def _require_text(value: Any, *, label: str, minimum: int = 1) -> str:
    if not isinstance(value, str) or len(value.strip()) < minimum:
        raise CodexFSMWorkflowError(
            f"{label} must be a string with at least {minimum} non-whitespace characters"
        )
    if len(value) > 4_000:
        raise CodexFSMWorkflowError(f"{label} exceeds 4000 characters")
    return value.strip()


def _require_sha256(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise CodexFSMWorkflowError(f"{label} must be a lowercase SHA-256")
    return value


def load_codex_protocol(experiment_dir: Path = DEFAULT_EXPERIMENT_DIR) -> dict[str, Any]:
    """Load and validate the checked-in Codex authoring protocol."""

    protocol = _read_json_object(
        experiment_dir / "protocol.json", label="Codex FSM protocol"
    )
    if protocol.get("protocol_version") != WORKFLOW_VERSION:
        raise CodexFSMWorkflowError("Codex FSM protocol_version must be exactly 1")
    if protocol.get("condition") != CONDITION:
        raise CodexFSMWorkflowError(
            f"Codex FSM protocol condition must be exactly {CONDITION!r}"
        )
    _require_text(protocol.get("experiment_id"), label="experiment_id")
    bootstrap = protocol.get("bootstrap")
    if not isinstance(bootstrap, dict):
        raise CodexFSMWorkflowError("protocol bootstrap must be an object")
    bootstrap_path = bootstrap.get("controller_path")
    if not isinstance(bootstrap_path, str) or not bootstrap_path:
        raise CodexFSMWorkflowError("protocol bootstrap.controller_path is invalid")
    bootstrap_spec = load_controller(
        _repo_root() / bootstrap_path, allowed_features=STATE_FEATURES
    )
    if bootstrap_spec.sha256 != bootstrap.get("controller_sha256"):
        raise CodexFSMWorkflowError("protocol bootstrap controller hash mismatch")
    authoring = protocol.get("authoring")
    if not isinstance(authoring, dict):
        raise CodexFSMWorkflowError("protocol authoring must be an object")
    expected_authoring = {
        "proposer_type": "codex_agent",
        "prior_condition": "prior_assisted",
        "attribution_eligible": False,
        "maximum_pending_candidates": 1,
    }
    for key, expected in expected_authoring.items():
        if authoring.get(key) != expected:
            raise CodexFSMWorkflowError(
                f"protocol authoring.{key} must be exactly {expected!r}"
            )
    evaluation = protocol.get("evaluation")
    if not isinstance(evaluation, dict):
        raise CodexFSMWorkflowError("protocol evaluation must be an object")
    required = evaluation.get("required_episodes_per_candidate")
    if isinstance(required, bool) or not isinstance(required, int) or required < 2:
        raise CodexFSMWorkflowError(
            "protocol evaluation.required_episodes_per_candidate must be an integer >= 2"
        )
    max_secs = evaluation.get("max_episode_secs")
    if (
        isinstance(max_secs, bool)
        or not isinstance(max_secs, (int, float))
        or not math.isfinite(max_secs)
        or max_secs <= 0
    ):
        raise CodexFSMWorkflowError(
            "protocol evaluation.max_episode_secs must be finite and positive"
        )
    overrun_limit = evaluation.get("maximum_tick_overrun_fraction")
    if (
        isinstance(overrun_limit, bool)
        or not isinstance(overrun_limit, (int, float))
        or not math.isfinite(overrun_limit)
        or not 0 <= overrun_limit < 1
    ):
        raise CodexFSMWorkflowError(
            "protocol evaluation.maximum_tick_overrun_fraction must be in [0, 1)"
        )
    p95_lateness_limit = evaluation.get("maximum_p95_schedule_lateness_ms")
    if (
        isinstance(p95_lateness_limit, bool)
        or not isinstance(p95_lateness_limit, (int, float))
        or not math.isfinite(p95_lateness_limit)
        or p95_lateness_limit <= 0
    ):
        raise CodexFSMWorkflowError(
            "protocol evaluation.maximum_p95_schedule_lateness_ms must be positive"
        )
    p95_interval_limit = evaluation.get(
        "maximum_p95_action_interval_error_ms"
    )
    if (
        isinstance(p95_interval_limit, bool)
        or not isinstance(p95_interval_limit, (int, float))
        or not math.isfinite(p95_interval_limit)
        or p95_interval_limit <= 0
    ):
        raise CodexFSMWorkflowError(
            "protocol evaluation.maximum_p95_action_interval_error_ms "
            "must be positive"
        )
    if evaluation.get("development_metric_order") != list(METRICS):
        raise CodexFSMWorkflowError(
            f"protocol development_metric_order must be exactly {list(METRICS)!r}"
        )
    minimum_deltas = evaluation.get("development_metric_minimum_deltas")
    if not isinstance(minimum_deltas, dict) or set(minimum_deltas) != set(METRICS):
        raise CodexFSMWorkflowError(
            "protocol development_metric_minimum_deltas must name every metric exactly"
        )
    for name in METRICS:
        delta = minimum_deltas[name]
        if (
            isinstance(delta, bool)
            or not isinstance(delta, (int, float))
            or not math.isfinite(delta)
            or delta <= 0
        ):
            raise CodexFSMWorkflowError(
                f"protocol minimum delta for {name} must be finite and positive"
            )
    if evaluation.get("formal_promotion_rule") is not None:
        raise CodexFSMWorkflowError(
            "v1 Codex authoring protocol must not claim a formal promotion rule"
        )
    execution = protocol.get("execution")
    expected_execution = {
        "visible_browser": True,
        "save_frames": False,
        "model_api_calls": False,
        "actor": "local_deterministic_fsm",
        "tick_ms": 100,
        "tick_overrun_tolerance_ms": 25,
    }
    if not isinstance(execution, dict):
        raise CodexFSMWorkflowError("protocol execution must be an object")
    for key, expected in expected_execution.items():
        if execution.get(key) != expected:
            raise CodexFSMWorkflowError(
                f"protocol execution.{key} must be exactly {expected!r}"
            )
    return protocol


def _candidate_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        record["payload"]
        for record in records
        if record["payload"].get("record_type") == "candidate"
    ]


def _evaluation_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        record["payload"]
        for record in records
        if record["payload"].get("record_type") == "evaluation"
    ]


def _selection_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        record["payload"]
        for record in records
        if record["payload"].get("record_type") == "selection"
    ]


def _metric_score(value: Mapping[str, Any], *, label: str) -> tuple[float, ...]:
    medians = value.get("metric_medians")
    if not isinstance(medians, dict):
        raise CodexFSMWorkflowError(f"{label} is missing metric medians")
    score: list[float] = []
    for name in METRICS:
        metric = medians.get(name)
        if (
            isinstance(metric, bool)
            or not isinstance(metric, (int, float))
            or not math.isfinite(float(metric))
        ):
            raise CodexFSMWorkflowError(f"{label} has invalid median {name}")
        score.append(float(metric))
    return tuple(score)


def _validate_history(
    protocol: Mapping[str, Any], records: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Validate semantic lineage on top of the ledger's hash-chain checks."""

    experiment_id = protocol["experiment_id"]
    protocol_sha256 = canonical_sha256(protocol)
    candidates: dict[str, dict[str, Any]] = {}
    evaluations: dict[str, dict[str, Any]] = {}
    selections: list[dict[str, Any]] = []
    controller_hashes: set[str] = set()
    behavior_hashes: set[str] = set()
    run_summary_hashes: set[str] = set()
    development_incumbent: str | None = None
    development_incumbent_baseline: dict[str, Any] | None = None

    for envelope in records:
        payload = envelope["payload"]
        record_type = payload.get("record_type")
        if record_type not in {"candidate", "evaluation", "selection"}:
            raise CodexFSMWorkflowError(
                f"unknown Codex FSM ledger record_type {record_type!r} at sequence "
                f"{envelope['sequence']}"
            )
        if payload.get("experiment_id") != experiment_id:
            raise CodexFSMWorkflowError(
                f"ledger sequence {envelope['sequence']} has the wrong experiment_id"
            )
        if payload.get("protocol_sha256") != protocol_sha256:
            raise CodexFSMWorkflowError(
                "protocol.json changed after the experiment ledger began; "
                "start a new versioned experiment directory instead of reinterpreting history"
            )
        if payload.get("prior_condition") != "prior_assisted":
            raise CodexFSMWorkflowError(
                f"ledger sequence {envelope['sequence']} is not prior_assisted"
            )
        if payload.get("attribution_eligible") is not False:
            raise CodexFSMWorkflowError(
                f"ledger sequence {envelope['sequence']} must be non-attributable"
            )

        if record_type == "candidate":
            candidate_id = payload.get("candidate_id")
            if not isinstance(candidate_id, str) or not _CANDIDATE_RE.fullmatch(
                candidate_id
            ):
                raise CodexFSMWorkflowError(
                    f"invalid candidate_id at ledger sequence {envelope['sequence']}"
                )
            if candidate_id in candidates:
                raise CodexFSMWorkflowError(f"duplicate candidate_id {candidate_id!r}")
            if payload.get("record_id") != candidate_id:
                raise CodexFSMWorkflowError(
                    f"candidate {candidate_id!r} record_id mismatch"
                )
            if payload.get("proposer_type") != "codex_agent":
                raise CodexFSMWorkflowError(
                    f"candidate {candidate_id!r} proposer_type must be codex_agent"
                )
            controller_hash = _require_sha256(
                payload.get("controller_sha256"), label="candidate controller_sha256"
            )
            behavior_hash = _require_sha256(
                payload.get("behavior_sha256"), label="candidate behavior_sha256"
            )
            if controller_hash in controller_hashes or behavior_hash in behavior_hashes:
                raise CodexFSMWorkflowError(
                    f"candidate {candidate_id!r} duplicates a prior controller behavior"
                )
            parent_id = payload.get("parent_candidate_id")
            if parent_id is not None:
                if parent_id not in candidates:
                    raise CodexFSMWorkflowError(
                        f"candidate {candidate_id!r} has orphan/forward parent {parent_id!r}"
                    )
                if payload.get("parent_controller_sha256") != candidates[parent_id].get(
                    "controller_sha256"
                ):
                    raise CodexFSMWorkflowError(
                        f"candidate {candidate_id!r} parent hash does not match {parent_id!r}"
                    )
                if parent_id != development_incumbent:
                    raise CodexFSMWorkflowError(
                        f"candidate {candidate_id!r} parent was not the selected development incumbent"
                    )
            elif candidates:
                raise CodexFSMWorkflowError("only the first candidate may have no parent")
            candidates[candidate_id] = payload
            controller_hashes.add(controller_hash)
            behavior_hashes.add(behavior_hash)
            continue

        if record_type == "evaluation":
            if any(
                prior_id not in {item.get("evaluation_id") for item in selections}
                for prior_id in evaluations
            ):
                raise CodexFSMWorkflowError(
                    "an evaluation cannot be appended before the prior evaluation is selected"
                )
            evaluation_id = _require_text(
                payload.get("evaluation_id"), label="evaluation_id"
            )
            if evaluation_id in evaluations:
                raise CodexFSMWorkflowError(f"duplicate evaluation_id {evaluation_id!r}")
            if payload.get("record_id") != evaluation_id:
                raise CodexFSMWorkflowError(
                    f"evaluation {evaluation_id!r} record_id mismatch"
                )
            candidate_id = payload.get("candidate_id")
            if candidate_id not in candidates:
                raise CodexFSMWorkflowError(
                    f"evaluation {evaluation_id!r} references unknown candidate {candidate_id!r}"
                )
            if any(
                prior.get("candidate_id") == candidate_id
                for prior in evaluations.values()
            ):
                raise CodexFSMWorkflowError(
                    f"candidate {candidate_id!r} has more than one evaluation record"
                )
            if payload.get("controller_sha256") != candidates[candidate_id].get(
                "controller_sha256"
            ):
                raise CodexFSMWorkflowError(
                    f"evaluation {evaluation_id!r} controller hash mismatch"
                )
            run_summary_sha256 = _require_sha256(
                payload.get("run_summary_sha256"),
                label=f"evaluation {evaluation_id} run summary hash",
            )
            if run_summary_sha256 in run_summary_hashes:
                raise CodexFSMWorkflowError(
                    f"evaluation {evaluation_id!r} reuses prior run evidence"
                )
            cohort = payload.get("cohort")
            cohort_sha256 = _require_sha256(
                payload.get("cohort_sha256"),
                label=f"evaluation {evaluation_id} cohort hash",
            )
            if not isinstance(cohort, dict) or canonical_sha256(cohort) != cohort_sha256:
                raise CodexFSMWorkflowError(
                    f"evaluation {evaluation_id!r} cohort hash mismatch"
                )
            _metric_score(payload, label=f"evaluation {evaluation_id}")
            if payload.get("prior_development_incumbent_candidate_id") != development_incumbent:
                raise CodexFSMWorkflowError(
                    f"evaluation {evaluation_id!r} has stale incumbent context"
                )
            reference = payload.get("matched_incumbent_reference")
            if development_incumbent is None:
                if (
                    development_incumbent_baseline is not None
                    or payload.get("comparison_basis") != "bootstrap_without_incumbent"
                    or payload.get("prior_development_incumbent_cohort_sha256") is not None
                    or reference is not None
                ):
                    raise CodexFSMWorkflowError(
                        f"bootstrap evaluation {evaluation_id!r} has invalid comparison metadata"
                    )
            else:
                if development_incumbent_baseline is None:
                    raise CodexFSMWorkflowError(
                        f"development incumbent {development_incumbent!r} lacks a comparison baseline"
                    )
                prior_cohort = development_incumbent_baseline["cohort_sha256"]
                if payload.get("prior_development_incumbent_cohort_sha256") != prior_cohort:
                    raise CodexFSMWorkflowError(
                        f"evaluation {evaluation_id!r} has stale incumbent cohort context"
                    )
                if cohort_sha256 == prior_cohort:
                    if (
                        payload.get("comparison_basis") != "current_incumbent_baseline"
                        or reference is not None
                    ):
                        raise CodexFSMWorkflowError(
                            f"evaluation {evaluation_id!r} has unexpected matched reference"
                        )
                else:
                    if (
                        payload.get("comparison_basis") != "matched_incumbent_rerun"
                        or not isinstance(reference, dict)
                    ):
                        raise CodexFSMWorkflowError(
                            f"evaluation {evaluation_id!r} requires a matched incumbent rerun"
                        )
                    reference_hash = _require_sha256(
                        reference.get("run_summary_sha256"),
                        label=f"evaluation {evaluation_id} reference run summary hash",
                    )
                    if (
                        reference_hash == run_summary_sha256
                        or reference_hash in run_summary_hashes
                    ):
                        raise CodexFSMWorkflowError(
                            f"evaluation {evaluation_id!r} reuses run evidence as its incumbent reference"
                        )
                    if (
                        reference.get("reference_role")
                        != "unchanged_development_incumbent"
                        or reference.get("candidate_id") != development_incumbent
                        or reference.get("controller_sha256")
                        != candidates[development_incumbent].get("controller_sha256")
                        or reference.get("candidate_manifest_sha256")
                        != candidates[development_incumbent].get("manifest_sha256")
                        or reference.get("cohort_sha256") != cohort_sha256
                        or reference.get("cohort") != cohort
                        or reference.get("required_episodes")
                        != protocol["evaluation"]["required_episodes_per_candidate"]
                        or reference.get("completed_episodes")
                        != protocol["evaluation"]["required_episodes_per_candidate"]
                        or reference.get("integrity_status")
                        != "verified_hashes_source_snapshot_fsm_replay_and_metrics"
                    ):
                        raise CodexFSMWorkflowError(
                            f"evaluation {evaluation_id!r} has invalid incumbent reference metadata"
                        )
                    registered_evaluation_id = reference.get(
                        "registered_evaluation_id"
                    )
                    if (
                        registered_evaluation_id not in evaluations
                        or evaluations[registered_evaluation_id].get("candidate_id")
                        != development_incumbent
                    ):
                        raise CodexFSMWorkflowError(
                            f"evaluation {evaluation_id!r} has an invalid incumbent "
                            "registered_evaluation_id"
                        )
                    _metric_score(
                        reference,
                        label=f"evaluation {evaluation_id} incumbent reference",
                    )
                    run_summary_hashes.add(reference_hash)
            run_summary_hashes.add(run_summary_sha256)
            evaluations[evaluation_id] = payload
            continue

        selection_id = _require_text(payload.get("selection_id"), label="selection_id")
        if payload.get("record_id") != selection_id:
            raise CodexFSMWorkflowError(
                f"selection {selection_id!r} record_id mismatch"
            )
        if any(prior.get("selection_id") == selection_id for prior in selections):
            raise CodexFSMWorkflowError(f"duplicate selection_id {selection_id!r}")
        evaluation_id = payload.get("evaluation_id")
        if evaluation_id not in evaluations:
            raise CodexFSMWorkflowError(
                f"selection {selection_id!r} references unknown evaluation {evaluation_id!r}"
            )
        if any(prior.get("evaluation_id") == evaluation_id for prior in selections):
            raise CodexFSMWorkflowError(
                f"evaluation {evaluation_id!r} has more than one selection"
            )
        if payload.get("evaluated_candidate_id") != evaluations[evaluation_id].get(
            "candidate_id"
        ):
            raise CodexFSMWorkflowError(
                f"selection {selection_id!r} evaluated candidate mismatch"
            )
        previous = payload.get("previous_development_incumbent_candidate_id")
        if previous != development_incumbent:
            raise CodexFSMWorkflowError(
                f"selection {selection_id!r} has stale previous incumbent"
            )
        next_incumbent = payload.get("development_incumbent_candidate_id")
        if next_incumbent not in candidates:
            raise CodexFSMWorkflowError(
                f"selection {selection_id!r} names unknown development incumbent"
            )
        if payload.get("formal_incumbent_candidate_id") is not None:
            raise CodexFSMWorkflowError(
                "v1 exploratory selections must not claim a formal incumbent"
            )
        expected_selection = _selection_payload(
            protocol=protocol,
            history={
                "candidates": candidates,
                "evaluations": evaluations,
                "selections": selections,
                "development_incumbent_candidate_id": development_incumbent,
                "development_incumbent_baseline": development_incumbent_baseline,
            },
            evaluation=evaluations[evaluation_id],
            created_at=payload.get("created_at_utc"),
        )
        if payload != expected_selection:
            raise CodexFSMWorkflowError(
                f"selection {selection_id!r} metadata does not match its evidence"
            )
        development_incumbent = next_incumbent
        development_incumbent_baseline = {
            "candidate_id": next_incumbent,
            "cohort_sha256": payload["development_incumbent_cohort_sha256"],
            "score": tuple(payload["development_incumbent_score"]),
            "evidence": payload["development_incumbent_evidence"],
        }
        selections.append(payload)

    evaluated_candidate_ids = {
        evaluation["candidate_id"] for evaluation in evaluations.values()
    }
    pending = [
        candidate_id
        for candidate_id in candidates
        if candidate_id not in evaluated_candidate_ids
    ]
    if len(pending) > 1:
        raise CodexFSMWorkflowError(
            f"history has more than one unevaluated candidate: {pending!r}"
        )
    unselected = [
        evaluation_id
        for evaluation_id in evaluations
        if not any(
            selection.get("evaluation_id") == evaluation_id
            for selection in selections
        )
    ]
    if len(unselected) > 1:
        raise CodexFSMWorkflowError(
            f"history has multiple evaluations without selections: {unselected!r}"
        )
    return {
        "candidates": candidates,
        "evaluations": evaluations,
        "selections": selections,
        "pending_candidate_id": pending[0] if pending else None,
        "unselected_evaluation_id": unselected[0] if unselected else None,
        "development_incumbent_candidate_id": development_incumbent,
        "development_incumbent_baseline": development_incumbent_baseline,
    }


def _behavior_sha256(controller: ControllerSpec) -> str:
    value = controller.to_dict()
    value["controller_id"] = "<identity-independent>"
    return canonical_sha256(value)


def _escape_pointer(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _json_diff(before: Any, after: Any, *, path: str = "") -> list[dict[str, Any]]:
    if isinstance(before, dict) and isinstance(after, dict):
        changes: list[dict[str, Any]] = []
        keys = sorted(set(before) | set(after))
        for key in keys:
            child_path = f"{path}/{_escape_pointer(key)}"
            if key not in before:
                changes.append({"op": "add", "path": child_path, "value": after[key]})
            elif key not in after:
                changes.append({"op": "remove", "path": child_path, "old": before[key]})
            else:
                changes.extend(_json_diff(before[key], after[key], path=child_path))
        return changes
    if before == after:
        return []
    return [{"op": "replace", "path": path or "/", "old": before, "value": after}]


def _behavior_dict(controller: Mapping[str, Any]) -> dict[str, Any]:
    copied = json.loads(json.dumps(controller, allow_nan=False))
    copied["controller_id"] = "<identity-independent>"
    return copied


def _candidate_artifacts(
    experiment_dir: Path, candidate: Mapping[str, Any]
) -> tuple[ControllerSpec, dict[str, Any], Path, Path]:
    candidate_id = candidate["candidate_id"]
    directory = experiment_dir / "candidates" / candidate_id
    controller_path = directory / "controller.json"
    manifest_path = directory / "manifest.json"
    if directory.is_symlink() or controller_path.is_symlink() or manifest_path.is_symlink():
        raise CodexFSMWorkflowError(
            f"registered candidate artifacts must not be symlinks: {directory}"
        )
    spec = load_controller(controller_path, allowed_features=STATE_FEATURES)
    if spec.sha256 != candidate.get("controller_sha256"):
        raise CodexFSMWorkflowError(
            f"registered controller artifact was changed: {controller_path}"
        )
    if controller_path.read_bytes() != spec.canonical_json.encode("utf-8"):
        raise CodexFSMWorkflowError(
            f"registered controller is not byte-canonical: {controller_path}"
        )
    manifest = _read_json_object(manifest_path, label="candidate manifest")
    if canonical_sha256(manifest) != candidate.get("manifest_sha256"):
        raise CodexFSMWorkflowError(
            f"registered manifest artifact was changed: {manifest_path}"
        )
    if (
        manifest.get("candidate_id") != candidate_id
        or manifest.get("controller_sha256") != spec.sha256
    ):
        raise CodexFSMWorkflowError(
            f"registered manifest identity mismatch: {manifest_path}"
        )
    return spec, manifest, controller_path, manifest_path


def _next_candidate_id(experiment_dir: Path, candidates: Mapping[str, Any]) -> str:
    numbers = [int(match.group(1)) for value in candidates for match in [_CANDIDATE_RE.fullmatch(value)] if match]
    candidates_dir = experiment_dir / "candidates"
    if candidates_dir.is_dir():
        for path in candidates_dir.iterdir():
            match = _CANDIDATE_RE.fullmatch(path.name)
            if path.is_dir() and match:
                numbers.append(int(match.group(1)))
    next_number = max(numbers, default=0) + 1
    if next_number > 9_999:
        raise CodexFSMWorkflowError("candidate id space exhausted")
    return f"codex-fsm-{next_number:04d}"


def _run_argv(
    controller_path: Path,
    manifest_path: Path,
    protocol: Mapping[str, Any],
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    root: Path | None = None,
) -> list[str]:
    evaluation = protocol["evaluation"]
    return [
        ".venv/bin/python",
        "main.py",
        "fsm",
        "--controller",
        _display_path(controller_path, root=root),
        "--experiment-manifest",
        _display_path(manifest_path, root=root),
        "--episodes",
        str(evaluation["required_episodes_per_candidate"]),
        "--max-episode-secs",
        str(evaluation["max_episode_secs"]),
        "--runs-dir",
        _display_path(runs_dir, root=root),
        "--no-frames",
    ]


def _ingest_argv(
    run_dir: Path,
    *,
    experiment_dir: Path,
    runs_dir: Path,
    incumbent_run_dir: Path | None = None,
    root: Path | None = None,
) -> list[str]:
    argv = [
        ".venv/bin/python",
        "main.py",
        "ingest-codex-fsm-run",
        "--run-dir",
        _display_path(run_dir, root=root),
        "--experiment-dir",
        _display_path(experiment_dir, root=root),
        "--runs-dir",
        _display_path(runs_dir, root=root),
    ]
    if incumbent_run_dir is not None:
        argv.extend([
            "--incumbent-run-dir",
            _display_path(incumbent_run_dir, root=root),
        ])
    return argv


def register_candidate(
    draft_path: Path,
    *,
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    hypothesis: str,
    predicted_metric: str,
    predicted_direction: str,
    mechanism: str,
    parent_candidate_id: str | None = None,
    evidence_evaluation_id: str | None = None,
    proposer_model: str | None = None,
    proposer_reasoning_effort: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Validate and immutably register exactly one Codex-authored candidate."""

    protocol = load_codex_protocol(experiment_dir)
    ledger = ExperimentLedger(experiment_dir / "ledger.jsonl")
    records = ledger.read()
    history = _validate_history(protocol, records)
    if history["unselected_evaluation_id"] is not None:
        raise CodexFSMWorkflowError(
            "cannot register while an evaluation is missing its selection record"
        )
    if history["pending_candidate_id"] is not None:
        raise CodexFSMWorkflowError(
            f"candidate {history['pending_candidate_id']} still needs a completed evaluation"
        )

    hypothesis = _require_text(hypothesis, label="hypothesis", minimum=20)
    mechanism = _require_text(mechanism, label="mechanism", minimum=20)
    if predicted_metric not in METRICS:
        raise CodexFSMWorkflowError(
            f"predicted_metric must be one of {list(METRICS)!r}"
        )
    candidates = history["candidates"]
    expected_parent = history["development_incumbent_candidate_id"]
    allowed_directions = {"unknown"} if expected_parent is None else {"increase", "decrease"}
    if predicted_direction not in allowed_directions:
        raise CodexFSMWorkflowError(
            f"predicted_direction must be one of {sorted(allowed_directions)!r} "
            "for this proposal kind"
        )

    if expected_parent is None:
        if parent_candidate_id is not None or evidence_evaluation_id is not None:
            raise CodexFSMWorkflowError(
                "the first candidate must not name a parent or evaluation evidence"
            )
    else:
        if parent_candidate_id != expected_parent:
            raise CodexFSMWorkflowError(
                f"--parent-candidate-id must name selected incumbent {expected_parent!r}"
            )
        selections = history["selections"]
        latest_evaluation = selections[-1]["evaluation_id"] if selections else None
        if evidence_evaluation_id != latest_evaluation:
            raise CodexFSMWorkflowError(
                f"--evidence-evaluation-id must name latest selection evidence {latest_evaluation!r}"
            )

    candidate_id = _next_candidate_id(experiment_dir, candidates)
    raw_draft = _read_json_object(draft_path, label="draft controller")
    raw_draft["controller_id"] = candidate_id
    candidate_spec = load_controller(raw_draft, allowed_features=STATE_FEATURES)
    behavior_sha256 = _behavior_sha256(candidate_spec)
    if expected_parent is None:
        bootstrap_spec = load_controller(
            _repo_root() / protocol["bootstrap"]["controller_path"],
            allowed_features=STATE_FEATURES,
        )
        if behavior_sha256 != _behavior_sha256(bootstrap_spec):
            raise CodexFSMWorkflowError(
                "first draft must clone the protocol-pinned bootstrap controller"
            )
    for prior in candidates.values():
        if prior.get("behavior_sha256") == behavior_sha256:
            raise CodexFSMWorkflowError(
                f"draft duplicates tried behavior from {prior['candidate_id']}"
            )

    parent_payload = candidates.get(parent_candidate_id) if parent_candidate_id else None
    parent_controller: dict[str, Any] | None = None
    mutation: list[dict[str, Any]] | None = None
    if parent_payload is not None:
        parent_spec, _parent_manifest, _parent_path, _ = _candidate_artifacts(
            experiment_dir, parent_payload
        )
        parent_controller = parent_spec.to_dict()
        mutation = _json_diff(
            _behavior_dict(parent_controller),
            _behavior_dict(candidate_spec.to_dict()),
        )
        if not mutation:
            raise CodexFSMWorkflowError("child candidate must change parent behavior")
        mutation_hash = canonical_sha256(mutation)
        for prior in candidates.values():
            if (
                prior.get("parent_candidate_id") == parent_candidate_id
                and prior.get("mutation_sha256") == mutation_hash
            ):
                raise CodexFSMWorkflowError(
                    f"the same mutation from {parent_candidate_id!r} was already tried"
                )
    else:
        mutation_hash = None

    created_at = (now or datetime.now(UTC)).astimezone(UTC).isoformat()
    source = collect_source_provenance(_repo_root())
    protocol_sha256 = canonical_sha256(protocol)
    proposer_runtime = {
        "product": "codex",
        "model": (
            _require_text(proposer_model, label="proposer_model")
            if proposer_model is not None
            else "not_exposed_to_repository"
        ),
        "reasoning_effort": (
            _require_text(
                proposer_reasoning_effort,
                label="proposer_reasoning_effort",
            )
            if proposer_reasoning_effort is not None
            else "not_exposed_to_repository"
        ),
    }
    candidate_dir = experiment_dir / "candidates" / candidate_id
    try:
        candidate_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise CodexFSMWorkflowError(
            f"candidate reservation already exists: {candidate_dir}"
        ) from exc
    controller_path = candidate_dir / "controller.json"
    manifest_path = candidate_dir / "manifest.json"
    _write_new(controller_path, candidate_spec.canonical_json.encode("utf-8"))
    root = _repo_root()
    manifest: dict[str, Any] = {
        "workflow_version": WORKFLOW_VERSION,
        "experiment_id": protocol["experiment_id"],
        "protocol_sha256": protocol_sha256,
        "candidate_id": candidate_id,
        "created_at_utc": created_at,
        "controller_id": candidate_spec.controller_id,
        "controller_sha256": candidate_spec.sha256,
        "behavior_sha256": behavior_sha256,
        "controller_path": _display_path(controller_path, root=root),
        "parent_candidate_id": parent_candidate_id,
        "parent_controller_sha256": (
            parent_payload.get("controller_sha256") if parent_payload else None
        ),
        "parent_controller": parent_controller,
        "mutation": mutation,
        "mutation_sha256": mutation_hash,
        "evidence_evaluation_ids": (
            [evidence_evaluation_id] if evidence_evaluation_id else []
        ),
        "hypothesis": hypothesis,
        "predicted_effect": {
            "metric": predicted_metric,
            "direction": predicted_direction,
            "mechanism": mechanism,
        },
        "proposer_type": "codex_agent",
        "proposer_runtime": proposer_runtime,
        "prior_condition": "prior_assisted",
        "attribution_eligible": False,
        "validation": {
            "status": "passed_offline_schema",
            "states": candidate_spec.complexity[0],
            "transitions": candidate_spec.complexity[1],
            "condition_nodes": candidate_spec.complexity[2],
            "canonical_bytes": candidate_spec.complexity[3],
            "reachable_states": sorted(candidate_spec.states),
            "key_masks": sorted(
                {"".join(state.keys) for state in candidate_spec.states.values()}
            ),
            "referenced_features": sorted(candidate_spec.referenced_features),
        },
        "source": source,
        "live_evaluation": {
            "status": "awaiting_run",
            "required_episodes": protocol["evaluation"][
                "required_episodes_per_candidate"
            ],
        },
    }
    _write_new(manifest_path, manifest)
    manifest_sha256 = canonical_sha256(manifest)
    payload = {
        "record_type": "candidate",
        "record_id": candidate_id,
        "experiment_id": protocol["experiment_id"],
        "protocol_sha256": protocol_sha256,
        "candidate_id": candidate_id,
        "created_at_utc": created_at,
        "prior_condition": "prior_assisted",
        "attribution_eligible": False,
        "proposer_type": "codex_agent",
        "proposer_runtime": proposer_runtime,
        "controller_id": candidate_spec.controller_id,
        "controller_sha256": candidate_spec.sha256,
        "behavior_sha256": behavior_sha256,
        "controller": candidate_spec.to_dict(),
        "artifact_path": _display_path(candidate_dir, root=root),
        "manifest_sha256": manifest_sha256,
        "parent_candidate_id": parent_candidate_id,
        "parent_controller_sha256": (
            parent_payload.get("controller_sha256") if parent_payload else None
        ),
        "parent_controller": parent_controller,
        "mutation": mutation,
        "mutation_sha256": mutation_hash,
        "evidence_evaluation_ids": (
            [evidence_evaluation_id] if evidence_evaluation_id else []
        ),
        "hypothesis": hypothesis,
        "predicted_effect": manifest["predicted_effect"],
        "validation": manifest["validation"],
        "source_runtime_bundle_sha256": source["runtime_bundle_sha256"],
        "source_fsm_execution_bundle_sha256": source.get(
            "fsm_execution_bundle_sha256"
        ),
        "source_game_bundle_sha256": source["game_bundle_sha256"],
    }
    # Compare-and-swap is checked under the ledger lock.  If another author
    # won the race, the orphaned immutable folder remains visible for audit.
    expected_head = records[-1]["record_sha256"] if records else None
    record = ledger.append(payload, expected_head_sha256=expected_head)
    argv = _run_argv(
        controller_path,
        manifest_path,
        protocol,
        runs_dir=runs_dir,
        root=root,
    )
    return {
        "workflow_version": WORKFLOW_VERSION,
        "registered": True,
        "candidate_id": candidate_id,
        "controller_sha256": candidate_spec.sha256,
        "behavior_sha256": behavior_sha256,
        "controller_path": _display_path(controller_path, root=root),
        "manifest_path": _display_path(manifest_path, root=root),
        "ledger_sequence": record["sequence"],
        "run_argv": argv,
        "run_command": shlex.join(argv),
        "api_called": False,
        "live_run": False,
    }


def _finite_metric(summary: Mapping[str, Any], name: str) -> float:
    value = summary.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CodexFSMWorkflowError(f"episode metric {name!r} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise CodexFSMWorkflowError(f"episode metric {name!r} must be finite")
    return number


def _stream_events(
    path: Path,
    *,
    controller_spec: ControllerSpec,
    expected_ticks: int,
) -> dict[str, Any]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise CodexFSMWorkflowError(f"cannot stat events file {path}: {exc}") from exc
    if size > MAX_EVENT_BYTES:
        raise CodexFSMWorkflowError(f"events file exceeds {MAX_EVENT_BYTES} bytes: {path}")
    states: Counter[str] = Counter()
    transitions: Counter[str] = Counter()
    observations: list[dict[str, float]] = []
    schedule_lateness_values: list[float] = []
    action_interval_errors: list[float] = []
    controller = FSMController(controller_spec)
    count = 0
    previous_action_applied_t_ms: float | None = None
    last_controller_state: str | None = None
    last_keys: str | None = None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for raw_line in stream:
                digest.update(raw_line)
                if count >= MAX_EVENT_RECORDS:
                    raise CodexFSMWorkflowError(
                        f"events file exceeds {MAX_EVENT_RECORDS} records: {path}"
                    )
                if not raw_line.endswith(b"\n"):
                    raise CodexFSMWorkflowError(f"truncated events JSONL: {path}")
                try:
                    event = json.loads(
                        raw_line.decode("utf-8"),
                        object_pairs_hook=_unique_object,
                        parse_constant=_reject_constant,
                        parse_float=_strict_float,
                    )
                except Exception as exc:
                    raise CodexFSMWorkflowError(
                        f"invalid events JSONL record {count + 1} in {path}: {exc}"
                    ) from exc
                if not isinstance(event, dict):
                    raise CodexFSMWorkflowError(
                        f"events JSONL record {count + 1} is not an object: {path}"
                    )
                if event.get("slot") != count:
                    raise CodexFSMWorkflowError(
                        f"events slots are not contiguous at record {count + 1}: {path}"
                    )
                if event.get("source") != "fsm":
                    raise CodexFSMWorkflowError(f"non-FSM event in {path}")
                if event.get("controller_sha256") != controller_spec.sha256:
                    raise CodexFSMWorkflowError(f"event controller hash mismatch in {path}")
                if event.get("controller_id") != controller_spec.controller_id:
                    raise CodexFSMWorkflowError(f"event controller id mismatch in {path}")
                if event.get("observation_phase") != "pre_action":
                    raise CodexFSMWorkflowError(f"event observation phase mismatch in {path}")
                features = event.get("features")
                if not isinstance(features, dict):
                    raise CodexFSMWorkflowError(f"event lacks feature mapping in {path}")
                torso_x = event.get("torso_x")
                torso_y = event.get("torso_y")
                score_time = event.get("score_time")
                scalar_values = {
                    "torso_x": torso_x,
                    "torso_y": torso_y,
                    "score_time": score_time,
                }
                for scalar_name, scalar_value in scalar_values.items():
                    if (
                        isinstance(scalar_value, bool)
                        or not isinstance(scalar_value, (int, float))
                        or not math.isfinite(float(scalar_value))
                    ):
                        raise CodexFSMWorkflowError(
                            f"event has invalid {scalar_name} at slot {count}: {path}"
                        )
                for feature_name, scalar_name in (
                    ("torso.x", "torso_x"),
                    ("torso.y", "torso_y"),
                ):
                    feature_value = features.get(feature_name)
                    scalar_value = scalar_values[scalar_name]
                    if (
                        isinstance(feature_value, bool)
                        or not isinstance(feature_value, (int, float))
                        or not math.isfinite(float(feature_value))
                        or not math.isclose(
                            float(feature_value),
                            float(scalar_value),
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        )
                    ):
                        raise CodexFSMWorkflowError(
                            f"event {scalar_name} is not bound to "
                            f"features[{feature_name!r}] at slot {count}: {path}"
                        )
                try:
                    decision = controller.step(features)
                except (TypeError, ValueError) as exc:
                    raise CodexFSMWorkflowError(
                        f"event features cannot be replayed at slot {count}: {path}: {exc}"
                    ) from exc
                expected_transition = (
                    decision.transition.to_dict() if decision.transition else None
                )
                expected_keys = "".join(decision.keys)
                replay_fields = {
                    "action_index": decision.action_index,
                    "requested_keys": expected_keys,
                    "keys": expected_keys,
                    "controller_state": decision.state_name,
                    "controller_state_tick": decision.state_tick,
                    "controller_total_tick": decision.total_tick,
                    "controller_cycle_count": decision.cycle_count,
                    "controller_transition": expected_transition,
                }
                for field, expected in replay_fields.items():
                    if event.get(field) != expected:
                        raise CodexFSMWorkflowError(
                            f"event replay mismatch for {field} at slot {count}: {path}"
                        )
                state = event.get("controller_state")
                if not isinstance(state, str) or not state:
                    raise CodexFSMWorkflowError(f"event has invalid controller_state in {path}")
                states[state] += 1
                last_controller_state = state
                last_keys = event.get("keys")
                transition = event.get("controller_transition")
                if transition is not None:
                    if not isinstance(transition, dict):
                        raise CodexFSMWorkflowError(f"invalid controller transition in {path}")
                    label = (
                        f"{transition.get('kind')}:"
                        f"{transition.get('from_state')}->"
                        f"{transition.get('to_state')}"
                    )
                    transitions[label] += 1
                if observations and float(score_time) < observations[-1]["score_time"]:
                    raise CodexFSMWorkflowError(
                        f"event score_time moved backwards at slot {count}: {path}"
                    )
                observations.append({
                    "torso_x": float(torso_x),
                    "torso_y": float(torso_y),
                    "score_time": float(score_time),
                })
                scheduled_start = count * controller_spec.tick_ms
                scheduled_end = (count + 1) * controller_spec.tick_ms
                if (
                    event.get("scheduled_action_start_ms") != scheduled_start
                    or event.get("scheduled_action_end_ms") != scheduled_end
                ):
                    raise CodexFSMWorkflowError(
                        f"event scheduled action window mismatch at slot {count}: {path}"
                    )
                action_applied = event.get("action_applied_t_ms")
                event_t_ms = event.get("t_ms")
                if (
                    isinstance(action_applied, bool)
                    or not isinstance(action_applied, (int, float))
                    or not math.isfinite(float(action_applied))
                    or float(action_applied) < 0.0
                    or isinstance(event_t_ms, bool)
                    or not isinstance(event_t_ms, (int, float))
                    or not math.isfinite(float(event_t_ms))
                    or not math.isclose(
                        float(event_t_ms),
                        float(action_applied),
                        rel_tol=0.0,
                        abs_tol=1e-6,
                    )
                ):
                    raise CodexFSMWorkflowError(
                        f"event has invalid action application time at slot {count}: {path}"
                    )
                action_applied_ms = float(action_applied)
                schedule_lateness = event.get("schedule_lateness_ms")
                if (
                    isinstance(schedule_lateness, bool)
                    or not isinstance(schedule_lateness, (int, float))
                    or not math.isfinite(float(schedule_lateness))
                    or schedule_lateness < 0
                ):
                    raise CodexFSMWorkflowError(
                        f"event has invalid schedule_lateness_ms at slot {count}: {path}"
                    )
                expected_lateness = round(
                    max(0.0, action_applied_ms - scheduled_start), 6
                )
                if not math.isclose(
                    float(schedule_lateness),
                    expected_lateness,
                    rel_tol=0.0,
                    abs_tol=1e-6,
                ):
                    raise CodexFSMWorkflowError(
                        f"event action application lateness mismatch at slot {count}: {path}"
                    )
                schedule_lateness_values.append(float(schedule_lateness))
                action_interval = event.get("action_interval_ms")
                if previous_action_applied_t_ms is None:
                    if action_interval is not None:
                        raise CodexFSMWorkflowError(
                            f"first event action_interval_ms must be null: {path}"
                        )
                else:
                    expected_interval = round(
                        action_applied_ms - previous_action_applied_t_ms, 6
                    )
                    if (
                        expected_interval < 0.0
                        or isinstance(action_interval, bool)
                        or not isinstance(action_interval, (int, float))
                        or not math.isfinite(float(action_interval))
                        or not math.isclose(
                            float(action_interval),
                            expected_interval,
                            rel_tol=0.0,
                            abs_tol=1e-6,
                        )
                    ):
                        raise CodexFSMWorkflowError(
                            f"event inter-action timing mismatch at slot {count}: {path}"
                        )
                    action_interval_errors.append(
                        abs(float(action_interval) - controller_spec.tick_ms)
                    )
                previous_action_applied_t_ms = action_applied_ms
                count += 1
    except OSError as exc:
        raise CodexFSMWorkflowError(f"cannot read events file {path}: {exc}") from exc
    if count != expected_ticks:
        raise CodexFSMWorkflowError(
            f"events count {count} does not match summary ticks {expected_ticks}: {path}"
        )
    return {
        "sha256": digest.hexdigest(),
        "bytes": size,
        "records": count,
        "state_ticks": dict(sorted(states.items())),
        "transition_edges": dict(sorted(transitions.items())),
        "observations": observations,
        "schedule_lateness_values": schedule_lateness_values,
        "action_interval_errors": action_interval_errors,
        "last_action_applied_t_ms": previous_action_applied_t_ms,
        "last_controller_state": last_controller_state,
        "last_keys": last_keys,
    }


def _verify_source_snapshot(run_dir: Path, controller_manifest: Mapping[str, Any]) -> None:
    source = controller_manifest.get("source")
    if not isinstance(source, dict):
        raise CodexFSMWorkflowError("run controller manifest lacks source metadata")
    runtime_files = source.get("runtime_files")
    execution_files = source.get("fsm_execution_files")
    if not isinstance(runtime_files, dict) or not runtime_files:
        raise CodexFSMWorkflowError("run source metadata lacks runtime_files")
    if not isinstance(execution_files, dict) or not execution_files:
        raise CodexFSMWorkflowError("run source metadata lacks fsm_execution_files")
    if canonical_sha256(runtime_files) != source.get("runtime_bundle_sha256"):
        raise CodexFSMWorkflowError("run runtime bundle hash is internally inconsistent")
    if canonical_sha256(execution_files) != source.get("fsm_execution_bundle_sha256"):
        raise CodexFSMWorkflowError("run FSM execution bundle hash is internally inconsistent")
    for relative, expected_hash in execution_files.items():
        if runtime_files.get(relative) != expected_hash:
            raise CodexFSMWorkflowError(
                f"FSM execution source {relative!r} is not bound into runtime_files"
            )
    snapshot_name = controller_manifest.get("source_snapshot_path")
    if snapshot_name != "source_snapshot":
        raise CodexFSMWorkflowError("run source_snapshot_path must be 'source_snapshot'")
    snapshot_root = run_dir / snapshot_name
    if snapshot_root.is_symlink() or not snapshot_root.is_dir():
        raise CodexFSMWorkflowError("run source_snapshot must be a real directory")
    resolved_snapshot_root = snapshot_root.resolve()
    for relative, expected_hash in sorted(runtime_files.items()):
        _require_sha256(expected_hash, label=f"runtime source hash for {relative!r}")
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise CodexFSMWorkflowError(f"unsafe runtime source path {relative!r}")
        snapshot_path = snapshot_root / relative_path
        try:
            snapshot_path.resolve().relative_to(resolved_snapshot_root)
        except ValueError as exc:
            raise CodexFSMWorkflowError(
                f"runtime source path escapes source_snapshot: {relative!r}"
            ) from exc
        raw = _read_bytes(
            snapshot_path,
            label=f"snapshotted runtime source {relative!r}",
            limit=MAX_SOURCE_FILE_BYTES,
        )
        if sha256_bytes(raw) != expected_hash:
            raise CodexFSMWorkflowError(
                f"snapshotted runtime source hash mismatch for {relative!r}"
            )


def _inspect_completed_run(
    run_dir: Path,
    *,
    protocol: Mapping[str, Any],
    candidate: Mapping[str, Any],
    experiment_dir: Path,
    runs_dir: Path,
) -> dict[str, Any]:
    requested_run_dir = run_dir
    if requested_run_dir.is_symlink():
        raise CodexFSMWorkflowError(
            f"run path must not be a symlink: {requested_run_dir}"
        )
    run_dir = requested_run_dir.resolve()
    runs_root = runs_dir.resolve()
    try:
        run_dir.relative_to(runs_root)
    except ValueError as exc:
        raise CodexFSMWorkflowError(
            f"run directory must be inside {runs_root}: {run_dir}"
        ) from exc
    if not run_dir.is_dir():
        raise CodexFSMWorkflowError(f"run path must be a real directory: {run_dir}")

    run_summary_path = run_dir / "fsm_run_summary.json"
    run_summary = _read_json_object(run_summary_path, label="FSM run summary")
    required_episodes = protocol["evaluation"]["required_episodes_per_candidate"]
    if run_summary.get("run_summary_version") != 1:
        raise CodexFSMWorkflowError("FSM run summary version must be 1")
    if run_summary.get("status") != "complete":
        raise CodexFSMWorkflowError(
            f"FSM run is not complete (status={run_summary.get('status')!r})"
        )
    if (
        run_summary.get("requested_episodes") != required_episodes
        or run_summary.get("completed_episodes") != required_episodes
    ):
        raise CodexFSMWorkflowError(
            f"FSM run must complete exactly {required_episodes} requested episodes"
        )
    controller_hash = candidate["controller_sha256"]
    if run_summary.get("controller_sha256") != controller_hash:
        raise CodexFSMWorkflowError("FSM run summary controller hash mismatch")

    candidate_spec, candidate_manifest, _controller_path, _manifest_path = (
        _candidate_artifacts(experiment_dir, candidate)
    )
    frozen_controller_path = run_dir / "controller.json"
    frozen_spec = load_controller(frozen_controller_path, allowed_features=STATE_FEATURES)
    if frozen_spec.sha256 != controller_hash:
        raise CodexFSMWorkflowError("frozen run controller does not match candidate")
    if frozen_controller_path.read_bytes() != candidate_spec.canonical_json.encode("utf-8"):
        raise CodexFSMWorkflowError("frozen run controller bytes are not the registered artifact")

    controller_manifest = _read_json_object(
        run_dir / "controller_manifest.json", label="run controller manifest"
    )
    controller_manifest_path = run_dir / "controller_manifest.json"
    if run_summary.get("controller_manifest_sha256") != sha256_bytes(
        _read_bytes(
            controller_manifest_path,
            label="run controller manifest",
            limit=MAX_JSON_BYTES,
        )
    ):
        raise CodexFSMWorkflowError("FSM run summary controller manifest hash mismatch")
    if (
        controller_manifest.get("controller_sha256") != controller_hash
        or controller_manifest.get("controller_id") != candidate_spec.controller_id
        or controller_manifest.get("schema_version") != candidate_spec.schema_version
        or controller_manifest.get("tick_ms") != candidate_spec.tick_ms
    ):
        raise CodexFSMWorkflowError("run controller manifest hash mismatch")
    _verify_source_snapshot(run_dir, controller_manifest)
    frozen_experiment_manifest = _read_json_object(
        run_dir / "experiment_manifest.json", label="frozen candidate manifest"
    )
    expected_manifest_hash = candidate["manifest_sha256"]
    if canonical_sha256(frozen_experiment_manifest) != expected_manifest_hash:
        raise CodexFSMWorkflowError("run used a different candidate manifest")
    if frozen_experiment_manifest != candidate_manifest:
        raise CodexFSMWorkflowError("run candidate manifest content mismatch")
    if run_summary.get("experiment_manifest_sha256") != expected_manifest_hash:
        raise CodexFSMWorkflowError("FSM run summary experiment manifest hash mismatch")
    frozen_manifest_declaration = controller_manifest.get("experiment_manifest")
    if not isinstance(frozen_manifest_declaration, dict) or (
        frozen_manifest_declaration.get("present") is not True
        or frozen_manifest_declaration.get("sha256") != expected_manifest_hash
        or frozen_manifest_declaration.get("path") != "experiment_manifest.json"
    ):
        raise CodexFSMWorkflowError(
            "run controller manifest does not bind the frozen candidate manifest"
        )

    source = controller_manifest.get("source")
    execution_protocol = controller_manifest.get("execution_protocol")
    if not isinstance(source, dict) or not isinstance(execution_protocol, dict):
        raise CodexFSMWorkflowError("run controller manifest lacks source/protocol metadata")
    expected_execution = protocol["evaluation"]
    overrun_tolerance_ms = float(
        protocol["execution"]["tick_overrun_tolerance_ms"]
    )
    browser = execution_protocol.get("browser")
    if (
        execution_protocol.get("tick_ms") != candidate_spec.tick_ms
        or execution_protocol.get("max_episode_secs")
        != expected_execution["max_episode_secs"]
        or execution_protocol.get("frames") != "disabled"
        or execution_protocol.get("browser_mode") != "visible"
        or execution_protocol.get("tick_overrun_tolerance_ms")
        != overrun_tolerance_ms
        or not isinstance(browser, dict)
        or not isinstance(browser.get("browser_name"), str)
        or not browser.get("browser_name")
        or not isinstance(browser.get("browser_version"), str)
        or not browser.get("browser_version")
    ):
        raise CodexFSMWorkflowError(
            "run execution protocol does not match the authoring evaluation budget"
        )
    execution_hash = _require_sha256(
        source.get("fsm_execution_bundle_sha256"),
        label="FSM execution bundle hash",
    )
    current_execution = collect_fsm_execution_provenance(_REPOSITORY_ROOT)
    current_execution_hash = _require_sha256(
        current_execution.get("fsm_execution_bundle_sha256"),
        label="current FSM execution bundle hash",
    )
    if current_execution_hash != execution_hash:
        raise CodexFSMWorkflowError(
            "stale FSM interpreter: this run's frozen execution bundle does "
            "not match the current FSM execution bundle; rerun the candidate "
            "with the current interpreter before ingestion"
        )
    game_hash = _require_sha256(source.get("game_bundle_sha256"), label="game bundle hash")
    python_runtime = source.get("python")
    packages = source.get("packages")
    if not isinstance(python_runtime, dict) or not isinstance(packages, dict):
        raise CodexFSMWorkflowError("run source metadata lacks Python/package versions")
    cohort = {
        "fsm_execution_bundle_sha256": execution_hash,
        "game_bundle_sha256": game_hash,
        "execution_protocol": execution_protocol,
        "python": python_runtime,
        "packages": {
            name: packages.get(name) for name in ("Pillow", "selenium")
        },
    }
    cohort_sha256 = canonical_sha256(cohort)

    episode_entries = run_summary.get("episodes")
    if not isinstance(episode_entries, list) or len(episode_entries) != required_episodes:
        raise CodexFSMWorkflowError("FSM run summary has the wrong episode index")
    metrics: dict[str, list[float]] = {name: [] for name in METRICS}
    episodes: list[dict[str, Any]] = []
    aggregate_states: Counter[str] = Counter()
    aggregate_edges: Counter[str] = Counter()
    for index, entry in enumerate(episode_entries, start=1):
        if not isinstance(entry, dict) or entry.get("episode") != index:
            raise CodexFSMWorkflowError("FSM run summary episode order is invalid")
        expected_summary_path = f"episodes/{index:04d}/summary.json"
        expected_events_path = f"episodes/{index:04d}/events.jsonl"
        if entry.get("summary_path") != expected_summary_path:
            raise CodexFSMWorkflowError("FSM run summary contains an unexpected summary path")
        if entry.get("events_path") != expected_events_path:
            raise CodexFSMWorkflowError("FSM run summary contains an unexpected events path")
        summary_path = run_dir / expected_summary_path
        events_path = run_dir / expected_events_path
        episode_dir = summary_path.parent
        if episode_dir.is_symlink() or not episode_dir.is_dir():
            raise CodexFSMWorkflowError(
                f"episode {index} directory must not be a symlink"
            )
        summary_raw = _read_bytes(
            summary_path, label=f"episode {index} summary", limit=MAX_JSON_BYTES
        )
        if sha256_bytes(summary_raw) != entry.get("summary_sha256"):
            raise CodexFSMWorkflowError(f"episode {index} summary hash mismatch")
        summary = _read_json_object(summary_path, label=f"episode {index} summary")
        if summary.get("episode") != index:
            raise CodexFSMWorkflowError(f"episode {index} summary identity mismatch")
        if summary.get("controller_sha256") != controller_hash:
            raise CodexFSMWorkflowError(f"episode {index} controller hash mismatch")
        ticks = summary.get("ticks")
        if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks < 1:
            raise CodexFSMWorkflowError(f"episode {index} has no controller ticks")
        if summary.get("controller_tick_fraction") != 1.0:
            raise CodexFSMWorkflowError(f"episode {index} lacks full controller coverage")
        event_summary = _stream_events(
            events_path,
            controller_spec=candidate_spec,
            expected_ticks=ticks,
        )
        if event_summary["sha256"] != entry.get("events_sha256"):
            raise CodexFSMWorkflowError(f"episode {index} events hash mismatch")
        tick_overruns = summary.get("tick_overruns")
        overrun_tolerance = summary.get("tick_overrun_tolerance_ms")
        expected_overruns = sum(
            value > overrun_tolerance_ms
            for value in event_summary["schedule_lateness_values"]
        )
        if (
            isinstance(tick_overruns, bool)
            or not isinstance(tick_overruns, int)
            or tick_overruns < 0
            or overrun_tolerance != overrun_tolerance_ms
            or tick_overruns != expected_overruns
            or tick_overruns / ticks
            > protocol["evaluation"]["maximum_tick_overrun_fraction"]
        ):
            raise CodexFSMWorkflowError(
                f"episode {index} exceeds the tick-overrun quality gate"
            )
        sorted_lateness = sorted(event_summary["schedule_lateness_values"])
        expected_p95_lateness = sorted_lateness[
            max(0, math.ceil(0.95 * len(sorted_lateness)) - 1)
        ]
        if (
            not math.isclose(
                _finite_metric(summary, "max_schedule_lateness_ms"),
                max(sorted_lateness),
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            or not math.isclose(
                _finite_metric(summary, "p95_schedule_lateness_ms"),
                expected_p95_lateness,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            or expected_p95_lateness
            > protocol["evaluation"]["maximum_p95_schedule_lateness_ms"]
        ):
            raise CodexFSMWorkflowError(
                f"episode {index} exceeds the schedule-lateness quality gate"
            )
        if summary.get("controller_state_ticks") != event_summary["state_ticks"]:
            raise CodexFSMWorkflowError(f"episode {index} state coverage mismatch")
        if summary.get("controller_transition_edges") != event_summary["transition_edges"]:
            raise CodexFSMWorkflowError(f"episode {index} transition coverage mismatch")
        for state, count in event_summary["state_ticks"].items():
            aggregate_states[state] += count
        for edge, count in event_summary["transition_edges"].items():
            aggregate_edges[edge] += count
        episode_metrics = {name: _finite_metric(summary, name) for name in METRICS}
        terminal = summary.get("terminal_observation")
        if not isinstance(terminal, dict):
            raise CodexFSMWorkflowError(
                f"episode {index} lacks a terminal observation"
            )
        terminal_x = terminal.get("torso_x")
        terminal_y = terminal.get("torso_y")
        terminal_time = terminal.get("score_time")
        if (
            isinstance(terminal_x, bool)
            or not isinstance(terminal_x, (int, float))
            or not math.isfinite(float(terminal_x))
            or isinstance(terminal_y, bool)
            or not isinstance(terminal_y, (int, float))
            or not math.isfinite(float(terminal_y))
            or isinstance(terminal_time, bool)
            or not isinstance(terminal_time, (int, float))
            or not math.isfinite(float(terminal_time))
        ):
            raise CodexFSMWorkflowError(
                f"episode {index} terminal observation has invalid position/time"
            )
        terminal_features = terminal.get("features")
        if not isinstance(terminal_features, dict):
            raise CodexFSMWorkflowError(
                f"episode {index} terminal observation lacks feature mapping"
            )
        for feature_name, scalar_name, scalar_value in (
            ("torso.x", "torso_x", terminal_x),
            ("torso.y", "torso_y", terminal_y),
        ):
            feature_value = terminal_features.get(feature_name)
            if (
                isinstance(feature_value, bool)
                or not isinstance(feature_value, (int, float))
                or not math.isfinite(float(feature_value))
                or not math.isclose(
                    float(feature_value),
                    float(scalar_value),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            ):
                raise CodexFSMWorkflowError(
                    f"episode {index} terminal {scalar_name} is not bound to "
                    f"features[{feature_name!r}]"
                )
        if (
            terminal.get("observation_phase") != "post_action_terminal"
            or terminal.get("done") is not True
            or terminal.get("result_of_slot") != ticks - 1
            or terminal.get("previous_controller_state")
            != event_summary["last_controller_state"]
            or terminal.get("previous_keys") != event_summary["last_keys"]
        ):
            raise CodexFSMWorkflowError(
                f"episode {index} terminal observation is not bound to the final action"
            )
        scheduled_terminal_ms = ticks * candidate_spec.tick_ms
        terminal_observation_t_ms = terminal.get("observation_t_ms")
        terminal_lateness_ms = terminal.get("schedule_lateness_ms")
        previous_action_hold_ms = terminal.get("previous_action_hold_ms")
        if (
            terminal.get("scheduled_observation_t_ms") != scheduled_terminal_ms
            or isinstance(terminal_observation_t_ms, bool)
            or not isinstance(terminal_observation_t_ms, (int, float))
            or not math.isfinite(float(terminal_observation_t_ms))
            or isinstance(terminal_lateness_ms, bool)
            or not isinstance(terminal_lateness_ms, (int, float))
            or not math.isfinite(float(terminal_lateness_ms))
            or float(terminal_lateness_ms) < 0.0
            or isinstance(previous_action_hold_ms, bool)
            or not isinstance(previous_action_hold_ms, (int, float))
            or not math.isfinite(float(previous_action_hold_ms))
            or float(previous_action_hold_ms) < 0.0
        ):
            raise CodexFSMWorkflowError(
                f"episode {index} terminal observation has invalid timing evidence"
            )
        expected_terminal_lateness = round(
            max(0.0, float(terminal_observation_t_ms) - scheduled_terminal_ms),
            6,
        )
        last_action_applied_t_ms = event_summary["last_action_applied_t_ms"]
        assert last_action_applied_t_ms is not None
        expected_hold_ms = round(
            float(terminal_observation_t_ms) - last_action_applied_t_ms, 6
        )
        if (
            expected_hold_ms < 0.0
            or not math.isclose(
                float(terminal_lateness_ms),
                expected_terminal_lateness,
                rel_tol=0.0,
                abs_tol=1e-6,
            )
            or not math.isclose(
                float(previous_action_hold_ms),
                expected_hold_ms,
                rel_tol=0.0,
                abs_tol=1e-6,
            )
        ):
            raise CodexFSMWorkflowError(
                f"episode {index} terminal timing evidence is internally inconsistent"
            )
        action_interval_errors = [
            *event_summary["action_interval_errors"],
            abs(float(previous_action_hold_ms) - candidate_spec.tick_ms),
        ]
        sorted_interval_errors = sorted(action_interval_errors)
        expected_p95_interval_error = sorted_interval_errors[
            max(0, math.ceil(0.95 * len(sorted_interval_errors)) - 1)
        ]
        if (
            not math.isclose(
                _finite_metric(summary, "max_action_interval_error_ms"),
                max(sorted_interval_errors),
                rel_tol=0.0,
                abs_tol=1e-6,
            )
            or not math.isclose(
                _finite_metric(summary, "p95_action_interval_error_ms"),
                expected_p95_interval_error,
                rel_tol=0.0,
                abs_tol=1e-6,
            )
            or expected_p95_interval_error
            > protocol["evaluation"]["maximum_p95_action_interval_error_ms"]
        ):
            raise CodexFSMWorkflowError(
                f"episode {index} exceeds the inter-action timing quality gate"
            )
        observations = [
            *event_summary["observations"],
            {
                "torso_x": float(terminal_x),
                "torso_y": float(terminal_y),
                "score_time": float(terminal_time),
            },
        ]
        if observations[-1]["score_time"] < observations[-2]["score_time"]:
            raise CodexFSMWorkflowError(
                f"episode {index} terminal score_time moved backwards"
            )
        origin = observations[0]["torso_x"]
        relative_positions = [item["torso_x"] - origin for item in observations]
        recomputed = {
            "net_distance_m": relative_positions[-1],
            "max_forward_distance_m": max(relative_positions),
            "upright_survival_s": observations[-1]["score_time"],
            "distance_auc_m_s": sum(
                (left_x + right_x)
                * 0.5
                * max(0.0, right["score_time"] - left["score_time"])
                for left_x, right_x, left, right in zip(
                    relative_positions,
                    relative_positions[1:],
                    observations,
                    observations[1:],
                )
            ),
        }
        tolerances = {
            "net_distance_m": 1e-6,
            "max_forward_distance_m": 1e-6,
            "upright_survival_s": 1e-6,
            "distance_auc_m_s": 1e-6,
        }
        for name, expected in recomputed.items():
            if not math.isclose(
                episode_metrics[name],
                expected,
                rel_tol=0.0,
                abs_tol=tolerances[name],
            ):
                raise CodexFSMWorkflowError(
                    f"episode {index} metric {name} does not match recorded trajectory"
                )
        for name, value in episode_metrics.items():
            metrics[name].append(value)
        episodes.append({
            "episode": index,
            "summary_path": _display_path(summary_path),
            "summary_sha256": entry["summary_sha256"],
            "events_path": _display_path(events_path),
            "events_sha256": entry["events_sha256"],
            "metrics": episode_metrics,
            "terminal_reason": summary.get("terminal_reason"),
            "terminal_controller_state": (
                summary.get("terminal_observation") or {}
            ).get("previous_controller_state"),
            "state_ticks": event_summary["state_ticks"],
            "transition_edges": event_summary["transition_edges"],
            "tick_overruns": summary.get("tick_overruns"),
        })

    medians = {name: float(median(values)) for name, values in metrics.items()}
    declared_aggregates = run_summary.get("aggregate_medians")
    if not isinstance(declared_aggregates, dict):
        raise CodexFSMWorkflowError("FSM run summary lacks aggregate_medians")
    for name, value in medians.items():
        declared = declared_aggregates.get(name)
        if (
            isinstance(declared, bool)
            or not isinstance(declared, (int, float))
            or not math.isfinite(float(declared))
            or not math.isclose(float(declared), value, rel_tol=0.0, abs_tol=1e-9)
        ):
            raise CodexFSMWorkflowError(f"FSM run aggregate mismatch for {name}")

    run_summary_sha256 = sha256_bytes(
        _read_bytes(run_summary_path, label="FSM run summary", limit=MAX_JSON_BYTES)
    )
    return {
        "run_dir": _display_path(run_dir),
        "run_summary_path": _display_path(run_summary_path),
        "run_summary_sha256": run_summary_sha256,
        "controller_sha256": controller_hash,
        "candidate_id": candidate["candidate_id"],
        "candidate_manifest_sha256": expected_manifest_hash,
        "cohort": cohort,
        "cohort_sha256": cohort_sha256,
        "episode_count": required_episodes,
        "episodes": episodes,
        "metric_values": metrics,
        "metric_medians": medians,
        "coverage": {
            "state_ticks": dict(sorted(aggregate_states.items())),
            "transition_edges": dict(sorted(aggregate_edges.items())),
        },
    }


def _score(evaluation: Mapping[str, Any]) -> tuple[float, ...]:
    return _metric_score(evaluation, label="evaluation")


def _development_comparison(
    candidate_score: tuple[float, ...],
    incumbent_score: tuple[float, ...],
    protocol: Mapping[str, Any],
) -> tuple[int, str | None]:
    deltas = protocol["evaluation"]["development_metric_minimum_deltas"]
    for index, name in enumerate(METRICS):
        difference = candidate_score[index] - incumbent_score[index]
        if difference > float(deltas[name]):
            return 1, name
        if difference < -float(deltas[name]):
            return -1, name
    return 0, None


def _selection_payload(
    *,
    protocol: Mapping[str, Any],
    history: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    created_at: str,
) -> dict[str, Any]:
    candidate_id = evaluation["candidate_id"]
    previous_id = history["development_incumbent_candidate_id"]
    decision: str
    reason: str
    next_id: str
    previous_score: tuple[float, ...] | None = None
    comparison_basis = evaluation.get("comparison_basis")
    baseline = history.get("development_incumbent_baseline")
    reference = evaluation.get("matched_incumbent_reference")
    matched_reference_hash: str | None = None
    if previous_id is None:
        if comparison_basis != "bootstrap_without_incumbent" or reference is not None:
            raise CodexFSMWorkflowError(
                "first evaluation must use the bootstrap comparison basis"
            )
        decision = "bootstrap_development_incumbent"
        reason = "first completely evaluated candidate"
        next_id = candidate_id
        selected_score = _score(evaluation)
        selected_evidence = {
            "kind": "candidate_evaluation",
            "candidate_id": candidate_id,
            "evaluation_id": evaluation["evaluation_id"],
            "run_summary_sha256": evaluation["run_summary_sha256"],
        }
    else:
        if not isinstance(baseline, dict) or baseline.get("candidate_id") != previous_id:
            raise CodexFSMWorkflowError(
                f"development incumbent {previous_id!r} lacks a current comparison baseline"
            )
        if baseline.get("cohort_sha256") == evaluation.get("cohort_sha256"):
            if comparison_basis != "current_incumbent_baseline" or reference is not None:
                raise CodexFSMWorkflowError(
                    "same-cohort evaluation has invalid comparison metadata"
                )
            previous_score = tuple(float(value) for value in baseline["score"])
            comparison_reason = "the current incumbent baseline"
        else:
            if comparison_basis != "matched_incumbent_rerun" or not isinstance(
                reference, dict
            ):
                raise CodexFSMWorkflowError(
                    "new-cohort evaluation requires a verified matched incumbent rerun"
                )
            if (
                reference.get("candidate_id") != previous_id
                or reference.get("cohort_sha256") != evaluation.get("cohort_sha256")
            ):
                raise CodexFSMWorkflowError(
                    "matched incumbent rerun identity/cohort does not match the evaluation"
                )
            previous_score = _metric_score(
                reference, label="matched incumbent reference"
            )
            matched_reference_hash = _require_sha256(
                reference.get("run_summary_sha256"),
                label="matched incumbent reference run summary hash",
            )
            comparison_reason = "a verified unchanged-incumbent rerun in the same cohort"

        comparison, decisive_metric = _development_comparison(
            _score(evaluation), previous_score, protocol
        )
        if comparison > 0:
            decision = "provisional_development_promote"
            reason = (
                "candidate materially improved the first decisive metric "
                f"{decisive_metric} against {comparison_reason}"
            )
            next_id = candidate_id
            selected_score = _score(evaluation)
            selected_evidence = {
                "kind": "candidate_evaluation",
                "candidate_id": candidate_id,
                "evaluation_id": evaluation["evaluation_id"],
                "run_summary_sha256": evaluation["run_summary_sha256"],
            }
        elif comparison < 0:
            decision = "provisional_development_keep"
            reason = (
                "candidate materially regressed the first decisive metric "
                f"{decisive_metric} against {comparison_reason}"
            )
            next_id = previous_id
            selected_score = previous_score
            selected_evidence = (
                {
                    "kind": "matched_incumbent_reference",
                    "candidate_id": previous_id,
                    "evaluation_id": evaluation["evaluation_id"],
                    "run_summary_sha256": matched_reference_hash,
                }
                if matched_reference_hash is not None
                else baseline["evidence"]
            )
        else:
            decision = "provisional_development_keep"
            reason = (
                "no metric difference exceeded its exploratory minimum delta against "
                f"{comparison_reason}"
            )
            next_id = previous_id
            selected_score = previous_score
            selected_evidence = (
                {
                    "kind": "matched_incumbent_reference",
                    "candidate_id": previous_id,
                    "evaluation_id": evaluation["evaluation_id"],
                    "run_summary_sha256": matched_reference_hash,
                }
                if matched_reference_hash is not None
                else baseline["evidence"]
            )
    selection_id = f"selection-{evaluation['evaluation_id']}"
    return {
        "record_type": "selection",
        "record_id": selection_id,
        "selection_id": selection_id,
        "experiment_id": protocol["experiment_id"],
        "protocol_sha256": canonical_sha256(protocol),
        "created_at_utc": created_at,
        "prior_condition": "prior_assisted",
        "attribution_eligible": False,
        "evaluation_id": evaluation["evaluation_id"],
        "evaluated_candidate_id": candidate_id,
        "previous_development_incumbent_candidate_id": previous_id,
        "previous_development_incumbent_cohort_sha256": (
            baseline["cohort_sha256"] if baseline is not None else None
        ),
        "development_incumbent_candidate_id": next_id,
        "development_incumbent_cohort_sha256": evaluation["cohort_sha256"],
        "development_incumbent_score": list(selected_score),
        "development_incumbent_evidence": selected_evidence,
        "formal_incumbent_candidate_id": None,
        "decision": decision,
        "reason": reason,
        "comparison_basis": comparison_basis,
        "matched_incumbent_reference_run_summary_sha256": matched_reference_hash,
        "metric_order": list(METRICS),
        "metric_minimum_deltas": protocol["evaluation"][
            "development_metric_minimum_deltas"
        ],
        "candidate_score": list(_score(evaluation)),
        "previous_incumbent_score": (
            list(previous_score) if previous_score is not None else None
        ),
        "cohort_sha256": evaluation["cohort_sha256"],
        "formal_promotion": False,
    }


def ingest_run(
    run_dir: Path,
    *,
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    incumbent_run_dir: Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Verify one pending candidate and, when cohorts change, its incumbent rerun."""

    protocol = load_codex_protocol(experiment_dir)
    ledger = ExperimentLedger(experiment_dir / "ledger.jsonl")
    records = ledger.read()
    history = _validate_history(protocol, records)
    created_at = (now or datetime.now(UTC)).astimezone(UTC).isoformat()

    if history["unselected_evaluation_id"] is not None:
        evaluation_id = history["unselected_evaluation_id"]
        evaluation = history["evaluations"][evaluation_id]
        selection_payload = _selection_payload(
            protocol=protocol,
            history={**history, "development_incumbent_candidate_id": history[
                "development_incumbent_candidate_id"
            ]},
            evaluation=evaluation,
            created_at=created_at,
        )
        expected_head = records[-1]["record_sha256"] if records else None
        selection_record = ledger.append(
            selection_payload, expected_head_sha256=expected_head
        )
        return {
            "workflow_version": WORKFLOW_VERSION,
            "ingested": False,
            "recovered_selection": True,
            "evaluation_id": evaluation_id,
            "selection_id": selection_payload["selection_id"],
            "development_incumbent_candidate_id": selection_payload[
                "development_incumbent_candidate_id"
            ],
            "ledger_sequence": selection_record["sequence"],
            "api_called": False,
            "live_run": False,
        }

    candidate_id = history["pending_candidate_id"]
    if candidate_id is None:
        raise CodexFSMWorkflowError("there is no pending candidate to evaluate")
    candidate = history["candidates"][candidate_id]
    inspected = _inspect_completed_run(
        run_dir,
        protocol=protocol,
        candidate=candidate,
        experiment_dir=experiment_dir,
        runs_dir=runs_dir,
    )
    used_run_hashes = {
        evaluation["run_summary_sha256"]
        for evaluation in history["evaluations"].values()
    }
    used_run_hashes.update(
        reference["run_summary_sha256"]
        for evaluation in history["evaluations"].values()
        for reference in [evaluation.get("matched_incumbent_reference")]
        if isinstance(reference, dict)
    )
    if inspected["run_summary_sha256"] in used_run_hashes:
        raise CodexFSMWorkflowError("this completed run was already ingested")

    incumbent_id = history["development_incumbent_candidate_id"]
    incumbent_baseline = history["development_incumbent_baseline"]
    matched_reference: dict[str, Any] | None = None
    if incumbent_id is None:
        comparison_basis = "bootstrap_without_incumbent"
        prior_cohort_sha256 = None
        if incumbent_run_dir is not None:
            raise CodexFSMWorkflowError(
                "the bootstrap candidate does not accept an incumbent reference run"
            )
    else:
        if not isinstance(incumbent_baseline, dict):
            raise CodexFSMWorkflowError(
                f"development incumbent {incumbent_id!r} lacks a comparison baseline"
            )
        prior_cohort_sha256 = incumbent_baseline["cohort_sha256"]
        if inspected["cohort_sha256"] == prior_cohort_sha256:
            comparison_basis = "current_incumbent_baseline"
            if incumbent_run_dir is not None:
                raise CodexFSMWorkflowError(
                    "same-cohort candidate does not need an incumbent reference run"
                )
        else:
            comparison_basis = "matched_incumbent_rerun"
            if incumbent_run_dir is None:
                raise CodexFSMWorkflowError(
                    "candidate execution cohort changed; provide a complete verified rerun "
                    "of the unchanged development incumbent with --incumbent-run-dir"
                )
            incumbent = history["candidates"][incumbent_id]
            reference_inspected = _inspect_completed_run(
                incumbent_run_dir,
                protocol=protocol,
                candidate=incumbent,
                experiment_dir=experiment_dir,
                runs_dir=runs_dir,
            )
            reference_hash = reference_inspected["run_summary_sha256"]
            if (
                reference_hash in used_run_hashes
                or reference_hash == inspected["run_summary_sha256"]
            ):
                raise CodexFSMWorkflowError(
                    "incumbent reference must be a new, distinct completed rerun"
                )
            if reference_inspected["cohort_sha256"] != inspected["cohort_sha256"]:
                raise CodexFSMWorkflowError(
                    "incumbent reference and candidate run must have exactly the same "
                    "runtime/game/execution cohort"
                )
            incumbent_evaluations = [
                evaluation
                for evaluation in history["evaluations"].values()
                if evaluation.get("candidate_id") == incumbent_id
            ]
            if len(incumbent_evaluations) != 1:
                raise CodexFSMWorkflowError(
                    f"development incumbent {incumbent_id!r} lacks exactly one registered evaluation"
                )
            matched_reference = {
                "reference_role": "unchanged_development_incumbent",
                "candidate_id": incumbent_id,
                "controller_sha256": incumbent["controller_sha256"],
                "registered_evaluation_id": incumbent_evaluations[0]["evaluation_id"],
                "run_dir": reference_inspected["run_dir"],
                "run_summary_path": reference_inspected["run_summary_path"],
                "run_summary_sha256": reference_hash,
                "candidate_manifest_sha256": reference_inspected[
                    "candidate_manifest_sha256"
                ],
                "required_episodes": protocol["evaluation"][
                    "required_episodes_per_candidate"
                ],
                "completed_episodes": reference_inspected["episode_count"],
                "cohort": reference_inspected["cohort"],
                "cohort_sha256": reference_inspected["cohort_sha256"],
                "episodes": reference_inspected["episodes"],
                "metric_values": reference_inspected["metric_values"],
                "metric_medians": reference_inspected["metric_medians"],
                "coverage": reference_inspected["coverage"],
                "integrity_status": (
                    "verified_hashes_source_snapshot_fsm_replay_and_metrics"
                ),
            }

    for evaluation in history["evaluations"].values():
        if evaluation.get("run_summary_sha256") == inspected["run_summary_sha256"]:
            raise CodexFSMWorkflowError("this completed run was already ingested")

    evaluation_id = (
        f"evaluation-{candidate_id}-{inspected['run_summary_sha256'][:12]}"
    )
    evaluation_payload = {
        "record_type": "evaluation",
        "record_id": evaluation_id,
        "evaluation_id": evaluation_id,
        "experiment_id": protocol["experiment_id"],
        "protocol_sha256": canonical_sha256(protocol),
        "created_at_utc": created_at,
        "prior_condition": "prior_assisted",
        "attribution_eligible": False,
        "candidate_id": candidate_id,
        "controller_sha256": candidate["controller_sha256"],
        "prior_development_incumbent_candidate_id": incumbent_id,
        "prior_development_incumbent_cohort_sha256": prior_cohort_sha256,
        "comparison_basis": comparison_basis,
        "matched_incumbent_reference": matched_reference,
        "run_dir": inspected["run_dir"],
        "run_summary_path": inspected["run_summary_path"],
        "run_summary_sha256": inspected["run_summary_sha256"],
        "candidate_manifest_sha256": inspected["candidate_manifest_sha256"],
        "required_episodes": protocol["evaluation"][
            "required_episodes_per_candidate"
        ],
        "completed_episodes": inspected["episode_count"],
        "cohort": inspected["cohort"],
        "cohort_sha256": inspected["cohort_sha256"],
        "episodes": inspected["episodes"],
        "metric_values": inspected["metric_values"],
        "metric_medians": inspected["metric_medians"],
        "coverage": inspected["coverage"],
        "registration_fsm_execution_bundle_sha256": candidate.get(
            "source_fsm_execution_bundle_sha256"
        ),
        "execution_source_changed_since_registration": (
            candidate.get("source_fsm_execution_bundle_sha256") is not None
            and candidate.get("source_fsm_execution_bundle_sha256")
            != inspected["cohort"]["fsm_execution_bundle_sha256"]
        ),
        "integrity_status": "verified_hashes_source_snapshot_fsm_replay_and_metrics",
        "formal_evaluation": False,
    }
    expected_head = records[-1]["record_sha256"] if records else None
    evaluation_record = ledger.append(
        evaluation_payload, expected_head_sha256=expected_head
    )
    selection_payload = _selection_payload(
        protocol=protocol,
        history=history,
        evaluation=evaluation_payload,
        created_at=created_at,
    )
    selection_record = ledger.append(
        selection_payload,
        expected_head_sha256=evaluation_record["record_sha256"],
    )
    return {
        "workflow_version": WORKFLOW_VERSION,
        "ingested": True,
        "evaluation_id": evaluation_id,
        "selection_id": selection_payload["selection_id"],
        "candidate_id": candidate_id,
        "metric_medians": inspected["metric_medians"],
        "decision": selection_payload["decision"],
        "comparison_basis": comparison_basis,
        "matched_incumbent_reference_run_dir": (
            matched_reference["run_dir"] if matched_reference is not None else None
        ),
        "development_incumbent_candidate_id": selection_payload[
            "development_incumbent_candidate_id"
        ],
        "formal_promotion": False,
        "evaluation_ledger_sequence": evaluation_record["sequence"],
        "selection_ledger_sequence": selection_record["sequence"],
        "api_called": False,
        "live_run": False,
    }


def _discover_pending_runs(
    *,
    runs_dir: Path,
    experiment_dir: Path,
    protocol: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, str]], int]:
    if not runs_dir.exists():
        return [], [], 0
    if runs_dir.is_symlink() or not runs_dir.is_dir():
        raise CodexFSMWorkflowError(f"runs directory must be a real directory: {runs_dir}")
    valid: list[dict[str, Any]] = []
    diagnostics: list[dict[str, str]] = []
    seen = 0
    for path in sorted(runs_dir.iterdir(), key=lambda item: item.name):
        if path.is_symlink() or not path.is_dir():
            continue
        seen += 1
        if seen > MAX_RUN_DIRECTORIES:
            raise CodexFSMWorkflowError(
                f"runs directory exceeds the {MAX_RUN_DIRECTORIES} directory scan limit"
            )
        marker = path / "fsm_run_summary.json"
        if not marker.is_file():
            continue
        try:
            summary = _read_json_object(marker, label="FSM run summary")
        except CodexFSMWorkflowError as exc:
            diagnostics.append({
                "run_dir": _display_path(path),
                "code": "invalid_run_summary",
                "message": str(exc),
            })
            continue
        if summary.get("controller_sha256") != candidate.get("controller_sha256"):
            continue
        try:
            inspected = _inspect_completed_run(
                path,
                protocol=protocol,
                candidate=candidate,
                experiment_dir=experiment_dir,
                runs_dir=runs_dir,
            )
        except (CodexFSMWorkflowError, OSError, ValueError) as exc:
            diagnostics.append({
                "run_dir": _display_path(path),
                "code": "invalid_matching_run",
                "message": str(exc),
            })
            continue
        valid.append({
            "run_dir": inspected["run_dir"],
            "run_summary_sha256": inspected["run_summary_sha256"],
            "metric_medians": inspected["metric_medians"],
            "cohort_sha256": inspected["cohort_sha256"],
        })
    return valid, diagnostics, seen


def workspace_status(
    *,
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    history_limit: int = 12,
) -> dict[str, Any]:
    """Return a bounded, read-only projection for the next Codex invocation."""

    if history_limit < 1 or history_limit > 100:
        raise CodexFSMWorkflowError("history_limit must be between 1 and 100")
    protocol = load_codex_protocol(experiment_dir)
    ledger = ExperimentLedger(experiment_dir / "ledger.jsonl")
    records = ledger.read()
    history = _validate_history(protocol, records)
    candidates = history["candidates"]
    evaluations = history["evaluations"]
    selections = history["selections"]
    root = _repo_root()

    for candidate in candidates.values():
        _candidate_artifacts(experiment_dir, candidate)

    recent: list[dict[str, Any]] = []
    by_candidate_eval = {
        evaluation["candidate_id"]: evaluation for evaluation in evaluations.values()
    }
    selection_by_candidate = {
        selection["evaluated_candidate_id"]: selection for selection in selections
    }
    recent_candidates = list(candidates.values())[-history_limit:]
    incumbent_id = history["development_incumbent_candidate_id"]
    if (
        incumbent_id is not None
        and all(item["candidate_id"] != incumbent_id for item in recent_candidates)
    ):
        recent_candidates.insert(0, candidates[incumbent_id])
    for candidate in recent_candidates:
        evaluation = by_candidate_eval.get(candidate["candidate_id"])
        selection = selection_by_candidate.get(candidate["candidate_id"])
        recent.append({
            "candidate_id": candidate["candidate_id"],
            "controller_sha256": candidate["controller_sha256"],
            "parent_candidate_id": candidate["parent_candidate_id"],
            "hypothesis": candidate["hypothesis"],
            "predicted_effect": candidate["predicted_effect"],
            "mutation": candidate["mutation"],
            "artifact_path": candidate["artifact_path"],
            "evaluation": (
                {
                    "evaluation_id": evaluation["evaluation_id"],
                    "run_dir": evaluation["run_dir"],
                    "metric_medians": evaluation["metric_medians"],
                    "coverage": evaluation["coverage"],
                    "episodes": evaluation["episodes"],
                    "cohort_sha256": evaluation["cohort_sha256"],
                    "comparison_basis": evaluation["comparison_basis"],
                    "matched_incumbent_reference": (
                        {
                            "candidate_id": evaluation[
                                "matched_incumbent_reference"
                            ]["candidate_id"],
                            "run_dir": evaluation["matched_incumbent_reference"][
                                "run_dir"
                            ],
                            "run_summary_sha256": evaluation[
                                "matched_incumbent_reference"
                            ]["run_summary_sha256"],
                            "metric_medians": evaluation[
                                "matched_incumbent_reference"
                            ]["metric_medians"],
                            "cohort_sha256": evaluation[
                                "matched_incumbent_reference"
                            ]["cohort_sha256"],
                        }
                        if evaluation["matched_incumbent_reference"] is not None
                        else None
                    ),
                    "execution_source_changed_since_registration": evaluation[
                        "execution_source_changed_since_registration"
                    ],
                }
                if evaluation
                else None
            ),
            "selection": (
                {
                    "decision": selection["decision"],
                    "development_incumbent_candidate_id": selection[
                        "development_incumbent_candidate_id"
                    ],
                    "formal_promotion": False,
                }
                if selection
                else None
            ),
        })

    pending_id = history["pending_candidate_id"]
    next_action: dict[str, Any]
    scan = {
        "runs_dir": _display_path(runs_dir, root=root),
        "directories_seen": 0,
        "valid_pending_runs": [],
        "valid_incumbent_reference_runs": [],
        "diagnostics": [],
        "incumbent_reference_diagnostics": [],
    }
    if history["unselected_evaluation_id"] is not None:
        evaluation_id = history["unselected_evaluation_id"]
        recovery_argv = _ingest_argv(
            Path(evaluations[evaluation_id]["run_dir"]),
            experiment_dir=experiment_dir,
            runs_dir=runs_dir,
            root=root,
        )
        next_action = {
            "kind": "recover_selection",
            "evaluation_id": evaluation_id,
            "ingest_argv": recovery_argv,
            "ingest_command": shlex.join(recovery_argv),
        }
    elif pending_id is not None:
        pending = candidates[pending_id]
        _spec, _manifest, controller_path, manifest_path = _candidate_artifacts(
            experiment_dir, pending
        )
        valid_runs, diagnostics, seen = _discover_pending_runs(
            runs_dir=runs_dir,
            experiment_dir=experiment_dir,
            protocol=protocol,
            candidate=pending,
        )
        scan = {
            "runs_dir": _display_path(runs_dir, root=root),
            "directories_seen": seen,
            "valid_pending_runs": valid_runs,
            "valid_incumbent_reference_runs": [],
            "diagnostics": diagnostics,
            "incumbent_reference_diagnostics": [],
        }
        if len(valid_runs) == 1:
            candidate_run = valid_runs[0]
            incumbent_id = history["development_incumbent_candidate_id"]
            baseline = history["development_incumbent_baseline"]
            cohort_changed = (
                incumbent_id is not None
                and isinstance(baseline, dict)
                and candidate_run["cohort_sha256"] != baseline["cohort_sha256"]
            )
            if cohort_changed:
                incumbent = candidates[incumbent_id]
                (
                    _incumbent_spec,
                    _incumbent_manifest,
                    incumbent_controller_path,
                    incumbent_manifest_path,
                ) = _candidate_artifacts(experiment_dir, incumbent)
                reference_runs, reference_diagnostics, reference_seen = (
                    _discover_pending_runs(
                        runs_dir=runs_dir,
                        experiment_dir=experiment_dir,
                        protocol=protocol,
                        candidate=incumbent,
                    )
                )
                used_hashes = {
                    evaluation["run_summary_sha256"]
                    for evaluation in evaluations.values()
                }
                used_hashes.update(
                    reference["run_summary_sha256"]
                    for evaluation in evaluations.values()
                    for reference in [
                        evaluation.get("matched_incumbent_reference")
                    ]
                    if isinstance(reference, dict)
                )
                reference_runs = [
                    run
                    for run in reference_runs
                    if run["cohort_sha256"] == candidate_run["cohort_sha256"]
                    and run["run_summary_sha256"] not in used_hashes
                ]
                scan["directories_seen"] = max(seen, reference_seen)
                scan["valid_incumbent_reference_runs"] = reference_runs
                scan["incumbent_reference_diagnostics"] = reference_diagnostics
                if len(reference_runs) == 1:
                    reference_run = reference_runs[0]
                    ingest_argv = _ingest_argv(
                        Path(candidate_run["run_dir"]),
                        experiment_dir=experiment_dir,
                        runs_dir=runs_dir,
                        incumbent_run_dir=Path(reference_run["run_dir"]),
                        root=root,
                    )
                    next_action = {
                        "kind": "ingest_run",
                        "candidate_id": pending_id,
                        "run_dir": candidate_run["run_dir"],
                        "incumbent_candidate_id": incumbent_id,
                        "incumbent_run_dir": reference_run["run_dir"],
                        "comparison_basis": "matched_incumbent_rerun",
                        "ingest_argv": ingest_argv,
                        "ingest_command": shlex.join(ingest_argv),
                    }
                elif len(reference_runs) > 1:
                    next_action = {
                        "kind": "choose_incumbent_reference",
                        "candidate_id": pending_id,
                        "run_dir": candidate_run["run_dir"],
                        "incumbent_candidate_id": incumbent_id,
                        "target_cohort_sha256": candidate_run["cohort_sha256"],
                        "reason": (
                            "multiple new, complete incumbent reruns match the candidate "
                            "cohort; choose one explicitly"
                        ),
                        "incumbent_run_dirs": [
                            run["run_dir"] for run in reference_runs
                        ],
                    }
                else:
                    reference_argv = _run_argv(
                        incumbent_controller_path,
                        incumbent_manifest_path,
                        protocol,
                        runs_dir=runs_dir,
                        root=root,
                    )
                    next_action = {
                        "kind": "await_incumbent_reference",
                        "candidate_id": pending_id,
                        "run_dir": candidate_run["run_dir"],
                        "candidate_cohort_sha256": candidate_run["cohort_sha256"],
                        "incumbent_candidate_id": incumbent_id,
                        "reason": (
                            "the candidate cohort differs from the current incumbent "
                            "baseline; rerun the unchanged incumbent before comparison"
                        ),
                        "run_argv": reference_argv,
                        "run_command": shlex.join(reference_argv),
                    }
            else:
                ingest_argv = _ingest_argv(
                    Path(candidate_run["run_dir"]),
                    experiment_dir=experiment_dir,
                    runs_dir=runs_dir,
                    root=root,
                )
                next_action = {
                    "kind": "ingest_run",
                    "candidate_id": pending_id,
                    "run_dir": candidate_run["run_dir"],
                    "comparison_basis": (
                        "current_incumbent_baseline"
                        if incumbent_id is not None
                        else "bootstrap_without_incumbent"
                    ),
                    "ingest_argv": ingest_argv,
                    "ingest_command": shlex.join(ingest_argv),
                }
        elif len(valid_runs) > 1:
            next_action = {
                "kind": "choose_run",
                "candidate_id": pending_id,
                "reason": "multiple complete unconsumed runs match; choose one explicitly",
                "run_dirs": [run["run_dir"] for run in valid_runs],
            }
        else:
            argv = _run_argv(
                controller_path,
                manifest_path,
                protocol,
                runs_dir=runs_dir,
                root=root,
            )
            next_action = {
                "kind": "await_evaluation",
                "candidate_id": pending_id,
                "reason": "no verified complete run matches the pending candidate",
                "run_argv": argv,
                "run_command": shlex.join(argv),
            }
    elif not candidates:
        candidate_id = _next_candidate_id(experiment_dir, candidates)
        next_action = {
            "kind": "author_seed",
            "candidate_id": candidate_id,
            "bootstrap_controller_path": protocol["bootstrap"]["controller_path"],
            "bootstrap_controller_sha256": protocol["bootstrap"][
                "controller_sha256"
            ],
            "draft_path": _display_path(
                experiment_dir / "drafts" / f"{candidate_id}.json", root=root
            ),
            "claim": "clone the pinned bootstrap candidate; no performance improvement is claimed",
        }
    else:
        parent_id = history["development_incumbent_candidate_id"]
        if parent_id is None or not selections:
            raise CodexFSMWorkflowError("evaluated history has no development incumbent")
        latest_evaluation_id = selections[-1]["evaluation_id"]
        candidate_id = _next_candidate_id(experiment_dir, candidates)
        next_action = {
            "kind": "author_child",
            "candidate_id": candidate_id,
            "parent_candidate_id": parent_id,
            "parent_artifact_path": candidates[parent_id]["artifact_path"],
            "evidence_evaluation_id": latest_evaluation_id,
            "evidence_run_dir": evaluations[latest_evaluation_id]["run_dir"],
            "draft_path": _display_path(
                experiment_dir / "drafts" / f"{candidate_id}.json", root=root
            ),
            "formal_promotion": False,
        }

    return {
        "workflow_version": WORKFLOW_VERSION,
        "kind": "codex_fsm_workspace_status",
        "experiment_id": protocol["experiment_id"],
        "condition": protocol["condition"],
        "research_claim": {
            "prior_assisted": True,
            "attribution_eligible": False,
            "formal_promotion_available": False,
            "development_selection_only": True,
        },
        "protocol": {
            "sha256": canonical_sha256(protocol),
            "required_episodes_per_candidate": protocol["evaluation"][
                "required_episodes_per_candidate"
            ],
            "max_episode_secs": protocol["evaluation"]["max_episode_secs"],
            "tick_overrun_tolerance_ms": protocol["execution"][
                "tick_overrun_tolerance_ms"
            ],
            "maximum_tick_overrun_fraction": protocol["evaluation"][
                "maximum_tick_overrun_fraction"
            ],
            "maximum_p95_schedule_lateness_ms": protocol["evaluation"][
                "maximum_p95_schedule_lateness_ms"
            ],
            "maximum_p95_action_interval_error_ms": protocol["evaluation"][
                "maximum_p95_action_interval_error_ms"
            ],
            "development_metric_order": list(METRICS),
            "development_metric_minimum_deltas": protocol["evaluation"][
                "development_metric_minimum_deltas"
            ],
        },
        "ledger": {
            "path": _display_path(ledger.path, root=root),
            "record_count": len(records),
            "head_sha256": records[-1]["record_sha256"] if records else None,
        },
        "candidate_count": len(candidates),
        "pending_candidate_id": pending_id,
        "development_incumbent_candidate_id": history[
            "development_incumbent_candidate_id"
        ],
        "formal_incumbent_candidate_id": None,
        "recent_history": recent,
        "scan": scan,
        "next_action": next_action,
        "api_called": False,
        "live_run": False,
    }


__all__ = [
    "CONDITION",
    "CodexFSMWorkflowError",
    "DEFAULT_EXPERIMENT_DIR",
    "DEFAULT_RUNS_DIR",
    "METRICS",
    "WORKFLOW_VERSION",
    "ingest_run",
    "load_codex_protocol",
    "register_candidate",
    "workspace_status",
]
