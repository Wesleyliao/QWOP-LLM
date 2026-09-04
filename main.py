#!/usr/bin/env python3
"""QWOP LLM harness entry point.

    python main.py run --episodes 10

Starts the local game in Chrome, runs the realtime actor loop at 100 ms per
action, records every episode, and (optionally) runs the gated
incumbent/challenger learner between episodes. The API key is optional:
point --api-base-url at any OpenAI-compatible server (Google's
generativelanguage.googleapis.com/v1beta/openai/ works with GOOGLE_API_KEY,
keyless local servers work with no key at all).
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import UTC, datetime
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from qwop_llm.baseline import run_baseline  # noqa: E402
from qwop_llm.codex_fsm_workflow import (  # noqa: E402
    CodexFSMWorkflowError,
    DEFAULT_EXPERIMENT_DIR as DEFAULT_CODEX_FSM_EXPERIMENT_DIR,
    DEFAULT_RUNS_DIR as DEFAULT_CODEX_FSM_RUNS_DIR,
    ingest_run as ingest_codex_fsm_run,
    register_candidate as register_codex_fsm_candidate,
    workspace_status as codex_fsm_workspace_status,
)
from qwop_llm.config import Config, resolve_api_key  # noqa: E402
from qwop_llm.experiment_ledger import ExperimentLedger, LedgerValidationError  # noqa: E402
from qwop_llm.expert_runner import (  # noqa: E402
    DEFAULT_QWOP_RL_CHECKPOINT,
    DEFAULT_QWOP_RL_CHECKPOINT_SHA256,
    DEFAULT_QWOP_RL_DETERMINISTIC,
    DEFAULT_QWOP_RL_POLICY_KIND,
    DEFAULT_QWOP_RL_REPOSITORY,
    LegacyExpertRunner,
)
from qwop_llm.demo_analysis import (  # noqa: E402
    DemoAnalysisError,
    build_demonstration_digest,
    load_expert_run,
    score_controller_on_teacher_states,
)
from qwop_llm.fsm import ControllerValidationError, load_controller  # noqa: E402
from qwop_llm.fsm_runner import FSMRunner  # noqa: E402
from qwop_llm.population import (  # noqa: E402
    PopulationError,
    build_population,
    initialize_teacher_evidence,
    verify_teacher_protocol,
    write_population,
)
from qwop_llm.provenance import canonical_sha256, snapshot_runtime_source  # noqa: E402
from qwop_llm.search import run_search  # noqa: E402
from qwop_llm.runner import Runner  # noqa: E402
from qwop_llm.state_features import STATE_FEATURES  # noqa: E402
from qwop_llm.thinker_protocol import (  # noqa: E402
    CONTEXT_CONDITION,
    DEFAULT_PROMPT_PATH,
    PINNED_PROMPT_SHA256,
    PROMPT_VERSION,
    REQUEST_ID_RE,
    ThinkerProtocolError,
    build_thinker_request,
    canonical_json_bytes,
    compile_and_freeze_response,
    freeze_thinker_request,
    load_prompt_bytes,
    load_frozen_thinker_request,
    sha256_bytes,
)


class _DuplicateJsonKey(ValueError):
    pass


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJsonKey(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str):
    raise ValueError(f"non-finite JSON number {value!r}")


def _strict_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number {value!r}")
    return number


def _load_strict_json_object(path: Path, *, label: str) -> dict:
    raw = path.read_bytes()
    if len(raw) > 1024 * 1024:
        raise ValueError(f"{label} exceeds the 1 MiB limit")
    value = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_unique_json_object,
        parse_constant=_reject_json_constant,
        parse_float=_strict_json_float,
    )
    if not isinstance(value, dict):
        raise ValueError("root must be a JSON object")
    return value


def _write_new_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(canonical_json_bytes(value))
    except FileExistsError as exc:
        raise ValueError(f"refusing to overwrite {path}") from exc


def _load_experiment_protocol(experiment_dir: Path) -> dict:
    protocol = _load_strict_json_object(
        experiment_dir / "protocol.json", label="experiment protocol"
    )
    if protocol.get("protocol_version") != 1:
        raise ValueError("experiment protocol_version must be exactly 1")
    experiment_id = protocol.get("experiment_id")
    if not isinstance(experiment_id, str) or not experiment_id:
        raise ValueError("experiment protocol requires a non-empty experiment_id")
    if protocol.get("condition") != CONTEXT_CONDITION:
        raise ValueError(
            f"experiment condition must be exactly {CONTEXT_CONDITION!r}"
        )
    return protocol


def _verify_protocol_prompt(protocol: dict, prompt_path: Path) -> tuple[str, bytes]:
    """Verify that a condition-v1 request uses the one pinned neutral prompt."""

    declaration = protocol.get("thinker_prompt")
    expected = {
        "version": PROMPT_VERSION,
        "path": "prompts/fsm_thinker_v1.txt",
        "sha256": PINNED_PROMPT_SHA256,
    }
    if declaration != expected:
        raise ValueError(
            "experiment thinker_prompt must exactly match the code-pinned "
            f"{PROMPT_VERSION!r} declaration"
        )
    prompt_bytes = load_prompt_bytes(prompt_path)
    actual_sha256 = sha256_bytes(prompt_bytes)
    if actual_sha256 != PINNED_PROMPT_SHA256:
        raise ValueError(
            f"thinker prompt bytes do not match pinned {PROMPT_VERSION!r}: "
            f"{actual_sha256} != {PINNED_PROMPT_SHA256}"
        )
    return PROMPT_VERSION, prompt_bytes


def _ledger_evidence(ledger: ExperimentLedger) -> dict[str, dict]:
    evidence: dict[str, dict] = {}
    for envelope in ledger.read():
        payload = envelope["payload"]
        # Operational records and unverified responses are not candidates for
        # context selection.  Ignoring them here also means their identifiers
        # cannot poison the evidence namespace.
        if (
            payload.get("record_type") not in {"candidate", "evaluation"}
            or payload.get("prior_condition") != CONTEXT_CONDITION
            or payload.get("attribution_eligible") is not True
        ):
            continue
        record_id = payload.get("record_id")
        if record_id is None:
            continue
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("ledger record_id values must be non-empty strings")
        if record_id in evidence:
            raise ValueError(f"duplicate ledger record_id {record_id!r}")
        evidence[record_id] = payload
    return evidence


_REQUEST_METADATA_FIELDS = frozenset({
    "protocol_version",
    "experiment_id",
    "request_id",
    "created_at_utc",
    "requested_proposal_kind",
    "parent_controller_sha256",
    "ordered_evidence_record_ids",
    "prompt_version",
    "prompt_sha256",
    "context_sha256",
    "rendered_request_sha256",
    "transport_config_sha256",
    "experiment_protocol_sha256",
    "source",
})

_THINKER_REQUEST_LEDGER_FIELDS = frozenset({
    "record_type",
    "record_id",
    "experiment_id",
    "request_id",
    "created_at_utc",
    "requested_proposal_kind",
    "parent_controller_sha256",
    "ordered_evidence_record_ids",
    "prompt_version",
    "prompt_sha256",
    "context_sha256",
    "rendered_request_sha256",
    "transport_config_sha256",
    "experiment_protocol_sha256",
    "request_metadata_sha256",
    "artifact_path",
    "source_runtime_bundle_sha256",
})


def _require_exact_fields(value: dict, expected: frozenset[str], *, label: str) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing fields {missing!r}")
        if unknown:
            details.append(f"unknown fields {unknown!r}")
        raise ValueError(f"{label} has {'; '.join(details)}")


def _request_ledger_payload(
    ledger: ExperimentLedger, *, request_id: str
) -> dict:
    matches = [
        envelope["payload"]
        for envelope in ledger.read()
        if envelope["payload"].get("record_type") == "thinker_request"
        and envelope["payload"].get("request_id") == request_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one thinker_request ledger record for "
            f"{request_id!r}, found {len(matches)}"
        )
    payload = matches[0]
    _require_exact_fields(
        payload, _THINKER_REQUEST_LEDGER_FIELDS, label="thinker request ledger record"
    )
    return payload


def _verify_frozen_request_provenance(
    experiment_dir: Path,
    protocol: dict,
    request,
    frozen,
) -> tuple[dict, dict, dict]:
    """Reconcile immutable request files, metadata, protocol, and ledger."""

    prompt_version, _prompt_bytes = _verify_protocol_prompt(
        protocol, frozen.prompt_path
    )
    metadata = _load_strict_json_object(
        frozen.directory / "request-metadata.json", label="frozen request metadata"
    )
    _require_exact_fields(
        metadata, _REQUEST_METADATA_FIELDS, label="frozen request metadata"
    )
    transport = _load_strict_json_object(
        frozen.directory / "transport.json", label="frozen transport config"
    )
    _reject_credential_fields(transport)
    protocol_sha256 = canonical_sha256(protocol)
    transport_sha256 = canonical_sha256(transport)
    source = metadata.get("source")
    source_bundle_sha256 = (
        source.get("runtime_bundle_sha256") if isinstance(source, dict) else None
    )
    expected_metadata = {
        "protocol_version": 1,
        "experiment_id": request.experiment_id,
        "request_id": request.request_id,
        "requested_proposal_kind": (
            "mutation" if request.parent is not None else "seed"
        ),
        "parent_controller_sha256": (
            request.parent.sha256 if request.parent is not None else None
        ),
        "ordered_evidence_record_ids": list(request.evidence_record_ids),
        "prompt_version": prompt_version,
        "prompt_sha256": frozen.prompt_sha256,
        "context_sha256": frozen.context_sha256,
        "rendered_request_sha256": frozen.request_sha256,
        "transport_config_sha256": transport_sha256,
        "experiment_protocol_sha256": protocol_sha256,
    }
    for field, expected_value in expected_metadata.items():
        if metadata.get(field) != expected_value:
            raise ValueError(
                f"frozen request metadata {field} does not match frozen inputs"
            )
    if not isinstance(metadata.get("created_at_utc"), str):
        raise ValueError("frozen request metadata created_at_utc must be a string")
    if not isinstance(source_bundle_sha256, str):
        raise ValueError(
            "frozen request metadata source.runtime_bundle_sha256 must be a string"
        )

    ledger = ExperimentLedger(experiment_dir / "ledger.jsonl")
    ledger_payload = _request_ledger_payload(ledger, request_id=request.request_id)
    expected_ledger = {
        "record_id": f"request-{request.request_id}",
        "experiment_id": request.experiment_id,
        "created_at_utc": metadata["created_at_utc"],
        "requested_proposal_kind": metadata["requested_proposal_kind"],
        "parent_controller_sha256": metadata["parent_controller_sha256"],
        "ordered_evidence_record_ids": metadata["ordered_evidence_record_ids"],
        "prompt_version": prompt_version,
        "prompt_sha256": frozen.prompt_sha256,
        "context_sha256": frozen.context_sha256,
        "rendered_request_sha256": frozen.request_sha256,
        "transport_config_sha256": transport_sha256,
        "experiment_protocol_sha256": protocol_sha256,
        "request_metadata_sha256": canonical_sha256(metadata),
        "artifact_path": _relative_artifact_path(frozen.directory, experiment_dir),
        "source_runtime_bundle_sha256": source_bundle_sha256,
    }
    for field, expected_value in expected_ledger.items():
        if ledger_payload.get(field) != expected_value:
            raise ValueError(
                f"thinker request ledger field {field} does not match frozen metadata"
            )
    return metadata, transport, ledger_payload


def _relative_artifact_path(path: Path, experiment_dir: Path) -> str:
    try:
        return path.resolve().relative_to(experiment_dir.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"artifact {path} must be inside experiment directory {experiment_dir}"
        ) from exc


def _reject_credential_fields(value, *, path: str = "transport") -> None:
    sensitive = {
        "api_key",
        "authorization",
        "access_token",
        "secret",
        "password",
        "credential",
        "credentials",
        "token",
        "bearer_token",
        "refresh_token",
        "id_token",
        "client_secret",
    }
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in sensitive:
                raise ValueError(
                    f"{path}.{key} is credential material and must not be persisted"
                )
            _reject_credential_fields(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_credential_fields(child, path=f"{path}[{index}]")


def _verify_context_only_parent(
    protocol: dict,
    parent_spec,
    ledger_records: dict[str, dict],
) -> None:
    """Fail closed unless a parent is the declared neutral seed or ledgered."""

    if parent_spec is None:
        return
    initial_parent = protocol.get("initial_parent")
    if (
        isinstance(initial_parent, dict)
        and initial_parent.get("controller_sha256") == parent_spec.sha256
    ):
        return
    for record in ledger_records.values():
        if (
            record.get("record_type") == "candidate"
            and record.get("prior_condition") == CONTEXT_CONDITION
            and record.get("controller_sha256") == parent_spec.sha256
        ):
            return
    raise ValueError(
        "parent controller is not the protocol's declared initial parent and "
        "has no matching context-only candidate record in the experiment ledger"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwop-llm", description="Realtime in-context learning harness for QWOP"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run full act-record-learn episodes")
    run.add_argument("--episodes", type=int, default=10)
    # Defaults come from Config (Gemini pairing); pass a flag only to override.
    run.add_argument("--actor-model", default=None)
    run.add_argument("--learner-model", default=None)
    run.add_argument(
        "--api-base-url", default=None,
        help="OpenAI-compatible chat-completions base URL "
             "(default: Google's generativelanguage endpoint)",
    )
    run.add_argument(
        "--headless", action="store_true",
        help="Run Chrome headless (experimental: the game engine keeps poor "
             "wall-clock timing headless; a visible window is recommended)",
    )
    run.add_argument(
        "--no-frames", dest="save_frames", action="store_false",
        help="Do not write frame PNGs to disk; incompatible with --learning "
             "because the learner needs the screenshots",
    )
    run.add_argument(
        "--policy", type=Path, default=Path("POLICY.md"),
        help="Seed policy; the run keeps its own live copy under its run dir",
    )
    run.add_argument("--runs-dir", type=Path, default=Path("runs"))
    run.add_argument(
        "--plan-every-ms", type=int, default=None,
        help="Override actor request cadence in ms (default 4000; one "
             "request is in flight at a time)",
    )
    run.add_argument(
        "--latency-prior-ms", type=int, default=None,
        help="Assumed actor p95 latency in ms until real samples exist "
             "(default 2000; raise for slow providers so the first plans "
             "already start late enough)",
    )
    run.add_argument(
        "--actor-reasoning-effort", default=None,
        help="Gemini thinking level for the actor: low, medium, or high "
             "(default low; omit with 'none' to not send the field)",
    )
    run.add_argument(
        "--learner-reasoning-effort", default=None,
        help="Gemini thinking level for the learner: low, medium, or high "
             "(default medium; omit with 'none' to not send the field)",
    )
    run.add_argument(
        "--plan-delay-ms", type=int, default=None,
        help="Floor for how far ahead plans start in ms; the runner raises "
             "this automatically above observed actor latency",
    )
    run.add_argument(
        "--max-episode-secs", type=float, default=None,
        help="Override the per-episode timeout in seconds",
    )
    run.add_argument(
        "--eval-episodes", type=int, default=None,
        help="Episodes a challenger policy gets to prove itself (default 2)",
    )
    run.add_argument(
        "--no-learning", dest="learning_enabled", action="store_false",
        help="Skip the after-episode learner; keep the policy fixed",
    )
    run.add_argument("--game-port", type=int, default=8000)
    run.add_argument("--chrome-binary", default=None)

    validate_controller = sub.add_parser(
        "validate-controller",
        help="Validate and summarize an FSM controller offline",
    )
    validate_controller.add_argument("controller", type=Path)

    codex_status = sub.add_parser(
        "codex-fsm-status",
        help="Project iterative Codex FSM history and the next offline action",
    )
    codex_status.add_argument(
        "--experiment-dir",
        type=Path,
        default=DEFAULT_CODEX_FSM_EXPERIMENT_DIR,
    )
    codex_status.add_argument(
        "--runs-dir", type=Path, default=DEFAULT_CODEX_FSM_RUNS_DIR
    )
    codex_status.add_argument("--history-limit", type=int, default=12)

    register_codex = sub.add_parser(
        "register-codex-fsm",
        help="Validate and freeze one Codex-authored FSM candidate offline",
    )
    register_codex.add_argument("draft", type=Path)
    register_codex.add_argument(
        "--experiment-dir",
        type=Path,
        default=DEFAULT_CODEX_FSM_EXPERIMENT_DIR,
    )
    register_codex.add_argument(
        "--runs-dir", type=Path, default=DEFAULT_CODEX_FSM_RUNS_DIR
    )
    register_codex.add_argument("--hypothesis", required=True)
    register_codex.add_argument(
        "--predicted-metric",
        required=True,
        choices=[
            "net_distance_m",
            "max_forward_distance_m",
            "distance_auc_m_s",
            "upright_survival_s",
        ],
    )
    register_codex.add_argument(
        "--predicted-direction",
        required=True,
        choices=["increase", "decrease", "unknown"],
    )
    register_codex.add_argument("--mechanism", required=True)
    register_codex.add_argument("--parent-candidate-id", default=None)
    register_codex.add_argument("--evidence-evaluation-id", default=None)
    register_codex.add_argument(
        "--proposer-model",
        default=None,
        help="Exact Codex model/revision when exposed to the session",
    )
    register_codex.add_argument(
        "--proposer-reasoning-effort",
        default=None,
        help="Codex reasoning setting when exposed to the session",
    )

    ingest_codex = sub.add_parser(
        "ingest-codex-fsm-run",
        help="Verify and ledger one completed Codex FSM run offline",
    )
    ingest_codex.add_argument("--run-dir", type=Path, required=True)
    ingest_codex.add_argument(
        "--incumbent-run-dir",
        type=Path,
        default=None,
        help="Verified unchanged-incumbent rerun required when execution cohorts differ",
    )
    ingest_codex.add_argument(
        "--experiment-dir",
        type=Path,
        default=DEFAULT_CODEX_FSM_EXPERIMENT_DIR,
    )
    ingest_codex.add_argument(
        "--runs-dir", type=Path, default=DEFAULT_CODEX_FSM_RUNS_DIR
    )

    expert = sub.add_parser(
        "record-qwop-rl-expert",
        help="Record a frozen QWOP-RL policy locally (no model API calls)",
    )
    expert.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_QWOP_RL_CHECKPOINT
    )
    expert.add_argument(
        "--expected-checkpoint-sha256",
        default=DEFAULT_QWOP_RL_CHECKPOINT_SHA256,
        help="Expected checkpoint digest, or 'none' for an explicitly unpinned file",
    )
    expert.add_argument(
        "--source-repository", type=Path, default=DEFAULT_QWOP_RL_REPOSITORY
    )
    expert.add_argument(
        "--policy-kind",
        choices=["acer", "dqn"],
        default=DEFAULT_QWOP_RL_POLICY_KIND,
    )
    expert_mode = expert.add_mutually_exclusive_group()
    expert_mode.add_argument(
        "--deterministic",
        dest="deterministic",
        action="store_true",
        help="Use ACER policy argmax (default for the strong teacher)",
    )
    expert_mode.add_argument(
        "--stochastic",
        dest="deterministic",
        action="store_false",
        help="Sample ACER actions from its policy distribution",
    )
    expert.set_defaults(deterministic=DEFAULT_QWOP_RL_DETERMINISTIC)
    expert.add_argument("--policy-seed", type=int, default=0)
    expert.add_argument("--episodes", type=int, default=12)
    expert.add_argument("--runs-dir", type=Path, default=Path("runs"))
    expert.add_argument("--game-port", type=int, default=8000)
    expert.add_argument("--chrome-binary", default=None)
    expert.add_argument("--headless", action="store_true")
    expert.add_argument(
        "--save-frames",
        action="store_true",
        help="Also save every action-start frame (raw state is always saved)",
    )
    expert.add_argument("--max-episode-secs", type=float, default=30.0)

    initialize_teacher = sub.add_parser(
        "initialize-fsm-teacher",
        help="Hash-verify an expert run and freeze its train-only digest offline",
    )
    initialize_teacher.add_argument("--run-dir", type=Path, required=True)
    initialize_teacher.add_argument(
        "--evidence-dir",
        type=Path,
        default=Path("experiments/codex-fsm-policy-distillation-v1/teacher"),
    )

    verify_teacher = sub.add_parser(
        "verify-fsm-teacher",
        help="Cross-check a protocol's frozen teacher provenance completely offline",
    )
    verify_teacher.add_argument("--experiment-dir", type=Path, required=True)

    expert_digest = sub.add_parser(
        "expert-digest",
        help="Summarize a hash-verified expert trajectory split offline",
    )
    expert_digest.add_argument("--run-dir", type=Path, required=True)
    expert_digest.add_argument(
        "--split", choices=["train", "validation", "heldout", "all"], default="train"
    )

    score_expert = sub.add_parser(
        "score-fsm-on-expert",
        help="Counterfactually replay an FSM over teacher states offline",
    )
    score_expert.add_argument("--controller", type=Path, required=True)
    score_expert.add_argument("--run-dir", type=Path, required=True)
    score_expert.add_argument(
        "--split", choices=["train", "validation", "heldout", "all"], default="validation"
    )

    population = sub.add_parser(
        "build-fsm-population",
        help="Score Codex drafts plus timing perturbations on teacher states offline",
    )
    population.add_argument("--parent", type=Path, required=True)
    population.add_argument("--expert-run", type=Path, required=True)
    population.add_argument(
        "--expected-expert-run-summary-sha256",
        default=None,
        help="Optional pinned digest of expert_run_summary.json",
    )
    population.add_argument(
        "--authored",
        type=Path,
        action="append",
        default=[],
        help="Codex-authored candidate (repeatable)",
    )
    population.add_argument("--output-dir", type=Path, required=True)
    population.add_argument("--max-candidates", type=int, default=32)
    population.add_argument(
        "--teacher-lasso-candidates",
        type=int,
        default=0,
        help=(
            "Also generate this many train-only prefix-plus-loop teacher "
            "baselines before timing perturbations"
        ),
    )
    population.add_argument(
        "--no-timing-perturbations",
        dest="include_timing_perturbations",
        action="store_false",
    )

    fsm = sub.add_parser(
        "fsm",
        help="Launch the game with a frozen local FSM (no model API calls)",
    )
    fsm.add_argument("--controller", type=Path, required=True)
    fsm.add_argument(
        "--experiment-manifest",
        type=Path,
        default=None,
        help="Freeze matching proposer/mutation/protocol metadata with the run",
    )
    fsm.add_argument("--episodes", type=int, default=1)
    fsm.add_argument("--runs-dir", type=Path, default=Path("runs"))
    fsm.add_argument("--game-port", type=int, default=8000)
    fsm.add_argument("--chrome-binary", default=None)
    fsm.add_argument("--headless", action="store_true")
    fsm.add_argument(
        "--no-frames",
        dest="save_frames",
        action="store_false",
        help="Skip action-start screenshot artifacts",
    )
    fsm.add_argument(
        "--max-episode-secs",
        type=float,
        default=None,
        help="Override the per-episode timeout",
    )

    prepare_thinker = sub.add_parser(
        "prepare-thinker-request",
        help="Freeze an FSM thinker prompt/context completely offline",
    )
    prepare_thinker.add_argument("--experiment-dir", type=Path, required=True)
    prepare_thinker.add_argument("--request-id", required=True)
    prepare_thinker.add_argument(
        "--parent",
        type=Path,
        default=None,
        help="Frozen parent controller; omit to request a complete seed FSM",
    )
    prepare_thinker.add_argument(
        "--evidence-record-id",
        action="append",
        default=[],
        help="Explicit ledger record to include, in supplied order (repeatable)",
    )
    prepare_thinker.add_argument(
        "--prompt",
        type=Path,
        default=DEFAULT_PROMPT_PATH,
        help="Versioned neutral thinker prompt",
    )
    prepare_thinker.add_argument(
        "--transport-config",
        type=Path,
        default=None,
        help="Optional offline JSON metadata for provider/model/decoding settings",
    )

    compile_thinker = sub.add_parser(
        "compile-thinker-response",
        help="Strictly compile one saved thinker response into an FSM offline",
    )
    compile_thinker.add_argument("--experiment-dir", type=Path, required=True)
    compile_thinker.add_argument("--request-id", required=True)
    compile_thinker.add_argument(
        "--response",
        type=Path,
        required=True,
        help="Exact raw model response bytes (or a canned response for offline work)",
    )

    base = sub.add_parser(
        "baseline",
        help="Random-search baseline over the macro vocabulary (no LLM)",
    )
    base.add_argument("--episodes", type=int, default=10)
    base.add_argument("--seed", type=int, default=0)
    base.add_argument(
        "--loop", default=None,
        help="Comma-separated macro names repeated forever (e.g. "
             "'DRIVE_A,DRIVE_B') - the deterministic null hypothesis. "
             "Omit for uniformly random sequences.",
    )
    base.add_argument("--runs-dir", type=Path, default=Path("runs"))
    base.add_argument("--game-port", type=int, default=8000)
    search = sub.add_parser(
        "search",
        help="Hill-climb deterministic macro loops (no LLM); measures the "
             "vocabulary ceiling and the strong null for the LLM actor",
    )
    search.add_argument("--loop-length", type=int, default=2)
    search.add_argument("--candidates", type=int, default=12,
                        help="Total candidate evaluations (budget)")
    search.add_argument("--episodes", type=int, default=2,
                        help="Episodes per candidate; median net is the score")
    search.add_argument("--seed", type=int, default=0)
    search.add_argument("--runs-dir", type=Path, default=Path("runs"))
    search.add_argument("--game-port", type=int, default=8000)
    search.add_argument("--chrome-binary", default=None)
    search.add_argument("--headless", action="store_true")
    search.add_argument("--max-episode-secs", type=float, default=20.0)
    base.add_argument("--chrome-binary", default=None)
    base.add_argument(
        "--headless", action="store_true",
        help="Run Chrome headless (experimental: poor engine timing)",
    )
    base.add_argument("--max-episode-secs", type=float, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "validate-controller":
        try:
            spec = load_controller(
                args.controller, allowed_features=STATE_FEATURES
            )
        except ControllerValidationError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(json.dumps({
            "valid": True,
            "controller_id": spec.controller_id,
            "controller_sha256": spec.sha256,
            "schema_version": spec.schema_version,
            "tick_ms": spec.tick_ms,
            "states": spec.complexity[0],
            "transitions": spec.complexity[1],
            "condition_nodes": spec.complexity[2],
            "canonical_bytes": spec.complexity[3],
            "reachable_states": sorted(spec.states),
            "key_masks": sorted({"".join(state.keys) for state in spec.states.values()}),
            "referenced_features": sorted(spec.referenced_features),
        }, indent=2, sort_keys=True))
        return 0

    if args.command == "codex-fsm-status":
        try:
            result = codex_fsm_workspace_status(
                experiment_dir=args.experiment_dir,
                runs_dir=args.runs_dir,
                history_limit=args.history_limit,
            )
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            ValueError,
            RecursionError,
            LedgerValidationError,
            CodexFSMWorkflowError,
        ) as exc:
            print(f"error: could not inspect Codex FSM workspace: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "register-codex-fsm":
        try:
            result = register_codex_fsm_candidate(
                args.draft,
                experiment_dir=args.experiment_dir,
                runs_dir=args.runs_dir,
                hypothesis=args.hypothesis,
                predicted_metric=args.predicted_metric,
                predicted_direction=args.predicted_direction,
                mechanism=args.mechanism,
                parent_candidate_id=args.parent_candidate_id,
                evidence_evaluation_id=args.evidence_evaluation_id,
                proposer_model=args.proposer_model,
                proposer_reasoning_effort=args.proposer_reasoning_effort,
            )
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            ValueError,
            RecursionError,
            LedgerValidationError,
            CodexFSMWorkflowError,
        ) as exc:
            print(f"error: could not register Codex FSM candidate: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "ingest-codex-fsm-run":
        try:
            result = ingest_codex_fsm_run(
                args.run_dir,
                experiment_dir=args.experiment_dir,
                runs_dir=args.runs_dir,
                incumbent_run_dir=args.incumbent_run_dir,
            )
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            ValueError,
            RecursionError,
            LedgerValidationError,
            CodexFSMWorkflowError,
        ) as exc:
            print(f"error: could not ingest Codex FSM run: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "record-qwop-rl-expert":
        if args.episodes < 1:
            print("error: --episodes must be at least 1", file=sys.stderr)
            return 2
        expected_sha256 = (
            None
            if args.expected_checkpoint_sha256.lower() == "none"
            else args.expected_checkpoint_sha256.lower()
        )
        if expected_sha256 is not None and (
            len(expected_sha256) != 64
            or any(char not in "0123456789abcdef" for char in expected_sha256)
        ):
            print(
                "error: --expected-checkpoint-sha256 must be 64 lowercase "
                "hex characters or 'none'",
                file=sys.stderr,
            )
            return 2
        config = Config(
            headless=args.headless,
            save_frames=args.save_frames,
            learning_enabled=False,
            runs_dir=args.runs_dir,
            game_port=args.game_port,
            chrome_binary=args.chrome_binary,
            max_episode_secs=args.max_episode_secs,
        )
        problems = config.validate()
        if problems:
            for problem in problems:
                print(f"error: {problem}", file=sys.stderr)
            return 2
        try:
            runner = LegacyExpertRunner(
                config,
                args.checkpoint,
                expected_checkpoint_sha256=expected_sha256,
                source_repository=args.source_repository,
                policy_kind=args.policy_kind,
                deterministic=args.deterministic,
                policy_seed=args.policy_seed,
            )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            print(f"error: could not load QWOP-RL expert: {exc}", file=sys.stderr)
            return 2
        print(f"expert run directory: {runner.recorder.run_dir}", flush=True)
        try:
            asyncio.run(runner.run(args.episodes))
        except KeyboardInterrupt:
            print(
                f"\ninterrupted; partial data kept under {runner.recorder.run_dir}",
                flush=True,
            )
            return 130
        except Exception as exc:
            print(
                f"error: expert run failed; partial data kept under "
                f"{runner.recorder.run_dir}: {exc}",
                file=sys.stderr,
            )
            return 2
        return 0

    if args.command == "initialize-fsm-teacher":
        try:
            result = initialize_teacher_evidence(
                args.run_dir,
                args.evidence_dir,
            )
        except (OSError, UnicodeError, DemoAnalysisError, PopulationError) as exc:
            print(f"error: could not initialize FSM teacher: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "verify-fsm-teacher":
        try:
            result = verify_teacher_protocol(
                args.experiment_dir,
                repository_root=Path.cwd(),
            )
        except (OSError, UnicodeError, DemoAnalysisError, PopulationError) as exc:
            print(f"error: could not verify FSM teacher: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "expert-digest":
        try:
            run = load_expert_run(args.run_dir)
            result = build_demonstration_digest(run, split=args.split)
        except (OSError, UnicodeError, DemoAnalysisError) as exc:
            print(f"error: could not analyze expert run: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "score-fsm-on-expert":
        try:
            run = load_expert_run(args.run_dir)
            result = score_controller_on_teacher_states(
                args.controller,
                run,
                split=args.split,
            )
        except (
            OSError,
            UnicodeError,
            DemoAnalysisError,
            ControllerValidationError,
        ) as exc:
            print(f"error: could not score FSM on expert run: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "build-fsm-population":
        try:
            result = build_population(
                args.parent,
                args.expert_run,
                args.authored,
                expected_expert_run_summary_sha256=(
                    args.expected_expert_run_summary_sha256
                ),
                include_timing_perturbations=args.include_timing_perturbations,
                teacher_lasso_candidates=args.teacher_lasso_candidates,
                max_candidates=args.max_candidates,
            )
            written = write_population(result, args.output_dir)
        except (
            OSError,
            UnicodeError,
            DemoAnalysisError,
            PopulationError,
            ControllerValidationError,
        ) as exc:
            print(f"error: could not build FSM population: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(written, indent=2, sort_keys=True))
        return 0

    if args.command == "prepare-thinker-request":
        experiment_dir = args.experiment_dir
        try:
            protocol = _load_experiment_protocol(experiment_dir)
            prompt_version, prompt_bytes = _verify_protocol_prompt(
                protocol, args.prompt
            )
            ledger = ExperimentLedger(experiment_dir / "ledger.jsonl")
            available_evidence = _ledger_evidence(ledger)
            request = build_thinker_request(
                args.parent,
                experiment_id=protocol["experiment_id"],
                request_id=args.request_id,
                evidence_records=available_evidence,
                ordered_record_ids=tuple(args.evidence_record_id),
            )
            _verify_context_only_parent(
                protocol, request.parent, available_evidence
            )
            transport = (
                _load_strict_json_object(
                    args.transport_config, label="thinker transport config"
                )
                if args.transport_config is not None
                else {
                    "status": "not_configured",
                    "note": "No API request is performed by prepare-thinker-request.",
                }
            )
            _reject_credential_fields(transport)
            request_dir = (
                experiment_dir / "thinker_requests" / request.request_id
            )
            frozen = freeze_thinker_request(
                request_dir, request, prompt_bytes=prompt_bytes
            )
            _write_new_json(request_dir / "transport.json", transport)
            source = snapshot_runtime_source(
                request_dir / "prepare_source_snapshot"
            )
            created_at = datetime.now(UTC).isoformat()
            metadata = {
                "protocol_version": 1,
                "experiment_id": request.experiment_id,
                "request_id": request.request_id,
                "created_at_utc": created_at,
                "requested_proposal_kind": (
                    "mutation" if request.parent is not None else "seed"
                ),
                "parent_controller_sha256": (
                    request.parent.sha256 if request.parent is not None else None
                ),
                "ordered_evidence_record_ids": list(request.evidence_record_ids),
                "prompt_version": prompt_version,
                "prompt_sha256": frozen.prompt_sha256,
                "context_sha256": frozen.context_sha256,
                "rendered_request_sha256": frozen.request_sha256,
                "transport_config_sha256": canonical_sha256(transport),
                "experiment_protocol_sha256": canonical_sha256(protocol),
                "source": source,
            }
            metadata_path = request_dir / "request-metadata.json"
            _write_new_json(metadata_path, metadata)
            metadata_sha256 = canonical_sha256(metadata)
            artifact_path = _relative_artifact_path(request_dir, experiment_dir)
            ledger_record = ledger.append({
                "record_type": "thinker_request",
                "record_id": f"request-{request.request_id}",
                "experiment_id": request.experiment_id,
                "request_id": request.request_id,
                "created_at_utc": created_at,
                "requested_proposal_kind": metadata["requested_proposal_kind"],
                "parent_controller_sha256": metadata[
                    "parent_controller_sha256"
                ],
                "ordered_evidence_record_ids": list(request.evidence_record_ids),
                "prompt_version": prompt_version,
                "prompt_sha256": frozen.prompt_sha256,
                "context_sha256": frozen.context_sha256,
                "rendered_request_sha256": frozen.request_sha256,
                "transport_config_sha256": metadata[
                    "transport_config_sha256"
                ],
                "experiment_protocol_sha256": metadata[
                    "experiment_protocol_sha256"
                ],
                "request_metadata_sha256": metadata_sha256,
                "artifact_path": artifact_path,
                "source_runtime_bundle_sha256": source[
                    "runtime_bundle_sha256"
                ],
            })
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            ValueError,
            RecursionError,
            LedgerValidationError,
            ThinkerProtocolError,
        ) as exc:
            print(f"error: could not prepare thinker request: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({
            "prepared": True,
            "experiment_id": request.experiment_id,
            "request_id": request.request_id,
            "request_dir": str(request_dir),
            "proposal_kind": metadata["requested_proposal_kind"],
            "prompt_sha256": frozen.prompt_sha256,
            "context_sha256": frozen.context_sha256,
            "rendered_request_sha256": frozen.request_sha256,
            "ledger_sequence": ledger_record["sequence"],
            "api_called": False,
        }, indent=2, sort_keys=True))
        return 0

    if args.command == "compile-thinker-response":
        experiment_dir = args.experiment_dir
        if not REQUEST_ID_RE.fullmatch(args.request_id):
            print(
                f"error: --request-id must match {REQUEST_ID_RE.pattern!r}",
                file=sys.stderr,
            )
            return 2
        request_dir = experiment_dir / "thinker_requests" / args.request_id
        compile_source = None
        raw_response = b""
        response_loaded = False
        try:
            protocol = _load_experiment_protocol(experiment_dir)
            request, frozen = load_frozen_thinker_request(request_dir)
            if request.experiment_id != protocol["experiment_id"]:
                raise ValueError(
                    "frozen request experiment_id does not match protocol.json"
                )
            if request.request_id != args.request_id:
                raise ValueError("frozen request_id does not match --request-id")
            request_metadata, transport, request_ledger = (
                _verify_frozen_request_provenance(
                    experiment_dir, protocol, request, frozen
                )
            )
            raw_response = args.response.read_bytes()
            response_loaded = True
            compile_source = snapshot_runtime_source(
                request_dir / "compile_source_snapshot"
            )
            candidate_id = f"candidate-{sha256_bytes(raw_response)[:16]}"
            compiled = compile_and_freeze_response(
                request_dir,
                raw_response,
                request=request,
                candidate_controller_id=candidate_id,
            )

            candidate_dir = experiment_dir / "candidates" / candidate_id
            candidate_dir.mkdir(parents=True, exist_ok=False)
            controller_path = candidate_dir / "controller.json"
            try:
                with controller_path.open("xb") as handle:
                    handle.write(compiled.candidate.canonical_json.encode("utf-8"))
            except FileExistsError as exc:  # defensive; directory is new
                raise ValueError(f"refusing to overwrite {controller_path}") from exc

            created_at = datetime.now(UTC).isoformat()
            manifest = {
                "experiment_id": request.experiment_id,
                "created_at_utc": created_at,
                "attribution_eligible": False,
                "controller_id": compiled.candidate.controller_id,
                "controller_sha256": compiled.candidate.sha256,
                "schema_version": compiled.candidate.schema_version,
                "parent_controller": (
                    {
                        "controller_id": request.parent.controller_id,
                        "controller_sha256": request.parent.sha256,
                        "controller": request.parent.to_dict(),
                    }
                    if request.parent is not None
                    else None
                ),
                "mutation": (
                    compiled.proposal.mutation.to_dict()
                    if compiled.proposal.mutation is not None
                    else None
                ),
                "proposer_type": "unverified_external_response",
                "prior_condition": "unverified_external_response",
                "hypothesis": compiled.proposal.hypothesis,
                "predicted_effect": compiled.proposal.predicted_effect.to_dict(),
                "prompt_version": request_metadata["prompt_version"],
                "prompt_sha256": frozen.prompt_sha256,
                "context_sha256": frozen.context_sha256,
                "rendered_request_sha256": frozen.request_sha256,
                "raw_output_sha256": compiled.raw_response_sha256,
                "transport": transport,
                "transport_config_sha256": request_metadata[
                    "transport_config_sha256"
                ],
                "experiment_protocol_sha256": request_metadata[
                    "experiment_protocol_sha256"
                ],
                "request_metadata_sha256": request_ledger[
                    "request_metadata_sha256"
                ],
                "validation": {
                    "status": "compiled_offline",
                    "note": "Authoritative schema validation passed; artifact-specific synthetic transition coverage and live performance are not established.",
                    "states": compiled.candidate.complexity[0],
                    "transitions": compiled.candidate.complexity[1],
                    "condition_nodes": compiled.candidate.complexity[2],
                    "canonical_bytes": compiled.candidate.complexity[3],
                    "key_masks": sorted({
                        "".join(state.keys)
                        for state in compiled.candidate.states.values()
                    }),
                },
                "compile_source_runtime_bundle_sha256": compile_source[
                    "runtime_bundle_sha256"
                ],
                "live_evaluation": {"status": "not_run"},
            }
            manifest_path = candidate_dir / "manifest.json"
            _write_new_json(manifest_path, manifest)
            ledger = ExperimentLedger(experiment_dir / "ledger.jsonl")
            ledger_record = ledger.append({
                "record_type": "candidate",
                "record_id": candidate_id,
                "experiment_id": request.experiment_id,
                "request_id": request.request_id,
                "created_at_utc": created_at,
                "prior_condition": "unverified_external_response",
                "attribution_eligible": False,
                "proposer_type": "unverified_external_response",
                "controller_id": compiled.candidate.controller_id,
                "controller_sha256": compiled.candidate.sha256,
                "controller": compiled.candidate.to_dict(),
                "parent_controller_sha256": compiled.parent_controller_sha256,
                "parent_controller": (
                    request.parent.to_dict() if request.parent is not None else None
                ),
                "proposal_kind": compiled.proposal.proposal_kind,
                "mutation": manifest["mutation"],
                "hypothesis": compiled.proposal.hypothesis,
                "predicted_effect": compiled.proposal.predicted_effect.to_dict(),
                "evidence_record_ids": list(
                    compiled.proposal.evidence_record_ids
                ),
                "prompt_version": request_metadata["prompt_version"],
                "prompt_sha256": frozen.prompt_sha256,
                "context_sha256": compiled.context_sha256,
                "rendered_request_sha256": frozen.request_sha256,
                "raw_output_sha256": compiled.raw_response_sha256,
                "transport_config_sha256": request_metadata[
                    "transport_config_sha256"
                ],
                "experiment_protocol_sha256": request_metadata[
                    "experiment_protocol_sha256"
                ],
                "request_metadata_sha256": request_ledger[
                    "request_metadata_sha256"
                ],
                "artifact_path": _relative_artifact_path(
                    candidate_dir, experiment_dir
                ),
                "validation": manifest["validation"],
                "compile_source_runtime_bundle_sha256": compile_source[
                    "runtime_bundle_sha256"
                ],
            })
        except ThinkerProtocolError as exc:
            try:
                if not response_loaded:
                    raise RuntimeError(
                        "response bytes were not loaded; no rejection record appended"
                    )
                ledger = ExperimentLedger(experiment_dir / "ledger.jsonl")
                result_path = request_dir / "compile-result.json"
                rejected_result = (
                    _load_strict_json_object(
                        result_path, label="rejected compile result"
                    )
                    if result_path.exists()
                    else {"error_type": type(exc).__name__, "error": str(exc)}
                )
                ledger.append({
                    "record_type": "thinker_response_rejected",
                    "record_id": (
                        f"rejected-{args.request_id}-"
                        f"{sha256_bytes(raw_response)[:16]}"
                    ),
                    "experiment_id": protocol.get("experiment_id"),
                    "request_id": args.request_id,
                    "created_at_utc": datetime.now(UTC).isoformat(),
                    "prior_condition": "unverified_external_response",
                    "raw_output_sha256": sha256_bytes(raw_response),
                    "compile_result": rejected_result,
                    "artifact_path": _relative_artifact_path(
                        request_dir, experiment_dir
                    ),
                    "compile_source_runtime_bundle_sha256": (
                        compile_source.get("runtime_bundle_sha256")
                        if compile_source is not None
                        else None
                    ),
                })
            except Exception as ledger_exc:  # keep both failures visible
                print(
                    f"warning: could not append rejection ledger record: {ledger_exc}",
                    file=sys.stderr,
                )
            print(f"error: thinker response rejected: {exc}", file=sys.stderr)
            return 2
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            ValueError,
            RecursionError,
            LedgerValidationError,
        ) as exc:
            print(f"error: could not compile thinker response: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({
            "compiled": True,
            "experiment_id": request.experiment_id,
            "request_id": request.request_id,
            "candidate_id": candidate_id,
            "controller_sha256": compiled.candidate.sha256,
            "candidate_dir": str(candidate_dir),
            "proposal_kind": compiled.proposal.proposal_kind,
            "ledger_sequence": ledger_record["sequence"],
            "attribution_eligible": False,
            "api_called": False,
        }, indent=2, sort_keys=True))
        return 0

    if args.command == "fsm":
        if args.episodes < 1:
            print("error: --episodes must be at least 1", file=sys.stderr)
            return 2
        try:
            spec = load_controller(
                args.controller, allowed_features=STATE_FEATURES
            )
        except ControllerValidationError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        experiment_manifest = None
        if args.experiment_manifest is not None:
            try:
                experiment_manifest = _load_strict_json_object(
                    args.experiment_manifest, label="experiment manifest"
                )
            except (
                OSError,
                UnicodeError,
                json.JSONDecodeError,
                ValueError,
                RecursionError,
            ) as exc:
                print(f"error: invalid experiment manifest: {exc}", file=sys.stderr)
                return 2
        config_kwargs = {
            "headless": args.headless,
            "save_frames": args.save_frames,
            "learning_enabled": False,
            "runs_dir": args.runs_dir,
            "game_port": args.game_port,
            "chrome_binary": args.chrome_binary,
        }
        if args.max_episode_secs is not None:
            config_kwargs["max_episode_secs"] = args.max_episode_secs
        config = Config(**config_kwargs)
        problems = config.validate()
        if problems:
            for problem in problems:
                print(f"error: {problem}", file=sys.stderr)
            return 2
        try:
            runner = FSMRunner(
                config, spec, experiment_manifest=experiment_manifest
            )
        except (TypeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"fsm run directory: {runner.recorder.run_dir}", flush=True)
        try:
            asyncio.run(runner.run(args.episodes))
        except KeyboardInterrupt:
            print(
                f"\ninterrupted; partial data kept under {runner.recorder.run_dir}",
                flush=True,
            )
        return 0

    if args.command == "search":
        config = Config(
            headless=args.headless,
            save_frames=False,
            learning_enabled=False,
            runs_dir=args.runs_dir,
            game_port=args.game_port,
            chrome_binary=args.chrome_binary,
            max_episode_secs=args.max_episode_secs,
        )
        try:
            asyncio.run(run_search(
                config,
                loop_length=args.loop_length,
                episodes_per_candidate=args.episodes,
                max_candidates=args.candidates,
                seed=args.seed,
            ))
        except KeyboardInterrupt:
            print("\ninterrupted", flush=True)
        return 0

    if args.command == "baseline":
        loop = None
        if args.loop:
            from qwop_llm.macros import MACRO_NAMES

            names = tuple(n.strip() for n in args.loop.split(",") if n.strip())
            unknown = [n for n in names if n not in MACRO_NAMES]
            if unknown:
                print(
                    f"error: unknown macro(s) {unknown}; "
                    f"vocabulary: {list(MACRO_NAMES)}",
                    file=sys.stderr,
                )
                return 2
            loop = names
        config = Config(
            headless=args.headless,
            save_frames=False,
            learning_enabled=False,
            runs_dir=args.runs_dir,
            game_port=args.game_port,
            chrome_binary=args.chrome_binary,
            **({"max_episode_secs": args.max_episode_secs}
              if args.max_episode_secs is not None else {}),
        )
        try:
            asyncio.run(run_baseline(config, args.episodes, args.seed, loop=loop))
        except KeyboardInterrupt:
            print("\ninterrupted", flush=True)
        return 0

    if args.episodes > 1 and not args.save_frames and args.learning_enabled:
        print(
            "error: --no-frames cannot be combined with learning; the learner "
            "needs episode screenshots as evidence",
            file=sys.stderr,
        )
        return 2

    # The key is optional: keyless OpenAI-compatible servers are supported.
    api_key = resolve_api_key()
    if not api_key:
        print(
            "note: no API key found (QWOP_LLM_API_KEY / GOOGLE_API_KEY / "
            "GEMINI_API_KEY / OPENAI_API_KEY); continuing without an "
            "Authorization header for a keyless-compatible server"
        )

    overrides = {}
    for field_name, arg_value in (
        ("actor_reasoning_effort", args.actor_reasoning_effort),
        ("learner_reasoning_effort", args.learner_reasoning_effort),
    ):
        if arg_value is not None:
            # 'none' means do not send the field at all.
            overrides[field_name] = None if arg_value == "none" else arg_value
    if args.actor_model is not None:
        overrides["actor_model"] = args.actor_model
    if args.learner_model is not None:
        overrides["learner_model"] = args.learner_model
    if args.api_base_url is not None:
        overrides["api_base_url"] = args.api_base_url
    if args.plan_every_ms is not None:
        overrides["plan_every_ms"] = args.plan_every_ms
    if args.plan_delay_ms is not None:
        overrides["plan_delay_ms"] = args.plan_delay_ms
    if args.latency_prior_ms is not None:
        overrides["latency_prior_ms"] = args.latency_prior_ms
    if args.max_episode_secs is not None:
        overrides["max_episode_secs"] = args.max_episode_secs
    if args.eval_episodes is not None:
        overrides["eval_episodes"] = args.eval_episodes

    config = Config(
        api_key=api_key,
        headless=args.headless,
        save_frames=args.save_frames,
        learning_enabled=args.learning_enabled,
        policy_path=args.policy,
        runs_dir=args.runs_dir,
        game_port=args.game_port,
        chrome_binary=args.chrome_binary,
        **overrides,
    )
    problems = config.validate()
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 2

    runner = Runner(config)
    try:
        asyncio.run(runner.run(args.episodes))
    except KeyboardInterrupt:
        print(f"\ninterrupted; partial data kept under {runner.recorder.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
