"""Offline protocol boundary for context-only FSM proposals.

This module deliberately contains no model client and no game/browser imports.
It builds a bounded, reproducible thinker context, strictly parses one JSON
proposal, compiles either a parentless seed or one allowlisted replacement to
a frozen parent controller, and delegates final controller validation to
:mod:`qwop_llm.fsm`.

The evaluated thinker never gets repository access through this interface.  A
caller must explicitly select context-only evidence records and can freeze the
exact prompt, context, raw response, candidate, and compilation result before
any later live evaluation is considered.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Literal

from .config import ACTION_KEYS
from .fsm import (
    COMPARISON_OPERATORS,
    MAX_CANONICAL_BYTES,
    MAX_CONDITION_CHILDREN,
    MAX_CONDITION_DEPTH,
    MAX_CONDITION_NODES,
    MAX_STATES,
    MAX_TICKS,
    MAX_TRANSITIONS_PER_STATE,
    SCHEMA_VERSION,
    TICK_MS,
    ControllerSpec,
    ControllerValidationError,
    load_controller,
)
from .state_features import STATE_FEATURES, state_feature_contract


PROTOCOL_VERSION = 1
CONTEXT_CONDITION = "context_only_body_state_v1"
HISTORY_SELECTION_MODE = "explicit_ordered_record_ids_v1"

MAX_PROPOSAL_BYTES = 64 * 1024
MAX_CONTEXT_BYTES = 512 * 1024
MAX_PROMPT_BYTES = 64 * 1024
MAX_RENDERED_REQUEST_BYTES = 2 * MAX_CONTEXT_BYTES
MAX_EVIDENCE_RECORDS = 32
MAX_RECORD_ID_CHARS = 256
MAX_TEXT_CHARS = 2_000
MAX_POINTER_CHARS = 1_024

PREDICTION_METRICS = frozenset(
    {
        "upright_survival_s",
        "distance_auc_m_s",
        "max_forward_distance_m",
        "net_distance_m",
    }
)
PREDICTION_DIRECTIONS = frozenset({"increase", "decrease"})

DEFAULT_PROMPT_PATH = (
    Path(__file__).resolve().parents[2] / "prompts" / "fsm_thinker_v1.txt"
)
PROMPT_VERSION = "fsm_thinker_v1"
PINNED_PROMPT_SHA256 = (
    "5d85ee22d0b572cf9f79bdfd2e3be0082afd300d3bfaf0c33672365b38362645"
)
DEFAULT_CONTROLLER_SCHEMA_PATH = Path(__file__).with_name("controller_schema.json")
TICK_SEMANTICS_VERSION = "pre_action_timeout_guard_emit_v1"

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_MUTATION_PROPOSAL_FIELDS = frozenset(
    {
        "protocol_version",
        "request_id",
        "parent_controller_sha256",
        "proposal_kind",
        "evidence_record_ids",
        "hypothesis",
        "predicted_effect",
        "mutation",
    }
)
_SEED_PROPOSAL_FIELDS = _MUTATION_PROPOSAL_FIELDS | {"controller"}
_PREDICTED_EFFECT_FIELDS = frozenset({"metric", "direction", "mechanism"})
_MUTATION_FIELDS = frozenset({"op", "path", "expected", "value"})
_STATE_MUTABLE_FIELDS = frozenset(
    {"keys", "min_ticks", "max_ticks", "timeout_state"}
)
_GUARD_MUTABLE_FIELDS = frozenset({"feature", "op", "value"})
_CONTEXT_FIELDS = frozenset(
    {
        "protocol_version",
        "experiment_id",
        "request_id",
        "context_condition",
        "requested_proposal_kind",
        "parent_controller_sha256",
        "parent_controller",
        "observation_contract_sha256",
        "observation_contract",
        "controller_contract_sha256",
        "controller_contract",
        "objective",
        "history_selection",
        "evidence_records",
    }
)
_HISTORY_SELECTION_FIELDS = frozenset(
    {"mode", "ordered_record_ids", "excluded_conditions"}
)
_EVIDENCE_ENTRY_FIELDS = frozenset({"record_id", "record"})
_RENDERED_REQUEST_FIELDS = frozenset(
    {"protocol_version", "experiment_id", "request_id", "messages"}
)
_MESSAGE_FIELDS = frozenset({"role", "content"})

PROMPT_FILENAME = "prompt.txt"
CONTEXT_FILENAME = "context.json"
REQUEST_FILENAME = "request.json"
RAW_RESPONSE_FILENAME = "response.raw"
PROPOSAL_FILENAME = "proposal.json"
CANDIDATE_FILENAME = "candidate.controller.json"
COMPILE_RESULT_FILENAME = "compile-result.json"


class ThinkerProtocolError(ValueError):
    """Base class for a rejected request, response, or mutation."""


class RequestValidationError(ThinkerProtocolError):
    """Raised when the frozen thinker input would violate the protocol."""


class ProposalParseError(ThinkerProtocolError):
    """Raised when model output is not one strict version 1 JSON proposal."""


class ProposalCompileError(ThinkerProtocolError):
    """Raised when a proposal does not apply cleanly to its named parent."""


class ArtifactExistsError(ThinkerProtocolError):
    """Raised rather than overwriting a frozen thinker artifact."""


class _DuplicateKeyError(ValueError):
    pass


def _object_without_duplicate_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value!r}")


def _strict_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number {value!r}")
    return number


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize a JSON value deterministically, rejecting non-finite data."""

    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise ThinkerProtocolError(
            f"value is not finite JSON-compatible data: {exc}"
        ) from exc
    return text.encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    """Return a lowercase SHA-256 digest for exact bytes."""

    if not isinstance(value, bytes):
        raise TypeError("sha256_bytes requires bytes")
    return hashlib.sha256(value).hexdigest()


def canonical_sha256(value: Any) -> str:
    """Return a SHA-256 digest of :func:`canonical_json_bytes`."""

    return sha256_bytes(canonical_json_bytes(value))


def optimization_objective() -> dict[str, Any]:
    """Return the fixed, ordered v1 optimization objective."""

    return {
        "primary": {
            "metric": "upright_survival_s",
            "direction": "increase",
        },
        "secondary": [
            {"metric": "distance_auc_m_s", "direction": "increase"},
            {"metric": "max_forward_distance_m", "direction": "increase"},
            {"metric": "net_distance_m", "direction": "increase"},
        ],
    }


def load_controller_contract(
    path: str | Path = DEFAULT_CONTROLLER_SCHEMA_PATH,
) -> dict[str, Any]:
    """Load and identify the exact controller schema used in thinker context."""

    schema_path = Path(path)
    try:
        raw = schema_path.read_bytes()
    except OSError as exc:
        raise RequestValidationError(
            f"cannot read controller schema {schema_path}: {exc}"
        ) from exc
    if not raw or len(raw) > MAX_CONTEXT_BYTES:
        raise RequestValidationError(
            f"controller schema must contain 1-{MAX_CONTEXT_BYTES} bytes"
        )
    try:
        schema = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=_reject_json_constant,
            parse_float=_strict_json_float,
        )
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        _DuplicateKeyError,
        ValueError,
        RecursionError,
    ) as exc:
        raise RequestValidationError(
            f"controller schema is not strict UTF-8 JSON: {exc}"
        ) from exc
    if not isinstance(schema, dict):
        raise RequestValidationError("controller schema root must be an object")
    try:
        schema_version = schema["properties"]["schema_version"]["const"]
        tick_ms = schema["properties"]["tick_ms"]["const"]
    except (KeyError, TypeError) as exc:
        raise RequestValidationError(
            "controller schema does not declare schema_version and tick_ms constants"
        ) from exc
    if schema_version != SCHEMA_VERSION or tick_ms != TICK_MS:
        raise RequestValidationError(
            "controller schema constants disagree with the authoritative runtime"
        )
    canonical_schema = _strict_json_clone(schema, label="controller schema")
    return {
        "schema_version": SCHEMA_VERSION,
        "tick_ms": TICK_MS,
        "tick_semantics_version": TICK_SEMANTICS_VERSION,
        "tick_semantics": {
            "observation": "one newly read pre-action observation is used at the beginning of each tick",
            "state_tick": "number of complete 100 ms intervals already emitted in the current state; starts at 0",
            "order": [
                "if state_tick >= max_ticks, transition to timeout_state without evaluating guards",
                "otherwise, if state_tick >= min_ticks, evaluate guards in listed order and take the first true guard",
                "take at most one transition and do not evaluate the destination state's guards recursively",
                "emit the destination/current state's key mask for one complete interval",
                "increment state_tick and total_tick after emission",
            ],
            "transition_reset": "every transition, including a self-transition, resets state_tick to 0 before emission",
            "duration_consequence": "a state emits at least min_ticks and at most max_ticks intervals",
        },
        "condition_semantics": {
            "comparison_operators": sorted(COMPARISON_OPERATORS),
            "boolean_nodes": ["all", "any", "not"],
            "timing_location": "state timing belongs only in min_ticks and max_ticks",
        },
        "semantic_limits": {
            "max_states": MAX_STATES,
            "max_transitions_per_state": MAX_TRANSITIONS_PER_STATE,
            "max_ticks_per_bound": MAX_TICKS,
            "max_condition_children": MAX_CONDITION_CHILDREN,
            "max_condition_depth": MAX_CONDITION_DEPTH,
            "max_condition_nodes": MAX_CONDITION_NODES,
            "max_canonical_bytes": MAX_CANONICAL_BYTES,
        },
        "action_masks": list(ACTION_KEYS),
        "controller_schema_canonical_sha256": canonical_sha256(canonical_schema),
        "controller_schema": canonical_schema,
    }


def _strict_json_clone(value: Any, *, label: str) -> Any:
    try:
        encoded = canonical_json_bytes(value)
        return json.loads(
            encoded.decode("utf-8"),
            object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=_reject_json_constant,
            parse_float=_strict_json_float,
        )
    except (
        ThinkerProtocolError,
        ValueError,
        _DuplicateKeyError,
        RecursionError,
    ) as exc:
        raise RequestValidationError(f"{label} must be finite JSON data: {exc}") from exc


def _require_exact_fields(
    value: Mapping[str, Any], expected: frozenset[str], *, path: str
) -> None:
    keys = set(value)
    missing = sorted(expected - keys)
    unknown = sorted(keys - expected, key=repr)
    if missing or unknown:
        parts: list[str] = []
        if missing:
            parts.append(f"missing fields {missing!r}")
        if unknown:
            parts.append(f"unknown fields {unknown!r}")
        raise ProposalParseError(f"{path}: {'; '.join(parts)}")


def _require_request_exact_fields(
    value: Mapping[str, Any], expected: frozenset[str], *, path: str
) -> None:
    keys = set(value)
    missing = sorted(expected - keys)
    unknown = sorted(keys - expected, key=repr)
    if missing or unknown:
        parts: list[str] = []
        if missing:
            parts.append(f"missing fields {missing!r}")
        if unknown:
            parts.append(f"unknown fields {unknown!r}")
        raise RequestValidationError(f"{path}: {'; '.join(parts)}")


def _parse_strict_request_json(
    raw: bytes, *, label: str, max_bytes: int
) -> Any:
    if not raw:
        raise RequestValidationError(f"{label} must not be empty")
    if len(raw) > max_bytes:
        raise RequestValidationError(f"{label} exceeds {max_bytes} bytes")
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=_reject_json_constant,
            parse_float=_strict_json_float,
        )
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        _DuplicateKeyError,
        ValueError,
        RecursionError,
    ) as exc:
        raise RequestValidationError(
            f"{label} is not strict UTF-8 JSON: {exc}"
        ) from exc


def _require_identifier(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not REQUEST_ID_RE.fullmatch(value):
        raise RequestValidationError(
            f"{label} must match {REQUEST_ID_RE.pattern!r}"
        )
    return value


def _reject_nested_prior_conditions(value: Any, *, path: str) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if key in {"prior_condition", "context_condition"} and (
                child != CONTEXT_CONDITION
            ):
                raise RequestValidationError(
                    f"{child_path} is not explicitly {CONTEXT_CONDITION!r}"
                )
            _reject_nested_prior_conditions(child, path=child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_nested_prior_conditions(child, path=f"{path}[{index}]")


def _require_text(value: Any, *, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProposalParseError(f"{path}: must be a non-empty string")
    if len(value) > MAX_TEXT_CHARS:
        raise ProposalParseError(
            f"{path}: exceeds maximum length {MAX_TEXT_CHARS}"
        )
    return value


@dataclass(frozen=True)
class SelectedEvidence:
    """One explicitly selected, context-only ledger record."""

    record_id: str
    canonical_record_json: str

    @property
    def record(self) -> dict[str, Any]:
        return json.loads(self.canonical_record_json)

    def to_dict(self) -> dict[str, Any]:
        return {"record_id": self.record_id, "record": self.record}


@dataclass(frozen=True)
class ThinkerRequest:
    """Immutable logical input supplied to one evaluated thinker request."""

    experiment_id: str
    request_id: str
    parent: ControllerSpec | None
    evidence: tuple[SelectedEvidence, ...]
    canonical_observation_contract_json: str
    canonical_controller_contract_json: str

    @property
    def evidence_record_ids(self) -> tuple[str, ...]:
        return tuple(item.record_id for item in self.evidence)

    @property
    def observation_contract(self) -> dict[str, Any]:
        return json.loads(self.canonical_observation_contract_json)

    @property
    def controller_contract(self) -> dict[str, Any]:
        return json.loads(self.canonical_controller_contract_json)

    def to_dict(self) -> dict[str, Any]:
        record_ids = list(self.evidence_record_ids)
        parent_hash = self.parent.sha256 if self.parent is not None else None
        observation_contract = self.observation_contract
        controller_contract = self.controller_contract
        return {
            "protocol_version": PROTOCOL_VERSION,
            "experiment_id": self.experiment_id,
            "request_id": self.request_id,
            "context_condition": CONTEXT_CONDITION,
            "requested_proposal_kind": (
                "mutation" if self.parent is not None else "seed"
            ),
            "parent_controller_sha256": parent_hash,
            "parent_controller": (
                self.parent.to_dict() if self.parent is not None else None
            ),
            "observation_contract_sha256": canonical_sha256(observation_contract),
            "observation_contract": observation_contract,
            "controller_contract_sha256": canonical_sha256(controller_contract),
            "controller_contract": controller_contract,
            "objective": optimization_objective(),
            "history_selection": {
                "mode": HISTORY_SELECTION_MODE,
                "ordered_record_ids": record_ids,
                "excluded_conditions": ["prior_assisted", "unmarked"],
            },
            "evidence_records": [item.to_dict() for item in self.evidence],
        }

    @property
    def canonical_context_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    @property
    def context_sha256(self) -> str:
        return sha256_bytes(self.canonical_context_bytes)

    @property
    def rendered_message_bytes(self) -> bytes:
        """Exact UTF-8 user-message bytes for a later API adapter."""

        return self.canonical_context_bytes


@dataclass(frozen=True)
class PredictedEffect:
    metric: str
    direction: Literal["increase", "decrease"]
    mechanism: str

    def to_dict(self) -> dict[str, str]:
        return {
            "metric": self.metric,
            "direction": self.direction,
            "mechanism": self.mechanism,
        }


@dataclass(frozen=True)
class ReplacementMutation:
    op: Literal["replace"]
    path: str
    expected_json: str
    value_json: str

    @property
    def expected(self) -> Any:
        return json.loads(self.expected_json)

    @property
    def value(self) -> Any:
        return json.loads(self.value_json)

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "path": self.path,
            "expected": self.expected,
            "value": self.value,
        }


@dataclass(frozen=True)
class ThinkerProposal:
    protocol_version: int
    request_id: str
    parent_controller_sha256: str | None
    proposal_kind: Literal["mutation", "seed"]
    evidence_record_ids: tuple[str, ...]
    hypothesis: str
    predicted_effect: PredictedEffect
    mutation: ReplacementMutation | None
    controller_json: str | None = None

    @property
    def controller(self) -> dict[str, Any] | None:
        return json.loads(self.controller_json) if self.controller_json is not None else None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "protocol_version": self.protocol_version,
            "request_id": self.request_id,
            "parent_controller_sha256": self.parent_controller_sha256,
            "proposal_kind": self.proposal_kind,
            "evidence_record_ids": list(self.evidence_record_ids),
            "hypothesis": self.hypothesis,
            "predicted_effect": self.predicted_effect.to_dict(),
            "mutation": self.mutation.to_dict() if self.mutation is not None else None,
        }
        if self.proposal_kind == "seed":
            result["controller"] = self.controller
        return result

    @property
    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    @property
    def sha256(self) -> str:
        return sha256_bytes(self.canonical_bytes)


@dataclass(frozen=True)
class FrozenRequestArtifacts:
    directory: Path
    prompt_path: Path
    context_path: Path
    request_path: Path
    prompt_sha256: str
    context_sha256: str
    request_sha256: str
    prompt_bytes: int
    message_bytes: int
    request_bytes: int


@dataclass(frozen=True)
class CompiledCandidate:
    """A verified proposal and its authoritative controller compilation."""

    experiment_id: str
    request_id: str
    context_sha256: str
    raw_response_sha256: str
    proposal: ThinkerProposal
    candidate: ControllerSpec

    @property
    def parent_controller_sha256(self) -> str | None:
        return self.proposal.parent_controller_sha256

    def result_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "status": "accepted",
            "experiment_id": self.experiment_id,
            "request_id": self.request_id,
            "context_sha256": self.context_sha256,
            "raw_response_sha256": self.raw_response_sha256,
            "proposal_sha256": self.proposal.sha256,
            "parent_controller_sha256": self.parent_controller_sha256,
            "candidate_controller_id": self.candidate.controller_id,
            "candidate_controller_sha256": self.candidate.sha256,
            "proposal_kind": self.proposal.proposal_kind,
            "mutation": (
                self.proposal.mutation.to_dict()
                if self.proposal.mutation is not None
                else None
            ),
            "complexity": {
                "states": self.candidate.complexity[0],
                "transitions": self.candidate.complexity[1],
                "condition_nodes": self.candidate.complexity[2],
                "canonical_bytes": self.candidate.complexity[3],
            },
        }


def build_thinker_request(
    parent: ControllerSpec | Mapping[str, Any] | str | Path | None,
    *,
    experiment_id: str,
    request_id: str,
    evidence_records: Mapping[str, Mapping[str, Any]] | None = None,
    ordered_record_ids: Sequence[str] = (),
) -> ThinkerRequest:
    """Build a canonical context from one parent and explicit history IDs.

    ``evidence_records`` may contain a larger ledger projection, but only the
    IDs named by ``ordered_record_ids`` are copied into the request.  Each
    selected record must be an attribution-eligible candidate or evaluation
    and explicitly declare ``prior_condition == context_only_body_state_v1``.
    Missing or any other provenance value fails closed.
    """

    clean_experiment_id = _require_identifier(experiment_id, label="experiment_id")
    clean_request_id = _require_identifier(request_id, label="request_id")
    authoritative_parent: ControllerSpec | None
    if parent is None:
        authoritative_parent = None
    else:
        try:
            parent_data = (
                parent.to_dict() if isinstance(parent, ControllerSpec) else parent
            )
            authoritative_parent = load_controller(
                parent_data, allowed_features=STATE_FEATURES
            )
        except ControllerValidationError as exc:
            raise RequestValidationError(f"parent controller is invalid: {exc}") from exc

    if isinstance(ordered_record_ids, (str, bytes)):
        raise RequestValidationError("ordered_record_ids must be a sequence of IDs")
    ids = tuple(ordered_record_ids)
    if len(ids) > MAX_EVIDENCE_RECORDS:
        raise RequestValidationError(
            f"at most {MAX_EVIDENCE_RECORDS} evidence records may be selected"
        )
    for record_id in ids:
        if (
            not isinstance(record_id, str)
            or not record_id.strip()
            or len(record_id) > MAX_RECORD_ID_CHARS
        ):
            raise RequestValidationError(
                "evidence record IDs must be non-empty strings of at most "
                f"{MAX_RECORD_ID_CHARS} characters"
            )
    if len(ids) != len(set(ids)):
        raise RequestValidationError("ordered_record_ids must not contain duplicates")

    available = evidence_records if evidence_records is not None else {}
    if not isinstance(available, Mapping):
        raise RequestValidationError("evidence_records must be a mapping by record ID")

    selected: list[SelectedEvidence] = []
    for record_id in ids:
        if record_id not in available:
            raise RequestValidationError(
                f"selected evidence record {record_id!r} was not supplied"
            )
        record = available[record_id]
        if not isinstance(record, Mapping):
            raise RequestValidationError(
                f"evidence record {record_id!r} must be an object"
            )
        condition = record.get("prior_condition")
        if condition != CONTEXT_CONDITION:
            raise RequestValidationError(
                f"evidence record {record_id!r} is not explicitly marked "
                f"prior_condition={CONTEXT_CONDITION!r}"
            )
        if record.get("record_type") not in {"candidate", "evaluation"}:
            raise RequestValidationError(
                f"evidence record {record_id!r} is not a candidate or evaluation"
            )
        if record.get("attribution_eligible") is not True:
            raise RequestValidationError(
                f"evidence record {record_id!r} is not attribution-eligible"
            )
        cloned = _strict_json_clone(record, label=f"evidence record {record_id!r}")
        if not isinstance(cloned, dict):
            raise AssertionError("mapping clone did not produce a JSON object")
        _reject_nested_prior_conditions(
            cloned, path=f"evidence record {record_id!r}"
        )
        selected.append(
            SelectedEvidence(
                record_id=record_id,
                canonical_record_json=canonical_json_bytes(cloned).decode("utf-8"),
            )
        )

    observation_contract = state_feature_contract()
    if observation_contract.get("allowed_features") != sorted(STATE_FEATURES):
        raise RequestValidationError(
            "observation contract allowed_features disagrees with the runtime registry"
        )
    canonical_observation_contract_json = canonical_json_bytes(
        observation_contract
    ).decode("utf-8")
    canonical_controller_contract_json = canonical_json_bytes(
        load_controller_contract()
    ).decode("utf-8")
    request = ThinkerRequest(
        experiment_id=clean_experiment_id,
        request_id=clean_request_id,
        parent=authoritative_parent,
        evidence=tuple(selected),
        canonical_observation_contract_json=canonical_observation_contract_json,
        canonical_controller_contract_json=canonical_controller_contract_json,
    )
    if len(request.canonical_context_bytes) > MAX_CONTEXT_BYTES:
        raise RequestValidationError(
            f"canonical thinker context exceeds {MAX_CONTEXT_BYTES} bytes"
        )
    return request


def load_prompt_bytes(path: str | Path = DEFAULT_PROMPT_PATH) -> bytes:
    """Load the exact, bounded UTF-8 system-prompt bytes."""

    prompt_path = Path(path)
    try:
        value = prompt_path.read_bytes()
    except OSError as exc:
        raise RequestValidationError(f"cannot read thinker prompt {prompt_path}: {exc}") from exc
    if not value:
        raise RequestValidationError("thinker prompt must not be empty")
    if len(value) > MAX_PROMPT_BYTES:
        raise RequestValidationError(
            f"thinker prompt exceeds {MAX_PROMPT_BYTES} bytes"
        )
    try:
        value.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RequestValidationError("thinker prompt must be valid UTF-8") from exc
    return value


def render_api_request_bytes(prompt: bytes, request: ThinkerRequest) -> bytes:
    """Render a provider-neutral, canonical two-message request artifact."""

    if not isinstance(prompt, bytes):
        raise TypeError("prompt must be exact bytes")
    if not prompt or len(prompt) > MAX_PROMPT_BYTES:
        raise RequestValidationError(
            f"prompt must contain 1-{MAX_PROMPT_BYTES} bytes"
        )
    try:
        prompt_text = prompt.decode("utf-8")
        message_text = request.rendered_message_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RequestValidationError("prompt and message must be valid UTF-8") from exc
    return canonical_json_bytes(
        {
            "protocol_version": PROTOCOL_VERSION,
            "experiment_id": request.experiment_id,
            "request_id": request.request_id,
            "messages": [
                {"role": "system", "content": prompt_text},
                {"role": "user", "content": message_text},
            ],
        }
    )


def _write_new_bytes(path: Path, value: bytes) -> None:
    try:
        with path.open("xb") as handle:
            handle.write(value)
    except FileExistsError as exc:
        raise ArtifactExistsError(f"refusing to overwrite {path}") from exc


def freeze_thinker_request(
    directory: str | Path,
    request: ThinkerRequest,
    *,
    prompt_path: str | Path = DEFAULT_PROMPT_PATH,
    prompt_bytes: bytes | None = None,
) -> FrozenRequestArtifacts:
    """Freeze exact prompt/context/request bytes in a new directory.

    Callers that already authenticated prompt bytes should pass
    ``prompt_bytes`` so validation and persistence cannot be separated by a
    second filesystem read.  ``prompt_path`` remains the convenient default
    for lower-level offline callers.
    """

    target = Path(directory)
    prompt = load_prompt_bytes(prompt_path) if prompt_bytes is None else prompt_bytes
    message = request.rendered_message_bytes
    rendered_request = render_api_request_bytes(prompt, request)
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ArtifactExistsError(
            f"refusing to reuse thinker artifact directory {target}"
        ) from exc

    prompt_target = target / PROMPT_FILENAME
    context_target = target / CONTEXT_FILENAME
    request_target = target / REQUEST_FILENAME
    _write_new_bytes(prompt_target, prompt)
    _write_new_bytes(context_target, message)
    _write_new_bytes(request_target, rendered_request)
    return FrozenRequestArtifacts(
        directory=target,
        prompt_path=prompt_target,
        context_path=context_target,
        request_path=request_target,
        prompt_sha256=sha256_bytes(prompt),
        context_sha256=sha256_bytes(message),
        request_sha256=sha256_bytes(rendered_request),
        prompt_bytes=len(prompt),
        message_bytes=len(message),
        request_bytes=len(rendered_request),
    )


def load_frozen_thinker_request(
    directory: str | Path,
) -> tuple[ThinkerRequest, FrozenRequestArtifacts]:
    """Strictly reconstruct and verify a frozen request artifact set.

    All three files must agree byte-for-byte with the current canonical
    protocol rendering.  Rebuilding through :func:`build_thinker_request`
    re-applies the context-only provenance gate and authoritative parent,
    feature-contract, and controller-contract validation before compilation.
    """

    target = Path(directory)
    prompt_path = target / PROMPT_FILENAME
    context_path = target / CONTEXT_FILENAME
    request_path = target / REQUEST_FILENAME
    prompt = load_prompt_bytes(prompt_path)
    try:
        context_raw = context_path.read_bytes()
        rendered_raw = request_path.read_bytes()
    except OSError as exc:
        raise RequestValidationError(
            f"cannot read frozen thinker request in {target}: {exc}"
        ) from exc

    context = _parse_strict_request_json(
        context_raw, label=CONTEXT_FILENAME, max_bytes=MAX_CONTEXT_BYTES
    )
    rendered = _parse_strict_request_json(
        rendered_raw,
        label=REQUEST_FILENAME,
        max_bytes=MAX_RENDERED_REQUEST_BYTES,
    )
    if not isinstance(context, dict):
        raise RequestValidationError("context.json root must be an object")
    if not isinstance(rendered, dict):
        raise RequestValidationError("request.json root must be an object")
    _require_request_exact_fields(context, _CONTEXT_FIELDS, path="context")
    _require_request_exact_fields(
        rendered, _RENDERED_REQUEST_FIELDS, path="request"
    )

    if type(context["protocol_version"]) is not int or context["protocol_version"] != PROTOCOL_VERSION:
        raise RequestValidationError(
            f"context.protocol_version must be exactly {PROTOCOL_VERSION}"
        )
    experiment_id = _require_identifier(
        context["experiment_id"], label="context.experiment_id"
    )
    request_id = _require_identifier(
        context["request_id"], label="context.request_id"
    )
    if context["context_condition"] != CONTEXT_CONDITION:
        raise RequestValidationError("context.context_condition is not version 1")

    history = context["history_selection"]
    if not isinstance(history, dict):
        raise RequestValidationError("context.history_selection must be an object")
    _require_request_exact_fields(
        history, _HISTORY_SELECTION_FIELDS, path="context.history_selection"
    )
    if history["mode"] != HISTORY_SELECTION_MODE:
        raise RequestValidationError("context.history_selection.mode is not version 1")
    if history["excluded_conditions"] != ["prior_assisted", "unmarked"]:
        raise RequestValidationError(
            "context.history_selection.excluded_conditions is not the v1 exclusion set"
        )
    ordered_ids = history["ordered_record_ids"]
    if not isinstance(ordered_ids, list):
        raise RequestValidationError(
            "context.history_selection.ordered_record_ids must be an array"
        )

    evidence_entries = context["evidence_records"]
    if not isinstance(evidence_entries, list):
        raise RequestValidationError("context.evidence_records must be an array")
    evidence_by_id: dict[str, Mapping[str, Any]] = {}
    entry_ids: list[str] = []
    for index, entry in enumerate(evidence_entries):
        if not isinstance(entry, dict):
            raise RequestValidationError(
                f"context.evidence_records[{index}] must be an object"
            )
        _require_request_exact_fields(
            entry,
            _EVIDENCE_ENTRY_FIELDS,
            path=f"context.evidence_records[{index}]",
        )
        record_id = entry["record_id"]
        if not isinstance(record_id, str):
            raise RequestValidationError(
                f"context.evidence_records[{index}].record_id must be a string"
            )
        if record_id in evidence_by_id:
            raise RequestValidationError("context evidence record IDs must be unique")
        record = entry["record"]
        if not isinstance(record, Mapping):
            raise RequestValidationError(
                f"context.evidence_records[{index}].record must be an object"
            )
        evidence_by_id[record_id] = record
        entry_ids.append(record_id)
    if entry_ids != ordered_ids:
        raise RequestValidationError(
            "context evidence records do not match the selected IDs and order"
        )

    parent = context["parent_controller"]
    if parent is not None and not isinstance(parent, Mapping):
        raise RequestValidationError("context.parent_controller must be an object or null")
    reconstructed = build_thinker_request(
        parent,
        experiment_id=experiment_id,
        request_id=request_id,
        evidence_records=evidence_by_id,
        ordered_record_ids=ordered_ids,
    )
    if context_raw != reconstructed.canonical_context_bytes:
        raise RequestValidationError(
            "context.json does not exactly match the canonical reconstructed request"
        )

    expected_rendered = render_api_request_bytes(prompt, reconstructed)
    if rendered_raw != expected_rendered:
        raise RequestValidationError(
            "request.json does not exactly match prompt.txt and context.json"
        )
    metadata = FrozenRequestArtifacts(
        directory=target,
        prompt_path=prompt_path,
        context_path=context_path,
        request_path=request_path,
        prompt_sha256=sha256_bytes(prompt),
        context_sha256=sha256_bytes(context_raw),
        request_sha256=sha256_bytes(rendered_raw),
        prompt_bytes=len(prompt),
        message_bytes=len(context_raw),
        request_bytes=len(rendered_raw),
    )
    return reconstructed, metadata


def parse_json_pointer(pointer: str) -> tuple[str, ...]:
    """Parse RFC 6901 JSON Pointer tokens with strict escape validation."""

    if not isinstance(pointer, str):
        raise ProposalCompileError("mutation.path must be a string")
    if not pointer or not pointer.startswith("/"):
        raise ProposalCompileError("mutation.path must be a non-root JSON Pointer")
    if len(pointer) > MAX_POINTER_CHARS:
        raise ProposalCompileError(
            f"mutation.path exceeds {MAX_POINTER_CHARS} characters"
        )
    decoded: list[str] = []
    for raw_token in pointer[1:].split("/"):
        token: list[str] = []
        index = 0
        while index < len(raw_token):
            char = raw_token[index]
            if char != "~":
                token.append(char)
                index += 1
                continue
            if index + 1 >= len(raw_token) or raw_token[index + 1] not in "01":
                raise ProposalCompileError(
                    "mutation.path contains an invalid JSON Pointer escape"
                )
            token.append("~" if raw_token[index + 1] == "0" else "/")
            index += 2
        decoded.append("".join(token))
    return tuple(decoded)


def _array_index(token: str, values: list[Any], *, path: str) -> int:
    if not token or (len(token) > 1 and token.startswith("0")) or not token.isdigit():
        raise ProposalCompileError(f"{path}: array index must be canonical decimal")
    index = int(token)
    if index >= len(values):
        raise ProposalCompileError(f"{path}: array index {index} does not exist")
    return index


def _guard_target(
    condition: Any,
    tokens: tuple[str, ...],
    *,
    path: str,
) -> tuple[dict[str, Any], str]:
    if not isinstance(condition, dict):
        raise ProposalCompileError(f"{path}: existing guard is malformed")
    if set(condition) == {"feature", "op", "value"}:
        if len(tokens) != 1 or tokens[0] not in _GUARD_MUTABLE_FIELDS:
            raise ProposalCompileError(
                "mutation.path may replace only guard feature, op, or value"
            )
        return condition, tokens[0]
    if set(condition) == {"not"}:
        if not tokens or tokens[0] != "not":
            raise ProposalCompileError(
                f"{path}: JSON Pointer must traverse the existing 'not' node"
            )
        return _guard_target(
            condition["not"], tokens[1:], path=f"{path}/not"
        )
    for operator in ("all", "any"):
        if set(condition) == {operator}:
            if len(tokens) < 2 or tokens[0] != operator:
                raise ProposalCompileError(
                    f"{path}: JSON Pointer must traverse the existing {operator!r} node"
                )
            children = condition[operator]
            if not isinstance(children, list):
                raise ProposalCompileError(f"{path}/{operator}: existing node is malformed")
            index = _array_index(
                tokens[1], children, path=f"{path}/{operator}/{tokens[1]}"
            )
            return _guard_target(
                children[index],
                tokens[2:],
                path=f"{path}/{operator}/{index}",
            )
    raise ProposalCompileError(f"{path}: existing guard has an unknown shape")


def resolve_mutation_target(
    controller: dict[str, Any], pointer: str
) -> tuple[dict[str, Any] | list[Any], str | int]:
    """Resolve one existing allowlisted controller field for replacement."""

    tokens = parse_json_pointer(pointer)
    if len(tokens) < 3 or tokens[0] != "states":
        raise ProposalCompileError(
            "mutation.path must target an allowlisted field below /states"
        )
    states = controller.get("states")
    if not isinstance(states, dict):
        raise ProposalCompileError("parent controller has no states object")
    state_name = tokens[1]
    if state_name not in states:
        raise ProposalCompileError(
            f"mutation.path names unknown state {state_name!r}"
        )
    state = states[state_name]
    if not isinstance(state, dict):
        raise ProposalCompileError("existing state is malformed")

    if len(tokens) == 3 and tokens[2] in _STATE_MUTABLE_FIELDS:
        field = tokens[2]
        if field not in state:
            raise ProposalCompileError(f"mutation.path field {field!r} does not exist")
        return state, field

    if len(tokens) < 5 or tokens[2] != "transitions":
        raise ProposalCompileError(
            "mutation.path is not an allowlisted state or transition field"
        )
    transitions = state.get("transitions")
    if not isinstance(transitions, list):
        raise ProposalCompileError("existing transitions field is malformed")
    transition_index = _array_index(
        tokens[3], transitions, path=f"/states/{state_name}/transitions/{tokens[3]}"
    )
    transition = transitions[transition_index]
    if not isinstance(transition, dict):
        raise ProposalCompileError("existing transition is malformed")
    if len(tokens) == 5 and tokens[4] == "to":
        if "to" not in transition:
            raise ProposalCompileError("existing transition has no 'to' field")
        return transition, "to"
    if len(tokens) >= 6 and tokens[4] == "when":
        if "when" not in transition:
            raise ProposalCompileError("existing transition has no 'when' field")
        return _guard_target(
            transition["when"],
            tokens[5:],
            path=f"/states/{state_name}/transitions/{transition_index}/when",
        )
    raise ProposalCompileError(
        "mutation.path may replace only transition 'to' or a guard leaf field"
    )


def parse_thinker_response(raw_response: bytes) -> ThinkerProposal:
    """Parse exactly one strict JSON object from raw model-response bytes."""

    if not isinstance(raw_response, bytes):
        raise TypeError("raw_response must be exact bytes")
    if not raw_response:
        raise ProposalParseError("response is empty")
    if len(raw_response) > MAX_PROPOSAL_BYTES:
        raise ProposalParseError(
            f"response exceeds {MAX_PROPOSAL_BYTES} bytes"
        )
    try:
        text = raw_response.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProposalParseError("response must be valid UTF-8") from exc
    try:
        value = json.loads(
            text,
            object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=_reject_json_constant,
            parse_float=_strict_json_float,
        )
    except json.JSONDecodeError as exc:
        raise ProposalParseError(
            f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    except (_DuplicateKeyError, ValueError, RecursionError) as exc:
        raise ProposalParseError(f"invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ProposalParseError("response must be exactly one JSON object")

    if "proposal_kind" not in value:
        raise ProposalParseError("$: missing field 'proposal_kind'")
    proposal_kind = value.get("proposal_kind")
    if proposal_kind not in ("mutation", "seed"):
        raise ProposalParseError(
            "$.proposal_kind: must be exactly 'mutation' or 'seed'"
        )
    expected_fields = (
        _MUTATION_PROPOSAL_FIELDS
        if proposal_kind == "mutation"
        else _SEED_PROPOSAL_FIELDS
    )
    _require_exact_fields(value, expected_fields, path="$")
    protocol_version = value["protocol_version"]
    if type(protocol_version) is not int or protocol_version != PROTOCOL_VERSION:
        raise ProposalParseError(
            f"$.protocol_version: must be exactly {PROTOCOL_VERSION}"
        )
    request_id = value["request_id"]
    if not isinstance(request_id, str) or not REQUEST_ID_RE.fullmatch(request_id):
        raise ProposalParseError(
            f"$.request_id: must match {REQUEST_ID_RE.pattern!r}"
        )
    parent_hash = value["parent_controller_sha256"]
    if proposal_kind == "mutation":
        if not isinstance(parent_hash, str) or not SHA256_RE.fullmatch(parent_hash):
            raise ProposalParseError(
                "$.parent_controller_sha256: mutation proposals require 64 "
                "lowercase hexadecimal characters"
            )
    elif parent_hash is not None:
        raise ProposalParseError(
            "$.parent_controller_sha256: seed proposals require null"
        )

    raw_evidence_ids = value["evidence_record_ids"]
    if not isinstance(raw_evidence_ids, list):
        raise ProposalParseError("$.evidence_record_ids: must be an array")
    if len(raw_evidence_ids) > MAX_EVIDENCE_RECORDS:
        raise ProposalParseError(
            f"$.evidence_record_ids: may contain at most {MAX_EVIDENCE_RECORDS} IDs"
        )
    evidence_ids: list[str] = []
    for index, record_id in enumerate(raw_evidence_ids):
        if (
            not isinstance(record_id, str)
            or not record_id.strip()
            or len(record_id) > MAX_RECORD_ID_CHARS
        ):
            raise ProposalParseError(
                f"$.evidence_record_ids[{index}]: invalid record ID"
            )
        evidence_ids.append(record_id)
    if len(evidence_ids) != len(set(evidence_ids)):
        raise ProposalParseError("$.evidence_record_ids: IDs must be unique")

    hypothesis = _require_text(value["hypothesis"], path="$.hypothesis")
    predicted = value["predicted_effect"]
    if not isinstance(predicted, dict):
        raise ProposalParseError("$.predicted_effect: must be an object")
    _require_exact_fields(
        predicted, _PREDICTED_EFFECT_FIELDS, path="$.predicted_effect"
    )
    metric = predicted["metric"]
    if not isinstance(metric, str) or metric not in PREDICTION_METRICS:
        raise ProposalParseError(
            f"$.predicted_effect.metric: must be one of {sorted(PREDICTION_METRICS)!r}"
        )
    direction = predicted["direction"]
    if not isinstance(direction, str) or direction not in PREDICTION_DIRECTIONS:
        raise ProposalParseError(
            "$.predicted_effect.direction: must be 'increase' or 'decrease'"
        )
    mechanism = _require_text(
        predicted["mechanism"], path="$.predicted_effect.mechanism"
    )

    parsed_mutation: ReplacementMutation | None = None
    controller_json: str | None = None
    mutation = value["mutation"]
    if proposal_kind == "mutation":
        if not isinstance(mutation, dict):
            raise ProposalParseError("$.mutation: must be an object")
        _require_exact_fields(mutation, _MUTATION_FIELDS, path="$.mutation")
        if mutation["op"] != "replace":
            raise ProposalParseError("$.mutation.op: must be exactly 'replace'")
        pointer = mutation["path"]
        if not isinstance(pointer, str) or not pointer:
            raise ProposalParseError("$.mutation.path: must be a non-empty string")
        if len(pointer) > MAX_POINTER_CHARS:
            raise ProposalParseError(
                f"$.mutation.path: exceeds {MAX_POINTER_CHARS} characters"
            )
        try:
            parse_json_pointer(pointer)
            expected_json = canonical_json_bytes(mutation["expected"]).decode("utf-8")
            value_json = canonical_json_bytes(mutation["value"]).decode("utf-8")
        except ProposalCompileError as exc:
            raise ProposalParseError(f"$.mutation.path: {exc}") from exc
        except ThinkerProtocolError as exc:
            raise ProposalParseError(f"$.mutation: {exc}") from exc
        parsed_mutation = ReplacementMutation(
            op="replace",
            path=pointer,
            expected_json=expected_json,
            value_json=value_json,
        )
    else:
        if mutation is not None:
            raise ProposalParseError("$.mutation: seed proposals require null")
        controller = value["controller"]
        if not isinstance(controller, dict):
            raise ProposalParseError("$.controller: seed proposals require an object")
        try:
            controller_json = canonical_json_bytes(controller).decode("utf-8")
        except ThinkerProtocolError as exc:
            raise ProposalParseError(f"$.controller: {exc}") from exc

    return ThinkerProposal(
        protocol_version=PROTOCOL_VERSION,
        request_id=request_id,
        parent_controller_sha256=parent_hash,
        proposal_kind=proposal_kind,
        evidence_record_ids=tuple(evidence_ids),
        hypothesis=hypothesis,
        predicted_effect=PredictedEffect(
            metric=metric,
            direction=direction,  # type: ignore[arg-type]
            mechanism=mechanism,
        ),
        mutation=parsed_mutation,
        controller_json=controller_json,
    )


def _json_values_equal(left: Any, right: Any) -> bool:
    """Use canonical JSON equality, avoiding Python's ``True == 1`` quirk."""

    return canonical_json_bytes(left) == canonical_json_bytes(right)


def compile_thinker_response(
    raw_response: bytes,
    *,
    request: ThinkerRequest,
    candidate_controller_id: str,
) -> CompiledCandidate:
    """Verify and compile one raw response into a validated candidate."""

    candidate_id = _require_identifier(
        candidate_controller_id, label="candidate_controller_id"
    )
    proposal = parse_thinker_response(raw_response)
    if proposal.request_id != request.request_id:
        raise ProposalCompileError(
            "proposal request_id does not match the frozen thinker request"
        )
    requested_kind = "mutation" if request.parent is not None else "seed"
    if proposal.proposal_kind != requested_kind:
        raise ProposalCompileError(
            f"a {'parent' if request.parent is not None else 'parentless'} request "
            f"requires a {requested_kind} proposal"
        )
    if proposal.evidence_record_ids != request.evidence_record_ids:
        raise ProposalCompileError(
            "proposal evidence_record_ids must exactly match the selected IDs and order"
        )

    if request.parent is None:
        if proposal.parent_controller_sha256 is not None:
            raise ProposalCompileError("seed proposal parent hash must be null")
        candidate_data = deepcopy(proposal.controller)
        if not isinstance(candidate_data, dict):
            raise ProposalCompileError("seed proposal has no controller object")
    else:
        if proposal.parent_controller_sha256 != request.parent.sha256:
            raise ProposalCompileError(
                "proposal parent_controller_sha256 does not match the frozen parent"
            )
        mutation = proposal.mutation
        if mutation is None:
            raise ProposalCompileError("mutation proposal has no mutation object")
        parent_data = json.loads(request.parent.canonical_json)
        candidate_data = deepcopy(parent_data)
        container, key = resolve_mutation_target(candidate_data, mutation.path)
        actual = container[key]  # type: ignore[index]
        expected = mutation.expected
        replacement = mutation.value
        if not _json_values_equal(actual, expected):
            raise ProposalCompileError(
                "mutation.expected does not exactly equal the value at mutation.path"
            )
        if _json_values_equal(actual, replacement):
            raise ProposalCompileError("mutation.value must differ from the existing value")
        container[key] = deepcopy(replacement)  # type: ignore[index]

    # The model cannot select identity or smuggle a controller_id mutation.
    candidate_data["controller_id"] = candidate_id
    try:
        candidate = load_controller(candidate_data, allowed_features=STATE_FEATURES)
    except ControllerValidationError as exc:
        raise ProposalCompileError(
            f"mutated candidate fails authoritative controller validation: {exc}"
        ) from exc
    return CompiledCandidate(
        experiment_id=request.experiment_id,
        request_id=request.request_id,
        context_sha256=request.context_sha256,
        raw_response_sha256=sha256_bytes(raw_response),
        proposal=proposal,
        candidate=candidate,
    )


def compile_and_freeze_response(
    directory: str | Path,
    raw_response: bytes,
    *,
    request: ThinkerRequest,
    candidate_controller_id: str,
) -> CompiledCandidate:
    """Preserve raw bytes and accepted/rejected compilation without overwrite.

    The directory may already contain the files written by
    :func:`freeze_thinker_request`.  Response artifact names are preflighted;
    any existing one rejects the entire attempt before new bytes are written.
    Invalid responses still retain ``response.raw`` and a rejected
    ``compile-result.json``, then re-raise their protocol exception.
    """

    if not isinstance(raw_response, bytes):
        raise TypeError("raw_response must be exact bytes")
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    frozen_inputs = [
        target / PROMPT_FILENAME,
        target / CONTEXT_FILENAME,
        target / REQUEST_FILENAME,
    ]
    if any(path.exists() for path in frozen_inputs):
        loaded_request, _ = load_frozen_thinker_request(target)
        if loaded_request.canonical_context_bytes != request.canonical_context_bytes:
            raise RequestValidationError(
                "supplied request does not match the frozen request artifacts"
            )
    paths = {
        "raw": target / RAW_RESPONSE_FILENAME,
        "proposal": target / PROPOSAL_FILENAME,
        "candidate": target / CANDIDATE_FILENAME,
        "result": target / COMPILE_RESULT_FILENAME,
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing:
        raise ArtifactExistsError(
            f"refusing to overwrite thinker response artifacts: {existing!r}"
        )

    _write_new_bytes(paths["raw"], raw_response)
    try:
        compiled = compile_thinker_response(
            raw_response,
            request=request,
            candidate_controller_id=candidate_controller_id,
        )
    except ThinkerProtocolError as exc:
        rejected = {
            "protocol_version": PROTOCOL_VERSION,
            "status": "rejected",
            "experiment_id": request.experiment_id,
            "request_id": request.request_id,
            "context_sha256": request.context_sha256,
            "raw_response_sha256": sha256_bytes(raw_response),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        _write_new_bytes(paths["result"], canonical_json_bytes(rejected))
        raise

    _write_new_bytes(paths["proposal"], compiled.proposal.canonical_bytes)
    _write_new_bytes(
        paths["candidate"], compiled.candidate.canonical_json.encode("utf-8")
    )
    _write_new_bytes(paths["result"], canonical_json_bytes(compiled.result_dict()))
    return compiled
