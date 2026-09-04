"""Offline tests for the context-only FSM thinker protocol."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from qwop_llm.thinker_protocol import (
    ArtifactExistsError,
    CANDIDATE_FILENAME,
    COMPILE_RESULT_FILENAME,
    CONTEXT_CONDITION,
    CONTEXT_FILENAME,
    PROPOSAL_FILENAME,
    ProposalCompileError,
    ProposalParseError,
    RAW_RESPONSE_FILENAME,
    RequestValidationError,
    build_thinker_request,
    canonical_json_bytes,
    compile_and_freeze_response,
    compile_thinker_response,
    freeze_thinker_request,
    load_frozen_thinker_request,
    parse_json_pointer,
    parse_thinker_response,
)


ROOT = Path(__file__).parents[1]


def parent_controller() -> dict:
    return {
        "schema_version": 1,
        "controller_id": "parent-v1",
        "tick_ms": 100,
        "initial_state": "phase_a",
        "states": {
            "phase_a": {
                "keys": [],
                "min_ticks": 1,
                "max_ticks": 4,
                "transitions": [
                    {
                        "to": "phase_b",
                        "when": {
                            "all": [
                                {
                                    "feature": "pose.torso_angle",
                                    "op": ">",
                                    "value": 0.0,
                                },
                                {
                                    "not": {
                                        "feature": "pose.left_foot_ahead",
                                        "op": "==",
                                        "value": 1.0,
                                    }
                                },
                            ]
                        },
                    }
                ],
                "timeout_state": "phase_b",
            },
            "phase_b": {
                "keys": ["q"],
                "min_ticks": 1,
                "max_ticks": 3,
                "transitions": [],
                "timeout_state": "phase_a",
            },
        },
    }


def context_record(label: str) -> dict:
    return {
        "record_type": "evaluation",
        "prior_condition": CONTEXT_CONDITION,
        "attribution_eligible": True,
        "label": label,
        "result": {"net_distance_m": 0.0},
    }


def request_with_parent():
    return build_thinker_request(
        parent_controller(),
        experiment_id="experiment-001",
        request_id="request-001",
        evidence_records={
            "record-a": context_record("first"),
            "record-b": context_record("second"),
        },
        ordered_record_ids=("record-b", "record-a"),
    )


def mutation_proposal(request=None, **mutation_overrides) -> dict:
    request = request or request_with_parent()
    mutation = {
        "op": "replace",
        "path": "/states/phase_a/min_ticks",
        "expected": 1,
        "value": 2,
    }
    mutation.update(mutation_overrides)
    return {
        "protocol_version": 1,
        "request_id": request.request_id,
        "parent_controller_sha256": request.parent.sha256,
        "proposal_kind": "mutation",
        "evidence_record_ids": list(request.evidence_record_ids),
        "hypothesis": "Changing one duration should change a measured outcome.",
        "predicted_effect": {
            "metric": "net_distance_m",
            "direction": "increase",
            "mechanism": "The changed phase duration is the isolated variable.",
        },
        "mutation": mutation,
    }


def seed_controller() -> dict:
    return {
        "schema_version": 1,
        "controller_id": "model-selected-id-is-ignored",
        "tick_ms": 100,
        "initial_state": "first",
        "states": {
            "first": {
                "keys": [],
                "min_ticks": 1,
                "max_ticks": 2,
                "transitions": [],
                "timeout_state": "second",
            },
            "second": {
                "keys": ["w"],
                "min_ticks": 1,
                "max_ticks": 2,
                "transitions": [],
                "timeout_state": "first",
            },
        },
    }


def seed_proposal(request=None) -> dict:
    request = request or build_thinker_request(
        None, experiment_id="experiment-001", request_id="seed-request"
    )
    return {
        "protocol_version": 1,
        "request_id": request.request_id,
        "parent_controller_sha256": None,
        "proposal_kind": "seed",
        "evidence_record_ids": list(request.evidence_record_ids),
        "hypothesis": "A finite controller can establish a measurable baseline.",
        "predicted_effect": {
            "metric": "upright_survival_s",
            "direction": "increase",
            "mechanism": "The proposed phases create a testable local policy.",
        },
        "mutation": None,
        "controller": seed_controller(),
    }


def raw(value: dict) -> bytes:
    return json.dumps(value, allow_nan=False).encode("utf-8")


def test_build_request_is_canonical_ordered_and_detached_from_inputs():
    parent = parent_controller()
    records = {
        "record-a": context_record("first"),
        "record-b": context_record("second"),
        "not-selected": {
            "prior_condition": "prior_assisted",
            "secret": "must not appear",
        },
    }
    request = build_thinker_request(
        parent,
        experiment_id="experiment-001",
        request_id="request-001",
        evidence_records=records,
        ordered_record_ids=("record-b", "record-a"),
    )
    first_bytes = request.canonical_context_bytes
    first_hash = request.context_sha256

    parent["states"]["phase_a"]["min_ticks"] = 4
    records["record-b"]["label"] = "mutated after construction"

    context = json.loads(first_bytes)
    assert context["requested_proposal_kind"] == "mutation"
    assert context["experiment_id"] == "experiment-001"
    assert context["observation_contract"]["allowed_features"]
    assert context["observation_contract_sha256"] == hashlib.sha256(
        canonical_json_bytes(context["observation_contract"])
    ).hexdigest()
    controller_contract = context["controller_contract"]
    assert controller_contract["tick_semantics"]["order"][0].startswith(
        "if state_tick >= max_ticks"
    )
    assert controller_contract["semantic_limits"]["max_condition_depth"] == 4
    assert controller_contract["action_masks"] == [
        "qw", "qo", "qp", "q", "wo", "wp", "w", "op", "o", "p", ""
    ]
    assert context["history_selection"] == {
        "mode": "explicit_ordered_record_ids_v1",
        "ordered_record_ids": ["record-b", "record-a"],
        "excluded_conditions": ["prior_assisted", "unmarked"],
    }
    assert context["objective"] == {
        "primary": {"metric": "upright_survival_s", "direction": "increase"},
        "secondary": [
            {"metric": "distance_auc_m_s", "direction": "increase"},
            {"metric": "max_forward_distance_m", "direction": "increase"},
            {"metric": "net_distance_m", "direction": "increase"},
        ],
    }
    controller_contract = context["controller_contract"]
    assert controller_contract["schema_version"] == 1
    assert controller_contract["tick_ms"] == 100
    assert controller_contract["tick_semantics_version"]
    assert controller_contract["action_masks"][-1] == ""
    assert context["controller_contract_sha256"] == hashlib.sha256(
        canonical_json_bytes(controller_contract)
    ).hexdigest()
    assert [item["record_id"] for item in context["evidence_records"]] == [
        "record-b",
        "record-a",
    ]
    assert b"not-selected" not in first_bytes
    assert b"must not appear" not in first_bytes
    assert request.canonical_context_bytes == first_bytes
    assert request.context_sha256 == first_hash
    assert first_hash == hashlib.sha256(first_bytes).hexdigest()


@pytest.mark.parametrize("condition", [None, "prior_assisted", "context_only"])
def test_evidence_provenance_fails_closed(condition):
    record = {"result": {}}
    if condition is not None:
        record["prior_condition"] = condition
    with pytest.raises(RequestValidationError, match="not explicitly marked"):
        build_thinker_request(
            parent_controller(),
            experiment_id="experiment-001",
            request_id="request-001",
            evidence_records={"record-a": record},
            ordered_record_ids=("record-a",),
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("record_type", "thinker_request", "not a candidate or evaluation"),
        ("attribution_eligible", False, "not attribution-eligible"),
    ],
)
def test_evidence_requires_an_eligible_result_record(field, value, message):
    record = context_record("candidate")
    record[field] = value

    with pytest.raises(RequestValidationError, match=message):
        build_thinker_request(
            parent_controller(),
            experiment_id="experiment-001",
            request_id="request-001",
            evidence_records={"record-a": record},
            ordered_record_ids=("record-a",),
        )


def test_evidence_selection_rejects_missing_duplicate_and_implicit_string():
    with pytest.raises(RequestValidationError, match="was not supplied"):
        build_thinker_request(
            parent_controller(),
            experiment_id="experiment-001",
            request_id="request-001",
            ordered_record_ids=("missing",),
        )
    with pytest.raises(RequestValidationError, match="duplicates"):
        build_thinker_request(
            parent_controller(),
            experiment_id="experiment-001",
            request_id="request-001",
            evidence_records={"record-a": context_record("a")},
            ordered_record_ids=("record-a", "record-a"),
        )
    with pytest.raises(RequestValidationError, match="sequence"):
        build_thinker_request(
            parent_controller(),
            experiment_id="experiment-001",
            request_id="request-001",
            ordered_record_ids="record-a",
        )


def test_nested_prior_assisted_provenance_is_rejected():
    record = context_record("outer label is insufficient")
    record["parent"] = {"prior_condition": "prior_assisted"}
    with pytest.raises(RequestValidationError, match="parent.prior_condition"):
        build_thinker_request(
            parent_controller(),
            experiment_id="experiment-001",
            request_id="request-001",
            evidence_records={"record-a": record},
            ordered_record_ids=("record-a",),
        )


def test_parentless_request_explicitly_requests_seed():
    request = build_thinker_request(
        None, experiment_id="experiment-001", request_id="seed-request"
    )
    context = request.to_dict()
    assert request.parent is None
    assert context["requested_proposal_kind"] == "seed"
    assert context["parent_controller"] is None
    assert context["parent_controller_sha256"] is None


def test_parse_valid_mutation_response_and_canonical_round_trip():
    value = mutation_proposal()
    proposal = parse_thinker_response(raw(value))
    assert proposal.proposal_kind == "mutation"
    assert proposal.mutation.path == "/states/phase_a/min_ticks"
    assert proposal.mutation.expected == 1
    assert proposal.mutation.value == 2
    assert json.loads(proposal.canonical_bytes) == value


def test_parse_valid_seed_response():
    value = seed_proposal()
    proposal = parse_thinker_response(raw(value))
    assert proposal.proposal_kind == "seed"
    assert proposal.parent_controller_sha256 is None
    assert proposal.mutation is None
    assert proposal.controller == seed_controller()
    assert json.loads(proposal.canonical_bytes) == value


@pytest.mark.parametrize(
    "bad_raw,match",
    [
        (b"```json\n{}\n```", "invalid JSON"),
        (b"{} trailing", "invalid JSON"),
        (b"[]", "exactly one JSON object"),
        (b'{"proposal_kind":"mutation","proposal_kind":"seed"}', "duplicate"),
        (b'{"proposal_kind":"seed","number":NaN}', "non-finite"),
        (b'{"proposal_kind":"seed","number":1e9999}', "non-finite"),
        (b"\xff", "valid UTF-8"),
    ],
)
def test_parser_rejects_fences_prose_nonobjects_duplicates_and_nonfinite(
    bad_raw, match
):
    with pytest.raises(ProposalParseError, match=match):
        parse_thinker_response(bad_raw)


def test_parser_rejects_missing_and_unknown_fields_at_every_protocol_layer():
    base = mutation_proposal()
    del base["request_id"]
    with pytest.raises(ProposalParseError, match="missing fields"):
        parse_thinker_response(raw(base))

    base = mutation_proposal()
    base["commentary"] = "not allowed"
    with pytest.raises(ProposalParseError, match="unknown fields"):
        parse_thinker_response(raw(base))

    base = mutation_proposal()
    base["predicted_effect"]["confidence"] = 0.5
    with pytest.raises(ProposalParseError, match="unknown fields"):
        parse_thinker_response(raw(base))

    base = mutation_proposal()
    base["mutation"]["reason"] = "not allowed"
    with pytest.raises(ProposalParseError, match="unknown fields"):
        parse_thinker_response(raw(base))


def test_parser_rejects_wrong_discriminated_shapes():
    seed = seed_proposal()
    seed["parent_controller_sha256"] = "0" * 64
    with pytest.raises(ProposalParseError, match="require null"):
        parse_thinker_response(raw(seed))

    seed = seed_proposal()
    seed["mutation"] = {"op": "replace"}
    with pytest.raises(ProposalParseError, match="require null"):
        parse_thinker_response(raw(seed))

    mutation = mutation_proposal()
    mutation["controller"] = seed_controller()
    with pytest.raises(ProposalParseError, match="unknown fields"):
        parse_thinker_response(raw(mutation))


def test_json_pointer_decoding_is_strict():
    assert parse_json_pointer("/states/a~1b/value~0name") == (
        "states",
        "a/b",
        "value~name",
    )
    with pytest.raises(ProposalCompileError, match="invalid JSON Pointer escape"):
        parse_json_pointer("/states/bad~2name/keys")
    with pytest.raises(ProposalCompileError, match="non-root"):
        parse_json_pointer("")


@pytest.mark.parametrize(
    "path,expected,replacement,assertion",
    [
        ("/states/phase_a/keys", [], ["w"], lambda c: c.states["phase_a"].keys == ("w",)),
        ("/states/phase_a/min_ticks", 1, 2, lambda c: c.states["phase_a"].min_ticks == 2),
        ("/states/phase_a/max_ticks", 4, 5, lambda c: c.states["phase_a"].max_ticks == 5),
        (
            "/states/phase_a/timeout_state",
            "phase_b",
            "phase_a",
            lambda c: c.states["phase_a"].timeout_state == "phase_a",
        ),
        (
            "/states/phase_a/transitions/0/to",
            "phase_b",
            "phase_a",
            lambda c: c.states["phase_a"].transitions[0].to == "phase_a",
        ),
        (
            "/states/phase_a/transitions/0/when/all/0/feature",
            "pose.torso_angle",
            "pose.torso_vx",
            lambda c: "pose.torso_vx" in c.referenced_features,
        ),
        (
            "/states/phase_a/transitions/0/when/all/0/op",
            ">",
            ">=",
            lambda c: c.states["phase_a"].transitions[0].when.children[0].op == ">=",
        ),
        (
            "/states/phase_a/transitions/0/when/all/1/not/value",
            1.0,
            0.0,
            lambda c: c.states["phase_a"].transitions[0].when.children[1].children[0].value == 0.0,
        ),
    ],
)
def test_compile_permits_exactly_allowlisted_existing_replacements(
    path, expected, replacement, assertion
):
    request = request_with_parent()
    value = mutation_proposal(
        request,
        path=path,
        expected=expected,
        value=replacement,
    )
    compiled = compile_thinker_response(
        raw(value), request=request, candidate_controller_id="candidate-001"
    )
    assert compiled.candidate.controller_id == "candidate-001"
    assert assertion(compiled.candidate)
    assert request.parent.controller_id == "parent-v1"


def test_compile_rejects_wrong_request_parent_evidence_expected_and_noop():
    request = request_with_parent()

    value = mutation_proposal(request)
    value["request_id"] = "different-request"
    with pytest.raises(ProposalCompileError, match="request_id"):
        compile_thinker_response(raw(value), request=request, candidate_controller_id="c")

    value = mutation_proposal(request)
    value["parent_controller_sha256"] = "0" * 64
    with pytest.raises(ProposalCompileError, match="parent_controller_sha256"):
        compile_thinker_response(raw(value), request=request, candidate_controller_id="c")

    value = mutation_proposal(request)
    value["evidence_record_ids"].reverse()
    with pytest.raises(ProposalCompileError, match="selected IDs and order"):
        compile_thinker_response(raw(value), request=request, candidate_controller_id="c")

    value = mutation_proposal(request, expected=3)
    with pytest.raises(ProposalCompileError, match="expected"):
        compile_thinker_response(raw(value), request=request, candidate_controller_id="c")

    value = mutation_proposal(request, value=1)
    with pytest.raises(ProposalCompileError, match="must differ"):
        compile_thinker_response(raw(value), request=request, candidate_controller_id="c")


@pytest.mark.parametrize(
    "path",
    [
        "/controller_id",
        "/initial_state",
        "/states/phase_a/transitions",
        "/states/phase_a/transitions/0/when",
        "/states/phase_a/transitions/1/to",
        "/states/phase_a/transitions/00/to",
        "/states/missing/keys",
    ],
)
def test_compile_rejects_non_allowlisted_or_nonexisting_paths(path):
    request = request_with_parent()
    value = mutation_proposal(request, path=path)
    with pytest.raises(ProposalCompileError, match="mutation.path|array index|unknown state"):
        compile_thinker_response(
            raw(value), request=request, candidate_controller_id="candidate-001"
        )


def test_authoritative_controller_validation_rejects_bad_replacement():
    request = request_with_parent()
    value = mutation_proposal(request, value=9999)
    with pytest.raises(ProposalCompileError, match="authoritative controller validation"):
        compile_thinker_response(
            raw(value), request=request, candidate_controller_id="candidate-001"
        )


def test_parentless_seed_compiles_and_harness_assigns_controller_id():
    request = build_thinker_request(
        None, experiment_id="experiment-001", request_id="seed-request"
    )
    compiled = compile_thinker_response(
        raw(seed_proposal(request)),
        request=request,
        candidate_controller_id="candidate-seed-001",
    )
    assert compiled.proposal.proposal_kind == "seed"
    assert compiled.parent_controller_sha256 is None
    assert compiled.candidate.controller_id == "candidate-seed-001"
    assert set(compiled.candidate.states) == {"first", "second"}


def test_request_kind_and_proposal_kind_must_match():
    parent_request = request_with_parent()
    seed = seed_proposal(
        build_thinker_request(
            None,
            experiment_id="experiment-001",
            request_id=parent_request.request_id,
        )
    )
    with pytest.raises(ProposalCompileError, match="parent request requires"):
        compile_thinker_response(
            raw(seed), request=parent_request, candidate_controller_id="candidate-001"
        )

    seed_request = build_thinker_request(
        None, experiment_id="experiment-001", request_id="request-001"
    )
    mutation = mutation_proposal(parent_request)
    with pytest.raises(ProposalCompileError, match="parentless request requires"):
        compile_thinker_response(
            raw(mutation), request=seed_request, candidate_controller_id="candidate-001"
        )


def test_seed_controller_still_uses_authoritative_validator():
    request = build_thinker_request(
        None, experiment_id="experiment-001", request_id="seed-request"
    )
    value = seed_proposal(request)
    value["controller"]["states"]["first"]["keys"] = ["q", "o", "p"]
    with pytest.raises(ProposalCompileError, match="authoritative controller validation"):
        compile_thinker_response(
            raw(value), request=request, candidate_controller_id="candidate-seed"
        )


def test_freeze_request_preserves_exact_bytes_hashes_and_refuses_reuse(tmp_path):
    request = request_with_parent()
    prompt = tmp_path / "custom-prompt.txt"
    prompt.write_bytes(b"exact prompt bytes\n")
    artifact_dir = tmp_path / "request-artifacts"

    frozen = freeze_thinker_request(artifact_dir, request, prompt_path=prompt)
    assert frozen.prompt_path.read_bytes() == b"exact prompt bytes\n"
    assert frozen.context_path.read_bytes() == request.rendered_message_bytes
    assert frozen.context_sha256 == request.context_sha256
    envelope = json.loads(frozen.request_path.read_bytes())
    assert envelope["experiment_id"] == "experiment-001"
    assert envelope["messages"][0]["content"] == "exact prompt bytes\n"
    assert envelope["messages"][1]["content"] == request.canonical_context_bytes.decode()
    assert frozen.request_sha256 == hashlib.sha256(
        frozen.request_path.read_bytes()
    ).hexdigest()

    with pytest.raises(ArtifactExistsError, match="refusing to reuse"):
        freeze_thinker_request(artifact_dir, request, prompt_path=prompt)


def test_frozen_request_round_trip_and_tamper_detection(tmp_path):
    request = request_with_parent()
    artifact_dir = tmp_path / "round-trip"
    frozen = freeze_thinker_request(artifact_dir, request)

    loaded, metadata = load_frozen_thinker_request(artifact_dir)
    assert loaded.canonical_context_bytes == request.canonical_context_bytes
    assert loaded.context_sha256 == request.context_sha256
    assert metadata == frozen

    context = json.loads((artifact_dir / CONTEXT_FILENAME).read_bytes())
    context["objective"]["primary"]["direction"] = "decrease"
    (artifact_dir / CONTEXT_FILENAME).write_bytes(canonical_json_bytes(context))
    with pytest.raises(RequestValidationError, match="canonical reconstructed"):
        load_frozen_thinker_request(artifact_dir)


def test_compile_and_freeze_success_is_complete_and_never_overwrites(tmp_path):
    request = request_with_parent()
    artifact_dir = tmp_path / "artifacts"
    freeze_thinker_request(artifact_dir, request)
    response = raw(mutation_proposal(request))
    compiled = compile_and_freeze_response(
        artifact_dir,
        response,
        request=request,
        candidate_controller_id="candidate-001",
    )

    assert (artifact_dir / RAW_RESPONSE_FILENAME).read_bytes() == response
    assert json.loads((artifact_dir / PROPOSAL_FILENAME).read_bytes()) == mutation_proposal(request)
    assert (artifact_dir / CANDIDATE_FILENAME).read_bytes() == compiled.candidate.canonical_json.encode()
    result = json.loads((artifact_dir / COMPILE_RESULT_FILENAME).read_bytes())
    assert result["status"] == "accepted"
    assert result["candidate_controller_sha256"] == compiled.candidate.sha256

    with pytest.raises(ArtifactExistsError, match="refusing to overwrite"):
        compile_and_freeze_response(
            artifact_dir,
            response,
            request=request,
            candidate_controller_id="candidate-002",
        )
    assert (artifact_dir / RAW_RESPONSE_FILENAME).read_bytes() == response


def test_compile_refuses_request_that_differs_from_frozen_context(tmp_path):
    frozen_request = request_with_parent()
    artifact_dir = tmp_path / "frozen"
    freeze_thinker_request(artifact_dir, frozen_request)
    other_request = build_thinker_request(
        parent_controller(),
        experiment_id="experiment-002",
        request_id=frozen_request.request_id,
        evidence_records={
            "record-a": context_record("first"),
            "record-b": context_record("second"),
        },
        ordered_record_ids=("record-b", "record-a"),
    )
    with pytest.raises(RequestValidationError, match="does not match"):
        compile_and_freeze_response(
            artifact_dir,
            raw(mutation_proposal(other_request)),
            request=other_request,
            candidate_controller_id="candidate-001",
        )
    assert not (artifact_dir / RAW_RESPONSE_FILENAME).exists()


def test_compile_and_freeze_rejection_preserves_raw_and_result(tmp_path):
    request = request_with_parent()
    artifact_dir = tmp_path / "rejected"
    response = b"not json"
    with pytest.raises(ProposalParseError):
        compile_and_freeze_response(
            artifact_dir,
            response,
            request=request,
            candidate_controller_id="candidate-001",
        )
    assert (artifact_dir / RAW_RESPONSE_FILENAME).read_bytes() == response
    result = json.loads((artifact_dir / COMPILE_RESULT_FILENAME).read_bytes())
    assert result["status"] == "rejected"
    assert result["error_type"] == "ProposalParseError"
    assert not (artifact_dir / CANDIDATE_FILENAME).exists()
    assert not (artifact_dir / PROPOSAL_FILENAME).exists()


def test_checked_in_schema_and_prompt_are_neutral_protocol_artifacts():
    schema = json.loads(
        (ROOT / "schemas/thinker_proposal_v1.json").read_text(encoding="utf-8")
    )
    assert schema["$schema"].endswith("2020-12/schema")
    assert set(schema["$defs"]) >= {"mutationProposal", "seedProposal"}
    assert schema["$defs"]["mutation"]["additionalProperties"] is False

    prompt = (ROOT / "prompts/fsm_thinker_v1.txt").read_text(encoding="utf-8")
    lowered = prompt.lower()
    assert "return exactly one json object" in lowered
    assert "outside qwop knowledge" in lowered
    assert "oracle" not in lowered
    assert "alternat" not in lowered
