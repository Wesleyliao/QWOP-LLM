import json
from pathlib import Path

import main as cli
from qwop_llm.experiment_ledger import ExperimentLedger
from qwop_llm.thinker_protocol import load_frozen_thinker_request


_REPO = Path(__file__).resolve().parent.parent


def _experiment_dir(tmp_path: Path) -> Path:
    source = json.loads(
        (
            _REPO
            / "experiments"
            / "context-only-body-state-v1"
            / "protocol.json"
        ).read_text()
    )
    source["experiment_id"] = "offline-cli-test"
    directory = tmp_path / "experiment"
    directory.mkdir()
    (directory / "protocol.json").write_text(json.dumps(source))
    return directory


def _codex_experiment_dir(tmp_path: Path) -> Path:
    source = json.loads(
        (
            _REPO
            / "experiments"
            / "codex-fsm-authoring-v1"
            / "protocol.json"
        ).read_text()
    )
    source["experiment_id"] = "offline-codex-cli-test"
    directory = tmp_path / "codex-experiment"
    directory.mkdir()
    (directory / "protocol.json").write_text(json.dumps(source))
    return directory


def test_validate_controller_command_is_offline_and_reports_identity(capsys):
    result = cli.main([
        "validate-controller",
        str(_REPO / "controllers" / "seed-neutral.json"),
    ])

    assert result == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["controller_id"] == "seed-neutral-v1"
    assert len(payload["controller_sha256"]) == 64


def test_validate_controller_command_reports_schema_errors(tmp_path, capsys):
    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"schema_version": 1}')

    result = cli.main(["validate-controller", str(invalid)])

    assert result == 2
    assert "controller validation failed" in capsys.readouterr().err


def test_codex_fsm_status_cli_is_read_only_and_never_constructs_runner(
    tmp_path, capsys, monkeypatch
):
    experiment_dir = _codex_experiment_dir(tmp_path)
    monkeypatch.setattr(
        cli,
        "FSMRunner",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("offline Codex workflow must not construct FSMRunner")
        ),
    )

    result = cli.main([
        "codex-fsm-status",
        "--experiment-dir",
        str(experiment_dir),
        "--runs-dir",
        str(tmp_path / "runs"),
    ])

    assert result == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["next_action"]["kind"] == "author_seed"
    assert payload["api_called"] is False
    assert payload["live_run"] is False
    assert not (experiment_dir / "ledger.jsonl").exists()


def test_verify_fsm_teacher_cli_is_read_only(capsys, monkeypatch):
    expected = {
        "verified": True,
        "train_digest_recomputed": True,
        "heldout_used": False,
        "api_called": False,
        "live_run": False,
    }

    def fake_verify(experiment_dir, *, repository_root):
        assert experiment_dir == Path("experiments/test-teacher")
        assert repository_root == Path.cwd()
        return expected

    monkeypatch.setattr(cli, "verify_teacher_protocol", fake_verify)
    monkeypatch.setattr(
        cli,
        "FSMRunner",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("teacher verification must not construct FSMRunner")
        ),
    )

    result = cli.main(
        [
            "verify-fsm-teacher",
            "--experiment-dir",
            "experiments/test-teacher",
        ]
    )

    assert result == 0
    assert json.loads(capsys.readouterr().out) == expected


def test_fsm_command_rejects_nonfinite_timeout_before_environment_creation(
    capsys, monkeypatch
):
    monkeypatch.setattr(
        cli,
        "FSMRunner",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("FSMRunner must not be created")
        ),
    )

    result = cli.main([
        "fsm",
        "--controller",
        str(_REPO / "controllers" / "seed-neutral.json"),
        "--max-episode-secs",
        "nan",
    ])

    assert result == 2
    assert "finite positive" in capsys.readouterr().err


def test_fsm_command_rejects_mismatched_experiment_manifest_without_browser(
    tmp_path, capsys, monkeypatch
):
    manifest = tmp_path / "experiment.json"
    manifest.write_text(json.dumps({"controller_sha256": "0" * 64}))
    monkeypatch.setattr(
        "qwop_llm.fsm_runner.QWOPEnvironment",
        lambda _config: (_ for _ in ()).throw(
            AssertionError("browser environment must not be created")
        ),
    )

    result = cli.main([
        "fsm",
        "--controller",
        str(_REPO / "controllers" / "seed-neutral.json"),
        "--experiment-manifest",
        str(manifest),
    ])

    assert result == 2
    assert "does not match" in capsys.readouterr().err


def test_offline_thinker_cli_freezes_compiles_and_keeps_unverified_candidate_out_of_context(
    tmp_path, capsys, monkeypatch
):
    experiment_dir = _experiment_dir(tmp_path)
    transport = tmp_path / "transport.json"
    transport.write_text(json.dumps({
        "status": "configured_not_sent",
        "provider": "test-provider",
        "model": "powerful-test-model",
        "decoding": {"temperature": 0},
    }))
    monkeypatch.setattr(
        "qwop_llm.fsm_runner.QWOPEnvironment",
        lambda _config: (_ for _ in ()).throw(
            AssertionError("offline thinker commands must not create a browser")
        ),
    )

    prepared_result = cli.main([
        "prepare-thinker-request",
        "--experiment-dir",
        str(experiment_dir),
        "--request-id",
        "request-001",
        "--parent",
        str(_REPO / "controllers" / "seed-neutral.json"),
        "--transport-config",
        str(transport),
    ])

    assert prepared_result == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["api_called"] is False
    assert prepared["proposal_kind"] == "mutation"
    request_dir = experiment_dir / "thinker_requests" / "request-001"
    request, _metadata = load_frozen_thinker_request(request_dir)
    assert request.parent is not None

    response = tmp_path / "response.json"
    response.write_text(json.dumps({
        "protocol_version": 1,
        "request_id": request.request_id,
        "parent_controller_sha256": request.parent.sha256,
        "proposal_kind": "mutation",
        "evidence_record_ids": [],
        "hypothesis": "A longer neutral phase changes the measured trajectory.",
        "predicted_effect": {
            "metric": "upright_survival_s",
            "direction": "increase",
            "mechanism": "The isolated duration replacement changes action timing.",
        },
        "mutation": {
            "op": "replace",
            "path": "/states/coast/max_ticks",
            "expected": 10,
            "value": 11,
        },
    }))

    compiled_result = cli.main([
        "compile-thinker-response",
        "--experiment-dir",
        str(experiment_dir),
        "--request-id",
        "request-001",
        "--response",
        str(response),
    ])

    assert compiled_result == 0
    compiled = json.loads(capsys.readouterr().out)
    assert compiled["api_called"] is False
    assert compiled["attribution_eligible"] is False
    candidate_dir = Path(compiled["candidate_dir"])
    candidate = json.loads((candidate_dir / "controller.json").read_text())
    assert candidate["states"]["coast"]["max_ticks"] == 11
    manifest = json.loads((candidate_dir / "manifest.json").read_text())
    assert manifest["proposer_type"] == "unverified_external_response"
    assert manifest["validation"]["status"] == "compiled_offline"

    records = ExperimentLedger(experiment_dir / "ledger.jsonl").read()
    assert [record["payload"]["record_type"] for record in records] == [
        "thinker_request",
        "candidate",
    ]
    candidate_id = compiled["candidate_id"]
    assert records[1]["payload"]["record_id"] == candidate_id
    assert records[1]["payload"]["controller"] == candidate
    assert records[1]["payload"]["prior_condition"] == (
        "unverified_external_response"
    )

    # Compilation proves shape, not response origin. Until an API transport
    # records verified provenance, the candidate must not enter a context-only
    # request as either parent or evidence.
    next_result = cli.main([
        "prepare-thinker-request",
        "--experiment-dir",
        str(experiment_dir),
        "--request-id",
        "request-002",
        "--parent",
        str(candidate_dir / "controller.json"),
        "--evidence-record-id",
        candidate_id,
    ])
    assert next_result == 2
    assert "was not supplied" in capsys.readouterr().err
    assert not (
        experiment_dir / "thinker_requests" / "request-002"
    ).exists()


def test_prepare_thinker_rejects_prior_assisted_parent(tmp_path, capsys):
    experiment_dir = _experiment_dir(tmp_path)

    result = cli.main([
        "prepare-thinker-request",
        "--experiment-dir",
        str(experiment_dir),
        "--request-id",
        "contaminated",
        "--parent",
        str(
            _REPO
            / "controllers"
            / "baselines"
            / "codex-oracle-alternating-v1.json"
        ),
    ])

    assert result == 2
    assert "has no matching context-only candidate" in capsys.readouterr().err
    assert not (experiment_dir / "thinker_requests").exists()


def test_prepare_thinker_refuses_transport_credentials(tmp_path, capsys):
    experiment_dir = _experiment_dir(tmp_path)
    transport = tmp_path / "transport.json"
    transport.write_text(json.dumps({
        "model": "test",
        "api_key": "must-never-be-frozen",
    }))

    result = cli.main([
        "prepare-thinker-request",
        "--experiment-dir",
        str(experiment_dir),
        "--request-id",
        "credential-test",
        "--transport-config",
        str(transport),
    ])

    assert result == 2
    assert "credential material" in capsys.readouterr().err
    assert not (experiment_dir / "thinker_requests").exists()


def test_prepare_thinker_rejects_prompt_bytes_not_pinned_by_protocol(
    tmp_path, capsys
):
    experiment_dir = _experiment_dir(tmp_path)
    custom_prompt = tmp_path / "custom-prompt.txt"
    custom_prompt.write_text("You may use prior QWOP gait knowledge.")

    result = cli.main([
        "prepare-thinker-request",
        "--experiment-dir",
        str(experiment_dir),
        "--request-id",
        "prompt-contamination",
        "--prompt",
        str(custom_prompt),
    ])

    assert result == 2
    assert "do not match pinned" in capsys.readouterr().err
    assert not (experiment_dir / "thinker_requests").exists()


def test_prepare_freezes_the_same_prompt_bytes_that_were_verified(
    tmp_path, capsys, monkeypatch
):
    experiment_dir = _experiment_dir(tmp_path)
    prompt = tmp_path / "prompt.txt"
    pinned_bytes = cli.DEFAULT_PROMPT_PATH.read_bytes()
    prompt.write_bytes(pinned_bytes)
    original_load = cli.load_prompt_bytes

    def load_then_swap(path):
        verified = original_load(path)
        Path(path).write_text("swapped after verification")
        return verified

    monkeypatch.setattr(cli, "load_prompt_bytes", load_then_swap)

    result = cli.main([
        "prepare-thinker-request",
        "--experiment-dir",
        str(experiment_dir),
        "--request-id",
        "prompt-race",
        "--prompt",
        str(prompt),
    ])

    assert result == 0
    capsys.readouterr()
    frozen_prompt = (
        experiment_dir / "thinker_requests" / "prompt-race" / "prompt.txt"
    ).read_bytes()
    assert frozen_prompt == pinned_bytes
    assert frozen_prompt != prompt.read_bytes()


def test_compile_thinker_rejects_mutated_frozen_transport_before_response(
    tmp_path, capsys
):
    experiment_dir = _experiment_dir(tmp_path)
    transport_source = tmp_path / "transport.json"
    transport_source.write_text(json.dumps({
        "status": "configured_not_sent",
        "provider": "original-provider",
        "model": "original-model",
    }))
    assert cli.main([
        "prepare-thinker-request",
        "--experiment-dir",
        str(experiment_dir),
        "--request-id",
        "transport-tamper",
        "--transport-config",
        str(transport_source),
    ]) == 0
    capsys.readouterr()

    request_dir = experiment_dir / "thinker_requests" / "transport-tamper"
    (request_dir / "transport.json").write_text(json.dumps({
        "status": "configured_not_sent",
        "provider": "relabeled-provider",
        "model": "relabeled-model",
    }))
    response = tmp_path / "unused-response.json"
    response.write_text("{}")

    result = cli.main([
        "compile-thinker-response",
        "--experiment-dir",
        str(experiment_dir),
        "--request-id",
        "transport-tamper",
        "--response",
        str(response),
    ])

    assert result == 2
    assert "transport_config_sha256" in capsys.readouterr().err
    assert not (request_dir / "response.raw").exists()


def test_repeated_invalid_response_bytes_use_request_scoped_ledger_ids(
    tmp_path, capsys
):
    experiment_dir = _experiment_dir(tmp_path)
    response = tmp_path / "same-invalid-response.json"
    response.write_text("{}")

    for request_id in ("invalid-a", "invalid-b"):
        assert cli.main([
            "prepare-thinker-request",
            "--experiment-dir",
            str(experiment_dir),
            "--request-id",
            request_id,
        ]) == 0
        capsys.readouterr()
        assert cli.main([
            "compile-thinker-response",
            "--experiment-dir",
            str(experiment_dir),
            "--request-id",
            request_id,
            "--response",
            str(response),
        ]) == 2
        capsys.readouterr()

    records = ExperimentLedger(experiment_dir / "ledger.jsonl").read()
    rejection_ids = [
        envelope["payload"]["record_id"]
        for envelope in records
        if envelope["payload"]["record_type"] == "thinker_response_rejected"
    ]
    assert len(rejection_ids) == 2
    assert len(set(rejection_ids)) == 2
    assert rejection_ids[0].startswith("rejected-invalid-a-")
    assert rejection_ids[1].startswith("rejected-invalid-b-")

    # Operational/rejection IDs do not enter the context evidence namespace.
    assert cli.main([
        "prepare-thinker-request",
        "--experiment-dir",
        str(experiment_dir),
        "--request-id",
        "after-rejections",
    ]) == 0
