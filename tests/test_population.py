"""Offline population construction and immutable teacher binding."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from qwop_llm.config import ACTION_KEYS
from qwop_llm.population import (
    PopulationError,
    build_population,
    initialize_teacher_evidence,
    verify_teacher_protocol,
    write_population,
)


FEATURE = "pose.torso_vx"


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write_expert_run(root: Path) -> Path:
    run_dir = root / "expert"
    entries = []
    splits = {"train": [1], "validation": [2], "heldout": [3]}
    split_by_episode = {
        episode: split for split, episodes in splits.items() for episode in episodes
    }
    for episode in range(1, 4):
        directory = run_dir / "episodes" / f"{episode:04d}"
        directory.mkdir(parents=True)
        actions = [3, 3, 6, 6]
        events_raw = b"".join(
            (
                json.dumps(
                    {
                        "slot": slot,
                        "observation_phase": "pre_action",
                        "action_index": action,
                        "keys": ACTION_KEYS[action],
                        "features": {FEATURE: float(slot)},
                        "score_time": slot * 0.1,
                        "torso_x": float(slot),
                    },
                    allow_nan=False,
                    sort_keys=True,
                )
                + "\n"
            ).encode()
            for slot, action in enumerate(actions)
        )
        events_path = directory / "events.jsonl"
        events_path.write_bytes(events_raw)
        episode_raw = (
            json.dumps({"episode": episode, "ticks": 4}, sort_keys=True) + "\n"
        ).encode()
        episode_path = directory / "summary.json"
        episode_path.write_bytes(episode_raw)
        relative = Path("episodes") / f"{episode:04d}"
        entries.append(
            {
                "episode": episode,
                "split": split_by_episode[episode],
                "events_path": (relative / "events.jsonl").as_posix(),
                "events_sha256": _sha256(events_raw),
                "summary_path": (relative / "summary.json").as_posix(),
                "summary_sha256": _sha256(episode_raw),
            }
        )
    manifest_raw = (
        json.dumps(
            {
                "expert_manifest_version": 2,
                "condition": "external_rl_policy_demonstration_assisted",
                "attribution_eligible": False,
                "requested_episodes": 3,
                "split_by_episode": splits,
                "teacher": {
                    "checkpoint_original_path": (
                        "/legacy/models/Kuro_Acer_39hr_self30hr.zip"
                    ),
                    "checkpoint_sha256": "a" * 64,
                    "policy_kind": "acer",
                    "selection": "argmax_policy_logits",
                    "deterministic": True,
                },
            },
            sort_keys=True,
        )
        + "\n"
    ).encode()
    (run_dir / "expert_manifest.json").write_bytes(manifest_raw)
    top = {
        "expert_run_summary_version": 2,
        "status": "complete",
        "requested_episodes": 3,
        "completed_episodes": 3,
        "checkpoint_sha256": "a" * 64,
        "expert_manifest_sha256": _sha256(manifest_raw),
        "episodes": entries,
    }
    (run_dir / "expert_run_summary.json").write_text(
        json.dumps(top, allow_nan=False, sort_keys=True) + "\n"
    )
    return run_dir


def _write_teacher_protocol(root: Path, run_dir: Path, evidence_dir: Path) -> Path:
    experiment_dir = evidence_dir.parent
    evidence_path = evidence_dir / "evidence.json"
    digest_path = evidence_dir / "train_digest.json"
    summary_path = run_dir / "expert_run_summary.json"
    manifest_path = run_dir / "expert_manifest.json"
    protocol = {
        "protocol_version": 1,
        "experiment_id": "test-policy-distillation",
        "teacher_prior": {
            "condition": "external_rl_policy_demonstration_assisted",
            "attribution_eligible": False,
            "known_gait_prior": True,
            "policy": "Kuro_Acer_39hr_self30hr",
            "policy_kind": "acer",
            "selection": "argmax_policy_logits",
            "deterministic": True,
            "checkpoint_sha256": "a" * 64,
            "source_run_dir": run_dir.relative_to(root).as_posix(),
            "source_expert_run_summary_sha256": _sha256(summary_path.read_bytes()),
            "source_expert_manifest_sha256": _sha256(manifest_path.read_bytes()),
            "evidence_path": evidence_path.relative_to(root).as_posix(),
            "evidence_sha256": _sha256(evidence_path.read_bytes()),
            "train_digest_path": digest_path.relative_to(root).as_posix(),
            "train_digest_sha256": _sha256(digest_path.read_bytes()),
            "splits": {"train": [1], "validation": [2], "heldout": [3]},
        },
    }
    (experiment_dir / "protocol.json").write_text(json.dumps(protocol))
    return experiment_dir


def _controller(q_ticks: int, *, controller_id: str) -> dict:
    return {
        "schema_version": 1,
        "controller_id": controller_id,
        "tick_ms": 100,
        "initial_state": "q",
        "states": {
            "q": {
                "keys": ["q"],
                "min_ticks": 1,
                "max_ticks": q_ticks,
                "transitions": [],
                "timeout_state": "w",
            },
            "w": {
                "keys": ["w"],
                "min_ticks": 1,
                "max_ticks": 2,
                "transitions": [],
                "timeout_state": "q",
            },
        },
    }


def test_teacher_initialization_freezes_train_only_digest_and_hashes(tmp_path):
    run_dir = _write_expert_run(tmp_path)
    evidence_dir = tmp_path / "workspace" / "teacher"

    result = initialize_teacher_evidence(run_dir, evidence_dir)

    evidence = json.loads((evidence_dir / "evidence.json").read_text())
    digest = json.loads((evidence_dir / "train_digest.json").read_text())
    assert result["episodes"] == 3
    assert evidence["teacher_evidence_version"] == 2
    assert evidence["splits"] == {
        "train": [1],
        "validation": [2],
        "heldout": [3],
    }
    assert digest["episode_ids"] == [1]
    quantiles = digest["feature_quantiles"][FEATURE]
    assert quantiles["count"] == 4
    assert quantiles["min"] == 0.0
    assert quantiles["median"] == 1.5
    assert quantiles["max"] == 3.0
    assert result["live_run"] is False
    with pytest.raises(PopulationError, match="refusing to overwrite"):
        initialize_teacher_evidence(run_dir, evidence_dir)


def test_teacher_protocol_verifier_cross_checks_and_recomputes_digest(tmp_path):
    run_dir = _write_expert_run(tmp_path)
    evidence_dir = tmp_path / "experiments" / "test-policy-distillation" / "teacher"
    initialize_teacher_evidence(run_dir, evidence_dir)
    experiment_dir = _write_teacher_protocol(tmp_path, run_dir, evidence_dir)

    result = verify_teacher_protocol(experiment_dir, repository_root=tmp_path)

    assert result["verified"] is True
    assert result["verified_episode_count"] == 3
    assert result["verified_split_counts"] == {
        "train": 1,
        "validation": 1,
        "heldout": 1,
    }
    assert result["train_digest_recomputed"] is True
    assert result["heldout_integrity_checked"] is True
    assert result["heldout_used"] is False
    assert result["heldout_content_returned"] is False
    assert result["api_called"] is False
    assert result["live_run"] is False


def test_teacher_protocol_verifier_rejects_hash_and_path_substitution(tmp_path):
    run_dir = _write_expert_run(tmp_path)
    evidence_dir = tmp_path / "experiments" / "test-policy-distillation" / "teacher"
    initialize_teacher_evidence(run_dir, evidence_dir)
    experiment_dir = _write_teacher_protocol(tmp_path, run_dir, evidence_dir)
    protocol_path = experiment_dir / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    protocol["teacher_prior"]["train_digest_sha256"] = "0" * 64
    protocol_path.write_text(json.dumps(protocol))

    with pytest.raises(PopulationError, match="train digest SHA-256"):
        verify_teacher_protocol(experiment_dir, repository_root=tmp_path)

    protocol["teacher_prior"]["train_digest_sha256"] = _sha256(
        (evidence_dir / "train_digest.json").read_bytes()
    )
    protocol["teacher_prior"]["source_run_dir"] = "../outside"
    protocol_path.write_text(json.dumps(protocol))
    with pytest.raises(PopulationError, match="unsafe teacher_prior.source_run_dir"):
        verify_teacher_protocol(experiment_dir, repository_root=tmp_path)


def test_population_ranks_exact_authored_behavior_and_never_uses_heldout(tmp_path):
    run_dir = _write_expert_run(tmp_path)
    parent = _controller(3, controller_id="parent")
    authored = _controller(2, controller_id="authored")

    population = build_population(
        parent,
        run_dir,
        [authored],
        include_timing_perturbations=True,
    )

    assert population["candidate_count"] > 2
    assert population["heldout_used"] is False
    best = population["candidates"][0]
    assert best["source"] == "codex_authored_01"
    assert best["scores"]["validation"]["accuracy"] == 1.0
    assert set(best["scores"]) == {"train", "validation"}
    # A duplicate with a different controller_id is one behavior, not a new
    # source of evidence.
    assert sum(
        record["behavior_sha256"] == best["behavior_sha256"]
        for record in population["candidates"]
    ) == 1
    assert any(
        record["source"].startswith(
            "deterministic_timing_perturbation_of_codex_authored_01_"
        )
        for record in population["candidates"]
    )

    frozen = write_population(population, tmp_path / "population")
    report = json.loads(Path(frozen["report_path"]).read_text())
    assert report["heldout_used"] is False
    assert "controller" not in report["candidates"][0]
    assert Path(frozen["best_candidate_path"]).is_file()
    with pytest.raises(PopulationError, match="refusing to overwrite"):
        write_population(population, tmp_path / "population")

    with pytest.raises(PopulationError, match="pinned teacher"):
        build_population(
            parent,
            run_dir,
            [authored],
            expected_expert_run_summary_sha256="0" * 64,
        )
