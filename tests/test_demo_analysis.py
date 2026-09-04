"""Offline expert-demonstration verification, digest, and FSM scoring."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from qwop_llm.config import ACTION_KEYS
from qwop_llm.demo_analysis import (
    DemoAnalysisError,
    build_demonstration_digest,
    generate_open_loop_lasso_candidates,
    generate_timing_perturbations,
    load_expert_run,
    score_controller_on_teacher_states,
)
from qwop_llm.fsm import canonical_json, validate_controller
from qwop_llm.state_features import STATE_FEATURES


FEATURE = "pose.torso_vx"


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write_run(
    root: Path,
    episodes: list[list[int]],
    *,
    status: str = "complete",
) -> Path:
    run_dir = root / "expert-run"
    entries: list[dict] = []
    for episode_number, actions in enumerate(episodes, start=1):
        episode_dir = run_dir / "episodes" / f"{episode_number:04d}"
        episode_dir.mkdir(parents=True)
        lines: list[bytes] = []
        for slot, action in enumerate(actions):
            event = {
                "slot": slot,
                "observation_phase": "pre_action",
                "action_index": action,
                "keys": ACTION_KEYS[action],
                "features": {FEATURE: float(episode_number * 10 + slot)},
                "score_time": slot * 0.1,
                "torso_x": episode_number + slot * 0.25,
            }
            lines.append(
                json.dumps(event, allow_nan=False, sort_keys=True).encode("utf-8")
                + b"\n"
            )
        events_raw = b"".join(lines)
        events_path = episode_dir / "events.jsonl"
        events_path.write_bytes(events_raw)

        episode_summary = {
            "episode": episode_number,
            "ticks": len(actions),
        }
        summary_raw = (
            json.dumps(episode_summary, allow_nan=False, sort_keys=True) + "\n"
        ).encode("utf-8")
        summary_path = episode_dir / "summary.json"
        summary_path.write_bytes(summary_raw)
        relative = Path("episodes") / f"{episode_number:04d}"
        entries.append(
            {
                "episode": episode_number,
                "events_path": (relative / "events.jsonl").as_posix(),
                "events_sha256": _sha256(events_raw),
                "summary_path": (relative / "summary.json").as_posix(),
                "summary_sha256": _sha256(summary_raw),
            }
        )

    top = {
        "status": status,
        "requested_episodes": len(episodes),
        "completed_episodes": len(episodes),
        "episodes": entries,
    }
    (run_dir / "expert_run_summary.json").write_text(
        json.dumps(top, allow_nan=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return run_dir


def _alternating_controller(*, q_ticks: int = 2, w_ticks: int = 2) -> dict:
    return {
        "schema_version": 1,
        "controller_id": "alternating",
        "tick_ms": 100,
        "initial_state": "drive_q",
        "states": {
            "drive_q": {
                "keys": ["q"],
                "min_ticks": 1,
                "max_ticks": q_ticks,
                "transitions": [],
                "timeout_state": "drive_w",
            },
            "drive_w": {
                "keys": ["w"],
                "min_ticks": 1,
                "max_ticks": w_ticks,
                "transitions": [],
                "timeout_state": "drive_q",
            },
        },
    }


def _constant_q_controller() -> dict:
    return {
        "schema_version": 1,
        "controller_id": "constant-q",
        "tick_ms": 100,
        "initial_state": "drive",
        "states": {
            "drive": {
                "keys": ["q"],
                "min_ticks": 1,
                "max_ticks": 100,
                "transitions": [],
                "timeout_state": "drive",
            }
        },
    }


def test_load_and_digest_uses_fixed_twelve_episode_split(tmp_path: Path):
    run_dir = _write_run(tmp_path, [[2, 2, 4, 4, 0] for _ in range(12)])

    run = load_expert_run(run_dir)
    digest = build_demonstration_digest(run)

    assert run.splits == {
        "train": tuple(range(1, 9)),
        "validation": (9, 10),
        "heldout": (11, 12),
    }
    assert digest["requested_split"] == "train"
    assert digest["digest_version"] == 2
    assert digest["episode_ids"] == list(range(1, 9))
    assert digest["tick_count"] == 40
    assert digest["action_ticks"] == {"0": 8, "2": 16, "4": 16}
    assert digest["action_transitions"] == {"2->4": 8, "4->0": 8}
    assert digest["dwell_ticks"]["2"]["median"] == 2.0
    assert digest["dwell_ticks"]["4"]["q90"] == 2.0
    assert digest["feature_quantiles"][FEATURE]["count"] == 40
    assert digest["action_feature_quantiles"]["2"]["keys"] == "qp"
    assert digest["guard_hints"]["2->4"]["positive_switch_samples"] == 8
    assert digest["guard_hints"]["2->4"]["rules"][0]["feature"] == FEATURE
    assert digest["episode_rle"][0]["segments"] == [
        {"action_index": 2, "keys": "qp", "start_slot": 0, "length_ticks": 2},
        {"action_index": 4, "keys": "wo", "start_slot": 2, "length_ticks": 2},
        {"action_index": 0, "keys": "qw", "start_slot": 4, "length_ticks": 1},
    ]


def test_small_corpus_split_is_deterministic_and_disjoint(tmp_path: Path):
    run = load_expert_run(_write_run(tmp_path, [[3], [3], [3]]))

    assert run.splits == {"train": (1,), "validation": (2,), "heldout": (3,)}
    assert build_demonstration_digest(run, split="validation")["episode_ids"] == [2]


def test_loader_rejects_incomplete_hash_tamper_and_unsafe_paths(tmp_path: Path):
    incomplete = _write_run(tmp_path / "incomplete", [[3]], status="interrupted")
    with pytest.raises(DemoAnalysisError, match="not complete"):
        load_expert_run(incomplete)

    tampered = _write_run(tmp_path / "tampered", [[3]])
    (tampered / "episodes/0001/events.jsonl").write_text("{}\n")
    with pytest.raises(DemoAnalysisError, match="events SHA-256 mismatch"):
        load_expert_run(tampered)

    unsafe = _write_run(tmp_path / "unsafe", [[3]])
    top_path = unsafe / "expert_run_summary.json"
    top = json.loads(top_path.read_text())
    top["episodes"][0]["events_path"] = "../outside.jsonl"
    top_path.write_text(json.dumps(top))
    with pytest.raises(DemoAnalysisError, match="unsafe .*events_path"):
        load_expert_run(unsafe)


def test_loader_rejects_duplicate_json_keys_and_action_mask_mismatch(tmp_path: Path):
    duplicate = _write_run(tmp_path / "duplicate", [[3]])
    events = duplicate / "episodes/0001/events.jsonl"
    raw = (
        b'{"slot":0,"action_index":3,"action_index":4,"keys":"q",'
        b'"features":{"pose.torso_vx":1},"score_time":0,"torso_x":0}\n'
    )
    events.write_bytes(raw)
    top_path = duplicate / "expert_run_summary.json"
    top = json.loads(top_path.read_text())
    top["episodes"][0]["events_sha256"] = _sha256(raw)
    top_path.write_text(json.dumps(top))
    with pytest.raises(DemoAnalysisError, match="duplicate object key 'action_index'"):
        load_expert_run(duplicate)

    mismatch = _write_run(tmp_path / "mismatch", [[3]])
    mismatch_events = mismatch / "episodes/0001/events.jsonl"
    event = json.loads(mismatch_events.read_text())
    event["keys"] = "w"
    mismatch_raw = (json.dumps(event) + "\n").encode()
    mismatch_events.write_bytes(mismatch_raw)
    mismatch_top_path = mismatch / "expert_run_summary.json"
    mismatch_top = json.loads(mismatch_top_path.read_text())
    mismatch_top["episodes"][0]["events_sha256"] = _sha256(mismatch_raw)
    mismatch_top_path.write_text(json.dumps(mismatch_top))
    with pytest.raises(DemoAnalysisError, match="key mask does not match"):
        load_expert_run(mismatch)


def test_loader_rejects_symlink_artifact(tmp_path: Path):
    run_dir = _write_run(tmp_path, [[3]])
    events = run_dir / "episodes/0001/events.jsonl"
    target = tmp_path / "events-target.jsonl"
    events.replace(target)
    events.symlink_to(target)

    with pytest.raises(DemoAnalysisError, match="symlink"):
        load_expert_run(run_dir)


def test_counterfactual_scoring_exactly_matches_teacher_and_reports_coverage(
    tmp_path: Path,
):
    run = load_expert_run(_write_run(tmp_path, [[3, 3, 6, 6]] * 3))

    score = score_controller_on_teacher_states(_alternating_controller(), run)

    assert score["environment_performance_claim"] is False
    assert score["episode_ids"] == [3]
    assert score["accuracy"] == 1.0
    assert score["macro_f1"] == 1.0
    assert score["switches"] == {
        "teacher": 1,
        "predicted": 1,
        "matched": 1,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    }
    assert score["segment_duration_mae_ticks"] == 0.0
    assert score["state_coverage"]["ticks"] == {"drive_q": 2, "drive_w": 2}
    assert score["state_coverage"]["fraction"] == 1.0
    assert score["edge_coverage"]["counts"] == {"timeout:drive_q->drive_w": 1}
    assert score["edge_coverage"]["fraction"] == 0.5


def test_counterfactual_scoring_mismatch_metrics_are_well_defined(tmp_path: Path):
    run = load_expert_run(_write_run(tmp_path, [[3, 3, 6, 6]] * 3))

    score = score_controller_on_teacher_states(_constant_q_controller(), run)

    assert score["accuracy"] == 0.5
    assert score["macro_f1"] == pytest.approx(1.0 / 3.0)
    assert score["per_action"]["3"]["f1"] == pytest.approx(2.0 / 3.0)
    assert score["per_action"]["6"]["f1"] == 0.0
    assert score["switches"]["teacher"] == 1
    assert score["switches"]["predicted"] == 0
    assert score["switches"]["f1"] == 0.0
    assert score["segment_duration_mae_ticks"] == 2.0


def test_switch_matching_accepts_one_tick_offset_but_requires_same_edge(tmp_path: Path):
    run = load_expert_run(_write_run(tmp_path, [[3, 3, 6]] * 3))
    early_switch = _alternating_controller(q_ticks=1, w_ticks=100)

    tolerant = score_controller_on_teacher_states(
        early_switch, run, switch_tolerance_ticks=1
    )
    exact = score_controller_on_teacher_states(
        early_switch, run, switch_tolerance_ticks=0
    )

    assert tolerant["switches"]["matched"] == 1
    assert tolerant["switches"]["f1"] == 1.0
    assert exact["switches"]["matched"] == 0
    assert exact["switches"]["f1"] == 0.0


def test_timing_perturbations_are_unique_valid_and_change_one_coordinate():
    parent = _alternating_controller()

    candidates = generate_timing_perturbations(parent)

    assert len(candidates) == 6
    assert len({canonical_json(candidate) for candidate in candidates}) == 6
    for candidate in candidates:
        validate_controller(candidate, allowed_features=STATE_FEATURES)
        differences = []
        for state_name in parent["states"]:
            for field in ("min_ticks", "max_ticks"):
                if candidate["states"][state_name][field] != parent["states"][state_name][field]:
                    differences.append((state_name, field))
        assert len(differences) == 1
        assert candidate["controller_id"] == parent["controller_id"]


def test_timing_perturbations_skip_invalid_boundaries_and_honor_cap():
    parent = _constant_q_controller()
    parent["states"]["drive"]["max_ticks"] = 1

    candidates = generate_timing_perturbations(parent)

    assert len(candidates) == 1
    assert candidates[0]["states"]["drive"]["max_ticks"] == 2
    assert len(
        generate_timing_perturbations(
            _alternating_controller(), max_candidates=2
        )
    ) == 2
    with pytest.raises(DemoAnalysisError, match="nonzero integer"):
        generate_timing_perturbations(parent, deltas=(0,))


def test_open_loop_lassos_use_train_only_and_are_schema_valid(tmp_path: Path):
    run = load_expert_run(
        _write_run(
            tmp_path,
            [
                [3, 3, 6, 6, 8, 8],
                [2, 2, 4, 4],
                [0, 0, 1, 1],
            ],
        )
    )

    candidates = generate_open_loop_lasso_candidates(
        run,
        max_candidates=8,
        state_budgets=(2, 3),
    )

    assert candidates
    # The three-episode split reserves episodes 2 and 3; only episode 1 may
    # seed generated controller identities or actions.
    assert all("e0001" in candidate["controller_id"] for candidate in candidates)
    assert all(len(candidate["states"]) <= 3 for candidate in candidates)
    assert all(
        {tuple(state["keys"]) for state in candidate["states"].values()}
        <= {("q",), ("w",), ("o",)}
        for candidate in candidates
    )
    for candidate in candidates:
        validate_controller(candidate, allowed_features=STATE_FEATURES)
