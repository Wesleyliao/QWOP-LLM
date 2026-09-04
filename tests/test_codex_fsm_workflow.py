"""Offline tests for the persistent Codex -> run -> improve FSM loop."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import json
from pathlib import Path
from statistics import median

import pytest

from qwop_llm.codex_fsm_workflow import (
    CodexFSMWorkflowError,
    ingest_run,
    register_candidate,
    workspace_status,
)
from qwop_llm.experiment_ledger import ExperimentLedger
from qwop_llm.config import ACTION_KEYS, Config
from qwop_llm.environment import GameState
from qwop_llm.fsm import FSMController, load_controller
from qwop_llm.fsm_runner import FSMRunner
from qwop_llm.provenance import (
    canonical_sha256,
    collect_fsm_execution_provenance,
    sha256_bytes,
)
from qwop_llm.state_features import STATE_FEATURES


_REPO = Path(__file__).resolve().parent.parent


class _FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.now += max(0.0, delay)


class _OfflineEnvironment:
    def __init__(self, features: dict[str, float]):
        self.slot = 0
        self.features = features

    def reset(self) -> None:
        self.slot = 0

    def read_state(self) -> GameState:
        torso_x = 2.5 + self.slot * 0.1
        torso_y = -1.0
        features = {
            **self.features,
            "torso.x": torso_x,
            "torso.y": torso_y,
        }
        return GameState(
            score=float(self.slot),
            score_time=self.slot * 0.1,
            torso_x=torso_x,
            torso_y=torso_y,
            done=self.slot >= 2,
            timed_out=False,
            features=features,
        )

    def set_action(self, action_index: int):
        self.slot += 1
        return set(ACTION_KEYS[action_index])

    def capture_frame(self):
        raise AssertionError("authoring runs disable per-tick frames")

    def release_all_keys(self) -> None:
        pass

    def close(self) -> None:
        pass

    @property
    def browser_provenance(self) -> dict[str, str]:
        return {
            "browser_name": "offline-fake",
            "browser_version": "1",
            "driver_version": "1",
            "platform_name": "test",
        }


def _workspace(tmp_path: Path) -> tuple[Path, Path]:
    experiment_dir = tmp_path / "experiments" / "codex-fsm-authoring-v1"
    experiment_dir.mkdir(parents=True)
    protocol = json.loads(
        (
            _REPO
            / "experiments"
            / "codex-fsm-authoring-v1"
            / "protocol.json"
        ).read_text()
    )
    protocol["experiment_id"] = "test-codex-fsm-authoring-v1"
    (experiment_dir / "protocol.json").write_text(json.dumps(protocol))
    runs_dir = tmp_path / "runs"
    return experiment_dir, runs_dir


def _controller(path: Path, *, keys: list[str] | None = None, max_ticks: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema_version": 1,
        "controller_id": "draft-identity-is-replaced",
        "tick_ms": 100,
        "initial_state": "drive",
        "states": {
            "drive": {
                "keys": keys or [],
                "min_ticks": 1,
                "max_ticks": max_ticks,
                "transitions": [],
                "timeout_state": "drive",
            }
        },
    }))


def _stub_provenance(monkeypatch) -> None:
    monkeypatch.setattr(
        "qwop_llm.codex_fsm_workflow.collect_source_provenance",
        lambda _root: {
            "runtime_bundle_sha256": "a" * 64,
            "game_bundle_sha256": "b" * 64,
            "git": {"commit": None, "dirty": True},
        },
    )


def _register_seed(
    tmp_path: Path, experiment_dir: Path, monkeypatch
) -> dict:
    _stub_provenance(monkeypatch)
    draft = tmp_path / "seed.json"
    draft.write_bytes(
        (
            _REPO
            / "controllers"
            / "baselines"
            / "codex-oracle-alternating-v1.json"
        ).read_bytes()
    )
    return register_candidate(
        draft,
        experiment_dir=experiment_dir,
        hypothesis="A bounded neutral seed establishes the first measured trajectory.",
        predicted_metric="net_distance_m",
        predicted_direction="unknown",
        mechanism="It supplies a deterministic bootstrap rather than a performance claim.",
        now=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _candidate_payload(experiment_dir: Path, candidate_id: str) -> dict:
    return next(
        record["payload"]
        for record in ExperimentLedger(experiment_dir / "ledger.jsonl").read()
        if record["payload"].get("candidate_id") == candidate_id
        and record["payload"].get("record_type") == "candidate"
    )


def _make_complete_run(
    experiment_dir: Path,
    runs_dir: Path,
    candidate_id: str,
    *,
    metric_rows: list[tuple[float, float, float, float]],
    run_name: str = "synthetic-fsm-run",
    status: str = "complete",
    runtime_hash: str = "c" * 64,
) -> Path:
    candidate = _candidate_payload(experiment_dir, candidate_id)
    candidate_dir = experiment_dir / "candidates" / candidate_id
    controller_bytes = (candidate_dir / "controller.json").read_bytes()
    controller_spec = load_controller(
        candidate_dir / "controller.json", allowed_features=STATE_FEATURES
    )
    candidate_manifest = json.loads((candidate_dir / "manifest.json").read_text())
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True)
    (run_dir / "controller.json").write_bytes(controller_bytes)
    (run_dir / "experiment_manifest.json").write_text(
        json.dumps(candidate_manifest, sort_keys=True)
    )
    execution = collect_fsm_execution_provenance(_REPO)
    execution_files = execution["fsm_execution_files"]
    runtime_files = dict(execution_files)
    for source_relative in runtime_files:
        snapshot_file = run_dir / "source_snapshot" / source_relative
        snapshot_file.parent.mkdir(parents=True, exist_ok=True)
        snapshot_file.write_bytes((_REPO / source_relative).read_bytes())
    execution_protocol = {
        "version": 1,
        "tick_ms": 100,
        "tick_overrun_tolerance_ms": 25.0,
        "max_episode_secs": 30,
        "frames": "disabled",
        "browser_mode": "visible",
        "browser": {
            "browser_name": "synthetic",
            "browser_version": "1",
            "driver_version": "1",
            "platform_name": "test",
        },
    }
    (run_dir / "controller_manifest.json").write_text(json.dumps({
        "controller_id": candidate_id,
        "controller_sha256": candidate["controller_sha256"],
        "schema_version": 1,
        "tick_ms": 100,
        "experiment_manifest": {
            "present": True,
            "sha256": canonical_sha256(candidate_manifest),
            "path": "experiment_manifest.json",
        },
        "source": {
            "runtime_files": runtime_files,
            "runtime_bundle_sha256": canonical_sha256(runtime_files),
            "fsm_execution_files": execution_files,
            "fsm_execution_bundle_sha256": canonical_sha256(execution_files),
            "game_bundle_sha256": sha256_bytes(
                f"synthetic-game-{runtime_hash}".encode()
            ),
            "python": {"version": "synthetic", "platform": "test"},
            "packages": {"Pillow": "test", "selenium": "test"},
        },
        "execution_protocol": execution_protocol,
        "source_snapshot_path": "source_snapshot",
    }))

    episode_index = []
    for episode, (net, maximum, auc, survival) in enumerate(metric_rows, start=1):
        episode_dir = run_dir / "episodes" / f"{episode:04d}"
        episode_dir.mkdir(parents=True)
        expected_auc = survival / 4.0 * (2.0 * maximum + net)
        assert auc == pytest.approx(expected_auc)
        trajectory = [(0.0, 0.0), (maximum, survival / 2.0)]
        controller = FSMController(controller_spec)
        base_replay_features = {
            feature: 0.0 for feature in controller_spec.referenced_features
        }
        events = []
        for slot, (torso_x, score_time) in enumerate(trajectory):
            replay_features = {
                **base_replay_features,
                "torso.x": torso_x,
                "torso.y": -1.0,
            }
            decision = controller.step(replay_features)
            action_applied_t_ms = slot * controller_spec.tick_ms
            events.append({
                "slot": slot,
                "source": "fsm",
                "observation_phase": "pre_action",
                "features": replay_features,
                "torso_x": torso_x,
                "torso_y": -1.0,
                "score_time": score_time,
                "t_ms": action_applied_t_ms,
                "scheduled_action_start_ms": slot * controller_spec.tick_ms,
                "scheduled_action_end_ms": (slot + 1) * controller_spec.tick_ms,
                "schedule_lateness_ms": 0.0,
                "action_applied_t_ms": action_applied_t_ms,
                "action_interval_ms": (
                    None if slot == 0 else controller_spec.tick_ms
                ),
                "controller_id": candidate_id,
                "controller_sha256": candidate["controller_sha256"],
                "action_index": decision.action_index,
                "requested_keys": "".join(decision.keys),
                "keys": "".join(decision.keys),
                "controller_state": decision.state_name,
                "controller_state_tick": decision.state_tick,
                "controller_total_tick": decision.total_tick,
                "controller_cycle_count": decision.cycle_count,
                "controller_transition": (
                    decision.transition.to_dict() if decision.transition else None
                ),
            })
        events_bytes = b"".join(
            json.dumps(event, sort_keys=True).encode() + b"\n" for event in events
        )
        events_path = episode_dir / "events.jsonl"
        events_path.write_bytes(events_bytes)
        state_ticks: dict[str, int] = {}
        transition_edges: dict[str, int] = {}
        for event in events:
            state = event["controller_state"]
            state_ticks[state] = state_ticks.get(state, 0) + 1
            transition = event["controller_transition"]
            if transition:
                edge = (
                    f"{transition['kind']}:"
                    f"{transition['from_state']}->{transition['to_state']}"
                )
                transition_edges[edge] = transition_edges.get(edge, 0) + 1
        summary = {
            "episode": episode,
            "ticks": 2,
            "controller_sha256": candidate["controller_sha256"],
            "controller_tick_fraction": 1.0,
            "controller_state_ticks": state_ticks,
            "controller_transition_edges": transition_edges,
            "net_distance_m": net,
            "max_forward_distance_m": maximum,
            "distance_auc_m_s": auc,
            "upright_survival_s": survival,
            "terminal_reason": "game_over",
            "terminal_observation": {
                "observation_phase": "post_action_terminal",
                "previous_controller_state": events[-1]["controller_state"],
                "previous_keys": events[-1]["keys"],
                "torso_x": net,
                "torso_y": -1.0,
                "score_time": survival,
                "done": True,
                "timed_out": False,
                "result_of_slot": 1,
                "scheduled_observation_t_ms": 200,
                "observation_t_ms": 200.0,
                "schedule_lateness_ms": 0.0,
                "previous_action_hold_ms": 100.0,
                "features": {
                    **base_replay_features,
                    "torso.x": net,
                    "torso.y": -1.0,
                },
            },
            "tick_overruns": 0,
            "tick_overrun_tolerance_ms": 25.0,
            "max_schedule_lateness_ms": 0.0,
            "p95_schedule_lateness_ms": 0.0,
            "max_action_interval_error_ms": 0.0,
            "p95_action_interval_error_ms": 0.0,
        }
        summary_path = episode_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, sort_keys=True))
        episode_index.append({
            "episode": episode,
            "summary_path": f"episodes/{episode:04d}/summary.json",
            "summary_sha256": sha256_bytes(summary_path.read_bytes()),
            "events_path": f"episodes/{episode:04d}/events.jsonl",
            "events_sha256": sha256_bytes(events_bytes),
        })
    aggregate_medians = {
        name: float(median(row[index] for row in metric_rows))
        for index, name in enumerate((
            "net_distance_m",
            "max_forward_distance_m",
            "distance_auc_m_s",
            "upright_survival_s",
        ))
    }
    (run_dir / "fsm_run_summary.json").write_text(json.dumps({
        "run_summary_version": 1,
        "run_id": run_name,
        "status": status,
        "requested_episodes": 3,
        "completed_episodes": len(metric_rows),
        "controller_id": candidate_id,
        "controller_sha256": candidate["controller_sha256"],
        "controller_manifest_sha256": sha256_bytes(
            (run_dir / "controller_manifest.json").read_bytes()
        ),
        "experiment_manifest_sha256": canonical_sha256(candidate_manifest),
        "episodes": episode_index,
        "aggregate_medians": aggregate_medians,
        "error_type": None,
    }))
    return run_dir


def test_empty_workspace_requests_one_seed_without_live_side_effects(tmp_path):
    experiment_dir, runs_dir = _workspace(tmp_path)

    status = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)

    assert status["next_action"]["kind"] == "author_seed"
    assert status["next_action"]["candidate_id"] == "codex-fsm-0001"
    assert status["api_called"] is False
    assert status["live_run"] is False
    assert not (experiment_dir / "ledger.jsonl").exists()


def test_registration_is_canonical_lineaged_and_blocks_blind_second_candidate(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    registered = _register_seed(tmp_path, experiment_dir, monkeypatch)

    assert registered["candidate_id"] == "codex-fsm-0001"
    assert registered["api_called"] is False
    assert registered["live_run"] is False
    assert "--headless" not in registered["run_argv"]
    assert registered["run_argv"][
        registered["run_argv"].index("--episodes"):registered["run_argv"].index("--episodes") + 4
    ] == ["--episodes", "3", "--max-episode-secs", "30"]
    assert registered["run_argv"][-1] == "--no-frames"
    controller_path = Path(registered["controller_path"])
    frozen = json.loads(controller_path.read_text())
    assert frozen["controller_id"] == "codex-fsm-0001"
    assert controller_path.read_text() == json.dumps(
        frozen, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )

    status = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)
    assert status["next_action"]["kind"] == "await_evaluation"
    assert str(runs_dir) in status["next_action"]["run_command"]
    assert status["next_action"]["run_argv"][-1] == "--no-frames"

    duplicate = tmp_path / "duplicate.json"
    _controller(duplicate, keys=["q"])
    with pytest.raises(CodexFSMWorkflowError, match="still needs"):
        register_candidate(
            duplicate,
            experiment_dir=experiment_dir,
            hypothesis="This blind second proposal must be rejected before evaluation.",
            predicted_metric="net_distance_m",
            predicted_direction="increase",
            mechanism="There is no completed evidence to justify another controller change.",
        )


def test_complete_run_is_discovered_ingested_and_unlocks_one_child(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    run_dir = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[
            (1.0, 1.2, 2.55, 3.0),
            (2.0, 2.2, 8.0, 5.0),
            (1.5, 1.7, 4.9, 4.0),
        ],
    )

    discovered = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)
    assert discovered["next_action"]["kind"] == "ingest_run"
    assert discovered["next_action"]["run_dir"].endswith("synthetic-fsm-run")

    ingested = ingest_run(
        run_dir,
        experiment_dir=experiment_dir,
        runs_dir=runs_dir,
        now=datetime(2026, 1, 2, tzinfo=UTC),
    )
    assert ingested["decision"] == "bootstrap_development_incumbent"
    assert ingested["metric_medians"] == {
        "net_distance_m": 1.5,
        "max_forward_distance_m": 1.7,
        "distance_auc_m_s": 4.9,
        "upright_survival_s": 4.0,
    }
    assert ingested["formal_promotion"] is False

    ready = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)
    assert ready["next_action"]["kind"] == "author_child"
    assert ready["next_action"]["parent_candidate_id"] == "codex-fsm-0001"
    assert ready["next_action"]["evidence_evaluation_id"] == ingested[
        "evaluation_id"
    ]
    assert ready["formal_incumbent_candidate_id"] is None


def test_interrupted_or_tampered_run_never_unlocks_next_candidate(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    interrupted = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(1.0, 1.0, 0.75, 1.0)],
        status="interrupted",
    )

    status = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)
    assert status["next_action"]["kind"] == "await_evaluation"
    assert status["scan"]["diagnostics"][0]["code"] == "invalid_matching_run"
    with pytest.raises(CodexFSMWorkflowError, match="not complete"):
        ingest_run(
            interrupted,
            experiment_dir=experiment_dir,
            runs_dir=runs_dir,
        )


def test_worse_child_is_recorded_but_parent_remains_development_incumbent(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    first_run = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(2.0, 2.0, 3.0, 2.0)] * 3,
        run_name="first",
    )
    first_eval = ingest_run(
        first_run, experiment_dir=experiment_dir, runs_dir=runs_dir
    )

    _stub_provenance(monkeypatch)
    child = tmp_path / "child.json"
    _controller(child, keys=["q"])
    child_registration = register_candidate(
        child,
        experiment_dir=experiment_dir,
        hypothesis="Holding q tests whether one deterministic hip torque increases progress.",
        predicted_metric="net_distance_m",
        predicted_direction="increase",
        mechanism="The altered key mask applies a consistent torque throughout the cycle.",
        parent_candidate_id="codex-fsm-0001",
        evidence_evaluation_id=first_eval["evaluation_id"],
    )
    assert child_registration["candidate_id"] == "codex-fsm-0002"
    child_payload = _candidate_payload(experiment_dir, "codex-fsm-0002")
    assert child_payload["mutation"]
    assert child_payload["parent_candidate_id"] == "codex-fsm-0001"

    child_run = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0002",
        metric_rows=[(0.5, 0.5, 0.1875, 0.5)] * 3,
        run_name="child",
    )
    child_eval = ingest_run(
        child_run, experiment_dir=experiment_dir, runs_dir=runs_dir
    )
    assert child_eval["decision"] == "provisional_development_keep"
    assert child_eval["development_incumbent_candidate_id"] == "codex-fsm-0001"

    next_status = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)
    assert next_status["next_action"]["parent_candidate_id"] == "codex-fsm-0001"
    assert next_status["next_action"]["evidence_evaluation_id"] == child_eval[
        "evaluation_id"
    ]
    assert next_status["recent_history"][-1]["selection"]["formal_promotion"] is False


def test_event_hash_or_content_tampering_is_excluded(tmp_path, monkeypatch):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    run_dir = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(1.0, 1.0, 0.75, 1.0)] * 3,
    )
    events = run_dir / "episodes" / "0002" / "events.jsonl"
    events.write_bytes(events.read_bytes() + b'{}\n')

    status = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)
    assert status["next_action"]["kind"] == "await_evaluation"
    assert "events" in status["scan"]["diagnostics"][0]["message"]


def test_hash_consistent_impossible_action_is_rejected_by_offline_replay(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    run_dir = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(1.0, 1.0, 0.75, 1.0)] * 3,
    )
    events_path = run_dir / "episodes" / "0001" / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    events[0]["requested_keys"] = "q"
    events_path.write_bytes(
        b"".join(json.dumps(event).encode() + b"\n" for event in events)
    )
    run_summary_path = run_dir / "fsm_run_summary.json"
    run_summary = json.loads(run_summary_path.read_text())
    run_summary["episodes"][0]["events_sha256"] = sha256_bytes(
        events_path.read_bytes()
    )
    run_summary_path.write_text(json.dumps(run_summary))

    status = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)

    assert status["next_action"]["kind"] == "await_evaluation"
    assert "replay mismatch for requested_keys" in status["scan"]["diagnostics"][0][
        "message"
    ]


def test_scored_position_must_match_the_replayed_feature_mapping(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    run_dir = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(1.0, 1.0, 0.75, 1.0)] * 3,
    )
    events_path = run_dir / "episodes" / "0001" / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    events[0]["torso_x"] = 99.0
    events_path.write_bytes(
        b"".join(json.dumps(event).encode() + b"\n" for event in events)
    )
    run_summary_path = run_dir / "fsm_run_summary.json"
    run_summary = json.loads(run_summary_path.read_text())
    run_summary["episodes"][0]["events_sha256"] = sha256_bytes(
        events_path.read_bytes()
    )
    run_summary_path.write_text(json.dumps(run_summary))

    status = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)

    assert status["next_action"]["kind"] == "await_evaluation"
    assert "not bound to features['torso.x']" in status["scan"]["diagnostics"][0][
        "message"
    ]


def test_internally_consistent_old_execution_snapshot_is_rejected(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    run_dir = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(1.0, 1.0, 0.75, 1.0)] * 3,
    )
    manifest_path = run_dir / "controller_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    relative = "src/qwop_llm/fsm.py"
    stale_bytes = b"# internally consistent but no longer current\n"
    (run_dir / "source_snapshot" / relative).write_bytes(stale_bytes)
    stale_sha = sha256_bytes(stale_bytes)
    source = manifest["source"]
    source["runtime_files"][relative] = stale_sha
    source["fsm_execution_files"][relative] = stale_sha
    source["runtime_bundle_sha256"] = canonical_sha256(source["runtime_files"])
    source["fsm_execution_bundle_sha256"] = canonical_sha256(
        source["fsm_execution_files"]
    )
    manifest_path.write_text(json.dumps(manifest))
    run_summary_path = run_dir / "fsm_run_summary.json"
    run_summary = json.loads(run_summary_path.read_text())
    run_summary["controller_manifest_sha256"] = sha256_bytes(
        manifest_path.read_bytes()
    )
    run_summary_path.write_text(json.dumps(run_summary))

    status = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)

    assert status["next_action"]["kind"] == "await_evaluation"
    assert "stale FSM interpreter" in status["scan"]["diagnostics"][0]["message"]


def test_headless_run_is_not_accepted_for_visible_authoring_protocol(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    run_dir = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(1.0, 1.0, 0.75, 1.0)] * 3,
    )
    manifest_path = run_dir / "controller_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["execution_protocol"]["browser_mode"] = "headless"
    manifest_path.write_text(json.dumps(manifest))
    run_summary_path = run_dir / "fsm_run_summary.json"
    run_summary = json.loads(run_summary_path.read_text())
    run_summary["controller_manifest_sha256"] = sha256_bytes(
        manifest_path.read_bytes()
    )
    run_summary_path.write_text(json.dumps(run_summary))

    status = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)

    assert status["next_action"]["kind"] == "await_evaluation"
    assert "execution protocol" in status["scan"]["diagnostics"][0]["message"]


def test_timing_degraded_run_is_rejected_even_when_hashes_are_consistent(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    run_dir = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(1.0, 1.0, 0.75, 1.0)] * 3,
    )
    events_path = run_dir / "episodes" / "0001" / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    for event in events:
        event["action_applied_t_ms"] += 100.0
        event["t_ms"] = event["action_applied_t_ms"]
        event["schedule_lateness_ms"] = 100.0
    events_path.write_bytes(
        b"".join(json.dumps(event).encode() + b"\n" for event in events)
    )
    summary_path = run_dir / "episodes" / "0001" / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["tick_overruns"] = 2
    summary["max_schedule_lateness_ms"] = 100.0
    summary["p95_schedule_lateness_ms"] = 100.0
    summary["terminal_observation"]["observation_t_ms"] = 300.0
    summary["terminal_observation"]["schedule_lateness_ms"] = 100.0
    summary_path.write_text(json.dumps(summary))
    run_summary_path = run_dir / "fsm_run_summary.json"
    run_summary = json.loads(run_summary_path.read_text())
    run_summary["episodes"][0]["events_sha256"] = sha256_bytes(
        events_path.read_bytes()
    )
    run_summary["episodes"][0]["summary_sha256"] = sha256_bytes(
        summary_path.read_bytes()
    )
    run_summary_path.write_text(json.dumps(run_summary))

    status = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)

    assert status["next_action"]["kind"] == "await_evaluation"
    assert "tick-overrun quality gate" in status["scan"]["diagnostics"][0][
        "message"
    ]


def test_delayed_terminal_observation_fails_inter_action_timing_gate(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    run_dir = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(1.0, 1.0, 0.75, 1.0)] * 3,
    )
    summary_path = run_dir / "episodes" / "0001" / "summary.json"
    summary = json.loads(summary_path.read_text())
    terminal = summary["terminal_observation"]
    terminal["observation_t_ms"] = 240.0
    terminal["schedule_lateness_ms"] = 40.0
    terminal["previous_action_hold_ms"] = 140.0
    summary["max_action_interval_error_ms"] = 40.0
    summary["p95_action_interval_error_ms"] = 40.0
    summary_path.write_text(json.dumps(summary))
    run_summary_path = run_dir / "fsm_run_summary.json"
    run_summary = json.loads(run_summary_path.read_text())
    run_summary["episodes"][0]["summary_sha256"] = sha256_bytes(
        summary_path.read_bytes()
    )
    run_summary_path.write_text(json.dumps(run_summary))

    status = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)

    assert status["next_action"]["kind"] == "await_evaluation"
    assert "inter-action timing quality gate" in status["scan"]["diagnostics"][0][
        "message"
    ]


def test_protocol_change_cannot_reinterpret_existing_history(tmp_path, monkeypatch):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    protocol_path = experiment_dir / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    protocol["claim_scope"] += " changed"
    protocol_path.write_text(json.dumps(protocol))

    with pytest.raises(CodexFSMWorkflowError, match="protocol.json changed"):
        workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)


def test_new_execution_cohort_requires_matched_incumbent_reference(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    first_run = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(2.0, 2.0, 3.0, 2.0)] * 3,
        run_name="cohort-a",
        runtime_hash="cohort-a",
    )
    first = ingest_run(first_run, experiment_dir=experiment_dir, runs_dir=runs_dir)

    child = tmp_path / "cohort-child.json"
    _controller(child, keys=["q"])
    second_registration = register_candidate(
        child,
        experiment_dir=experiment_dir,
        hypothesis="A new key mask supplies the first measurement after harness migration.",
        predicted_metric="net_distance_m",
        predicted_direction="increase",
        mechanism="The changed drive torque creates a measurable new-cohort trajectory.",
        parent_candidate_id="codex-fsm-0001",
        evidence_evaluation_id=first["evaluation_id"],
    )
    second_run = _make_complete_run(
        experiment_dir,
        runs_dir,
        second_registration["candidate_id"],
        metric_rows=[(0.5, 0.5, 0.1875, 0.5)] * 3,
        run_name="cohort-b",
        runtime_hash="cohort-b",
    )

    waiting = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)
    assert waiting["next_action"]["kind"] == "await_incumbent_reference"
    assert waiting["next_action"]["incumbent_candidate_id"] == "codex-fsm-0001"
    assert "--controller" in waiting["next_action"]["run_argv"]

    with pytest.raises(CodexFSMWorkflowError, match="--incumbent-run-dir"):
        ingest_run(second_run, experiment_dir=experiment_dir, runs_dir=runs_dir)

    incumbent_reference = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(2.0, 2.0, 3.0, 2.0)] * 3,
        run_name="cohort-b-incumbent",
        runtime_hash="cohort-b",
    )
    ready = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)
    assert ready["next_action"]["kind"] == "ingest_run"
    assert "--incumbent-run-dir" in ready["next_action"]["ingest_argv"]

    second = ingest_run(
        second_run,
        experiment_dir=experiment_dir,
        runs_dir=runs_dir,
        incumbent_run_dir=incumbent_reference,
    )

    assert second["decision"] == "provisional_development_keep"
    assert second["comparison_basis"] == "matched_incumbent_rerun"
    assert second["development_incumbent_candidate_id"] == "codex-fsm-0001"
    assert second["formal_promotion"] is False

    post_rebaseline = workspace_status(
        experiment_dir=experiment_dir, runs_dir=runs_dir
    )
    assert post_rebaseline["next_action"]["kind"] == "author_child"
    assert post_rebaseline["next_action"]["parent_candidate_id"] == "codex-fsm-0001"

    later_child = tmp_path / "later-cohort-b-child.json"
    _controller(later_child, keys=["w"])
    later_registration = register_candidate(
        later_child,
        experiment_dir=experiment_dir,
        hypothesis="A w-only drive tests improvement against the matched cohort B baseline.",
        predicted_metric="net_distance_m",
        predicted_direction="increase",
        mechanism="The alternate hip torque may exceed the unchanged incumbent in cohort B.",
        parent_candidate_id="codex-fsm-0001",
        evidence_evaluation_id=second["evaluation_id"],
    )
    later_run = _make_complete_run(
        experiment_dir,
        runs_dir,
        later_registration["candidate_id"],
        metric_rows=[(2.1, 2.1, 3.15, 2.0)] * 3,
        run_name="later-cohort-b-child",
        runtime_hash="cohort-b",
    )

    later = ingest_run(
        later_run, experiment_dir=experiment_dir, runs_dir=runs_dir
    )

    assert later["comparison_basis"] == "current_incumbent_baseline"
    assert later["decision"] == "provisional_development_promote"
    assert later["development_incumbent_candidate_id"] == "codex-fsm-0003"


def test_compatible_candidate_promotes_only_after_material_primary_gain(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)
    first_run = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(1.0, 1.0, 0.75, 1.0)] * 3,
        run_name="incumbent",
    )
    first = ingest_run(first_run, experiment_dir=experiment_dir, runs_dir=runs_dir)
    child = tmp_path / "better-child.json"
    _controller(child, keys=["q"])
    registered = register_candidate(
        child,
        experiment_dir=experiment_dir,
        hypothesis="A consistent q drive tests a material forward-distance increase.",
        predicted_metric="net_distance_m",
        predicted_direction="increase",
        mechanism="The changed hip torque should move the terminal torso position forward.",
        parent_candidate_id="codex-fsm-0001",
        evidence_evaluation_id=first["evaluation_id"],
    )
    better_run = _make_complete_run(
        experiment_dir,
        runs_dir,
        registered["candidate_id"],
        metric_rows=[(1.1, 1.1, 0.825, 1.0)] * 3,
        run_name="better",
    )

    result = ingest_run(
        better_run, experiment_dir=experiment_dir, runs_dir=runs_dir
    )

    assert result["decision"] == "provisional_development_promote"
    assert result["development_incumbent_candidate_id"] == "codex-fsm-0002"


def test_custom_workspace_status_emits_fully_scoped_commands(tmp_path, monkeypatch):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _register_seed(tmp_path, experiment_dir, monkeypatch)

    status = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)

    run_argv = status["next_action"]["run_argv"]
    assert run_argv[run_argv.index("--runs-dir") + 1] == str(runs_dir)
    run_dir = _make_complete_run(
        experiment_dir,
        runs_dir,
        "codex-fsm-0001",
        metric_rows=[(1.0, 1.0, 0.75, 1.0)] * 3,
    )
    ready = workspace_status(experiment_dir=experiment_dir, runs_dir=runs_dir)
    ingest_argv = ready["next_action"]["ingest_argv"]
    assert ingest_argv[ingest_argv.index("--experiment-dir") + 1] == str(
        experiment_dir
    )
    assert ingest_argv[ingest_argv.index("--runs-dir") + 1] == str(runs_dir)
    assert ingest_argv[ingest_argv.index("--run-dir") + 1] == str(run_dir)


def test_custom_registration_emits_scoped_runs_directory(tmp_path, monkeypatch):
    experiment_dir, runs_dir = _workspace(tmp_path)
    _stub_provenance(monkeypatch)
    draft = tmp_path / "seed.json"
    draft.write_bytes(
        (
            _REPO
            / "controllers"
            / "baselines"
            / "codex-oracle-alternating-v1.json"
        ).read_bytes()
    )

    registered = register_candidate(
        draft,
        experiment_dir=experiment_dir,
        runs_dir=runs_dir,
        hypothesis="A bounded neutral seed establishes the first measured trajectory.",
        predicted_metric="net_distance_m",
        predicted_direction="unknown",
        mechanism="It supplies a deterministic bootstrap rather than a performance claim.",
    )

    run_argv = registered["run_argv"]
    assert run_argv[run_argv.index("--runs-dir") + 1] == str(runs_dir)


def test_real_runner_artifacts_pass_offline_ingestion_without_browser(
    tmp_path, monkeypatch
):
    experiment_dir, runs_dir = _workspace(tmp_path)
    registered = _register_seed(tmp_path, experiment_dir, monkeypatch)
    candidate_dir = experiment_dir / "candidates" / registered["candidate_id"]
    spec = load_controller(
        candidate_dir / "controller.json", allowed_features=STATE_FEATURES
    )
    candidate_manifest = json.loads((candidate_dir / "manifest.json").read_text())
    environment = _OfflineEnvironment(
        {feature: 0.0 for feature in spec.referenced_features}
    )
    monkeypatch.setattr(
        "qwop_llm.fsm_runner.QWOPEnvironment", lambda _config: environment
    )
    clock = _FakeClock()
    runner = FSMRunner(
        Config(
            runs_dir=runs_dir,
            save_frames=False,
            learning_enabled=False,
            max_episode_secs=30,
        ),
        spec,
        experiment_manifest=candidate_manifest,
        monotonic=clock.monotonic,
        wall_time=lambda: 123.0,
        sleep=clock.sleep,
    )

    asyncio.run(runner.run(3))
    result = ingest_run(
        runner.recorder.run_dir,
        experiment_dir=experiment_dir,
        runs_dir=runs_dir,
    )

    assert result["ingested"] is True
    assert result["candidate_id"] == "codex-fsm-0001"
    assert result["decision"] == "bootstrap_development_incumbent"
