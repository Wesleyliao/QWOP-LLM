"""Offline integration tests for the local FSM episode loop."""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from qwop_llm.config import ACTION_KEYS, Config
from qwop_llm.environment import GameState
from qwop_llm.fsm import load_controller
from qwop_llm.fsm_runner import FSMRunner
from qwop_llm.state_features import STATE_FEATURES, build_state_features


class _FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.now += max(delay, 0.0)


class _FakeEnvironment:
    def __init__(self, end_slot: int = 4):
        self.end_slot = end_slot
        self.slot = 0
        self.actions: list[int] = []
        self.calls: list[str] = []
        self.closed = False

    def reset(self) -> None:
        self.slot = 0
        self.calls.append("reset")

    def read_state(self) -> GameState:
        self.calls.append(f"read:{self.slot}")
        done = self.slot >= self.end_slot
        angle = 1.0 if self.slot >= 1 else 0.0
        features = build_state_features(
            {"torso": {"angle": angle, "position_x": 2.5 + self.slot * 0.1}}
        )
        return GameState(
            score=float(self.slot),
            score_time=self.slot * 0.1,
            torso_x=2.5 + self.slot * 0.1,
            torso_y=-1.0,
            done=done,
            timed_out=False,
            features=features,
        )

    def set_action(self, action_index: int):
        self.calls.append(f"set:{self.slot}")
        self.actions.append(action_index)
        self.slot += 1
        return set(ACTION_KEYS[action_index])

    def capture_frame(self):
        raise AssertionError("save_frames=False must not capture frames")

    def release_all_keys(self) -> None:
        self.calls.append("release")

    def close(self) -> None:
        self.closed = True


def _spec():
    return load_controller(
        {
            "schema_version": 1,
            "controller_id": "runner-test",
            "tick_ms": 100,
            "initial_state": "press",
            "states": {
                "press": {
                    # Deliberately reverse the input order: validation and
                    # persisted replay masks must canonicalize this to qp.
                    "keys": ["p", "q"],
                    "min_ticks": 1,
                    "max_ticks": 3,
                    "transitions": [
                        {
                            "to": "coast",
                            "when": {
                                "feature": "pose.torso_angle",
                                "op": ">",
                                "value": 0.5,
                            },
                        }
                    ],
                    "timeout_state": "coast",
                },
                "coast": {
                    "keys": [],
                    "min_ticks": 1,
                    "max_ticks": 2,
                    "transitions": [],
                    "timeout_state": "press",
                },
            },
        },
        allowed_features=STATE_FEATURES,
    )


def _runner(tmp_path, monkeypatch) -> tuple[FSMRunner, _FakeEnvironment, _FakeClock]:
    fake_environment = _FakeEnvironment()
    monkeypatch.setattr(
        "qwop_llm.fsm_runner.QWOPEnvironment",
        lambda _config: fake_environment,
    )
    clock = _FakeClock()
    runner = FSMRunner(
        Config(
            runs_dir=tmp_path / "runs",
            save_frames=False,
            learning_enabled=False,
        ),
        _spec(),
        monotonic=clock.monotonic,
        wall_time=lambda: 123.0,
        sleep=clock.sleep,
    )
    return runner, fake_environment, clock


def test_fsm_runner_uses_pre_action_state_and_records_replay_trace(
    tmp_path, monkeypatch
):
    runner, environment, _clock = _runner(tmp_path, monkeypatch)

    summary = asyncio.run(runner.run_episode(1))

    assert environment.calls[:5] == [
        "reset", "read:0", "set:0", "read:1", "set:1"
    ]
    assert runner.ticks[0]["controller_state"] == "press"
    assert runner.ticks[0]["requested_keys"] == "qp"
    assert runner.ticks[0]["keys"] == "qp"
    assert runner.ticks[0]["scheduled_action_start_ms"] == 0
    assert runner.ticks[0]["action_applied_t_ms"] == 0.0
    assert runner.ticks[1]["controller_state"] == "coast"
    assert runner.ticks[1]["controller_transition"]["kind"] == "guard"
    assert runner.ticks[1]["features"]["pose.torso_angle"] == 1.0
    assert summary["ticks"] == 4
    assert summary["controller_tick_fraction"] == 1.0
    assert summary["controller_transitions"]["guard"] == 1
    assert summary["net_distance"] == 0.4
    assert summary["max_distance"] == 0.4
    assert summary["max_forward_distance_m"] == 0.4
    assert summary["max_torso_x"] == 2.9
    assert summary["upright_survival_s"] == 0.4
    assert summary["distance_auc_m_s"] == 0.08
    terminal = summary["terminal_observation"]
    assert terminal["observation_phase"] == "post_action_terminal"
    assert terminal["done"] is True
    assert terminal["result_of_slot"] == 3
    assert terminal["previous_controller_state"] == "press"
    assert terminal["previous_keys"] == "qp"
    assert terminal["features"]["torso.x"] == 2.9

    events = [
        json.loads(line)
        for line in (runner.episode_dir / "events.jsonl").read_text().splitlines()
    ]
    assert events == runner.ticks
    assert all(event["observation_phase"] == "pre_action" for event in events)


def test_action_timestamps_include_environment_application_latency(
    tmp_path, monkeypatch
):
    runner, environment, clock = _runner(tmp_path, monkeypatch)
    original_set_action = environment.set_action

    def delayed_set_action(action_index: int):
        clock.now += 0.03
        return original_set_action(action_index)

    environment.set_action = delayed_set_action

    summary = asyncio.run(runner.run_episode(1))

    assert runner.ticks[0]["action_applied_t_ms"] == 30.0
    assert runner.ticks[0]["schedule_lateness_ms"] == 30.0
    assert runner.ticks[1]["action_applied_t_ms"] == 130.0
    assert runner.ticks[1]["action_interval_ms"] == 100.0
    assert summary["p95_schedule_lateness_ms"] == 30.0


def test_run_freezes_controller_artifact_and_resets_between_episodes(
    tmp_path, monkeypatch
):
    runner, environment, _clock = _runner(tmp_path, monkeypatch)

    summaries = asyncio.run(runner.run(2))

    assert len(summaries) == 2
    assert environment.closed
    assert environment.calls.count("reset") == 2
    frozen = json.loads((runner.recorder.run_dir / "controller.json").read_text())
    assert hashlib.sha256(
        (runner.recorder.run_dir / "controller.json").read_bytes()
    ).hexdigest() == runner.controller_spec.sha256
    manifest = json.loads(
        (runner.recorder.run_dir / "controller_manifest.json").read_text()
    )
    assert frozen["controller_id"] == "runner-test"
    assert manifest["controller_sha256"] == runner.controller_spec.sha256
    assert manifest["key_masks"] == ["", "qp"]
    assert manifest["attribution_eligible"] is False
    snapshot = runner.recorder.run_dir / manifest["source_snapshot_path"]
    snapshotted_fsm = snapshot / "src/qwop_llm/fsm.py"
    assert snapshotted_fsm.is_file()
    assert hashlib.sha256(snapshotted_fsm.read_bytes()).hexdigest() == (
        manifest["source"]["runtime_files"]["src/qwop_llm/fsm.py"]
    )
    assert summaries[0]["controller_state_ticks"] == summaries[1][
        "controller_state_ticks"
    ]
    run_summary = json.loads(
        (runner.recorder.run_dir / "fsm_run_summary.json").read_text()
    )
    assert run_summary["status"] == "complete"
    assert run_summary["requested_episodes"] == 2
    assert run_summary["completed_episodes"] == 2
    assert run_summary["controller_sha256"] == runner.controller_spec.sha256
    assert len(run_summary["episodes"]) == 2
    assert all(item["summary_sha256"] for item in run_summary["episodes"])
    assert all(item["events_sha256"] for item in run_summary["episodes"])
    assert run_summary["aggregate_medians"]["net_distance_m"] == 0.4


def test_interrupted_multi_episode_run_is_marked_and_not_confused_with_completion(
    tmp_path, monkeypatch
):
    runner, environment, _clock = _runner(tmp_path, monkeypatch)
    original_reset = environment.reset
    resets = 0

    def interrupt_second_reset():
        nonlocal resets
        resets += 1
        if resets == 2:
            raise KeyboardInterrupt
        original_reset()

    environment.reset = interrupt_second_reset

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(runner.run(3))

    run_summary = json.loads(
        (runner.recorder.run_dir / "fsm_run_summary.json").read_text()
    )
    assert run_summary["status"] == "interrupted"
    assert run_summary["requested_episodes"] == 3
    assert run_summary["completed_episodes"] == 1
    assert run_summary["error_type"] == "KeyboardInterrupt"
    assert len(run_summary["episodes"]) == 1


def test_runner_does_not_trust_manifest_requested_attribution(
    tmp_path, monkeypatch
):
    fake_environment = _FakeEnvironment()
    monkeypatch.setattr(
        "qwop_llm.fsm_runner.QWOPEnvironment",
        lambda _config: fake_environment,
    )
    spec = _spec()
    runner = FSMRunner(
        Config(
            runs_dir=tmp_path / "runs",
            save_frames=False,
            learning_enabled=False,
        ),
        spec,
        experiment_manifest={
            "controller_sha256": spec.sha256,
            "attribution_eligible": True,
        },
    )

    runner._write_controller_artifacts()

    manifest = json.loads(
        (runner.recorder.run_dir / "controller_manifest.json").read_text()
    )
    assert manifest["attribution_eligible"] is False
    assert manifest["attribution_verification"] == {
        "status": "not_implemented",
        "manifest_requested_eligibility": True,
        "reason": "typed experiment-manifest and ledger verification is required",
    }
