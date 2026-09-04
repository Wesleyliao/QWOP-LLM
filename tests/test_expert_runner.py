"""Offline integration tests for legacy-policy demonstration recording."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest

import main as cli
import qwop_llm.expert_runner as expert_runner_module
from qwop_llm.config import ACTION_KEYS, Config
from qwop_llm.environment import BrowserObservation, GameState
from qwop_llm.expert_runner import LegacyExpertRunner
from qwop_llm.legacy_policy import (
    ACTION_COUNT,
    LEGACY_BODY_FIELDS,
    LEGACY_BODY_PARTS,
    LEGACY_JOINTS,
    LEGACY_OUTER_KEYS,
    LegacyPrediction,
    legacy_observation,
)
from qwop_llm.provenance import canonical_sha256
from qwop_llm.state_features import build_state_features


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    async def sleep(self, delay: float) -> None:
        self.advance(max(delay, 0.0))


def _raw_body_state(*, torso_x: float, marker: float) -> dict[str, object]:
    body: dict[str, object] = {}
    for part_index, part_name in enumerate(LEGACY_BODY_PARTS):
        fields = {
            field_name: marker + part_index + field_index / 10.0
            for field_index, field_name in enumerate(LEGACY_BODY_FIELDS)
        }
        fields["position_x"] = torso_x + part_index
        body[part_name] = fields
    body["joints"] = {
        joint_name: marker + 100.0 + index
        for index, joint_name in enumerate(LEGACY_JOINTS)
    }
    return body


def _observation(
    *,
    torso_x: float,
    score_time: float,
    marker: float,
    done: bool = False,
) -> BrowserObservation:
    raw_body = _raw_body_state(torso_x=torso_x, marker=marker)
    features = build_state_features(raw_body)
    raw_game = {
        "score": torso_x,
        "scoreTime": score_time,
        "gameEnded": done,
        "sampleMarker": marker,
    }
    return BrowserObservation(
        state=GameState(
            score=torso_x,
            score_time=score_time,
            torso_x=features["torso.x"],
            torso_y=features["torso.y"],
            done=done,
            timed_out=False,
            features=features,
        ),
        raw_game_state=raw_game,
        raw_body_state=raw_body,
    )


class _FakePolicy:
    def __init__(self, checkpoint_sha256: str, clock: _FakeClock) -> None:
        self.checkpoint_sha256 = checkpoint_sha256
        self.clock = clock
        self.inputs: list[tuple[float, ...]] = []
        self.metadata = {
            "format": "offline-test-policy",
            "checkpoint_sha256": checkpoint_sha256,
        }

    def predict(self, observation) -> LegacyPrediction:
        self.inputs.append(tuple(float(value) for value in observation))
        self.clock.advance(0.003)
        return LegacyPrediction(
            action_index=1,
            q_values=tuple(float(index) for index in range(ACTION_COUNT)),
        )


class _FakeEnvironment:
    browser_provenance = {
        "browser_name": "offline-fake",
        "browser_version": "1",
        "driver_version": "1",
        "platform_name": "test",
    }

    def __init__(
        self,
        clock: _FakeClock,
        *,
        interrupt_on_reset: int | None = None,
    ) -> None:
        self.clock = clock
        self.interrupt_on_reset = interrupt_on_reset
        self.reset_count = 0
        self.observation_index = 0
        self.closed = False
        self.calls: list[str] = []
        self.observations = [
            _observation(torso_x=10.0, score_time=0.0, marker=1.0),
            _observation(torso_x=11.0, score_time=0.1, marker=2.0),
            _observation(
                torso_x=12.0,
                score_time=0.2,
                marker=3.0,
                done=True,
            ),
        ]

    def reset(self) -> None:
        self.reset_count += 1
        self.calls.append("reset")
        if self.reset_count == self.interrupt_on_reset:
            raise KeyboardInterrupt
        self.observation_index = 0

    def read_observation(self) -> BrowserObservation:
        self.calls.append(f"read:{self.observation_index}")
        self.clock.advance(0.002)
        return self.observations[self.observation_index]

    def set_action(self, action_index: int):
        self.calls.append(f"set:{self.observation_index}:{action_index}")
        self.clock.advance(0.004)
        self.observation_index += 1
        # Set order is intentionally not canonical; the recorder must use the
        # authoritative q-w-o-p order in its persisted mask.
        return set(reversed(ACTION_KEYS[action_index]))

    def capture_frame(self):
        raise AssertionError("save_frames=False must not capture frames")

    def release_all_keys(self) -> None:
        self.calls.append("release")

    def close(self) -> None:
        self.closed = True


def _runner(
    tmp_path: Path,
    monkeypatch,
    *,
    interrupt_on_reset: int | None = None,
) -> tuple[LegacyExpertRunner, _FakeEnvironment, _FakePolicy, _FakeClock, Path]:
    clock = _FakeClock()
    checkpoint = tmp_path / "teacher.zip"
    checkpoint.write_bytes(b"offline teacher checkpoint")
    checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    policy = _FakePolicy(checkpoint_sha256, clock)
    environment = _FakeEnvironment(
        clock,
        interrupt_on_reset=interrupt_on_reset,
    )

    def fake_snapshot(destination: Path) -> dict[str, object]:
        destination.mkdir(parents=True, exist_ok=False)
        return {
            "provenance_version": 1,
            "runtime_bundle_sha256": "a" * 64,
            "runtime_files": {},
        }

    monkeypatch.setattr(
        expert_runner_module,
        "snapshot_runtime_source",
        fake_snapshot,
    )
    runner = LegacyExpertRunner(
        Config(
            runs_dir=tmp_path / "runs",
            save_frames=False,
            learning_enabled=False,
            max_episode_secs=1.0,
        ),
        checkpoint,
        expected_checkpoint_sha256=checkpoint_sha256,
        source_repository=tmp_path / "source-repository",
        policy=policy,
        environment_factory=lambda _config: environment,
        monotonic=clock.monotonic,
        wall_time=lambda: 123.0,
        sleep=clock.sleep,
    )
    return runner, environment, policy, clock, checkpoint


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_expert_runner_records_atomic_pre_action_teacher_evidence_and_timing(
    tmp_path, monkeypatch
):
    runner, environment, policy, _clock, checkpoint = _runner(
        tmp_path, monkeypatch
    )

    summaries = asyncio.run(runner.run(2))

    assert environment.closed
    assert environment.calls[:6] == [
        "reset",
        "read:0",
        "set:0:1",
        "read:1",
        "set:1:1",
        "read:2",
    ]
    assert len(summaries) == 2
    assert summaries[0]["ticks"] == 2
    assert summaries[0]["net_distance_m"] == 2.0
    assert summaries[0]["distance_auc_m_s"] == pytest.approx(0.2)
    assert summaries[0]["action_counts"] == {"1": 2}
    assert summaries[0]["terminal_reason"] == "game_over"
    assert summaries[0]["p95_schedule_lateness_ms"] == pytest.approx(9.0)
    assert summaries[0]["p95_action_interval_error_ms"] == pytest.approx(0.0)
    assert summaries[0]["p95_inference_ms"] == pytest.approx(3.0)
    assert summaries[0]["terminal_observation"]["observation_t_ms"] == (
        pytest.approx(202.0)
    )

    episode_dir = runner.recorder.run_dir / "episodes" / "0001"
    events = _jsonl(episode_dir / "events.jsonl")
    first = events[0]
    assert first["observation_phase"] == "pre_action"
    assert first["observation_t_ms"] == pytest.approx(2.0)
    assert first["inference_ms"] == pytest.approx(3.0)
    assert first["action_applied_t_ms"] == pytest.approx(9.0)
    assert first["schedule_lateness_ms"] == pytest.approx(9.0)
    assert first["keys"] == "qo"
    assert first["raw_body_state"] == environment.observations[0].raw_body_state
    assert first["features"] == dict(
        sorted(environment.observations[0].state.features.items())
    )
    assert first["torso_x"] == first["raw_body_state"]["torso"]["position_x"]
    assert first["legacy_observation"] == list(
        legacy_observation(first["raw_body_state"])
    )
    assert policy.inputs[0] == tuple(first["legacy_observation"])
    assert events[1]["action_interval_ms"] == pytest.approx(100.0)

    frozen_checkpoint = runner.recorder.run_dir / "teacher_checkpoint.zip"
    assert frozen_checkpoint.read_bytes() == checkpoint.read_bytes()
    assert hashlib.sha256(frozen_checkpoint.read_bytes()).hexdigest() == (
        policy.checkpoint_sha256
    )

    manifest_path = runner.recorder.run_dir / "expert_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["expert_manifest_version"] == 2
    assert manifest["condition"] == "external_rl_policy_demonstration_assisted"
    assert manifest["requested_episodes"] == 2
    assert manifest["teacher"]["checkpoint_sha256"] == policy.checkpoint_sha256
    assert manifest["observation_contract"]["phase"] == "pre_action"
    assert manifest["observation_contract"]["outer_key_order"] == list(
        LEGACY_OUTER_KEYS
    )
    assert manifest["observation_contract"]["joint_order"] == list(LEGACY_JOINTS)
    assert manifest["observation_contract"]["body_field_order"] == [
        "angle",
        "linear_velocity_x",
        "linear_velocity_y",
        "position_x_relative_to_torso",
        "position_y",
    ]
    assert manifest["observation_contract"]["raw_body_state_retained"] is True
    assert manifest["action_contract"]["index_to_keys"] == list(ACTION_KEYS)

    run_summary_path = runner.recorder.run_dir / "expert_run_summary.json"
    run_summary = json.loads(run_summary_path.read_text())
    assert run_summary["status"] == "complete"
    assert run_summary["requested_episodes"] == 2
    assert run_summary["completed_episodes"] == 2
    assert run_summary["error_type"] is None
    assert run_summary["checkpoint_sha256"] == policy.checkpoint_sha256
    assert run_summary["expert_manifest_sha256"] == hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()
    assert run_summary["expert_manifest_canonical_sha256"] == canonical_sha256(
        manifest
    )
    assert len(run_summary["episodes"]) == 2
    for artifact in run_summary["episodes"]:
        events_path = runner.recorder.run_dir / artifact["events_path"]
        summary_path = runner.recorder.run_dir / artifact["summary_path"]
        assert artifact["events_sha256"] == hashlib.sha256(
            events_path.read_bytes()
        ).hexdigest()
        assert artifact["summary_sha256"] == hashlib.sha256(
            summary_path.read_bytes()
        ).hexdigest()
    assert not (runner.recorder.run_dir / ".expert_run_summary.json.tmp").exists()


def test_interrupted_expert_run_keeps_only_completed_episode_hashes(
    tmp_path, monkeypatch
):
    runner, environment, policy, _clock, _checkpoint = _runner(
        tmp_path,
        monkeypatch,
        interrupt_on_reset=2,
    )

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(runner.run(3))

    assert environment.closed
    run_summary = json.loads(
        (runner.recorder.run_dir / "expert_run_summary.json").read_text()
    )
    assert run_summary["status"] == "interrupted"
    assert run_summary["requested_episodes"] == 3
    assert run_summary["completed_episodes"] == 1
    assert run_summary["error_type"] == "KeyboardInterrupt"
    assert run_summary["checkpoint_sha256"] == policy.checkpoint_sha256
    assert len(run_summary["episodes"]) == 1
    artifact = run_summary["episodes"][0]
    assert artifact["episode"] == 1
    assert artifact["events_sha256"] == hashlib.sha256(
        (runner.recorder.run_dir / artifact["events_path"]).read_bytes()
    ).hexdigest()
    assert artifact["summary_sha256"] == hashlib.sha256(
        (runner.recorder.run_dir / artifact["summary_path"]).read_bytes()
    ).hexdigest()


def test_constructor_delegates_checkpoint_pin_to_legacy_policy_loader(
    tmp_path, monkeypatch
):
    expected_sha256 = "b" * 64
    checkpoint = tmp_path / "not-read-by-loader-test.zip"
    clock = _FakeClock()
    loaded_policy = _FakePolicy(expected_sha256, clock)
    calls: list[tuple[Path, str | None]] = []

    def fake_load(path, *, expected_sha256=None):
        calls.append((Path(path), expected_sha256))
        return loaded_policy

    monkeypatch.setattr(
        expert_runner_module.LegacyDQNPolicy,
        "load",
        fake_load,
    )

    runner = LegacyExpertRunner(
        Config(
            runs_dir=tmp_path / "runs",
            save_frames=False,
            learning_enabled=False,
        ),
        checkpoint,
        expected_checkpoint_sha256=expected_sha256,
        source_repository=tmp_path,
        policy_kind="dqn",
        environment_factory=lambda _config: (_ for _ in ()).throw(
            AssertionError("constructor must not create the environment")
        ),
    )

    assert runner.policy is loaded_policy
    assert calls == [(checkpoint.resolve(), expected_sha256)]


def test_constructor_rejects_an_injected_policy_with_the_wrong_pin(
    tmp_path,
):
    clock = _FakeClock()
    policy = _FakePolicy("c" * 64, clock)

    with pytest.raises(ValueError, match="does not match the expected SHA-256"):
        LegacyExpertRunner(
            Config(
                runs_dir=tmp_path / "runs",
                save_frames=False,
                learning_enabled=False,
            ),
            tmp_path / "teacher.zip",
            expected_checkpoint_sha256="d" * 64,
            policy=policy,
        )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--episodes", "0"], "--episodes must be at least 1"),
        (
            ["--expected-checkpoint-sha256", "not-a-digest"],
            "must be 64 lowercase hex characters or 'none'",
        ),
        (["--max-episode-secs", "nan"], "finite positive"),
    ],
)
def test_expert_cli_rejects_invalid_inputs_before_constructing_runner(
    arguments, message, capsys, monkeypatch
):
    monkeypatch.setattr(
        cli,
        "LegacyExpertRunner",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("invalid CLI input must not construct the live runner")
        ),
    )

    result = cli.main(["record-qwop-rl-expert", *arguments])

    assert result == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra_arguments", "expected_deterministic"),
    [([], True), (["--stochastic"], False)],
)
def test_expert_cli_defaults_to_strong_deterministic_acer_teacher(
    extra_arguments,
    expected_deterministic,
    capsys,
    monkeypatch,
    tmp_path,
):
    captured: dict[str, object] = {}

    class _OfflineRunner:
        def __init__(self, config, checkpoint, **kwargs):
            captured.update(kwargs)
            captured["checkpoint"] = checkpoint
            self.recorder = type(
                "RecorderStub",
                (),
                {"run_dir": tmp_path / "offline-expert"},
            )()

        async def run(self, episodes):
            captured["episodes"] = episodes
            return []

    monkeypatch.setattr(cli, "LegacyExpertRunner", _OfflineRunner)

    result = cli.main(
        [
            "record-qwop-rl-expert",
            "--episodes",
            "1",
            "--runs-dir",
            str(tmp_path / "runs"),
            *extra_arguments,
        ]
    )

    assert result == 0, capsys.readouterr().err
    assert captured["policy_kind"] == "acer"
    assert captured["deterministic"] is expected_deterministic
    assert captured["episodes"] == 1
