"""Record a legacy QWOP-RL policy through the current deterministic harness.

This runner is deliberately separate from both the hosted-LLM path and the FSM
runner.  The pretrained network is an external teacher: it is evaluated
locally, off the network, and every pre-action observation is retained for
later symbolic distillation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path
from statistics import median
import shutil
import subprocess
import time
from typing import Any

from .config import ACTION_KEYS, Config
from .environment import BrowserObservation, QWOPEnvironment
from .legacy_policy import (
    LEGACY_BODY_FIELDS,
    LEGACY_BODY_PARTS,
    LEGACY_JOINTS,
    LEGACY_OUTER_KEYS,
    LegacyACERPolicy,
    LegacyDQNPolicy,
    legacy_observation,
)
from .provenance import canonical_sha256, sha256_bytes, snapshot_runtime_source
from .recorder import Recorder


EXPERT_RUN_VERSION = 2
EXPERT_EVENT_VERSION = 2
DEFAULT_QWOP_RL_REPOSITORY = Path.home() / "QWOP-RL"
DEFAULT_QWOP_RL_DQN_CHECKPOINT = (
    DEFAULT_QWOP_RL_REPOSITORY / "models" / "FastDQN_2hr.zip"
)
DEFAULT_QWOP_RL_DQN_CHECKPOINT_SHA256 = (
    "2ec835b5ae769004cff7975a1cb56b57191eb4ee1622e2a2d8bc88854a9b1a18"
)
DEFAULT_QWOP_RL_ACER_CHECKPOINT = (
    DEFAULT_QWOP_RL_REPOSITORY / "models" / "Kuro_Acer_39hr_self30hr.zip"
)
DEFAULT_QWOP_RL_ACER_CHECKPOINT_SHA256 = (
    "21f4b11dd1c6bbfcacddbe016575ec39d0b396a41d4cf3a822270906482179c1"
)
# The Kuro-seeded ACER checkpoint is the strong teacher; FastDQN remains
# available explicitly for regression/diagnostic comparisons.
DEFAULT_QWOP_RL_CHECKPOINT = DEFAULT_QWOP_RL_ACER_CHECKPOINT
DEFAULT_QWOP_RL_CHECKPOINT_SHA256 = DEFAULT_QWOP_RL_ACER_CHECKPOINT_SHA256
DEFAULT_QWOP_RL_POLICY_KIND = "acer"
DEFAULT_QWOP_RL_DETERMINISTIC = True


def _canonical_keys(keys: object) -> str:
    return "".join(key for key in "qwop" if key in set(keys))


def _git_output(repository: Path, *args: str) -> bytes | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repository,
            capture_output=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _source_repository_provenance(repository: Path) -> dict[str, object]:
    commit_raw = _git_output(repository, "rev-parse", "HEAD")
    status_raw = _git_output(
        repository, "status", "--porcelain=v1", "--untracked-files=all"
    )
    return {
        "path": str(repository.resolve()),
        "commit": (
            commit_raw.decode("ascii", errors="replace").strip()
            if commit_raw is not None
            else None
        ),
        "dirty": bool(status_raw.strip()) if status_raw is not None else None,
        "status_available": status_raw is not None,
        "status_sha256": (
            sha256_bytes(status_raw) if status_raw is not None else None
        ),
    }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


class LegacyExpertRunner:
    """Run one hash-pinned legacy policy and record immutable trajectories."""

    def __init__(
        self,
        config: Config,
        checkpoint_path: Path = DEFAULT_QWOP_RL_CHECKPOINT,
        *,
        expected_checkpoint_sha256: str | None = (
            DEFAULT_QWOP_RL_CHECKPOINT_SHA256
        ),
        source_repository: Path = DEFAULT_QWOP_RL_REPOSITORY,
        policy_kind: str = DEFAULT_QWOP_RL_POLICY_KIND,
        deterministic: bool = DEFAULT_QWOP_RL_DETERMINISTIC,
        policy_seed: int = 0,
        policy: LegacyDQNPolicy | LegacyACERPolicy | Any | None = None,
        environment_factory: Callable[[Config], QWOPEnvironment] = QWOPEnvironment,
        monotonic: Callable[[], float] = time.monotonic,
        wall_time: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ):
        problems = config.validate()
        if problems:
            raise ValueError("invalid expert runner config: " + "; ".join(problems))
        if config.control_ms != 100:
            raise ValueError("legacy QWOP-RL teacher must run at exactly 100 ms")
        self.config = config
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self.expected_checkpoint_sha256 = expected_checkpoint_sha256
        self.source_repository = Path(source_repository).expanduser().resolve()
        if policy_kind not in {"dqn", "acer"}:
            raise ValueError("policy_kind must be 'dqn' or 'acer'")
        if type(deterministic) is not bool:
            raise ValueError("deterministic must be a bool")
        if type(policy_seed) is not int or not 0 <= policy_seed < 2**64:
            raise ValueError("policy_seed must be an integer in [0, 2**64)")
        self.policy_kind = policy_kind
        self.deterministic = deterministic
        self.policy_seed = policy_seed
        if policy is not None:
            self.policy = policy
        elif policy_kind == "acer":
            self.policy = LegacyACERPolicy.load(
                self.checkpoint_path,
                expected_sha256=expected_checkpoint_sha256,
                deterministic=deterministic,
                seed=policy_seed,
            )
        else:
            self.policy = LegacyDQNPolicy.load(
                self.checkpoint_path,
                expected_sha256=expected_checkpoint_sha256,
            )
        if (
            expected_checkpoint_sha256 is not None
            and self.policy.checkpoint_sha256 != expected_checkpoint_sha256
        ):
            raise ValueError("loaded checkpoint does not match the expected SHA-256")
        self._environment_factory = environment_factory
        self._monotonic = monotonic
        self._wall_time = wall_time
        self._sleep = sleep
        checkpoint_slug = "".join(
            char.lower() if char.isalnum() else "-"
            for char in self.checkpoint_path.stem
        ).strip("-")
        run_id = (
            time.strftime("%Y%m%d-%H%M%S")
            + f"-expert-{policy_kind}-{checkpoint_slug[:40]}"
        )
        self.recorder = Recorder(config, run_id=run_id)
        self.env: QWOPEnvironment | None = None

    async def run(self, episodes: int) -> list[dict[str, object]]:
        if episodes < 1:
            raise ValueError("episodes must be at least 1")

        summaries: list[dict[str, object]] = []
        status = "failed"
        error_type: str | None = None
        manifest: dict[str, object] | None = None
        try:
            self.recorder.write_config(self.config)
            self._freeze_checkpoint()
            self.env = self._environment_factory(self.config)
            manifest = self._write_manifest(episodes)
            for episode_number in range(1, episodes + 1):
                summary = await self.run_episode(episode_number)
                summaries.append(summary)
                print(
                    f"expert episode {episode_number}/{episodes}: "
                    f"net={summary['net_distance_m']}m "
                    f"max={summary['max_forward_distance_m']}m "
                    f"time={summary['game_time_s']}s "
                    f"terminal={summary['terminal_reason']}",
                    flush=True,
                )
            status = "complete"
            return summaries
        except BaseException as exc:
            error_type = type(exc).__name__
            if isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError)):
                status = "interrupted"
            raise
        finally:
            try:
                if self.env is not None:
                    self.env.close()
            finally:
                self._write_run_summary(
                    requested_episodes=episodes,
                    summaries=summaries,
                    status=status,
                    error_type=error_type,
                    manifest=manifest,
                )

    def _freeze_checkpoint(self) -> None:
        destination = self.recorder.run_dir / "teacher_checkpoint.zip"
        shutil.copyfile(self.checkpoint_path, destination)
        actual = sha256_bytes(destination.read_bytes())
        if actual != self.policy.checkpoint_sha256:
            raise RuntimeError("teacher checkpoint changed while it was copied")

    def _write_manifest(self, requested_episodes: int) -> dict[str, object]:
        assert self.env is not None
        source = snapshot_runtime_source(
            self.recorder.run_dir / "source_snapshot"
        )
        metadata = self.policy.metadata
        manifest: dict[str, object] = {
            "expert_manifest_version": EXPERT_RUN_VERSION,
            "condition": "external_rl_policy_demonstration_assisted",
            "attribution_eligible": False,
            "research_claim": (
                "pretrained-policy-to-bounded-controller distillation only; "
                "not context-only learning or independent gait discovery"
            ),
            "requested_episodes": requested_episodes,
            "split_by_episode": {
                "train": list(range(1, min(8, requested_episodes) + 1)),
                "validation": list(range(9, min(10, requested_episodes) + 1)),
                "heldout": list(range(11, requested_episodes + 1)),
            },
            "teacher": {
                "kind": metadata.get("format", "legacy_numpy_forward_port"),
                "policy_kind": self.policy_kind,
                "selection": metadata.get("selection", "argmax_q"),
                "policy_seed": self.policy_seed,
                "deterministic": bool(metadata.get("deterministic", True)),
                "checkpoint_original_path": str(self.checkpoint_path),
                "checkpoint_frozen_path": "teacher_checkpoint.zip",
                "checkpoint_sha256": self.policy.checkpoint_sha256,
                "metadata": metadata,
                "source_repository": _source_repository_provenance(
                    self.source_repository
                ),
            },
            "observation_contract": {
                "phase": "pre_action",
                "legacy_vector_length": 71,
                "torso_x": "subtracted from every body-part position_x",
                "historical_transport": (
                    "ChromeDriver dictionary keys returned alphabetically; "
                    "QWOP-RL flattened dict.values()"
                ),
                "outer_key_order": list(LEGACY_OUTER_KEYS),
                "body_part_order": list(LEGACY_BODY_PARTS),
                "body_field_order": [
                    "angle",
                    "linear_velocity_x",
                    "linear_velocity_y",
                    "position_x_relative_to_torso",
                    "position_y",
                ],
                "body_field_source_order": list(LEGACY_BODY_FIELDS),
                "joint_order": list(LEGACY_JOINTS),
                "named_features": "current QWOP-LLM state feature contract",
                "raw_body_state_retained": True,
            },
            "action_contract": {
                "index_to_keys": list(ACTION_KEYS),
                "sha256": canonical_sha256(list(ACTION_KEYS)),
                "application": "CDP held-key state changes",
            },
            "execution_protocol": {
                "control_ms": self.config.control_ms,
                "max_episode_secs": self.config.max_episode_secs,
                "reset": "legacy_qwop_rl_r_plus_space_100ms",
                "browser_mode": (
                    "headless" if self.config.headless else "visible"
                ),
                "browser": self.env.browser_provenance,
                "frames": "disabled" if not self.config.save_frames else "action_start",
                "timing_mismatch_note": (
                    "The Kuro ACER training revision used a nominal 100 ms action hold."
                    if self.policy_kind == "acer"
                    else "The FastDQN checkpoint may have been trained with a legacy "
                    "30 ms action hold before evaluation moved to 100 ms."
                ),
            },
            "source": source,
            "source_snapshot_path": "source_snapshot",
        }
        path = self.recorder.run_dir / "expert_manifest.json"
        path.write_text(
            json.dumps(
                manifest,
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return manifest

    async def run_episode(self, episode_number: int) -> dict[str, object]:
        assert self.env is not None
        episode_dir = self.recorder.episode_dir(episode_number)
        legacy_reset = getattr(self.env, "reset_legacy_policy", None)
        if callable(legacy_reset):
            legacy_reset()
        else:  # dependency-injected offline environments retain the tiny API
            self.env.reset()
        episode_start = self._monotonic()
        previous_action_applied_t_ms: float | None = None
        observations: list[BrowserObservation] = []
        events: list[dict[str, object]] = []
        action_counts: Counter[int] = Counter()
        slot = 0
        terminal: BrowserObservation | None = None
        terminal_observation_t_ms: float | None = None

        try:
            while True:
                deadline = episode_start + slot * self.config.control_ms / 1000.0
                delay = deadline - self._monotonic()
                if delay > 0:
                    await self._sleep(delay)
                elif slot > 0:
                    await self._sleep(0)

                observation = self.env.read_observation()
                observation_t_ms = round(
                    (self._monotonic() - episode_start) * 1000.0, 6
                )
                terminal = observation
                observations.append(observation)
                if observation.state.done:
                    terminal_observation_t_ms = observation_t_ms
                    break

                vector = legacy_observation(observation.raw_body_state)
                inference_started = self._monotonic()
                prediction = self.policy.predict(vector)
                inference_ms = round(
                    (self._monotonic() - inference_started) * 1000.0, 6
                )
                pressed = self.env.set_action(prediction.action_index)
                expected_keys = ACTION_KEYS[prediction.action_index]
                applied_keys = _canonical_keys(pressed)
                if applied_keys != expected_keys:
                    raise RuntimeError(
                        "environment applied a different expert key mask: "
                        f"expected={expected_keys!r}, applied={applied_keys!r}"
                    )
                action_applied_t_ms = round(
                    (self._monotonic() - episode_start) * 1000.0, 6
                )
                action_interval_ms = (
                    None
                    if previous_action_applied_t_ms is None
                    else round(
                        action_applied_t_ms - previous_action_applied_t_ms, 6
                    )
                )
                previous_action_applied_t_ms = action_applied_t_ms
                frame = self.env.capture_frame() if self.config.save_frames else None
                event: dict[str, object] = {
                    "expert_event_version": EXPERT_EVENT_VERSION,
                    "slot": slot,
                    "wall_ts": self._wall_time(),
                    "observation_phase": "pre_action",
                    "scheduled_action_start_ms": slot * self.config.control_ms,
                    "scheduled_action_end_ms": (slot + 1) * self.config.control_ms,
                    "observation_t_ms": observation_t_ms,
                    "action_applied_t_ms": action_applied_t_ms,
                    "schedule_lateness_ms": round(
                        max(
                            0.0,
                            action_applied_t_ms - slot * self.config.control_ms,
                        ),
                        6,
                    ),
                    "action_interval_ms": action_interval_ms,
                    "inference_ms": inference_ms,
                    "action_index": prediction.action_index,
                    "keys": applied_keys,
                    "q_values": [float(value) for value in prediction.q_values],
                    "policy_logits": [
                        float(value) for value in prediction.policy_logits
                    ],
                    "action_probabilities": [
                        float(value) for value in prediction.action_probabilities
                    ],
                    "state_value": prediction.state_value,
                    "sample_uniform": prediction.sample_uniform,
                    "legacy_observation": [float(value) for value in vector],
                    "score": float(observation.state.score),
                    "score_time": float(observation.state.score_time),
                    "torso_x": float(observation.state.torso_x),
                    "torso_y": float(observation.state.torso_y),
                    "features": dict(sorted(observation.state.features.items())),
                    "raw_body_state": observation.raw_body_state,
                    "frame": None,
                    "source": "external_rl_policy_teacher",
                }
                if frame is not None:
                    event["frame"] = self.recorder.save_frame(
                        episode_dir, frame.frame_id, frame.png
                    )
                self.recorder.record_tick(episode_dir, event)
                events.append(event)
                action_counts[prediction.action_index] += 1
                slot += 1
        finally:
            self.env.release_all_keys()

        summary = self._finish_episode(
            episode_number=episode_number,
            episode_start=episode_start,
            observations=observations,
            events=events,
            action_counts=action_counts,
            terminal=terminal,
            terminal_observation_t_ms=terminal_observation_t_ms,
        )
        return self.recorder.finish_episode(episode_dir, summary)

    def _finish_episode(
        self,
        *,
        episode_number: int,
        episode_start: float,
        observations: list[BrowserObservation],
        events: list[dict[str, object]],
        action_counts: Counter[int],
        terminal: BrowserObservation | None,
        terminal_observation_t_ms: float | None,
    ) -> dict[str, object]:
        scalar = [
            {
                "torso_x": float(item.state.torso_x),
                "score_time": float(item.state.score_time),
            }
            for item in observations
        ]
        xs = [item["torso_x"] for item in scalar]
        start_x = xs[0] if xs else 0.0
        relative_xs = [value - start_x for value in xs]
        distance_auc = sum(
            (left_x + right_x)
            * 0.5
            * max(0.0, right["score_time"] - left["score_time"])
            for left_x, right_x, left, right in zip(
                relative_xs,
                relative_xs[1:],
                scalar,
                scalar[1:],
            )
        )
        lateness = [float(event["schedule_lateness_ms"]) for event in events]
        interval_errors = [
            abs(float(event["action_interval_ms"]) - self.config.control_ms)
            for event in events[1:]
        ]
        inference = [float(event["inference_ms"]) for event in events]
        last_state = terminal.state if terminal is not None else None
        terminal_vector = (
            legacy_observation(terminal.raw_body_state)
            if terminal is not None
            else None
        )
        return {
            "expert_episode_summary_version": EXPERT_RUN_VERSION,
            "episode": episode_number,
            "duration_s": round(self._monotonic() - episode_start, 6),
            "game_time_s": float(last_state.score_time) if last_state else 0.0,
            "ticks": len(events),
            "score": float(last_state.score) if last_state else 0.0,
            "start_torso_x": round(start_x, 6) if xs else 0.0,
            "net_distance_m": (
                round(xs[-1] - xs[0], 6) if len(xs) > 1 else 0.0
            ),
            "max_forward_distance_m": (
                round(max(relative_xs), 6) if relative_xs else 0.0
            ),
            "distance_auc_m_s": round(distance_auc, 6),
            "upright_survival_s": (
                float(last_state.score_time) if last_state else 0.0
            ),
            "terminal_reason": (
                "timeout"
                if last_state and last_state.timed_out
                else "game_over"
                if last_state and last_state.done
                else "no_observation"
            ),
            "action_counts": {
                str(index): action_counts[index] for index in sorted(action_counts)
            },
            "max_schedule_lateness_ms": round(max(lateness), 6) if lateness else 0.0,
            "p95_schedule_lateness_ms": round(_percentile(lateness, 0.95), 6),
            "max_action_interval_error_ms": (
                round(max(interval_errors), 6) if interval_errors else 0.0
            ),
            "p95_action_interval_error_ms": round(
                _percentile(interval_errors, 0.95), 6
            ),
            "max_inference_ms": round(max(inference), 6) if inference else 0.0,
            "p95_inference_ms": round(_percentile(inference, 0.95), 6),
            "terminal_observation": (
                {
                    "observation_phase": "post_action_terminal",
                    "observation_t_ms": terminal_observation_t_ms,
                    "score": float(last_state.score),
                    "score_time": float(last_state.score_time),
                    "torso_x": float(last_state.torso_x),
                    "torso_y": float(last_state.torso_y),
                    "done": bool(last_state.done),
                    "timed_out": bool(last_state.timed_out),
                    "features": dict(sorted(last_state.features.items())),
                    "legacy_observation": [
                        float(value) for value in terminal_vector or ()
                    ],
                    "raw_body_state": terminal.raw_body_state,
                }
                if terminal is not None and last_state is not None
                else None
            ),
        }

    def _write_run_summary(
        self,
        *,
        requested_episodes: int,
        summaries: list[dict[str, object]],
        status: str,
        error_type: str | None,
        manifest: dict[str, object] | None,
    ) -> None:
        episode_artifacts: list[dict[str, object]] = []
        for summary in summaries:
            episode_number = int(summary["episode"])
            relative = Path("episodes") / f"{episode_number:04d}"
            events_path = self.recorder.run_dir / relative / "events.jsonl"
            summary_path = self.recorder.run_dir / relative / "summary.json"
            episode_artifacts.append(
                {
                    "episode": episode_number,
                    "split": (
                        "train"
                        if episode_number <= 8
                        else "validation"
                        if episode_number <= 10
                        else "heldout"
                    ),
                    "events_path": (relative / "events.jsonl").as_posix(),
                    "events_sha256": (
                        sha256_bytes(events_path.read_bytes())
                        if events_path.is_file()
                        else None
                    ),
                    "summary_path": (relative / "summary.json").as_posix(),
                    "summary_sha256": (
                        sha256_bytes(summary_path.read_bytes())
                        if summary_path.is_file()
                        else None
                    ),
                }
            )
        metric_names = (
            "net_distance_m",
            "max_forward_distance_m",
            "distance_auc_m_s",
            "upright_survival_s",
        )
        aggregate = (
            {
                name: float(
                    median(float(summary[name]) for summary in summaries)
                )
                for name in metric_names
            }
            if summaries
            else {}
        )
        manifest_path = self.recorder.run_dir / "expert_manifest.json"
        payload = {
            "expert_run_summary_version": EXPERT_RUN_VERSION,
            "run_id": self.recorder.run_id,
            "status": status,
            "requested_episodes": requested_episodes,
            "completed_episodes": len(summaries),
            "checkpoint_sha256": self.policy.checkpoint_sha256,
            "expert_manifest_sha256": (
                sha256_bytes(manifest_path.read_bytes())
                if manifest_path.is_file()
                else None
            ),
            "expert_manifest_canonical_sha256": (
                canonical_sha256(manifest) if manifest is not None else None
            ),
            "episodes": episode_artifacts,
            "aggregate_medians": aggregate,
            "error_type": error_type,
        }
        destination = self.recorder.run_dir / "expert_run_summary.json"
        temporary = self.recorder.run_dir / ".expert_run_summary.json.tmp"
        temporary.write_text(
            json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)


__all__ = [
    "DEFAULT_QWOP_RL_ACER_CHECKPOINT",
    "DEFAULT_QWOP_RL_ACER_CHECKPOINT_SHA256",
    "DEFAULT_QWOP_RL_CHECKPOINT",
    "DEFAULT_QWOP_RL_CHECKPOINT_SHA256",
    "DEFAULT_QWOP_RL_DQN_CHECKPOINT",
    "DEFAULT_QWOP_RL_DQN_CHECKPOINT_SHA256",
    "DEFAULT_QWOP_RL_POLICY_KIND",
    "DEFAULT_QWOP_RL_REPOSITORY",
    "LegacyExpertRunner",
]
