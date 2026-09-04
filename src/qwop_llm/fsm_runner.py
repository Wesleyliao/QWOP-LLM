"""Local real-time runner for validated finite-state controllers.

Unlike :mod:`qwop_llm.runner`, this path has no actor or learner client.  Each
tick reads the privileged body-state observation, lets the deterministic FSM
select a key mask, and applies that action for the following 100 ms interval.
The observation, action, and transition trace are recorded in replay order.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
import json
import math
from pathlib import Path
from statistics import median
import time
from typing import Any

from .config import INDEX_TO_LETTER, Config
from .environment import GameState, QWOPEnvironment
from .fsm import ControllerSpec, FSMController
from .provenance import canonical_sha256, sha256_bytes, snapshot_runtime_source
from .recorder import Recorder


# An action is timestamped only after the browser observation and CDP key
# application return.  A 5 ms bound is unrealistically tighter than normal
# browser round-trip jitter; 25 ms still leaves 75% of the 100 ms control
# interval while the separate inter-action gate catches distorted key holds.
TICK_OVERRUN_TOLERANCE_MS = 25.0


def _canonical_key_mask(keys: Any) -> str:
    """Serialize a held-key collection in the controller's q,w,o,p order."""

    return "".join(key for key in "qwop" if key in keys)


class FSMRunner:
    """Execute one frozen controller without any model call on the game path."""

    def __init__(
        self,
        config: Config,
        controller_spec: ControllerSpec,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        wall_time: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        experiment_manifest: Mapping[str, Any] | None = None,
    ):
        config_problems = config.validate()
        if config_problems:
            raise ValueError("invalid FSM runner config: " + "; ".join(config_problems))
        if config.control_ms != controller_spec.tick_ms:
            raise ValueError(
                f"Config.control_ms={config.control_ms} does not match controller "
                f"tick_ms={controller_spec.tick_ms}"
            )
        if experiment_manifest is not None and not isinstance(
            experiment_manifest, Mapping
        ):
            raise TypeError("experiment_manifest must be a mapping")
        if experiment_manifest is not None:
            manifest_hash = experiment_manifest.get("controller_sha256")
            if manifest_hash != controller_spec.sha256:
                raise ValueError(
                    "experiment manifest controller_sha256 does not match the "
                    f"loaded controller: {manifest_hash!r} != {controller_spec.sha256!r}"
                )
        self.config = config
        self.controller_spec = controller_spec
        self.experiment_manifest = (
            json.loads(
                json.dumps(
                    experiment_manifest,
                    allow_nan=False,
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            if experiment_manifest is not None
            else None
        )
        self.controller = FSMController(controller_spec)
        self.env = QWOPEnvironment(config)
        run_id = time.strftime("%Y%m%d-%H%M%S") + (
            f"-fsm-{controller_spec.sha256[:12]}"
        )
        self.recorder = Recorder(config, run_id=run_id)
        self._monotonic = monotonic
        self._wall_time = wall_time
        self._sleep = sleep
        self.ticks: list[dict[str, Any]] = []
        self.episode_dir: Path | None = None

    def _write_controller_artifacts(self) -> None:
        controller_path = self.recorder.run_dir / "controller.json"
        controller_path.write_text(
            self.controller_spec.canonical_json, encoding="utf-8"
        )
        source = snapshot_runtime_source(
            self.recorder.run_dir / "source_snapshot"
        )
        experiment_sha256 = None
        if self.experiment_manifest is not None:
            experiment_sha256 = canonical_sha256(self.experiment_manifest)
            (self.recorder.run_dir / "experiment_manifest.json").write_text(
                json.dumps(
                    self.experiment_manifest,
                    allow_nan=False,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        requested_attribution = bool(
            self.experiment_manifest is not None
            and self.experiment_manifest.get("attribution_eligible") is True
        )
        manifest = {
            "controller_id": self.controller_spec.controller_id,
            "controller_sha256": self.controller_spec.sha256,
            "schema_version": self.controller_spec.schema_version,
            "tick_ms": self.controller_spec.tick_ms,
            "complexity": {
                "states": self.controller_spec.complexity[0],
                "transitions": self.controller_spec.complexity[1],
                "condition_nodes": self.controller_spec.complexity[2],
                "canonical_bytes": self.controller_spec.complexity[3],
            },
            "reachable_states": sorted(self.controller_spec.states),
            "key_masks": sorted(
                {"".join(state.keys) for state in self.controller_spec.states.values()}
            ),
            "referenced_features": sorted(
                self.controller_spec.referenced_features
            ),
            "experiment_manifest": {
                "present": self.experiment_manifest is not None,
                "sha256": experiment_sha256,
                "path": (
                    "experiment_manifest.json"
                    if self.experiment_manifest is not None
                    else None
                ),
            },
            # A copied manifest is evidence, not proof.  Until the runner has a
            # typed verifier for the experiment protocol, ledger chain, prompt,
            # transport, and controller identity, it must never self-promote a
            # run into the attributable set.
            "attribution_eligible": False,
            "attribution_verification": {
                "status": "not_implemented",
                "manifest_requested_eligibility": requested_attribution,
                "reason": "typed experiment-manifest and ledger verification is required",
            },
            "execution_protocol": {
                "version": 1,
                "observation_phase": "pre_action",
                "terminal_observation_location": "episodes/<n>/summary.json",
                "tick_ms": self.controller_spec.tick_ms,
                "tick_overrun_tolerance_ms": TICK_OVERRUN_TOLERANCE_MS,
                "max_episode_secs": self.config.max_episode_secs,
                "frames": "action_start" if self.config.save_frames else "disabled",
                "browser_mode": "headless" if self.config.headless else "visible",
                "browser": getattr(
                    self.env,
                    "browser_provenance",
                    {"status": "not_exposed_by_environment"},
                ),
                "metrics": {
                    "distance_origin": "first_post_reset_torso_x",
                    "distance_auc_clock": "game_score_time",
                },
            },
            "source": source,
            "source_snapshot_path": "source_snapshot",
        }
        (self.recorder.run_dir / "controller_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    async def run(self, episodes: int) -> list[dict[str, Any]]:
        if episodes < 1:
            self.env.close()
            raise ValueError("episodes must be at least 1")
        summaries: list[dict[str, Any]] = []
        status = "failed"
        error_type: str | None = None
        try:
            self.recorder.write_config(self.config)
            self._write_controller_artifacts()
            for episode_number in range(1, episodes + 1):
                summary = await self.run_episode(episode_number)
                summaries.append(summary)
                print(
                    f"fsm episode {episode_number}: "
                    f"net={summary['net_distance']}m "
                    f"max={summary['max_distance']}m "
                    f"ticks={summary['ticks']} "
                    f"controller={self.controller_spec.controller_id}",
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
                self._write_run_summary(
                    requested_episodes=episodes,
                    summaries=summaries,
                    status=status,
                    error_type=error_type,
                )
            finally:
                self.env.close()

    def _write_run_summary(
        self,
        *,
        requested_episodes: int,
        summaries: list[dict[str, Any]],
        status: str,
        error_type: str | None,
    ) -> None:
        """Atomically mark whether the requested multi-episode run completed.

        Episode summaries alone cannot distinguish ``--episodes 1`` from an
        interrupted ``--episodes 3`` run.  The Codex authoring loop therefore
        accepts performance evidence only through this top-level completion
        record and verifies the exact episode/event bytes it names.
        """

        episode_artifacts: list[dict[str, Any]] = []
        for summary in summaries:
            episode_number = summary["episode"]
            relative_dir = Path("episodes") / f"{episode_number:04d}"
            summary_path = self.recorder.run_dir / relative_dir / "summary.json"
            events_path = self.recorder.run_dir / relative_dir / "events.jsonl"
            episode_artifacts.append({
                "episode": episode_number,
                "summary_path": (relative_dir / "summary.json").as_posix(),
                "summary_sha256": (
                    sha256_bytes(summary_path.read_bytes())
                    if summary_path.is_file()
                    else None
                ),
                "events_path": (relative_dir / "events.jsonl").as_posix(),
                "events_sha256": (
                    sha256_bytes(events_path.read_bytes())
                    if events_path.is_file()
                    else None
                ),
            })
        metric_names = (
            "net_distance_m",
            "max_forward_distance_m",
            "distance_auc_m_s",
            "upright_survival_s",
        )
        aggregates = {
            name: float(median(float(summary[name]) for summary in summaries))
            for name in metric_names
        } if summaries else {}
        controller_manifest_path = self.recorder.run_dir / "controller_manifest.json"
        payload = {
            "run_summary_version": 1,
            "run_id": self.recorder.run_id,
            "status": status,
            "requested_episodes": requested_episodes,
            "completed_episodes": len(summaries),
            "controller_id": self.controller_spec.controller_id,
            "controller_sha256": self.controller_spec.sha256,
            "controller_manifest_sha256": (
                sha256_bytes(controller_manifest_path.read_bytes())
                if controller_manifest_path.is_file()
                else None
            ),
            "experiment_manifest_sha256": (
                canonical_sha256(self.experiment_manifest)
                if self.experiment_manifest is not None
                else None
            ),
            "episodes": episode_artifacts,
            "aggregate_medians": aggregates,
            "error_type": error_type,
        }
        destination = self.recorder.run_dir / "fsm_run_summary.json"
        temporary = self.recorder.run_dir / ".fsm_run_summary.json.tmp"
        temporary.write_text(
            json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)

    async def run_episode(self, episode_number: int) -> dict[str, Any]:
        """Run one episode with pre-action observation semantics.

        Each event's scalar/body features describe the state before its action.
        The action is applied immediately after the controller decision; an
        optional frame is captured at action start so screenshot I/O does not
        delay control.  The next event is the resulting scalar observation for
        the preceding action interval.
        """

        cfg = self.config
        self.env.reset()
        self.controller.reset()
        self.ticks = []
        self.episode_dir = self.recorder.episode_dir(episode_number)

        episode_start = self._monotonic()
        slot = 0
        state_tick_counts: Counter[str] = Counter()
        transition_counts: Counter[str] = Counter()
        transition_edge_counts: Counter[str] = Counter()
        observations: list[GameState] = []
        terminal_state: GameState | None = None
        terminal_observation_t_ms: float | None = None
        terminal_schedule_lateness_ms: float | None = None
        previous_action_applied_t_ms: float | None = None

        try:
            while True:
                deadline = episode_start + slot * cfg.control_ms / 1000.0
                delay = deadline - self._monotonic()
                if delay > 0:
                    await self._sleep(delay)
                elif slot > 0:
                    await self._sleep(0)

                state = self.env.read_state()
                terminal_state = state
                observations.append(state)
                if state.done:
                    terminal_observation_t_ms = round(
                        (self._monotonic() - episode_start) * 1000.0, 6
                    )
                    terminal_schedule_lateness_ms = round(
                        max(0.0, terminal_observation_t_ms - slot * cfg.control_ms),
                        6,
                    )
                    break

                decision = self.controller.step(state.features)
                pressed = self.env.set_action(decision.action_index)
                if frozenset(pressed) != frozenset(decision.keys):
                    raise RuntimeError(
                        "environment applied a different key mask than the FSM "
                        f"requested: requested={decision.keys!r}, "
                        f"applied={tuple(sorted(pressed))!r}"
                    )
                action_applied_t_ms = round(
                    (self._monotonic() - episode_start) * 1000.0, 6
                )
                schedule_lateness_ms = round(
                    max(0.0, action_applied_t_ms - slot * cfg.control_ms), 6
                )
                action_interval_ms = (
                    None
                    if previous_action_applied_t_ms is None
                    else round(
                        action_applied_t_ms - previous_action_applied_t_ms, 6
                    )
                )
                previous_action_applied_t_ms = action_applied_t_ms
                action_wall_ts = self._wall_time()
                frame = self.env.capture_frame() if cfg.save_frames else None
                transition = (
                    decision.transition.to_dict() if decision.transition else None
                )
                tick: dict[str, Any] = {
                    "slot": slot,
                    "t_ms": action_applied_t_ms,
                    "wall_ts": action_wall_ts,
                    "observation_phase": "pre_action",
                    "frame_phase": "action_start" if frame else None,
                    "scheduled_action_start_ms": slot * cfg.control_ms,
                    "scheduled_action_end_ms": (slot + 1) * cfg.control_ms,
                    "schedule_lateness_ms": schedule_lateness_ms,
                    "action_applied_t_ms": action_applied_t_ms,
                    "action_interval_ms": action_interval_ms,
                    "action_index": decision.action_index,
                    "action": INDEX_TO_LETTER[decision.action_index],
                    "requested_keys": _canonical_key_mask(decision.keys),
                    "keys": _canonical_key_mask(pressed),
                    "score": round(state.score, 3),
                    "score_time": float(state.score_time),
                    "torso_x": float(state.torso_x),
                    "torso_y": float(state.torso_y),
                    "done": False,
                    "timed_out": False,
                    "features": dict(sorted(state.features.items())),
                    "frame_id": frame.frame_id if frame else None,
                    "frame": None,
                    "source": "fsm",
                    "source_request": None,
                    "fallback": False,
                    "controller_id": decision.controller_id,
                    "controller_sha256": self.controller_spec.sha256,
                    "controller_state": decision.state_name,
                    "controller_state_tick": decision.state_tick,
                    "controller_total_tick": decision.total_tick,
                    "controller_cycle_count": decision.cycle_count,
                    "controller_transition": transition,
                }
                if frame is not None:
                    tick["frame"] = self.recorder.save_frame(
                        self.episode_dir, frame.frame_id, frame.png
                    )
                self.recorder.record_tick(self.episode_dir, tick)
                self.ticks.append(tick)
                state_tick_counts[decision.state_name] += 1
                if decision.transition is not None:
                    transition_counts[decision.transition.kind] += 1
                    transition_edge_counts[
                        f"{decision.transition.kind}:"
                        f"{decision.transition.from_state}->"
                        f"{decision.transition.to_state}"
                    ] += 1
                slot += 1
        finally:
            self.env.release_all_keys()

        summary = self._finish_episode(
            episode_number=episode_number,
            episode_start=episode_start,
            observations=observations,
            terminal_state=terminal_state,
            terminal_observation_t_ms=terminal_observation_t_ms,
            terminal_schedule_lateness_ms=terminal_schedule_lateness_ms,
            state_tick_counts=state_tick_counts,
            transition_counts=transition_counts,
            transition_edge_counts=transition_edge_counts,
        )
        assert self.episode_dir is not None
        return self.recorder.finish_episode(self.episode_dir, summary)

    def _finish_episode(
        self,
        *,
        episode_number: int,
        episode_start: float,
        observations: list[GameState],
        terminal_state: GameState | None,
        terminal_observation_t_ms: float | None,
        terminal_schedule_lateness_ms: float | None,
        state_tick_counts: Counter[str],
        transition_counts: Counter[str],
        transition_edge_counts: Counter[str],
    ) -> dict[str, Any]:
        last = terminal_state
        # Performance summaries are derived from the exact scalar values that
        # were persisted in the replay, rather than from a higher-precision
        # in-memory trajectory that a later verifier cannot reconstruct.
        persisted_observations = [
            {
                "torso_x": float(tick["torso_x"]),
                "score_time": float(tick["score_time"]),
            }
            for tick in self.ticks
        ]
        if last is not None:
            persisted_observations.append({
                "torso_x": float(last.torso_x),
                "score_time": float(last.score_time),
            })
        xs = [item["torso_x"] for item in persisted_observations]
        start_x = xs[0] if xs else 0.0
        relative_xs = [x - start_x for x in xs]
        distance_auc = sum(
            (left_x + right_x)
            * 0.5
            * max(0.0, right_state["score_time"] - left_state["score_time"])
            for left_x, right_x, left_state, right_state in zip(
                relative_xs,
                relative_xs[1:],
                persisted_observations,
                persisted_observations[1:],
            )
        )
        game_time_s = float(last.score_time) if last else 0.0
        max_forward_distance = (
            round(max(relative_xs), 6) if relative_xs else 0.0
        )
        net_distance = (
            round(xs[-1] - xs[0], 6) if len(xs) > 1 else 0.0
        )
        previous_action = self.ticks[-1] if self.ticks else None
        lateness_values = sorted(
            float(tick["schedule_lateness_ms"]) for tick in self.ticks
        )
        tick_overruns = sum(
            value > TICK_OVERRUN_TOLERANCE_MS for value in lateness_values
        )
        p95_lateness = (
            lateness_values[max(0, math.ceil(0.95 * len(lateness_values)) - 1)]
            if lateness_values
            else 0.0
        )
        interval_errors = [
            abs(float(tick["action_interval_ms"]) - self.config.control_ms)
            for tick in self.ticks[1:]
        ]
        if terminal_observation_t_ms is not None and previous_action is not None:
            interval_errors.append(abs(
                terminal_observation_t_ms
                - float(previous_action["action_applied_t_ms"])
                - self.config.control_ms
            ))
        sorted_interval_errors = sorted(interval_errors)
        p95_interval_error = (
            sorted_interval_errors[
                max(0, math.ceil(0.95 * len(sorted_interval_errors)) - 1)
            ]
            if sorted_interval_errors
            else 0.0
        )
        terminal_observation = (
            {
                "observation_phase": (
                    "post_action_terminal" if self.ticks else "initial_terminal"
                ),
                "score": round(last.score, 3),
                "score_time": float(last.score_time),
                "torso_x": float(last.torso_x),
                "torso_y": float(last.torso_y),
                "done": last.done,
                "timed_out": last.timed_out,
                "result_of_slot": (
                    previous_action["slot"] if previous_action is not None else None
                ),
                "scheduled_observation_t_ms": len(self.ticks)
                * self.config.control_ms,
                "observation_t_ms": terminal_observation_t_ms,
                "schedule_lateness_ms": terminal_schedule_lateness_ms,
                "previous_action_hold_ms": (
                    round(
                        terminal_observation_t_ms
                        - float(previous_action["action_applied_t_ms"]),
                        6,
                    )
                    if previous_action is not None
                    and terminal_observation_t_ms is not None
                    else None
                ),
                "previous_controller_state": (
                    previous_action["controller_state"]
                    if previous_action is not None
                    else None
                ),
                "previous_keys": (
                    previous_action["keys"] if previous_action is not None else None
                ),
                "features": dict(sorted(last.features.items())),
            }
            if last is not None
            else None
        )
        return {
            "episode": episode_number,
            "duration_s": round(self._monotonic() - episode_start, 3),
            "game_time_s": game_time_s,
            "upright_survival_s": game_time_s,
            "ticks": len(self.ticks),
            "score": round(last.score, 3) if last else 0.0,
            # Progress metrics are relative to the first post-reset
            # observation.  Absolute torso coordinates are retained only as
            # diagnostics because spawn position may vary between episodes.
            "max_distance": max_forward_distance,
            "max_forward_distance_m": max_forward_distance,
            "min_distance": round(min(relative_xs), 6) if relative_xs else 0.0,
            "start_torso_x": round(start_x, 6) if xs else 0.0,
            "max_torso_x": round(max(xs), 6) if xs else 0.0,
            "net_distance": net_distance,
            "net_distance_m": net_distance,
            "distance_auc_m_s": round(distance_auc, 6),
            "terminal_reason": (
                "timeout" if last and last.timed_out
                else "game_over" if last and last.done
                else "no_observation"
            ),
            "tick_overruns": tick_overruns,
            "tick_overrun_tolerance_ms": TICK_OVERRUN_TOLERANCE_MS,
            "max_schedule_lateness_ms": (
                round(max(lateness_values), 6) if lateness_values else 0.0
            ),
            "p95_schedule_lateness_ms": round(p95_lateness, 6),
            "max_action_interval_error_ms": (
                round(max(sorted_interval_errors), 6)
                if sorted_interval_errors
                else 0.0
            ),
            "p95_action_interval_error_ms": round(p95_interval_error, 6),
            "controller_id": self.controller_spec.controller_id,
            "controller_sha256": self.controller_spec.sha256,
            "controller_schema_version": self.controller_spec.schema_version,
            "controller_tick_fraction": 1.0 if self.ticks else 0.0,
            "controller_state_ticks": dict(sorted(state_tick_counts.items())),
            "controller_transitions": {
                "guard": transition_counts["guard"],
                "timeout": transition_counts["timeout"],
            },
            "controller_transition_edges": dict(
                sorted(transition_edge_counts.items())
            ),
            "controller_cycles": self.controller.cycle_count,
            "terminal_observation": terminal_observation,
        }


__all__ = ["FSMRunner"]
