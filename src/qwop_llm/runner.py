"""Coordinates the full run: game loop at 100 ms plus after-episode learning
(design sections 4 and 10).

Single asyncio thread. Blocking Selenium calls are short (screenshot + JS read)
and every tick waits until an absolute monotonic deadline computed from the
episode start, so per-call jitter never accumulates into clock drift.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path

from .actor import ActorClient, ActorRequest, ActorResponse
from .config import Config
from .environment import Frame, QWOPEnvironment
from .learner import Learner, NEUTRAL_POLICY, save_policy_atomic
from .observation import Observation, ObservationBuffer, build_composite
from .recorder import Recorder
from .scheduler import ActionScheduler


class Runner:
    def __init__(self, config: Config):
        self.config = config
        self.env = QWOPEnvironment(config)
        self.actor = ActorClient(config)
        self.learner = Learner(config)
        self.recorder = Recorder(config)
        self.scheduler = ActionScheduler(config)
        self.buffer = ObservationBuffer(config)
        self.policy_text = self._load_or_seed_policy()
        self.policy_version = 0
        self.previous_best: dict | None = None
        # Per-episode state reused across ticks.
        self.ticks: list[dict] = []
        self.episode_dir: Path | None = None

    def _load_or_seed_policy(self) -> str:
        path = Path(self.config.policy_path)
        if path.exists():
            return path.read_text()
        save_policy_atomic(path, NEUTRAL_POLICY)
        return NEUTRAL_POLICY

    async def run(self, episodes: int) -> None:
        self.recorder.write_config(self.config)
        self.recorder.snapshot_policy(self.policy_text)
        try:
            for episode_number in range(1, episodes + 1):
                summary = await self.run_episode(episode_number)
                if self.config.learning_enabled:
                    await self.learn(episode_number, summary)
                self._track_previous_best(summary)
        finally:
            await self.actor.aclose()
            await self.learner.aclose()
            self.env.close()

    # -- one episode ---------------------------------------------------------

    async def run_episode(self, episode_number: int) -> dict:
        cfg = self.config
        self.env.reset()
        self.scheduler.reset(episode_number)
        self.buffer.clear()
        self.ticks = []
        self.episode_dir = self.recorder.episode_dir(episode_number)

        episode_start = time.monotonic()
        fallback_counts = {"hold": 0, "noop_fallback": 0}
        requests = {"sent": 0, "installed": 0, "rejected": 0, "errors": 0}
        inflight: asyncio.Task | None = None
        slot = 0

        try:
            while True:
                deadline = episode_start + slot * cfg.control_ms / 1000.0
                delay = deadline - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)

                scheduled = self.scheduler.action_for_slot(slot)
                pressed = self.env.set_action(scheduled.action_index)
                frame = self.env.capture_frame()
                state = self.env.read_state()

                tick = {
                    "slot": slot,
                    "t_ms": round((time.monotonic() - episode_start) * 1000.0, 1),
                    "wall_ts": time.time(),
                    "action_index": scheduled.action_index,
                    "action": scheduled.label,
                    "keys": "".join(sorted(pressed)),
                    "score": round(state.score, 3),
                    "score_time": round(state.score_time, 2),
                    "torso_x": round(state.torso_x, 3),
                    "torso_y": round(state.torso_y, 3),
                    "done": state.done,
                    "timed_out": state.timed_out,
                    "frame_id": frame.frame_id,
                    "frame": None,
                    "source_request": scheduled.request_id,
                    "source": scheduled.source,
                    "fallback": scheduled.fallback,
                }
                if cfg.save_frames:
                    tick["frame"] = self.recorder.save_frame(
                        self.episode_dir, frame.frame_id, frame.png
                    )
                self.recorder.record_tick(self.episode_dir, tick)
                self.ticks.append(tick)
                self.buffer.add(Observation(slot, frame, scheduled.action_index, state))
                if scheduled.fallback:
                    fallback_counts[scheduled.source] += 1

                if inflight is None and self.scheduler.request_due():
                    request = self._build_request(episode_number, slot)
                    inflight = asyncio.create_task(self.actor.plan(request))
                    target_slot = self.scheduler.mark_request_sent()
                    assert target_slot == request.target_slot
                    requests["sent"] += 1
                    self.recorder.record_actor_request(
                        self.episode_dir,
                        {
                            "event": "sent",
                            "request_id": request.request_id,
                            "episode_id": episode_number,
                            "request_slot": request.request_slot,
                            "target_slot": request.target_slot,
                            "t_ms": round((time.monotonic() - episode_start) * 1000.0, 1),
                        },
                    )

                if inflight is not None and inflight.done():
                    response = inflight.result()
                    inflight = None
                    requests[await self._install(response)] += 1

                if state.done:
                    break
                slot += 1
        finally:
            self.env.release_all_keys()
            if inflight is not None and not inflight.done():
                inflight.cancel()

        return self._finish_episode(
            episode_number, episode_start, fallback_counts, requests
        )

    async def _install(self, response: ActorResponse) -> str:
        """Record a completed actor response; returns the stats bucket."""
        assert self.episode_dir is not None
        record = {
            "event": "completed" if response.ok else "failed",
            "request_id": response.request_id,
            "episode_id": response.episode_id,
            "target_slot": response.target_slot,
            "latency_ms": round(response.latency_ms, 1),
            "model": response.model,
            "error": response.error,
            "raw": response.raw_text[:2000],
            "actions": (
                list(response.action_indices) if response.action_indices else None
            ),
        }
        self.recorder.record_actor_request(self.episode_dir, record)
        if not response.ok:
            return "errors"
        result = self.scheduler.install_plan(
            response.episode_id,
            response.request_id,
            response.target_slot,
            list(response.action_indices or ()),
        )
        if not result.accepted:
            record["event"] = "rejected"
            record["reject_reason"] = result.reason
            self.recorder.record_actor_request(self.episode_dir, record)
            return "rejected"
        return "installed"

    def _build_request(self, episode_number: int, slot: int) -> ActorRequest:
        cfg = self.config
        target_slot = slot + cfg.plan_delay_slots + 1
        frames: list[Frame] = self.buffer.frames_for_offsets(cfg.frame_offsets_ms)
        return ActorRequest(
            request_id=uuid.uuid4().hex[:12],
            episode_id=episode_number,
            request_slot=slot,
            target_slot=target_slot,
            composite_png=build_composite(frames),
            recent_actions=self.scheduler.recent_actions(window_ms=500),
            scheduled_actions=self.scheduler.scheduled_before(target_slot),
            policy_text=self.policy_text,
        )

    def _finish_episode(
        self,
        episode_number: int,
        episode_start: float,
        fallback_counts: dict[str, int],
        requests: dict[str, int],
    ) -> dict:
        ticks = self.ticks
        xs = [float(t["torso_x"]) for t in ticks]
        last = ticks[-1] if ticks else None
        summary = {
            "episode": episode_number,
            "duration_s": round(time.monotonic() - episode_start, 2),
            "ticks": len(ticks),
            "score": last["score"] if last else 0.0,
            "max_distance": round(max(xs), 3) if xs else 0.0,
            "net_distance": round(xs[-1] - xs[0], 3) if len(xs) > 1 else 0.0,
            "terminal_reason": (
                "timeout" if last and last.get("timed_out")
                else "game_over" if last and last.get("done")
                else "no_ticks"
            ),
            "actor_requests": requests,
            "fallback_ticks": fallback_counts,
            "policy_version": self.policy_version,
        }
        assert self.episode_dir is not None
        return self.recorder.finish_episode(self.episode_dir, summary)

    # -- learning ------------------------------------------------------------

    async def learn(self, episode_number: int, summary: dict) -> None:
        assert self.episode_dir is not None
        evidence = self.recorder.build_learner_evidence(
            episode_number,
            self.episode_dir,
            self.ticks,
            summary,
            self.previous_best,
        )
        learner_result = await self.learner.update_policy(
            evidence, self.policy_text, episode_dir=self.episode_dir
        )
        self.recorder.save_learner_output(
            self.episode_dir,
            {
                "ok": learner_result.ok,
                "error": learner_result.error,
                "latency_ms": round(learner_result.latency_ms, 1),
                "model": learner_result.model,
                "new_policy": learner_result.new_policy,
                "raw": learner_result.raw_text,
            },
        )
        if learner_result.ok and learner_result.new_policy:
            self.policy_text = learner_result.new_policy
            self.policy_version += 1
            save_policy_atomic(Path(self.config.policy_path), self.policy_text)
            self.recorder.snapshot_policy(self.policy_text)

    def _track_previous_best(self, summary: dict) -> None:
        best = self.previous_best
        if best is None or summary["net_distance"] > best.get("net_distance", -1e9):
            self.previous_best = summary
