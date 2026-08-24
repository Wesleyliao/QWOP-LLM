"""Coordinates the full run: game loop at 100 ms plus gated after-episode
learning (design sections 4 and 10, review items 3 and 5).

Single asyncio thread. Blocking Selenium calls are short (screenshot + JS read)
and every tick waits until an absolute monotonic deadline computed from the
episode start, so per-call jitter never accumulates into clock drift.

Review-driven behavior beyond the original design:
- Plan delay adapts to observed actor latency (p95 + safety margin) so
  plans stop landing stale; planned_tick_fraction is recorded per episode
  and learning is refused when coverage is too low.
- The actor proposes macro-actions; expand_macros() turns them into
  per-slot indices before they reach the scheduler.
- Policy updates go through the incumbent/challenger arena; POLICY.md
  inside the run directory is the only live policy, so separate runs
  never contaminate each other.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path

from .actor import ActorClient, ActorRequest, ActorResponse
from .arena import ArenaDecision, PolicyArena, PolicyLog
from .config import INDEX_TO_LETTER, Config
from .environment import Frame, QWOPEnvironment
from .learner import Learner, NEUTRAL_POLICY
from .observation import Observation, ObservationBuffer, build_panes
from .recorder import Recorder
from .scheduler import ActionScheduler
from .macros import MACRO_SLOTS, expand_macros

def latency_delay_slots(latencies_ms: list[float], config: Config) -> int:
    """Extra delay slots so plans start after p95 latency + safety margin.

    With no samples the configured latency_prior_ms stands in; with fewer
    than 5 samples the maximum seen so far does. Over-delaying early
    costs a later plan start, while under-delaying costs every plan
    until enough samples accumulate. The configured floor
    (plan_delay_ms) applies in the scheduler regardless.
    """
    if not latencies_ms:
        prior = getattr(config, "latency_prior_ms", 0) or 0
        return 0 if prior <= 0 else max(
            0, -(-int(prior + config.latency_margin_slots * config.control_ms)
                 // config.control_ms)
        )
    if len(latencies_ms) < 5:
        p95 = max(latencies_ms)
    else:
        ordered = sorted(latencies_ms)
        p95 = ordered[min(len(ordered) - 1, round(0.95 * len(ordered)) - 1)]
    margin_ms = config.latency_margin_slots * config.control_ms
    return max(0, -(-int(p95 + margin_ms) // config.control_ms))


def local_latency_stats(
    latencies_ms: list[float],
) -> tuple[float | None, float | None]:
    """Episode-local (p50, p95) nearest-rank percentiles."""
    if not latencies_ms:
        return None, None
    ordered = sorted(latencies_ms)

    def q(fraction: float) -> float:
        index = max(0, min(len(ordered) - 1, round(fraction * len(ordered)) - 1))
        return round(ordered[index], 1)

    return q(0.50), q(0.95)


def p95_latency_ms(latencies_ms: list[float]) -> float | None:
    if len(latencies_ms) < 5:
        return None
    ordered = sorted(latencies_ms)
    return round(ordered[min(len(ordered) - 1, round(0.95 * len(ordered)) - 1)], 1)


class Runner:
    def __init__(self, config: Config):
        if config.macro_slots != MACRO_SLOTS:
            raise ValueError(
                f"Config.macro_slots={config.macro_slots} but every macro in "
                f"the vocabulary covers {MACRO_SLOTS} slots; keep them in sync"
            )
        self.config = config
        self.env = QWOPEnvironment(config)
        self.actor = ActorClient(config)
        self.learner = Learner(config)
        self.recorder = Recorder(config)
        self.scheduler = ActionScheduler(config)
        self.buffer = ObservationBuffer(config)
        self.arena = PolicyArena(
            eval_episodes=config.eval_episodes,
            min_eval_rounds=config.min_eval_rounds,
            promotion_margin_m=config.promotion_margin_m,
        )
        self.policy_log = PolicyLog(self.recorder.run_dir)
        self.policy_version = 0
        self._version_counter = 0
        self.policy_text: str = ""
        self.previous_best: dict | None = None
        self.latencies_ms: list[float] = []
        self._episode_latencies: list[float] = []
        self.episode_dir: Path | None = None
        self._episode_usage_tokens = 0

    def _load_or_seed_policy(self) -> str:
        path = Path(self.config.policy_path)
        if path.exists():
            return path.read_text()
        return NEUTRAL_POLICY

    async def run(self, episodes: int) -> None:
        self.policy_text = self._load_or_seed_policy()
        self.arena.incumbent_policy = self.policy_text
        self.recorder.write_config(self.config)
        # The run-local copy is authoritative from here on; the repo-level
        # file was only the seed, so runs never contaminate each other.
        self.recorder.snapshot_policy(self.policy_text)
        self.policy_log.save_version(self.recorder.run_dir, 0, self.policy_text)
        self.policy_log.append({"event": "run_start", "seed_version": 0})
        try:
            summaries = []
            for episode_number in range(1, episodes + 1):
                version, policy = self.arena.active()
                self.policy_version, self.policy_text = version, policy
                summary = await self.run_episode(episode_number)
                summaries.append(summary)
                print(
                    f"episode {episode_number}: net={summary['net_distance']}m "
                    f"max={summary['max_distance']}m "
                    f"fraction={summary['planned_tick_fraction']:.2f} "
                    f"policy_v{self.policy_version} "
                    f"requests={summary['actor_requests']}",
                    flush=True,
                )
                await self._after_episode(episode_number, summary)
                self._track_previous_best(summary)
            return summaries
        finally:
            await self.actor.aclose()
            await self.learner.aclose()
            self.env.close()

    # -- latency adaptation (review item 3) ----------------------------------

    def _record_latency(self, latency_ms: float) -> None:
        self.latencies_ms.append(latency_ms)
        if len(self.latencies_ms) > 40:
            del self.latencies_ms[: len(self.latencies_ms) - 40]

    def _latency_delay_slots(self) -> int:
        return latency_delay_slots(self.latencies_ms, self.config)

    # -- one episode ---------------------------------------------------------

    async def run_episode(self, episode_number: int) -> dict:
        cfg = self.config
        self.env.reset()
        self.scheduler.reset(episode_number)
        self.buffer.clear()
        self.ticks = []
        self.episode_dir = self.recorder.episode_dir(episode_number)

        episode_start = time.monotonic()
        fallback_counts: dict[str, int] = {}
        requests = {
            "sent": 0, "installed": 0, "rejected": 0, "errors": 0, "canceled": 0,
        }
        self._episode_latencies = []
        self._episode_usage_tokens = 0
        planned_ticks = 0
        inflight: asyncio.Task | None = None
        slot = 0
        tick_overruns = 0
        try:
            while True:
                deadline = episode_start + slot * cfg.control_ms / 1000.0
                delay = deadline - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                else:
                    # Sync Selenium work ate this tick's budget. Yield one
                    # turn so the in-flight actor task keeps making
                    # progress instead of inheriting our latency.
                    tick_overruns += 1
                    await asyncio.sleep(0)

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
                if scheduled.source == "plan":
                    planned_ticks += 1
                elif scheduled.fallback:
                    fallback_counts[scheduled.source] = (
                        fallback_counts.get(scheduled.source, 0) + 1
                    )

                if (
                    inflight is None
                    and self.scheduler.request_due()
                    # Never send a request whose panes would repeat one frame.
                    and self.buffer.observations_for_offsets(cfg.frame_offsets_ms)
                    is not None
                ):
                    request = self._build_request(episode_number, slot)
                    inflight = asyncio.create_task(self.actor.plan(request))
                    target_slot = self.scheduler.mark_request_sent(
                        self._latency_delay_slots()
                    )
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
                # sent != installed + rejected + errors: the response never
                # arrived before the episode ended.
                requests["canceled"] += 1

        return self._finish_episode(
            episode_number,
            episode_start,
            fallback_counts,
            requests,
            planned_ticks,
            tick_overruns,
        )

    async def _install(self, response: ActorResponse) -> str:
        """Record a completed actor response; returns the stats bucket."""
        assert self.episode_dir is not None
        if response.ok:
            # A 429/503 round trip is provider congestion, not actor
            # latency; feeding it to the adaptive delay would make the
            # scheduler think plans can start earlier than they can.
            self._record_latency(response.latency_ms)
            self._episode_latencies.append(response.latency_ms)
            if isinstance((response.usage or {}).get("total_tokens"), (int, float)):
                self._episode_usage_tokens += int(response.usage["total_tokens"])
        usage = response.usage if response.ok else None
        record = {
            "event": "completed" if response.ok else "failed",
            "request_id": response.request_id,
            "episode_id": response.episode_id,
            "target_slot": response.target_slot,
            "latency_ms": round(response.latency_ms, 1),
            "model": response.model,
            "usage": usage,
            "error": response.error,
            "raw": response.raw_text[:2000],
            "actions": list(response.actions) if response.actions else None,
        }
        self.recorder.record_actor_request(self.episode_dir, record)
        if not response.ok:
            return "errors"
        assert response.actions is not None
        try:
            indices = list(expand_macros(response.actions))
        except ValueError as exc:
            record["event"] = "rejected"
            record["reject_reason"] = f"bad_macro: {exc}"
            self.recorder.record_actor_request(self.episode_dir, record)
            return "rejected"
        result = self.scheduler.install_plan(
            response.episode_id,
            response.request_id,
            response.target_slot,
            indices,
        )
        if not result.accepted:
            record["event"] = "rejected"
            record["reject_reason"] = result.reason
            self.recorder.record_actor_request(self.episode_dir, record)
            return "rejected"
        return "installed"

    def _state_text(self) -> str:
        obs = self.buffer.latest()
        if obs is None:
            return "(unknown)"
        observations = list(self.buffer._obs)
        velocity = ""
        if len(observations) >= 2:
            prev, cur = observations[-2], observations[-1]
            dt_s = max((cur.slot - prev.slot) * self.config.control_ms / 1000.0, 1e-6)
            # torso_x delta spans dt_s of simulated time; label real m/s.
            vx = (cur.state.torso_x - prev.state.torso_x) / dt_s
            velocity = f" vx={vx:+.2f}m/s"
        return (
            f"t={obs.state.score_time:.1f}s torso_x={obs.state.torso_x:+.3f}m "
            f"torso_y={obs.state.torso_y:+.3f}m{velocity} "
            f"score={obs.state.score:.2f}"
        )

    def _build_request(self, episode_number: int, slot: int) -> ActorRequest:
        cfg = self.config
        extra_delay = self._latency_delay_slots()
        target_slot = self.scheduler.next_target_slot(extra_delay)
        observations = self.buffer.observations_for_offsets(cfg.frame_offsets_ms)
        assert observations is not None  # dispatch gate checked this
        panes = build_panes(observations, cfg.frame_offsets_ms)
        labels = tuple(
            f"image {i + 1}: t{offset:+d}ms, action "
            f"{INDEX_TO_LETTER[obs.action_index]} was active"
            for i, (obs, offset) in enumerate(zip(observations, cfg.frame_offsets_ms))
        )
        return ActorRequest(
            request_id=uuid.uuid4().hex[:12],
            episode_id=episode_number,
            request_slot=slot,
            target_slot=target_slot,
            frame_panes=tuple(panes),
            pane_labels=labels,
            state_text=self._state_text(),
            recent_actions=", ".join(
                f"{s}:{INDEX_TO_LETTER[a]}"
                for s, a in self.scheduler.recent_actions(window_ms=500)
            )
            or "(none)",
            scheduled_actions=", ".join(
                f"{s}:{INDEX_TO_LETTER[a]}"
                for s, a in self.scheduler.scheduled_before(target_slot)[-10:]
            )
            or "(none)",
            policy_text=self.policy_text,
        )

    def _finish_episode(
        self,
        episode_number: int,
        episode_start: float,
        fallback_counts: dict[str, int],
        requests: dict[str, int],
        planned_ticks: int,
        tick_overruns: int,
    ) -> dict:
        ticks = self.ticks
        xs = [float(t["torso_x"]) for t in ticks]
        p50, p95 = local_latency_stats(self._episode_latencies)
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
            "usage_tokens_total": self._episode_usage_tokens,
            "tick_overruns": tick_overruns,
            "actor_latency_p95_ms": p95,  # this episode only
            "run_actor_latency_p95_ms": p95_latency_ms(self.latencies_ms),
            "policy_version": self.policy_version,
            "planned_tick_fraction": (
                round(planned_ticks / len(ticks), 3) if ticks else 0.0
            ),
        }
        assert self.episode_dir is not None
        return self.recorder.finish_episode(self.episode_dir, summary)

    # -- gated learning (review items 3 and 5) --------------------------------

    async def _after_episode(self, episode_number: int, summary: dict) -> None:
        if not self.config.learning_enabled:
            return
        fraction = summary["planned_tick_fraction"]
        coverage_ok = fraction >= self.config.min_plan_fraction_for_learning
        decision = self.arena.record(summary, coverage_ok)
        if decision is not None:
            self._apply_decision(episode_number, decision)
        if self.arena.in_evaluation():
            if not coverage_ok:
                # Paired protocol: a plan-starved episode is excluded from
                # both windows and the same side runs again.
                print(
                    f"episode {episode_number}: evaluation episode skipped "
                    f"(coverage {fraction:.2f} below gate); side will be "
                    "replayed",
                    flush=True,
                )
                self.policy_log.append({
                    "event": "eval_skipped", "episode": episode_number,
                    "planned_tick_fraction": fraction,
                })
            return
        # Incumbent episode: draft a challenger from this evidence.
        if not coverage_ok:
            message = (
                f"skip draft: planned_tick_fraction {fraction:.2f} below gate "
                f"{self.config.min_plan_fraction_for_learning:.2f}"
            )
            print(f"episode {episode_number}: {message}", flush=True)
            self.policy_log.append({
                "event": "draft_skipped", "episode": episode_number,
                "planned_tick_fraction": fraction, "reason": message,
            })
            return
        await self._draft_challenger(episode_number, summary)

    async def _draft_challenger(self, episode_number: int, summary: dict) -> None:
        assert self.episode_dir is not None
        evidence = self.recorder.build_learner_evidence(
            episode_number,
            self.episode_dir,
            self.ticks,
            summary,
            self.previous_best,
        )
        history = self._policy_history_text()
        learner_result = await self.learner.update_policy(
            evidence, self.policy_text, episode_dir=self.episode_dir,
            history=history,
        )
        self.recorder.save_learner_output(
            self.episode_dir,
            {
                "episode": episode_number,
                "drafted_version": (
                    self._version_counter + 1 if learner_result.ok else None
                ),
                "active_version": self.policy_version,
                "ok": learner_result.ok,
                "error": learner_result.error,
                "latency_ms": round(learner_result.latency_ms, 1),
                "model": learner_result.model,
                "new_policy": learner_result.new_policy,
                "raw": learner_result.raw_text,
                "history_shown": history.splitlines(),
            },
        )
        if learner_result.ok and learner_result.new_policy:
            self._version_counter += 1
            version = self._version_counter
            self.policy_log.save_version(
                self.recorder.run_dir, version, learner_result.new_policy
            )
            self.arena.start_challenger(version, learner_result.new_policy)
            self.policy_log.append({
                "event": "draft", "episode": episode_number,
                "challenger_version": version,
                "incumbent_version": self.arena.incumbent_version,
                "eval_episodes": self.config.eval_episodes,
            })
            print(
                f"episode {episode_number}: drafted challenger v{version} "
                f"(paired evaluation: up to {self.config.eval_episodes} "
                "incumbent-vs-challenger rounds)",
                flush=True,
            )
        else:
            self.policy_log.append({
                "event": "draft_failed", "episode": episode_number,
                "error": learner_result.error,
            })
            print(
                f"episode {episode_number}: draft failed "
                f"({learner_result.error}); keeping incumbent",
                flush=True,
            )

    def _apply_decision(self, episode_number: int, decision: ArenaDecision) -> None:
        # On promote the arena already adopted the challenger as incumbent;
        # on revert we restore the incumbent text for upcoming episodes.
        self.policy_text = self.arena.incumbent_policy
        if decision.promoted:
            print(
                f"episode {episode_number}: PROMOTED v{decision.challenger_version} "
                f"(median {decision.challenger_median:+.2f}m vs "
                f"{decision.incumbent_median:+.2f}m over {decision.rounds} "
                f"round(s){', early stop' if decision.stopped_early else ''})",
                flush=True,
            )
        else:
            print(
                f"episode {episode_number}: kept v{decision.incumbent_version} "
                f"(median {decision.incumbent_median:+.2f}m vs challenger "
                f"{decision.challenger_median:+.2f}m over {decision.rounds} "
                f"round(s)): {decision.reason}",
                flush=True,
            )
        self.recorder.snapshot_policy(self.policy_text)
        self.policy_log.append({
            "event": "decision", "episode": episode_number,
            "promoted": decision.promoted,
            "incumbent_version": decision.incumbent_version,
            "challenger_version": decision.challenger_version,
            "incumbent_median": decision.incumbent_median,
            "challenger_median": decision.challenger_median,
            "rounds": decision.rounds,
            "stopped_early": decision.stopped_early,
            "reason": decision.reason,
        })

    def _policy_history_text(self, limit: int = 12) -> str:
        """Compact experiment trail shown to the learner.

        The learner must know what was already tried and rejected, or it
        re-proposes the same failed change every cycle: this history is
        the actual in-context learning signal across episodes.
        """
        path = self.recorder.run_dir / "policy_log.jsonl"
        if not path.exists():
            return "(no prior experiment history)"
        events = [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]
        lines: list[str] = []
        for event in events[-limit:]:
            kind = event.get("event")
            if kind == "decision":
                lines.append(
                    f"v{event['challenger_version']} vs v{event['incumbent_version']}: "
                    f"{'PROMOTED' if event['promoted'] else 'REVERTED'} "
                    f"(median {event['challenger_median']:+.2f}m vs "
                    f"{event['incumbent_median']:+.2f}m over {event['rounds']} rounds)"
                )
            elif kind == "draft_skipped":
                lines.append(
                    f"ep{event['episode']}: no draft - plan coverage "
                    f"{event['planned_tick_fraction']:.2f} too low to learn from"
                )
            elif kind == "draft_failed":
                lines.append(
                    f"ep{event['episode']}: learner failed ({event['error']})"
                )
        return "\n".join(lines) or "(no prior experiment history)"
    def _track_previous_best(self, summary: dict) -> None:
        best = self.previous_best
        if best is None or summary["net_distance"] > best.get("net_distance", -1e9):
            self.previous_best = summary
