"""Scripted baselines over the macro vocabulary (review item 6).

Two modes, both model-free:

- random (default): every plan-length window is a uniformly random macro
  sequence. Establishes the floor: if random sequences already reach
  distance X, an LLM-driven result below X says nothing about the policy.
- --loop "DRIVE_A,DRIVE_B": one fixed macro cycle repeated for the whole
  episode - the strong null hypothesis. The classic QWOP gait is a fixed
  rhythm; if a scripted loop matches or beats the realtime LLM actor,
  the vision layer is decorative and the interesting experiment is
  policy-as-program instead.

Artifacts land under runs/<timestamp>-baseline-s<seed>/ like normal runs,
so baseline numbers and model numbers are directly comparable.
"""

from __future__ import annotations

import asyncio
import json
import random
import time

from .config import INDEX_TO_LETTER, Config
from .environment import QWOPEnvironment
from .macros import MACRO_NAMES, expand_macros
from .recorder import Recorder

async def play_episode(
    env: QWOPEnvironment, config: Config, refill
) -> dict:
    """Play one episode; `refill()` returns per-slot action indices
    whenever the local queue runs dry (a fixed loop, or a fresh random
    plan). Returns a summary dict without episode numbering."""
    start = time.monotonic()
    ticks: list[dict] = []
    slot = 0
    queue: list[int] = []
    try:
        while True:
            deadline = start + slot * config.control_ms / 1000.0
            delay = deadline - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)

            if not queue:
                queue = list(refill())

            action_index = queue.pop(0)
            env.set_action(action_index)
            state = env.read_state()
            ticks.append({
                "slot": slot,
                "action": INDEX_TO_LETTER[action_index],
                "score": round(state.score, 3),
                "torso_x": round(state.torso_x, 3),
                "done": state.done,
                "timed_out": state.timed_out,
            })
            if state.done:
                break
            slot += 1
    finally:
        env.release_all_keys()

    xs = [float(t["torso_x"]) for t in ticks]
    last = ticks[-1] if ticks else None
    return {
        "duration_s": round(time.monotonic() - start, 2),
        "ticks": len(ticks),
        "score": last["score"] if last else 0.0,
        "max_distance": round(max(xs), 3) if xs else 0.0,
        "net_distance": round(xs[-1] - xs[0], 3) if len(xs) > 1 else 0.0,
        "terminal_reason": (
            "timeout" if last and last.get("timed_out")
            else "game_over" if last and last.get("done")
            else "no_ticks"
        ),
    }


async def run_baseline(
    config: Config,
    episodes: int,
    seed: int,
    loop: tuple[str, ...] | None = None,
) -> list[dict]:
    rng = random.Random(seed)
    env = QWOPEnvironment(config)
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-baseline-s{seed}"
    recorder = Recorder(config, run_id=run_id)
    summaries: list[dict] = []
    try:
        for episode_number in range(1, episodes + 1):
            env.reset()
            episode_dir = recorder.episode_dir(episode_number)
            if loop:
                refill = lambda: expand_macros(loop)  # noqa: E731
            else:
                def refill():
                    names = tuple(
                        rng.choice(MACRO_NAMES)
                        for _ in range(config.plan_steps)
                    )
                    return expand_macros(names)
            summary = await play_episode(env, config, refill)
            summary = {"episode": episode_number, **summary,
                       "policy_version": "loop" if loop else "random"}
            recorder.finish_episode(episode_dir, summary)
            summaries.append(summary)
            print(
                f"baseline episode {episode_number}: "
                f"net={summary['net_distance']}m max={summary['max_distance']}m",
                flush=True,
            )
    finally:
        env.close()

    best = max(summaries, key=lambda s: s["max_distance"], default=None)
    overview = {
        "kind": "deterministic_macro_loop" if loop else "random_macro_baseline",
        "loop": list(loop) if loop else None,
        "seed": seed,
        "episodes": len(summaries),
        "mean_net_distance": (
            round(sum(s["net_distance"] for s in summaries) / len(summaries), 3)
            if summaries else None
        ),
        "mean_max_distance": (
            round(sum(s["max_distance"] for s in summaries) / len(summaries), 3)
            if summaries else None
        ),
        "best_net_distance": best["net_distance"] if best else None,
        "best_episode": best["episode"] if best else None,
        "summaries": summaries,
    }
    path = recorder.run_dir / "baseline_summary.json"
    path.write_text(json.dumps(overview, indent=2))
    print(
        f"baseline ({overview['kind']}): mean net="
        f"{overview['mean_net_distance']}m mean max="
        f"{overview['mean_max_distance']}m "
        f"(seed={seed}, {len(summaries)} episodes) -> {path}",
        flush=True,
    )
    return summaries
