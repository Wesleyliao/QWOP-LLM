"""Hill-climb search over deterministic macro loops (review points 1 and 4).

The strong null hypothesis against the realtime LLM actor is not uniform
random play but a *fixed rhythmic loop*: the classic QWOP gait is exactly
that. This tool hill-climbs over loops of `--loop-length` macro names,
scoring each candidate as the median net_distance over
`--episodes-per-candidate` episodes, with random restarts when a local
optimum stalls. It needs no API at all.

Interpretation:
- best loop >> LLM actor  -> realtime vision control is decorative; build
  "policy-as-program" instead.
- best loop ~ actor       -> same conclusion, cheaper.
- best loop is poor       -> the vocabulary itself caps performance;
  expand it (parameterized holds/phase overlap) before spending on model
  runs.

Results land in runs/<timestamp>-search-s<seed>/search_summary.json.
"""

from __future__ import annotations

import json
import random
import statistics
import time

from .baseline import play_episode
from .config import Config
from .environment import QWOPEnvironment
from .macros import MACRO_NAMES, expand_macros
from .recorder import Recorder


async def run_search(
    config: Config,
    *,
    loop_length: int = 2,
    episodes_per_candidate: int = 2,
    max_candidates: int = 12,
    seed: int = 0,
) -> dict:
    rng = random.Random(seed)
    env = QWOPEnvironment(config)
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-search-s{seed}"
    recorder = Recorder(config, run_id=run_id)

    evaluated: dict[tuple[str, ...], float] = {}
    trials: list[dict] = []

    async def evaluate(candidate: tuple[str, ...]) -> float:
        if candidate in evaluated:
            return evaluated[candidate]
        nets: list[float] = []
        for _ in range(episodes_per_candidate):
            env.reset()
            summary = await play_episode(
                env, config, lambda: expand_macros(candidate)
            )
            nets.append(summary["net_distance"])
            trials.append({
                "candidate": list(candidate),
                **summary,
            })
        score = statistics.median(nets)
        evaluated[candidate] = score
        print(
            f"search { '+'.join(candidate) }: median net={score:+.2f}m "
            f"({episodes_per_candidate} episode(s))",
            flush=True,
        )
        return score

    def mutate(candidate: tuple[str, ...]) -> tuple[str, ...]:
        out = list(candidate)
        position = rng.randrange(len(out))
        replacement = rng.choice(MACRO_NAMES)
        while replacement == out[position]:
            replacement = rng.choice(MACRO_NAMES)
        out[position] = replacement
        return tuple(out)

    def random_candidate() -> tuple[str, ...]:
        return tuple(rng.choice(MACRO_NAMES) for _ in range(loop_length))

    try:
        # Seed with the classic alternating rhythm plus one random start.
        classic = ("DRIVE_A", "DRIVE_B")[:loop_length]
        current = (
            classic + random_candidate()[len(classic):]
            if len(classic) < loop_length else classic
        )
        budget_used = 0
        best_candidate, best_score = None, float("-inf")
        stall = 0
        while budget_used < max_candidates and stall < 2:
            score = await evaluate(current)
            budget_used += 1
            if score > best_score:
                best_candidate, best_score, stall = current, score, 0
            else:
                stall += 1

            neighbors = []
            seen = set()
            for _ in range(3):
                neighbor = mutate(current)
                if neighbor not in evaluated and neighbor not in neighbors:
                    neighbors.append(neighbor)
                    seen.add(neighbor)

            improved = False
            for neighbor in neighbors:
                if budget_used >= max_candidates:
                    break
                neighbor_score = await evaluate(neighbor)
                budget_used += 1
                if neighbor_score > best_score:
                    best_candidate, best_score = neighbor, neighbor_score
                    current, stall, improved = neighbor, 0, True
            if not improved:
                current = random_candidate()
                stall += 1
    finally:
        env.close()

    ranked = sorted(evaluated.items(), key=lambda kv: kv[1], reverse=True)
    overview = {
        "kind": "macro_loop_hill_climb",
        "loop_length": loop_length,
        "episodes_per_candidate": episodes_per_candidate,
        "candidates_evaluated": len(evaluated),
        "best_loop": list(ranked[0][0]) if ranked else None,
        "best_median_net": ranked[0][1] if ranked else None,
        "ranking": [
            {"loop": list(c), "median_net": s} for c, s in ranked
        ],
    }
    path = recorder.run_dir / "search_summary.json"
    path.write_text(json.dumps(overview, indent=2))
    print(
        f"search done: best loop "
        f"{'+'.join(ranked[0][0]) if ranked else '(none)'} median net="
        f"{ranked[0][1] if ranked else float('nan'):.2f}m -> {path}",
        flush=True,
    )
    return overview
