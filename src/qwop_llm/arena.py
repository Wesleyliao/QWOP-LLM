"""Incumbent/challenger gate for policy updates (review items 2 and 5).

QWOP episode distances are high-variance and heavy-tailed, so a mean
over a fixed two-episode window promotes mostly on noise. The arena
therefore runs a matched, interleaved comparison with *sequential*
stopping:

1. An episode is run with the incumbent policy; the learner drafts a
   challenger from its evidence.
2. The arena plays paired rounds - one incumbent episode followed by one
   challenger episode - so both sides are scored over equal numbers of
   fresh, same-era episodes.
3. After every round it compares medians. If the difference already
   clears `promotion_margin_m` in either direction, the decision fires
   immediately (no budget wasted on a foregone conclusion). Otherwise
   rounds continue up to `eval_episodes` (the budget), where the median
   comparison decides.

Set `promotion_margin_m` from the per-episode distance spread of your
baseline runs (`runs/*baseline*/baseline_summary.json` reports the
distribution), not from intuition about what "better" means.

Episodes whose plan coverage fell below the learning gate are excluded
from both sides and replayed: a plan-starved episode says nothing about
either policy, so it must not consume a round.
Every decision is appended to the run's policy_log.jsonl and every
policy version is written under run_dir/policies/, so the experiment
trail is replayable.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ArenaDecision:
    promoted: bool
    challenger_version: int
    incumbent_version: int
    incumbent_median: float
    challenger_median: float
    rounds: int
    stopped_early: bool
    reason: str


@dataclass
class PolicyArena:
    eval_episodes: int              # max paired rounds per decision (budget)
    promotion_margin_m: float
    min_eval_rounds: int = 1        # rounds before an early stop may fire
    metric: str = "net_distance"
    incumbent_version: int = 0
    incumbent_policy: str = ""
    # Scores from the most recent completed window on each side; kept for
    # observability, never mixed into a later decision.
    incumbent_scores: list[float] = field(default_factory=list)
    challenger_version: int | None = None
    challenger_policy: str | None = None
    challenger_scores: list[float] = field(default_factory=list)
    # Fresh post-draft evidence for the current comparison.
    incumbent_window: list[float] = field(default_factory=list)
    _next_side: str = "incumbent"

    def active(self) -> tuple[int, str]:
        """The (version, policy) that should run the next episode."""
        if self.challenger_version is not None:
            if self._next_side == "incumbent":
                return self.incumbent_version, self.incumbent_policy
            return self.challenger_version, self.challenger_policy or ""
        return self.incumbent_version, self.incumbent_policy

    def in_evaluation(self) -> bool:
        return self.challenger_version is not None

    def start_challenger(self, version: int, policy: str) -> None:
        self.challenger_version = version
        self.challenger_policy = policy
        self.challenger_scores = []
        self.incumbent_window = []
        self._next_side = "incumbent"

    def record(self, summary: dict, coverage_ok: bool) -> ArenaDecision | None:
        """Record one finished episode; returns a decision when the
        paired evaluation just completed, else None."""
        score = float(summary.get(self.metric) or 0.0)
        version = int(summary.get("policy_version", -1))
        decision: ArenaDecision | None = None
        if self.challenger_version is not None:
            if not coverage_ok:
                return None  # replay the same side; no round consumed
            if version == self.incumbent_version and self._next_side == "incumbent":
                self.incumbent_window.append(score)
                self._next_side = "challenger"
            elif (
                version == self.challenger_version
                and self._next_side == "challenger"
            ):
                self.challenger_scores.append(score)
                self._next_side = "incumbent"
                rounds = len(self.challenger_scores)
                if rounds >= max(1, self.min_eval_rounds):
                    diff = (
                        statistics.median(self.challenger_scores)
                        - statistics.median(self.incumbent_window)
                    )
                    if abs(diff) >= self.promotion_margin_m:
                        return self._decide(stopped_early=True)
                if rounds >= self.eval_episodes:
                    decision = self._decide(stopped_early=False)
            # Any other combination means the wrong policy ran an episode;
            # leave the windows untouched rather than poison the comparison.
        elif version == self.incumbent_version and coverage_ok:
            self.incumbent_scores.append(score)
        return decision

    def _decide(self, *, stopped_early: bool) -> ArenaDecision:
        assert self.challenger_policy is not None
        incumbent_median = statistics.median(self.incumbent_window)
        challenger_median = statistics.median(self.challenger_scores)
        rounds = len(self.challenger_scores)
        promoted = challenger_median >= incumbent_median + self.promotion_margin_m
        window = f"{rounds} paired round(s)"
        if promoted:
            decision = ArenaDecision(
                promoted=True,
                challenger_version=self.challenger_version,
                incumbent_version=self.incumbent_version,
                incumbent_median=incumbent_median,
                challenger_median=challenger_median,
                rounds=rounds,
                stopped_early=stopped_early,
                reason=(
                    f"challenger beat incumbent by the required margin "
                    f"({window}, {'early stop' if stopped_early else 'budget'})"
                ),
            )
            self.incumbent_version = self.challenger_version
            self.incumbent_policy = self.challenger_policy
            self.incumbent_scores = list(self.challenger_scores)
        else:
            decision = ArenaDecision(
                promoted=False,
                challenger_version=self.challenger_version,
                incumbent_version=self.incumbent_version,
                incumbent_median=incumbent_median,
                challenger_median=challenger_median,
                rounds=rounds,
                stopped_early=stopped_early,
                reason=(
                    f"challenger did not beat incumbent by "
                    f"{self.promotion_margin_m} m ({window}, "
                    f"{'early stop' if stopped_early else 'budget'})"
                ),
            )
            self.incumbent_scores = list(self.incumbent_window)
        # Either way the window is over; the incumbent runs next and a new
        # challenger is drafted from its next episode.
        self.challenger_version = None
        self.challenger_policy = None
        self.challenger_scores = []
        self.incumbent_window = []
        self._next_side = "incumbent"
        return decision


class PolicyLog:
    """Append-only JSONL record of drafts, evaluations, and decisions."""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir

    def save_version(self, run_dir: Path, version: int, text: str) -> Path:
        policies = run_dir / "policies"
        policies.mkdir(parents=True, exist_ok=True)
        path = policies / f"v{version:03d}.md"
        path.write_text(text)
        return path

    def append(self, event: dict) -> None:
        path = self.run_dir / "policy_log.jsonl"
        with path.open("a") as fh:
            fh.write(json.dumps(event) + "\n")
