"""Incumbent/challenger gate for policy updates (review item 5).

Rewriting the only policy after every episode lets noisy evidence cause
drift. The arena instead runs a two-phase protocol:

1. An episode is run with the incumbent policy; the learner drafts a
   challenger from its evidence.
2. The next `eval_episodes` episodes run with the challenger.
3. The challenger is promoted only if its mean metric beats the
   incumbent's mean by `promotion_margin_m` (net_distance, meters).

Episodes whose plan coverage fell below the learning gate are excluded
from both sides: a plan-starved episode says nothing about the policy.
Every decision is appended to the run's policy_log.jsonl and every
policy version is written under run_dir/policies/, so the experiment
trail is replayable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ArenaDecision:
    promoted: bool
    challenger_version: int
    incumbent_version: int
    incumbent_mean: float
    challenger_mean: float
    reason: str


@dataclass
class PolicyArena:
    eval_episodes: int
    promotion_margin_m: float
    metric: str = "net_distance"
    incumbent_version: int = 0
    incumbent_policy: str = ""
    incumbent_scores: list[float] = field(default_factory=list)
    challenger_version: int | None = None
    challenger_policy: str | None = None
    challenger_scores: list[float] = field(default_factory=list)

    def active(self) -> tuple[int, str]:
        """The (version, policy) that should run the next episode."""
        if self.challenger_version is not None:
            return self.challenger_version, self.challenger_policy or ""
        return self.incumbent_version, self.incumbent_policy

    def in_evaluation(self) -> bool:
        return self.challenger_version is not None

    def start_challenger(self, version: int, policy: str) -> None:
        self.challenger_version = version
        self.challenger_policy = policy
        self.challenger_scores = []

    def record(self, summary: dict, coverage_ok: bool) -> ArenaDecision | None:
        """Record one finished episode; returns a decision when the
        evaluation window just completed, else None."""
        score = float(summary.get(self.metric) or 0.0)
        version = int(summary.get("policy_version", -1))
        decision: ArenaDecision | None = None
        if self.challenger_version is not None and version == self.challenger_version:
            if coverage_ok:
                self.challenger_scores.append(score)
            if len(self.challenger_scores) >= self.eval_episodes:
                decision = self._decide()
        elif version == self.incumbent_version and coverage_ok:
            self.incumbent_scores.append(score)
        return decision

    def _decide(self) -> ArenaDecision:
        assert self.challenger_policy is not None
        incumbent_mean = (
            sum(self.incumbent_scores) / len(self.incumbent_scores)
            if self.incumbent_scores else float("-inf")
        )
        challenger_mean = (
            sum(self.challenger_scores) / len(self.challenger_scores)
            if self.challenger_scores else float("-inf")
        )
        if challenger_mean >= incumbent_mean + self.promotion_margin_m:
            decision = ArenaDecision(
                promoted=True,
                challenger_version=self.challenger_version,
                incumbent_version=self.incumbent_version,
                incumbent_mean=incumbent_mean,
                challenger_mean=challenger_mean,
                reason="challenger beat incumbent by the required margin",
            )
            self.incumbent_version = self.challenger_version
            self.incumbent_policy = self.challenger_policy
            self.incumbent_scores = list(self.challenger_scores)
        else:
            decision = ArenaDecision(
                promoted=False,
                challenger_version=self.challenger_version,
                incumbent_version=self.incumbent_version,
                incumbent_mean=incumbent_mean,
                challenger_mean=challenger_mean,
                reason=(
                    "challenger did not beat incumbent by "
                    f"{self.promotion_margin_m} m"
                ),
            )
        # Either way the window is over; the incumbent runs next and a new
        # challenger is drafted from its next episode.
        self.challenger_version = None
        self.challenger_policy = None
        self.challenger_scores = []
        return decision


class PolicyLog:
    """Append-only JSONL record of drafts, evaluations, and decisions."""

    def __init__(self, run_dir: Path):
        self.path = run_dir / "policy_log.jsonl"

    def append(self, event: dict[str, Any]) -> None:
        with self.path.open("a") as fh:
            fh.write(json.dumps(event, default=str) + "\n")

    def save_version(self, run_dir: Path, version: int, policy: str) -> Path:
        directory = run_dir / "policies"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"v{version:03d}.md"
        path.write_text(policy)
        return path
