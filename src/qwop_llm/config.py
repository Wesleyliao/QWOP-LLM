"""Timings, action space, models, and paths (design sections 5 and 9).

The actor no longer speaks per-tick letters: it proposes macro-actions
(see macros.py) that a deterministic local layer expands into 100 ms
control slots. Timing fields are starting points; the runner adapts the
plan delay to observed actor latency (section 5.1: "measure and tune").
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

# Action space inherited from QWOP-RL: index -> keys held for one control slot.
# The local macro expander speaks letters A..K; K is the empty action ("none").
ACTION_KEYS: tuple[str, ...] = (
    "qw", "qo", "qp", "q", "wo", "wp", "w", "op", "o", "p", "",
)
ACTION_LETTERS: str = "ABCDEFGHIJK"
LETTER_TO_INDEX: dict[str, int] = {letter: i for i, letter in enumerate(ACTION_LETTERS)}
INDEX_TO_LETTER: dict[int, str] = {i: letter for letter, i in LETTER_TO_INDEX.items()}
NOOP_INDEX: int = ACTION_KEYS.index("")
GAME_KEYS: frozenset[str] = frozenset("qwop")


def resolve_api_key(explicit: str | None = None) -> str | None:
    # Google variables win: the default endpoint is Google's
    # OpenAI-compatible layer, so a stale OPENAI_API_KEY must not shadow it.
    return (
        explicit
        or os.environ.get("QWOP_LLM_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )


@dataclass(frozen=True)
class Config:
    # --- timing (section 5.1) ---
    control_ms: int = 100            # one action slot
    plan_every_ms: int = 4000         # cadence for launching actor requests
    plan_delay_ms: int = 500         # floor for how far ahead a new plan starts
    plan_steps: int = 10             # macro-actions per plan
    frame_offsets_ms: tuple[int, ...] = (-200, -100, 0)  # image panes, oldest -> newest
    hold_limit_ticks: int = 3        # repeat-last-action fallback budget (section 5.3)
    macro_slots: int = 5             # control slots covered by one macro-action
    latency_margin_slots: int = 3    # safety slots added over p95 actor latency
    latency_prior_ms: int = 2000      # assumed p95 until real samples exist
    max_episode_secs: float = 120.0

    # --- models / api ---
    api_base_url: str = (
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    api_key: str | None = None       # optional: keyless OpenAI-compatible servers work
    actor_model: str = "gemini-3.7-flash"
    learner_model: str = "gemini-3.7-flash"
    # Gemini thinking levels through the OpenAI-compat layer ("low",
    # "medium", "high"; None omits the field). The actor must pin low:
    # 3.7 defaults to medium, which turns each plan into a slow request.
    actor_reasoning_effort: str | None = "low"
    learner_reasoning_effort: str | None = "medium"
    request_timeout_s: float = 30.0
    use_structured_output: bool = True

    # --- learning gate (incumbent/challenger, section 8) ---
    eval_episodes: int = 2           # max paired rounds per arena decision
    min_eval_rounds: int = 1         # rounds before an early stop may fire
    promotion_margin_m: float = 0.5  # required median net_distance edge to promote;
                                     # derive from your baseline spread, not intuition
    min_plan_fraction_for_learning: float = 0.3  # skip learning when coverage is lower

    # --- browser ---
    headless: bool = False
    game_port: int = 8000
    chrome_binary: str | None = None

    runs_dir: Path = Path("runs")
    prompts_dir: Path = Path("prompts")
    policy_path: Path = Path("POLICY.md")  # seed policy; live copy lives in the run dir
    save_frames: bool = True
    learning_enabled: bool = True
    policy_max_words: int = 400

    # --- derived ---
    @property
    def plan_delay_slots(self) -> int:
        return self.plan_delay_ms // self.control_ms

    @property
    def plan_every_slots(self) -> int:
        return max(1, self.plan_every_ms // self.control_ms)

    @property
    def plan_coverage_slots(self) -> int:
        """Control slots covered by one full plan of macro-actions."""
        return self.plan_steps * self.macro_slots

    @property
    def initial_queue_slots(self) -> int:
        """Noop prefill covers the gap before the first real plan can land."""
        return self.plan_delay_slots + self.plan_coverage_slots

    def validate(self) -> list[str]:
        problems: list[str] = []
        if self.control_ms <= 0:
            problems.append("control_ms must be positive")
        if self.plan_steps <= 0:
            problems.append("plan_steps must be positive")
        if self.macro_slots <= 0:
            problems.append("macro_slots must be positive")
        if self.plan_delay_ms < self.control_ms:
            problems.append("plan_delay_ms must be at least one control slot")
        if self.eval_episodes < 1:
            problems.append("eval_episodes must be at least 1")
        if (
            isinstance(self.max_episode_secs, bool)
            or not isinstance(self.max_episode_secs, (int, float))
            or not math.isfinite(self.max_episode_secs)
            or self.max_episode_secs <= 0
        ):
            problems.append("max_episode_secs must be a finite positive number")
        if any(offset % self.control_ms for offset in self.frame_offsets_ms):
            problems.append("frame_offsets_ms must be multiples of control_ms")
        return problems
