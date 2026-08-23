"""Timings, action space, models, and paths (design sections 5 and 9)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Action space inherited from QWOP-RL: index -> keys held for one control slot.
# The actor speaks letters A..K; K is the empty action ("none").
ACTION_KEYS: tuple[str, ...] = (
    "qw", "qo", "qp", "q", "wo", "wp", "w", "op", "o", "p", "",
)
ACTION_LETTERS: str = "ABCDEFGHIJK"
LETTER_TO_INDEX: dict[str, int] = {letter: i for i, letter in enumerate(ACTION_LETTERS)}
INDEX_TO_LETTER: dict[int, str] = {i: letter for letter, i in LETTER_TO_INDEX.items()}
NOOP_INDEX: int = ACTION_KEYS.index("")
GAME_KEYS: frozenset[str] = frozenset("qwop")


def resolve_api_key(explicit: str | None = None) -> str | None:
    return (
        explicit
        or os.environ.get("QWOP_LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
    )


@dataclass(frozen=True)
class Config:
    # --- timing (section 5.1) ---
    control_ms: int = 100            # one action slot
    plan_every_ms: int = 300         # cadence for launching actor requests
    plan_delay_ms: int = 500         # how far ahead a new plan starts
    plan_steps: int = 10             # actions per plan
    frame_offsets_ms: tuple[int, ...] = (-200, -100, 0)  # composite panes, oldest -> newest
    hold_limit_ticks: int = 3        # repeat-last-action fallback budget (section 5.3)
    max_episode_secs: float = 120.0

    # --- models / api ---
    api_base_url: str = "https://api.openai.com/v1/"
    api_key: str | None = None
    actor_model: str = "gpt-4o"
    learner_model: str = "gpt-4o"
    request_timeout_s: float = 30.0
    use_structured_output: bool = True

    # --- browser ---
    headless: bool = False
    game_port: int = 8000
    chrome_binary: str | None = None

    # --- io ---
    runs_dir: Path = Path("runs")
    policy_path: Path = Path("POLICY.md")
    prompts_dir: Path = Path("prompts")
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
    def initial_queue_slots(self) -> int:
        """Noop prefill covers the gap before the first real plan can land."""
        return self.plan_delay_slots + self.plan_steps

    def validate(self) -> list[str]:
        problems: list[str] = []
        if self.control_ms <= 0:
            problems.append("control_ms must be positive")
        if self.plan_steps <= 0:
            problems.append("plan_steps must be positive")
        if self.plan_delay_ms < self.control_ms:
            problems.append("plan_delay_ms must be at least one control slot")
        if any(offset % self.control_ms for offset in self.frame_offsets_ms):
            problems.append("frame_offsets_ms must be multiples of control_ms")
        return problems
