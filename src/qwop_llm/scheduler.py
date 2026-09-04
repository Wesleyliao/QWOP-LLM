"""Future action queue and request cadence (design sections 5.2 and 5.3).

Pure bookkeeping: the runner advances time by calling action_for_slot() once per
control slot and supplies the slot index explicitly, so the scheduler needs no
clock and tests can drive it deterministically. Slot indices are absolute within
an episode; one slot lasts CONTROL_MS.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ACTION_KEYS, NOOP_INDEX, INDEX_TO_LETTER, Config


@dataclass(frozen=True)
class ScheduledAction:
    slot: int
    action_index: int
    source: str                 # "prefill" | "plan" | "hold" | "noop_fallback"
    request_id: str | None      # plan that supplied this action, if any

    @property
    def fallback(self) -> bool:
        return self.source in ("hold", "noop_fallback")

    @property
    def label(self) -> str:
        return INDEX_TO_LETTER[self.action_index]


@dataclass(frozen=True)
class InstallResult:
    accepted: bool
    reason: str


@dataclass(frozen=True)
class PlanRequest:
    """Everything the actor needs to answer one planning request."""

    request_id: str
    episode_id: int
    request_slot: int
    target_slot: int                        # first slot the returned plan applies to
    recent_actions: list[tuple[int, int]]   # (slot, action_index), oldest -> newest
    scheduled_actions: list[tuple[int, int]]  # already-committed actions before target_slot


@dataclass
class _QueueEntry:
    action_index: int
    source: str
    request_id: str | None


class ActionScheduler:
    def __init__(self, config: Config):
        self.config = config
        self._queue: dict[int, _QueueEntry] = {}
        self._history: list[tuple[int, int]] = []  # every executed (slot, action)
        self.episode_id: int = -1
        self.current_slot: int = -1
        self.last_action: int | None = None
        self._hold_used: int = 0
        self._next_request_slot: int = 0
        self.stats: dict[str, int] = {
            "installed": 0, "rejected": 0, "held": 0, "noop_fallback": 0,
        }

    def reset(self, episode_id: int) -> None:
        """Clear any in-flight plan and prefill with noop (section 5.3)."""
        self.episode_id = episode_id
        self.current_slot = -1
        self.last_action = None
        self._hold_used = 0
        self._next_request_slot = 0
        self._history = []
        self._queue = {
            slot: _QueueEntry(NOOP_INDEX, "prefill", None)
            for slot in range(self.config.initial_queue_slots)
        }

    def action_for_slot(self, slot: int) -> ScheduledAction:
        """Pop the queued action for this slot, or fall back (section 5.3)."""
        self.current_slot = max(self.current_slot, slot)
        entry = self._queue.pop(slot, None)
        if entry is not None:
            self.last_action = entry.action_index
            self._hold_used = 0
            self._history.append((slot, entry.action_index))
            return ScheduledAction(slot, entry.action_index, entry.source, entry.request_id)

        # Plan exhausted while the next answer is still in flight: hold the last
        # action briefly so short inference stalls do not inject spurious noops,
        # then coast on noop until a valid plan arrives.
        if self.last_action is not None and self._hold_used < self.config.hold_limit_ticks:
            self._hold_used += 1
            self.stats["held"] += 1
            self._history.append((slot, self.last_action))
            return ScheduledAction(slot, self.last_action, "hold", None)

        self.stats["noop_fallback"] += 1
        self._history.append((slot, NOOP_INDEX))
        return ScheduledAction(slot, NOOP_INDEX, "noop_fallback", None)

    def install_plan(
        self,
        episode_id: int,
        request_id: str,
        target_slot: int,
        action_indices: list[int],
    ) -> InstallResult:
        """Install a future plan; reject anything stale, malformed, or late."""
        if episode_id != self.episode_id:
            return self._reject("stale_episode")
        if len(action_indices) != self.config.plan_coverage_slots:
            return self._reject("bad_length")
        if any(
            not isinstance(a, int) or not 0 <= a < len(ACTION_KEYS)
            for a in action_indices
        ):
            return self._reject("bad_label")
        # The target slot must still be in the future (section 5.2).
        if target_slot <= self.current_slot:
            return self._reject("stale_target")

        for slot in [s for s in self._queue if s >= target_slot]:
            del self._queue[slot]
        for i, action_index in enumerate(action_indices):
            self._queue[target_slot + i] = _QueueEntry(action_index, "plan", request_id)
        self.stats["installed"] += 1
        return InstallResult(True, "ok")

    def request_due(self) -> bool:
        return self.current_slot >= self._next_request_slot

    def mark_request_sent(self, extra_delay_slots: int = 0) -> int:
        """Arm the cadence timer and return the target slot for the next plan."""
        target_slot = self.next_target_slot(extra_delay_slots)
        self._next_request_slot = self.current_slot + self.config.plan_every_slots
        return target_slot

    def next_target_slot(self, extra_delay_slots: int = 0) -> int:
        """First slot a plan requested right now would apply to.

        The runner raises `extra_delay_slots` above the configured floor
        when observed actor latency demands it (section 5.1: plans must
        start after the answer can plausibly arrive). Slots up to the
        target keep executing the already-scheduled queue while the model
        thinks, so plans never retroactively overwrite committed slots.
        """
        delay = max(self.config.plan_delay_slots, extra_delay_slots)
        return self.current_slot + delay + 1

    def scheduled_before(self, target_slot: int) -> list[tuple[int, int]]:
        """Already-scheduled actions that will execute before the plan starts."""
        return sorted(
            (slot, entry.action_index)
            for slot, entry in self._queue.items()
            if slot < target_slot
        )

    def recent_actions(self, window_ms: int) -> list[tuple[int, int]]:
        span = max(1, window_ms // self.config.control_ms)
        return self._history[-span:]

    def _reject(self, reason: str) -> InstallResult:
        self.stats["rejected"] += 1
        return InstallResult(False, reason)
