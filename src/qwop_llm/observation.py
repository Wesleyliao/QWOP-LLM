"""Frame ring buffer and three-pane composite for the actor (section 6.1)."""

from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass

from PIL import Image

from .config import Config
from .environment import Frame, GameState


@dataclass(frozen=True)
class Observation:
    slot: int
    frame: Frame
    action_index: int
    state: GameState


class ObservationBuffer:
    """Bounded ring of the most recent per-slot observations."""

    def __init__(self, config: Config, maxlen: int = 64):
        self.config = config
        self._obs: deque[Observation] = deque(maxlen=maxlen)

    def add(self, obs: Observation) -> None:
        self._obs.append(obs)

    def clear(self) -> None:
        self._obs.clear()

    def latest(self) -> Observation | None:
        return self._obs[-1] if self._obs else None

    def frames_for_offsets(self, offsets_ms: tuple[int, ...]) -> list[Frame]:
        """One frame per millisecond offset relative to the newest observation.

        Early in an episode the requested history does not exist yet; clamp to
        the oldest available frame so the composite always has all panes.
        """
        if not self._obs:
            return []
        by_slot = {obs.slot: obs for obs in self._obs}
        slots = sorted(by_slot)
        newest_slot = slots[-1]
        frames: list[Frame] = []
        for offset_ms in offsets_ms:
            target_slot = newest_slot + offset_ms // self.config.control_ms
            eligible = [slot for slot in slots if slot <= target_slot]
            chosen = eligible[-1] if eligible else slots[0]
            frames.append(by_slot[chosen].frame)
        return frames


def build_composite(
    frames: list[Frame],
    pane_height: int = 360,
    gap: int = 8,
    background: tuple[int, int, int] = (24, 24, 24),
) -> bytes:
    """Lay out panes left to right, oldest to newest, as PNG bytes."""
    if not frames:
        raise ValueError("build_composite needs at least one frame")
    panes: list[Image.Image] = []
    for frame in frames:
        image = Image.open(io.BytesIO(frame.png)).convert("RGB")
        width = max(1, round(image.width * pane_height / image.height))
        panes.append(image.resize((width, pane_height)))
    total_width = sum(pane.width for pane in panes) + gap * (len(panes) - 1)
    canvas = Image.new("RGB", (total_width, pane_height), background)
    x = 0
    for pane in panes:
        canvas.paste(pane, (x, 0))
        x += pane.width + gap
    buf = io.BytesIO()
    canvas.save(buf, "PNG")
    return buf.getvalue()
