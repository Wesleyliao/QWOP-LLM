"""Frame ring buffer and annotated image panes for the actor (section 6.1).

The game camera keeps the athlete near the horizontal center of the canvas,
so each pane crops a square around the center instead of shipping the full
wide frame. Panes are annotated with their relative time and the action
that was active during that interval, and sent as separate images: three
roughly square images resolve limbs far better than one wide strip.
"""

from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass

from PIL import Image, ImageDraw

from .config import INDEX_TO_LETTER, Config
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

    def observations_for_offsets(
        self, offsets_ms: tuple[int, ...]
    ) -> list[Observation] | None:
        """One observation per millisecond offset, oldest -> newest.

        Returns None until every offset resolves to a distinct slot: the
        first request of an episode would otherwise repeat the same early
        frame in all panes and teach the model nothing about motion.
        """
        if not self._obs:
            return None
        by_slot = {obs.slot: obs for obs in self._obs}
        slots = sorted(by_slot)
        newest_slot = slots[-1]
        chosen: list[Observation] = []
        for offset_ms in offsets_ms:
            target_slot = newest_slot + offset_ms // self.config.control_ms
            eligible = [slot for slot in slots if slot <= target_slot]
            if not eligible:
                return None
            chosen.append(by_slot[eligible[-1]])
        if len({obs.slot for obs in chosen}) != len(offsets_ms):
            return None
        return chosen


def build_panes(
    observations: list[Observation],
    offsets_ms: tuple[int, ...],
    pane_size: tuple[int, int] = (320, 320),
) -> list[bytes]:
    """Crop, resize, and annotate one PNG per observation, oldest -> newest.

    The crop is a centered square: the game camera tracks the athlete, so
    the interesting region stays near the horizontal center of the canvas.
    """
    if len(observations) != len(offsets_ms):
        raise ValueError("need one offset per observation")
    panes: list[bytes] = []
    for obs, offset_ms in zip(observations, offsets_ms):
        image = Image.open(io.BytesIO(obs.frame.png)).convert("RGB")
        side = min(image.width, image.height)
        left = (image.width - side) // 2
        top = (image.height - side) // 2
        pane = image.crop((left, top, left + side, top + side)).resize(pane_size)
        draw = ImageDraw.Draw(pane)
        label = f"t{offset_ms:+d}ms  act={INDEX_TO_LETTER[obs.action_index]}"
        bbox = draw.textbbox((0, 0), label)
        draw.rectangle((0, 0, bbox[2] + 8, bbox[3] + 6), fill=(0, 0, 0))
        draw.text((4, 2), label, fill=(255, 255, 80))
        buf = io.BytesIO()
        pane.save(buf, "PNG")
        panes.append(buf.getvalue())
    return panes
