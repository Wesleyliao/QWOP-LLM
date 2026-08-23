"""Observation buffer gating and pane building."""

import io

from PIL import Image

from qwop_llm.config import Config
from qwop_llm.environment import Frame, GameState
from qwop_llm.observation import Observation, ObservationBuffer, build_panes


def _state(x: float = 0.0) -> GameState:
    return GameState(score=0.0, score_time=0.0, torso_x=x, torso_y=-1.0,
                     done=False, timed_out=False)


def _png(width: int = 640, height: int = 400, color=(90, 140, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, "PNG")
    return buf.getvalue()


def _obs(slot: int) -> Observation:
    return Observation(slot, Frame(slot + 1, _png(), 0.0), 10, _state())


def _buffer_with(slots):
    buffer = ObservationBuffer(Config())
    for slot in slots:
        buffer.add(_obs(slot))
    return buffer


def test_returns_none_until_all_offsets_distinct():
    buffer = _buffer_with([0])
    assert buffer.observations_for_offsets((-200, -100, 0)) is None
    buffer.add(_obs(1))
    assert buffer.observations_for_offsets((-200, -100, 0)) is None
    buffer.add(_obs(2))
    chosen = buffer.observations_for_offsets((-200, -100, 0))
    assert chosen is not None
    assert [obs.slot for obs in chosen] == [0, 1, 2]


def test_panes_are_square_and_annotated():
    buffer = _buffer_with([0, 1, 2])
    chosen = buffer.observations_for_offsets((-200, -100, 0))
    panes = build_panes(chosen, (-200, -100, 0), pane_size=(320, 320))
    assert len(panes) == 3
    for png in panes:
        image = Image.open(io.BytesIO(png))
        assert image.size == (320, 320)


def test_panes_differ_by_annotation():
    buffer = _buffer_with([0, 1, 2])
    chosen = buffer.observations_for_offsets((-200, -100, 0))
    panes = build_panes(chosen, (-200, -100, 0))
    assert panes[0] != panes[1] != panes[2]
