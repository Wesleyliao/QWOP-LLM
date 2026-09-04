"""Actor-facing state text: velocity must be real metres per second.

Regression for review item 1: the torso_x delta over one 100 ms
observation was labelled m/s without dividing by the interval (10x too
small, and misleading whenever observations skip slots).
"""

from dataclasses import dataclass

from qwop_llm.config import Config
from qwop_llm.observation import Observation
from qwop_llm.runner import Runner


@dataclass
class _State:
    torso_x: float
    torso_y: float = 0.0
    score: float = 0.0
    score_time: float = 0.0


def _runner_like_buffer(pairs: list[tuple[int, float]]):
    """Minimal stand-in exposing latest() and _obs like ObservationBuffer."""
    obs = [
        Observation(slot=slot, frame=None, action_index=10, state=_State(torso_x=x))
        for slot, x in pairs
    ]

    class _Buffer:
        _obs = obs

        def latest(self):
            return obs[-1]

    return _Buffer()


def test_velocity_divides_by_observation_interval():
    config = Config()
    runner = Runner.__new__(Runner)  # skip browser setup; only text is tested
    runner.buffer = _runner_like_buffer([(10, 2.00), (11, 2.15)])
    runner.config = config
    # +0.15 m across one 100 ms slot -> +1.50 m/s, not +0.15.
    assert "vx=+1.50m/s" in runner._state_text()


def test_velocity_uses_actual_slot_gap():
    runner = Runner.__new__(Runner)
    runner.buffer = _runner_like_buffer([(20, 5.00), (23, 4.55)])
    runner.config = Config()
    # -0.45 m across three 100 ms slots -> -1.50 m/s.
    assert "vx=-1.50m/s" in runner._state_text()
