"""Integration test: drive the real run_episode loop without a browser.

The episode loop has twice drifted while every pure-component unit test
stayed green (reviewer blocker; design doc section 10: "test it using a
fake actor with random delays"). This module runs the real Runner against
a scripted QWOPEnvironment stand-in and a fake actor whose response delay
is configurable, then asserts the observable contract:

- slots advance and the episode terminates at the scripted game-over,
- actor responses install as plans (and late ones count as canceled),
- the episode summary carries the fields the arena keys on
  (policy_version), so challenger evaluation cannot silently deadlock.
"""

from __future__ import annotations

import asyncio
import io
import time
from pathlib import Path

import pytest
from PIL import Image

from qwop_llm.actor import ActorResponse
from qwop_llm.config import Config
from qwop_llm.runner import Runner

_REPO = Path(__file__).resolve().parent.parent


def _tiny_png() -> bytes:
    buf = io.BytesIO()
    Image.new("L", (64, 48), 128).save(buf, format="PNG")
    return buf.getvalue()


_TINY_PNG = _tiny_png()


class _FakeState:
    def __init__(self, slot: int, done: bool):
        self.torso_x = 2.5 + slot * 0.01
        self.torso_y = -1.0
        self.score = 0.3
        self.score_time = slot * 0.1
        self.done = done
        self.timed_out = False


class _FakeFrame:
    def __init__(self, frame_id: int):
        self.frame_id = frame_id
        self.png = _TINY_PNG


class _FakeEnvironment:
    """Ends the episode with done=True at ``end_slot``."""

    def __init__(self, end_slot: int):
        self.end_slot = end_slot
        self._slot = 0

    def reset(self):
        self._slot = 0

    def set_action(self, action_index: int):
        return {"q"} if action_index < 10 else set()

    def capture_frame(self):
        frame = _FakeFrame(self._slot)
        self._slot += 1
        return frame

    def read_state(self):
        # One state read behind the frame counter, like the real loop.
        slot = max(self._slot - 1, 0)
        return _FakeState(slot, done=slot >= self.end_slot)

    def release_all_keys(self):
        pass

    def close(self):
        pass


class _FakeActor:
    def __init__(self, delay_s: float, plan_steps: int):
        self.delay_s = delay_s
        self.plan_steps = plan_steps

    async def plan(self, request) -> ActorResponse:
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        actions = tuple(["DRIVE_A"] * self.plan_steps)
        return ActorResponse(
            request_id=request.request_id,
            episode_id=request.episode_id,
            target_slot=request.target_slot,
            ok=True,
            actions=actions,
            error=None,
            raw_text=" ".join(actions),
            latency_ms=self.delay_s * 1000.0,
            model="fake",
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    async def aclose(self):
        pass


def _build_runner(tmp_path, end_slot: int, delay_s: float) -> Runner:
    config = Config(
        runs_dir=tmp_path / "runs",
        prompts_dir=_REPO / "prompts",
        save_frames=False,
        learning_enabled=False,
        latency_prior_ms=0,
    )
    original_env = Runner.__init__.__globals__["QWOPEnvironment"]
    Runner.__init__.__globals__["QWOPEnvironment"] = (
        lambda cfg: _FakeEnvironment(end_slot)
    )
    try:
        runner = Runner(config)
    finally:
        Runner.__init__.__globals__["QWOPEnvironment"] = original_env
    runner.actor = _FakeActor(delay_s, config.plan_steps)
    return runner


def test_plans_install_slots_advance_and_summary_keys_exist(tmp_path):
    runner = _build_runner(tmp_path, end_slot=60, delay_s=0.05)
    summary = asyncio.new_event_loop().run_until_complete(runner.run_episode(1))

    assert [t["slot"] for t in runner.ticks] == list(range(61))
    assert summary["actor_requests"]["sent"] >= 1
    assert summary["actor_requests"]["installed"] >= 1
    assert summary["actor_requests"]["canceled"] == 0
    # The arena matches episodes to policy sides via this field; dropping
    # it deadlocks challenger evaluation forever.
    assert summary["policy_version"] == 0
    assert summary["planned_tick_fraction"] > 0
    assert summary["usage_tokens_total"] >= 2
    # Latency samples were recorded from completed responses.
    assert runner._episode_latencies
    assert summary["actor_latency_p95_ms"] is not None
    runner.env.close()


def test_response_arriving_after_game_over_counts_as_canceled(tmp_path):
    runner = _build_runner(tmp_path, end_slot=20, delay_s=30.0)
    summary = asyncio.new_event_loop().run_until_complete(runner.run_episode(1))

    assert summary["actor_requests"]["sent"] == 1
    assert summary["actor_requests"]["installed"] == 0
    assert summary["actor_requests"]["canceled"] == 1


def test_fast_responses_never_block_the_tick_clock(tmp_path):
    runner = _build_runner(tmp_path, end_slot=40, delay_s=0.0)
    started = time.monotonic()
    summary = asyncio.new_event_loop().run_until_complete(runner.run_episode(1))
    elapsed = time.monotonic() - started

    assert summary["ticks"] == 41
    # 41 ticks at ~100 ms plus slack; a blocking actor would blow past this.
    assert elapsed < 30.0
