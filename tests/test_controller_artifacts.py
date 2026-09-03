"""Artifact-specific offline gates for checked-in FSM candidates."""

from __future__ import annotations

from pathlib import Path

from qwop_llm.fsm import FSMController, load_controller
from qwop_llm.state_features import STATE_FEATURES


_REPO = Path(__file__).resolve().parent.parent
_ORACLE = (
    _REPO / "controllers" / "baselines" / "codex-oracle-alternating-v1.json"
)


def _observation(*, right_ahead: float = 0.0, left_ahead: float = 0.0):
    return {
        "pose.right_foot_ahead": right_ahead,
        "pose.left_foot_ahead": left_ahead,
    }


def _trace(controller: FSMController, observations: list[dict]):
    return [controller.step(observation).trace_dict() for observation in observations]


def test_codex_oracle_artifact_replay_covers_every_state_guard_and_timeout():
    spec = load_controller(_ORACLE, allowed_features=STATE_FEATURES)

    # With both guards false, every state's maximum-duration timeout edge is
    # exercised, including the complete cycle back to the initial state.
    timeout_controller = FSMController(spec)
    timeout_trace = _trace(timeout_controller, [_observation()] * 20)
    timeout_edges = {
        (tick["transition"]["from_state"], tick["transition"]["to_state"])
        for tick in timeout_trace
        if tick["transition"] and tick["transition"]["kind"] == "timeout"
    }
    assert timeout_edges == {
        ("drive_right", "coast_right"),
        ("coast_right", "drive_left"),
        ("drive_left", "coast_left"),
        ("coast_left", "drive_right"),
    }

    # A separate trajectory makes each ordered foot-ahead guard fire at its
    # earliest legal tick.  Coast phases still advance by timeout.
    guard_observations = [
        _observation(),
        _observation(),
        _observation(right_ahead=1.0),
        _observation(),
        _observation(),
        _observation(),
        _observation(left_ahead=1.0),
    ]
    first_guard_controller = FSMController(spec)
    guard_trace = _trace(first_guard_controller, guard_observations)
    guard_edges = {
        (tick["transition"]["from_state"], tick["transition"]["to_state"])
        for tick in guard_trace
        if tick["transition"] and tick["transition"]["kind"] == "guard"
    }
    assert guard_edges == {
        ("drive_right", "coast_right"),
        ("drive_left", "coast_left"),
    }

    emitted_states = {tick["state_name"] for tick in timeout_trace + guard_trace}
    assert emitted_states == set(spec.states)
    assert {"".join(state.keys) for state in spec.states.values()} == {
        "qp",
        "wo",
        "",
    }

    # Replay determinism is artifact-specific, not only an interpreter unit
    # test: the same frozen bytes and observations yield the exact same trace.
    second_guard_controller = FSMController(spec)
    assert _trace(second_guard_controller, guard_observations) == guard_trace
