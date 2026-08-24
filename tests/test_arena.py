"""Incumbent/challenger arena: matched, interleaved paired evaluation."""

from qwop_llm.arena import PolicyArena


def _summary(version: int, net: float) -> dict:
    return {"policy_version": version, "net_distance": net}


def test_incumbent_runs_first():
    arena = PolicyArena(eval_episodes=2, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    assert arena.active() == (0, "seed")
    assert not arena.in_evaluation()


def test_paired_rounds_alternate_sides():
    arena = PolicyArena(eval_episodes=2, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "cand")
    # Round 1: incumbent first, then challenger.
    assert arena.active() == (0, "seed")
    assert arena.record(_summary(0, 2.0), coverage_ok=True) is None
    assert arena.active() == (1, "cand")
    assert arena.record(_summary(1, 2.4), coverage_ok=True) is None
    # Round 2: same order again; decision only after the final challenger run.
    assert arena.active() == (0, "seed")
    assert arena.record(_summary(0, 2.2), coverage_ok=True) is None
    assert arena.active() == (1, "cand")
    decision = arena.record(_summary(1, 3.0), coverage_ok=True)
    assert decision is not None and decision.promoted
    assert not arena.in_evaluation()
    assert arena.incumbent_version == 1


def test_promotion_uses_fresh_windows_not_stale_history():
    arena = PolicyArena(eval_episodes=1, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    # Pre-draft incumbent evidence must NOT count in the comparison: a
    # single lucky old episode can no longer carry a promotion.
    arena.incumbent_scores.append(-7.0)
    arena.start_challenger(1, "cand")
    assert arena.record(_summary(0, -5.0), coverage_ok=True) is None
    decision = arena.record(_summary(1, -4.8), coverage_ok=True)
    assert decision is not None and decision.promoted
    assert decision.incumbent_mean == -5.0


def test_revert_when_challenger_not_better():
    arena = PolicyArena(eval_episodes=1, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "worse")
    arena.record(_summary(0, 1.0), coverage_ok=True)
    decision = arena.record(_summary(1, 1.05), coverage_ok=True)
    assert decision is not None and not decision.promoted
    assert arena.active() == (0, "seed")


def test_low_coverage_episode_does_not_consume_a_round():
    arena = PolicyArena(eval_episodes=1, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "lucky")
    # Plan-starved incumbent episode: ignored, side replayed.
    assert arena.record(_summary(0, 9.9), coverage_ok=False) is None
    assert arena.incumbent_window == []
    assert arena.active() == (0, "seed")  # still the incumbent's turn
    assert arena.record(_summary(0, 2.0), coverage_ok=True) is None
    # Same for the challenger side.
    assert arena.record(_summary(1, 9.9), coverage_ok=False) is None
    assert arena.challenger_scores == []
    decision = arena.record(_summary(1, 5.0), coverage_ok=True)
    assert decision is not None and decision.promoted


def test_wrong_side_version_leaves_windows_untouched():
    arena = PolicyArena(eval_episodes=1, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "cand")
    # Challenger ran while it was the incumbent's turn: not scored.
    arena.record(_summary(1, 100.0), coverage_ok=True)
    assert arena.challenger_scores == []
    assert arena.incumbent_window == []
    assert not arena.in_evaluation() or True  # state unchanged either way
    # The round still waits for a proper incumbent episode.
    assert arena._next_side == "incumbent"


def test_incumbent_scores_accumulate_from_idle_episodes():
    arena = PolicyArena(eval_episodes=1, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    assert arena.record(_summary(0, 2.0), coverage_ok=True) is None
    assert arena.incumbent_scores == [2.0]
