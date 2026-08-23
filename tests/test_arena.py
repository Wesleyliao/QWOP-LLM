"""Incumbent/challenger arena: promotion requires a proven margin."""

from qwop_llm.arena import PolicyArena


def _summary(version: int, net: float) -> dict:
    return {"policy_version": version, "net_distance": net}


def test_incumbent_runs_first():
    arena = PolicyArena(eval_episodes=2, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    assert arena.active() == (0, "seed")
    assert not arena.in_evaluation()


def test_challenger_window_and_promotion():
    arena = PolicyArena(eval_episodes=2, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.incumbent_scores.append(1.0)  # incumbent evidence so far
    arena.start_challenger(1, "better")
    assert arena.active() == (1, "better")
    assert arena.record(_summary(1, 1.5), coverage_ok=True) is None
    decision = arena.record(_summary(1, 1.6), coverage_ok=True)
    assert decision is not None and decision.promoted
    assert arena.active() == (1, "better")
    assert not arena.in_evaluation()


def test_revert_when_challenger_not_better():
    arena = PolicyArena(eval_episodes=1, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.incumbent_scores.append(1.0)
    arena.start_challenger(1, "worse")
    decision = arena.record(_summary(1, 1.05), coverage_ok=True)
    assert decision is not None and not decision.promoted
    assert arena.active() == (0, "seed")


def test_low_coverage_episodes_excluded():
    arena = PolicyArena(eval_episodes=2, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "lucky")
    arena.record(_summary(1, 5.0), coverage_ok=False)  # ignored entirely
    assert arena.challenger_scores == []
    assert arena.record(_summary(1, 5.0), coverage_ok=True) is None
    decision = arena.record(_summary(1, 5.0), coverage_ok=True)
    assert decision is not None and decision.promoted


def test_incumbent_scores_accumulate_from_incumbent_episodes():
    arena = PolicyArena(eval_episodes=1, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    assert arena.record(_summary(0, 2.0), coverage_ok=True) is None
    assert arena.incumbent_scores == [2.0]
