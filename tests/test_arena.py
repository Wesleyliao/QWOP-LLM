"""Incumbent/challenger arena: sequential paired evaluation with medians."""

from qwop_llm.arena import PolicyArena


def _summary(version: int, net: float) -> dict:
    return {"policy_version": version, "net_distance": net}


def test_incumbent_runs_first():
    arena = PolicyArena(eval_episodes=2, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    assert arena.active() == (0, "seed")
    assert not arena.in_evaluation()


def test_early_stop_promotes_when_margin_cleared_in_round_one():
    arena = PolicyArena(eval_episodes=2, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "cand")
    # Round 1: incumbent 2.0, challenger 2.4 -> median edge 0.4 >= margin.
    assert arena.active() == (0, "seed")
    assert arena.record(_summary(0, 2.0), coverage_ok=True) is None
    assert arena.active() == (1, "cand")
    decision = arena.record(_summary(1, 2.4), coverage_ok=True)
    assert decision is not None and decision.promoted
    assert decision.stopped_early and decision.rounds == 1
    assert decision.incumbent_median == 2.0
    assert decision.challenger_median == 2.4
    assert arena.active() == (1, "cand")
    assert not arena.in_evaluation()


def test_early_stop_reverts_when_incumbent_decisively_ahead():
    arena = PolicyArena(eval_episodes=3, promotion_margin_m=0.5)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "worse")
    arena.record(_summary(0, 5.0), coverage_ok=True)
    decision = arena.record(_summary(1, 3.0), coverage_ok=True)
    assert decision is not None and not decision.promoted
    assert decision.stopped_early and decision.rounds == 1


def test_promotion_fires_when_margin_crosses_mid_budget():
    arena = PolicyArena(eval_episodes=3, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "cand")
    # Round 1: edge 0.05 -> indecisive, keep playing.
    arena.record(_summary(0, 1.00), coverage_ok=True)
    assert arena.record(_summary(1, 1.05), coverage_ok=True) is None
    assert arena.in_evaluation()
    # Round 2: medians 1.175 vs 1.05 -> decisive now (before budget 3).
    assert arena.record(_summary(0, 1.10), coverage_ok=True) is None
    decision = arena.record(_summary(1, 1.30), coverage_ok=True)
    assert decision is not None and decision.promoted
    assert decision.stopped_early is True and decision.rounds == 2
    assert decision.challenger_median == 1.175
    assert decision.incumbent_median == 1.05


def test_budget_exhaustion_without_edge_keeps_incumbent():
    # Sequential gate is conservative: no decisive median edge within the
    # budget means the challenger was NOT proven - keep the incumbent.
    arena = PolicyArena(eval_episodes=2, promotion_margin_m=0.5)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "marginal")
    arena.record(_summary(0, 1.00), coverage_ok=True)
    arena.record(_summary(1, 1.20), coverage_ok=True)   # edge 0.2 < margin
    assert arena.in_evaluation()                        # not decisive yet
    arena.record(_summary(0, 1.10), coverage_ok=True)
    decision = arena.record(_summary(1, 1.25), coverage_ok=True)  # budget out
    assert decision is not None and not decision.promoted
    assert decision.stopped_early is False


def test_median_resists_a_single_disaster_run():
    arena = PolicyArena(eval_episodes=3, min_eval_rounds=3,
                        promotion_margin_m=0.5)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "mostly_good")
    # Challenger: one total collapse amid solid runs. A mean comparison
    # would sink it (mean +1.33 < incumbent 5.1); the median survives.
    arena.record(_summary(0, 5.0), coverage_ok=True)
    arena.record(_summary(1, -9.0), coverage_ok=True)
    arena.record(_summary(0, 5.1), coverage_ok=True)
    arena.record(_summary(1, 6.0), coverage_ok=True)
    arena.record(_summary(0, 5.2), coverage_ok=True)
    decision = arena.record(_summary(1, 7.0), coverage_ok=True)
    assert decision is not None and decision.promoted
    assert decision.challenger_median == 6.0
    assert decision.incumbent_median == 5.1


def test_fresh_windows_exclude_stale_history():
    arena = PolicyArena(eval_episodes=2, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.incumbent_scores.append(-7.0)  # pre-draft evidence
    arena.start_challenger(1, "cand")
    arena.record(_summary(0, -5.0), coverage_ok=True)
    decision = arena.record(_summary(1, -4.8), coverage_ok=True)
    assert decision is not None and decision.promoted
    assert decision.incumbent_median == -5.0


def test_low_coverage_episode_does_not_consume_a_round():
    arena = PolicyArena(eval_episodes=1, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "lucky")
    assert arena.record(_summary(0, 9.9), coverage_ok=False) is None
    assert arena.incumbent_window == []
    assert arena.active() == (0, "seed")  # side replayed
    assert arena.record(_summary(0, 2.0), coverage_ok=True) is None
    assert arena.record(_summary(1, 9.9), coverage_ok=False) is None
    assert arena.challenger_scores == []
    decision = arena.record(_summary(1, 5.0), coverage_ok=True)
    assert decision is not None and decision.promoted


def test_wrong_side_version_leaves_windows_untouched():
    arena = PolicyArena(eval_episodes=1, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "cand")
    arena.record(_summary(1, 100.0), coverage_ok=True)  # wrong turn
    assert arena.challenger_scores == []
    assert arena.incumbent_window == []
    assert arena._next_side == "incumbent"


def test_min_eval_rounds_defers_the_first_verdict():
    arena = PolicyArena(eval_episodes=2, min_eval_rounds=2,
                        promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    arena.start_challenger(1, "cand")
    arena.record(_summary(0, 2.0), coverage_ok=True)
    # Decisive on its own, but round one may not stop yet.
    decision = arena.record(_summary(1, 9.0), coverage_ok=True)
    assert decision is None and arena.in_evaluation()


def test_incumbent_scores_accumulate_from_idle_episodes():
    arena = PolicyArena(eval_episodes=1, promotion_margin_m=0.1)
    arena.incumbent_policy = "seed"
    assert arena.record(_summary(0, 2.0), coverage_ok=True) is None
    assert arena.incumbent_scores == [2.0]
