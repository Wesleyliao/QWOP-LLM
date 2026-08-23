"""Episode boundaries: resets clear plans and invalidate in-flight responses."""

from qwop_llm.config import Config, NOOP_INDEX
from qwop_llm.scheduler import ActionScheduler


def make_scheduler(**overrides) -> ActionScheduler:
    return ActionScheduler(Config(**overrides))


def drain(sched: ActionScheduler, start: int, count: int):
    return [sched.action_for_slot(slot) for slot in range(start, start + count)]


def test_reset_clears_pending_plan_and_prefills_noop():
    sched = make_scheduler()
    sched.reset(1)
    sched.install_plan(1, "r1", 5, [1] * 50)
    drain(sched, 0, 6)  # mid-plan execution
    sched.reset(2)      # episode boundary
    assert sched.recent_actions(window_ms=5000) == []  # old history gone

    outcomes = drain(sched, 0, 15)
    assert all(o.action_index == NOOP_INDEX for o in outcomes)
    assert all(o.source == "prefill" for o in outcomes)


def test_inflight_response_from_previous_episode_is_rejected():
    sched = make_scheduler()
    sched.reset(1)
    drain(sched, 0, 3)
    stale_target = 20  # what a slow request issued at slot 3 would target-ish
    request_id = "in-flight"
    sched.mark_request_sent()
    sched.reset(2)

    result = sched.install_plan(1, request_id, stale_target, [1] * 50)
    assert not result.accepted
    assert result.reason == "stale_episode"
    # The queue stays on the fresh prefill.
    assert all(o.source == "prefill" for o in drain(sched, 0, 5))


def test_fresh_episode_accepts_new_plans_again():
    sched = make_scheduler()
    sched.reset(1)
    sched.install_plan(1, "old", 5, [1] * 50)
    sched.reset(2)
    drain(sched, 0, 4)
    assert sched.install_plan(2, "new", 10, [7] * 50).accepted
    outcomes = drain(sched, 10, 10)
    assert {o.action_index for o in outcomes} == {7}
    assert {o.request_id for o in outcomes} == {"new"}


def test_cadence_timer_resets_per_episode():
    sched = make_scheduler(plan_every_ms=300)
    sched.reset(1)
    drain(sched, 0, 9)
    sched.mark_request_sent()          # due again at slot 12 of episode 1
    sched.reset(2)
    drain(sched, 0, 1)
    assert sched.request_due()         # first request of the new episode fires now
