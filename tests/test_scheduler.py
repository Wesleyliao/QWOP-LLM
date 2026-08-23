"""Action queue, plan installation, cadence, and fallback behavior (design 5)."""

import asyncio
import random

from qwop_llm.config import NOOP_INDEX, Config
from qwop_llm.scheduler import ActionScheduler


def make_scheduler(**overrides) -> ActionScheduler:
    return ActionScheduler(Config(**overrides))


def full_plan(action: int) -> list[int]:
    """One plan worth of per-slot indices (plan_steps * macro_slots)."""
    return [action] * Config().plan_coverage_slots


def drain(sched: ActionScheduler, start: int, count: int):
    return [sched.action_for_slot(slot) for slot in range(start, start + count)]


def test_initial_queue_is_noop_prefill():
    sched = make_scheduler()
    sched.reset(1)
    actions = drain(sched, 0, sched.config.initial_queue_slots)
    assert all(o.action_index == NOOP_INDEX for o in actions)
    assert all(o.source == "prefill" for o in actions)


def test_plan_installs_at_target_and_replaces_uncommitted_tail():
    # Defaults: delay 500 ms -> 5 thinking-window slots, plans start at
    # current + 6; the noop prefill covers delay + plan_coverage slots.
    sched = make_scheduler()
    sched.reset(1)
    drain(sched, 0, 5)
    target = sched.next_target_slot()
    assert target == 10
    result = sched.install_plan(1, "req1", target, full_plan(3))
    assert result.accepted
    outcomes = drain(sched, target - 2, 12)  # includes two committed prefill slots
    assert [o.action_index for o in outcomes[:2]] == [NOOP_INDEX, NOOP_INDEX]
    assert [o.action_index for o in outcomes[2:]] == [3] * 10
    assert {o.request_id for o in outcomes[2:]} == {"req1"}


def test_late_plan_with_stale_target_rejected():
    sched = make_scheduler()
    sched.reset(1)
    drain(sched, 0, 20)  # current_slot is now 19
    result = sched.install_plan(1, "req1", 10, full_plan(0))
    assert not result.accepted
    assert result.reason == "stale_target"


def test_wrong_episode_rejected_after_reset():
    sched = make_scheduler()
    sched.reset(1)
    result = sched.install_plan(2, "req1", 5, full_plan(0))
    assert not result.accepted
    assert result.reason == "stale_episode"


def test_bad_length_and_bad_label_rejected():
    sched = make_scheduler()
    sched.reset(1)
    coverage = Config().plan_coverage_slots
    short = sched.install_plan(1, "r", 5, [0] * (coverage - 1))
    long = sched.install_plan(1, "r", 5, [0] * (coverage + 1))
    bad_label = sched.install_plan(1, "r", 5, [99] * coverage)
    assert not short.accepted and not long.accepted and not bad_label.accepted
    assert short.reason == long.reason == "bad_length"
    assert bad_label.reason == "bad_label"


def test_hold_then_noop_fallback_when_plan_exhausted():
    # Prefill 0..54; plan replaces slots 5..54 with action 4. After the
    # plan's last slot (54), the queue is empty: hold x3 then noop coasting.
    sched = make_scheduler(hold_limit_ticks=3)
    sched.reset(1)
    sched.install_plan(1, "r", 5, full_plan(4))
    drain(sched, 0, 55)
    outcomes = drain(sched, 55, 7)
    assert [(o.source, o.action_index) for o in outcomes] == [
        ("hold", 4), ("hold", 4), ("hold", 4),
        ("noop_fallback", NOOP_INDEX),
        ("noop_fallback", NOOP_INDEX),
        ("noop_fallback", NOOP_INDEX),
        ("noop_fallback", NOOP_INDEX),
    ]
    assert sched.stats["held"] == 3
    assert sched.stats["noop_fallback"] == 4


def test_hold_budget_resets_after_a_new_planned_action():
    sched = make_scheduler(hold_limit_ticks=3)
    sched.reset(1)
    # r1 replaces the whole prefill from slot 0, so the queue runs dry at 50.
    sched.install_plan(1, "r1", 0, full_plan(1))
    drain(sched, 0, 50)          # execute the plan so last_action == 1
    outcomes = drain(sched, 50, 4)
    assert [(o.source, o.action_index) for o in outcomes] == [
        ("hold", 1), ("hold", 1), ("hold", 1), ("noop_fallback", NOOP_INDEX),
    ]
    # Budget exhausted: coast on noop until r2 lands at slot 64.
    assert all(o.source == "noop_fallback" for o in drain(sched, 54, 10))
    assert sched.install_plan(1, "r2", 64, full_plan(2)).accepted
    drain(sched, 64, 50)         # planned slots reset the hold budget
    outcomes = drain(sched, 114, 4)
    assert [o.source for o in outcomes] == ["hold", "hold", "hold", "noop_fallback"]
    assert [o.action_index for o in outcomes[:3]] == [2, 2, 2]


def test_request_cadence():
    sched = make_scheduler(plan_every_ms=300)
    sched.reset(1)
    sched.action_for_slot(0)
    assert sched.request_due()  # first request goes out immediately
    sched.mark_request_sent()   # at slot 0 -> next due at slot 3
    sched.action_for_slot(1)
    sched.action_for_slot(2)
    assert not sched.request_due()
    sched.action_for_slot(3)
    assert sched.request_due()


def test_extra_delay_slots_raise_the_target():
    cfg = Config()
    sched = ActionScheduler(cfg)
    sched.reset(1)
    sched.action_for_slot(7)
    # Latency-adaptive delay: the runner may push the target beyond the
    # configured floor; the configured floor still applies as minimum.
    assert sched.next_target_slot(0) == 7 + cfg.plan_delay_slots + 1 == 13
    assert sched.next_target_slot(20) == 7 + 20 + 1
    assert sched.mark_request_sent(20) == 28


def test_scheduled_before_lists_only_committed_prefix():
    sched = make_scheduler()
    sched.reset(1)
    sched.install_plan(1, "r", 5, full_plan(1))
    prefix = sched.scheduled_before(8)
    assert prefix == (
        [(slot, NOOP_INDEX) for slot in range(5)] + [(slot, 1) for slot in (5, 6, 7)]
    )


def test_recent_actions_window():
    sched = make_scheduler(control_ms=100)
    sched.reset(1)
    drain(sched, 0, 30)
    recent = sched.recent_actions(window_ms=500)
    assert [slot for slot, _ in recent] == list(range(25, 30))


def test_fake_slow_actor_never_starves_the_queue():
    """Design step 2 acceptance: timing survives an actor that is slow or fails."""

    async def scenario(delays_ms: list[int]) -> list[str]:
        sched = make_scheduler()
        sched.reset(1)
        sources = []
        pending: dict[int, asyncio.Task] = {}

        async def fake_actor(request_slot: int, delay_ms: int):
            await asyncio.sleep(delay_ms / 1000.0)
            if request_slot % 7 == 3:  # every few requests fails outright
                return
            target = request_slot + 6
            if target <= sched.current_slot:
                return  # arrived late; would be rejected anyway
            sched.install_plan(
                1, f"r{request_slot}", target,
                [(request_slot + i) % 10 for i in range(Config().plan_coverage_slots)],
            )

        for slot in range(60):
            sources.append(sched.action_for_slot(slot).source)
            if sched.request_due() and not pending:
                delay = delays_ms[slot % len(delays_ms)]
                pending[slot] = asyncio.create_task(fake_actor(slot, delay))
                sched.mark_request_sent()
            for key in [k for k, t in pending.items() if t.done()]:
                pending.pop(key).result()  # propagate bugs, never swallow them
            await asyncio.sleep(0.001)

        return sources

    rng = random.Random(7)
    delays = [rng.randint(50, 900) for _ in range(16)]
    sources = asyncio.run(scenario(delays))
    # Every slot got some action; the game clock never starved despite answers
    # arriving slowly or never.
    assert len(sources) == 60
    assert all(
        source in ("prefill", "plan", "hold", "noop_fallback") for source in sources
    )
