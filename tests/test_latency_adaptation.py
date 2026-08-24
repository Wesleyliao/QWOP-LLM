"""Latency-adaptive plan delay (review item 3)."""

from qwop_llm.config import Config
from qwop_llm.runner import latency_delay_slots, p95_latency_ms


def test_early_samples_use_conservative_max():
    cfg = Config()
    # One 2 s sample -> delay covers it immediately instead of waiting for
    # five samples while every plan lands stale.
    assert latency_delay_slots([2000.0], cfg) == 23
    assert latency_delay_slots([2000.0] * 4, cfg) == 23


def test_no_samples_use_configured_prior():
    cfg = Config(latency_prior_ms=2500)
    # (2500 + 300) / 100 -> ceil = 28 slots before the first response lands.
    assert latency_delay_slots([], cfg) == 28
    # A prior of zero disables the assumption entirely.
    assert latency_delay_slots([], Config(latency_prior_ms=0)) == 0
    assert p95_latency_ms([900.0] * 4) is None


def test_p95_plus_margin_sets_delay_slots():
    cfg = Config()  # control 100 ms, margin 3 slots = 300 ms
    latencies = [700.0] * 19 + [2000.0]  # p95 = 700
    # (700 + 300) / 100 -> ceil = 10 extra slots
    assert latency_delay_slots(latencies, cfg) == 10
    assert p95_latency_ms(latencies) == 700.0


def test_fast_actor_needs_no_extra_delay():
    cfg = Config()
    latencies = [200.0] * 20  # p95 = 200; 200 + 300 -> 5 slots, floor is 5 anyway
    assert latency_delay_slots(latencies, cfg) == 5

def test_slow_actor_tail_drives_the_delay():
    cfg = Config()
    latencies = [800.0] * 18 + [6000.0, 8000.0]  # p95 (nearest-rank) = 6000
    assert p95_latency_ms(latencies) == 6000.0
    assert latency_delay_slots(latencies, cfg) == 63  # (6000 + 300) / 100 -> ceil
