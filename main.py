#!/usr/bin/env python3
"""QWOP LLM harness entry point.

    python main.py run --episodes 10

Starts the local game in Chrome, runs the realtime actor loop at 100 ms per
action, records every episode, and (optionally) runs the gated
incumbent/challenger learner between episodes. The API key is optional:
point --api-base-url at any OpenAI-compatible server (Google's
generativelanguage.googleapis.com/v1beta/openai/ works with GOOGLE_API_KEY,
keyless local servers work with no key at all).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from qwop_llm.baseline import run_baseline  # noqa: E402
from qwop_llm.config import Config, resolve_api_key  # noqa: E402
from qwop_llm.search import run_search  # noqa: E402
from qwop_llm.runner import Runner  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwop-llm", description="Realtime in-context learning harness for QWOP"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run full act-record-learn episodes")
    run.add_argument("--episodes", type=int, default=10)
    # Defaults come from Config (Gemini pairing); pass a flag only to override.
    run.add_argument("--actor-model", default=None)
    run.add_argument("--learner-model", default=None)
    run.add_argument(
        "--api-base-url", default=None,
        help="OpenAI-compatible chat-completions base URL "
             "(default: Google's generativelanguage endpoint)",
    )
    run.add_argument(
        "--headless", action="store_true",
        help="Run Chrome headless (experimental: the game engine keeps poor "
             "wall-clock timing headless; a visible window is recommended)",
    )
    run.add_argument(
        "--no-frames", dest="save_frames", action="store_false",
        help="Do not write frame PNGs to disk; incompatible with --learning "
             "because the learner needs the screenshots",
    )
    run.add_argument(
        "--policy", type=Path, default=Path("POLICY.md"),
        help="Seed policy; the run keeps its own live copy under its run dir",
    )
    run.add_argument("--runs-dir", type=Path, default=Path("runs"))
    run.add_argument(
        "--plan-every-ms", type=int, default=None,
        help="Override actor request cadence in ms (default 4000; one "
             "request is in flight at a time)",
    )
    run.add_argument(
        "--latency-prior-ms", type=int, default=None,
        help="Assumed actor p95 latency in ms until real samples exist "
             "(default 2000; raise for slow providers so the first plans "
             "already start late enough)",
    )
    run.add_argument(
        "--actor-reasoning-effort", default=None,
        help="Gemini thinking level for the actor: low, medium, or high "
             "(default low; omit with 'none' to not send the field)",
    )
    run.add_argument(
        "--learner-reasoning-effort", default=None,
        help="Gemini thinking level for the learner: low, medium, or high "
             "(default medium; omit with 'none' to not send the field)",
    )
    run.add_argument(
        "--plan-delay-ms", type=int, default=None,
        help="Floor for how far ahead plans start in ms; the runner raises "
             "this automatically above observed actor latency",
    )
    run.add_argument(
        "--max-episode-secs", type=float, default=None,
        help="Override the per-episode timeout in seconds",
    )
    run.add_argument(
        "--eval-episodes", type=int, default=None,
        help="Episodes a challenger policy gets to prove itself (default 2)",
    )
    run.add_argument(
        "--no-learning", dest="learning_enabled", action="store_false",
        help="Skip the after-episode learner; keep the policy fixed",
    )
    run.add_argument("--game-port", type=int, default=8000)
    run.add_argument("--chrome-binary", default=None)

    base = sub.add_parser(
        "baseline",
        help="Random-search baseline over the macro vocabulary (no LLM)",
    )
    base.add_argument("--episodes", type=int, default=10)
    base.add_argument("--seed", type=int, default=0)
    base.add_argument(
        "--loop", default=None,
        help="Comma-separated macro names repeated forever (e.g. "
             "'DRIVE_A,DRIVE_B') - the deterministic null hypothesis. "
             "Omit for uniformly random sequences.",
    )
    base.add_argument("--runs-dir", type=Path, default=Path("runs"))
    base.add_argument("--game-port", type=int, default=8000)
    search = sub.add_parser(
        "search",
        help="Hill-climb deterministic macro loops (no LLM); measures the "
             "vocabulary ceiling and the strong null for the LLM actor",
    )
    search.add_argument("--loop-length", type=int, default=2)
    search.add_argument("--candidates", type=int, default=12,
                        help="Total candidate evaluations (budget)")
    search.add_argument("--episodes", type=int, default=2,
                        help="Episodes per candidate; median net is the score")
    search.add_argument("--seed", type=int, default=0)
    search.add_argument("--runs-dir", type=Path, default=Path("runs"))
    search.add_argument("--game-port", type=int, default=8000)
    search.add_argument("--chrome-binary", default=None)
    search.add_argument("--headless", action="store_true")
    search.add_argument("--max-episode-secs", type=float, default=20.0)
    base.add_argument("--chrome-binary", default=None)
    base.add_argument(
        "--headless", action="store_true",
        help="Run Chrome headless (experimental: poor engine timing)",
    )
    base.add_argument("--max-episode-secs", type=float, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "search":
        config = Config(
            headless=args.headless,
            save_frames=False,
            learning_enabled=False,
            runs_dir=args.runs_dir,
            game_port=args.game_port,
            chrome_binary=args.chrome_binary,
            max_episode_secs=args.max_episode_secs,
        )
        try:
            asyncio.run(run_search(
                config,
                loop_length=args.loop_length,
                episodes_per_candidate=args.episodes,
                max_candidates=args.candidates,
                seed=args.seed,
            ))
        except KeyboardInterrupt:
            print("\ninterrupted", flush=True)
        return 0

    if args.command == "baseline":
        loop = None
        if args.loop:
            from qwop_llm.macros import MACRO_NAMES

            names = tuple(n.strip() for n in args.loop.split(",") if n.strip())
            unknown = [n for n in names if n not in MACRO_NAMES]
            if unknown:
                print(
                    f"error: unknown macro(s) {unknown}; "
                    f"vocabulary: {list(MACRO_NAMES)}",
                    file=sys.stderr,
                )
                return 2
            loop = names
        config = Config(
            headless=args.headless,
            save_frames=False,
            learning_enabled=False,
            runs_dir=args.runs_dir,
            game_port=args.game_port,
            chrome_binary=args.chrome_binary,
            **({"max_episode_secs": args.max_episode_secs}
              if args.max_episode_secs is not None else {}),
        )
        try:
            asyncio.run(run_baseline(config, args.episodes, args.seed, loop=loop))
        except KeyboardInterrupt:
            print("\ninterrupted", flush=True)
        return 0

    if args.episodes > 1 and not args.save_frames and args.learning_enabled:
        print(
            "error: --no-frames cannot be combined with learning; the learner "
            "needs episode screenshots as evidence",
            file=sys.stderr,
        )
        return 2

    # The key is optional: keyless OpenAI-compatible servers are supported.
    api_key = resolve_api_key()
    if not api_key:
        print(
            "note: no API key found (QWOP_LLM_API_KEY / GOOGLE_API_KEY / "
            "GEMINI_API_KEY / OPENAI_API_KEY); continuing without an "
            "Authorization header for a keyless-compatible server"
        )

    overrides = {}
    for field_name, arg_value in (
        ("actor_reasoning_effort", args.actor_reasoning_effort),
        ("learner_reasoning_effort", args.learner_reasoning_effort),
    ):
        if arg_value is not None:
            # 'none' means do not send the field at all.
            overrides[field_name] = None if arg_value == "none" else arg_value
    if args.actor_model is not None:
        overrides["actor_model"] = args.actor_model
    if args.learner_model is not None:
        overrides["learner_model"] = args.learner_model
    if args.api_base_url is not None:
        overrides["api_base_url"] = args.api_base_url
    if args.plan_every_ms is not None:
        overrides["plan_every_ms"] = args.plan_every_ms
    if args.plan_delay_ms is not None:
        overrides["plan_delay_ms"] = args.plan_delay_ms
    if args.latency_prior_ms is not None:
        overrides["latency_prior_ms"] = args.latency_prior_ms
    if args.max_episode_secs is not None:
        overrides["max_episode_secs"] = args.max_episode_secs
    if args.eval_episodes is not None:
        overrides["eval_episodes"] = args.eval_episodes

    config = Config(
        api_key=api_key,
        headless=args.headless,
        save_frames=args.save_frames,
        learning_enabled=args.learning_enabled,
        policy_path=args.policy,
        runs_dir=args.runs_dir,
        game_port=args.game_port,
        chrome_binary=args.chrome_binary,
        **overrides,
    )
    problems = config.validate()
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 2

    runner = Runner(config)
    try:
        asyncio.run(runner.run(args.episodes))
    except KeyboardInterrupt:
        print(f"\ninterrupted; partial data kept under {runner.recorder.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
