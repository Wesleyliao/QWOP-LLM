#!/usr/bin/env python3
"""QWOP LLM harness entry point.

    python main.py run --episodes 10

Starts the local game in Chrome, runs the realtime actor loop at 100 ms per
action, records every episode, and (optionally) rewrites POLICY.md between
episodes. Requires QWOP_LLM_API_KEY or OPENAI_API_KEY unless overridden via
--api-key-env is not used; pass the key through the environment.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from qwop_llm.config import Config, resolve_api_key  # noqa: E402
from qwop_llm.runner import Runner  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwop-llm", description="Realtime in-context learning harness for QWOP"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run full act-record-learn episodes")
    run.add_argument("--episodes", type=int, default=10)
    run.add_argument("--actor-model", default="gpt-4o")
    run.add_argument("--learner-model", default="gpt-4o")
    run.add_argument("--api-base-url", default="https://api.openai.com/v1")
    run.add_argument(
        "--headless", action="store_true",
        help="Run Chrome headless (experimental: the game engine keeps poor "
             "wall-clock timing headless; a visible window is recommended)",
    )
    run.add_argument(
        "--no-frames", dest="save_frames", action="store_false",
        help="Do not write frame PNGs to disk (composites still captured)",
    )
    run.add_argument("--policy", type=Path, default=Path("POLICY.md"))
    run.add_argument("--runs-dir", type=Path, default=Path("runs"))
    run.add_argument(
        "--plan-every-ms", type=int, default=None,
        help="Override actor request cadence in ms (e.g. raise this to stay "
             "under free-tier API rate limits)",
    )
    run.add_argument(
        "--plan-delay-ms", type=int, default=None,
        help="Override how far ahead plans start in ms; should exceed actor "
             "latency or plans will land stale",
    )
    run.add_argument(
        "--max-episode-secs", type=float, default=None,
        help="Override the per-episode timeout in seconds",
    )
    run.add_argument(
        "--no-learning", dest="learning_enabled", action="store_false",
        help="Skip the after-episode learner; keep the policy fixed",
    )
    run.add_argument("--game-port", type=int, default=8000)
    run.add_argument("--chrome-binary", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    api_key = resolve_api_key()
    if not api_key:
        print(
            "error: set QWOP_LLM_API_KEY or OPENAI_API_KEY in the environment "
            "(or point --api-base-url at a keyless-compatible server)",
            file=sys.stderr,
        )
        return 2

    config = Config(
        api_key=api_key,
        actor_model=args.actor_model,
        learner_model=args.learner_model,
        api_base_url=args.api_base_url,
        headless=args.headless,
        save_frames=args.save_frames,
        learning_enabled=args.learning_enabled,
        policy_path=args.policy,
        runs_dir=args.runs_dir,
        chrome_binary=args.chrome_binary,
        **(
            {"plan_every_ms": args.plan_every_ms}
            if args.plan_every_ms is not None else {}
        ),
        **(
            {"plan_delay_ms": args.plan_delay_ms}
            if args.plan_delay_ms is not None else {}
        ),
        **(
            {"max_episode_secs": args.max_episode_secs}
            if args.max_episode_secs is not None else {}
        ),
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
