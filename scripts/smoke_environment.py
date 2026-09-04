#!/usr/bin/env python3
"""Step 1 acceptance check (design section 11): drive the game with a hard-coded
action sequence and record frames and distance without any model involved.

    python scripts/smoke_environment.py --headless --ticks 50
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwop_llm.config import Config  # noqa: E402
from qwop_llm.environment import QWOPEnvironment  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--ticks", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("runs/smoke-environment"))
    args = parser.parse_args()

    config = Config(headless=args.headless, game_port=8765)
    frames_dir = args.out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # A plausible gait-ish sequence from the historical action set; correctness
    # does not matter here, only that actions, frames, and state flow work.
    sequence = [3, 6, 9, 7, 3, 6, 9, 10]  # q, w, p, op, q, w, p, noop

    env = QWOPEnvironment(config)
    try:
        env.reset()
        start = time.monotonic()
        xs = []
        for slot in range(args.ticks):
            deadline = start + slot * config.control_ms / 1000.0
            delay = deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            action_index = sequence[slot % len(sequence)]
            env.set_action(action_index)
            frame = env.capture_frame()
            state = env.read_state()
            xs.append(state.torso_x)
            (frames_dir / f"{frame.frame_id:06d}.png").write_bytes(frame.png)
            if slot % 10 == 0 or state.done:
                print(
                    f"slot={slot:3d} action={action_index:2d} score={state.score:.2f} "
                    f"torso_x={state.torso_x:+.3f} done={state.done}"
                )
            if state.done:
                break
        env.release_all_keys()
        net = xs[-1] - xs[0] if len(xs) > 1 else 0.0
        print(f"\nticks={len(xs)} net_torso_x={net:+.3f} frames={len(list(frames_dir.iterdir()))}")
        print("PASS: actions executed on a fixed clock, frames and distance recorded"
              if frames_dir.joinpath("000001.png").exists() else "FAIL: no frames written")
        return 0 if xs else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
