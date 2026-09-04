"""Episode recording under runs/<run_id>/ (design section 7).

JSONL event streams keep interrupted runs readable; summaries and learner
artifacts are written once per episode.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import Config


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str))


def _append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(payload, default=str) + "\n")


class Recorder:
    def __init__(self, config: Config, run_id: str | None = None):
        self.config = config
        requested_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        runs_dir = Path(config.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)

        # Creating the directory is the reservation operation.  A timestamp
        # has only one-second resolution, so two runs can legitimately ask for
        # the same ID.  Reusing that directory would append new events to an
        # old experiment and silently destroy the comparison boundary.
        for collision in range(10_000):
            candidate = (
                requested_id
                if collision == 0
                else f"{requested_id}-{collision:03d}"
            )
            candidate_dir = runs_dir / candidate
            try:
                candidate_dir.mkdir(exist_ok=False)
            except FileExistsError:
                continue
            self.run_id = candidate
            self.run_dir = candidate_dir
            break
        else:  # pragma: no cover - would require 10,000 simultaneous runs
            raise RuntimeError(
                f"could not reserve a unique run directory for {requested_id!r}"
            )

    def write_config(self, config: Config) -> None:
        payload = asdict(config)
        # Run metadata must be reconstructable, but credentials are not an
        # experimental parameter and must never be copied into artifacts.
        if payload.get("api_key"):
            payload["api_key"] = "<redacted>"
        _write_json(self.run_dir / "config.json", payload)

    def snapshot_policy(self, policy_text: str) -> None:
        (self.run_dir / "POLICY.md").write_text(policy_text)

    def episode_dir(self, episode_number: int) -> Path:
        directory = self.run_dir / "episodes" / f"{episode_number:04d}"
        (directory / "frames").mkdir(parents=True, exist_ok=True)
        return directory

    # -- streams -------------------------------------------------------------

    @staticmethod
    def record_tick(episode_dir: Path, tick: dict) -> None:
        _append_jsonl(episode_dir / "events.jsonl", tick)

    @staticmethod
    def record_actor_request(episode_dir: Path, record: dict) -> None:
        _append_jsonl(episode_dir / "actor_requests.jsonl", record)

    @staticmethod
    def save_frame(episode_dir: Path, frame_id: int, png: bytes) -> str:
        """Write the PNG and return its episode-relative path.

        The path includes the frames/ directory so every consumer (learner,
        replay tools) can resolve it directly against the episode folder.
        """
        name = f"{frame_id:06d}.png"
        (episode_dir / "frames" / name).write_bytes(png)
        return f"frames/{name}"

    @staticmethod
    def finish_episode(episode_dir: Path, summary: dict) -> dict:
        _write_json(episode_dir / "summary.json", summary)
        return summary

    @staticmethod
    def save_learner_output(episode_dir: Path, payload: dict) -> None:
        _write_json(episode_dir / "learner_output.json", payload)

    # -- learner evidence (section 8) ---------------------------------------

    @staticmethod
    def select_windows(
        ticks: list[dict], window_len: int = 20
    ) -> tuple[list[dict], list[dict]]:
        """Best-progress window and the final second before the fall."""
        if not ticks:
            return [], []
        xs = [float(t.get("torso_x") or 0.0) for t in ticks]
        n = len(ticks)
        w = min(window_len, n)
        best_i, best_gain = 0, -math.inf
        for i in range(n - w + 1):
            gain = xs[i + w - 1] - xs[i]
            if gain > best_gain:
                best_gain, best_i = gain, i
        best = ticks[best_i:best_i + w]
        fall = ticks[max(0, n - 10):]
        return best, fall

    @staticmethod
    def build_learner_evidence(
        episode_number: int,
        episode_dir: Path,
        ticks: list[dict],
        summary: dict,
        previous_best: dict | None,
        window_len: int = 20,
    ) -> dict:
        best, fall = Recorder.select_windows(ticks, window_len)

        def compact_window(window: list[dict]) -> dict:
            return {
                "slots": [t["slot"] for t in window],
                "actions": "".join(t["action"] for t in window),
                "torso_x": [t["torso_x"] for t in window],
                "frames": [t.get("frame") for t in window if t.get("frame")],
            }

        evidence = {
            "episode": episode_number,
            "summary": summary,
            "action_sequence": "".join(t["action"] for t in ticks),
            "best_progress_window": compact_window(best),
            "final_second_before_fall": compact_window(fall),
            "previous_best_summary": previous_best,
            "frame_paths_note": (
                "frame filenames are relative to this episode folder "
                "(frames/<nnnnnn>.png)"
            ),
        }
        _write_json(episode_dir / "learner_input.json", evidence)
        return evidence
