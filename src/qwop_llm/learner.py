"""After-episode policy learner (design section 8).

Reviews episode evidence (policy + metrics + selected screenshots) and
drafts a candidate strategy note. The runner's arena (arena.py) decides
whether the candidate ever becomes the active policy; this module only
produces and validates drafts. Model weights never change; the policy
note is the entire learned state.

Frame loading is strict: evidence windows reference episode-relative
paths (frames/<nnnnnn>.png). If any sampled frame cannot be read we
abort the draft with an explicit error instead of silently learning
from metrics alone and inventing visual explanations.
"""

from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .actor import content_text
from .config import Config

NEUTRAL_POLICY = """Observe pose, motion, balance, and which foot is supporting the runner.
Use the recent frames and scheduled actions to plan ahead.
Prefer controlled forward progress over large movements that cause a fall.
"""


def save_policy_atomic(path: Path, policy: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(policy)
    os.replace(tmp, path)


@dataclass(frozen=True)
class LearnerResult:
    ok: bool
    new_policy: str | None
    raw_text: str
    error: str | None
    latency_ms: float
    model: str


class FrameLoadError(RuntimeError):
    """Raised when evidence screenshots referenced by a window are missing."""


class Learner:
    def __init__(self, config: Config):
        self.config = config
        self._prompt_template = (config.prompts_dir / "learner.txt").read_text()
        headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
        self._client = httpx.AsyncClient(
            timeout=config.request_timeout_s,
            base_url=config.api_base_url,
            headers=headers,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _sample_frames(window: dict, limit: int, episode_dir: Path) -> list[bytes]:
        """A few evenly spaced PNGs from a window so the model sees motion.

        Strict: every sampled path must load, or FrameLoadError lists what
        is missing. Silent degradation here produced policies that claimed
        to see things no image showed.
        """
        rel_paths = [name for name in window.get("frames", []) if name]
        if not rel_paths:
            return []
        if len(rel_paths) > limit:
            step = len(rel_paths) / limit
            rel_paths = [rel_paths[min(len(rel_paths) - 1, round(i * step))] for i in range(limit)]
        pngs: list[bytes] = []
        missing: list[str] = []
        for rel in rel_paths:
            path = episode_dir / rel
            try:
                pngs.append(path.read_bytes())
            except OSError as exc:
                missing.append(f"{rel}: {exc}")
        if missing:
            raise FrameLoadError("missing evidence frames: " + "; ".join(missing))
        return pngs

    def build_messages(
        self, evidence: dict, current_policy: str, episode_dir: Path,
        history: str = "",
    ) -> list[dict]:
        prompt = self._prompt_template.format(
            max_words=self.config.policy_max_words,
            policy=current_policy.strip() or "(empty)",
            evidence=json.dumps(evidence, indent=2),
            history=history or "(no prior experiment history)",
        )
        content: list[dict] = [{"type": "text", "text": prompt}]
        for window_key in ("best_progress_window", "final_second_before_fall"):
            for png in self._sample_frames(
                evidence.get(window_key, {}), limit=3, episode_dir=episode_dir
            ):
                image_b64 = base64.b64encode(png).decode()
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    }
                )
        return [{"role": "user", "content": content}]

    async def update_policy(
        self, evidence: dict, current_policy: str, episode_dir: Path,
        history: str = "",
    ) -> LearnerResult:
        started = time.monotonic()

        def result(*, ok: bool, new_policy: str | None, error: str | None, raw: str) -> LearnerResult:
            return LearnerResult(
                ok=ok, new_policy=new_policy, raw_text=raw, error=error,
                latency_ms=(time.monotonic() - started) * 1000.0,
                model=self.config.learner_model,
            )
        try:
            messages = self.build_messages(
                evidence, current_policy, episode_dir, history=history
            )
        except FrameLoadError as exc:
            return result(ok=False, new_policy=None, error=str(exc), raw="")

        payload = {
            "model": self.config.learner_model,
            "messages": messages,
            # A standalone policy of <=400 words plus reasoning fits here.
            "max_tokens": 1500,
        }
        if self.config.learner_reasoning_effort:
            payload["reasoning_effort"] = self.config.learner_reasoning_effort
        try:
            response = await self._client.post("/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
            choices = data.get("choices") or []
            if not choices:
                return result(ok=False, new_policy=None, error="empty_completion", raw="")
            raw = content_text(choices[0].get("message", {}).get("content"))
        except Exception as exc:  # noqa: BLE001 - keep the run alive on learner failure
            return result(ok=False, new_policy=None,
                          error=f"{type(exc).__name__}: {exc}", raw="")

        policy = raw.strip()
        words = policy.split()
        # The response must be a usable standalone policy of bounded length.
        if not words:
            return result(ok=False, new_policy=None, error="empty_policy", raw=raw)
        if len(words) > self.config.policy_max_words:
            return result(ok=False, new_policy=None, error="policy_too_long", raw=raw)
        return result(ok=True, new_policy=policy + "\n", error=None, raw=raw)
