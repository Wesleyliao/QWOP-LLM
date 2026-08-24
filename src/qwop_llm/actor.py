"""Multimodal actor client (design section 6).

The actor sees a few annotated recent frames plus scalar state, and returns
a short plan of macro-actions (macros.py). One request is in flight at a
time; the runner owns staleness decisions, this client never blocks the
game loop. Structured output (json_schema) is preferred; if a provider
rejects it we retry once with plain JSON instructions.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import uuid
from dataclasses import dataclass

import httpx

from .config import Config
from .macros import MACRO_NAMES


def plan_json_schema(plan_steps: int) -> dict:
    return {
        "name": "action_plan",
        "schema": {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(MACRO_NAMES)},
                    "minItems": plan_steps,
                    "maxItems": plan_steps,
                }
            },
            "required": ["actions"],
            "additionalProperties": False,
        },
    }


@dataclass(frozen=True)
class ActorRequest:
    request_id: str
    episode_id: int
    request_slot: int
    target_slot: int
    frame_panes: tuple[bytes, ...]   # PNG panes, oldest -> newest
    pane_labels: tuple[str, ...]     # one caption per pane, same order
    state_text: str                  # scalar game state for the prompt
    recent_actions: str
    scheduled_actions: str
    policy_text: str


@dataclass(frozen=True)
class ActorResponse:
    request_id: str
    episode_id: int
    target_slot: int
    ok: bool
    actions: tuple[str, ...] | None
    error: str | None
    raw_text: str
    latency_ms: float
    model: str
    usage: dict | None = None


def content_text(content: object) -> str:
    """Flatten a chat completion content field to plain text."""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return "" if content is None else str(content)


_MACRO_RE = re.compile(r"\b(" + "|".join(MACRO_NAMES) + r")\b")


def parse_plan_text(raw: str, plan_steps: int) -> tuple[str, ...] | None:
    """Extract exactly plan_steps valid macro names from a model response.

    Structured JSON is preferred: {"actions": ["DRIVE_A", ...]}. Fallbacks
    cover fenced JSON and prose containing bare macro names. Anything that
    does not yield exactly plan_steps known macros is malformed -> None;
    the caller falls back and logs the raw text.
    """
    if not raw:
        return None
    text = raw.strip()
    # Strip markdown fences if present.
    text = re.sub(r"```[a-zA-Z]*\s*", "", text).strip()
    candidates: list[object] = []
    try:
        candidates.append(json.loads(text))
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                candidates.append(json.loads(match.group()))
            except json.JSONDecodeError:
                pass
    for obj in candidates:
        if isinstance(obj, dict) and isinstance(obj.get("actions"), list):
            labels = obj["actions"]
            if (
                len(labels) == plan_steps
                and all(isinstance(a, str) and a in MACRO_NAMES for a in labels)
            ):
                return tuple(labels)
            return None
    # Last resort: scan for bare macro names in prose.
    letters = _MACRO_RE.findall(text.upper())
    if len(letters) == plan_steps:
        return tuple(letters)


class ActorClient:
    def __init__(self, config: Config):
        self.config = config
        self._prompt_template = (config.prompts_dir / "actor.txt").read_text()
        # Set after one 400: the provider rejected our optional extras
        # (schema / token cap), so later requests skip them instead of
        # paying a failed round trip every time.
        self._minimal_mode = False
        headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
        self._client = httpx.AsyncClient(
            timeout=config.request_timeout_s,
            base_url=config.api_base_url,
            headers=headers,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def build_messages(self, request: ActorRequest) -> list[dict]:
        prompt = self._prompt_template.format(
            plan_steps=self.config.plan_steps,
            macro_slots=self.config.macro_slots,
            policy=request.policy_text.strip() or "(none)",
            state=request.state_text or "(unknown)",
            recent_actions=request.recent_actions or "(none)",
            scheduled_actions=request.scheduled_actions or "(none)",
            pane_count=len(request.frame_panes),
            pane_labels="\n".join(request.pane_labels),
        )
        content: list[dict] = [{"type": "text", "text": prompt}]
        for png in request.frame_panes:
            image_b64 = base64.b64encode(png).decode()
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                }
            )
        return [{"role": "user", "content": content}]

    async def _complete(self, request: ActorRequest) -> tuple[str, dict | None]:
        """One chat completion; returns (text, usage-tokens-or-None)."""
        payload: dict = {
            "model": self.config.actor_model,
            "messages": self.build_messages(request),
            # Room for a pretty-printed ten-name JSON array plus slack;
            # still tight enough to bound tail latency.
            "max_tokens": 512,
        }
        if self.config.actor_reasoning_effort:
            payload["reasoning_effort"] = self.config.actor_reasoning_effort
        if not self._minimal_mode and self.config.use_structured_output:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": plan_json_schema(self.config.plan_steps),
            }
        response = await self._post_with_backoff(payload)
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise ValueError(f"empty completion choices: {data}")
        usage = data.get("usage") or None
        return content_text(choices[0].get("message", {}).get("content")), usage

    async def _post_with_backoff(self, payload: dict):
        """POST with bounded retries on transient provider errors.

        Free-tier endpoints answer 429/503 immediately when quota is
        exhausted; honoring Retry-After keeps plans flowing instead of
        burning the whole cadence on rejected calls.
        """
        last = None
        for attempt in range(3):
            response = await self._client.post("/chat/completions", json=payload)
            if response.status_code not in (429, 503):
                return response
            last = response
            retry_after = response.headers.get("retry-after")
            try:
                wait_s = float(retry_after)
            except (TypeError, ValueError):
                wait_s = 4.0 * (attempt + 1)
            await asyncio.sleep(min(wait_s, 20.0))
        return last




    async def plan(self, request: ActorRequest) -> ActorResponse:
        started = time.monotonic()
        try:
            raw, usage = await self._complete(request)
        except Exception as exc:  # noqa: BLE001 - reported as a failed request
            return self._result(request, started, ok=False, actions=None,
                                error=f"{type(exc).__name__}: {exc}", raw="",
                                usage=None)
        actions = parse_plan_text(raw, self.config.plan_steps)
        if actions is None:
            return self._result(request, started, ok=False, actions=None,
                                error="malformed_plan", raw=raw[:400], usage=usage)
        return self._result(request, started, ok=True, actions=actions,
                            error=None, raw=raw, usage=usage)

    def _result(
        self, request: ActorRequest, started: float, *, ok: bool,
        actions: tuple[str, ...] | None, error: str | None, raw: str,
        usage: dict | None = None,
    ) -> ActorResponse:
        return ActorResponse(
            request_id=request.request_id or uuid.uuid4().hex[:12],
            episode_id=request.episode_id,
            target_slot=request.target_slot,
            ok=ok,
            actions=actions,
            error=error,
            raw_text=raw,
            latency_ms=(time.monotonic() - started) * 1000.0,
            model=self.config.actor_model,
            usage=usage,
        )
