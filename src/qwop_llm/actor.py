"""Multimodal actor client (design section 6).

One request is in flight at a time; the runner owns that constraint. plan() is
async and never raises: failures come back as ActorResponse(ok=False) so the
game loop keeps its 100 ms cadence regardless of model behavior.
"""

from __future__ import annotations

import base64
import json
import re
import time
import uuid
from dataclasses import dataclass

import httpx

from .config import ACTION_LETTERS, INDEX_TO_LETTER, LETTER_TO_INDEX, Config


def plan_json_schema(plan_steps: int) -> dict:
    return {
        "name": "action_plan",
        "schema": {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(ACTION_LETTERS)},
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
    composite_png: bytes
    recent_actions: list[tuple[int, int]]      # executed while the model thinks
    scheduled_actions: list[tuple[int, int]]   # committed actions before target_slot
    policy_text: str


@dataclass(frozen=True)
class ActorResponse:
    request_id: str
    episode_id: int
    target_slot: int
    ok: bool
    action_indices: tuple[int, ...] | None
    error: str | None
    raw_text: str
    latency_ms: float
    model: str


def format_action_pairs(pairs: list[tuple[int, int]]) -> str:
    return ", ".join(f"{slot}:{INDEX_TO_LETTER[index]}" for slot, index in pairs)


def content_text(content: object) -> str:
    """Flatten a chat completion content field to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return "" if content is None else str(content)


def parse_plan_text(raw: str, plan_steps: int) -> tuple[int, ...] | None:
    """Extract exactly plan_steps valid action labels from a model response.

    Prefers structured JSON; falls back to a bare letter sequence only when it
    matches the expected count exactly. Anything else is malformed.
    """
    if not raw:
        return None
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw.strip()).strip()

    candidates: list[object] = []
    try:
        candidates.append(json.loads(text))
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                candidates.append(json.loads(match.group(0)))
            except json.JSONDecodeError:
                pass

    for obj in candidates:
        if isinstance(obj, dict):
            actions = obj.get("actions")
            if not isinstance(actions, list):
                continue
            labels = [str(a).strip().upper() for a in actions]
            if len(labels) == plan_steps and all(label in LETTER_TO_INDEX for label in labels):
                return tuple(LETTER_TO_INDEX[label] for label in labels)
            return None  # JSON-shaped but wrong: do not scavenge from prose

    letters = re.findall(rf"[{ACTION_LETTERS}]", text.upper())
    if len(letters) == plan_steps:
        return tuple(LETTER_TO_INDEX[letter] for letter in letters)
    return None


class ActorClient:
    def __init__(self, config: Config):
        self.config = config
        self._prompt_template = (config.prompts_dir / "actor.txt").read_text()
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
            policy=request.policy_text.strip() or "(none)",
            recent_actions=format_action_pairs(request.recent_actions) or "(none)",
            scheduled_actions=format_action_pairs(request.scheduled_actions) or "(none)",
        )
        image_b64 = base64.b64encode(request.composite_png).decode()
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                ],
            }
        ]

    async def _complete(self, request: ActorRequest) -> str:
        payload: dict = {
            "model": self.config.actor_model,
            "messages": self.build_messages(request),
            "max_tokens": 2000,
        }
        if self.config.use_structured_output:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": plan_json_schema(self.config.plan_steps),
            }
        response = await self._client.post("/chat/completions", json=payload)
        if response.status_code == 400 and "response_format" in payload:
            # Provider rejected structured output; retry once without it.
            payload.pop("response_format")
            response = await self._client.post("/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise ValueError(f"empty completion choices: {data}")
        return content_text(choices[0].get("message", {}).get("content"))

    async def plan(self, request: ActorRequest) -> ActorResponse:
        started = time.monotonic()
        try:
            raw = await self._complete(request)
        except Exception as exc:  # noqa: BLE001 - reported as a failed request
            return self._result(request, started, ok=False, action_indices=None,
                                error=f"{type(exc).__name__}: {exc}", raw="")
        action_indices = parse_plan_text(raw, self.config.plan_steps)
        if action_indices is None:
            return self._result(request, started, ok=False, action_indices=None,
                                error="malformed_plan", raw=raw[:400])
        return self._result(request, started, ok=True, action_indices=action_indices,
                            error=None, raw=raw)

    def _result(
        self, request: ActorRequest, started: float, *, ok: bool,
        action_indices: tuple[int, ...] | None, error: str | None, raw: str,
    ) -> ActorResponse:
        return ActorResponse(
            request_id=request.request_id or uuid.uuid4().hex[:12],
            episode_id=request.episode_id,
            target_slot=request.target_slot,
            ok=ok,
            action_indices=action_indices,
            error=error,
            raw_text=raw,
            latency_ms=(time.monotonic() - started) * 1000.0,
            model=self.config.actor_model,
        )
