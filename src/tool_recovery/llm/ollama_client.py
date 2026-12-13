"""Direct Ollama /api/chat client with native tool-calling and token/latency telemetry."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from tool_recovery.config import OllamaSettings


@dataclass
class ChatResponse:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_time_s: float = 0.0
    eval_duration_s: float = 0.0
    tokens_per_sec: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        think: bool | None = None,
    ) -> ChatResponse:
        ...


class OllamaClient:
    """Synchronous Ollama /api/chat client capturing exact inference telemetry."""

    def __init__(self, settings: OllamaSettings) -> None:
        self.settings = settings
        self._client = httpx.Client(
            base_url=settings.base_url.rstrip("/"),
            timeout=httpx.Timeout(settings.timeout_s, connect=10.0),
        )

    def close(self) -> None:
        self._client.close()

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        think: bool | None = None,
    ) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.settings.keep_alive,
            "options": self.settings.options.model_dump(),
        }
        if tools:
            payload["tools"] = tools
        if think is not None:
            payload["think"] = think

        t0 = time.perf_counter()
        resp = self._client.post("/api/chat", json=payload)
        if resp.status_code == 400 and "think" in payload:
            payload.pop("think", None)
            t0 = time.perf_counter()
            resp = self._client.post("/api/chat", json=payload)
        wall_time_s = time.perf_counter() - t0
        resp.raise_for_status()
        data = resp.json()

        msg = data.get("message") or {}
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []

        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        eval_duration_ns = int(data.get("eval_duration") or 0)
        eval_duration_s = eval_duration_ns / 1e9 if eval_duration_ns > 0 else wall_time_s
        tps = (completion_tokens / eval_duration_s) if eval_duration_s > 0 else 0.0

        return ChatResponse(
            content=content,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            wall_time_s=round(wall_time_s, 4),
            eval_duration_s=round(eval_duration_s, 4),
            tokens_per_sec=round(tps, 2),
            raw=data,
        )
