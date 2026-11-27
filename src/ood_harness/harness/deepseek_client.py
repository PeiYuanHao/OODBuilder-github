"""OpenAI-compatible DeepSeek API client with token & latency accounting."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from openai import OpenAI

from ood_harness.config import repo_root


def load_dotenv_file(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE lines from `.env` into `os.environ` without overriding existing vars."""
    path = env_path or (repo_root() / ".env")
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


@dataclass
class ToolCallSpec:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCallSpec] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0
    raw_assistant_message: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse: ...


class DeepSeekClient:
    """Thin wrapper over DeepSeek's OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
    ):
        load_dotenv_file()
        key = api_key or os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise EnvironmentError(
                "DEEPSEEK_API_KEY is not set. Export DEEPSEEK_API_KEY or create `experiment/.env` from `.env.example`."
            )
        self.base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
        self.temperature = float(temperature)
        self._client = OpenAI(api_key=key, base_url=self.base_url)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        t0 = time.monotonic()
        resp = self._client.chat.completions.create(**kwargs)
        dt = time.monotonic() - t0

        msg = resp.choices[0].message
        content = msg.content or ""
        parsed_calls: list[ToolCallSpec] = []
        raw_tc: list[dict[str, Any]] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            parsed_calls.append(ToolCallSpec(id=tc.id, name=tc.function.name, arguments=args))
            raw_tc.append({
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
            })

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if raw_tc:
            assistant_msg["tool_calls"] = raw_tc

        usage = resp.usage
        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            prompt_tokens=int(usage.prompt_tokens) if usage else 0,
            completion_tokens=int(usage.completion_tokens) if usage else 0,
            total_tokens=int(usage.total_tokens) if usage else 0,
            latency_s=round(dt, 4),
            raw_assistant_message=assistant_msg,
        )
