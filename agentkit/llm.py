"""LLM backends.

OpenAIChat talks to any OpenAI compatible /chat/completions endpoint with
native tool calling (OpenAI, Groq, Together, OpenRouter, DeepSeek, a local
Ollama or vLLM server). ScriptedLLM replays canned responses so agents can be
tested and demoed offline.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)


class LLM:
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        raise NotImplementedError


class OpenAIChat(LLM):
    def __init__(self, model=None, base_url=None, api_key=None, temperature=0.2, timeout=90, max_retries=2):
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("LLM_API_KEY", "")
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries

    def build_payload(self, messages, tools=None) -> dict:
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        return payload

    def chat(self, messages, tools=None) -> LLMResponse:
        body = json.dumps(self.build_payload(messages, tools)).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        last_error = None
        for _ in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return self.parse(json.loads(resp.read()))
            except urllib.error.HTTPError as exc:
                last_error = RuntimeError(f"LLM HTTP {exc.code}: {exc.read().decode(errors='ignore')[:300]}")
                if exc.code not in (429, 500, 502, 503):
                    break
            except urllib.error.URLError as exc:
                last_error = RuntimeError(f"LLM connection error: {exc.reason}")
        raise last_error

    @staticmethod
    def parse(data: dict) -> LLMResponse:
        msg = data["choices"][0]["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            args = tc["function"].get("arguments") or "{}"
            calls.append(ToolCall(tc["id"], tc["function"]["name"], json.loads(args) if isinstance(args, str) else args))
        return LLMResponse(msg.get("content"), calls, data.get("usage", {}))


class ScriptedLLM(LLM):
    """Returns pre written responses in order. Each item is a string (final answer)
    or a list of (tool_name, arguments) tuples (tool calls)."""

    def __init__(self, script: list):
        self.script = list(script)
        self.calls = []

    def chat(self, messages, tools=None) -> LLMResponse:
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        if not self.script:
            return LLMResponse("I have nothing more to add.")
        step = self.script.pop(0)
        if isinstance(step, str):
            return LLMResponse(step)
        return LLMResponse(None, [ToolCall(f"call_{len(self.calls)}_{i}", name, args)
                                  for i, (name, args) in enumerate(step)])
