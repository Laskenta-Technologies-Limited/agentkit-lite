"""The agent loop.

    think (LLM) -> act (run tools) -> observe (tool results) -> repeat until a final answer
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

from .llm import LLM
from .memory import ConversationMemory
from .tools import Tool


@dataclass
class Step:
    kind: str                # "tool_call", "tool_result", "answer", "blocked", "error"
    name: str = ""
    data: object = None
    seconds: float = 0.0


@dataclass
class RunResult:
    answer: str
    steps: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)

    @property
    def tools_used(self):
        return [s.name for s in self.steps if s.kind == "tool_call"]

    def trace(self) -> str:
        lines = []
        for s in self.steps:
            if s.kind == "tool_call":
                lines.append(f"-> {s.name}({json.dumps(s.data)})")
            elif s.kind == "tool_result":
                text = str(s.data)
                lines.append(f"<- {s.name}: {text[:200]}{'...' if len(text) > 200 else ''}  [{s.seconds:.2f}s]")
            else:
                lines.append(f"[{s.kind}] {s.data}")
        return "\n".join(lines)


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: list[Tool] | None = None,
        system_prompt: str = "You are a helpful assistant. Use the tools when they help. Be concise.",
        max_steps: int = 8,
        memory: ConversationMemory | None = None,
        confirm: Callable[[str, dict], bool] | None = None,
        on_step: Callable[[Step], None] | None = None,
    ):
        self.llm = llm
        self.tools = {t.name: t for t in (tools or [])}
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.memory = memory or ConversationMemory()
        self.confirm = confirm
        self.on_step = on_step

    def _emit(self, steps, step):
        steps.append(step)
        if self.on_step:
            self.on_step(step)

    def run(self, user_message: str) -> RunResult:
        self.memory.add({"role": "user", "content": user_message})
        schemas = [t.schema() for t in self.tools.values()] or None
        steps, usage = [], {}
        for _ in range(self.max_steps):
            messages = [{"role": "system", "content": self.system_prompt}] + self.memory.messages()
            response = self.llm.chat(messages, schemas)
            for k, v in (response.usage or {}).items():
                if isinstance(v, (int, float)):
                    usage[k] = usage.get(k, 0) + v
            if not response.tool_calls:
                answer = response.content or ""
                self.memory.add({"role": "assistant", "content": answer})
                self._emit(steps, Step("answer", data=answer))
                return RunResult(answer, steps, usage)

            self.memory.add({"role": "assistant", "content": response.content, "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                for c in response.tool_calls]})
            for call in response.tool_calls:
                self._emit(steps, Step("tool_call", call.name, call.arguments))
                result = self._execute(call.name, call.arguments, steps)
                self.memory.add({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": result})
        answer = "I stopped because I reached the maximum number of steps. Please try a more specific request."
        self._emit(steps, Step("error", data=answer))
        return RunResult(answer, steps, usage)

    def _execute(self, name, arguments, steps) -> str:
        tool = self.tools.get(name)
        if tool is None:
            self._emit(steps, Step("error", name, f"unknown tool {name}"))
            return f"error: tool '{name}' does not exist. Available: {', '.join(self.tools)}"
        if tool.requires_confirmation and not (self.confirm and self.confirm(name, arguments)):
            self._emit(steps, Step("blocked", name, "user did not approve"))
            return "error: the user did not approve this action. Do not retry it; explain what you need instead."
        start = time.perf_counter()
        try:
            result = tool.run(arguments)
        except Exception as exc:  # noqa: BLE001 - errors go back to the model so it can recover
            result = f"error: {type(exc).__name__}: {exc}"
        self._emit(steps, Step("tool_result", name, result, time.perf_counter() - start))
        return result

    def reset(self):
        self.memory.clear()
