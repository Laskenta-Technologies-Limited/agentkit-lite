import json
import os
import sys
from typing import Literal, Optional

from agentkit import Agent, ConversationMemory, OpenAIChat, ScriptedLLM, calculator, tool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))


@tool
def add(a: int, b: int = 2) -> int:
    """Add two numbers.

    Args:
        a: first number
        b: second number
    """
    return a + b


@tool
def explode() -> str:
    """Always fails."""
    raise RuntimeError("boom")


@tool(requires_confirmation=True)
def delete_everything(scope: Literal["all", "some"], reason: Optional[str] = None) -> str:
    """Dangerous action."""
    return "deleted"


def test_schema_from_type_hints():
    s = add.schema()["function"]
    assert s["name"] == "add" and s["description"] == "Add two numbers."
    assert s["parameters"]["properties"]["a"] == {"type": "integer", "description": "first number"}
    assert s["parameters"]["required"] == ["a"]
    enum = delete_everything.parameters["properties"]["scope"]
    assert enum["enum"] == ["all", "some"]


def test_calculator_is_safe():
    assert calculator.run({"expression": "(1200 * 3) / 4 + 2 ** 3"}) == "908.0"
    assert calculator.run({"expression": "__import__('os').system('echo hi')"}).startswith("error")


def test_agent_runs_tools_and_answers():
    llm = ScriptedLLM([[("add", {"a": 2, "b": 3})], "The answer is 5."])
    result = Agent(llm, tools=[add]).run("What is 2 + 3?")
    assert result.answer == "The answer is 5."
    assert result.tools_used == ["add"]
    tool_msg = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"][0]
    assert tool_msg["content"] == "5"


def test_tool_errors_are_returned_to_model():
    llm = ScriptedLLM([[("explode", {})], [("missing_tool", {})], "Recovered."])
    result = Agent(llm, tools=[explode]).run("go")
    contents = [m["content"] for m in llm.calls[2]["messages"] if m["role"] == "tool"]
    assert "RuntimeError: boom" in contents[0] and "does not exist" in contents[1]
    assert result.answer == "Recovered."


def test_confirmation_blocks_dangerous_tools():
    llm = ScriptedLLM([[("delete_everything", {"scope": "all"})], "Okay, I did not delete anything."])
    result = Agent(llm, tools=[delete_everything], confirm=lambda n, a: False).run("delete all")
    assert any(s.kind == "blocked" for s in result.steps)
    llm2 = ScriptedLLM([[("delete_everything", {"scope": "some"})], "Done."])
    result2 = Agent(llm2, tools=[delete_everything], confirm=lambda n, a: True).run("delete some")
    assert any(s.kind == "tool_result" and s.data == "deleted" for s in result2.steps)


def test_max_steps_guard():
    llm = ScriptedLLM([[("add", {"a": 1})]] * 10)
    result = Agent(llm, tools=[add], max_steps=3).run("loop forever")
    assert "maximum number of steps" in result.answer


def test_memory_keeps_context_and_trims_safely():
    mem = ConversationMemory(max_messages=3)
    mem.add({"role": "user", "content": "1"})
    mem.add({"role": "assistant", "content": None, "tool_calls": []})
    mem.add({"role": "tool", "content": "x"})
    mem.add({"role": "tool", "content": "y"})
    mem.add({"role": "assistant", "content": "done"})
    assert mem.messages()[0]["role"] != "tool"


def test_openai_payload_and_parse():
    llm = OpenAIChat(model="test-model", api_key="k")
    payload = llm.build_payload([{"role": "user", "content": "hi"}], [add.schema()])
    assert payload["tools"][0]["function"]["name"] == "add" and payload["model"] == "test-model"
    parsed = OpenAIChat.parse({"choices": [{"message": {"content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "add", "arguments": json.dumps({"a": 1})}}]}}],
        "usage": {"total_tokens": 12}})
    assert parsed.tool_calls[0].arguments == {"a": 1} and parsed.usage["total_tokens"] == 12


def test_support_agent_example(capsys, monkeypatch):
    import support_agent
    monkeypatch.setattr(sys, "argv", ["support_agent.py"])
    support_agent.main()
    out = capsys.readouterr().out
    assert "TCK-0001" in out and "lookup_order" in out
