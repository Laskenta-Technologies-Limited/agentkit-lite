# agentkit-lite

![tests](https://github.com/Laskenta-Technologies-Limited/agentkit-lite/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)

A small, readable framework for building AI agents that use tools. Around 400 lines, zero dependencies, works with any OpenAI compatible model.

Big agent frameworks are powerful but hard to debug. agentkit-lite gives you the core loop that every agent framework shares, written so you can read all of it in fifteen minutes and change anything you like.

Maintained by [Laskenta Technologies Limited](https://laskentatech.pro), an AI agents company. We use these patterns in client deployments.

## Features

* **`@tool` decorator** builds the JSON schema from type hints and docstrings (including `Literal` enums and optional arguments)
* **Agent loop** with native tool calling, multiple tool calls per turn and a max steps guard
* **Human approval** for sensitive tools (`@tool(requires_confirmation=True)`)
* **Errors go back to the model** so it can recover instead of crashing
* **Conversation memory** with safe trimming
* **Tracing** of every tool call, result and timing, plus token usage totals
* **Any OpenAI compatible backend:** OpenAI, Groq, Together, OpenRouter, DeepSeek, Ollama, vLLM
* **ScriptedLLM** for offline demos and deterministic unit tests
* Safe built in `calculator` (AST based, no `eval`) and `current_datetime` tools

## Quick start

```bash
git clone https://github.com/Laskenta-Technologies-Limited/agentkit-lite.git
cd agentkit-lite
python examples/support_agent.py
```

The demo runs offline and shows a customer support agent looking up an order, checking the refund policy and opening a ticket:

```
-> lookup_order({"order_id": "ORD-1001"})
<- lookup_order: {"item": "Wireless earbuds", "amount": 45000, "status": "delivered", ...}
-> refund_policy({})
-> create_refund_ticket({"order_id": "ORD-1001", "reason": "damaged", ...})
Agent: ... I have opened refund ticket TCK-0001 and you should receive ₦45,000 within 5 working days.
```

Run it against a real model:

```bash
set LLM_API_KEY=sk-...                         # export on macOS or Linux
set LLM_MODEL=gpt-4o-mini
python examples/support_agent.py --live
```

Local model with Ollama:

```bash
set LLM_BASE_URL=http://localhost:11434/v1
set LLM_MODEL=llama3.1
set LLM_API_KEY=ollama
```

## Build your own agent in 20 lines

```python
from agentkit import Agent, OpenAIChat, tool

@tool
def get_exchange_rate(currency: str) -> float:
    """Get today's naira exchange rate.

    Args:
        currency: ISO code such as USD or GBP
    """
    return {"USD": 1500.0, "GBP": 1900.0}.get(currency.upper(), 0.0)

@tool(requires_confirmation=True)
def send_invoice(email: str, amount: float) -> str:
    """Email an invoice to a customer."""
    return f"Invoice for {amount} sent to {email}"

agent = Agent(
    OpenAIChat(),
    tools=[get_exchange_rate, send_invoice],
    system_prompt="You are a finance assistant for a Lagos agency.",
    confirm=lambda name, args: input(f"Allow {name}{args}? ") == "y",
)

result = agent.run("How much is 250 USD in naira?")
print(result.answer)
print(result.trace())
```

## How the loop works

```
user message
   -> LLM decides: answer now, or call tools
   -> tools run (with approval if required), results go back as tool messages
   -> LLM sees results and decides again
   -> stop at a final answer or at max_steps
```

| File | Purpose |
|---|---|
| `agentkit/tools.py` | `@tool` decorator, schema generation, built in tools |
| `agentkit/llm.py` | OpenAI compatible client and the scripted test model |
| `agentkit/agent.py` | the agent loop, approvals, tracing |
| `agentkit/memory.py` | conversation memory |

## Testing agents

Use `ScriptedLLM` to write fast, deterministic tests for your tools and flows:

```python
llm = ScriptedLLM([[("add", {"a": 2, "b": 3})], "The answer is 5."])
result = Agent(llm, tools=[add]).run("What is 2 + 3?")
assert result.tools_used == ["add"]
```

## Tests

```bash
pip install pytest
pytest -q
```

## Work with us

Laskenta Technologies designs and deploys AI agents for customer support, sales, operations and finance. Contact support@laskentatech.pro.

## License

MIT, Copyright 2026 Laskenta Technologies Limited. If you learned something from the code, please star the repo.
