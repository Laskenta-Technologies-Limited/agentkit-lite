"""A customer support agent for an online store.

Offline demo (no API key needed, uses a scripted model):
    python examples/support_agent.py

With a real model (any OpenAI compatible endpoint):
    set LLM_API_KEY=sk-...            (export on macOS or Linux)
    python examples/support_agent.py --live
"""

import os
import sys
from typing import Literal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agentkit import Agent, OpenAIChat, ScriptedLLM, calculator, tool  # noqa: E402

ORDERS = {
    "ORD-1001": {"item": "Wireless earbuds", "amount": 45000, "status": "delivered", "days_since_delivery": 3},
    "ORD-1002": {"item": "Office chair", "amount": 120000, "status": "in transit", "eta_days": 2},
    "ORD-1003": {"item": "Blender", "amount": 38000, "status": "delivered", "days_since_delivery": 20},
}
TICKETS = []


@tool
def lookup_order(order_id: str) -> dict:
    """Get the status and details of an order.

    Args:
        order_id: the order reference, for example ORD-1001
    """
    order = ORDERS.get(order_id.upper())
    return order or {"error": f"No order found with id {order_id}"}


@tool
def refund_policy() -> str:
    """Return the store's refund policy."""
    return "Refunds are allowed within 14 days of delivery for damaged or wrong items. Refunds take 5 working days."


@tool(requires_confirmation=True)
def create_refund_ticket(order_id: str, reason: Literal["damaged", "wrong item", "other"], note: str = "") -> dict:
    """Open a refund ticket for the operations team.

    Args:
        order_id: the order reference
        reason: why the customer wants a refund
        note: extra details from the customer
    """
    ticket = {"ticket_id": f"TCK-{len(TICKETS) + 1:04d}", "order_id": order_id, "reason": reason, "note": note}
    TICKETS.append(ticket)
    return ticket


SYSTEM = """You are the support assistant for Brightmart, an online store in Nigeria.
Always look up the order before answering questions about it. Follow the refund policy strictly.
Only create a refund ticket when the policy allows it. Amounts are in naira."""

OFFLINE_SCRIPT = [
    [("lookup_order", {"order_id": "ORD-1001"}), ("refund_policy", {})],
    [("create_refund_ticket", {"order_id": "ORD-1001", "reason": "damaged", "note": "left earbud not charging"})],
    "I'm sorry about the earbuds. Your order ORD-1001 was delivered 3 days ago, so it is within the 14 day refund "
    "window. I have opened refund ticket TCK-0001 and you should receive ₦45,000 within 5 working days.",
]


def main():
    live = "--live" in sys.argv
    llm = OpenAIChat() if live else ScriptedLLM(OFFLINE_SCRIPT)
    agent = Agent(
        llm,
        tools=[lookup_order, refund_policy, create_refund_ticket, calculator],
        system_prompt=SYSTEM,
        confirm=lambda name, args: input(f"\nApprove {name} {args}? [y/N] ").strip().lower() == "y" if live else True,
    )
    question = "Hi, my earbuds from order ORD-1001 arrived damaged, the left one won't charge. Can I get a refund?"
    print(f"Customer: {question}\n")
    result = agent.run(question)
    print(result.trace())
    print(f"\nAgent: {result.answer}")
    if live:
        while True:
            q = input("\nCustomer: ").strip()
            if q.lower() in ("", "exit", "quit"):
                break
            print(f"Agent: {agent.run(q).answer}")


if __name__ == "__main__":
    main()
