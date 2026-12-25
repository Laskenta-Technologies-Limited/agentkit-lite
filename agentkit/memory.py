"""Conversation memory with a simple size budget."""

from __future__ import annotations


class ConversationMemory:
    def __init__(self, max_messages: int = 40):
        self.max_messages = max_messages
        self._messages: list[dict] = []

    def add(self, message: dict):
        self._messages.append(message)
        self._trim()

    def _trim(self):
        if len(self._messages) <= self.max_messages:
            return
        cut = len(self._messages) - self.max_messages
        # Never start the window on a tool result: it must follow its assistant tool call.
        while cut < len(self._messages) and self._messages[cut]["role"] == "tool":
            cut += 1
        self._messages = self._messages[cut:]

    def messages(self) -> list[dict]:
        return list(self._messages)

    def clear(self):
        self._messages.clear()

    def __len__(self):
        return len(self._messages)
