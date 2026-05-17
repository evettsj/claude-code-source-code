"""Short-term working memory with automatic context-window management."""

from __future__ import annotations

import logging
from collections import deque
from typing import TYPE_CHECKING

from ..core.base import Message, Role
from ..utils.token_counter import count_messages

if TYPE_CHECKING:
    from ..core.base import LLMProvider

logger = logging.getLogger(__name__)


class WorkingMemory:
    """Token-budget deque of Messages. Auto-summarizes when budget exceeded."""

    def __init__(self, token_budget: int = 8000):
        self.token_budget = token_budget
        self._messages: deque[Message] = deque()
        self._system_prompt: str = ""

    def set_system_prompt(self, content: str) -> None:
        self._system_prompt = content

    def add_message(self, message: Message) -> None:
        self._messages.append(message)

    def get_messages(self) -> list[Message]:
        msgs: list[Message] = []
        if self._system_prompt:
            msgs.append(Message(role=Role.SYSTEM, content=self._system_prompt))
        msgs.extend(self._messages)
        return msgs

    def token_count(self) -> int:
        return count_messages(self.get_messages())

    def clear(self) -> None:
        self._messages.clear()

    async def maybe_summarize(self, llm: "LLMProvider") -> None:
        """If over budget, summarize and prune the oldest 25% of non-system messages."""
        if self.token_count() <= self.token_budget:
            return

        msgs = list(self._messages)
        cutoff = max(1, len(msgs) // 4)
        to_summarize = msgs[:cutoff]
        keep = msgs[cutoff:]

        combined = "\n".join(f"{m.role.value}: {m.content}" for m in to_summarize)
        summary_prompt = [
            Message(role=Role.SYSTEM, content="Summarize the following conversation excerpt concisely:"),
            Message(role=Role.USER, content=combined),
        ]
        try:
            resp = await llm.complete(summary_prompt, max_tokens=300)
            summary_text = resp.content
        except Exception:
            summary_text = f"[{len(to_summarize)} earlier messages omitted]"

        self._messages = deque([
            Message(role=Role.USER, content=f"[Context summary: {summary_text}]"),
            *keep,
        ])
        logger.debug("Working memory summarized: %d messages → 1 summary", cutoff)
