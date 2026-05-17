"""Approximate token counting using tiktoken with len//4 fallback."""

from __future__ import annotations

from ..core.base import Message


def count_tokens(text: str, model: str = "gpt-4") -> int:
    try:
        import tiktoken
        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))
    except Exception:
        return len(text) // 4


def count_messages(messages: list[Message], model: str = "gpt-4") -> int:
    """Count tokens across all messages including per-message overhead."""
    total = 0
    for m in messages:
        total += count_tokens(m.content, model) + 4  # 4-token overhead per message
    total += 2  # priming tokens
    return total
