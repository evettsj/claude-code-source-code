"""Abstract LLM provider interface and shared message types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import AsyncIterator

from pydantic import BaseModel


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class Message(BaseModel):
    role: Role
    content: str
    metadata: dict = {}


class LLMResponse(BaseModel):
    content: str
    finish_reason: str = "stop"
    input_tokens: int = 0
    output_tokens: int = 0
    raw: dict = {}


class LLMError(Exception):
    """Raised when an LLM provider call fails."""

    def __init__(self, provider: str, message: str, status_code: int = 0):
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"[{provider}] {message} (status={status_code})")


class LLMProvider(ABC):
    """Abstract base for all LLM backends. Only complete() is strictly required."""

    @abstractmethod
    async def complete(self, messages: list[Message], **kwargs) -> LLMResponse:
        """Send messages and return the full completion."""

    async def stream(self, messages: list[Message], **kwargs) -> AsyncIterator[str]:
        """Stream completion tokens. Default falls back to complete()."""
        response = await self.complete(messages, **kwargs)
        yield response.content
