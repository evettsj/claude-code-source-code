"""Anthropic LLM provider."""

from __future__ import annotations

from typing import AsyncIterator

from .base import LLMError, LLMProvider, LLMResponse, Message, Role


class AnthropicProvider(LLMProvider):
    def __init__(self, model: str, api_key: str, temperature: float = 0.2, max_tokens: int = 4096):
        try:
            import anthropic
        except ImportError:
            raise ImportError("Install anthropic: pip install anthropic")

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._anthropic = anthropic

    def _split_messages(self, messages: list[Message]) -> tuple[str, list[dict]]:
        """Separate system prompt from conversation messages (Anthropic API requirement)."""
        system = ""
        conv = []
        for m in messages:
            if m.role == Role.SYSTEM:
                system = m.content
            else:
                conv.append({"role": m.role.value, "content": m.content})
        return system, conv

    async def complete(self, messages: list[Message], **kwargs) -> LLMResponse:
        system, conv = self._split_messages(messages)
        try:
            resp = await self._client.messages.create(
                model=self.model,
                system=system or "You are a helpful AI assistant.",
                messages=conv,
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            )
            content = resp.content[0].text if resp.content else ""
            return LLMResponse(
                content=content,
                finish_reason=resp.stop_reason or "stop",
                input_tokens=resp.usage.input_tokens,
                output_tokens=resp.usage.output_tokens,
            )
        except self._anthropic.RateLimitError as e:
            raise LLMError("anthropic", f"Rate limit: {e}", 429)
        except self._anthropic.APIError as e:
            raise LLMError("anthropic", str(e), getattr(e, "status_code", 0))

    async def stream(self, messages: list[Message], **kwargs) -> AsyncIterator[str]:
        system, conv = self._split_messages(messages)
        try:
            async with self._client.messages.stream(
                model=self.model,
                system=system or "You are a helpful AI assistant.",
                messages=conv,
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            ) as stream:
                async for text in stream.text_stream:
                    yield text
        except self._anthropic.APIError as e:
            raise LLMError("anthropic", str(e), getattr(e, "status_code", 0))
