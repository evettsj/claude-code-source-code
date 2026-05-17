"""OpenAI LLM provider."""

from __future__ import annotations

from typing import AsyncIterator

from .base import LLMError, LLMProvider, LLMResponse, Message, Role


class OpenAIProvider(LLMProvider):
    def __init__(self, model: str, api_key: str, temperature: float = 0.2, max_tokens: int = 4096, **kwargs):
        try:
            from openai import AsyncOpenAI, APIError, RateLimitError
        except ImportError:
            raise ImportError("Install openai: pip install openai")

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = AsyncOpenAI(api_key=api_key, **kwargs)
        self._APIError = APIError
        self._RateLimitError = RateLimitError

    def _to_openai_messages(self, messages: list[Message]) -> list[dict]:
        return [{"role": m.role.value, "content": m.content} for m in messages]

    async def complete(self, messages: list[Message], **kwargs) -> LLMResponse:
        try:
            resp = await self._client.chat.completions.create(
                model=self.model,
                messages=self._to_openai_messages(messages),
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            )
            choice = resp.choices[0]
            return LLMResponse(
                content=choice.message.content or "",
                finish_reason=choice.finish_reason or "stop",
                input_tokens=resp.usage.prompt_tokens if resp.usage else 0,
                output_tokens=resp.usage.completion_tokens if resp.usage else 0,
            )
        except self._RateLimitError as e:
            raise LLMError("openai", f"Rate limit exceeded: {e}", 429)
        except self._APIError as e:
            raise LLMError("openai", str(e), getattr(e, "status_code", 0))

    async def stream(self, messages: list[Message], **kwargs) -> AsyncIterator[str]:
        try:
            async with await self._client.chat.completions.create(
                model=self.model,
                messages=self._to_openai_messages(messages),
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                stream=True,
            ) as stream:
                async for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta
        except self._APIError as e:
            raise LLMError("openai", str(e), getattr(e, "status_code", 0))
