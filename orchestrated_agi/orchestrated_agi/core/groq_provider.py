"""Groq LLM provider (OpenAI-compatible SDK)."""

from __future__ import annotations

from .base import LLMError, LLMProvider, LLMResponse, Message


class GroqProvider(LLMProvider):
    def __init__(self, model: str, api_key: str, temperature: float = 0.2, max_tokens: int = 4096):
        try:
            from groq import AsyncGroq
        except ImportError:
            raise ImportError("Install groq: pip install groq")

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = AsyncGroq(api_key=api_key)

    def _to_messages(self, messages: list[Message]) -> list[dict]:
        return [{"role": m.role.value, "content": m.content} for m in messages]

    async def complete(self, messages: list[Message], **kwargs) -> LLMResponse:
        try:
            resp = await self._client.chat.completions.create(
                model=self.model,
                messages=self._to_messages(messages),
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
        except Exception as e:
            status = getattr(e, "status_code", 0)
            raise LLMError("groq", str(e), status)
