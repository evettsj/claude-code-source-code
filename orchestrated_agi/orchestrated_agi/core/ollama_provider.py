"""Ollama LLM provider for local models (no API key needed)."""

from __future__ import annotations

import json
from typing import AsyncIterator

import httpx

from .base import LLMError, LLMProvider, LLMResponse, Message


class OllamaProvider(LLMProvider):
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _to_messages(self, messages: list[Message]) -> list[dict]:
        return [{"role": m.role.value, "content": m.content} for m in messages]

    async def complete(self, messages: list[Message], **kwargs) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": self._to_messages(messages),
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
                "num_predict": kwargs.get("max_tokens", self.max_tokens),
            },
        }
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
                content = data.get("message", {}).get("content", "")
                return LLMResponse(content=content, finish_reason="stop", raw=data)
        except httpx.HTTPError as e:
            raise LLMError("ollama", str(e))

    async def stream(self, messages: list[Message], **kwargs) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "messages": self._to_messages(messages),
            "stream": True,
            "options": {"temperature": kwargs.get("temperature", self.temperature)},
        }
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if line:
                            data = json.loads(line)
                            token = data.get("message", {}).get("content", "")
                            if token:
                                yield token
                            if data.get("done"):
                                break
        except httpx.HTTPError as e:
            raise LLMError("ollama", str(e))
