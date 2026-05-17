"""Factory function: instantiate the correct LLMProvider from config."""

from __future__ import annotations

from .base import LLMProvider
from ..settings import LLMConfig


def get_provider(config: LLMConfig) -> LLMProvider:
    """Return an LLMProvider instance for the given config."""
    api_key = config.api_key.get_secret_value() if config.api_key else None

    if config.provider == "anthropic":
        if not api_key:
            raise ValueError(
                "Anthropic API key required. Set ANTHROPIC_API_KEY or llm.api_key in config.yaml"
            )
        from .anthropic_provider import AnthropicProvider
        return AnthropicProvider(
            model=config.model,
            api_key=api_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

    elif config.provider == "openai":
        if not api_key:
            raise ValueError(
                "OpenAI API key required. Set OPENAI_API_KEY or llm.api_key in config.yaml"
            )
        from .openai_provider import OpenAIProvider
        return OpenAIProvider(
            model=config.model,
            api_key=api_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

    elif config.provider == "groq":
        if not api_key:
            raise ValueError(
                "Groq API key required. Set GROQ_API_KEY or llm.api_key in config.yaml"
            )
        from .groq_provider import GroqProvider
        return GroqProvider(
            model=config.model,
            api_key=api_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

    elif config.provider == "ollama":
        from .ollama_provider import OllamaProvider
        return OllamaProvider(
            model=config.model,
            base_url=config.base_url or "http://localhost:11434",
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

    else:
        raise ValueError(f"Unknown provider: {config.provider!r}")
