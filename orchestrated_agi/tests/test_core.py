"""Tests for the reasoning core (LLM provider abstractions)."""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from orchestrated_agi.core.base import LLMError, LLMResponse, Message, Role
from orchestrated_agi.utils.retry import retry


class TestMessages:
    def test_message_creation(self):
        m = Message(role=Role.USER, content="hello")
        assert m.role == Role.USER
        assert m.content == "hello"
        assert m.metadata == {}

    def test_llm_response(self):
        r = LLMResponse(content="test", input_tokens=10, output_tokens=5)
        assert r.content == "test"
        assert r.input_tokens == 10


class TestLLMError:
    def test_error_format(self):
        err = LLMError("openai", "Rate limited", 429)
        assert "openai" in str(err)
        assert "429" in str(err)


class TestRetryDecorator:
    @pytest.mark.asyncio
    async def test_succeeds_on_first_try(self):
        calls = []

        @retry(max_attempts=3)
        async def fn():
            calls.append(1)
            return "ok"

        result = await fn()
        assert result == "ok"
        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_retries_on_failure(self):
        calls = []

        @retry(max_attempts=3, delay=0.01)
        async def fn():
            calls.append(1)
            if len(calls) < 3:
                raise ValueError("not yet")
            return "done"

        result = await fn()
        assert result == "done"
        assert len(calls) == 3

    @pytest.mark.asyncio
    async def test_raises_after_max_attempts(self):
        @retry(max_attempts=2, delay=0.01)
        async def fn():
            raise RuntimeError("always fails")

        with pytest.raises(RuntimeError):
            await fn()


class TestAnthropicProvider:
    @pytest.mark.asyncio
    async def test_complete_returns_response(self):
        with patch("anthropic.AsyncAnthropic") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client

            mock_message = MagicMock()
            mock_message.content = [MagicMock(text="Hello world")]
            mock_message.stop_reason = "end_turn"
            mock_message.usage.input_tokens = 10
            mock_message.usage.output_tokens = 5
            mock_client.messages.create = AsyncMock(return_value=mock_message)

            from orchestrated_agi.core.anthropic_provider import AnthropicProvider
            provider = AnthropicProvider(model="claude-haiku-4-5-20251001", api_key="test-key")
            messages = [Message(role=Role.USER, content="Hi")]
            response = await provider.complete(messages)

            assert response.content == "Hello world"
            assert response.input_tokens == 10


class TestSettings:
    def test_load_defaults(self, tmp_path):
        import yaml
        config = {
            "llm": {"provider": "anthropic", "model": "claude-haiku-4-5-20251001"},
            "memory": {"working_memory_max_tokens": 4000},
        }
        config_file = tmp_path / "config.yaml"
        config_file.write_text(yaml.dump(config))

        from orchestrated_agi.settings import Settings
        settings = Settings.from_yaml(str(config_file))
        assert settings.llm.provider == "anthropic"
        assert settings.memory.working_memory_max_tokens == 4000
