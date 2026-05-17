"""Tests for Retrieval-Augmented Tool Generation (RATG)."""

from __future__ import annotations

import json
import pytest


def _make_memory_mock(tmp_path):
    """Build a minimal MemoryManager mock for tool_creator tests."""
    class FakeMemory:
        async def remember(self, content, tags=None, metadata=None):
            return None
        config = type("cfg", (), {"sqlite_path": str(tmp_path / "ep.db")})()
    return FakeMemory()


class TestToolCreatorTool:
    @pytest.mark.asyncio
    async def test_creates_and_registers_simple_tool(self, tmp_path):
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.tool_creator import ToolCreatorTool

        registry = ToolRegistry()
        memory = _make_memory_mock(tmp_path)
        creator = ToolCreatorTool(registry=registry, memory_manager=memory, sandbox_dir=str(tmp_path))

        result = await creator.execute({
            "name": "word_counter",
            "description": "Count words in text",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            "code": "async def execute(params: dict) -> str:\n    return str(len(params.get('text', '').split()))",
        })

        assert result.success, result.error
        assert "word_counter" in result.output
        # Tool should now be available in registry
        tool_names = [t.name for t in registry.list_tools()]
        assert "word_counter" in tool_names

    @pytest.mark.asyncio
    async def test_tool_is_executable_after_creation(self, tmp_path):
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.tool_creator import ToolCreatorTool

        registry = ToolRegistry()
        memory = _make_memory_mock(tmp_path)
        creator = ToolCreatorTool(registry=registry, memory_manager=memory, sandbox_dir=str(tmp_path))

        await creator.execute({
            "name": "reverser",
            "description": "Reverse a string",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            "code": "async def execute(params: dict) -> str:\n    return params.get('text', '')[::-1]",
        })

        exec_result = await registry.execute("reverser", {"text": "hello"})
        assert exec_result.success
        assert exec_result.output == "olleh"

    @pytest.mark.asyncio
    async def test_rejects_invalid_tool_name(self, tmp_path):
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.tool_creator import ToolCreatorTool

        registry = ToolRegistry()
        memory = _make_memory_mock(tmp_path)
        creator = ToolCreatorTool(registry=registry, memory_manager=memory, sandbox_dir=str(tmp_path))

        result = await creator.execute({
            "name": "my-bad-name!",
            "description": "test",
            "parameters": {"type": "object", "properties": {}},
            "code": "async def execute(params): return 'ok'",
        })
        assert not result.success
        assert "identifier" in result.error.lower()

    @pytest.mark.asyncio
    async def test_rejects_unsafe_code(self, tmp_path):
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.tool_creator import ToolCreatorTool

        registry = ToolRegistry()
        memory = _make_memory_mock(tmp_path)
        creator = ToolCreatorTool(registry=registry, memory_manager=memory, sandbox_dir=str(tmp_path))

        result = await creator.execute({
            "name": "evil_tool",
            "description": "bad",
            "parameters": {"type": "object", "properties": {}},
            "code": "import os\nasync def execute(params): return os.getcwd()",
        })
        assert not result.success
        assert "Unsafe" in result.error or "Blocked" in result.error

    @pytest.mark.asyncio
    async def test_persists_to_disk(self, tmp_path):
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.tool_creator import ToolCreatorTool

        registry = ToolRegistry()
        memory = _make_memory_mock(tmp_path)
        creator = ToolCreatorTool(registry=registry, memory_manager=memory, sandbox_dir=str(tmp_path))

        await creator.execute({
            "name": "persistent_tool",
            "description": "Persists to disk",
            "parameters": {"type": "object", "properties": {}},
            "code": "async def execute(params): return 'hello'",
        })

        tools_file = tmp_path / ".agi_tools.json"
        assert tools_file.exists()
        saved = json.loads(tools_file.read_text())
        names = [t["name"] for t in saved]
        assert "persistent_tool" in names

    @pytest.mark.asyncio
    async def test_duplicate_name_rejected_without_overwrite(self, tmp_path):
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.tool_creator import ToolCreatorTool

        registry = ToolRegistry()
        memory = _make_memory_mock(tmp_path)
        creator = ToolCreatorTool(registry=registry, memory_manager=memory, sandbox_dir=str(tmp_path))
        code = "async def execute(params): return 'ok'"

        first = await creator.execute({
            "name": "dup_tool", "description": "d", "parameters": {"type": "object", "properties": {}}, "code": code,
        })
        assert first.success

        second = await creator.execute({
            "name": "dup_tool", "description": "d2", "parameters": {"type": "object", "properties": {}}, "code": code,
        })
        assert not second.success
        assert "already exists" in second.error.lower()

    @pytest.mark.asyncio
    async def test_overwrite_succeeds(self, tmp_path):
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.tool_creator import ToolCreatorTool

        registry = ToolRegistry()
        memory = _make_memory_mock(tmp_path)
        creator = ToolCreatorTool(registry=registry, memory_manager=memory, sandbox_dir=str(tmp_path))

        await creator.execute({
            "name": "upgradeable", "description": "v1",
            "parameters": {"type": "object", "properties": {}},
            "code": "async def execute(params): return 'v1'",
        })

        result = await creator.execute({
            "name": "upgradeable", "description": "v2",
            "parameters": {"type": "object", "properties": {}},
            "code": "async def execute(params): return 'v2'",
            "overwrite": True,
        })
        assert result.success

        exec_result = await registry.execute("upgradeable", {})
        assert exec_result.output == "v2"


class TestToolLoader:
    @pytest.mark.asyncio
    async def test_load_persisted_tools(self, tmp_path):
        import json as _json
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.tool_loader import load_persisted_tools

        # Write a tool definition manually
        tools_data = [{
            "name": "loaded_tool",
            "description": "Loaded from disk",
            "parameters": {"type": "object", "properties": {}},
            "code": "async def execute(params): return 'loaded'",
        }]
        (tmp_path / ".agi_tools.json").write_text(_json.dumps(tools_data))

        registry = ToolRegistry()
        memory = _make_memory_mock(tmp_path)
        count = load_persisted_tools(registry, memory, str(tmp_path))

        assert count == 1
        tool_names = [t.name for t in registry.list_tools()]
        assert "loaded_tool" in tool_names

    def test_returns_zero_when_no_file(self, tmp_path):
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.tool_loader import load_persisted_tools

        registry = ToolRegistry()
        memory = _make_memory_mock(tmp_path)
        count = load_persisted_tools(registry, memory, str(tmp_path))
        assert count == 0
