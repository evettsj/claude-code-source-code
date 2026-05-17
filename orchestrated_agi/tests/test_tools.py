"""Tests for the tool layer."""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestCalculatorTool:
    @pytest.mark.asyncio
    async def test_basic_arithmetic(self):
        from orchestrated_agi.tools.calculator import CalculatorTool
        tool = CalculatorTool()
        result = await tool.execute({"expression": "2 + 3 * 4"})
        assert result.success
        assert "14" in result.output

    @pytest.mark.asyncio
    async def test_power(self):
        from orchestrated_agi.tools.calculator import CalculatorTool
        tool = CalculatorTool()
        result = await tool.execute({"expression": "2 ** 10"})
        assert result.success
        assert "1024" in result.output

    @pytest.mark.asyncio
    async def test_division_by_zero(self):
        from orchestrated_agi.tools.calculator import CalculatorTool
        tool = CalculatorTool()
        result = await tool.execute({"expression": "1 / 0"})
        assert not result.success
        assert "zero" in result.error.lower()

    @pytest.mark.asyncio
    async def test_unsafe_expression_rejected(self):
        from orchestrated_agi.tools.calculator import CalculatorTool
        tool = CalculatorTool()
        result = await tool.execute({"expression": "__import__('os').system('ls')"})
        assert not result.success


class TestFileSystemTool:
    @pytest.mark.asyncio
    async def test_write_and_read(self, tmp_path):
        from orchestrated_agi.tools.file_system import FileSystemTool
        tool = FileSystemTool(sandbox_dir=str(tmp_path))
        write_result = await tool.execute({"action": "write", "path": "test.txt", "content": "hello world"})
        assert write_result.success

        read_result = await tool.execute({"action": "read", "path": "test.txt"})
        assert read_result.success
        assert "hello world" in read_result.output

    @pytest.mark.asyncio
    async def test_path_traversal_blocked(self, tmp_path):
        from orchestrated_agi.tools.file_system import FileSystemTool
        tool = FileSystemTool(sandbox_dir=str(tmp_path))
        result = await tool.execute({"action": "read", "path": "../../etc/passwd"})
        assert not result.success
        assert "escapes" in result.error.lower() or "sandbox" in result.error.lower()

    @pytest.mark.asyncio
    async def test_list_directory(self, tmp_path):
        from orchestrated_agi.tools.file_system import FileSystemTool
        (tmp_path / "file1.txt").write_text("a")
        (tmp_path / "file2.txt").write_text("b")
        tool = FileSystemTool(sandbox_dir=str(tmp_path))
        result = await tool.execute({"action": "list", "path": "."})
        assert result.success
        assert "file1.txt" in result.output


class TestCodeInterpreterTool:
    @pytest.mark.asyncio
    async def test_basic_execution(self, tmp_path):
        from orchestrated_agi.tools.code_interpreter import CodeInterpreterTool
        tool = CodeInterpreterTool(sandbox_dir=str(tmp_path))
        result = await tool.execute({"code": "print('hello')"})
        assert result.success
        assert "hello" in result.output

    @pytest.mark.asyncio
    async def test_blocks_dangerous_import(self, tmp_path):
        from orchestrated_agi.tools.code_interpreter import CodeInterpreterTool
        tool = CodeInterpreterTool(sandbox_dir=str(tmp_path))
        result = await tool.execute({"code": "import os\nprint(os.getcwd())"})
        assert not result.success
        assert "Unsafe" in result.error or "Blocked" in result.error

    @pytest.mark.asyncio
    async def test_blocks_exec(self, tmp_path):
        from orchestrated_agi.tools.code_interpreter import CodeInterpreterTool
        tool = CodeInterpreterTool(sandbox_dir=str(tmp_path))
        result = await tool.execute({"code": "exec('print(1)')"})
        assert not result.success


class TestToolRegistry:
    @pytest.mark.asyncio
    async def test_register_and_execute(self):
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.calculator import CalculatorTool
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        result = await registry.execute("calculator", {"expression": "1 + 1"})
        assert result.success
        assert "2" in result.output

    def test_duplicate_registration_raises(self):
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.calculator import CalculatorTool
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        with pytest.raises(ValueError):
            registry.register(CalculatorTool())

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error_result(self):
        from orchestrated_agi.tools.registry import ToolRegistry
        registry = ToolRegistry()
        result = await registry.execute("nonexistent_tool", {})
        assert not result.success

    def test_filtered_registry(self):
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.calculator import CalculatorTool
        from orchestrated_agi.tools.web_search import WebSearchTool
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        registry.register(WebSearchTool())
        filtered = registry.filtered(["calculator"])
        assert len(filtered.list_tools()) == 1
        assert filtered.list_tools()[0].name == "calculator"
