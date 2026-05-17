"""Dynamic tool registry with runtime registration support."""

from __future__ import annotations

import inspect
import json
import logging
from typing import Callable, Optional

from .base import Tool, ToolResult, ToolSpec

logger = logging.getLogger(__name__)


class ToolNotFoundError(KeyError):
    pass


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool, overwrite: bool = False) -> None:
        name = tool.spec.name
        if name in self._tools and not overwrite:
            raise ValueError(f"Tool '{name}' already registered. Pass overwrite=True to replace.")
        self._tools[name] = tool
        logger.debug("Registered tool: %s", name)

    def register_function(self, fn: Callable, spec: ToolSpec, overwrite: bool = False) -> None:
        """Wrap an async (or sync) callable as a Tool and register it."""

        class FunctionTool(Tool):
            pass

        FunctionTool.spec = spec

        async def _execute(self, params: dict) -> ToolResult:
            try:
                if inspect.iscoroutinefunction(fn):
                    result = await fn(**params)
                else:
                    import asyncio
                    result = await asyncio.to_thread(fn, **params)
                return ToolResult(success=True, output=str(result))
            except Exception as e:
                return ToolResult(success=False, output="", error=str(e))

        FunctionTool.execute = _execute
        self.register(FunctionTool(), overwrite=overwrite)

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolNotFoundError(f"Tool '{name}' not found. Available: {list(self._tools)}")
        return self._tools[name]

    def list_tools(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def as_llm_tools_schema(self) -> str:
        """Return a formatted string describing all tools for injection into system prompts."""
        lines = []
        for spec in self.list_tools():
            params_str = json.dumps(spec.parameters, indent=2)
            lines.append(f"- **{spec.name}**: {spec.description}\n  Parameters: {params_str}")
        return "\n".join(lines)

    async def execute(self, name: str, params: dict) -> ToolResult:
        """Look up tool, validate params, and execute safely."""
        try:
            tool = self.get(name)
        except ToolNotFoundError as e:
            return ToolResult(success=False, output="", error=str(e))
        try:
            tool.validate_params(params)
        except ValueError as e:
            return ToolResult(success=False, output="", error=str(e))
        try:
            result = await tool.execute(params)
            logger.debug("Tool '%s' → success=%s", name, result.success)
            return result
        except Exception as e:
            logger.error("Tool '%s' raised unexpected error: %s", name, e)
            return ToolResult(success=False, output="", error=str(e))

    def filtered(self, allowed_names: list[str]) -> "ToolRegistry":
        """Return a new registry containing only the specified tools."""
        sub = ToolRegistry()
        for name in allowed_names:
            if name in self._tools:
                sub._tools[name] = self._tools[name]
        return sub
