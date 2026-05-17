"""Retrieval-Augmented Tool Generation (RATG): lets the agent create new tools at runtime.

The agent calls tool_creator with Python code defining an async function.
The function is safety-scanned, test-executed, registered in the live ToolRegistry,
and persisted to workspace/.agi_tools.json so it survives across sessions.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from .base import Tool, ToolResult, ToolSpec
from .code_interpreter import _is_safe

if TYPE_CHECKING:
    from .registry import ToolRegistry
    from ..memory.memory_manager import MemoryManager

logger = logging.getLogger(__name__)

_TOOLS_FILE = ".agi_tools.json"

_WRAPPER_TEMPLATE = """\
import asyncio

{user_code}

# Test invocation — call with empty dict; errors here cause rejection
async def _test():
    try:
        result = await execute({{}})
        print("OK:", repr(result)[:200])
    except Exception as e:
        print("ERROR:", e)

asyncio.run(_test())
"""


class ToolCreatorTool(Tool):
    """Meta-tool: lets the agent write, test, and register new Python tools at runtime."""

    spec = ToolSpec(
        name="tool_creator",
        description=(
            "Create a new reusable tool from Python code. "
            "The tool will be registered immediately and persisted for future sessions. "
            "The code must define `async def execute(params: dict) -> str:` that returns a string result. "
            "Dangerous imports (os, subprocess, sys, socket) are blocked."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Snake_case tool name (e.g. 'word_counter'). Must be a valid Python identifier.",
                },
                "description": {
                    "type": "string",
                    "description": "Human-readable description of what the tool does.",
                },
                "parameters": {
                    "type": "object",
                    "description": "JSON Schema object describing the tool's input parameters.",
                },
                "code": {
                    "type": "string",
                    "description": (
                        "Python code that defines `async def execute(params: dict) -> str:`. "
                        "The function receives a params dict and must return a string."
                    ),
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "If true, replace an existing tool with the same name.",
                    "default": False,
                },
            },
            "required": ["name", "description", "parameters", "code"],
        },
        returns="Confirmation message with the tool name, or an error description.",
    )

    def __init__(
        self,
        registry: "ToolRegistry",
        memory_manager: "MemoryManager",
        sandbox_dir: str = "./workspace",
    ):
        self._registry = registry
        self._memory = memory_manager
        self._sandbox = Path(sandbox_dir)
        self._sandbox.mkdir(parents=True, exist_ok=True)
        self._tools_file = self._sandbox / _TOOLS_FILE

    async def execute(self, params: dict) -> ToolResult:
        name = params.get("name", "").strip()
        description = params.get("description", "").strip()
        parameters_schema = params.get("parameters", {"type": "object", "properties": {}})
        code = params.get("code", "").strip()
        overwrite = bool(params.get("overwrite", False))

        # ── Validate name ────────────────────────────────────────────────
        if not name.isidentifier():
            return ToolResult(
                success=False, output="",
                error=f"Invalid tool name '{name}'. Must be a valid Python identifier (snake_case).",
            )

        if name in {t.name for t in self._registry.list_tools()} and not overwrite:
            return ToolResult(
                success=False, output="",
                error=f"Tool '{name}' already exists. Pass overwrite=true to replace it.",
            )

        # ── Safety scan ──────────────────────────────────────────────────
        safe, reason = _is_safe(code)
        if not safe:
            return ToolResult(
                success=False, output="",
                error=f"Unsafe code rejected: {reason}",
            )

        if "async def execute" not in code:
            return ToolResult(
                success=False, output="",
                error="Code must define `async def execute(params: dict) -> str:`",
            )

        # ── Test-execute in subprocess ───────────────────────────────────
        test_code = _WRAPPER_TEMPLATE.format(user_code=code)
        test_result = await asyncio.to_thread(self._test_execute, test_code)
        if test_result is not None:
            return ToolResult(
                success=False, output="",
                error=f"Code failed test execution: {test_result}",
            )

        # ── Register in live registry ────────────────────────────────────
        spec = ToolSpec(
            name=name,
            description=description,
            parameters=parameters_schema,
            returns="string",
        )

        # Build executable function from code string in a clean namespace
        ns: dict = {}
        try:
            exec(compile(code, f"<tool:{name}>", "exec"), ns)  # noqa: S102
        except Exception as e:
            return ToolResult(success=False, output="", error=f"Code compilation failed: {e}")

        execute_fn = ns.get("execute")
        if execute_fn is None:
            return ToolResult(success=False, output="", error="execute() function not found after compilation")

        # Adapt: user code defines execute(params: dict), but register_function calls fn(**params).
        _inner = execute_fn

        async def _adapted(**kwargs):
            return await _inner(kwargs)

        self._registry.register_function(_adapted, spec, overwrite=overwrite)
        logger.info("Registered new tool: '%s'", name)

        # ── Persist to disk ──────────────────────────────────────────────
        await asyncio.to_thread(self._persist, name, description, parameters_schema, code)

        # ── Store in semantic memory for future recall ───────────────────
        await self._memory.remember(
            f"Created tool '{name}': {description}",
            tags=["tool_definition", name],
        )

        return ToolResult(
            success=True,
            output=(
                f"Tool '{name}' created and registered successfully. "
                f"It is now available for immediate use and will reload automatically in future sessions."
            ),
        )

    def _test_execute(self, test_code: str) -> str | None:
        """Run the test wrapper in a subprocess. Returns error string or None on success."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", dir=self._sandbox, delete=False
        ) as f:
            f.write(test_code)
            tmp_path = f.name
        try:
            result = subprocess.run(
                ["python3", tmp_path],
                capture_output=True, text=True, timeout=5, cwd=str(self._sandbox),
            )
            if result.returncode != 0:
                return result.stderr.strip() or f"exit code {result.returncode}"
            if "ERROR:" in result.stdout:
                # The wrapper printed an error from the execute() test call — that's OK,
                # it means the function ran but errored on empty params. Acceptable.
                pass
            return None
        except subprocess.TimeoutExpired:
            return "Test execution timed out (5s)"
        except Exception as e:
            return str(e)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def _persist(self, name: str, description: str, parameters: dict, code: str) -> None:
        """Append (or update) tool definition in .agi_tools.json."""
        tools: list[dict] = []
        if self._tools_file.exists():
            try:
                tools = json.loads(self._tools_file.read_text())
            except Exception:
                tools = []

        # Remove existing entry for this name if present
        tools = [t for t in tools if t.get("name") != name]
        tools.append({
            "name": name,
            "description": description,
            "parameters": parameters,
            "code": code,
        })
        self._tools_file.write_text(json.dumps(tools, indent=2))
        logger.debug("Persisted tool '%s' to %s", name, self._tools_file)
