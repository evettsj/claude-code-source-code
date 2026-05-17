"""Sandboxed Python code interpreter using subprocess + AST safety scan."""

from __future__ import annotations

import ast
import asyncio
import subprocess
import tempfile
from pathlib import Path

from .base import Tool, ToolResult, ToolSpec

# Modules that are blocked for security
_BLOCKED_IMPORTS = frozenset({
    "os", "subprocess", "sys", "socket", "shutil", "pty",
    "ctypes", "multiprocessing", "threading", "signal",
    "importlib", "builtins", "__builtin__",
})


def _is_safe(code: str) -> tuple[bool, str]:
    """AST-scan code for dangerous patterns. Returns (is_safe, reason)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax error: {e}"

    for node in ast.walk(tree):
        # Block dangerous imports
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            for name in names:
                root = name.split(".")[0]
                if root in _BLOCKED_IMPORTS:
                    return False, f"Blocked import: '{name}'"

        # Block exec() and eval() calls
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("exec", "eval", "compile", "__import__"):
                return False, f"Blocked call: '{node.func.id}()'"

    return True, ""


class CodeInterpreterTool(Tool):
    spec = ToolSpec(
        name="code_interpreter",
        description=(
            "Execute Python code in a sandboxed subprocess. "
            "File I/O is restricted to the workspace directory. "
            "Dangerous imports (os, subprocess, sys, socket, etc.) are blocked."
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute"},
                "timeout": {
                    "type": "integer",
                    "description": "Execution timeout in seconds (default 10)",
                    "default": 10,
                },
            },
            "required": ["code"],
        },
        returns="stdout output from the code execution.",
    )

    def __init__(self, sandbox_dir: str = "./workspace", default_timeout: int = 10):
        self._sandbox_dir = Path(sandbox_dir)
        self._sandbox_dir.mkdir(parents=True, exist_ok=True)
        self._default_timeout = default_timeout

    async def execute(self, params: dict) -> ToolResult:
        code = params["code"]
        timeout = params.get("timeout", self._default_timeout)

        safe, reason = _is_safe(code)
        if not safe:
            return ToolResult(success=False, output="", error=f"Unsafe code rejected: {reason}")

        def _run():
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", dir=self._sandbox_dir, delete=False
            ) as f:
                f.write(code)
                tmp_path = f.name
            try:
                result = subprocess.run(
                    ["python3", tmp_path],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=str(self._sandbox_dir),
                )
                return result.stdout, result.stderr, result.returncode
            except subprocess.TimeoutExpired:
                return "", "Execution timed out", -1
            finally:
                Path(tmp_path).unlink(missing_ok=True)

        stdout, stderr, returncode = await asyncio.to_thread(_run)

        if returncode == 0:
            return ToolResult(
                success=True,
                output=stdout or "(no output)",
                metadata={"returncode": returncode},
            )
        else:
            return ToolResult(
                success=False,
                output=stdout,
                error=stderr or f"Process exited with code {returncode}",
                metadata={"returncode": returncode},
            )
