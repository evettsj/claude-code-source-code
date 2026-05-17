"""Safe file system tool sandboxed to the workspace directory."""

from __future__ import annotations

import asyncio
from pathlib import Path

from .base import Tool, ToolResult, ToolSpec


class FileSystemTool(Tool):
    spec = ToolSpec(
        name="file_system",
        description=(
            "Read, write, list, or delete files within the workspace directory. "
            "Paths outside the workspace are rejected for security."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["read", "write", "list", "delete"],
                    "description": "File operation to perform",
                },
                "path": {
                    "type": "string",
                    "description": "File or directory path (relative to workspace)",
                },
                "content": {
                    "type": "string",
                    "description": "Content to write (required for 'write' action)",
                },
            },
            "required": ["action", "path"],
        },
        returns="File contents, directory listing, or operation status message.",
    )

    def __init__(self, sandbox_dir: str = "./workspace"):
        self._sandbox = Path(sandbox_dir).resolve()
        self._sandbox.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, path: str) -> Path:
        """Resolve path and verify it stays within sandbox."""
        resolved = (self._sandbox / path).resolve()
        if not str(resolved).startswith(str(self._sandbox)):
            raise PermissionError(f"Path '{path}' escapes the sandbox directory.")
        return resolved

    async def execute(self, params: dict) -> ToolResult:
        action = params["action"]
        path_str = params.get("path", "")

        def _do():
            try:
                path = self._safe_path(path_str)
            except PermissionError as e:
                return ToolResult(success=False, output="", error=str(e))

            if action == "read":
                if not path.exists():
                    return ToolResult(success=False, output="", error=f"File not found: {path_str}")
                content = path.read_text(encoding="utf-8", errors="replace")
                return ToolResult(success=True, output=content)

            elif action == "write":
                content = params.get("content", "")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
                return ToolResult(success=True, output=f"Written {len(content)} bytes to {path_str}")

            elif action == "list":
                target = path if path.is_dir() else path.parent
                if not target.exists():
                    return ToolResult(success=False, output="", error=f"Directory not found: {path_str}")
                entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name))
                lines = []
                for e in entries:
                    kind = "FILE" if e.is_file() else "DIR "
                    lines.append(f"[{kind}] {e.name}")
                return ToolResult(success=True, output="\n".join(lines) or "(empty directory)")

            elif action == "delete":
                if not path.exists():
                    return ToolResult(success=False, output="", error=f"Not found: {path_str}")
                if path.is_dir():
                    return ToolResult(success=False, output="", error="Cannot delete directories (only files)")
                path.unlink()
                return ToolResult(success=True, output=f"Deleted: {path_str}")

            else:
                return ToolResult(success=False, output="", error=f"Unknown action: {action}")

        return await asyncio.to_thread(_do)
