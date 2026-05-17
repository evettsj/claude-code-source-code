"""Load user-created tools from disk and re-register them in the live ToolRegistry.

Called by ManagerAgent.__init__() so dynamically created tools survive session restarts.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from .base import ToolSpec

if TYPE_CHECKING:
    from .registry import ToolRegistry
    from ..memory.memory_manager import MemoryManager

logger = logging.getLogger(__name__)

_TOOLS_FILE = ".agi_tools.json"


def load_persisted_tools(
    registry: "ToolRegistry",
    memory_manager: "MemoryManager",
    sandbox_dir: str = "./workspace",
) -> int:
    """Re-register all tools previously created via tool_creator.

    Returns the count of tools successfully loaded.
    """
    tools_file = Path(sandbox_dir) / _TOOLS_FILE
    if not tools_file.exists():
        return 0

    try:
        saved: list[dict] = json.loads(tools_file.read_text())
    except Exception as e:
        logger.warning("Failed to read persisted tools file %s: %s", tools_file, e)
        return 0

    loaded = 0
    for entry in saved:
        name = entry.get("name", "")
        code = entry.get("code", "")
        description = entry.get("description", "")
        parameters = entry.get("parameters", {"type": "object", "properties": {}})

        if not name or not code:
            continue

        spec = ToolSpec(name=name, description=description, parameters=parameters, returns="string")

        ns: dict = {}
        try:
            exec(compile(code, f"<tool:{name}>", "exec"), ns)  # noqa: S102
            execute_fn = ns.get("execute")
            if execute_fn is None:
                logger.warning("Persisted tool '%s' has no execute() function — skipping", name)
                continue

            # User code defines execute(params: dict); adapt to register_function's **kwargs convention.
            _inner = execute_fn

            async def _adapted(**kwargs):
                return await _inner(kwargs)

            registry.register_function(_adapted, spec, overwrite=True)
            loaded += 1
            logger.info("Reloaded persisted tool: '%s'", name)
        except Exception as e:
            logger.warning("Failed to reload persisted tool '%s': %s", name, e)

    if loaded:
        logger.info("Loaded %d persisted tool(s) from %s", loaded, tools_file)
    return loaded
