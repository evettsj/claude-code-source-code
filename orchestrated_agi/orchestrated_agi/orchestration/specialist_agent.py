"""Specialist agents focused on specific task categories."""

from __future__ import annotations

import logging

from ..core.base import LLMProvider, Message, Role
from ..memory.memory_manager import MemoryManager
from ..settings import OrchestratorConfig
from ..tools.registry import ToolRegistry
from .agent import BaseAgent
from .models import AgentState
from .planner import Planner
from .react_loop import ReActLoop

logger = logging.getLogger(__name__)

# System prompt prefixes per specialist type
_SPECIALIST_PREFIXES: dict[str, str] = {
    "researcher": (
        "You are a research specialist. Prioritize web_search to find accurate, up-to-date information. "
        "Cite sources and cross-reference multiple results."
    ),
    "coder": (
        "You are a software engineer specialist. Write clean, working Python code. "
        "Use code_interpreter to test your implementations before reporting results."
    ),
    "analyst": (
        "You are a data analyst specialist. Use calculator for computations. "
        "Break down complex problems into clear numerical steps."
    ),
    "writer": (
        "You are a writing specialist. Produce clear, well-structured prose. "
        "Use file_system to save completed documents to the workspace."
    ),
}


class SpecialistAgent(BaseAgent):
    def __init__(
        self,
        specialist_type: str,
        llm: LLMProvider,
        tool_registry: ToolRegistry,
        memory_manager: MemoryManager,
        config: OrchestratorConfig,
    ):
        super().__init__(llm, tool_registry, memory_manager, config, agent_id=f"specialist_{specialist_type}")
        self.specialist_type = specialist_type
        self._prefix = _SPECIALIST_PREFIXES.get(specialist_type, "")

    async def run(
        self,
        task: str,
        context: str = "",
        allowed_tools: list[str] | None = None,
    ) -> AgentState:
        state = self._build_initial_state(task)

        registry = self.registry.filtered(allowed_tools) if allowed_tools else self.registry
        planner = Planner(self.llm, registry)
        loop = ReActLoop(self.llm, registry, self.memory, self.config)

        # Prepend specialist framing to task
        full_task = f"{self._prefix}\n\n{task}" if self._prefix else task
        if context:
            full_task += f"\n\nContext from manager:\n{context}"

        plan = await planner.create_plan(full_task)
        state.plan = plan

        state = await loop.run(full_task, plan, state)

        logger.info("Specialist '%s' completed: status=%s", self.specialist_type, state.status)
        return state
