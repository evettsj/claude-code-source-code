"""Base Agent class shared by ManagerAgent and SpecialistAgent."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ..core.base import LLMProvider
from ..memory.memory_manager import MemoryManager
from ..memory.models import Episode
from ..settings import OrchestratorConfig
from ..tools.registry import ToolRegistry
from .models import AgentState

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    def __init__(
        self,
        llm: LLMProvider,
        tool_registry: ToolRegistry,
        memory_manager: MemoryManager,
        config: OrchestratorConfig,
        agent_id: str | None = None,
    ):
        self.llm = llm
        self.registry = tool_registry
        self.memory = memory_manager
        self.config = config
        self.agent_id = agent_id or self.__class__.__name__

    @abstractmethod
    async def run(self, task: str, **kwargs) -> AgentState:
        """Execute the task and return the final AgentState."""

    def _build_initial_state(self, task: str) -> AgentState:
        return AgentState(agent_id=self.agent_id, task=task)

    async def _finalize(self, state: AgentState) -> None:
        """Post-task: store episode in memory and optionally run self-improvement."""
        outcome = "success" if state.status == "done" and state.final_answer else "failure"
        score = 1.0 if outcome == "success" else 0.0

        episode = Episode(
            task_description=state.task,
            steps=[s.model_dump(mode="json") for s in state.history],
            outcome=outcome,
            score=score,
        )
        await self.memory.record_episode(episode)

        if self.config.enable_self_improvement:
            try:
                from ..self_improvement.critic import Critic
                from ..self_improvement.trajectory_store import TrajectoryStore
                from ..self_improvement.prompt_optimizer import PromptOptimizer
                from ..self_improvement.models import Trajectory

                trajectory = Trajectory(
                    task=state.task,
                    steps=[s.model_dump(mode="json") for s in state.history],
                    outcome=outcome,
                    score=score,
                )
                critic = Critic(self.llm)
                critique = await critic.critique(trajectory)

                trajectory.critique = str(critique.model_dump())
                trajectory.score = critique.score

                store = TrajectoryStore(self.memory.config.sqlite_path.replace("episodic", "trajectories"))
                optimizer = PromptOptimizer(self.llm, store, self.memory)
                await optimizer.optimize_after_task(trajectory, critique)

            except Exception as e:
                logger.warning("Self-improvement step failed (non-fatal): %s", e)
