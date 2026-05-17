"""Manager Agent: orchestrates high-level task decomposition and specialist delegation."""

from __future__ import annotations

import json
import logging
import re

from ..core.base import LLMProvider, Message, Role
from ..memory.memory_manager import MemoryManager
from ..settings import OrchestratorConfig
from ..tools.calculator import CalculatorTool
from ..tools.code_interpreter import CodeInterpreterTool
from ..tools.file_system import FileSystemTool
from ..tools.registry import ToolRegistry
from ..tools.web_search import WebSearchTool
from .agent import BaseAgent
from .models import AgentState, DelegationRequest, Plan, Step, StepType
from .planner import Planner
from .react_loop import ReActLoop
from .specialist_agent import SpecialistAgent

logger = logging.getLogger(__name__)

DELEGATION_PROMPT = """\
You are coordinating a multi-step task. Decide how to handle the next step.

Overall task: {task}
Next step: {step}

Options:
1. Handle directly with the ReAct loop (for simple actions or tool calls)
2. Delegate to a specialist agent: researcher | coder | analyst | writer

If delegating, respond with JSON:
{{"delegate": true, "specialist_type": "researcher", "sub_task": "specific task for specialist"}}

If handling directly:
{{"delegate": false}}

Respond with ONLY the JSON object."""

_DELEGATE_RE = re.compile(r'\{.*?\}', re.DOTALL)


class ManagerAgent(BaseAgent):
    """Top-level agent that plans, delegates, and coordinates specialist agents."""

    def __init__(
        self,
        llm: LLMProvider,
        tool_registry: ToolRegistry | None = None,
        memory_manager: MemoryManager | None = None,
        config: OrchestratorConfig | None = None,
        sandbox_dir: str = "./workspace",
    ):
        from ..settings import MemoryConfig
        if config is None:
            config = OrchestratorConfig()

        if tool_registry is None:
            tool_registry = self._default_registry(sandbox_dir)

        # memory_manager must be provided externally in most cases
        if memory_manager is None:
            raise ValueError("MemoryManager must be provided to ManagerAgent.")

        super().__init__(llm, tool_registry, memory_manager, config, agent_id="manager")
        self._planner = Planner(llm, tool_registry)

    @staticmethod
    def _default_registry(sandbox_dir: str = "./workspace") -> ToolRegistry:
        registry = ToolRegistry()
        registry.register(WebSearchTool())
        registry.register(CodeInterpreterTool(sandbox_dir=sandbox_dir))
        registry.register(FileSystemTool(sandbox_dir=sandbox_dir))
        registry.register(CalculatorTool())
        return registry

    async def run(self, task: str, **kwargs) -> AgentState:
        state = self._build_initial_state(task)
        state.status = "running"
        logger.info("ManagerAgent starting task: %s", task[:80])

        # Retrieve memory context
        memory_context = await self.memory.get_context_for_task(task)

        # Create high-level plan
        plan = await self._planner.create_plan(task, context=memory_context)
        state.plan = plan
        state.add_step(Step(type=StepType.PLAN, content=json.dumps(plan.steps)))

        results: list[str] = []

        for step_description in plan.steps:
            delegation = await self._decide_delegation(task, step_description)

            if delegation:
                logger.info("Delegating to specialist '%s': %s", delegation.specialist_type, delegation.task[:60])
                state.add_step(Step(
                    type=StepType.DELEGATE,
                    content=f"→ {delegation.specialist_type}: {delegation.task}",
                ))
                specialist = SpecialistAgent(
                    specialist_type=delegation.specialist_type,
                    llm=self.llm,
                    tool_registry=self.registry,
                    memory_manager=self.memory,
                    config=self.config,
                )
                sub_state = await specialist.run(
                    task=delegation.task,
                    context="\n".join(results),
                )
                if sub_state.final_answer:
                    results.append(f"[{delegation.specialist_type}]: {sub_state.final_answer}")
                state.history.extend(sub_state.history)
            else:
                # Handle directly via ReAct loop on this step
                loop = ReActLoop(self.llm, self.registry, self.memory, self.config)
                sub_plan = Plan(goal=step_description, steps=[step_description])
                context_prefix = "\n".join(results)
                sub_task = f"{step_description}\n\nPrevious results:\n{context_prefix}" if context_prefix else step_description
                sub_state = await loop.run(sub_task, sub_plan, AgentState(task=sub_task))
                if sub_state.final_answer:
                    results.append(sub_state.final_answer)
                state.history.extend(sub_state.history)

        # Synthesize final answer
        state.final_answer = await self._synthesize(task, results)
        state.status = "done"
        logger.info("ManagerAgent complete.")

        await self._finalize(state)
        return state

    async def _decide_delegation(self, task: str, step: str) -> DelegationRequest | None:
        """Ask the LLM whether to delegate this step to a specialist."""
        prompt = DELEGATION_PROMPT.format(task=task, step=step)
        messages = [Message(role=Role.USER, content=prompt)]
        try:
            response = await self.llm.complete(messages, temperature=0.0, max_tokens=200)
            raw = response.content.strip()
            match = _DELEGATE_RE.search(raw)
            if match:
                data = json.loads(match.group())
                if data.get("delegate"):
                    return DelegationRequest(
                        specialist_type=data.get("specialist_type", "researcher"),
                        task=data.get("sub_task", step),
                        context="",
                    )
        except Exception as e:
            logger.debug("Delegation decision failed: %s — handling directly", e)
        return None

    async def _synthesize(self, task: str, results: list[str]) -> str:
        """Combine all sub-results into a coherent final answer."""
        if not results:
            return "No results were produced."
        if len(results) == 1:
            return results[0]

        combined = "\n\n".join(f"Part {i+1}:\n{r}" for i, r in enumerate(results))
        messages = [
            Message(role=Role.SYSTEM, content="You are a skilled writer. Synthesize partial results into one coherent, complete answer."),
            Message(role=Role.USER, content=f"Original task: {task}\n\nPartial results:\n{combined}\n\nWrite a unified final answer:"),
        ]
        try:
            response = await self.llm.complete(messages)
            return response.content
        except Exception:
            return combined
