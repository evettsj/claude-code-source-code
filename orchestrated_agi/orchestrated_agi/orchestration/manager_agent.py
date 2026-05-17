"""Manager Agent: orchestrates high-level task decomposition and specialist delegation.

Integrates three intelligence extensions:
- Tree-of-Thought planner (opt-in via config.use_tot_planner)
- Retrieval-Augmented Tool Generation (tool_creator always registered)
- Reflexion-style self-correction (opt-in via config.max_reflexion_attempts > 0)
"""

from __future__ import annotations

import json
import logging
import re

from ..core.base import LLMProvider, Message, Role
from ..hooks import HookRegistry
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


def _task_score(state: AgentState) -> float:
    """Heuristic score for a completed AgentState (used by reflexion loop)."""
    if state.status == "failed" or not state.final_answer:
        return 0.0
    if len(state.final_answer) > 50:
        return 1.0
    return 0.5


class ManagerAgent(BaseAgent):
    """Top-level agent that plans, delegates, and coordinates specialist agents."""

    def __init__(
        self,
        llm: LLMProvider,
        tool_registry: ToolRegistry | None = None,
        memory_manager: MemoryManager | None = None,
        config: OrchestratorConfig | None = None,
        sandbox_dir: str = "./workspace",
        hooks: HookRegistry | None = None,
        stream_callback=None,
    ):
        if config is None:
            config = OrchestratorConfig()

        if tool_registry is None:
            tool_registry = self._default_registry(sandbox_dir, hooks=hooks)
        elif hooks is not None and tool_registry._hooks is None:
            tool_registry._hooks = hooks

        if memory_manager is None:
            raise ValueError("MemoryManager must be provided to ManagerAgent.")

        super().__init__(llm, tool_registry, memory_manager, config, agent_id="manager")

        self._hooks = hooks
        self._stream_callback = stream_callback

        # Register tool_creator meta-tool (RATG) and reload any user-created tools
        self._register_ratg(tool_registry, memory_manager, sandbox_dir)

        # Select planner (standard or Tree-of-Thought)
        if config.use_tot_planner:
            from .tot_planner import TreeOfThoughtPlanner
            self._planner = TreeOfThoughtPlanner(llm, tool_registry, breadth=config.tot_breadth)
            logger.info("Using Tree-of-Thought planner (breadth=%d)", config.tot_breadth)
        else:
            self._planner = Planner(llm, tool_registry)

    # ── Tool registration helpers ─────────────────────────────────────────────

    @staticmethod
    def _default_registry(sandbox_dir: str = "./workspace", hooks: HookRegistry | None = None) -> ToolRegistry:
        registry = ToolRegistry(hooks=hooks)
        registry.register(WebSearchTool())
        registry.register(CodeInterpreterTool(sandbox_dir=sandbox_dir))
        registry.register(FileSystemTool(sandbox_dir=sandbox_dir))
        registry.register(CalculatorTool())
        return registry

    @staticmethod
    def _register_ratg(
        registry: ToolRegistry,
        memory_manager: MemoryManager,
        sandbox_dir: str,
    ) -> None:
        """Register tool_creator and reload any tools persisted from prior sessions."""
        from ..tools.tool_creator import ToolCreatorTool
        from ..tools.tool_loader import load_persisted_tools

        registry.register(ToolCreatorTool(registry=registry, memory_manager=memory_manager, sandbox_dir=sandbox_dir))
        n = load_persisted_tools(registry, memory_manager, sandbox_dir)
        if n:
            logger.info("RATG: reloaded %d persisted tool(s)", n)

    # ── Main entry point (with reflexion loop) ────────────────────────────────

    async def run(self, task: str, **kwargs) -> AgentState:
        """Run the task with optional Reflexion-style retry on low-scoring attempts."""
        max_attempts = self.config.max_reflexion_attempts + 1  # always at least 1
        threshold = self.config.reflexion_score_threshold
        best_state: AgentState | None = None
        best_score: float = -1.0
        reflexion_prefix = ""

        for attempt in range(max_attempts):
            if attempt > 0:
                logger.info(
                    "Reflexion retry %d/%d (prev score=%.2f, threshold=%.2f)",
                    attempt, max_attempts - 1, best_score, threshold,
                )

            state = await self._run_once(task, system_prefix=reflexion_prefix)
            score = _task_score(state)

            if score > best_score:
                best_score = score
                best_state = state

            if score >= threshold or attempt == max_attempts - 1:
                break

            # Build reflexion context for next attempt using Critic
            critique = await self._quick_critique(state)
            reflexion_prefix = self._build_reflexion_prefix(attempt, critique)

        await self._finalize(best_state)
        return best_state

    # ── Single-attempt execution ──────────────────────────────────────────────

    async def _run_once(self, task: str, system_prefix: str = "") -> AgentState:
        """Execute the full plan → delegate → synthesize pipeline once."""
        state = self._build_initial_state(task)
        state.status = "running"
        logger.info("ManagerAgent attempt: %s", task[:80])

        # Retrieve memory context
        context_for_plan = await self.memory.get_context_for_task(task)
        if system_prefix:
            context_for_plan = f"{system_prefix}\n\n{context_for_plan}" if context_for_plan else system_prefix

        # Create high-level plan
        plan = await self._planner.create_plan(task, context=context_for_plan)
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
                if self._hooks:
                    from ..hooks import HookContext, HookEvent
                    await self._hooks.trigger(HookEvent.AGENT_SPAWN, HookContext(
                        event=HookEvent.AGENT_SPAWN, task=delegation.task,
                        metadata={"specialist_type": delegation.specialist_type},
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
                loop = ReActLoop(
                    self.llm, self.registry, self.memory, self.config,
                    hooks=self._hooks,
                    stream_callback=self._stream_callback,
                )
                sub_plan = Plan(goal=step_description, steps=[step_description])
                context_prefix = "\n".join(results)
                sub_task = f"{step_description}\n\nPrevious results:\n{context_prefix}" if context_prefix else step_description
                sub_state = await loop.run(
                    sub_task, sub_plan, AgentState(task=sub_task),
                    system_prefix=system_prefix,
                )
                if sub_state.final_answer:
                    results.append(sub_state.final_answer)
                state.history.extend(sub_state.history)

        state.final_answer = await self._synthesize(task, results)
        state.status = "done"
        logger.info("ManagerAgent run complete.")
        return state

    # ── Reflexion helpers ─────────────────────────────────────────────────────

    async def _quick_critique(self, state: AgentState):
        """Produce a Critique from the current AgentState (no DB writes)."""
        from ..self_improvement.critic import Critic
        from ..self_improvement.models import Trajectory

        trajectory = Trajectory(
            task=state.task,
            steps=[s.model_dump(mode="json") for s in state.history],
            outcome=state.status,
            score=_task_score(state),
        )
        return await Critic(self.llm).critique(trajectory)

    @staticmethod
    def _build_reflexion_prefix(attempt: int, critique) -> str:
        weaknesses = "; ".join(critique.weaknesses) if critique.weaknesses else "unclear"
        suggestions = "; ".join(critique.suggestions) if critique.suggestions else "try a different approach"
        return (
            f"[Reflexion — attempt {attempt + 1}] "
            f"Your previous attempt scored {critique.score:.2f}/1.0. "
            f"Issues identified: {weaknesses}. "
            f"Apply these improvements: {suggestions}."
        )

    # ── Delegation & synthesis ────────────────────────────────────────────────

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
