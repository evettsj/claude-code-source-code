"""Distills successful patterns into improved prompts for future tasks."""

from __future__ import annotations

import logging

from ..core.base import LLMProvider, Message, Role
from ..memory.memory_manager import MemoryManager
from ..memory.models import Fact
from .models import Critique, PromptCandidate, Trajectory
from .trajectory_store import TrajectoryStore

logger = logging.getLogger(__name__)

IMPROVEMENT_PROMPT = """\
An AI agent failed at the following task. Generate an improved strategy prompt.

Task: {task}
Outcome: {outcome}
Weaknesses identified: {weaknesses}
Suggestions: {suggestions}

Write a concise strategy prompt (2-4 sentences) that, if prepended to the system prompt,
would help the agent avoid these mistakes on similar future tasks.
Respond with ONLY the strategy text, no preamble."""

DISTILL_PROMPT = """\
Below are {n} recent agent task trajectories. Identify 3-5 recurring patterns that lead to success.

Trajectories:
{summaries}

Respond with a JSON list of pattern descriptions:
["pattern 1", "pattern 2", ...]"""


class PromptOptimizer:
    def __init__(
        self,
        llm: LLMProvider,
        trajectory_store: TrajectoryStore,
        memory_manager: MemoryManager,
    ):
        self._llm = llm
        self._store = trajectory_store
        self._memory = memory_manager

    async def optimize_after_task(self, trajectory: Trajectory, critique: Critique) -> None:
        """Analyze trajectory and store lessons learned."""
        trajectory.score = critique.score
        self._store.store_trajectory(trajectory)

        if critique.score >= 0.7 and critique.strengths:
            # Distill successful strategy into episodic memory
            pattern = " ".join(critique.strengths[:2])
            fact = Fact(
                subject=self._task_category(trajectory.task),
                predicate="successful_strategy_for",
                object_=pattern,
                confidence=critique.score,
                source="self_improvement",
            )
            await self._memory.store_fact(fact)
            logger.info("Stored successful strategy fact for: %s", trajectory.task[:60])

        elif critique.score < 0.4 and critique.weaknesses:
            # Generate improved prompt candidate
            improved = await self._generate_improved_prompt(trajectory, critique)
            if improved:
                candidate = PromptCandidate(
                    context=self._task_category(trajectory.task),
                    prompt_text=improved,
                    source_trajectory_ids=[trajectory.id],
                )
                self._store.store_prompt_candidate(candidate)
                logger.info("Stored improved prompt candidate for context: %s", candidate.context)

    async def get_improved_prompt(self, task_description: str) -> str | None:
        """Return best-performing prompt candidate for this task type, if available."""
        context = self._task_category(task_description)
        candidates = self._store.get_prompt_candidates(context)
        for c in candidates:
            if c.win_rate > 0.5 or c.uses == 0:  # give untried candidates one shot
                return c.prompt_text
        return None

    async def distill_patterns(self, limit: int = 50) -> list[str]:
        """Analyse recent trajectories and extract recurring success patterns."""
        trajectories = self._store.get_recent_trajectories(limit=limit)
        if len(trajectories) < 3:
            logger.info("Not enough trajectories for distillation (%d)", len(trajectories))
            return []

        summaries = "\n".join(
            f"- Task: {t.task[:80]} | Outcome: {t.outcome} | Score: {t.score:.2f}"
            for t in trajectories
        )
        prompt = DISTILL_PROMPT.format(n=len(trajectories), summaries=summaries)
        messages = [Message(role=Role.USER, content=prompt)]

        try:
            import json, re
            response = await self._llm.complete(messages, temperature=0.2)
            text = re.sub(r"```(?:json)?\s*", "", response.content).rstrip("`").strip()
            patterns = json.loads(text)
            for p in patterns:
                await self._memory.remember(str(p), tags=["distilled_pattern"])
            logger.info("Distilled %d patterns from %d trajectories", len(patterns), len(trajectories))
            return patterns
        except Exception as e:
            logger.warning("Distillation failed: %s", e)
            return []

    async def _generate_improved_prompt(self, trajectory: Trajectory, critique: Critique) -> str | None:
        prompt = IMPROVEMENT_PROMPT.format(
            task=trajectory.task,
            outcome=trajectory.outcome,
            weaknesses="; ".join(critique.weaknesses),
            suggestions="; ".join(critique.suggestions),
        )
        try:
            response = await self._llm.complete(
                [Message(role=Role.USER, content=prompt)],
                temperature=0.3,
                max_tokens=300,
            )
            return response.content.strip()
        except Exception as e:
            logger.warning("Prompt improvement generation failed: %s", e)
            return None

    @staticmethod
    def _task_category(task: str) -> str:
        """Heuristically categorize a task for pattern matching."""
        task_lower = task.lower()
        if any(w in task_lower for w in ["search", "find", "research", "look up"]):
            return "research"
        if any(w in task_lower for w in ["code", "write", "function", "program", "script"]):
            return "coding"
        if any(w in task_lower for w in ["calculate", "compute", "math", "number"]):
            return "math"
        if any(w in task_lower for w in ["file", "save", "read", "write to"]):
            return "filesystem"
        return "general"
