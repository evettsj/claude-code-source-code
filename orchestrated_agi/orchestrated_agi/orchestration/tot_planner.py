"""Tree-of-Thought Planner: generates N candidate plans in parallel, scores with LLM-as-judge.

Drop-in replacement for Planner with the same public interface.
Enable via config: orchestrator.use_tot_planner: true
"""

from __future__ import annotations

import asyncio
import json
import logging

from ..core.base import LLMProvider, Message, Role
from ..tools.registry import ToolRegistry
from .models import Plan
from .planner import PLANNING_PROMPT, _extract_json

logger = logging.getLogger(__name__)

TOT_JUDGE_PROMPT = """\
You are evaluating alternative plans for an AI agent task. Select the best one.

Task: {task}

Available tools:
{tool_descriptions}

Plans to evaluate:
{plans_formatted}

Criteria: Choose the plan that is most concrete, uses the right tools, and is most likely to succeed.

Respond with ONLY valid JSON (no other text):
{{"best_index": 0, "scores": [0.8, 0.6, 0.7], "reasoning": "brief reason for your choice"}}"""


class TreeOfThoughtPlanner:
    """Generates multiple candidate plans and uses an LLM judge to select the best."""

    def __init__(self, llm: LLMProvider, tool_registry: ToolRegistry, breadth: int = 3):
        self._llm = llm
        self._registry = tool_registry
        self.breadth = max(2, breadth)  # minimum 2 to make judging meaningful

    async def _generate_one_plan(self, task: str, context: str) -> Plan:
        """Generate a single candidate plan (high temperature for diversity)."""
        prompt = PLANNING_PROMPT.format(
            tool_descriptions=self._registry.as_llm_tools_schema(),
            memory_context=f"Relevant context:\n{context}" if context else "",
            task=task,
        )
        try:
            response = await self._llm.complete(
                [Message(role=Role.USER, content=prompt)],
                temperature=0.5,  # higher than default for plan diversity
            )
            data = _extract_json(response.content)
            return Plan(
                goal=task,
                steps=data.get("steps", [task]),
                estimated_tools=data.get("estimated_tools", []),
            )
        except Exception as e:
            logger.debug("Candidate plan generation failed: %s", e)
            return Plan(goal=task, steps=[task], estimated_tools=[])

    async def _judge(self, task: str, candidates: list[Plan]) -> int:
        """Ask the LLM to select the best plan. Returns the index of the winner."""
        plans_formatted = "\n\n".join(
            f"Plan {i} (estimated tools: {p.estimated_tools}):\n"
            + "\n".join(f"  {j+1}. {s}" for j, s in enumerate(p.steps))
            for i, p in enumerate(candidates)
        )
        prompt = TOT_JUDGE_PROMPT.format(
            task=task,
            tool_descriptions=self._registry.as_llm_tools_schema(),
            plans_formatted=plans_formatted,
        )
        try:
            response = await self._llm.complete(
                [Message(role=Role.USER, content=prompt)],
                temperature=0.0,  # deterministic judging
                max_tokens=300,
            )
            data = _extract_json(response.content)
            best_idx = int(data.get("best_index", 0))
            scores = data.get("scores", [])
            reasoning = data.get("reasoning", "")
            logger.info(
                "ToT judge: best_index=%d scores=%s reasoning=%s",
                best_idx, scores, reasoning[:80]
            )
            if 0 <= best_idx < len(candidates):
                return best_idx
        except Exception as e:
            logger.warning("ToT judging failed (%s), falling back to first candidate", e)
        return 0

    async def create_plan(self, task: str, context: str = "") -> Plan:
        """Generate `breadth` candidate plans in parallel, return the judge's choice."""
        logger.info("ToT planner: generating %d candidate plans for task: %s", self.breadth, task[:60])

        candidates = await asyncio.gather(
            *[self._generate_one_plan(task, context) for _ in range(self.breadth)],
            return_exceptions=True,
        )

        # Filter out exceptions
        valid: list[Plan] = [c for c in candidates if isinstance(c, Plan)]

        if not valid:
            logger.warning("All ToT candidates failed; using fallback single-step plan")
            return Plan(goal=task, steps=[task], estimated_tools=[])

        if len(valid) == 1:
            return valid[0]

        best_idx = await self._judge(task, valid)
        chosen = valid[best_idx]
        logger.info("ToT selected plan %d/%d: %d steps, tools=%s", best_idx, len(valid), len(chosen.steps), chosen.estimated_tools)
        return chosen

    async def revise_plan(self, plan: Plan, failure_reason: str) -> Plan:
        """Revise by generating fresh candidates ignoring the failed plan."""
        return await self.create_plan(
            f"{plan.goal}\n\n[Previous attempt failed: {failure_reason}]"
        )
