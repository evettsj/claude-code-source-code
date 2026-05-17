"""Multi-step task planner: converts a goal into a structured Plan via LLM."""

from __future__ import annotations

import json
import logging
import re

from ..core.base import LLMProvider, Message, Role
from ..tools.registry import ToolRegistry
from .models import Plan

logger = logging.getLogger(__name__)

PLANNING_PROMPT = """\
You are a strategic planner for an AI agent. Your job is to break down a task into clear, sequential steps.

Available tools:
{tool_descriptions}

{memory_context}

Task: {task}

Produce a step-by-step plan. Each step should be a concrete action. Be specific about which tools to use.

Respond with ONLY valid JSON in this exact format:
{{
  "steps": ["step 1 description", "step 2 description", ...],
  "estimated_tools": ["tool_name1", "tool_name2"]
}}

Do not include any text outside the JSON object."""

REVISION_PROMPT = """\
A previous plan failed. Revise it.

Original task: {task}
Failed plan steps: {failed_steps}
Failure reason: {failure_reason}

Available tools:
{tool_descriptions}

Produce a revised plan as JSON:
{{
  "steps": ["revised step 1", ...],
  "estimated_tools": ["tool_name1", ...]
}}"""


def _extract_json(text: str) -> dict:
    """Extract JSON from LLM response, handling markdown code fences."""
    # Strip markdown fences
    text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`").strip()
    # Find the first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return json.loads(match.group())
    return json.loads(text)


class Planner:
    def __init__(self, llm: LLMProvider, tool_registry: ToolRegistry):
        self._llm = llm
        self._registry = tool_registry

    async def create_plan(self, task: str, context: str = "") -> Plan:
        prompt = PLANNING_PROMPT.format(
            tool_descriptions=self._registry.as_llm_tools_schema(),
            memory_context=f"Relevant context:\n{context}" if context else "",
            task=task,
        )
        messages = [Message(role=Role.USER, content=prompt)]
        try:
            response = await self._llm.complete(messages, temperature=0.1)
            data = _extract_json(response.content)
            steps = data.get("steps", [task])
            tools = data.get("estimated_tools", [])
            logger.info("Plan created: %d steps, tools=%s", len(steps), tools)
            return Plan(goal=task, steps=steps, estimated_tools=tools)
        except Exception as e:
            logger.warning("Planning failed (%s), falling back to single-step plan", e)
            return Plan(goal=task, steps=[task], estimated_tools=[])

    async def revise_plan(self, plan: Plan, failure_reason: str) -> Plan:
        prompt = REVISION_PROMPT.format(
            task=plan.goal,
            failed_steps=json.dumps(plan.steps),
            failure_reason=failure_reason,
            tool_descriptions=self._registry.as_llm_tools_schema(),
        )
        messages = [Message(role=Role.USER, content=prompt)]
        try:
            response = await self._llm.complete(messages, temperature=0.1)
            data = _extract_json(response.content)
            return Plan(
                goal=plan.goal,
                steps=data.get("steps", plan.steps),
                estimated_tools=data.get("estimated_tools", plan.estimated_tools),
            )
        except Exception as e:
            logger.warning("Plan revision failed: %s", e)
            return plan
