"""Post-task LLM-based critic that generates structured performance critiques."""

from __future__ import annotations

import json
import logging
import re

from ..core.base import LLMProvider, Message, Role
from .models import Critique, Trajectory

logger = logging.getLogger(__name__)

CRITIQUE_PROMPT = """\
You are an AI performance analyst reviewing an agent's task execution.

Task: {task}
Outcome: {outcome} (score: {score:.2f})
Steps taken ({num_steps} total):
{steps_summary}

Analyze this trajectory objectively. Identify:
1. What the agent did well
2. What could be improved
3. Concrete suggestions for future similar tasks
4. Overall performance score (0.0 = complete failure, 1.0 = perfect)

Respond with ONLY valid JSON:
{{
  "strengths": ["strength 1", "strength 2"],
  "weaknesses": ["weakness 1", "weakness 2"],
  "suggestions": ["suggestion 1", "suggestion 2"],
  "score": 0.75
}}"""


def _format_steps(steps: list[dict], max_steps: int = 10) -> str:
    lines = []
    for i, step in enumerate(steps[:max_steps]):
        step_type = step.get("type", "?")
        content = step.get("content", "")[:150]
        lines.append(f"  [{i+1}] {step_type}: {content}")
    if len(steps) > max_steps:
        lines.append(f"  ... ({len(steps) - max_steps} more steps)")
    return "\n".join(lines)


class Critic:
    def __init__(self, llm: LLMProvider):
        self._llm = llm

    async def critique(self, trajectory: Trajectory) -> Critique:
        steps_summary = _format_steps(trajectory.steps)
        prompt = CRITIQUE_PROMPT.format(
            task=trajectory.task,
            outcome=trajectory.outcome,
            score=trajectory.score,
            num_steps=len(trajectory.steps),
            steps_summary=steps_summary,
        )
        messages = [Message(role=Role.USER, content=prompt)]

        try:
            response = await self._llm.complete(messages, temperature=0.2, max_tokens=600)
            text = response.content.strip()
            # Strip markdown fences
            text = re.sub(r"```(?:json)?\s*", "", text).rstrip("`").strip()
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                data = json.loads(match.group())
            else:
                data = json.loads(text)

            return Critique(
                trajectory_id=trajectory.id,
                strengths=data.get("strengths", []),
                weaknesses=data.get("weaknesses", []),
                suggestions=data.get("suggestions", []),
                score=float(data.get("score", trajectory.score)),
            )
        except Exception as e:
            logger.warning("Critique generation failed: %s", e)
            return Critique(
                trajectory_id=trajectory.id,
                score=trajectory.score,
                weaknesses=["Critique could not be generated"],
            )
