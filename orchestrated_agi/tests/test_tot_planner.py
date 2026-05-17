"""Tests for the Tree-of-Thought planner."""

from __future__ import annotations

import pytest


def _llm_sequence(*responses: str):
    """LLM that returns responses in sequence (wraps around)."""
    from orchestrated_agi.core.base import LLMProvider, LLMResponse

    class SeqLLM(LLMProvider):
        _idx = 0
        _responses = list(responses)

        async def complete(self, messages, **kwargs):
            r = self._responses[self._idx % len(self._responses)]
            self._idx += 1
            return LLMResponse(content=r)

    return SeqLLM()


class TestTreeOfThoughtPlanner:
    @pytest.mark.asyncio
    async def test_generates_multiple_plans_and_selects_best(self):
        from orchestrated_agi.orchestration.tot_planner import TreeOfThoughtPlanner
        from orchestrated_agi.tools.registry import ToolRegistry

        plan_json = '{"steps": ["step A", "step B"], "estimated_tools": ["calculator"]}'
        judge_json = '{"best_index": 0, "scores": [0.9, 0.7, 0.8], "reasoning": "most concrete"}'

        # 3 plan generations + 1 judge call
        llm = _llm_sequence(plan_json, plan_json, plan_json, judge_json)
        registry = ToolRegistry()
        planner = TreeOfThoughtPlanner(llm, registry, breadth=3)

        plan = await planner.create_plan("Do something complex")
        assert len(plan.steps) == 2
        assert "step A" in plan.steps

    @pytest.mark.asyncio
    async def test_falls_back_gracefully_on_judge_failure(self):
        from orchestrated_agi.orchestration.tot_planner import TreeOfThoughtPlanner
        from orchestrated_agi.tools.registry import ToolRegistry

        plan_json = '{"steps": ["only step"], "estimated_tools": []}'

        # Good plans but bad judge response
        llm = _llm_sequence(plan_json, plan_json, "not json at all")
        registry = ToolRegistry()
        planner = TreeOfThoughtPlanner(llm, registry, breadth=2)

        plan = await planner.create_plan("Simple task")
        # Should return the first plan on judge failure
        assert plan.steps == ["only step"]

    @pytest.mark.asyncio
    async def test_revise_plan_generates_fresh_candidates(self):
        from orchestrated_agi.orchestration.tot_planner import TreeOfThoughtPlanner
        from orchestrated_agi.orchestration.models import Plan
        from orchestrated_agi.tools.registry import ToolRegistry

        plan_json = '{"steps": ["revised step"], "estimated_tools": []}'
        judge_json = '{"best_index": 0, "scores": [0.8, 0.6], "reasoning": "better"}'
        llm = _llm_sequence(plan_json, plan_json, judge_json)
        registry = ToolRegistry()
        planner = TreeOfThoughtPlanner(llm, registry, breadth=2)

        old_plan = Plan(goal="old task", steps=["old step"])
        new_plan = await planner.revise_plan(old_plan, "old approach failed")
        assert "revised step" in new_plan.steps


class TestReflexionSettings:
    def test_new_config_fields_have_defaults(self):
        from orchestrated_agi.settings import OrchestratorConfig

        config = OrchestratorConfig()
        assert config.use_tot_planner is False
        assert config.tot_breadth == 3
        assert config.max_reflexion_attempts == 0
        assert config.reflexion_score_threshold == 0.4

    def test_config_loads_from_dict(self):
        from orchestrated_agi.settings import OrchestratorConfig

        config = OrchestratorConfig.model_validate({
            "use_tot_planner": True,
            "tot_breadth": 5,
            "max_reflexion_attempts": 2,
            "reflexion_score_threshold": 0.6,
        })
        assert config.use_tot_planner is True
        assert config.tot_breadth == 5
        assert config.max_reflexion_attempts == 2
