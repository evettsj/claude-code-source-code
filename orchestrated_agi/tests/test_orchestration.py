"""Tests for the orchestration layer."""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


def _mock_llm(response_content: str):
    """Create a mock LLMProvider that returns the given content."""
    from orchestrated_agi.core.base import LLMProvider, LLMResponse

    class MockLLM(LLMProvider):
        async def complete(self, messages, **kwargs):
            return LLMResponse(content=response_content)

    return MockLLM()


class TestPlanner:
    @pytest.mark.asyncio
    async def test_creates_plan_from_json(self):
        from orchestrated_agi.orchestration.planner import Planner
        from orchestrated_agi.tools.registry import ToolRegistry

        llm = _mock_llm('{"steps": ["Search for info", "Summarize"], "estimated_tools": ["web_search"]}')
        registry = ToolRegistry()
        planner = Planner(llm, registry)

        plan = await planner.create_plan("Research AI trends")
        assert len(plan.steps) == 2
        assert "Search" in plan.steps[0]
        assert "web_search" in plan.estimated_tools

    @pytest.mark.asyncio
    async def test_fallback_on_bad_json(self):
        from orchestrated_agi.orchestration.planner import Planner
        from orchestrated_agi.tools.registry import ToolRegistry

        llm = _mock_llm("This is not JSON at all.")
        registry = ToolRegistry()
        planner = Planner(llm, registry)

        plan = await planner.create_plan("Some task")
        # Should fall back to single-step plan
        assert len(plan.steps) == 1
        assert plan.goal == "Some task"

    @pytest.mark.asyncio
    async def test_handles_json_in_code_fence(self):
        from orchestrated_agi.orchestration.planner import Planner
        from orchestrated_agi.tools.registry import ToolRegistry

        content = '```json\n{"steps": ["step 1"], "estimated_tools": []}\n```'
        llm = _mock_llm(content)
        registry = ToolRegistry()
        planner = Planner(llm, registry)

        plan = await planner.create_plan("task")
        assert len(plan.steps) == 1


class TestReActLoop:
    @pytest.mark.asyncio
    async def test_done_tag_terminates_loop(self, tmp_path):
        from orchestrated_agi.orchestration.react_loop import ReActLoop
        from orchestrated_agi.orchestration.models import AgentState, Plan
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.settings import MemoryConfig, OrchestratorConfig
        from orchestrated_agi.memory.memory_manager import MemoryManager

        llm = _mock_llm("<done>The answer is 42</done>")
        registry = ToolRegistry()

        config = OrchestratorConfig(max_react_steps=5, enable_self_improvement=False)
        mem_config = MemoryConfig(
            chroma_persist_dir=str(tmp_path / "chroma"),
            sqlite_path=str(tmp_path / "ep.db"),
        )
        memory = MemoryManager(mem_config, llm)

        loop = ReActLoop(llm, registry, memory, config)
        plan = Plan(goal="What is 6*7?", steps=["Calculate 6*7"])
        state = AgentState(task="What is 6*7?")

        result = await loop.run("What is 6*7?", plan, state)

        assert result.status == "done"
        assert "42" in result.final_answer

    @pytest.mark.asyncio
    async def test_tool_call_is_parsed_and_executed(self, tmp_path):
        from orchestrated_agi.core.base import LLMProvider, LLMResponse
        from orchestrated_agi.orchestration.react_loop import ReActLoop
        from orchestrated_agi.orchestration.models import AgentState, Plan
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.calculator import CalculatorTool
        from orchestrated_agi.settings import MemoryConfig, OrchestratorConfig
        from orchestrated_agi.memory.memory_manager import MemoryManager

        call_count = [0]

        class SequenceLLM(LLMProvider):
            async def complete(self, messages, **kwargs):
                call_count[0] += 1
                if call_count[0] == 1:
                    return LLMResponse(content='<action tool="calculator">{"expression": "6 * 7"}</action>')
                return LLMResponse(content="<done>The result is 42</done>")

        llm = SequenceLLM()
        registry = ToolRegistry()
        registry.register(CalculatorTool())

        config = OrchestratorConfig(max_react_steps=5, enable_self_improvement=False)
        mem_config = MemoryConfig(
            chroma_persist_dir=str(tmp_path / "chroma"),
            sqlite_path=str(tmp_path / "ep.db"),
        )
        memory = MemoryManager(mem_config, llm)

        loop = ReActLoop(llm, registry, memory, config)
        plan = Plan(goal="What is 6*7?", steps=["Calculate"])
        state = AgentState(task="What is 6*7?")

        result = await loop.run("What is 6*7?", plan, state)

        assert result.status == "done"
        tools_used = result.tools_used()
        assert "calculator" in tools_used


class TestAgentModels:
    def test_agent_state_tools_used(self):
        from orchestrated_agi.orchestration.models import AgentState, Step, StepType
        state = AgentState(task="test")
        state.add_step(Step(type=StepType.ACT, content="...", tool_name="web_search"))
        state.add_step(Step(type=StepType.ACT, content="...", tool_name="calculator"))
        assert "web_search" in state.tools_used()
        assert "calculator" in state.tools_used()
