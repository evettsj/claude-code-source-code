"""Tests for Phase 3 Tier 1 features: Hooks, CostTracker, Approval."""

from __future__ import annotations

import pytest


# ── Hooks System ──────────────────────────────────────────────────────────────

class TestHookRegistry:
    def test_register_and_trigger_sync_hook(self):
        import asyncio
        from orchestrated_agi.hooks import HookContext, HookEvent, HookRegistry

        called = []

        def my_hook(ctx: HookContext):
            called.append(ctx.event)

        registry = HookRegistry()
        registry.register(HookEvent.PRE_TOOL, my_hook)

        ctx = HookContext(event=HookEvent.PRE_TOOL, tool_name="calc")
        asyncio.run(registry.trigger(HookEvent.PRE_TOOL, ctx))
        assert HookEvent.PRE_TOOL in called

    @pytest.mark.asyncio
    async def test_register_and_trigger_async_hook(self):
        from orchestrated_agi.hooks import HookContext, HookEvent, HookRegistry

        results = []

        async def async_hook(ctx: HookContext):
            results.append(ctx.tool_name)

        registry = HookRegistry()
        registry.register(HookEvent.POST_TOOL, async_hook)
        await registry.trigger(HookEvent.POST_TOOL, HookContext(event=HookEvent.POST_TOOL, tool_name="search"))
        assert results == ["search"]

    @pytest.mark.asyncio
    async def test_hook_exception_does_not_crash_other_hooks(self):
        from orchestrated_agi.hooks import HookContext, HookEvent, HookRegistry

        results = []

        def bad_hook(ctx):
            raise ValueError("intentional error")

        def good_hook(ctx):
            results.append("good")

        registry = HookRegistry()
        registry.register(HookEvent.PRE_TOOL, bad_hook)
        registry.register(HookEvent.PRE_TOOL, good_hook)
        await registry.trigger(HookEvent.PRE_TOOL, HookContext(event=HookEvent.PRE_TOOL))
        assert "good" in results

    @pytest.mark.asyncio
    async def test_budget_exceeded_error_propagates(self):
        from orchestrated_agi.hooks import (
            BudgetExceededError, CostGuardHook, HookContext, HookEvent, HookRegistry,
        )
        from orchestrated_agi.cost_tracker import CostTracker

        tracker = CostTracker(default_model="claude-sonnet-4-6")
        tracker.record("claude-sonnet-4-6", 100_000, 10_000)  # ~$0.45

        guard = CostGuardHook(budget_usd=0.10, cost_tracker=tracker)
        registry = HookRegistry()
        registry.register(HookEvent.PRE_TOOL, guard)

        with pytest.raises(BudgetExceededError):
            await registry.trigger(HookEvent.PRE_TOOL, HookContext(event=HookEvent.PRE_TOOL))

    @pytest.mark.asyncio
    async def test_approval_hook_denies_in_non_interactive(self):
        from orchestrated_agi.hooks import (
            ApprovalDeniedError, ApprovalHook, HookContext, HookEvent, HookRegistry,
        )

        hook = ApprovalHook(require_approval_for=["file_system"], non_interactive=True)
        registry = HookRegistry()
        registry.register(HookEvent.PRE_TOOL, hook)

        with pytest.raises(ApprovalDeniedError):
            await registry.trigger(HookEvent.PRE_TOOL, HookContext(
                event=HookEvent.PRE_TOOL, tool_name="file_system", params={"action": "write"},
            ))

    @pytest.mark.asyncio
    async def test_approval_hook_passes_for_unlisted_tool(self):
        from orchestrated_agi.hooks import (
            ApprovalHook, HookContext, HookEvent, HookRegistry,
        )

        hook = ApprovalHook(require_approval_for=["file_system"], non_interactive=True)
        registry = HookRegistry()
        registry.register(HookEvent.PRE_TOOL, hook)

        # Should not raise — calculator is not in the approval list
        await registry.trigger(HookEvent.PRE_TOOL, HookContext(
            event=HookEvent.PRE_TOOL, tool_name="calculator",
        ))


class TestLoggingHook:
    def test_writes_jsonl_record(self, tmp_path):
        import asyncio
        import json
        from orchestrated_agi.hooks import HookContext, HookEvent, HookRegistry, LoggingHook

        log_path = str(tmp_path / "test_hooks.jsonl")
        hook = LoggingHook(log_path=log_path)
        registry = HookRegistry()
        registry.register(HookEvent.POST_TOOL, hook)

        ctx = HookContext(event=HookEvent.POST_TOOL, tool_name="calculator", step_num=2)
        asyncio.run(registry.trigger(HookEvent.POST_TOOL, ctx))

        with open(log_path) as f:
            lines = f.read().strip().split("\n")
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["event"] == "post_tool"
        assert record["tool_name"] == "calculator"
        assert record["step_num"] == 2


# ── CostTracker ───────────────────────────────────────────────────────────────

class TestCostTracker:
    def test_records_cost_for_known_model(self):
        from orchestrated_agi.cost_tracker import CostTracker
        tracker = CostTracker()
        cost = tracker.record("gpt-4o-mini", 1_000_000, 0)
        assert abs(cost - 0.15) < 0.001

    def test_total_usd_accumulates(self):
        from orchestrated_agi.cost_tracker import CostTracker
        tracker = CostTracker()
        tracker.record("gpt-4o-mini", 1_000_000, 0)
        tracker.record("gpt-4o-mini", 0, 1_000_000)
        assert abs(tracker.total_usd() - 0.75) < 0.001

    def test_total_tokens(self):
        from orchestrated_agi.cost_tracker import CostTracker
        tracker = CostTracker()
        tracker.record("gpt-4o-mini", 500, 200)
        tracker.record("gpt-4o-mini", 300, 100)
        t = tracker.total_tokens()
        assert t["input"] == 800
        assert t["output"] == 300

    def test_unknown_model_zero_cost(self):
        from orchestrated_agi.cost_tracker import CostTracker
        tracker = CostTracker()
        cost = tracker.record("completely-unknown-model-xyz", 999_999, 999_999)
        assert cost == 0.0

    def test_summary_line(self):
        from orchestrated_agi.cost_tracker import CostTracker
        tracker = CostTracker()
        tracker.record("gpt-4o-mini", 100, 50)
        line = tracker.summary_line()
        assert "Cost:" in line
        assert "$" in line

    def test_per_model_summary(self):
        from orchestrated_agi.cost_tracker import CostTracker
        tracker = CostTracker()
        tracker.record("gpt-4o-mini", 1000, 500)
        tracker.record("gpt-4o", 2000, 1000)
        tracker.record("gpt-4o-mini", 500, 200)
        summary = tracker.per_model_summary()
        models = {s["model"]: s for s in summary}
        assert models["gpt-4o-mini"]["calls"] == 2
        assert models["gpt-4o"]["calls"] == 1

    def test_reset_clears_records(self):
        from orchestrated_agi.cost_tracker import CostTracker
        tracker = CostTracker()
        tracker.record("gpt-4o-mini", 1_000_000, 0)
        assert tracker.total_usd() > 0
        tracker.reset()
        assert tracker.total_usd() == 0.0


# ── RiskClassifier ────────────────────────────────────────────────────────────

class TestRiskClassifier:
    def test_low_risk_web_search(self):
        from orchestrated_agi.approval import RiskClassifier, RiskLevel
        assert RiskClassifier.classify("web_search", {"query": "hello"}) == RiskLevel.LOW

    def test_high_risk_code_interpreter(self):
        from orchestrated_agi.approval import RiskClassifier, RiskLevel
        assert RiskClassifier.classify("code_interpreter", {"code": "print('hi')"}) == RiskLevel.HIGH

    def test_critical_rm_rf_in_params(self):
        from orchestrated_agi.approval import RiskClassifier, RiskLevel
        assert RiskClassifier.classify("file_system", {"command": "rm -rf /"}) == RiskLevel.CRITICAL

    def test_medium_risk_file_read(self):
        from orchestrated_agi.approval import RiskClassifier, RiskLevel
        assert RiskClassifier.classify("file_system", {"action": "read", "path": "file.txt"}) == RiskLevel.MEDIUM

    def test_high_risk_file_write(self):
        from orchestrated_agi.approval import RiskClassifier, RiskLevel
        assert RiskClassifier.classify("file_system", {"action": "write", "path": "x.txt", "content": "y"}) == RiskLevel.HIGH


# ── ToolRegistry with Hooks ───────────────────────────────────────────────────

class TestToolRegistryHookIntegration:
    @pytest.mark.asyncio
    async def test_pre_post_tool_hooks_fire(self):
        from orchestrated_agi.hooks import HookContext, HookEvent, HookRegistry
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.calculator import CalculatorTool

        events_seen = []

        def hook(ctx: HookContext):
            events_seen.append(ctx.event)

        hooks = HookRegistry()
        hooks.register(HookEvent.PRE_TOOL, hook)
        hooks.register(HookEvent.POST_TOOL, hook)

        registry = ToolRegistry(hooks=hooks)
        registry.register(CalculatorTool())

        await registry.execute("calculator", {"expression": "1+1"})
        assert HookEvent.PRE_TOOL in events_seen
        assert HookEvent.POST_TOOL in events_seen

    @pytest.mark.asyncio
    async def test_approval_denied_returns_error_result(self):
        from orchestrated_agi.hooks import (
            ApprovalDeniedError, ApprovalHook, HookEvent, HookRegistry,
        )
        from orchestrated_agi.tools.registry import ToolRegistry
        from orchestrated_agi.tools.calculator import CalculatorTool

        hook = ApprovalHook(require_approval_for=["calculator"], non_interactive=True)
        hooks = HookRegistry()
        hooks.register(HookEvent.PRE_TOOL, hook)

        registry = ToolRegistry(hooks=hooks)
        registry.register(CalculatorTool())

        with pytest.raises(ApprovalDeniedError):
            await registry.execute("calculator", {"expression": "1+1"})
