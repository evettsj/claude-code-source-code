"""Hooks system — deterministic callbacks on agent lifecycle events.

Inspired by Claude Code hooks: callables that execute independently of model
decisions on fixed lifecycle events (pre-tool, post-tool, task start/end, etc.).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine, Union

logger = logging.getLogger(__name__)


class HookEvent(str, Enum):
    PRE_TOOL = "pre_tool"
    POST_TOOL = "post_tool"
    TASK_START = "task_start"
    TASK_END = "task_end"
    STEP_THINK = "step_think"
    AGENT_SPAWN = "agent_spawn"


@dataclass
class HookContext:
    event: HookEvent
    agent_id: str = ""
    task: str = ""
    step_num: int = 0
    tool_name: str = ""
    params: dict = field(default_factory=dict)
    result: Any = None
    metadata: dict = field(default_factory=dict)


HookFn = Union[Callable[[HookContext], None], Callable[[HookContext], Coroutine]]


class BudgetExceededError(RuntimeError):
    """Raised by CostGuardHook when cumulative spend exceeds the configured limit."""


class ApprovalDeniedError(RuntimeError):
    """Raised by ApprovalHook when the user rejects a tool call."""


class HookRegistry:
    """Central registry for lifecycle hooks."""

    def __init__(self):
        self._hooks: dict[HookEvent, list[HookFn]] = {e: [] for e in HookEvent}

    def register(self, event: HookEvent, fn: HookFn) -> None:
        self._hooks[event].append(fn)
        logger.debug("Hook registered for %s: %s", event.value, getattr(fn, "__name__", repr(fn)))

    async def trigger(self, event: HookEvent, context: HookContext) -> None:
        for fn in self._hooks.get(event, []):
            try:
                if inspect.iscoroutinefunction(fn):
                    await fn(context)
                else:
                    await asyncio.to_thread(fn, context)
            except (BudgetExceededError, ApprovalDeniedError):
                raise
            except Exception as e:
                logger.warning("Hook %s raised %s: %s", getattr(fn, "__name__", repr(fn)), type(e).__name__, e)


# ── Built-in hooks ────────────────────────────────────────────────────────────

class LoggingHook:
    """Writes structured JSONL event records to a log file."""

    def __init__(self, log_path: str = "logs/hooks.jsonl"):
        self._path = log_path
        dir_part = os.path.dirname(log_path)
        if dir_part:
            os.makedirs(dir_part, exist_ok=True)

    def __call__(self, ctx: HookContext) -> None:
        record = {
            "ts": time.time(),
            "event": ctx.event.value,
            "agent_id": ctx.agent_id,
            "task": ctx.task[:120] if ctx.task else "",
            "step_num": ctx.step_num,
            "tool_name": ctx.tool_name,
            "success": ctx.result.success if hasattr(ctx.result, "success") else None,
        }
        try:
            with open(self._path, "a") as f:
                f.write(json.dumps(record) + "\n")
        except OSError as e:
            logger.warning("LoggingHook: could not write to %s: %s", self._path, e)


class CostGuardHook:
    """Raises BudgetExceededError when cumulative cost exceeds the configured limit."""

    def __init__(self, budget_usd: float, cost_tracker=None):
        self._budget = budget_usd
        self._tracker = cost_tracker

    def __call__(self, ctx: HookContext) -> None:
        if self._tracker is None:
            return
        current = self._tracker.total_usd()
        if current >= self._budget:
            raise BudgetExceededError(
                f"Budget of ${self._budget:.4f} exceeded (current: ${current:.4f}). "
                "Stopping. Increase --budget to continue."
            )


class ApprovalHook:
    """Pauses before specified tools and asks the CLI user for approval."""

    def __init__(self, require_approval_for: list[str], non_interactive: bool = False):
        self._tools = set(require_approval_for)
        self._non_interactive = non_interactive

    def __call__(self, ctx: HookContext) -> None:
        if ctx.event != HookEvent.PRE_TOOL or ctx.tool_name not in self._tools:
            return
        params_preview = json.dumps(ctx.params, indent=2)[:500]
        if self._non_interactive:
            raise ApprovalDeniedError(f"Non-interactive mode: auto-denied tool '{ctx.tool_name}'")
        prompt = (
            f"\n⚠  Tool call requires approval:\n"
            f"  Tool  : {ctx.tool_name}\n"
            f"  Params: {params_preview}\n"
            f"Allow? [y/N]: "
        )
        try:
            answer = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            raise ApprovalDeniedError(f"User interrupted: tool '{ctx.tool_name}' denied")
        if answer not in ("y", "yes"):
            raise ApprovalDeniedError(f"User denied tool call: {ctx.tool_name}")


# ── Global singleton (used by default when no explicit registry is passed) ────

_global_registry: HookRegistry | None = None


def get_global_hooks() -> HookRegistry:
    global _global_registry
    if _global_registry is None:
        _global_registry = HookRegistry()
    return _global_registry


def reset_global_hooks() -> None:
    global _global_registry
    _global_registry = None
