"""ReAct (Reason+Act) loop: Think → Act → Observe, repeated until done."""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Callable, Optional

from ..core.base import LLMProvider, Message, Role
from ..memory.memory_manager import MemoryManager
from ..settings import OrchestratorConfig
from ..tools.registry import ToolRegistry
from .models import AgentState, Plan, Step, StepType

if TYPE_CHECKING:
    from ..hooks import HookRegistry

logger = logging.getLogger(__name__)

REACT_SYSTEM_PROMPT = """\
You are an intelligent AI agent that solves tasks step by step.

== HOW TO RESPOND ==
Think through the problem carefully. Then either:

1. Use a tool by writing:
   <action tool="TOOL_NAME">{"param": "value"}</action>

2. When you have the complete final answer, write:
   <done>Your complete answer here</done>

Only one action or done tag per response. Think before acting.

== AVAILABLE TOOLS ==
{tool_descriptions}

== MEMORY CONTEXT ==
{memory_context}

== RULES ==
- Always think out loud before using a tool
- Observe tool results before deciding next action
- Stop immediately when you have a complete, accurate answer
- If a tool fails, try an alternative approach
- Do not repeat the same tool call with identical parameters
"""

_ACTION_RE = re.compile(r'<action\s+tool="([^"]+)">(.*?)</action>', re.DOTALL)
_DONE_RE = re.compile(r'<done>(.*?)</done>', re.DOTALL)


def _parse_action(text: str) -> Optional[tuple[str, dict]]:
    """Extract (tool_name, params_dict) from an <action> tag, or None."""
    match = _ACTION_RE.search(text)
    if not match:
        return None
    tool_name = match.group(1).strip()
    params_raw = match.group(2).strip()
    try:
        params = json.loads(params_raw)
    except json.JSONDecodeError:
        # Try to coerce bare strings
        params = {"input": params_raw}
    return tool_name, params


def _parse_done(text: str) -> Optional[str]:
    match = _DONE_RE.search(text)
    return match.group(1).strip() if match else None


class ReActLoop:
    """Core reasoning engine: runs up to max_steps of Think→Act→Observe."""

    def __init__(
        self,
        llm: LLMProvider,
        tool_registry: ToolRegistry,
        memory_manager: MemoryManager,
        config: OrchestratorConfig,
        hooks: "HookRegistry | None" = None,
        stream_callback: Callable[[str], None] | None = None,
    ):
        self._llm = llm
        self._registry = tool_registry
        self._memory = memory_manager
        self._config = config
        self._hooks = hooks
        self._stream_callback = stream_callback

    async def _think(self, messages: list[Message]) -> str:
        """Call LLM, optionally streaming tokens to callback. Returns full content."""
        if self._stream_callback is not None:
            try:
                buffer = []
                async for token in self._llm.stream(messages):
                    self._stream_callback(token)
                    buffer.append(token)
                return "".join(buffer)
            except Exception:
                pass  # fallback to complete() below
        response = await self._llm.complete(messages)
        return response.content

    async def run(
        self,
        task: str,
        plan: Plan,
        state: AgentState,
        system_prefix: str = "",
    ) -> AgentState:
        state.status = "running"

        # Retrieve memory context once at the start
        memory_context = await self._memory.get_context_for_task(task)

        base_prompt = REACT_SYSTEM_PROMPT.format(
            tool_descriptions=self._registry.as_llm_tools_schema(),
            memory_context=memory_context or "No relevant past context.",
        )
        system_prompt = f"{system_prefix}\n\n{base_prompt}" if system_prefix else base_prompt

        wm = self._memory.working_memory
        wm.clear()
        wm.set_system_prompt(system_prompt)

        # Seed with task + plan
        plan_text = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(plan.steps))
        wm.add_message(Message(
            role=Role.USER,
            content=f"Task: {task}\n\nPlan:\n{plan_text}\n\nBegin.",
        ))

        seen_actions: set[str] = set()
        hook_base = {"agent_id": state.task[:40], "task": task}

        if self._hooks:
            from ..hooks import HookContext, HookEvent
            await self._hooks.trigger(HookEvent.TASK_START, HookContext(
                event=HookEvent.TASK_START, task=task,
            ))

        for step_num in range(self._config.max_react_steps):
            # ── THINK ──
            await wm.maybe_summarize(self._llm)
            messages = wm.get_messages()

            if self._stream_callback:
                self._stream_callback(f"\n[Step {step_num + 1}] Thinking...")

            try:
                thought = await self._think(messages)
            except Exception as e:
                logger.error("LLM error at step %d: %s", step_num, e)
                state.status = "failed"
                state.metadata["error"] = str(e)
                return state

            logger.debug("Step %d thought: %s...", step_num + 1, thought[:120])

            if self._hooks:
                from ..hooks import HookContext, HookEvent
                await self._hooks.trigger(HookEvent.STEP_THINK, HookContext(
                    event=HookEvent.STEP_THINK, task=task, step_num=step_num,
                    metadata={"thought_preview": thought[:120]},
                ))

            # ── CHECK FOR DONE ──
            final_answer = _parse_done(thought)
            if final_answer:
                state.add_step(Step(type=StepType.DONE, content=final_answer))
                state.final_answer = final_answer
                state.status = "done"
                logger.info("Task complete after %d steps.", step_num + 1)
                if self._hooks:
                    from ..hooks import HookContext, HookEvent
                    await self._hooks.trigger(HookEvent.TASK_END, HookContext(
                        event=HookEvent.TASK_END, task=task, step_num=step_num,
                        metadata={"status": "done"},
                    ))
                return state

            # ── ACT ──
            action = _parse_action(thought)
            if action:
                tool_name, params = action
                action_key = f"{tool_name}:{json.dumps(params, sort_keys=True)}"

                if action_key in seen_actions:
                    wm.add_message(Message(
                        role=Role.USER,
                        content="[System: You already tried that exact action. Try something different or provide your final answer.]",
                    ))
                    continue

                seen_actions.add(action_key)

                state.add_step(Step(
                    type=StepType.ACT,
                    content=thought,
                    tool_name=tool_name,
                    tool_params=params,
                ))

                if self._stream_callback:
                    self._stream_callback(f"\n[Calling tool: {tool_name}]\n")

                # ── OBSERVE ──
                hook_ctx = {**hook_base, "step_num": step_num}
                tool_result = await self._registry.execute(tool_name, params, _hook_ctx=hook_ctx)
                observation = (
                    f"Tool '{tool_name}' returned:\n{tool_result.output}"
                    if tool_result.success
                    else f"Tool '{tool_name}' failed: {tool_result.error}"
                )

                state.add_step(Step(
                    type=StepType.OBSERVE,
                    content=observation,
                    result=tool_result.output if tool_result.success else tool_result.error,
                ))

                wm.add_message(Message(role=Role.ASSISTANT, content=thought))
                wm.add_message(Message(role=Role.USER, content=f"Observation: {observation}"))
            else:
                # Pure thinking step
                state.add_step(Step(type=StepType.THINK, content=thought))
                wm.add_message(Message(role=Role.ASSISTANT, content=thought))
                wm.add_message(Message(
                    role=Role.USER,
                    content="Continue. Use a tool or provide your final answer with <done>...</done>.",
                ))

        # Exceeded max steps — ask for best answer
        logger.warning("Max steps (%d) reached. Requesting final answer.", self._config.max_react_steps)
        wm.add_message(Message(
            role=Role.USER,
            content="You have reached the step limit. Provide your best answer now using <done>...</done>.",
        ))
        try:
            thought = await self._think(wm.get_messages())
            final_answer = _parse_done(thought) or thought
        except Exception:
            final_answer = "Task could not be completed within the step limit."

        state.final_answer = final_answer
        state.status = "done"
        if self._hooks:
            from ..hooks import HookContext, HookEvent
            await self._hooks.trigger(HookEvent.TASK_END, HookContext(
                event=HookEvent.TASK_END, task=task,
                metadata={"status": "done", "reason": "max_steps_exceeded"},
            ))
        return state
