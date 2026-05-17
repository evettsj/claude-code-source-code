"""Pydantic models for the orchestration layer."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid4())


class StepType(str, Enum):
    THINK = "think"
    ACT = "act"
    OBSERVE = "observe"
    PLAN = "plan"
    DELEGATE = "delegate"
    DONE = "done"


class Step(BaseModel):
    type: StepType
    content: str
    tool_name: Optional[str] = None
    tool_params: Optional[dict] = None
    result: Optional[str] = None
    timestamp: datetime = Field(default_factory=_now)


class Plan(BaseModel):
    goal: str
    steps: list[str]
    estimated_tools: list[str] = []
    created_at: datetime = Field(default_factory=_now)


class AgentState(BaseModel):
    agent_id: str = Field(default_factory=_uuid)
    task: str
    plan: Optional[Plan] = None
    history: list[Step] = []
    status: str = "idle"  # idle | running | done | failed
    final_answer: Optional[str] = None
    metadata: dict = {}

    def add_step(self, step: Step) -> None:
        self.history.append(step)

    def tools_used(self) -> list[str]:
        return [s.tool_name for s in self.history if s.tool_name]


class DelegationRequest(BaseModel):
    specialist_type: str
    task: str
    context: str = ""
    tools_allowed: list[str] = []
