"""Pydantic models for the self-improvement system."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid4())


class Trajectory(BaseModel):
    id: str = Field(default_factory=_uuid)
    task: str
    steps: list[dict] = []
    outcome: str = "unknown"
    score: float = 0.0
    critique: Optional[str] = None
    created_at: datetime = Field(default_factory=_now)


class Critique(BaseModel):
    trajectory_id: str
    strengths: list[str] = []
    weaknesses: list[str] = []
    suggestions: list[str] = []
    score: float = 0.5


class PromptCandidate(BaseModel):
    id: str = Field(default_factory=_uuid)
    context: str
    prompt_text: str
    source_trajectory_ids: list[str] = []
    win_rate: float = 0.0
    uses: int = 0
