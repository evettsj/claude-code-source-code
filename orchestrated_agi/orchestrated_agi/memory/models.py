"""Pydantic models for the memory system."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid4())


class MemoryEntry(BaseModel):
    id: str = Field(default_factory=_uuid)
    content: str
    embedding: Optional[list[float]] = None
    created_at: datetime = Field(default_factory=_now)
    tags: list[str] = []
    metadata: dict = {}


class Episode(BaseModel):
    id: str = Field(default_factory=_uuid)
    task_description: str
    steps: list[dict] = []
    outcome: str = "unknown"  # success | failure | partial | unknown
    score: float = 0.0
    created_at: datetime = Field(default_factory=_now)


class Fact(BaseModel):
    id: str = Field(default_factory=_uuid)
    subject: str
    predicate: str
    object_: str
    confidence: float = 1.0
    source: str = "agent"
    created_at: datetime = Field(default_factory=_now)


class MemoryQuery(BaseModel):
    text: str
    top_k: int = 5
    tags: list[str] = []
    min_score: float = 0.0


class MemoryQueryResult(BaseModel):
    entry: MemoryEntry
    score: float
