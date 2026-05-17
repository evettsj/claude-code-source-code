"""Pydantic models for the evaluation harness."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class TaskSpec(BaseModel):
    id: str
    description: str
    category: str
    expected_keywords: list[str] = []
    max_steps: int = 20
    timeout_seconds: int = 120


class EvalResult(BaseModel):
    task_id: str
    success: bool
    score: float
    steps_taken: int
    tools_used: list[str]
    total_tokens: int = 0
    duration_seconds: float
    final_answer: str = ""
    error: Optional[str] = None


class MetricReport(BaseModel):
    total_tasks: int
    success_rate: float
    avg_steps: float
    avg_duration: float
    tool_usage_counts: dict[str, int]
    results: list[EvalResult]

    def summary_lines(self) -> list[str]:
        return [
            f"Tasks: {self.total_tasks}",
            f"Success rate: {self.success_rate:.1%}",
            f"Avg steps: {self.avg_steps:.1f}",
            f"Avg duration: {self.avg_duration:.1f}s",
            f"Tool usage: {dict(sorted(self.tool_usage_counts.items(), key=lambda x: -x[1]))}",
        ]
