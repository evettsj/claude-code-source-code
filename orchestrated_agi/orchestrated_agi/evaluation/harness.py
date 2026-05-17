"""Evaluation harness: runs the agent on benchmark tasks and measures performance."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from typing import Callable

from ..orchestration.manager_agent import ManagerAgent
from .models import EvalResult, MetricReport, TaskSpec
from .tasks import BENCHMARK_TASKS

logger = logging.getLogger(__name__)


class EvaluationHarness:
    def __init__(
        self,
        agent_factory: Callable[[], ManagerAgent],
        tasks: list[TaskSpec] | None = None,
    ):
        self._factory = agent_factory
        self._tasks = tasks or BENCHMARK_TASKS

    def _score(self, answer: str, task: TaskSpec) -> float:
        """Keyword-based heuristic scoring."""
        if not answer:
            return 0.0
        answer_lower = answer.lower()
        hits = sum(1 for kw in task.expected_keywords if kw.lower() in answer_lower)
        return hits / len(task.expected_keywords) if task.expected_keywords else (1.0 if answer else 0.0)

    async def run_task(self, task: TaskSpec) -> EvalResult:
        agent = self._factory()
        start = time.monotonic()
        try:
            state = await asyncio.wait_for(
                agent.run(task.description),
                timeout=task.timeout_seconds,
            )
            duration = time.monotonic() - start
            answer = state.final_answer or ""
            score = self._score(answer, task)
            return EvalResult(
                task_id=task.id,
                success=score >= 0.5,
                score=score,
                steps_taken=len(state.history),
                tools_used=state.tools_used(),
                duration_seconds=round(duration, 2),
                final_answer=answer[:500],
            )
        except asyncio.TimeoutError:
            return EvalResult(
                task_id=task.id,
                success=False,
                score=0.0,
                steps_taken=0,
                tools_used=[],
                duration_seconds=task.timeout_seconds,
                error="Timeout",
            )
        except Exception as e:
            logger.error("Task '%s' failed: %s", task.id, e)
            return EvalResult(
                task_id=task.id,
                success=False,
                score=0.0,
                steps_taken=0,
                tools_used=[],
                duration_seconds=time.monotonic() - start,
                error=str(e),
            )

    async def run_all(self, parallel: bool = False) -> MetricReport:
        if parallel:
            results = await asyncio.gather(*[self.run_task(t) for t in self._tasks])
        else:
            results = []
            for task in self._tasks:
                logger.info("Evaluating task: %s", task.id)
                result = await self.run_task(task)
                results.append(result)
                logger.info("  → score=%.2f, steps=%d, duration=%.1fs",
                             result.score, result.steps_taken, result.duration_seconds)

        return self._build_report(list(results))

    async def run_subset(self, category: str) -> MetricReport:
        subset = [t for t in self._tasks if t.category == category]
        if not subset:
            raise ValueError(f"No tasks in category '{category}'. Available: {set(t.category for t in self._tasks)}")
        results = []
        for task in subset:
            results.append(await self.run_task(task))
        return self._build_report(results)

    def _build_report(self, results: list[EvalResult]) -> MetricReport:
        total = len(results)
        if total == 0:
            return MetricReport(
                total_tasks=0, success_rate=0.0, avg_steps=0.0,
                avg_duration=0.0, tool_usage_counts={}, results=[],
            )
        success_count = sum(1 for r in results if r.success)
        tool_counts: dict[str, int] = defaultdict(int)
        for r in results:
            for tool in r.tools_used:
                tool_counts[tool] += 1

        return MetricReport(
            total_tasks=total,
            success_rate=success_count / total,
            avg_steps=sum(r.steps_taken for r in results) / total,
            avg_duration=sum(r.duration_seconds for r in results) / total,
            tool_usage_counts=dict(tool_counts),
            results=results,
        )

    def print_report(self, report: MetricReport) -> None:
        try:
            from tabulate import tabulate
            rows = [
                [r.task_id, "✓" if r.success else "✗", f"{r.score:.2f}",
                 r.steps_taken, f"{r.duration_seconds:.1f}s",
                 ", ".join(set(r.tools_used)) or "—",
                 r.error or ""]
                for r in report.results
            ]
            headers = ["Task", "OK", "Score", "Steps", "Duration", "Tools", "Error"]
            print("\n" + tabulate(rows, headers=headers, tablefmt="rounded_outline"))
        except ImportError:
            for r in report.results:
                status = "PASS" if r.success else "FAIL"
                print(f"  [{status}] {r.task_id}: score={r.score:.2f}, steps={r.steps_taken}")

        print("\n=== Summary ===")
        for line in report.summary_lines():
            print(f"  {line}")
        print()
