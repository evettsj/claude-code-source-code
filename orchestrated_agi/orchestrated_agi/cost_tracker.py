"""Cost tracking for LLM API calls.

Records per-model token usage, calculates USD cost, and optionally enforces
budget limits. Integrates with CostGuardHook for hard budget stops.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

MODEL_COSTS: dict[str, dict[str, float]] = {
    # Anthropic (per 1M tokens, USD) — prices as of 2025
    "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    "claude-opus-4-7": {"input": 15.00, "output": 75.00},
    "claude-haiku-3-5": {"input": 0.80, "output": 4.00},
    "claude-sonnet-3-7": {"input": 3.00, "output": 15.00},
    # OpenAI
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 5.00, "output": 15.00},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    # Groq
    "llama3-8b-8192": {"input": 0.05, "output": 0.10},
    "llama3-70b-8192": {"input": 0.59, "output": 0.79},
    "mixtral-8x7b-32768": {"input": 0.27, "output": 0.27},
}

_FALLBACK_RATES = {"input": 0.0, "output": 0.0}


@dataclass
class UsageRecord:
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    task: str = ""
    timestamp: float = field(default_factory=time.time)


class CostTracker:
    """Tracks cumulative token usage and USD cost across a session."""

    def __init__(self, default_model: str = ""):
        self._default_model = default_model
        self._records: list[UsageRecord] = []

    def record(self, model: str, input_tokens: int, output_tokens: int, task: str = "") -> float:
        """Record a usage event. Returns the USD cost for this call."""
        rates = MODEL_COSTS.get(model) or MODEL_COSTS.get(self._default_model) or _FALLBACK_RATES
        cost = (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000
        self._records.append(UsageRecord(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            task=task,
        ))
        return cost

    def total_usd(self) -> float:
        return sum(r.cost_usd for r in self._records)

    def total_tokens(self) -> dict[str, int]:
        return {
            "input": sum(r.input_tokens for r in self._records),
            "output": sum(r.output_tokens for r in self._records),
        }

    def per_model_summary(self) -> list[dict]:
        by_model: dict[str, dict] = {}
        for r in self._records:
            entry = by_model.setdefault(r.model, {
                "model": r.model, "calls": 0, "input_tokens": 0,
                "output_tokens": 0, "cost_usd": 0.0,
            })
            entry["calls"] += 1
            entry["input_tokens"] += r.input_tokens
            entry["output_tokens"] += r.output_tokens
            entry["cost_usd"] += r.cost_usd
        return list(by_model.values())

    def summary_line(self) -> str:
        t = self.total_tokens()
        return (
            f"Cost: ${self.total_usd():.4f} "
            f"({t['input']:,} in + {t['output']:,} out tokens)"
        )

    def reset(self) -> None:
        self._records.clear()
