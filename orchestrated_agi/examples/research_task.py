"""Example: Multi-step research task demonstrating web search, calculation, and file write.

This example:
1. Searches for information on a technical topic
2. Calculates something related
3. Saves a formatted report to the workspace

Run from the orchestrated_agi/ directory:
    python examples/research_task.py
"""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def main():
    from orchestrated_agi.settings import Settings
    from orchestrated_agi.core.factory import get_provider
    from orchestrated_agi.memory.memory_manager import MemoryManager
    from orchestrated_agi.orchestration.manager_agent import ManagerAgent
    from orchestrated_agi.utils.logging import setup_logging

    setup_logging(level="INFO")
    settings = Settings.from_yaml("config.yaml")

    print("=" * 60)
    print("  OrchestratedAGI — Research Task Example")
    print("=" * 60)

    llm = get_provider(settings.llm)
    memory = MemoryManager(settings.memory, llm)
    agent = ManagerAgent(
        llm=llm,
        memory_manager=memory,
        config=settings.orchestrator,
        sandbox_dir=settings.tools.sandbox_dir,
    )

    task = (
        "Research the concept of Moore's Law. "
        "Find out when it was formulated, what it predicts, and whether it still holds today. "
        "Then calculate: if transistors doubled every 2 years starting from 2,300 in 1971, "
        "how many transistors would we expect in 2024? "
        "Finally, save a brief summary report to workspace/moores_law_report.txt"
    )

    print(f"\nTask:\n{task}\n")
    print("-" * 60)

    state = await agent.run(task)

    print("\n" + "=" * 60)
    print(f"Status: {state.status.upper()}")
    print(f"Steps taken: {len(state.history)}")
    print(f"Tools used: {list(set(state.tools_used()))}")
    print("\n--- Final Answer ---")
    print(state.final_answer or "(no answer)")
    print("=" * 60)

    # Show step-by-step trace
    print("\n--- Step Trace ---")
    for i, step in enumerate(state.history, 1):
        icon = {"think": "💭", "act": "🔧", "observe": "👁️", "plan": "📋", "delegate": "→", "done": "✅"}.get(step.type.value, "·")
        print(f"  {icon} [{i}] {step.type.value.upper()}: {step.content[:150]}")


if __name__ == "__main__":
    asyncio.run(main())
