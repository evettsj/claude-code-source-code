"""Example: Code generation + execution task.

Demonstrates the agent writing Python code, testing it via the code interpreter,
and saving the result to a file.

Run from the orchestrated_agi/ directory:
    python examples/code_gen_task.py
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
    print("  OrchestratedAGI — Code Generation Example")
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
        "Write a Python function called `is_prime(n)` that returns True if n is prime, False otherwise. "
        "Then test it by computing which numbers from 1-30 are prime and print the results. "
        "Save the function code to workspace/prime_checker.py"
    )

    print(f"\nTask:\n{task}\n")
    print("-" * 60)

    state = await agent.run(task)

    print("\n" + "=" * 60)
    print(f"Status: {state.status.upper()}")
    print(f"Steps taken: {len(state.history)}")
    print("\n--- Final Answer ---")
    print(state.final_answer or "(no answer)")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
