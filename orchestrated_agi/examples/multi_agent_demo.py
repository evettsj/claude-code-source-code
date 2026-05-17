"""Example: Multi-agent coordination demo.

Demonstrates the Manager spawning and coordinating multiple Specialist agents:
- Researcher: gathers information via web search
- Coder: writes and tests relevant code
- Analyst: performs calculations
- The Manager synthesizes all results

Run from the orchestrated_agi/ directory:
    python examples/multi_agent_demo.py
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
    from orchestrated_agi.orchestration.specialist_agent import SpecialistAgent
    from orchestrated_agi.orchestration.graph import AgentGraph
    from orchestrated_agi.utils.logging import setup_logging

    setup_logging(level="INFO")
    settings = Settings.from_yaml("config.yaml")

    print("=" * 60)
    print("  OrchestratedAGI — Multi-Agent Demo")
    print("=" * 60)

    llm = get_provider(settings.llm)
    memory = MemoryManager(settings.memory, llm)

    # Build the tool registry
    from orchestrated_agi.orchestration.manager_agent import ManagerAgent as MA
    registry = MA._default_registry(settings.tools.sandbox_dir)

    # Demo 1: Direct Manager coordination (automatic delegation)
    print("\n── Demo 1: Manager with automatic specialist delegation ──\n")
    agent = ManagerAgent(
        llm=llm,
        memory_manager=memory,
        config=settings.orchestrator,
        sandbox_dir=settings.tools.sandbox_dir,
    )
    task = (
        "Analyze the concept of exponential growth. "
        "Search for a real-world example, write Python code to model it, "
        "and calculate how long it takes to double starting from 100 at 10% growth per period."
    )
    print(f"Task: {task}\n")
    state = await agent.run(task)
    print(f"\nManager result: {state.final_answer[:300] if state.final_answer else '(no answer)'}\n")

    # Demo 2: Manual AgentGraph with parallel specialists
    print("\n── Demo 2: AgentGraph with parallel specialist execution ──\n")

    graph = AgentGraph()

    researcher = SpecialistAgent("researcher", llm, registry, memory, settings.orchestrator)
    coder = SpecialistAgent("coder", llm, registry, memory, settings.orchestrator)

    graph.add_node("researcher", researcher)
    graph.add_node("coder", coder)

    parallel_task = "What is the Fibonacci sequence?"
    print(f"Running '{parallel_task}' in parallel across researcher + coder...")

    results = await graph.run_parallel(["researcher", "coder"], task=parallel_task)

    for agent_id, agent_state in results.items():
        answer = agent_state.final_answer or "(no answer)"
        print(f"\n[{agent_id}]:\n{answer[:300]}")

    print("\n" + "=" * 60)
    print("Multi-agent demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
