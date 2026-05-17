"""Multi-agent graph: DAG-based sequential and parallel agent execution."""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict, deque

from .agent import BaseAgent
from .models import AgentState

logger = logging.getLogger(__name__)


class AgentGraph:
    """Directed acyclic graph of agents with topological execution support."""

    def __init__(self):
        self._nodes: dict[str, BaseAgent] = {}
        self._edges: list[tuple[str, str]] = []  # (from, to) — to depends on from

    def add_node(self, agent_id: str, agent: BaseAgent) -> None:
        self._nodes[agent_id] = agent

    def add_edge(self, from_id: str, to_id: str) -> None:
        """Add a dependency edge: to_id runs after from_id completes."""
        self._edges.append((from_id, to_id))

    def _topo_sort(self) -> list[str]:
        """Kahn's algorithm for topological sort."""
        in_degree: dict[str, int] = defaultdict(int)
        adj: dict[str, list[str]] = defaultdict(list)

        for node_id in self._nodes:
            in_degree.setdefault(node_id, 0)

        for from_id, to_id in self._edges:
            adj[from_id].append(to_id)
            in_degree[to_id] += 1

        queue = deque(n for n in self._nodes if in_degree[n] == 0)
        order: list[str] = []

        while queue:
            node = queue.popleft()
            order.append(node)
            for neighbor in adj[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(order) != len(self._nodes):
            raise ValueError("Agent graph contains a cycle.")
        return order

    async def run_sequential(self, task: str) -> dict[str, AgentState]:
        """Run agents in topological order, passing prior results as context."""
        order = self._topo_sort()
        results: dict[str, AgentState] = {}
        prior_answers: list[str] = []

        for agent_id in order:
            agent = self._nodes[agent_id]
            context = "\n".join(f"- {a}" for a in prior_answers if a)
            logger.info("Graph: running agent '%s'", agent_id)
            state = await agent.run(task, context=context)
            results[agent_id] = state
            if state.final_answer:
                prior_answers.append(f"[{agent_id}]: {state.final_answer}")

        return results

    async def run_parallel(
        self,
        agent_ids: list[str],
        task: str,
        context: str = "",
    ) -> dict[str, AgentState]:
        """Run specified agents concurrently."""
        tasks = {
            agent_id: asyncio.create_task(self._nodes[agent_id].run(task, context=context))
            for agent_id in agent_ids
            if agent_id in self._nodes
        }
        states = await asyncio.gather(*tasks.values(), return_exceptions=True)

        results: dict[str, AgentState] = {}
        for agent_id, result in zip(tasks.keys(), states):
            if isinstance(result, Exception):
                logger.error("Agent '%s' raised: %s", agent_id, result)
            else:
                results[agent_id] = result
        return results
