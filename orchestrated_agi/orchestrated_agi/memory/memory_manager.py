"""Unified memory facade: working, episodic, and semantic memory."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from ..settings import MemoryConfig
from .episodic_memory import EpisodicMemory
from .models import Episode, Fact, MemoryEntry, MemoryQuery, MemoryQueryResult
from .semantic_memory import SemanticMemory
from .working_memory import WorkingMemory

if TYPE_CHECKING:
    from ..core.base import LLMProvider

logger = logging.getLogger(__name__)


class MemoryManager:
    """Single entry-point for all memory operations."""

    def __init__(self, config: MemoryConfig, llm: "LLMProvider"):
        self.config = config
        self.llm = llm
        self.working_memory = WorkingMemory(token_budget=config.working_memory_max_tokens)
        self._episodic = EpisodicMemory(config.sqlite_path)
        self._semantic = SemanticMemory(config.chroma_persist_dir, config.embedding_model)

    async def remember(
        self,
        content: str,
        tags: list[str] | None = None,
        metadata: dict | None = None,
    ) -> MemoryEntry:
        """Store a fact or observation in semantic memory."""
        entry = MemoryEntry(content=content, tags=tags or [], metadata=metadata or {})
        await self._semantic.store(entry)
        return entry

    async def recall(self, query: str, top_k: int | None = None) -> list[MemoryQueryResult]:
        """Semantic similarity search over stored memories."""
        k = top_k or self.config.top_k_recall
        return await self._semantic.query(MemoryQuery(text=query, top_k=k))

    async def record_episode(self, episode: Episode) -> None:
        """Store episode in SQLite and a summary in semantic memory."""
        await asyncio.to_thread(self._episodic.store_episode, episode)
        summary = f"Task: {episode.task_description} | Outcome: {episode.outcome} | Score: {episode.score:.2f}"
        await self.remember(summary, tags=["episode", episode.outcome])

    async def recall_similar_episodes(self, task: str, limit: int = 3) -> list[Episode]:
        """Find past episodes similar to the given task description."""
        # Keyword search in SQLite
        keyword_hits = await asyncio.to_thread(
            self._episodic.search_episodes_by_keyword, task.split()[0], limit
        )
        # Deduplicate by id
        seen = {e.id for e in keyword_hits}
        return keyword_hits[:limit]

    async def store_fact(self, fact: Fact) -> None:
        """Persist a structured fact in episodic memory."""
        await asyncio.to_thread(self._episodic.store_fact, fact)
        # Also index in semantic memory for cross-layer recall
        text = f"{fact.subject} {fact.predicate} {fact.object_}"
        await self.remember(text, tags=["fact", fact.predicate])

    async def get_context_for_task(self, task: str) -> str:
        """Compose a context string injected into the agent's system prompt."""
        recalls = await self.recall(task, top_k=self.config.top_k_recall)
        episodes = await self.recall_similar_episodes(task, limit=3)

        lines: list[str] = []

        if recalls:
            lines.append("## Relevant memories:")
            for r in recalls:
                lines.append(f"- (score={r.score:.2f}) {r.entry.content}")

        if episodes:
            lines.append("\n## Similar past tasks:")
            for ep in episodes:
                lines.append(
                    f"- \"{ep.task_description}\" → {ep.outcome} (score={ep.score:.2f})"
                )

        return "\n".join(lines) if lines else ""

    def stats(self) -> dict:
        return {
            "episodes": self._episodic.episode_count(),
            "facts": self._episodic.fact_count(),
            "semantic_entries": self._semantic.count(),
            "working_memory_tokens": self.working_memory.token_count(),
        }
