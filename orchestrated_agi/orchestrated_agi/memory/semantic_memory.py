"""ChromaDB + sentence-transformers semantic memory."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from .models import MemoryEntry, MemoryQuery, MemoryQueryResult

logger = logging.getLogger(__name__)


class SemanticMemory:
    """Vector store backed by ChromaDB with sentence-transformers embeddings."""

    def __init__(self, persist_dir: str, embedding_model: str = "all-MiniLM-L6-v2"):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._persist_dir = persist_dir
        self._embedding_model_name = embedding_model
        self._collection = None
        self._model = None

    def _get_collection(self):
        if self._collection is None:
            import chromadb
            client = chromadb.PersistentClient(path=self._persist_dir)
            self._collection = client.get_or_create_collection(
                name="agi_memory",
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model %s (first run downloads ~80MB)...", self._embedding_model_name)
            self._model = SentenceTransformer(self._embedding_model_name)
        return self._model

    def _embed(self, text: str) -> list[float]:
        return self._get_model().encode([text])[0].tolist()

    def _store_sync(self, entry: MemoryEntry) -> None:
        col = self._get_collection()
        embedding = self._embed(entry.content)
        col.upsert(
            ids=[entry.id],
            documents=[entry.content],
            embeddings=[embedding],
            metadatas=[{"tags": ",".join(entry.tags), **{k: str(v) for k, v in entry.metadata.items()}}],
        )

    def _query_sync(self, query: MemoryQuery) -> list[MemoryQueryResult]:
        col = self._get_collection()
        try:
            results = col.query(
                query_embeddings=[self._embed(query.text)],
                n_results=min(query.top_k, col.count() or 1),
            )
        except Exception as e:
            logger.warning("Semantic query failed: %s", e)
            return []

        output: list[MemoryQueryResult] = []
        for i, doc_id in enumerate(results["ids"][0]):
            distance = results["distances"][0][i]
            score = 1.0 - distance  # cosine distance → similarity
            if score < query.min_score:
                continue
            entry = MemoryEntry(
                id=doc_id,
                content=results["documents"][0][i],
                metadata=results["metadatas"][0][i] if results.get("metadatas") else {},
            )
            output.append(MemoryQueryResult(entry=entry, score=round(score, 4)))
        return output

    async def store(self, entry: MemoryEntry) -> None:
        await asyncio.to_thread(self._store_sync, entry)

    async def query(self, query: MemoryQuery) -> list[MemoryQueryResult]:
        return await asyncio.to_thread(self._query_sync, query)

    async def delete(self, entry_id: str) -> None:
        col = self._get_collection()
        await asyncio.to_thread(col.delete, ids=[entry_id])

    def count(self) -> int:
        try:
            return self._get_collection().count()
        except Exception:
            return 0
