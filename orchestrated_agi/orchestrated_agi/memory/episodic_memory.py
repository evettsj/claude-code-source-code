"""SQLite-backed episodic memory for past sessions, episodes, and facts."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .models import Episode, Fact


class EpisodicMemory:
    def __init__(self, db_path: str):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    task TEXT NOT NULL,
                    steps TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    score REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS facts (
                    id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object_ TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

    def store_episode(self, episode: Episode) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO episodes VALUES (?,?,?,?,?,?)",
                (
                    episode.id,
                    episode.task_description,
                    json.dumps(episode.steps),
                    episode.outcome,
                    episode.score,
                    episode.created_at.isoformat(),
                ),
            )

    def get_episodes(self, outcome_filter: str | None = None, limit: int = 20) -> list[Episode]:
        with self._connect() as conn:
            if outcome_filter:
                rows = conn.execute(
                    "SELECT * FROM episodes WHERE outcome=? ORDER BY created_at DESC LIMIT ?",
                    (outcome_filter, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM episodes ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def search_episodes_by_keyword(self, keyword: str, limit: int = 10) -> list[Episode]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM episodes WHERE task LIKE ? ORDER BY score DESC LIMIT ?",
                (f"%{keyword}%", limit),
            ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def store_fact(self, fact: Fact) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO facts VALUES (?,?,?,?,?,?,?)",
                (
                    fact.id,
                    fact.subject,
                    fact.predicate,
                    fact.object_,
                    fact.confidence,
                    fact.source,
                    fact.created_at.isoformat(),
                ),
            )

    def get_facts(self, subject: str | None = None, limit: int = 50) -> list[Fact]:
        with self._connect() as conn:
            if subject:
                rows = conn.execute(
                    "SELECT * FROM facts WHERE subject=? ORDER BY confidence DESC LIMIT ?",
                    (subject, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM facts ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_fact(r) for r in rows]

    def episode_count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]

    def fact_count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]

    @staticmethod
    def _row_to_episode(row: sqlite3.Row) -> Episode:
        from datetime import datetime
        return Episode(
            id=row["id"],
            task_description=row["task"],
            steps=json.loads(row["steps"]),
            outcome=row["outcome"],
            score=row["score"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _row_to_fact(row: sqlite3.Row) -> Fact:
        from datetime import datetime
        return Fact(
            id=row["id"],
            subject=row["subject"],
            predicate=row["predicate"],
            object_=row["object_"],
            confidence=row["confidence"],
            source=row["source"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )
