"""SQLite-backed store for trajectories and prompt candidates."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .models import PromptCandidate, Trajectory


class TrajectoryStore:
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
                CREATE TABLE IF NOT EXISTS trajectories (
                    id TEXT PRIMARY KEY,
                    task TEXT NOT NULL,
                    steps TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    score REAL NOT NULL,
                    critique TEXT,
                    created_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prompt_candidates (
                    id TEXT PRIMARY KEY,
                    context TEXT NOT NULL,
                    prompt_text TEXT NOT NULL,
                    source_ids TEXT NOT NULL,
                    win_rate REAL NOT NULL DEFAULT 0.0,
                    uses INTEGER NOT NULL DEFAULT 0
                )
            """)

    def store_trajectory(self, trajectory: Trajectory) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO trajectories VALUES (?,?,?,?,?,?,?)",
                (
                    trajectory.id,
                    trajectory.task,
                    json.dumps(trajectory.steps),
                    trajectory.outcome,
                    trajectory.score,
                    trajectory.critique,
                    trajectory.created_at.isoformat(),
                ),
            )

    def get_successful_trajectories(self, limit: int = 20) -> list[Trajectory]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trajectories WHERE score >= 0.7 ORDER BY score DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_trajectory(r) for r in rows]

    def get_failed_trajectories(self, limit: int = 20) -> list[Trajectory]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trajectories WHERE score < 0.4 ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_trajectory(r) for r in rows]

    def get_recent_trajectories(self, limit: int = 50) -> list[Trajectory]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trajectories ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_trajectory(r) for r in rows]

    def store_prompt_candidate(self, candidate: PromptCandidate) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO prompt_candidates VALUES (?,?,?,?,?,?)",
                (
                    candidate.id,
                    candidate.context,
                    candidate.prompt_text,
                    json.dumps(candidate.source_trajectory_ids),
                    candidate.win_rate,
                    candidate.uses,
                ),
            )

    def get_prompt_candidates(self, context: str) -> list[PromptCandidate]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM prompt_candidates WHERE context=? ORDER BY win_rate DESC",
                (context,),
            ).fetchall()
        return [self._row_to_candidate(r) for r in rows]

    def update_prompt_win_rate(self, candidate_id: str, won: bool) -> None:
        """Update win rate using exponential moving average (α=0.3)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT win_rate, uses FROM prompt_candidates WHERE id=?",
                (candidate_id,),
            ).fetchone()
            if row:
                alpha = 0.3
                new_rate = alpha * (1.0 if won else 0.0) + (1 - alpha) * row["win_rate"]
                conn.execute(
                    "UPDATE prompt_candidates SET win_rate=?, uses=? WHERE id=?",
                    (new_rate, row["uses"] + 1, candidate_id),
                )

    def trajectory_count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM trajectories").fetchone()[0]

    @staticmethod
    def _row_to_trajectory(row: sqlite3.Row) -> Trajectory:
        from datetime import datetime
        return Trajectory(
            id=row["id"],
            task=row["task"],
            steps=json.loads(row["steps"]),
            outcome=row["outcome"],
            score=row["score"],
            critique=row["critique"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _row_to_candidate(row: sqlite3.Row) -> PromptCandidate:
        return PromptCandidate(
            id=row["id"],
            context=row["context"],
            prompt_text=row["prompt_text"],
            source_trajectory_ids=json.loads(row["source_ids"]),
            win_rate=row["win_rate"],
            uses=row["uses"],
        )
