"""Tests for the memory system."""

from __future__ import annotations

import pytest


class TestWorkingMemory:
    def test_add_and_get_messages(self):
        from orchestrated_agi.memory.working_memory import WorkingMemory
        from orchestrated_agi.core.base import Message, Role
        wm = WorkingMemory(token_budget=8000)
        wm.set_system_prompt("You are helpful.")
        wm.add_message(Message(role=Role.USER, content="Hello"))
        msgs = wm.get_messages()
        assert msgs[0].role == Role.SYSTEM
        assert msgs[1].content == "Hello"

    def test_clear_preserves_system_prompt(self):
        from orchestrated_agi.memory.working_memory import WorkingMemory
        from orchestrated_agi.core.base import Message, Role
        wm = WorkingMemory()
        wm.set_system_prompt("System prompt here.")
        wm.add_message(Message(role=Role.USER, content="msg"))
        wm.clear()
        msgs = wm.get_messages()
        assert len(msgs) == 1
        assert msgs[0].role == Role.SYSTEM


class TestEpisodicMemory:
    def test_store_and_retrieve_episode(self, tmp_path):
        from orchestrated_agi.memory.episodic_memory import EpisodicMemory
        from orchestrated_agi.memory.models import Episode
        mem = EpisodicMemory(str(tmp_path / "test.db"))
        ep = Episode(task_description="test task", outcome="success", score=0.9)
        mem.store_episode(ep)
        episodes = mem.get_episodes()
        assert len(episodes) == 1
        assert episodes[0].task_description == "test task"
        assert episodes[0].outcome == "success"

    def test_keyword_search(self, tmp_path):
        from orchestrated_agi.memory.episodic_memory import EpisodicMemory
        from orchestrated_agi.memory.models import Episode
        mem = EpisodicMemory(str(tmp_path / "test.db"))
        mem.store_episode(Episode(task_description="research quantum computing", outcome="success", score=0.8))
        mem.store_episode(Episode(task_description="write python code", outcome="success", score=0.9))
        results = mem.search_episodes_by_keyword("quantum")
        assert len(results) == 1
        assert "quantum" in results[0].task_description

    def test_store_and_retrieve_fact(self, tmp_path):
        from orchestrated_agi.memory.episodic_memory import EpisodicMemory
        from orchestrated_agi.memory.models import Fact
        mem = EpisodicMemory(str(tmp_path / "test.db"))
        fact = Fact(subject="python", predicate="is", object_="a programming language")
        mem.store_fact(fact)
        facts = mem.get_facts()
        assert len(facts) == 1
        assert facts[0].subject == "python"

    def test_counts(self, tmp_path):
        from orchestrated_agi.memory.episodic_memory import EpisodicMemory
        from orchestrated_agi.memory.models import Episode, Fact
        mem = EpisodicMemory(str(tmp_path / "test.db"))
        mem.store_episode(Episode(task_description="task 1", outcome="success", score=1.0))
        mem.store_episode(Episode(task_description="task 2", outcome="failure", score=0.0))
        mem.store_fact(Fact(subject="s", predicate="p", object_="o"))
        assert mem.episode_count() == 2
        assert mem.fact_count() == 1


class TestMemoryModels:
    def test_memory_entry_defaults(self):
        from orchestrated_agi.memory.models import MemoryEntry
        entry = MemoryEntry(content="test content")
        assert entry.id  # UUID generated
        assert entry.tags == []
        assert entry.created_at is not None
