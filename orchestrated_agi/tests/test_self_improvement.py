"""Tests for the self-improvement system."""

from __future__ import annotations

import pytest


def _mock_llm(response_content: str):
    from orchestrated_agi.core.base import LLMProvider, LLMResponse

    class MockLLM(LLMProvider):
        async def complete(self, messages, **kwargs):
            return LLMResponse(content=response_content)

    return MockLLM()


class TestCritic:
    @pytest.mark.asyncio
    async def test_critique_parses_json(self):
        from orchestrated_agi.self_improvement.critic import Critic
        from orchestrated_agi.self_improvement.models import Trajectory

        critique_json = '{"strengths": ["used tools well"], "weaknesses": ["slow"], "suggestions": ["be faster"], "score": 0.8}'
        llm = _mock_llm(critique_json)
        critic = Critic(llm)

        trajectory = Trajectory(task="test task", outcome="success", score=0.8)
        critique = await critic.critique(trajectory)

        assert critique.score == 0.8
        assert len(critique.strengths) == 1
        assert len(critique.weaknesses) == 1
        assert len(critique.suggestions) == 1

    @pytest.mark.asyncio
    async def test_critique_handles_bad_json(self):
        from orchestrated_agi.self_improvement.critic import Critic
        from orchestrated_agi.self_improvement.models import Trajectory

        llm = _mock_llm("This is not JSON")
        critic = Critic(llm)
        trajectory = Trajectory(task="test", outcome="failure", score=0.1)
        critique = await critic.critique(trajectory)

        # Should return fallback critique without raising
        assert critique.trajectory_id == trajectory.id


class TestTrajectoryStore:
    def test_store_and_retrieve(self, tmp_path):
        from orchestrated_agi.self_improvement.trajectory_store import TrajectoryStore
        from orchestrated_agi.self_improvement.models import Trajectory

        store = TrajectoryStore(str(tmp_path / "trajectories.db"))
        traj = Trajectory(task="test task", outcome="success", score=0.9)
        store.store_trajectory(traj)

        successful = store.get_successful_trajectories()
        assert len(successful) == 1
        assert successful[0].task == "test task"

    def test_failed_filter(self, tmp_path):
        from orchestrated_agi.self_improvement.trajectory_store import TrajectoryStore
        from orchestrated_agi.self_improvement.models import Trajectory

        store = TrajectoryStore(str(tmp_path / "trajectories.db"))
        store.store_trajectory(Trajectory(task="good task", outcome="success", score=0.9))
        store.store_trajectory(Trajectory(task="bad task", outcome="failure", score=0.1))

        failed = store.get_failed_trajectories()
        assert len(failed) == 1
        assert "bad" in failed[0].task

    def test_prompt_candidate_roundtrip(self, tmp_path):
        from orchestrated_agi.self_improvement.trajectory_store import TrajectoryStore
        from orchestrated_agi.self_improvement.models import PromptCandidate

        store = TrajectoryStore(str(tmp_path / "trajectories.db"))
        candidate = PromptCandidate(
            context="research",
            prompt_text="Always cite sources when researching.",
        )
        store.store_prompt_candidate(candidate)

        candidates = store.get_prompt_candidates("research")
        assert len(candidates) == 1
        assert "cite sources" in candidates[0].prompt_text

    def test_win_rate_update(self, tmp_path):
        from orchestrated_agi.self_improvement.trajectory_store import TrajectoryStore
        from orchestrated_agi.self_improvement.models import PromptCandidate

        store = TrajectoryStore(str(tmp_path / "trajectories.db"))
        candidate = PromptCandidate(context="general", prompt_text="Be concise.")
        store.store_prompt_candidate(candidate)
        store.update_prompt_win_rate(candidate.id, won=True)

        candidates = store.get_prompt_candidates("general")
        assert candidates[0].win_rate > 0.0
