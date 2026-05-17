"""Configuration loader using pydantic-settings.

Loads from config.yaml first; environment variables (prefixed AGI_) override.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGI_LLM__")

    provider: str = "anthropic"
    model: str = "claude-haiku-4-5-20251001"
    temperature: float = 0.2
    max_tokens: int = 4096
    api_key: Optional[SecretStr] = None
    base_url: Optional[str] = None

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        allowed = {"openai", "anthropic", "groq", "ollama"}
        if v not in allowed:
            raise ValueError(f"provider must be one of {allowed}, got '{v}'")
        return v


class MemoryConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGI_MEMORY__")

    working_memory_max_tokens: int = 8000
    chroma_persist_dir: str = "./.agi_memory/chroma"
    sqlite_path: str = "./.agi_memory/episodic.db"
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k_recall: int = 5


class ToolConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGI_TOOLS__")

    sandbox_dir: str = "./workspace"
    code_timeout_seconds: int = 10
    search_max_results: int = 5


class OrchestratorConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGI_ORCHESTRATOR__")

    max_react_steps: int = 15
    max_plan_depth: int = 3
    enable_self_improvement: bool = True
    # Tree-of-Thought planner
    use_tot_planner: bool = False
    tot_breadth: int = 3
    # Reflexion-style self-correction
    max_reflexion_attempts: int = 0   # 0 = disabled; set to 1-3 to enable
    reflexion_score_threshold: float = 0.4


class LoggingConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGI_LOGGING__")

    level: str = "INFO"
    log_file: Optional[str] = None


class ServerConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGI_SERVER__")

    host: str = "127.0.0.1"
    port: int = 8000
    reload: bool = False


class EvaluationConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGI_EVALUATION__")

    parallel: bool = False
    timeout_seconds: int = 120


class HooksConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGI_HOOKS__")

    enabled: bool = False
    log_to_file: bool = False
    hooks_log_path: str = "logs/hooks.jsonl"
    require_approval_for: list[str] = []
    budget_limit_usd: Optional[float] = None


class Settings:
    """Root settings object. Load via Settings.from_yaml(path)."""

    def __init__(
        self,
        llm: LLMConfig,
        memory: MemoryConfig,
        tools: ToolConfig,
        orchestrator: OrchestratorConfig,
        logging: LoggingConfig,
        server: ServerConfig,
        evaluation: EvaluationConfig,
        hooks: HooksConfig | None = None,
    ):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.orchestrator = orchestrator
        self.logging = logging
        self.server = server
        self.evaluation = evaluation
        self.hooks = hooks or HooksConfig()

    @classmethod
    def from_yaml(cls, path: str | Path = "config.yaml") -> "Settings":
        """Load settings from YAML file, then apply environment variable overrides."""
        path = Path(path)
        data: dict = {}
        if path.exists():
            with open(path) as f:
                data = yaml.safe_load(f) or {}

        def section(key: str, model_cls):
            section_data = data.get(key, {}) or {}
            return model_cls.model_validate(section_data)

        llm = section("llm", LLMConfig)

        # Auto-discover API keys from standard env vars if not set in config
        if llm.api_key is None:
            env_map = {
                "anthropic": "ANTHROPIC_API_KEY",
                "openai": "OPENAI_API_KEY",
                "groq": "GROQ_API_KEY",
            }
            env_var = env_map.get(llm.provider)
            if env_var and os.environ.get(env_var):
                llm = llm.model_copy(update={"api_key": SecretStr(os.environ[env_var])})

        return cls(
            llm=llm,
            memory=section("memory", MemoryConfig),
            tools=section("tools", ToolConfig),
            orchestrator=section("orchestrator", OrchestratorConfig),
            logging=section("logging", LoggingConfig),
            server=section("server", ServerConfig),
            evaluation=section("evaluation", EvaluationConfig),
            hooks=section("hooks", HooksConfig),
        )
