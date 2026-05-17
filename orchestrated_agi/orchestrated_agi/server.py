"""FastAPI server for OrchestratedAGI."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

from .settings import Settings


# ── Request / Response Models ──────────────────────────────────────────────────

class RunRequest(BaseModel):
    task: str
    config_overrides: dict = {}


class RunResponse(BaseModel):
    task_id: str
    status: str = "started"


class RecallRequest(BaseModel):
    q: str
    top_k: int = 5


class RegisterToolRequest(BaseModel):
    name: str
    description: str
    parameters: dict
    python_code: str  # async def execute(params: dict) -> str: ...


# ── App Factory ────────────────────────────────────────────────────────────────

def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(
        title="OrchestratedAGI API",
        version="0.1.0",
        description="REST API for the OrchestratedAGI framework.",
    )

    # In-memory result store (use Redis/DB in production)
    _results: dict[str, Any] = {}

    def _build_agent():
        from .core.factory import get_provider
        from .memory.memory_manager import MemoryManager
        from .orchestration.manager_agent import ManagerAgent

        llm = get_provider(settings.llm)
        memory = MemoryManager(settings.memory, llm)
        return ManagerAgent(
            llm=llm,
            memory_manager=memory,
            config=settings.orchestrator,
            sandbox_dir=settings.tools.sandbox_dir,
        )

    @app.get("/")
    async def root():
        return {"name": "OrchestratedAGI API", "version": "0.1.0", "status": "running"}

    @app.post("/run", response_model=RunResponse)
    async def run_task(request: RunRequest, background_tasks: BackgroundTasks):
        task_id = str(uuid.uuid4())
        _results[task_id] = {"status": "running", "task": request.task}

        async def _execute():
            try:
                agent = _build_agent()
                state = await agent.run(request.task)
                _results[task_id] = {
                    "status": state.status,
                    "task": request.task,
                    "final_answer": state.final_answer,
                    "steps": len(state.history),
                    "tools_used": state.tools_used(),
                }
            except Exception as e:
                _results[task_id] = {"status": "failed", "error": str(e)}

        background_tasks.add_task(_execute)
        return RunResponse(task_id=task_id)

    @app.get("/result/{task_id}")
    async def get_result(task_id: str):
        if task_id not in _results:
            raise HTTPException(status_code=404, detail="Task not found")
        return _results[task_id]

    @app.post("/evaluate")
    async def run_evaluation(category: Optional[str] = None, parallel: bool = False):
        from .evaluation.harness import EvaluationHarness

        harness = EvaluationHarness(agent_factory=_build_agent)
        if category:
            report = await harness.run_subset(category)
        else:
            report = await harness.run_all(parallel=parallel)
        return report.model_dump()

    @app.get("/memory/recall")
    async def recall_memory(q: str, top_k: int = 5):
        from .core.factory import get_provider
        from .memory.memory_manager import MemoryManager

        llm = get_provider(settings.llm)
        memory = MemoryManager(settings.memory, llm)
        results = await memory.recall(q, top_k=top_k)
        return [r.model_dump() for r in results]

    @app.post("/memory/fact")
    async def store_fact(fact: dict):
        from .core.factory import get_provider
        from .memory.memory_manager import MemoryManager
        from .memory.models import Fact

        llm = get_provider(settings.llm)
        memory = MemoryManager(settings.memory, llm)
        f = Fact(**fact)
        await memory.store_fact(f)
        return {"stored": True, "id": f.id}

    @app.get("/tools")
    async def list_tools():
        from .tools.registry import ToolRegistry
        from .tools.web_search import WebSearchTool
        from .tools.calculator import CalculatorTool
        from .tools.code_interpreter import CodeInterpreterTool
        from .tools.file_system import FileSystemTool

        registry = ToolRegistry()
        registry.register(WebSearchTool())
        registry.register(CalculatorTool())
        registry.register(CodeInterpreterTool(sandbox_dir=settings.tools.sandbox_dir))
        registry.register(FileSystemTool(sandbox_dir=settings.tools.sandbox_dir))
        return [spec.model_dump() for spec in registry.list_tools()]

    @app.get("/memory/stats")
    async def memory_stats():
        from .core.factory import get_provider
        from .memory.memory_manager import MemoryManager

        llm = get_provider(settings.llm)
        memory = MemoryManager(settings.memory, llm)
        return memory.stats()

    return app
