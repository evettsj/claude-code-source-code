"""Click CLI entry point for OrchestratedAGI.

Usage:
    agi run "your task here"
    agi evaluate [--category math]
    agi distill
    agi memory-stats
    agi tool-test web_search '{"query": "Python news"}'
    agi serve
"""

from __future__ import annotations

import asyncio
import json
import sys

import click

from .utils.logging import setup_logging


def _load_settings(config_path: str):
    from .settings import Settings
    return Settings.from_yaml(config_path)


def _build_agent(settings):
    """Construct a ManagerAgent from settings."""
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


@click.group()
@click.option("--config", default="config.yaml", show_default=True, help="Path to config.yaml")
@click.option("--verbose", "-v", is_flag=True, help="Enable DEBUG logging")
@click.pass_context
def cli(ctx, config, verbose):
    """OrchestratedAGI — Modular AGI framework CLI."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = config
    ctx.obj["verbose"] = verbose
    settings = _load_settings(config)
    log_level = "DEBUG" if verbose else settings.logging.level
    setup_logging(level=log_level, log_file=settings.logging.log_file)
    ctx.obj["settings"] = settings


@cli.command()
@click.argument("task")
@click.option("--verbose", "-v", is_flag=True, help="Print full step history")
@click.pass_context
def run(ctx, task, verbose):
    """Run a single task with the manager agent."""
    settings = ctx.obj["settings"]
    agent = _build_agent(settings)

    click.echo(f"\n🧠 Task: {task}\n{'─' * 60}")

    async def _run():
        return await agent.run(task)

    state = asyncio.run(_run())

    if verbose or ctx.obj.get("verbose"):
        click.echo("\n── Step History ──")
        for i, step in enumerate(state.history, 1):
            click.echo(f"  [{i}] {step.type.value.upper()}: {step.content[:200]}")

    click.echo(f"\n{'─' * 60}")
    click.echo(f"Status: {state.status.upper()}")
    click.echo(f"\n📋 Answer:\n{state.final_answer or '(no answer)'}\n")


@cli.command()
@click.option("--category", default=None, help="Filter tasks by category")
@click.option("--parallel", is_flag=True, help="Run tasks in parallel")
@click.pass_context
def evaluate(ctx, category, parallel):
    """Run the evaluation harness on benchmark tasks."""
    settings = ctx.obj["settings"]

    from .evaluation.harness import EvaluationHarness

    def factory():
        return _build_agent(settings)

    harness = EvaluationHarness(agent_factory=factory)

    async def _run():
        if category:
            return await harness.run_subset(category)
        return await harness.run_all(parallel=parallel)

    click.echo(f"\n🔬 Running evaluation{'  ['+category+']' if category else ''}...\n")
    report = asyncio.run(_run())
    harness.print_report(report)


@cli.command()
@click.pass_context
def distill(ctx):
    """Distill patterns from stored trajectories into long-term memory."""
    settings = ctx.obj["settings"]

    async def _run():
        from .core.factory import get_provider
        from .memory.memory_manager import MemoryManager
        from .self_improvement.trajectory_store import TrajectoryStore
        from .self_improvement.prompt_optimizer import PromptOptimizer

        llm = get_provider(settings.llm)
        memory = MemoryManager(settings.memory, llm)
        store = TrajectoryStore(settings.memory.sqlite_path.replace("episodic", "trajectories"))
        optimizer = PromptOptimizer(llm, store, memory)
        patterns = await optimizer.distill_patterns()
        return patterns

    click.echo("\n🔄 Running pattern distillation...")
    patterns = asyncio.run(_run())
    if patterns:
        click.echo(f"\nDistilled {len(patterns)} patterns:")
        for i, p in enumerate(patterns, 1):
            click.echo(f"  {i}. {p}")
    else:
        click.echo("No patterns distilled (need more trajectory data).")


@cli.command("memory-stats")
@click.pass_context
def memory_stats(ctx):
    """Show memory system statistics."""
    settings = ctx.obj["settings"]

    async def _run():
        from .core.factory import get_provider
        from .memory.memory_manager import MemoryManager
        llm = get_provider(settings.llm)
        memory = MemoryManager(settings.memory, llm)
        return memory.stats()

    stats = asyncio.run(_run())
    click.echo("\n📊 Memory Statistics:")
    for key, val in stats.items():
        click.echo(f"  {key}: {val}")
    click.echo()


@cli.command("tool-test")
@click.argument("tool_name")
@click.argument("params_json")
@click.pass_context
def tool_test(ctx, tool_name, params_json):
    """Test a specific tool directly. PARAMS_JSON is a JSON object string."""
    settings = ctx.obj["settings"]

    async def _run():
        from .tools.registry import ToolRegistry
        from .tools.web_search import WebSearchTool
        from .tools.calculator import CalculatorTool
        from .tools.code_interpreter import CodeInterpreterTool
        from .tools.file_system import FileSystemTool

        registry = ToolRegistry()
        registry.register(WebSearchTool(max_results=settings.tools.search_max_results))
        registry.register(CalculatorTool())
        registry.register(CodeInterpreterTool(sandbox_dir=settings.tools.sandbox_dir))
        registry.register(FileSystemTool(sandbox_dir=settings.tools.sandbox_dir))

        params = json.loads(params_json)
        return await registry.execute(tool_name, params)

    try:
        params = json.loads(params_json)
    except json.JSONDecodeError as e:
        click.echo(f"Error: Invalid JSON params: {e}", err=True)
        sys.exit(1)

    click.echo(f"\n🔧 Testing tool: {tool_name}")
    result = asyncio.run(_run())
    status = "✓ Success" if result.success else "✗ Failed"
    click.echo(f"Status: {status}")
    if result.error:
        click.echo(f"Error: {result.error}")
    click.echo(f"\nOutput:\n{result.output}\n")


@cli.command()
@click.pass_context
def serve(ctx):
    """Start the FastAPI server."""
    settings = ctx.obj["settings"]
    try:
        import uvicorn
        from .server import create_app
        app = create_app(settings)
        click.echo(f"\n🚀 Starting API server at http://{settings.server.host}:{settings.server.port}")
        uvicorn.run(app, host=settings.server.host, port=settings.server.port, reload=settings.server.reload)
    except ImportError:
        click.echo("uvicorn not installed. Run: pip install uvicorn", err=True)
        sys.exit(1)
