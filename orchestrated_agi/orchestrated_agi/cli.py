"""Click CLI entry point for OrchestratedAGI.

Usage:
    agi run "your task here"
    agi run "task" --stream --show-cost --budget 0.50
    agi evaluate [--category math]
    agi distill
    agi memory-stats
    agi cost-report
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


def _build_hooks(settings, cost_tracker=None):
    """Build a HookRegistry from settings if hooks are enabled."""
    if not settings.hooks.enabled:
        return None

    from .hooks import ApprovalHook, CostGuardHook, HookEvent, HookRegistry, LoggingHook

    hooks = HookRegistry()

    if settings.hooks.log_to_file:
        lh = LoggingHook(log_path=settings.hooks.hooks_log_path)
        for event in HookEvent:
            hooks.register(event, lh)

    if settings.hooks.require_approval_for:
        ah = ApprovalHook(require_approval_for=settings.hooks.require_approval_for)
        hooks.register(HookEvent.PRE_TOOL, ah)

    if settings.hooks.budget_limit_usd is not None and cost_tracker is not None:
        from .hooks import CostGuardHook
        cg = CostGuardHook(budget_usd=settings.hooks.budget_limit_usd, cost_tracker=cost_tracker)
        hooks.register(HookEvent.PRE_TOOL, cg)

    return hooks


def _build_agent(settings, hooks=None, stream_callback=None):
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
        hooks=hooks,
        stream_callback=stream_callback,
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
@click.option("--stream", is_flag=True, help="Stream LLM tokens to stdout in real-time")
@click.option("--show-cost", is_flag=True, help="Print token usage and USD cost after run")
@click.option("--budget", type=float, default=None, help="Hard budget limit in USD (stops if exceeded)")
@click.pass_context
def run(ctx, task, verbose, stream, show_cost, budget):
    """Run a single task with the manager agent."""
    settings = ctx.obj["settings"]

    cost_tracker = None
    if show_cost or budget is not None:
        from .cost_tracker import CostTracker
        cost_tracker = CostTracker(default_model=settings.llm.model)

    # Override budget from CLI flag
    if budget is not None:
        settings.hooks.enabled = True
        settings.hooks.budget_limit_usd = budget

    hooks = _build_hooks(settings, cost_tracker=cost_tracker)

    stream_cb = None
    if stream:
        def stream_cb(token: str):
            click.echo(token, nl=False)
            sys.stdout.flush()

    agent = _build_agent(settings, hooks=hooks, stream_callback=stream_cb)

    click.echo(f"\nTask: {task}\n{'─' * 60}")
    if stream:
        click.echo("[Streaming enabled — tokens appear in real-time]\n")

    async def _run():
        return await agent.run(task)

    try:
        state = asyncio.run(_run())
    except Exception as e:
        click.echo(f"\nError: {e}", err=True)
        sys.exit(1)

    if verbose or ctx.obj.get("verbose"):
        click.echo("\n── Step History ──")
        for i, step in enumerate(state.history, 1):
            click.echo(f"  [{i}] {step.type.value.upper()}: {step.content[:200]}")

    click.echo(f"\n{'─' * 60}")
    click.echo(f"Status: {state.status.upper()}")
    click.echo(f"\nAnswer:\n{state.final_answer or '(no answer)'}\n")

    if show_cost and cost_tracker is not None:
        click.echo(f"{cost_tracker.summary_line()}\n")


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


@cli.command("cost-report")
@click.option("--model", default=None, help="Filter by model name")
@click.pass_context
def cost_report(ctx, model):
    """Show model pricing table and cost rates."""
    from .cost_tracker import MODEL_COSTS
    click.echo("\nModel Pricing (per 1M tokens, USD):\n")
    click.echo(f"  {'Model':<40} {'Input':>8}  {'Output':>8}")
    click.echo(f"  {'─' * 40} {'─' * 8}  {'─' * 8}")
    for m, rates in MODEL_COSTS.items():
        if model and model.lower() not in m.lower():
            continue
        click.echo(f"  {m:<40} ${rates['input']:>7.2f}  ${rates['output']:>7.2f}")
    click.echo()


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
