# OrchestratedAGI

A complete, modular Python framework that simulates AGI-like behavior by treating any large language model strictly as a **reasoning core**, while all real capability comes from the surrounding architecture.

```
┌─────────────────────────────────────────────────────────────────┐
│                        OrchestratedAGI                          │
│                                                                 │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐   │
│  │  Reasoning   │   │Orchestration │   │  Self-Improvement│   │
│  │    Core      │◄──│    Layer     │──►│      Loop        │   │
│  │ (Any LLM)    │   │ ReAct + DAG  │   │Critique+Distill  │   │
│  └──────────────┘   └──────┬───────┘   └──────────────────┘   │
│                             │                                   │
│  ┌──────────────┐   ┌──────▼───────┐   ┌──────────────────┐   │
│  │  Tool &      │   │   Memory     │   │   Evaluation     │   │
│  │Skill Registry│◄──│   System     │   │    Harness       │   │
│  │Web/Code/FS/Calc   Working+Vector│   │ Benchmarks+Metrics    │
│  └──────────────┘   └──────────────┘   └──────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

## Architecture

### 1. Reasoning Core (`orchestrated_agi/core/`)
Clean provider abstraction — the LLM is **only** used for planning, reasoning, and decision-making. Never fine-tuned or modified.

| Provider | Model Examples | API Key Env Var |
|----------|---------------|-----------------|
| Anthropic | claude-haiku-4-5-20251001, claude-sonnet-4-6 | `ANTHROPIC_API_KEY` |
| OpenAI | gpt-4o-mini, gpt-4o | `OPENAI_API_KEY` |
| Groq | llama3-8b-8192, mixtral-8x7b | `GROQ_API_KEY` |
| Ollama | llama3, mistral (local) | none |

### 2. Orchestration Layer (`orchestrated_agi/orchestration/`)
- **ReAct Loop**: `Think → Act → Observe` cycle with XML action tags (`<action tool="name">{...}</action>`)
- **Planner**: converts goals into structured multi-step plans via LLM
- **ManagerAgent**: high-level coordinator that plans, decides delegation, and synthesizes results
- **SpecialistAgent**: researcher | coder | analyst | writer — each with domain-specific system prompt
- **AgentGraph**: DAG-based multi-agent coordination (sequential or parallel)

### 3. Memory System (`orchestrated_agi/memory/`)
- **WorkingMemory**: token-budget context window with auto-summarization when full
- **SemanticMemory**: ChromaDB + sentence-transformers (all-MiniLM-L6-v2) vector search
- **EpisodicMemory**: SQLite store for past episodes (tasks + outcomes) and facts
- **MemoryManager**: unified facade; `get_context_for_task()` injects relevant memories into every prompt

### 4. Tool & Skill Registry (`orchestrated_agi/tools/`)

| Tool | Description | Sandboxed |
|------|-------------|-----------|
| `web_search` | DuckDuckGo search (no API key) | — |
| `calculator` | Safe AST-walk arithmetic evaluator | ✓ |
| `code_interpreter` | Python subprocess + AST safety scan | ✓ |
| `file_system` | Read/write/list/delete (workspace/ only) | ✓ |

Add tools at runtime: `registry.register_function(my_fn, ToolSpec(...))`

### 5. Self-Improvement Loop (`orchestrated_agi/self_improvement/`)
After each task:
1. **Critic** generates structured critique (strengths, weaknesses, suggestions, score)
2. **PromptOptimizer** stores successful patterns as facts in long-term memory
3. **TrajectoryStore** records every task for future learning
4. `agi distill` runs periodic pattern extraction across all stored trajectories

### 6. Evaluation Harness (`orchestrated_agi/evaluation/`)
10 built-in benchmark tasks across math, coding, research, filesystem, and knowledge categories. Measures success rate, steps taken, tool efficiency, and execution time.

---

## One-Click Install

### Unix / macOS
```bash
git clone <repo-url>
cd orchestrated_agi
bash install.sh
```

### Windows
```bat
git clone <repo-url>
cd orchestrated_agi
install.bat
```

The install script:
- Creates a Python virtual environment
- Installs all dependencies
- Creates `workspace/` and `.agi_memory/` directories
- Installs the `agi` CLI command

---

## Quick Start

```bash
# 1. Activate environment
source .venv/bin/activate   # Windows: .venv\Scripts\activate.bat

# 2. Set your API key (choose one)
export ANTHROPIC_API_KEY="your-key"    # recommended default
export OPENAI_API_KEY="your-key"
export GROQ_API_KEY="your-key"         # free tier available

# 3. Run your first task
agi run "What is the square root of 144? Show your calculation."

# 4. Multi-step research task
agi run "Search for the latest Python version, calculate how many years since Python 1.0 (1994), and save a summary to workspace/python_history.txt"
```

---

## CLI Reference

```bash
# Run a task
agi run "your task here"
agi run "your task" --verbose    # show full step trace

# Evaluation
agi evaluate                     # all benchmark tasks
agi evaluate --category math     # filter by category
agi evaluate --parallel          # run tasks concurrently

# Memory & learning
agi memory-stats                 # show episode/fact/vector counts
agi distill                      # extract patterns from stored trajectories

# Test a tool directly
agi tool-test calculator '{"expression": "2 ** 32"}'
agi tool-test web_search '{"query": "Python news"}'

# Start API server
agi serve
```

**Global flags:**
- `--config path/to/config.yaml` — use a different config file
- `--verbose` / `-v` — enable DEBUG logging

---

## API Server

```bash
agi serve
# or: uvicorn orchestrated_agi.server:app --reload
```

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/run` | POST | Start a task (background) → returns `task_id` |
| `/result/{task_id}` | GET | Poll for task result |
| `/tools` | GET | List all registered tools |
| `/memory/recall?q=...` | GET | Semantic memory search |
| `/memory/fact` | POST | Store a fact |
| `/memory/stats` | GET | Memory statistics |
| `/evaluate` | POST | Run evaluation harness |

---

## Configuration (`config.yaml`)

```yaml
llm:
  provider: anthropic          # openai | anthropic | groq | ollama
  model: claude-haiku-4-5-20251001
  temperature: 0.2

memory:
  working_memory_max_tokens: 8000
  chroma_persist_dir: ./.agi_memory/chroma
  sqlite_path: ./.agi_memory/episodic.db
  embedding_model: all-MiniLM-L6-v2
  top_k_recall: 5

tools:
  sandbox_dir: ./workspace
  code_timeout_seconds: 10

orchestrator:
  max_react_steps: 15
  enable_self_improvement: true
```

**Swap providers instantly:**
```yaml
# Use Groq (fast + free tier)
llm:
  provider: groq
  model: llama3-8b-8192

# Use local Ollama
llm:
  provider: ollama
  model: llama3
  base_url: http://localhost:11434
```

---

## Examples

```bash
python examples/research_task.py     # Multi-step research + file write
python examples/code_gen_task.py     # Code generation + execution
python examples/multi_agent_demo.py  # Manager + specialist agents
```

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

---

## Project Structure

```
orchestrated_agi/
├── README.md
├── install.sh / install.bat        # One-click install
├── requirements.txt
├── pyproject.toml
├── config.yaml
├── orchestrated_agi/
│   ├── cli.py                      # Click CLI
│   ├── server.py                   # FastAPI server
│   ├── settings.py                 # Config loader
│   ├── core/                       # LLM provider abstractions
│   ├── memory/                     # Working + episodic + semantic memory
│   ├── tools/                      # Tool registry + 4 built-in tools
│   ├── orchestration/              # ReAct loop + agents + graph
│   ├── self_improvement/           # Critic + trajectory store + optimizer
│   ├── evaluation/                 # Benchmark tasks + harness
│   └── utils/                      # Logging, token counting, retry
├── examples/
│   ├── research_task.py
│   ├── code_gen_task.py
│   └── multi_agent_demo.py
└── tests/
    ├── test_core.py
    ├── test_memory.py
    ├── test_tools.py
    ├── test_orchestration.py
    └── test_self_improvement.py
```

---

## Top 3 Extensions for Maximum Intelligence Gain

### 1. Tree-of-Thought (ToT) Planner
Replace `Planner.create_plan()` with a tree search that generates N candidate plans, evaluates each with an LLM-as-judge, and selects the highest-scoring branch. This dramatically improves complex task decomposition where the right first step is non-obvious.

```python
# In planner.py
async def create_plan_tot(self, task: str, breadth: int = 3) -> Plan:
    candidates = await asyncio.gather(*[self._generate_plan(task) for _ in range(breadth)])
    scores = await asyncio.gather(*[self._score_plan(task, p) for p in candidates])
    return candidates[scores.index(max(scores))]
```

### 2. Retrieval-Augmented Tool Generation (RATG)
Add a meta-tool that lets the agent write new Python tools at runtime, test them in the sandbox, and register them if they pass. Successful tools get stored in semantic memory and reused across sessions — this is genuine, persistent skill accumulation.

```python
# New tool: tool_creator
# Agent writes: <action tool="tool_creator">{"name": "csv_parser", "code": "..."}</action>
# Framework tests it, registers it, stores it in memory
```

### 3. Reflexion-Style Multi-Turn Self-Correction
After a failed ReAct loop (score < 0.4), automatically re-run the task with the critique injected into the system prompt: *"Your last attempt failed because... Try again with these corrections."* Run up to 3 reflexion iterations before giving up. Combined with the trajectory store, this creates a tight improvement loop without any fine-tuning.

```python
# In manager_agent.py _finalize()
if critique.score < 0.4 and reflexion_attempts < 3:
    improved_prompt = f"Previous attempt failed: {critique.weaknesses}\nSuggestions: {critique.suggestions}"
    return await self.run(task, system_prefix=improved_prompt, reflexion_attempts=reflexion_attempts+1)
```

---

## License

MIT
