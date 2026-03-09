# Overview Specification

## Project Identity
- **Name:** Genie Code
- **CLI command:** `genie`
- **Purpose:** Terminal-based AI coding agent that accepts natural language tasks, reasons about a local codebase, and autonomously reads, edits, and runs code
- **Audience:** University students in ITCS 5010 Generative AI course
- **Code style:** Clean, well-commented, easy to understand. Clarity over cleverness.

---

## Architecture

Two separate processes running locally:

### Process 1: CLI Coding Agent
A REPL that maintains conversation history, sends tasks to an LLM via LangChain, executes tool calls in a loop, and streams output to the terminal using Rich.

### Process 2: LangChain Docs MCP Server (`langchain-docs`)
A separate Python process built with FastMCP, named `langchain-docs`. Wraps a LangChain RAG pipeline over LangChain documentation scraped from `docs.langchain.com`. Exposes a single tool `search_docs(query)`. Uses ChromaDB for persistent vector storage (built once on first run).

### Process Communication
The agent communicates with MCP servers via stdio transport using the MCP protocol. The `langchain-mcp-adapters` library handles the connection, tool schema retrieval, and tool invocation routing.

---

## Data Flow

```
User Input
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  CLI REPL (cli.py)                                  │
│  - Reads input via readline                         │
│  - Dispatches slash commands                        │
│  - Passes natural language to Agent                 │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  Agent Loop (agent.py)                              │
│  - Appends HumanMessage to conversation history     │
│  - Sends messages + tool schemas to LLM             │
│  - Streams response tokens to terminal              │
│  - If tool_calls: execute each, append ToolMessage  │
│  - Loop until no tool_calls remain                  │
└──────────┬──────────────────────┬───────────────────┘
           │                      │
     LLM Call                Tool Execution
           │                      │
           ▼                      ▼
┌──────────────────┐  ┌──────────────────────────────┐
│ LangChain LLM    │  │ Tool Registry                    │
│ (init_chat_model) │  │ - run_command (local)            │
│                  │  │ - write_plan (local)              │
│ Providers:       │  │ - update_plan (local)             │
│ - Anthropic      │  │ - read_file (MCP/filesystem)      │
│ - OpenAI         │  │ - write_file (MCP/filesystem)     │
│ - Ollama         │  │ - edit_file (MCP/filesystem)      │
│ - Groq           │  │ - list_directory (MCP/fs)         │
│                  │  │ - search_files (MCP/fs)           │
│                  │  │ - search_docs (MCP/docs)          │
│                  │  │ - tavily_search (MCP/tavily) *    │
└──────────────────┘  └──────────┬────────────────────────┘
                                 │           * optional, requires Tavily API key
                    ┌────────────┼──────────────┐
                    │            │              │
                    ▼            ▼              ▼
              Local Tools   MCP Filesystem  MCP langchain-docs  MCP Tavily Search
              (Python)      Server (npx)    Server (Python)     Server (npx, optional)
```

---

## Directory Conventions

### Global Config Directory: `~/.genie/`
Created on first run. Stores user configuration that applies across all workspaces.

```
~/.genie/
└── config.json          # API keys, provider, model selection
```

### Workspace Artifacts: `.genie/`
Created inside whatever directory the user invokes `genie` from. Contains session-specific data.

```
<workspace>/
├── GENIE.md             # Developer-facing instructions injected into system prompt
└── .genie/
    ├── plan.md          # Current implementation plan (written by planning tool)
    ├── memory.md        # Persistent notes the agent writes across sessions
    └── sessions/        # Conversation history as JSON files
        └── 2026-03-08T19-30-00_list-files.json
```

- `GENIE.md` lives in the workspace root (not the hidden folder) because it is intentionally developer-facing and should be version controlled.
- `.genie/` should be added to `.gitignore` automatically if not already present.

---

## Package Structure

```
genie_code/                          # Project root
├── pyproject.toml                   # Package metadata, dependencies, console_scripts
├── CLAUDE.md                        # Instructions for Claude Code working on this project
├── specs/                           # Specification files (this directory)
├── src/
│   └── genie/                       # Main package
│       ├── __init__.py              # __version__
│       ├── __main__.py              # python -m genie support
│       ├── cli.py                   # REPL entry point
│       ├── config.py                # Configuration and LLM factory
│       ├── agent.py                 # Agent loop (core logic)
│       ├── streaming.py             # LLM streaming + Rich display
│       ├── session.py               # Session save/load/resume
│       ├── prompts.py               # System prompt builder
│       ├── utils.py                 # Shared utilities
│       └── tools/
│           ├── __init__.py          # Tool registry builder
│           ├── run_command.py       # Shell command execution
│           ├── planning.py          # Plan write/update tools
│           └── mcp_client.py        # MCP server connections
├── docs_server/
│   ├── __init__.py
│   ├── server.py                    # FastMCP langchain-docs server
│   ├── indexer.py                   # RAG indexing pipeline
│   ├── scraper.py                   # Web scraper for docs.langchain.com
│   ├── docs/                        # Scraped docs (gitignored, generated)
│   └── chroma_db/                   # Persisted vector store (gitignored, generated)
└── tests/
```

---

## Installation & Invocation

Installed globally via pipx so it can be run from any directory:

```bash
# Install from project root
pipx install .

# Or for development (editable)
pipx install -e .

# Invoke from any workspace
cd /path/to/my/project
genie
```

The workspace is always the current working directory when `genie` is invoked.

---

## LLM Provider Abstraction

All LLM communication goes through LangChain's `init_chat_model`. No custom provider abstraction layer. Adding a new provider requires only updating config — the factory function handles everything:

```python
from langchain.chat_models import init_chat_model

def create_llm(config):
    return init_chat_model(f"{config['provider']}:{config['model']}")
```

Supported providers: Anthropic (Claude), OpenAI (GPT), Ollama (local models), Groq.

LangChain message types used throughout: `HumanMessage`, `AIMessage`, `ToolMessage`, `SystemMessage`.

---

## Key Principles

1. **Educational clarity** — Every module should be understandable by a student reading it for the first time. Comment the "why", not just the "what".
2. **Manual agent loop** — The tool-call loop is implemented explicitly (not hidden behind LangGraph or create_react_agent) so students can see exactly how an agent works.
3. **Async throughout** — MCP and streaming are inherently async. The entire agent loop uses async/await, with `asyncio.run()` only at the CLI entry point.
4. **Unified tool registry** — Local Python tools and MCP server tools are merged into a single flat list. The agent loop doesn't know or care where a tool comes from.
5. **Safety first** — `run_command` always requires user confirmation. File operations are scoped to the workspace directory.
