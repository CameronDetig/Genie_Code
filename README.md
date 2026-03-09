# Genie Code

A terminal-based AI coding assistant.

Genie runs as a REPL in your terminal. You describe what you want, and it reads, writes, and edits files, runs shell commands (with your approval), searches LangChain documentation, and browses the web — all from a single chat interface.

```
   ____            _        ____          _
  / ___| ___ _ __ (_) ___  / ___|___   __| | ___
 | |  _ / _ \ '_ \| |/ _ \| |   / _ \ / _` |/ _ \
 | |_| |  __/ | | | |  __/| |__| (_) | (_| |  __/
  \____|\___|_| |_|_|\___| \____\___/ \__,_|\___|

  Workspace : /home/alice/my-project
  Provider  : anthropic
  Model     : claude-sonnet-4-20250514
  Version   : v0.1.0
```

---

## Features

- **Multi-provider LLM support** — Anthropic, OpenAI, Groq, Ollama (local)
- **File operations** — read, write, edit, list, search via the MCP filesystem server
- **Shell execution** — runs any command with a mandatory y/N confirmation
- **Structured planning** — `write_plan` / `update_plan` tools keep multi-step tasks on track
- **LangChain docs search** — local RAG over scraped LangChain documentation (no API cost)
- **Web search** — Tavily Search integration (optional, 1,000 free searches/month)
- **Session management** — conversations are auto-saved and resumable
- **Streaming responses** — tokens appear as they're generated
- **Slash commands** — `/model`, `/configure`, `/resume`, `/init`, `/help`, `/quit`

---

## Architecture

Two separate processes communicate over MCP (stdio):

```
┌─────────────────────────────────┐
│  genie (CLI agent)              │
│  src/genie/                     │
│  - cli.py       REPL + startup  │
│  - agent.py     agent loop      │
│  - streaming.py Rich display    │
│  - session.py   save/load       │
│  - config.py    config + LLM    │
│  - prompts.py   system prompt   │
│  - tools/       local + MCP     │
└──────────────┬──────────────────┘
               │ MCP (stdio)
       ┌───────┼──────────────────┐
       ▼       ▼                  ▼
  filesystem  langchain-docs   tavily-mcp
  (npx)       (docs_server/)   (npx, optional)
```

The agent loop is explicit — no LangGraph, no `create_react_agent`:

1. Append `HumanMessage`
2. Stream LLM response → `AIMessage`
3. If `tool_calls`: execute each, append `ToolMessage`, go to 2
4. If no `tool_calls`: done, return to REPL

---

## Requirements

- Python 3.12 (recommended; 3.11+ minimum — Python 3.14 has known Pydantic v1 compatibility issues)
- Node.js (for `npx @modelcontextprotocol/server-filesystem` and `npx tavily-mcp`)
- API key for your chosen LLM provider (Anthropic, OpenAI, or Groq)
- Tavily API key (optional, for web search — free at https://app.tavily.com)

---

## Installation

```bash
# Clone the repo
git clone <repo-url>
cd genie_code

# Install (editable, with dev deps)
pip install -e ".[dev]"

# Or install globally with pipx (specify Python 3.12 to avoid Pydantic v1 issues)
pipx install --python python3.12 .
```

---

## First Run

```bash
genie
```

On first run, a setup wizard collects your LLM provider, API key, and model. Config is saved to `~/.genie/config.json` with `0o600` permissions (owner-only).

Alternatively, copy `.env.example` to `.env` and fill in your keys to skip the wizard:

```bash
cp .env.example .env
# edit .env with your keys
```

---

## Slash Commands

| Command | Description |
|---------|-------------|
| `/help` | Show all commands |
| `/model [provider] [model]` | Switch LLM mid-session (e.g. `/model anthropic claude-opus-4-6`) |
| `/configure` | Re-run the setup wizard |
| `/resume` | Resume a previous session |
| `/init` | Create `GENIE.md` template and `.genie/` structure in the current directory |
| `/quit` | Save session and exit |

---

## GENIE.md

Run `/init` or create `GENIE.md` in any project root to give the agent project-specific context:

```markdown
# GENIE.md

## Project Overview
This is a Flask web app using SQLAlchemy.

## Conventions
- Use pytest for tests: `pytest tests/ -v`
- Follow PEP 8, use type hints everywhere
- Database models are in app/models.py
```

The contents are injected into the system prompt on every startup. Version-control it alongside your code.

---

## LangChain Docs Server (one-time setup)

The `search_docs` tool searches indexed LangChain documentation locally. This requires a one-time scrape and index step:

```bash
# Step 1: Scrape docs.langchain.com (~5–20 min depending on connection)
python docs_server/scraper.py

# Step 2: Index into ChromaDB (~2–5 min, downloads ~80 MB embedding model once)
# This runs automatically the first time the server starts.
# To trigger it manually:
python -c "from docs_server.indexer import get_or_create_vectorstore; get_or_create_vectorstore()"
```

Subsequent startups load the persisted ChromaDB store in milliseconds. The scraped files and vector store are gitignored (`docs_server/docs/`, `docs_server/chroma_db/`).

---

## Running Tests

```bash
pytest
# or with verbose output
pytest -v
```

Tests use `pytest-asyncio` for the async agent loop tests and mock all LLM calls and subprocess calls — no API keys required to run the test suite.

---

## Project Structure

```
genie_code/
├── src/genie/              # CLI agent package
│   ├── cli.py              # Entry point + REPL loop
│   ├── agent.py            # Agent loop (the core)
│   ├── streaming.py        # Rich streaming display
│   ├── prompts.py          # System prompt builder
│   ├── session.py          # Save/load conversations
│   ├── config.py           # Config + LLM factory
│   ├── utils.py            # truncate(), ensure dirs
│   └── tools/
│       ├── __init__.py     # build_tool_registry()
│       ├── run_command.py  # Shell execution tool
│       ├── planning.py     # write_plan, update_plan
│       └── mcp_client.py   # MCP server config
├── docs_server/            # LangChain docs MCP server
│   ├── server.py           # FastMCP server
│   ├── indexer.py          # RAG pipeline
│   └── scraper.py          # docs.langchain.com crawler
├── tests/                  # pytest test suite
│   ├── test_agent.py
│   ├── test_config.py
│   ├── test_session.py
│   ├── test_tools.py
│   └── test_docs_server.py
├── specs/                  # Specification files (read before modifying)
├── GENIE.md                # (create with /init in your project)
├── pyproject.toml
└── .env.example
```

---

## Configuration

Config lives at `~/.genie/config.json`:

```json
{
  "provider": "anthropic",
  "model": "claude-sonnet-4-20250514",
  "api_keys": {
    "anthropic": "sk-ant-...",
    "tavily": "tvly-..."
  }
}
```

Supported providers:

| Provider | Default Model | Key required |
|----------|--------------|--------------|
| `anthropic` | `claude-sonnet-4-20250514` | Yes |
| `openai` | `gpt-4o` | Yes |
| `groq` | `llama-3.3-70b-versatile` | Yes |
| `ollama` | `qwen3-coder` | No (local) |

---

