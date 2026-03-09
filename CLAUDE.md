# Genie Code — Claude Code Instructions

## Project Overview
Genie Code is a CLI AI coding assistant built in Python. Code must be clean, well-commented, and easy to understand. Prioritize clarity over cleverness.

## Architecture
Two separate processes:
1. **CLI Agent** (`src/genie/`) — REPL + agent loop + tools, uses LangChain for LLM abstraction
2. **LangChain Docs MCP Server** (`docs_server/`) — FastMCP server named `langchain-docs`, wraps a LangChain RAG pipeline over scraped LangChain documentation

Three external MCP servers connected at startup:
- `@modelcontextprotocol/server-filesystem` (Node.js/npx) — file operations
- `docs_server/server.py` (Python/FastMCP, name: `langchain-docs`) — LangChain docs RAG search
- `@modelcontextprotocol/server-brave-search` (Node.js/npx) — web search (optional, requires Brave API key)

## Key Conventions

### Naming
- CLI command: `genie`
- Workspace artifacts folder: `.genie/` (hidden, gitignored)
- Developer instructions file: `GENIE.md` (workspace root, version controlled)
- Global config: `~/.genie/config.json`
- Package: `src/genie/`

### Code Style
- Python 3.11+
- Async throughout (MCP and streaming require it). `asyncio.run()` only at the CLI entry point.
- Use LangChain message types everywhere: `HumanMessage`, `AIMessage`, `ToolMessage`, `SystemMessage`
- Use `init_chat_model(f"{provider}:{model}")` for LLM instantiation — no custom provider layer
- Use `@tool` decorator from `langchain_core.tools` for local tools
- Use `langchain-mcp-adapters` for MCP server connections
- Use Rich for all terminal output
- Comment the "why", not just the "what". This is educational code.

### Agent Loop (most important code)
The agent loop in `agent.py` is explicit — no LangGraph, no `create_react_agent`. The loop is:
1. Append `HumanMessage`
2. Stream LLM response → `AIMessage`
3. If `tool_calls`: execute each, append `ToolMessage`, go to step 2
4. If no `tool_calls`: done, return to REPL

### Tools
- All tools (local + MCP) merged into a single flat `list[BaseTool]`
- `run_command` ALWAYS requires y/N user confirmation before executing
- Filesystem MCP server scopes all paths to the workspace directory
- Tool results truncated to ~2000 characters

### Specs
Detailed specification files live in `specs/`. Read the relevant spec before modifying a module:
- `specs/overview.md` — Architecture and data flow
- `specs/agent-loop.md` — Agent loop behavior
- `specs/config.md` — Configuration system
- `specs/tools.md` — Tool registry and individual tools
- `specs/mcp-integration.md` — MCP client setup
- `specs/langchain-docs-mcp-server.md` — LangChain Docs MCP server (RAG)
- `specs/prompts.md` — System prompt construction
- `specs/session.md` — Session management
- `specs/cli.md` — REPL and slash commands
- `specs/streaming.md` — LLM streaming with Rich

### Dependencies
Core: langchain-core, langchain, langchain-anthropic, langchain-openai, langchain-ollama, langchain-groq, langchain-mcp-adapters, rich, pyfiglet, fastmcp, chromadb, langchain-huggingface, sentence-transformers, requests, beautifulsoup4
External: Node.js (for `npx @modelcontextprotocol/server-filesystem` and `npx @modelcontextprotocol/server-brave-search`)
Optional: Brave Search API key (for web search — stored in `~/.genie/config.json` under `api_keys.brave`)

### Testing
Tests in `tests/`. Use pytest. Mock LLM calls and subprocess for unit tests. Use `tmp_path` for filesystem operations.

## Do NOT
- Do not use LangGraph or `create_react_agent` — the agent loop is manual and explicit
- Do not create a custom provider abstraction — use `init_chat_model` directly
- Do not skip the y/N confirmation on `run_command`
- Do not use `.coding-assistant` anywhere — the folder is `.genie/`, the file is `GENIE.md`
