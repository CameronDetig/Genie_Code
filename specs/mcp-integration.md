# MCP Integration Specification

## Overview
The agent connects to MCP (Model Context Protocol) servers to gain tool capabilities. MCP servers run as separate subprocesses communicating over stdio. The `langchain-mcp-adapters` library handles the protocol, giving us LangChain `BaseTool` objects that work identically to local tools.

---

## Module: `src/genie/tools/mcp_client.py`

### MCP Servers

Three MCP servers are connected at startup:

#### 1. Filesystem Server (`@modelcontextprotocol/server-filesystem`)
- **Type:** External Node.js package, run via npx
- **Transport:** stdio
- **Command:** `npx -y @modelcontextprotocol/server-filesystem {workspace_path}`
- **Purpose:** Provides file read/write/edit/list/search tools
- **Scope:** Restricted to the workspace directory (passed as argument)

#### 2. LangChain Docs Server (`docs_server/server.py`)
- **Type:** Custom Python FastMCP server named `langchain-docs` (part of this project)
- **Transport:** stdio
- **Command:** `{sys.executable} {path_to_docs_server}/server.py`
- **Purpose:** Provides `search_docs` RAG tool over indexed LangChain documentation

#### 3. Brave Web Search Server (`@modelcontextprotocol/server-brave-search`)
- **Type:** External Node.js package, run via npx
- **Transport:** stdio
- **Command:** `npx -y @modelcontextprotocol/server-brave-search`
- **Environment:** Requires `BRAVE_API_KEY` environment variable
- **Purpose:** Provides `brave_web_search` tool so the agent can search the internet
- **Requires:** Free Brave Search API key (obtained from https://brave.com/search/api/)

---

### Function: `create_mcp_client_config(workspace: Path) -> dict`

Returns the configuration dict for `MultiServerMCPClient`:

```python
def create_mcp_client_config(workspace: Path, brave_api_key: str | None = None) -> dict:
    docs_server_path = Path(__file__).parent.parent.parent.parent / "docs_server" / "server.py"

    config = {
        "filesystem": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", str(workspace)],
            "transport": "stdio",
        },
        "docs": {
            "command": sys.executable,
            "args": [str(docs_server_path)],
            "transport": "stdio",
        },
    }

    # Only connect to Brave if an API key is configured
    if brave_api_key:
        config["brave_search"] = {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-brave-search"],
            "transport": "stdio",
            "env": {"BRAVE_API_KEY": brave_api_key},
        }

    return config
```

### Function: `async get_mcp_tools(client: MultiServerMCPClient) -> list[BaseTool]`

Retrieves all tool schemas from connected MCP servers:

```python
async def get_mcp_tools(client: MultiServerMCPClient) -> list[BaseTool]:
    return await client.get_tools()
```

Returns a list of LangChain `BaseTool` objects, each with:
- `.name` — tool name (e.g., `"read_file"`)
- `.description` — tool description from the MCP schema
- `.args_schema` — Pydantic model for tool arguments
- `.ainvoke(args)` — async method that routes the call through MCP to the server

---

## Lifecycle Management

### Startup Sequence (in `cli.py`)

```python
config = create_mcp_client_config(workspace)

async with MultiServerMCPClient(config) as client:
    # 1. Client spawns subprocess for each server
    # 2. Performs MCP handshake (initialize request/response)
    # 3. Now ready to retrieve tools and make calls

    mcp_tools = await get_mcp_tools(client)
    all_tools = build_tool_registry(mcp_tools, workspace)

    agent = Agent(llm, all_tools, system_prompt)
    await repl_loop(agent, session)

# Exiting the `async with` block:
# 4. Sends shutdown message to each server
# 5. Terminates server subprocesses
# 6. Cleans up resources
```

**Critical:** The entire REPL loop must run inside the `async with MultiServerMCPClient(...)` context manager. Exiting the context kills the MCP server subprocesses.

### Shutdown
When the user types `/quit` or the REPL exits:
1. The `async with` block exits naturally
2. `MultiServerMCPClient` sends MCP shutdown to each server
3. Server subprocesses are terminated
4. No manual cleanup needed

---

## Error Handling

### Node.js not installed
If `npx` is not found (Node.js not installed), the filesystem server will fail to start. Handle this gracefully:

```python
try:
    async with MultiServerMCPClient(config) as client:
        ...
except FileNotFoundError:
    console.print("[red]Error: Node.js is required for file system tools.[/red]")
    console.print("Install Node.js from https://nodejs.org/")
    # Optionally: continue without filesystem tools (degraded mode)
```

### Brave API key missing
If no Brave API key is configured, the Brave search server is simply not started — the `brave_web_search` tool will not appear in the registry. The agent works fine without it. Users can add a Brave API key via `/configure`.

### Docs server not ready
If the documentation hasn't been indexed yet (no `chroma_db/` directory), the docs server should start but `search_docs` should return a helpful message like "No documentation has been indexed yet."

### MCP server crash
If an MCP server crashes mid-session:
- Tool calls to that server will raise exceptions
- The agent loop's try/except catches these and returns error strings to the LLM
- The LLM can inform the user that the tool is temporarily unavailable
- The other MCP server continues working independently

---

## How Tool Calls Route Through MCP

When the agent loop calls `tool.ainvoke({"path": "main.py"})` on an MCP tool:

1. `langchain-mcp-adapters` serializes the call into an MCP `tools/call` request
2. The request is sent over stdio to the server subprocess
3. The server (e.g., filesystem server) executes the operation
4. The server returns the result via MCP `tools/call` response over stdio
5. `langchain-mcp-adapters` deserializes the response into a Python string
6. The agent loop receives this string as the tool result

This is completely transparent to the agent loop — it just calls `.ainvoke()` and gets a string back, same as a local tool.

---

## Configuration Flexibility

The MCP client config could eventually be extended to support additional servers. The architecture is designed so that adding a new MCP server means:
1. Add an entry to the config dict in `create_mcp_client_config()`
2. The new server's tools automatically appear in the unified registry

No changes to the agent loop, tool dispatch, or any other module.
