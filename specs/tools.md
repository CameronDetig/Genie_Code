# Tools Specification

## Overview
Tools are the actions the agent can take in the world. They are assembled into a single flat registry that the agent loop dispatches against. The LLM sees all tools as equal — it doesn't know which are local Python functions and which are MCP server tools.

---

## Tool Registry

### Module: `src/genie/tools/__init__.py`

#### Function: `build_tool_registry(mcp_tools: list[BaseTool], workspace: Path) -> list[BaseTool]`

Merges all tool sources into a single flat list:

1. **Local tools** (Python `@tool` functions):
   - `run_command` — execute a shell command with confirmation
   - `write_plan` — write a structured implementation plan
   - `update_plan` — check off completed plan steps

2. **MCP tools** (loaded from MCP servers via `langchain-mcp-adapters`):
   - Filesystem tools: `read_file`, `write_file`, `edit_file`, `list_directory`, `search_files`, `get_file_info`, etc.
   - Documentation tools: `search_docs`
   - Web search tools: `brave_web_search` (only present if Brave API key is configured)

**Returns:** `list[BaseTool]` — all tools merged into one list, ready to pass to `llm.bind_tools()`.

**Important:** Tool names must be unique across all sources. If there's a name collision, the local tool takes precedence (but this shouldn't happen in practice).

---

## Local Tool: `run_command`

### Module: `src/genie/tools/run_command.py`

```python
@tool
def run_command(command: str) -> str:
    """Execute a shell command in the workspace directory.
    Always asks the user for confirmation before running.
    Use this for running tests, installing packages, executing scripts, etc."""
```

**Parameters:**
- `command` (str): The shell command to execute (e.g., `"python main.py"`, `"npm install"`)

**Behavior:**

1. **Display the command** using Rich:
   ```
   ┌─ Run Command ──────────────────────┐
   │ $ python main.py                    │
   └─────────────────────────────────────┘
   ```

2. **Ask for confirmation:** Prompt `"Execute? [y/N] "` — default is No (safe by default).

3. **If user confirms (y/Y):**
   - Run via `subprocess.run(command, shell=True, capture_output=True, text=True, timeout=60, cwd=workspace)`
   - `cwd` is set to the workspace directory
   - Timeout of 60 seconds prevents hanging commands
   - Return stdout + stderr combined, truncated to ~2000 chars

4. **If user declines (n/N/empty):**
   - Return `"Command cancelled by user."`

5. **If command times out:**
   - Return `"Command timed out after 60 seconds."`

6. **If command fails:**
   - Still return stdout + stderr (the error output is valuable for the LLM to diagnose)
   - Include the return code: `"[Exit code: 1]\n{output}"`

**Safety:** This confirmation step is a hard requirement, not optional. The user must always approve before any shell command executes.

---

## Local Tool: `write_plan`

### Module: `src/genie/tools/planning.py`

```python
@tool
def write_plan(title: str, content: str) -> str:
    """Write a structured implementation plan to .genie/plan.md.
    Call this at the start of any multi-step task before taking other actions.
    The plan should include: task understanding, phases with checkboxes, files to modify."""
```

**Parameters:**
- `title` (str): Short title for the plan
- `content` (str): Full markdown content of the plan

**Behavior:**
1. Write to `{workspace}/.genie/plan.md`, overwriting any existing plan
2. Format: prepend `# Plan: {title}\n\n` before the content
3. Return `"Plan written to .genie/plan.md"`

**Plan structure guidance** (communicated to LLM via system prompt):
```markdown
# Plan: {title}

## Understanding
Brief restatement of the task.

## Open Questions
- Any clarifications needed

## Phases
### Phase 1: ...
- [ ] Step 1
- [ ] Step 2

### Phase 2: ...
- [ ] Step 3

## Files to Modify
- path/to/file.py — description of changes
```

---

## Local Tool: `update_plan`

### Module: `src/genie/tools/planning.py`

```python
@tool
def update_plan(completed_step: str) -> str:
    """Mark a step as completed in the current plan (.genie/plan.md).
    Pass the exact text of the step to check off."""
```

**Parameters:**
- `completed_step` (str): The text of the step to mark as done (without the checkbox)

**Behavior:**
1. Read `{workspace}/.genie/plan.md`
2. Find the line containing `- [ ] {completed_step}` (case-insensitive, partial match)
3. Replace `- [ ]` with `- [x]`
4. Write the updated file back
5. Return `"Marked as complete: {completed_step}"` or `"Step not found: {completed_step}"` if no match

---

## MCP Tools (Filesystem)

These come from `@modelcontextprotocol/server-filesystem` and are loaded automatically via `langchain-mcp-adapters`. The agent code does not implement them — it just calls them by name.

Expected tools from the filesystem server:

| Tool | Description |
|------|-------------|
| `read_file` | Read the contents of a file |
| `write_file` | Write content to a file (create or overwrite) |
| `edit_file` | Make targeted edits to a file using search/replace |
| `list_directory` | List files and directories at a path |
| `search_files` | Search for files matching a pattern |
| `get_file_info` | Get metadata about a file (size, modified time, etc.) |
| `create_directory` | Create a new directory |
| `move_file` | Move or rename a file |

**Path scoping:** The filesystem MCP server is started with the workspace path as its allowed directory. It will reject any paths outside this scope. This is enforced by the MCP server itself, not by our code.

---

## MCP Tools (LangChain Docs — `langchain-docs` server)

From the custom `langchain-docs` FastMCP server (`docs_server/server.py`):

| Tool | Description |
|------|-------------|
| `search_docs` | Search indexed LangChain documentation, returns relevant passages |

See `specs/langchain-docs-mcp-server.md` for full details.

---

## MCP Tools (Web Search)

From `@modelcontextprotocol/server-brave-search`. Only available if a Brave API key is configured.

| Tool | Description |
|------|-------------|
| `brave_web_search` | Search the web using Brave Search. Returns titles, URLs, and snippets. |

**When to use:** The agent should prefer `search_docs` for LangChain-specific questions (faster, no API cost). Use `brave_web_search` for general programming questions, finding packages, looking up error messages, or anything not covered by the indexed docs.

**API key setup:** Users obtain a free Brave Search API key from the Brave Search API dashboard and configure it via `/configure` or by adding `"brave_api_key"` to `~/.genie/config.json`.

---

## Tool Schema Format

When tools are bound to the LLM via `llm.bind_tools(tools)`, LangChain converts each tool's schema to the provider-specific format automatically. For example, Anthropic receives:

```json
{
  "name": "run_command",
  "description": "Execute a shell command in the workspace directory...",
  "input_schema": {
    "type": "object",
    "properties": {
      "command": {"type": "string", "description": "The shell command to execute"}
    },
    "required": ["command"]
  }
}
```

The `@tool` decorator and MCP tool loading both produce LangChain `BaseTool` objects that know how to generate these schemas.
