# CLI Specification

## Overview
The CLI is a terminal REPL (Read-Eval-Print Loop) that serves as the user's interface to the agent. It uses Rich for all output formatting and Python's `readline` module for input history. Streaming LLM tokens appear in real-time.

---

## Module: `src/genie/cli.py`

### Entry Point

```python
def main():
    """Console script entry point. Called by `genie` command."""
    asyncio.run(async_main())
```

This is the only place `asyncio.run()` is called. Everything below is async.

### Function: `async async_main()`

The top-level async function that wires everything together.

**Startup sequence:**

1. **Load config** — `load_config()` or `first_run_setup()` if first run
2. **Create LLM** — `create_llm(config)`
3. **Determine workspace** — `Path.cwd()` (directory where `genie` was invoked)
4. **Ensure workspace dirs** — Create `.genie/` and `.genie/sessions/` if needed
5. **Display welcome banner** — App name, version, workspace path
6. **Start MCP client** — `async with MultiServerMCPClient(config) as client:`
7. **Build tool registry** — Merge MCP tools with local tools
8. **Build system prompt** — Include base instructions + GENIE.md if present
9. **Offer session resume** — Show recent sessions, let user choose
10. **Create agent** — `Agent(llm, tools, system_prompt)`, optionally with resumed messages
11. **Enter REPL loop**

### Function: `async repl_loop(agent: Agent, workspace: Path)`

The main input loop.

```python
async def repl_loop(agent: Agent, workspace: Path):
    while True:
        try:
            user_input = input("\n🧞 > ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue

        # Check for slash commands
        if user_input.startswith("/"):
            should_quit = await handle_slash_command(user_input, agent, workspace)
            if should_quit:
                break
            continue

        # Run the agent loop
        await agent.run(user_input)

        # Auto-save session after each exchange
        save_session(agent.messages, workspace)
```

**Input handling:**
- Use Python's built-in `input()` with `readline` imported at module level for up-arrow history
- `import readline` at the top of `cli.py` — this silently enables history for `input()`
- Catch `EOFError` (Ctrl+D) and `KeyboardInterrupt` (Ctrl+C) for clean exit
- Empty input is ignored (just re-prompt)

---

## Slash Commands

Commands start with `/` and are handled before reaching the agent.

### `/quit`
Exit the assistant cleanly.
- Save current session
- Print farewell message
- Return from REPL loop (triggers MCP client shutdown via context manager exit)

### `/configure`
Re-run the configuration wizard.
- Call `first_run_setup()`
- Recreate the LLM with new config
- Print confirmation

### `/resume`
Show previous sessions and offer to load one.
- Call `offer_resume(workspace)`
- If user picks a session, replace `agent.messages` with loaded messages
- Print confirmation of which session was loaded

### `/init`
Initialize the workspace for the agent.
- Create `.genie/` directory structure
- Create default `GENIE.md` template in workspace root if not present
- Scan workspace files and generate `.genie/summary.md` — a brief overview of the project structure
- Print confirmation

### `/help`
Show available commands.
```
Available commands:
  /quit       - Exit the assistant
  /configure  - Reconfigure API keys and provider
  /resume     - Resume a previous session
  /init       - Initialize workspace for the assistant
  /help       - Show this help message
```

### Unknown command
If a `/` command is not recognized:
```
Unknown command: /foo. Type /help for available commands.
```

---

## Welcome Banner

Displayed on startup:

```
╭──────────────────────────────────────╮
│         🧞 Genie Code v0.1.0        │
│                                      │
│  Workspace: /path/to/project         │
│  Provider:  anthropic                │
│  Model:     claude-sonnet-4-20250514       │
╰──────────────────────────────────────╯
```

Built with Rich `Panel`.

---

## Rich Formatting Conventions

### User prompt
```
🧞 > user types here
```

### LLM response
Streamed as Rich `Markdown` in a `Live` display. When complete, the final markdown stays on screen.

### Tool calls
Displayed as a Rich `Panel` with the tool name as title:
```
┌─ read_file ────────────────────────┐
│ path: "src/main.py"                │
└────────────────────────────────────┘
```

### Tool results
Displayed as a Rich `Panel` with dimmed/muted style:
```
┌─ Result: read_file ────────────────┐
│ def main():                        │
│     print("hello world")           │
│ ... [truncated — 5432 chars]       │
└────────────────────────────────────┘
```

### Errors
Red text via Rich:
```
[red]Error: Failed to connect to LLM. Check your API key.[/red]
```

### Spinner
Shown while tools are executing:
```
⠋ Running read_file...
```
Using Rich `console.status()`.

---

## Readline Integration

```python
import readline  # Enables up-arrow history for input()

# Optionally configure history file for persistence across sessions:
HISTORY_FILE = Path.home() / ".genie" / "input_history"

def setup_readline():
    try:
        readline.read_history_file(HISTORY_FILE)
    except FileNotFoundError:
        pass
    readline.set_history_length(1000)
    import atexit
    atexit.register(readline.write_history_file, HISTORY_FILE)
```

This gives the user up-arrow command recall for free — both within a session and across restarts.
