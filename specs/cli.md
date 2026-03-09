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
4. **Ensure workspace dirs** — Create `.genie/` and `.genie/sessions/` if needed; add `.genie/` to `.gitignore` if not already present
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
Re-run the full configuration wizard.
- Call `first_run_setup()`
- Updates provider, model, and all API keys
- Print confirmation

### `/model`
Quickly switch the LLM provider and/or model without re-running the full config wizard. Changes take effect immediately for the next message — conversation history is preserved.

**Usage:**
```
/model                          # Interactive picker (show current, list options)
/model anthropic                # Switch provider, keep current model or use default
/model anthropic claude-opus-4-6  # Switch provider and model in one command
/model ollama qwen3-coder       # Switch to a local Ollama model
```

**Behavior:**
1. If called with no arguments: show current provider/model, present interactive numbered list of providers with their default models. User picks one or enters a custom model name.
2. If called with a provider name only: switch to that provider's default model (from the defaults table in `specs/config.md`). Prompt for an API key if one isn't already saved for that provider.
3. If called with both provider and model: switch immediately, no prompts (assumes the API key is already configured).
4. Recreate the LLM instance via `create_llm()` and rebind tools via `llm.bind_tools(all_tools)`.
5. Update `config['provider']` and `config['model']` and call `save_config()` so the new selection persists across restarts.
6. Print confirmation: `Switched to anthropic / claude-opus-4-6`

**Note:** This does NOT change the API key. If the user switches to a provider they haven't configured a key for, prompt them for it and save it.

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
  /quit            - Exit the assistant
  /model [p] [m]   - Switch LLM provider/model (e.g. /model anthropic claude-opus-4-6)
  /configure       - Reconfigure API keys and providers
  /resume          - Resume a previous session
  /init            - Initialize workspace for the assistant
  /help            - Show this help message
```

### Unknown command
If a `/` command is not recognized:
```
Unknown command: /foo. Type /help for available commands.
```

---

## Welcome Banner

Displayed on startup using pyfiglet for the ASCII art logo, wrapped in a Rich `Panel` for the metadata.

**Implementation:**
```python
import pyfiglet
from rich.panel import Panel
from rich.text import Text

def print_banner(config: dict, workspace: Path, version: str):
    # Generate ASCII art logo with pyfiglet
    logo = pyfiglet.figlet_format("Genie Code", font="slant")

    # Combine logo + metadata in a Rich Panel
    content = Text(logo, style="bold cyan")
    content.append(f"\n  Workspace : {workspace}\n", style="white")
    content.append(f"  Provider  : {config['provider']}\n", style="white")
    content.append(f"  Model     : {config['model']}\n", style="white")
    content.append(f"  Version   : v{version}", style="dim")

    console.print(Panel(content, border_style="cyan", padding=(0, 2)))
```

**Example output (font: "slant"):**
```
╭────────────────────────────────────────────────────────╮
│    ______           _        ______          __        │
│   / ____/__  ____  (_)__    / ____/___  ____/ /__      │
│  / / __/ _ \/ __ \/ / _ \  / /   / __ \/ __  / _ \    │
│ / /_/ /  __/ / / / /  __/ / /___/ /_/ / /_/ /  __/    │
│ \____/\___/_/ /_/_/\___/  \____/\____/\__,_/\___/     │
│                                                        │
│  Workspace : /path/to/project                          │
│  Provider  : anthropic                                 │
│  Model     : claude-sonnet-4-20250514                  │
│  Version   : v0.1.0                                    │
╰────────────────────────────────────────────────────────╯
```

**Font choice:** `"slant"` is the default. Other good options: `"big"`, `"banner3-D"`, `"doom"`. The font can be a constant in `cli.py` — no need to make it configurable.

Add `pyfiglet` to `pyproject.toml` dependencies.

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
