# src/genie/cli.py
# The main entry point and REPL loop.
#
# This file wires everything together: config loading, MCP client startup,
# tool registry assembly, agent creation, and session management.
#
# The entry point is main() → asyncio.run(async_main()). Everything below
# that call is async because MCP communication and LLM streaming both require it.

import asyncio
import readline  # noqa: F401 — importing this silently enables up-arrow history for input()
import atexit
from pathlib import Path

import pyfiglet
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from genie import __version__
from genie.config import (
    PROVIDER_DEFAULTS,
    create_llm,
    first_run_setup,
    load_config,
    save_config,
)
from genie.utils import add_to_gitignore, ensure_workspace_dirs

console = Console()

# Persist readline history across sessions so up-arrow works between restarts
HISTORY_FILE = Path.home() / ".genie" / "input_history"


def setup_readline() -> None:
    """Configure readline for persistent input history.

    After this runs, the user can press up-arrow to recall previous commands
    both within a session and after restarting the terminal.
    """
    try:
        readline.read_history_file(HISTORY_FILE)
    except FileNotFoundError:
        pass
    readline.set_history_length(1000)
    atexit.register(readline.write_history_file, HISTORY_FILE)


def print_banner(config: dict, workspace: Path) -> None:
    """Print the welcome banner with ASCII art logo and session metadata.

    Uses pyfiglet for the logo and Rich Panel for the metadata box.
    """
    logo = pyfiglet.figlet_format("Genie Code", font="slant")

    content = Text(logo, style="bold cyan")
    content.append(f"\n  Workspace : {workspace}\n", style="white")
    content.append(f"  Provider  : {config['provider']}\n", style="white")
    content.append(f"  Model     : {config['model']}\n", style="white")
    content.append(f"  Version   : v{__version__}", style="dim")

    console.print(Panel(content, border_style="cyan", padding=(0, 2)))


async def handle_slash_command(
    command: str,
    agent,          # Agent — typed as Any here to avoid circular import at module level
    workspace: Path,
    config: dict,
    current_session_path: Path | None,
) -> tuple[bool, dict, Path | None]:
    """Dispatch a /command string to the appropriate handler.

    Returns a tuple of:
        (should_quit: bool, updated_config: dict, updated_session_path: Path | None)
    """
    parts = command.strip().split()
    cmd = parts[0].lower()

    if cmd == "/quit":
        # Save session before exiting
        if len(agent.messages) > 1:  # more than just the system message
            from genie.session import save_session
            save_session(agent.messages, workspace, current_session_path)
        console.print("\n[dim]Goodbye! 👋[/dim]")
        return True, config, current_session_path

    elif cmd == "/configure":
        config = first_run_setup()
        # Recreate the LLM with the new config and rebind tools
        new_llm = create_llm(config)
        agent.llm = new_llm.bind_tools(list(agent.tools.values()))
        console.print(f"[green]Switched to {config['provider']} / {config['model']}[/green]")
        return False, config, current_session_path

    elif cmd == "/model":
        config, current_session_path = await _handle_model_command(
            parts[1:], agent, config, current_session_path
        )
        return False, config, current_session_path

    elif cmd == "/resume":
        from genie.session import offer_resume
        resumed = offer_resume(workspace)
        if resumed:
            agent.messages = resumed
            console.print("[green]Session loaded.[/green]")
        return False, config, current_session_path

    elif cmd == "/init":
        _handle_init(workspace)
        return False, config, current_session_path

    elif cmd == "/help":
        console.print(
            "\n[bold]Available commands:[/bold]\n"
            "  [cyan]/quit[/cyan]            - Exit the assistant\n"
            "  [cyan]/model[/cyan] [p] [m]   - Switch LLM provider/model "
            "(e.g. /model anthropic claude-opus-4-6)\n"
            "  [cyan]/configure[/cyan]       - Reconfigure API keys and providers\n"
            "  [cyan]/resume[/cyan]          - Resume a previous session\n"
            "  [cyan]/init[/cyan]            - Initialize workspace for the assistant\n"
            "  [cyan]/help[/cyan]            - Show this help message\n"
        )
        return False, config, current_session_path

    else:
        console.print(f"[yellow]Unknown command: {cmd}. Type /help for available commands.[/yellow]")
        return False, config, current_session_path


async def _handle_model_command(
    args: list[str],
    agent,
    config: dict,
    current_session_path: Path | None,
) -> tuple[dict, Path | None]:
    """/model [provider] [model] — switch provider and/or model mid-session.

    Usage:
        /model                              Interactive picker
        /model anthropic                    Switch provider, use default model
        /model anthropic claude-opus-4-6    Switch provider and model
    """
    providers = list(PROVIDER_DEFAULTS.keys())

    if not args:
        # Interactive: show current, let user pick
        console.print(f"\nCurrent: [cyan]{config['provider']}[/cyan] / [cyan]{config['model']}[/cyan]\n")
        console.print("Select a provider:")
        for i, p in enumerate(providers, 1):
            console.print(f"  [bold]{i}.[/bold] {p}  [dim](default: {PROVIDER_DEFAULTS[p]})[/dim]")
        console.print(f"  [bold]{len(providers) + 1}.[/bold] Keep current\n")

        from rich.prompt import Prompt
        choice = Prompt.ask("Provider number", default=str(len(providers) + 1))
        try:
            idx = int(choice) - 1
            if idx < len(providers):
                new_provider = providers[idx]
            else:
                return config, current_session_path
        except (ValueError, IndexError):
            return config, current_session_path

        new_model = Prompt.ask("Model name", default=PROVIDER_DEFAULTS[new_provider])
    elif len(args) == 1:
        new_provider = args[0]
        new_model = PROVIDER_DEFAULTS.get(new_provider, args[0])
    else:
        new_provider = args[0]
        new_model = args[1]

    # Prompt for API key if this is a new provider with no saved key
    if new_provider != "ollama" and not config.get("api_keys", {}).get(new_provider):
        from rich.prompt import Prompt
        api_key = Prompt.ask(f"API key for {new_provider}", password=True)
        config.setdefault("api_keys", {})[new_provider] = api_key

    config["provider"] = new_provider
    config["model"] = new_model
    save_config(config)

    # Recreate the LLM and rebind tools — conversation history is preserved
    new_llm = create_llm(config)
    agent.llm = new_llm.bind_tools(list(agent.tools.values()))

    console.print(f"[green]Switched to {new_provider} / {new_model}[/green]")
    return config, current_session_path


def _handle_init(workspace: Path) -> None:
    """/init — set up workspace .genie/ structure and create GENIE.md template."""
    ensure_workspace_dirs(workspace)
    add_to_gitignore(workspace, ".genie/")

    genie_md = workspace / "GENIE.md"
    if not genie_md.exists():
        genie_md.write_text(
            "# GENIE.md\n\n"
            "This file is injected into Genie's system prompt when you run `genie` "
            "from this directory.\n"
            "Use it to give the agent context about your project.\n\n"
            "## Project Overview\n\n"
            "<!-- Describe what this project does -->\n\n"
            "## Conventions\n\n"
            "<!-- Coding style, preferred libraries, test commands, etc. -->\n\n"
            "## Notes for the Agent\n\n"
            "<!-- Anything else the agent should know -->\n"
        )
        console.print("[green]Created GENIE.md[/green]")
    else:
        console.print("[dim]GENIE.md already exists.[/dim]")

    console.print("[green]Workspace initialized.[/green]")


async def repl_loop(agent, workspace: Path, config: dict) -> None:
    """The main input loop. Runs until the user types /quit or presses Ctrl+D."""
    from genie.session import save_session

    current_session_path: Path | None = None

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl+D or Ctrl+C — exit cleanly
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue

        # Slash commands are handled before reaching the agent
        if user_input.startswith("/"):
            should_quit, config, current_session_path = await handle_slash_command(
                user_input, agent, workspace, config, current_session_path
            )
            if should_quit:
                break
            continue

        # Run the agent loop for normal messages
        await agent.run(user_input)

        # Auto-save session after every exchange
        current_session_path = save_session(agent.messages, workspace, current_session_path)


async def async_main() -> None:
    """Top-level async function. Called once from main() via asyncio.run()."""
    # --- Startup sequence ---

    # 1. Load config (or run first-run wizard)
    config = load_config()
    if config is None:
        config = first_run_setup()

    # 2. Workspace is wherever the user invoked `genie` from
    workspace = Path.cwd()

    # 3. Ensure .genie/ directories exist and .genie/ is in .gitignore
    ensure_workspace_dirs(workspace)
    add_to_gitignore(workspace, ".genie/")

    # 4. Display welcome banner
    print_banner(config, workspace)

    # 5. Create the LLM
    try:
        llm = create_llm(config)
    except Exception as e:
        console.print(f"[red]Error creating LLM: {e}[/red]")
        console.print("[dim]Run /configure to update your settings.[/dim]")
        return

    # 6. Start MCP client and gather all tools
    # These imports are deferred to avoid loading heavy deps before startup messages
    from langchain_mcp_adapters.client import MultiServerMCPClient

    from genie.prompts import build_system_prompt
    from genie.session import offer_resume
    from genie.tools import build_tool_registry
    from genie.tools.mcp_client import create_mcp_client_config

    tavily_key = config.get("api_keys", {}).get("tavily")
    mcp_config = create_mcp_client_config(workspace, tavily_api_key=tavily_key)

    try:
        # langchain-mcp-adapters 0.1.0 removed context manager support.
        # Instantiate directly and call get_tools() — this starts the server
        # subprocesses and keeps the connections alive for the session.
        mcp_client = MultiServerMCPClient(mcp_config)
        mcp_tools = await mcp_client.get_tools()
        all_tools = build_tool_registry(mcp_tools, workspace)

        # 7. Build system prompt (includes GENIE.md and memory.md if present)
        system_prompt = build_system_prompt(workspace)

        # 8. Offer to resume a previous session
        resumed_messages = offer_resume(workspace)

        # 9. Create agent
        from genie.agent import Agent

        agent = Agent(llm, all_tools, system_prompt)
        if resumed_messages:
            agent.messages = resumed_messages

        # 10. Enter the REPL loop (runs until /quit or Ctrl+D)
        await repl_loop(agent, workspace, config)

    except FileNotFoundError:
        console.print("[red]Error: Node.js is required for file system tools.[/red]")
        console.print("[dim]Install Node.js from https://nodejs.org/[/dim]")
    except Exception as e:
        console.print(f"[red]Startup error: {e}[/red]")


def main() -> None:
    """Console script entry point. Called by the `genie` command.

    This is the only place asyncio.run() is called. Everything inside is async.
    """
    setup_readline()
    asyncio.run(async_main())
