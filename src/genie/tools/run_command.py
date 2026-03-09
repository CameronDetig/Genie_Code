# src/genie/tools/run_command.py
# The run_command tool lets the agent execute shell commands in the workspace.
#
# SAFETY: The user must always confirm before any command runs. This is a hard
# requirement — never remove the confirmation step. The default answer is No,
# so pressing Enter without typing anything cancels the command.

import subprocess
from pathlib import Path

from langchain_core.tools import tool
from rich.console import Console
from rich.panel import Panel

from genie.utils import truncate

console = Console()

# Set by build_tool_registry() at startup so the tool knows where to run commands.
# Using a module-level variable avoids threading issues and keeps the @tool
# decorator simple (LangChain @tool functions can't take extra constructor args).
WORKSPACE: Path = Path.cwd()


@tool
def run_command(command: str) -> str:
    """Execute a shell command in the workspace directory.
    Always asks the user for confirmation before running.
    Use this for running tests, installing packages, executing scripts, etc."""

    # --- Step 1: Display the command clearly so the user sees exactly what will run ---
    console.print(
        Panel(
            f"[bold]$ {command}[/bold]",
            title="Run Command",
            border_style="yellow",
        )
    )

    # --- Step 2: Ask for confirmation (default is No — safe by default) ---
    try:
        answer = input("Execute? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "Command cancelled by user."

    if answer != "y":
        return "Command cancelled by user."

    # --- Step 3: Run the command ---
    try:
        result = subprocess.run(
            command,
            shell=True,          # allows pipes, redirection, etc.
            capture_output=True, # capture both stdout and stderr
            text=True,           # return strings not bytes
            timeout=60,          # prevent hanging commands
            cwd=WORKSPACE,       # always run in the workspace directory
        )
    except subprocess.TimeoutExpired:
        return "Command timed out after 60 seconds."

    # --- Step 4: Build and return the output ---
    # Combine stdout and stderr so the LLM sees the full picture.
    output = result.stdout
    if result.stderr:
        output = output + result.stderr if output else result.stderr

    # Non-zero exit code → prefix with exit code so LLM knows it failed
    if result.returncode != 0:
        output = f"[Exit code: {result.returncode}]\n{output}"

    # Truncate long output to avoid filling the context window
    return truncate(output.strip(), max_chars=2000)
