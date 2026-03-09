# src/genie/streaming.py
# Handles streaming LLM responses to the terminal and displaying tool calls/results.
#
# The key function is stream_response(), which:
#   1. Calls llm.astream() to get tokens one by one
#   2. Accumulates them using LangChain's AIMessageChunk.__add__()
#   3. Updates a Rich Live display in real-time so the user sees text appear as it streams
#   4. Returns the complete AIMessage (with text content and any tool_calls) when done
#
# The display helpers (display_tool_call, display_tool_result) show Rich panels
# before and after each tool execution so the user always knows what the agent is doing.

import json

from langchain_core.messages import AIMessage
from rich.console import Console

# Import here to avoid a circular import (utils has no deps on streaming)
from genie.utils import extract_text
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

console = Console()

# Maps substrings in tool names to a (icon, border color) pair.
# Used by display_tool_call to give each tool category a distinct look.
_TOOL_STYLES: list[tuple[str, str, str]] = [
    ("run_command",  "⚡", "yellow"),
    ("write",        "✏️ ", "green"),
    ("edit",         "✏️ ", "green"),
    ("create",       "✏️ ", "green"),
    ("read",         "📄", "blue"),
    ("list",         "📁", "blue"),
    ("directory",    "📁", "blue"),
    ("search_docs",  "📚", "cyan"),
    ("search",       "🔍", "cyan"),
    ("plan",         "🗂️ ", "magenta"),
]


def _tool_style(name: str) -> tuple[str, str]:
    """Return (icon, border_color) for a given tool name."""
    lower = name.lower()
    for keyword, icon, color in _TOOL_STYLES:
        if keyword in lower:
            return icon, color
    return "🔧", "blue"


async def stream_response(llm_with_tools, messages: list) -> AIMessage:
    """Stream LLM tokens to the terminal and return the complete AIMessage.

    Parameters
    ----------
    llm_with_tools
        The LLM instance with tools already bound via llm.bind_tools(tools).
    messages : list
        Full conversation history (list of LangChain message objects).

    Returns
    -------
    AIMessage
        Complete message with .content (streamed text) and .tool_calls (list,
        possibly empty). If the LLM only calls tools without generating text,
        .content will be an empty string.

    How it works
    ------------
    Each chunk from astream() is an AIMessageChunk. LangChain's __add__
    operator merges them correctly:
      - Text content fragments are concatenated
      - tool_call_chunks (partial JSON) are merged into complete tool_calls

    The Rich Live display updates with the growing markdown text on each chunk.
    Tool call chunks don't update the display — they're accumulated silently.
    """
    full_message = None

    # Live() creates a dynamic terminal region that updates in-place.
    # refresh_per_second=12 is smooth enough to feel real-time without
    # excessive terminal redraws.
    with Live(Markdown(""), console=console, refresh_per_second=12) as live:
        async for chunk in llm_with_tools.astream(messages):
            if full_message is None:
                full_message = chunk
            else:
                # __add__ handles merging both text content and tool_call_chunks
                full_message = full_message + chunk

            # Update the display with whatever text has accumulated so far.
            # extract_text handles Anthropic's list-of-blocks format so the
            # Live panel never shows a raw Python repr.
            text = extract_text(full_message.content)
            if text:
                live.update(Markdown(text))

    # Handle the edge case of an empty stream (shouldn't happen in practice,
    # but being defensive prevents AttributeError on full_message.content)
    if full_message is None:
        return AIMessage(content="", tool_calls=[])

    # Convert AIMessageChunk → AIMessage. The chunk has everything we need;
    # we just want the clean AIMessage type for consistency throughout the codebase.
    return AIMessage(
        content=extract_text(full_message.content),
        tool_calls=full_message.tool_calls,
    )


def display_tool_call(name: str, args: dict) -> None:
    """Show a Rich panel with the tool name and its arguments.

    Instead of raw JSON, arguments are rendered as a compact key → value table
    so they're easy to scan at a glance. The border color changes based on tool
    category (blue = file read, green = write/edit, yellow = shell, cyan = search).

    Example output:
        ╭─ 📄 read_file ───────────────────────╮
        │  path    src/genie/agent.py           │
        ╰───────────────────────────────────────╯
    """
    icon, color = _tool_style(name)

    if not args:
        content: object = Text("(no arguments)", style="dim")
    else:
        # Build a two-column table: key (dim) | value (white)
        # No borders or headers — keeps it clean and compact.
        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold dim", no_wrap=True)
        table.add_column(style="white")
        for key, val in args.items():
            # Truncate very long inline values so the panel stays readable.
            val_str = str(val)
            if len(val_str) > 200:
                val_str = val_str[:197] + "…"
            table.add_row(key, val_str)
        content = table

    panel = Panel(
        content,
        title=f"[bold {color}]{icon} {name}[/bold {color}]",
        border_style=color,
        padding=(0, 1),
    )
    console.print(panel)


def display_tool_result(name: str, result: str) -> None:
    """Show a Rich panel with the tool's output.

    Called after a tool completes. The dim border signals incoming data.
    Long results are already truncated by the agent loop before reaching here.

    If the result looks like JSON it is syntax-highlighted; otherwise shown as
    plain text. A subtle truncation notice appears when the result was cut short.

    Example output:
        ╭─ ↩ read_file ─────────────────────────────╮
        │ def main():                                │
        │     print("hello world")                   │
        ╰────────────────────────────────────────────╯
    """
    stripped = result.strip()
    truncated = result.endswith("…") or result.endswith("...")

    # Auto-detect JSON so it gets syntax highlighting instead of plain text.
    if stripped.startswith(("{", "[")):
        try:
            json.loads(stripped)
            content: object = Syntax(stripped, "json", theme="monokai", word_wrap=True)
        except json.JSONDecodeError:
            content = result
    else:
        content = result

    # Subtle footer note when the agent loop truncated a long result.
    title = f"[dim]↩ {name}[/dim]"
    subtitle = "[dim italic]result truncated[/dim italic]" if truncated else None

    panel = Panel(
        content,
        title=title,
        subtitle=subtitle,
        border_style="dim",
        padding=(0, 1),
    )
    console.print(panel)
