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
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax

console = Console()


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
            # During tool-call-only responses, .content stays empty — that's fine.
            if full_message.content:
                live.update(Markdown(str(full_message.content)))

    # Handle the edge case of an empty stream (shouldn't happen in practice,
    # but being defensive prevents AttributeError on full_message.content)
    if full_message is None:
        return AIMessage(content="", tool_calls=[])

    # Convert AIMessageChunk → AIMessage. The chunk has everything we need;
    # we just want the clean AIMessage type for consistency throughout the codebase.
    return AIMessage(
        content=full_message.content or "",
        tool_calls=full_message.tool_calls,
    )


def display_tool_call(name: str, args: dict) -> None:
    """Show a Rich panel with the tool name and its arguments (JSON-formatted).

    Called just before a tool is executed so the user can see what the agent
    is about to do. The blue border signals an outgoing tool call.

    Example output:
        ╭─ 🔧 read_file ───────────────────────────╮
        │ {                                         │
        │   "path": "src/main.py"                   │
        │ }                                         │
        ╰───────────────────────────────────────────╯
    """
    args_str = json.dumps(args, indent=2)
    panel = Panel(
        Syntax(args_str, "json", theme="monokai"),
        title=f"🔧 {name}",
        border_style="blue",
    )
    console.print(panel)


def display_tool_result(name: str, result: str) -> None:
    """Show a Rich panel with the tool's output.

    Called after a tool completes. The dim border signals incoming data.
    Long results are already truncated by the agent loop before reaching here.

    Example output:
        ╭─ 📋 Result: read_file ───────────────────╮
        │ def main():                               │
        │     print("hello world")                  │
        ╰───────────────────────────────────────────╯
    """
    panel = Panel(
        result,
        title=f"📋 Result: {name}",
        border_style="dim",
        padding=(0, 1),
    )
    console.print(panel)
