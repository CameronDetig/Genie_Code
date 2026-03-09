# Streaming Specification

## Overview
LLM responses are streamed token-by-token to the terminal using LangChain's async streaming and Rich's live display. This gives the user immediate feedback rather than waiting for the full response.

---

## Module: `src/genie/streaming.py`

### Function: `async stream_response(llm_with_tools, messages: list) -> AIMessage`

Streams the LLM response to the terminal and returns the complete `AIMessage`.

**Parameters:**
- `llm_with_tools` — LLM instance with tools bound (from `llm.bind_tools(tools)`)
- `messages` — Full conversation history (list of LangChain message objects)

**Returns:** Complete `AIMessage` with `.content` (text) and `.tool_calls` (list, possibly empty)

**Implementation approach:**

```python
from rich.live import Live
from rich.markdown import Markdown
from rich.console import Console

console = Console()

async def stream_response(llm_with_tools, messages: list) -> AIMessage:
    """Stream LLM tokens to terminal, return complete AIMessage."""

    # Accumulate chunks by adding them together
    # LangChain's AIMessageChunk.__add__ handles merging content and tool_call_chunks
    full_message = None

    with Live(Markdown(""), console=console, refresh_per_second=12) as live:
        async for chunk in llm_with_tools.astream(messages):
            # chunk is an AIMessageChunk
            if full_message is None:
                full_message = chunk
            else:
                full_message = full_message + chunk

            # Update the live display with accumulated text content
            if full_message.content:
                live.update(Markdown(full_message.content))

    # Convert the accumulated AIMessageChunk to a proper AIMessage
    return AIMessage(
        content=full_message.content or "",
        tool_calls=full_message.tool_calls,
    )
```

---

## How Streaming Works

### Text responses
When the LLM generates text (no tool calls):
1. Each `AIMessageChunk` has a `.content` string fragment (e.g., `"Hello"`, `" world"`, `"!"`)
2. Chunks are accumulated via `+` operator
3. The Rich `Live` display updates with the growing markdown text
4. User sees text appear word-by-word in real-time
5. When the stream ends, `full_message.tool_calls` is empty

### Tool call responses
When the LLM generates a tool call:
1. The LLM may first emit some text content chunks (e.g., "I'll read that file for you.")
2. Then it emits chunks with `.tool_call_chunks` containing partial JSON fragments
3. LangChain's `AIMessageChunk.__add__` merges these fragments automatically
4. During the tool-call-generation phase, `.content` may stop updating — that's fine
5. When the stream ends, `full_message.tool_calls` contains the complete parsed tool calls

### Mixed responses
Some LLMs emit text AND tool calls in the same response. The streaming handles this correctly because:
- Text chunks update the display
- Tool call chunks are accumulated silently
- The final message has both `.content` and `.tool_calls`

---

## Display Functions

### `display_tool_call(name: str, args: dict)`

Shows what tool the agent is about to call:

```python
from rich.panel import Panel
from rich.syntax import Syntax
import json

def display_tool_call(name: str, args: dict):
    args_str = json.dumps(args, indent=2)
    panel = Panel(
        Syntax(args_str, "json", theme="monokai"),
        title=f"🔧 {name}",
        border_style="blue",
    )
    console.print(panel)
```

### `display_tool_result(name: str, result: str)`

Shows the result of a tool call:

```python
def display_tool_result(name: str, result: str):
    panel = Panel(
        result,
        title=f"📋 Result: {name}",
        border_style="dim",
        padding=(0, 1),
    )
    console.print(panel)
```

---

## Rich Live Display Details

### Refresh rate
`refresh_per_second=12` — smooth enough to feel real-time, low enough to avoid excessive terminal redraws.

### Markdown rendering
Using `rich.markdown.Markdown` means:
- Code blocks get syntax highlighting
- Headers, bold, italic, lists render properly
- Links are displayed
- The display looks polished even during streaming

### Terminal width
Rich automatically handles terminal width. Markdown wraps to the current terminal size.

---

## Edge Cases

### Empty response
If the LLM returns an empty response (no content, no tool calls):
- `full_message` will have empty content
- Return `AIMessage(content="", tool_calls=[])`
- The agent loop will break (no tool calls) and display nothing — which is fine

### Very fast responses
If the response comes back in a single chunk (e.g., from a fast model or short response):
- The `Live` display still works correctly, just updates once
- No visible "streaming" effect, but functionally identical

### Ctrl+C during streaming
If the user presses Ctrl+C while streaming:
- The `async for` loop should be interrupted
- The `Live` context manager cleans up the terminal
- Return whatever was accumulated so far (partial response)
- The agent loop can handle a partial `AIMessage` gracefully
