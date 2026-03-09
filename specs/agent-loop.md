# Agent Loop Specification

## Overview
The agent loop is the core of the entire system. It implements the send-messages → check-for-tool-calls → execute-tools → repeat cycle that makes the LLM an autonomous agent. This is the most important file in the project and should be commented thoroughly.

---

## Module: `src/genie/agent.py`

### Class: `Agent`

#### Constructor

```python
Agent(llm: BaseChatModel, tools: list[BaseTool], system_prompt: str)
```

- `llm` — A LangChain chat model instance (from `create_llm()`)
- `tools` — Flat list of all available tools (local + MCP)
- `system_prompt` — Fully assembled system prompt string

**Initialization steps:**
1. Bind tools to the LLM: `self.llm = llm.bind_tools(tools)`
2. Build a name→tool lookup dict: `self.tools = {t.name: t for t in tools}`
3. Initialize messages list with the system prompt: `self.messages = [SystemMessage(content=system_prompt)]`

#### Method: `async run(user_input: str) -> None`

The main agent loop. Called once per user message from the REPL.

**State Machine:**

```
                    ┌─────────────────────┐
                    │  Append HumanMessage │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
              ┌────▶│  Stream LLM Response │
              │     └──────────┬──────────┘
              │                │
              │                ▼
              │     ┌─────────────────────┐
              │     │  Has tool_calls?    │
              │     └──────┬───────┬──────┘
              │            │       │
              │           Yes      No
              │            │       │
              │            ▼       ▼
              │     ┌────────┐  ┌──────────┐
              │     │Execute │  │  Done —   │
              └─────│ Tools  │  │  Return   │
                    └────────┘  └──────────┘
```

**Detailed behavior:**

1. **Append user message:** `self.messages.append(HumanMessage(content=user_input))`

2. **Enter loop:** `while True:`

3. **Stream LLM response:** Call `stream_response(self.llm, self.messages)` which:
   - Sends the full message history + tool schemas to the LLM
   - Streams tokens to the terminal in real-time via Rich
   - Returns the complete `AIMessage` when the stream finishes

4. **Append AI message:** `self.messages.append(ai_message)`

5. **Check for tool calls:** If `ai_message.tool_calls` is empty, `break` — the response is final.

6. **Execute each tool call:** For each tool call in `ai_message.tool_calls`:
   - Extract `name`, `args`, and `id` from the tool call dict
   - Display the tool call to the user (Rich panel showing tool name and arguments)
   - Execute the tool with a spinner: `result = await self.tools[name].ainvoke(args)`
   - Truncate the result to ~2000 characters if needed
   - Display the (truncated) result to the user
   - Append a `ToolMessage(content=result, tool_call_id=id)` to the messages list

7. **Loop back:** After all tool calls are executed, go back to step 3 to send the updated messages (now including tool results) to the LLM.

---

## Message Types and Their Roles

The messages list is the core state of a conversation. It uses LangChain's message types:

| Type | Role | When Added |
|------|------|------------|
| `SystemMessage` | System prompt with instructions | Once at initialization |
| `HumanMessage` | User's natural language input | Once per user turn |
| `AIMessage` | LLM's response (may include text and/or tool_calls) | After each LLM call |
| `ToolMessage` | Result of executing a tool (linked by tool_call_id) | After each tool execution |

**Message ordering contract:**
- The list always starts with a `SystemMessage`
- `HumanMessage` and `AIMessage` alternate (with possible `ToolMessage` sequences between)
- Every `AIMessage` with `tool_calls` must be followed by one `ToolMessage` per tool call, each with a matching `tool_call_id`
- The LLM is called again after all `ToolMessage`s for a given `AIMessage` are appended

---

## Tool Call Dispatch

Tool calls from the LLM arrive as a list of dicts in `ai_message.tool_calls`:

```python
[
    {
        "name": "read_file",        # Tool name (matches registry key)
        "args": {"path": "main.py"},  # Arguments as a dict
        "id": "call_abc123"          # Unique ID linking to ToolMessage
    }
]
```

**Dispatch rules:**
1. Look up the tool by `name` in `self.tools` dict
2. If the tool is not found, return an error string as the tool result (don't crash)
3. Call `tool.ainvoke(args)` — this works for both local `@tool` functions and MCP tools
4. Wrap the call in a try/except to catch tool execution errors gracefully
5. Convert the result to a string and truncate if needed

---

## Truncation Rules

Tool results can be very long (e.g., reading a large file, running a command with verbose output). To prevent context window bloat:

- **Max length:** ~2000 characters
- **Truncation method:** Keep the first 2000 characters, append `"\n\n... [truncated — {original_length} total characters]"`
- **Applied to:** All tool results before appending as `ToolMessage`
- **Not applied to:** LLM text responses (those are shown in full)

---

## Error Handling

### Tool not found
If the LLM calls a tool name that doesn't exist in the registry:
```python
result = f"Error: Unknown tool '{name}'. Available tools: {', '.join(self.tools.keys())}"
```
Append this as a normal `ToolMessage` so the LLM can self-correct.

### Tool execution error
If a tool raises an exception during execution:
```python
try:
    result = await tool.ainvoke(args)
except Exception as e:
    result = f"Error executing {name}: {type(e).__name__}: {e}"
```
Again, append as a normal `ToolMessage`. The LLM often recovers gracefully from tool errors.

### LLM API error
If the LLM call itself fails (network error, rate limit, etc.):
- Display the error to the user via Rich
- Do NOT append anything to the messages list (the failed call produced no valid message)
- Return control to the REPL so the user can retry or adjust

### Maximum iterations
To prevent infinite tool-call loops, enforce a maximum number of iterations per `run()` call:
- **Default:** 25 iterations (each iteration = one LLM call)
- If the limit is reached, display a warning and break out of the loop
- The conversation state is preserved so the user can continue

---

## Accessing Conversation History

The `Agent` class exposes its `messages` list for:
- **Session saving:** `session.py` serializes `agent.messages` to JSON
- **Session resuming:** `agent.messages` is replaced with the loaded list
- **Context inspection:** The REPL can check message count for display purposes

---

## Example Interaction Trace

User types: "Create a hello.py file that prints hello world"

```
messages = [
    SystemMessage(content="You are Genie..."),
    HumanMessage(content="Create a hello.py file that prints hello world"),
]

# LLM call #1 → returns AIMessage with tool_calls
messages.append(AIMessage(
    content="I'll create that file for you.",
    tool_calls=[{"name": "write_file", "args": {"path": "hello.py", "content": "print('hello world')"}, "id": "call_1"}]
))

# Execute write_file tool → get result
messages.append(ToolMessage(content="File written successfully: hello.py", tool_call_id="call_1"))

# LLM call #2 → returns AIMessage with no tool_calls
messages.append(AIMessage(content="Done! I've created hello.py with a simple hello world print statement."))

# Loop exits, response displayed to user
```
