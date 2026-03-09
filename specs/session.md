# Session Management Specification

## Overview
Sessions persist conversation history across restarts. After every exchange, the current conversation is saved to a JSON file. On startup, the user can resume the most recent session or start fresh.

---

## Module: `src/genie/session.py`

### Storage Location

```
{workspace}/.genie/sessions/
```

Each session is a single JSON file named by timestamp and a short task summary:
```
.genie/sessions/
├── 2026-03-08T14-30-00_create-hello-py.json
├── 2026-03-08T16-45-22_fix-bug-in-auth.json
└── 2026-03-09T09-00-15_refactor-database.json
```

### File Naming Convention
```
{ISO-timestamp}_{slug}.json
```
- Timestamp: `YYYY-MM-DDTHH-MM-SS` (colons replaced with hyphens for filesystem compatibility)
- Slug: First 5 words of the first user message, lowercased, joined with hyphens, max 50 chars
- Example: `2026-03-08T14-30-00_create-a-hello-world-file.json`

---

## Session JSON Schema

```json
{
  "session_id": "2026-03-08T14-30-00",
  "created_at": "2026-03-08T14:30:00",
  "updated_at": "2026-03-08T14:35:22",
  "messages": [
    {
      "role": "system",
      "content": "You are Genie..."
    },
    {
      "role": "human",
      "content": "Create a hello.py file"
    },
    {
      "role": "ai",
      "content": "I'll create that file for you.",
      "tool_calls": [
        {
          "name": "write_file",
          "args": {"path": "hello.py", "content": "print('hello')"},
          "id": "call_abc123"
        }
      ]
    },
    {
      "role": "tool",
      "content": "File written successfully",
      "tool_call_id": "call_abc123"
    },
    {
      "role": "ai",
      "content": "Done! I've created hello.py."
    }
  ]
}
```

### Message Serialization

Each LangChain message type maps to a JSON role:

| LangChain Type | JSON `role` | Extra Fields |
|----------------|-------------|-------------|
| `SystemMessage` | `"system"` | — |
| `HumanMessage` | `"human"` | — |
| `AIMessage` | `"ai"` | `tool_calls` (list, optional) |
| `ToolMessage` | `"tool"` | `tool_call_id` (string) |

---

## Functions

### `save_session(messages: list[BaseMessage], workspace: Path, session_path: Path | None = None) -> Path`

Saves the current conversation to a JSON file.

**Parameters:**
- `messages` — Full conversation history from `agent.messages`
- `workspace` — Current workspace directory
- `session_path` — If provided, overwrite this existing session file. If `None`, generate a new filename.

**Behavior:**
1. Determine the session filename:
   - If `session_path` is provided (i.e., we are continuing an existing session), overwrite it
   - If `session_path` is `None` (new session): generate filename from current timestamp + slug of the first `HumanMessage` content
2. Serialize each message to the JSON schema above
3. Write to `.genie/sessions/{filename}`
4. Return the path to the saved file (caller stores this as `current_session_path` and passes it on subsequent saves)

**Called:** After every user→agent exchange in the REPL. The REPL tracks `current_session_path` and passes it on each call after the first save:
```python
current_session_path = None
# ... after agent.run():
current_session_path = save_session(agent.messages, workspace, current_session_path)
```

### `load_session(path: Path) -> list[BaseMessage]`

Loads a session from a JSON file and reconstructs LangChain message objects.

**Behavior:**
1. Read and parse the JSON file
2. For each message in the `messages` array, construct the appropriate LangChain message type:
   - `"system"` → `SystemMessage(content=...)`
   - `"human"` → `HumanMessage(content=...)`
   - `"ai"` → `AIMessage(content=..., tool_calls=...)` (include tool_calls if present)
   - `"tool"` → `ToolMessage(content=..., tool_call_id=...)`
3. Return the list of message objects

### `list_sessions(workspace: Path) -> list[dict]`

Lists all available sessions, sorted by most recent first.

**Behavior:**
1. Scan `.genie/sessions/` for `*.json` files
2. Parse each file's metadata (session_id, created_at, first user message preview)
3. Sort by `updated_at` descending (most recent first)
4. Return list of dicts: `[{"path": Path, "timestamp": str, "preview": str}, ...]`

### `offer_resume(workspace: Path) -> list[BaseMessage] | None`

On startup, offers the user a choice to resume a previous session or start fresh.

**Behavior:**
1. Call `list_sessions(workspace)`
2. If no sessions exist, return `None` (start fresh)
3. Display the 5 most recent sessions:
   ```
   Recent sessions:
   1. [2026-03-08 14:30] Create a hello world file
   2. [2026-03-08 12:15] Fix authentication bug
   3. [2026-03-07 16:00] Refactor database module
   N. Start new session
   ```
4. Prompt user to pick one (number) or start new
5. If resume: call `load_session()` and return the messages list
6. If new: return `None`

---

## Integration with Agent

In `cli.py`:

```python
# On startup
resumed_messages = offer_resume(workspace)

# Create agent
agent = Agent(llm, tools, system_prompt)

# If resuming, replace the messages list
if resumed_messages:
    agent.messages = resumed_messages

# After each exchange in the REPL
await agent.run(user_input)
save_session(agent.messages, workspace)
```

---

## Edge Cases

- **Empty session:** If a session file has only the system message (user started but never typed anything), skip it in the listing.
- **Corrupted JSON:** If a session file can't be parsed, log a warning and skip it. Don't crash.
- **Large sessions:** No explicit limit on session size. If context window becomes an issue, that's the LLM's problem — the session file stores everything faithfully.
