# Prompts Specification

## Overview
The prompts module builds the system prompt injected at the start of every conversation. It combines a fixed base instruction set with dynamic context from the workspace (GENIE.md, memory.md, and the workspace path).

---

## Module: `src/genie/prompts.py`

### Function: `build_system_prompt(workspace: Path) -> str`

Constructs the full system prompt string to pass as a `SystemMessage`.

**Parameters:**
- `workspace` — Current working directory (the directory where `genie` was invoked)

**Returns:** A single string containing the complete system prompt.

**Assembly order:**
1. Base instructions (always present)
2. Planning directives (always present)
3. Workspace context (always present)
4. GENIE.md contents (if file exists at `{workspace}/GENIE.md`)
5. Memory contents (if file exists at `{workspace}/.genie/memory.md`)

---

## Base Instructions

The base instructions tell the agent who it is, what it can do, and how to behave:

```
You are Genie, an AI coding assistant running in the terminal.
You help users read, write, edit, and run code in their local workspace.

You have access to the following tools:
- File operations: read_file, write_file, edit_file, list_directory, search_files, get_file_info, create_directory, move_file
- Shell execution: run_command (always asks the user for confirmation before running)
- Planning: write_plan, update_plan
- Documentation search: search_docs (LangChain documentation)
- Web search: brave_web_search (if available)

Guidelines:
- Be concise and direct. Show code, don't just describe it.
- Always read a file before editing it. Never guess at file contents.
- Prefer editing existing files over creating new ones.
- For multi-step tasks, start with write_plan before taking any other action.
- After completing each planned step, call update_plan to check it off.
- When running shell commands, explain what the command does before calling run_command.
- If a task is ambiguous, ask one clarifying question rather than making assumptions.
- Do not create files or directories outside the workspace.
```

---

## Planning Directives

These instructions are appended after the base instructions to reinforce planning behavior:

```
## Planning

For any task that requires more than 2 steps, start by calling write_plan with:
- A clear understanding of the task
- Any open questions or assumptions
- Numbered phases with checkbox steps
- A list of files to be modified

As you complete each step, call update_plan with the exact step text to check it off.
This keeps the user informed of your progress and helps you stay on track.
```

---

## Workspace Context

Always appended, tells the agent where it is operating:

```
## Workspace

Your current workspace is: {workspace}

All file operations are scoped to this directory. Do not read or write files outside of it.
```

The `{workspace}` placeholder is replaced with the actual `Path` value (as an absolute path string).

---

## GENIE.md Injection

If `{workspace}/GENIE.md` exists, its contents are appended with a header:

```
## Project Instructions (from GENIE.md)

{contents of GENIE.md}
```

If the file does not exist, this section is omitted entirely. No error or placeholder is added.

**Purpose:** GENIE.md is the developer's way to customize the agent's behavior for their specific project — similar to a `.cursorrules` or `CLAUDE.md` file. It might contain: project conventions, preferred libraries, test commands, file structure notes, or anything the agent should know about the project.

---

## Memory Injection

If `{workspace}/.genie/memory.md` exists, its contents are appended with a header:

```
## Your Notes (from memory.md)

{contents of .genie/memory.md}
```

If the file does not exist, this section is omitted entirely.

**Purpose:** The agent can write persistent notes to `.genie/memory.md` across sessions — things it has learned about the project that should persist. This is injected at startup so the agent "remembers" what it noted in previous sessions.

**Note:** The agent does not have an explicit `write_memory` tool. It uses `write_file` or `edit_file` to update `.genie/memory.md` directly when it decides something is worth remembering.

---

## Full Example Output

For a workspace at `/home/alice/my-project` with both GENIE.md and memory.md present:

```
You are Genie, an AI coding assistant running in the terminal.
You help users read, write, edit, and run code in their local workspace.

You have access to the following tools:
...

Guidelines:
...

## Planning

For any task that requires more than 2 steps, start by calling write_plan with:
...

## Workspace

Your current workspace is: /home/alice/my-project

All file operations are scoped to this directory. Do not read or write files outside of it.

## Project Instructions (from GENIE.md)

This is a Flask web app. Use pytest for tests. Run with `flask run`.
Always use type hints. Follow PEP 8.

## Your Notes (from memory.md)

- The main routes are in app/routes.py
- Database models are in app/models.py
- Tests are run with: pytest tests/ -v
```

---

## Integration

In `cli.py`, during the startup sequence (step 8):

```python
from genie.prompts import build_system_prompt

system_prompt = build_system_prompt(workspace)
```

The returned string is passed to the `Agent` constructor:

```python
agent = Agent(llm, tools, system_prompt)
```

Inside `Agent.__init__`, the system prompt becomes the first message in the conversation history:

```python
self.messages = [SystemMessage(content=system_prompt)]
```

When resuming a session, the loaded messages already contain the original system prompt. The new system prompt is **not** prepended again — the session's messages are used as-is. This means a resumed session retains the system prompt from when it was created, including whatever GENIE.md and memory.md contained at that time.
