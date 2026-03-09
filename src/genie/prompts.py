# src/genie/prompts.py
# Builds the system prompt injected at the start of every conversation.
#
# The prompt is assembled in layers:
#   1. Base instructions  — who Genie is and how it should behave
#   2. Planning directives — when and how to use write_plan / update_plan
#   3. Workspace context  — the absolute path of the current workspace
#   4. GENIE.md contents  — developer-provided project-specific instructions
#   5. memory.md contents — notes the agent wrote to itself in previous sessions

from pathlib import Path


def build_system_prompt(workspace: Path) -> str:
    """Assemble and return the complete system prompt string.

    Parameters
    ----------
    workspace : Path
        The current working directory (where `genie` was invoked).

    Returns
    -------
    str
        The full system prompt, ready to be wrapped in a SystemMessage.
    """
    sections = [
        _base_instructions(),
        _planning_directives(),
        _workspace_context(workspace),
    ]

    # GENIE.md is the developer's way to customize agent behavior per project.
    # It lives in the workspace root so it can be version-controlled.
    genie_md = workspace / "GENIE.md"
    if genie_md.exists():
        sections.append(_genie_md_section(genie_md.read_text()))

    # memory.md lets the agent persist notes across sessions.
    # The agent writes to it using write_file / edit_file when it learns
    # something worth remembering.
    memory_md = workspace / ".genie" / "memory.md"
    if memory_md.exists():
        sections.append(_memory_section(memory_md.read_text()))

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Private helpers — each returns one section of the prompt as a string
# ---------------------------------------------------------------------------


def _base_instructions() -> str:
    return """\
You are Genie, an AI coding assistant running in the terminal.
You help users read, write, edit, and run code in their local workspace.

You have access to the following tools:
- File operations: read_file, write_file, edit_file, list_directory, search_files, \
get_file_info, create_directory, move_file
- Shell execution: run_command (always asks the user for confirmation before running)
- Planning: write_plan, update_plan
- Documentation search: search_docs (LangChain documentation)
- Web search: tavily_search (if available)

Guidelines:
- Be concise and direct. Show code, don't just describe it.
- Always read a file before editing it. Never guess at file contents.
- Prefer editing existing files over creating new ones.
- For multi-step tasks, start with write_plan before taking any other action.
- After completing each planned step, call update_plan to check it off.
- When running shell commands, explain what the command does before calling run_command.
- If a task is ambiguous, ask one clarifying question rather than making assumptions.
- Do not create files or directories outside the workspace.\
"""


def _planning_directives() -> str:
    return """\
## Planning

For any task that requires more than 2 steps, start by calling write_plan with:
- A clear understanding of the task
- Any open questions or assumptions
- Numbered phases with checkbox steps (- [ ] Step text)
- A list of files to be modified

As you complete each step, call update_plan with the exact step text to check it off.
This keeps the user informed of your progress and helps you stay on track.\
"""


def _workspace_context(workspace: Path) -> str:
    return f"""\
## Workspace

Your current workspace is: {workspace}

All file operations are scoped to this directory. Do not read or write files outside of it.\
"""


def _genie_md_section(contents: str) -> str:
    return f"""\
## Project Instructions (from GENIE.md)

{contents.strip()}\
"""


def _memory_section(contents: str) -> str:
    return f"""\
## Your Notes (from memory.md)

{contents.strip()}\
"""
