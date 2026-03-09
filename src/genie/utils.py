# src/genie/utils.py
# Shared utility functions used across multiple modules.
# Kept small — only things genuinely needed in more than one place.

from pathlib import Path


def extract_text(content) -> str:
    """Extract a plain string from LangChain message content.

    LangChain (especially with Anthropic) sometimes returns content as a list
    of typed blocks rather than a bare string:
        [{'type': 'text', 'text': 'Hello!'}, {'type': 'tool_use', ...}]

    Calling str() on that list produces an ugly Python repr. This function
    pulls out only the 'text' blocks and joins them, falling back to str()
    for anything unexpected.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


def truncate(text: str, max_chars: int = 2000) -> str:
    """Truncate a string to max_chars, appending a note about the original length.

    Used to keep tool results from blowing up the LLM's context window.
    The truncation note tells the LLM how much was cut so it can ask for more
    if it needs it.

    Example:
        truncate("x" * 5000)
        → "xxxx...xxxx\n\n... [truncated — 5000 total characters]"
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n\n... [truncated — {len(text)} total characters]"


def ensure_workspace_dirs(workspace: Path) -> None:
    """Create the .genie/ directory structure inside the workspace if it doesn't exist.

    Called at startup in cli.py to guarantee the dirs are present before any
    session saving or plan writing happens.

    Creates:
        {workspace}/.genie/
        {workspace}/.genie/sessions/
    """
    (workspace / ".genie").mkdir(exist_ok=True)
    (workspace / ".genie" / "sessions").mkdir(exist_ok=True)


def add_to_gitignore(workspace: Path, entry: str) -> None:
    """Add an entry to {workspace}/.gitignore if it isn't already there.

    Called at startup to ensure .genie/ is always gitignored, regardless of
    whether the user initialized the repo with a gitignore.

    Does nothing if the workspace has no .gitignore (no file is created).
    """
    gitignore = workspace / ".gitignore"
    if not gitignore.exists():
        return

    content = gitignore.read_text()
    # Check for exact line match so we don't add duplicates
    lines = content.splitlines()
    if entry not in lines:
        # Append with a trailing newline for clean diffs
        separator = "\n" if content and not content.endswith("\n") else ""
        gitignore.write_text(content + separator + entry + "\n")
