# src/genie/session.py
# Session management: save and load conversation history as JSON files.
#
# After every user→agent exchange, the full conversation is saved to a JSON
# file in {workspace}/.genie/sessions/. On startup, the user can resume any
# recent session or start fresh.
#
# File naming: {ISO-timestamp}_{slug}.json
#   e.g. 2026-03-08T14-30-00_create-a-hello-world-file.json
#
# Spec reference: specs/session.md

import json
import re
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from rich.console import Console

console = Console()


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _serialize_message(message: BaseMessage) -> dict:
    """Convert a LangChain message object to a JSON-serializable dict."""
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": message.content}

    elif isinstance(message, HumanMessage):
        return {"role": "human", "content": message.content}

    elif isinstance(message, AIMessage):
        data: dict = {"role": "ai", "content": message.content}
        if message.tool_calls:
            data["tool_calls"] = message.tool_calls
        return data

    elif isinstance(message, ToolMessage):
        return {
            "role": "tool",
            "content": message.content,
            "tool_call_id": message.tool_call_id,
        }

    # Fallback: shouldn't happen with our four message types
    return {"role": "unknown", "content": str(message.content)}


def _deserialize_message(data: dict) -> BaseMessage:
    """Reconstruct a LangChain message object from a JSON dict."""
    role = data["role"]
    content = data.get("content", "")

    if role == "system":
        return SystemMessage(content=content)
    elif role == "human":
        return HumanMessage(content=content)
    elif role == "ai":
        return AIMessage(content=content, tool_calls=data.get("tool_calls", []))
    elif role == "tool":
        return ToolMessage(content=content, tool_call_id=data["tool_call_id"])

    # Fallback
    return HumanMessage(content=content)


# ---------------------------------------------------------------------------
# File naming
# ---------------------------------------------------------------------------


def _make_slug(messages: list[BaseMessage]) -> str:
    """Generate a short slug from the first HumanMessage for use in the filename.

    Example: "Create a hello world file" → "create-a-hello-world"
    """
    for msg in messages:
        if isinstance(msg, HumanMessage):
            # Take first 5 words, lowercase, join with hyphens
            words = re.sub(r"[^a-zA-Z0-9\s]", "", msg.content).split()
            slug = "-".join(w.lower() for w in words[:5])
            return slug[:50]  # cap at 50 chars for filesystem safety
    return "session"


def _make_filename(messages: list[BaseMessage]) -> str:
    """Build the session filename from the current timestamp and message slug."""
    ts = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    slug = _make_slug(messages)
    return f"{ts}_{slug}.json"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def save_session(
    messages: list[BaseMessage],
    workspace: Path,
    session_path: Path | None = None,
) -> Path:
    """Save the current conversation to a JSON file in .genie/sessions/.

    Parameters
    ----------
    messages : list[BaseMessage]
        Full conversation history from agent.messages.
    workspace : Path
        Current workspace directory.
    session_path : Path | None
        If provided, overwrite this existing session file (continuing a session).
        If None, generate a new filename from the current timestamp + slug.

    Returns
    -------
    Path
        Path to the saved file. The caller should store this and pass it back
        on subsequent saves so the same file is updated, not a new one created.

        Usage in the REPL:
            current_session_path = None
            # ... after agent.run():
            current_session_path = save_session(agent.messages, workspace, current_session_path)
    """
    sessions_dir = workspace / ".genie" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)

    # Determine path: reuse existing file or generate a new one
    if session_path is None:
        path = sessions_dir / _make_filename(messages)
    else:
        path = session_path

    now = datetime.now().isoformat()

    # Extract session_id from filename (the timestamp part before the first underscore,
    # with hyphens restored to colons for the time portion)
    session_id = path.stem.split("_")[0]

    data = {
        "session_id": session_id,
        "created_at": now if session_path is None else _read_created_at(path, now),
        "updated_at": now,
        "messages": [_serialize_message(m) for m in messages],
    }

    path.write_text(json.dumps(data, indent=2))
    return path


def _read_created_at(path: Path, fallback: str) -> str:
    """Read created_at from an existing session file, fall back if unreadable."""
    try:
        return json.loads(path.read_text()).get("created_at", fallback)
    except Exception:
        return fallback


def load_session(path: Path) -> list[BaseMessage]:
    """Load a session from a JSON file and reconstruct LangChain message objects.

    Parameters
    ----------
    path : Path
        Path to a session JSON file.

    Returns
    -------
    list[BaseMessage]
        Reconstructed conversation history, ready to assign to agent.messages.
    """
    data = json.loads(path.read_text())
    return [_deserialize_message(m) for m in data["messages"]]


def list_sessions(workspace: Path) -> list[dict]:
    """List all sessions sorted by most recent first.

    Skips sessions with no HumanMessage (user never sent a message) and skips
    corrupt JSON files without crashing.

    Returns
    -------
    list[dict]
        Each entry: {"path": Path, "timestamp": str, "preview": str}
    """
    sessions_dir = workspace / ".genie" / "sessions"
    if not sessions_dir.exists():
        return []

    sessions = []
    for json_file in sessions_dir.glob("*.json"):
        try:
            data = json.loads(json_file.read_text())
            messages = data.get("messages", [])

            # Skip sessions with no human messages
            human_messages = [m for m in messages if m.get("role") == "human"]
            if not human_messages:
                continue

            # Use the first human message as the preview
            preview = human_messages[0].get("content", "")[:60]
            updated_at = data.get("updated_at", "")

            sessions.append({
                "path": json_file,
                "timestamp": updated_at,
                "preview": preview,
            })
        except Exception:
            # Corrupted or unreadable file — log and skip
            console.print(f"[dim]Warning: could not read session file {json_file.name}[/dim]")
            continue

    # Sort by updated_at descending (most recent first)
    sessions.sort(key=lambda s: s["timestamp"], reverse=True)
    return sessions


def offer_resume(workspace: Path) -> list[BaseMessage] | None:
    """On startup, offer the user a choice to resume a previous session.

    Parameters
    ----------
    workspace : Path
        Current workspace directory.

    Returns
    -------
    list[BaseMessage] | None
        The loaded messages if the user chose to resume, or None to start fresh.
    """
    sessions = list_sessions(workspace)

    if not sessions:
        return None

    # Show the 5 most recent sessions
    recent = sessions[:5]
    console.print("\n[bold]Recent sessions:[/bold]")
    for i, s in enumerate(recent, 1):
        # Format timestamp: "2026-03-08T14:30:00" → "2026-03-08 14:30"
        ts = s["timestamp"][:16].replace("T", " ")
        console.print(f"  [bold]{i}.[/bold] [{ts}] {s['preview']}")
    console.print(f"  [bold]N.[/bold] Start new session\n")

    try:
        choice = input("Resume session (number or N): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None

    if choice.upper() == "N" or not choice:
        return None

    try:
        idx = int(choice) - 1
        if 0 <= idx < len(recent):
            return load_session(recent[idx]["path"])
    except (ValueError, IndexError):
        pass

    return None
