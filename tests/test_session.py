"""
tests/test_session.py

Tests for session management (src/genie/session.py).

Covers:
- save_session: creates file in .genie/sessions/ on first call
- save_session: overwrites existing file on subsequent calls (via session_path)
- save_session: file naming from timestamp + first user message slug
- load_session: reconstructs correct LangChain message types
- load_session: handles AIMessage with tool_calls
- load_session: handles ToolMessage with tool_call_id
- list_sessions: returns sessions sorted by most recent first
- list_sessions: skips sessions with no human messages (system-only)
- list_sessions: skips corrupt JSON files without crashing
- offer_resume: returns None when no sessions exist
- Message serialization round-trip: save then load gives back equivalent messages
"""

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_basic_messages():
    """Return a minimal conversation: SystemMessage + HumanMessage + AIMessage."""
    return [
        SystemMessage(content="You are Genie."),
        HumanMessage(content="Create a hello.py file"),
        AIMessage(content="I'll create that file for you."),
    ]


def make_tool_call_messages():
    """Return messages that include a tool call and tool result."""
    return [
        SystemMessage(content="You are Genie."),
        HumanMessage(content="Read main.py"),
        AIMessage(
            content="I'll read it.",
            tool_calls=[{"name": "read_file", "args": {"path": "main.py"}, "id": "call_1"}],
        ),
        ToolMessage(content="def main(): pass", tool_call_id="call_1"),
        AIMessage(content="Here is the content."),
    ]


# ---------------------------------------------------------------------------
# save_session
# ---------------------------------------------------------------------------


class TestSaveSession:
    """Tests for save_session()."""

    def test_creates_sessions_dir_and_file(self, tmp_path):
        """save_session creates .genie/sessions/ and writes a JSON file."""
        messages = make_basic_messages()

        from genie.session import save_session

        path = save_session(messages, workspace=tmp_path)

        assert path.exists()
        assert path.suffix == ".json"
        assert path.parent == tmp_path / ".genie" / "sessions"

    def test_file_name_includes_timestamp_and_slug(self, tmp_path):
        """Filename uses ISO timestamp and first-user-message slug."""
        messages = make_basic_messages()
        fixed_time = datetime(2026, 3, 8, 14, 30, 0)

        from genie.session import save_session

        with patch("genie.session.datetime") as mock_dt:
            mock_dt.now.return_value = fixed_time
            mock_dt.fromisoformat = datetime.fromisoformat
            path = save_session(messages, workspace=tmp_path)

        assert "2026-03-08T14-30-00" in path.name
        assert "create" in path.name  # slug from "Create a hello.py file"

    def test_overwrites_existing_file_when_path_provided(self, tmp_path):
        """When session_path is provided, save_session overwrites that file."""
        sessions_dir = tmp_path / ".genie" / "sessions"
        sessions_dir.mkdir(parents=True)
        existing = sessions_dir / "2026-03-08T12-00-00_test.json"
        existing.write_text("{}")

        messages = make_basic_messages()

        from genie.session import save_session

        returned_path = save_session(messages, workspace=tmp_path, session_path=existing)

        assert returned_path == existing
        data = json.loads(existing.read_text())
        assert "messages" in data

    def test_returns_path_to_saved_file(self, tmp_path):
        """save_session returns the Path of the file it wrote."""
        messages = make_basic_messages()

        from genie.session import save_session

        path = save_session(messages, workspace=tmp_path)

        assert isinstance(path, Path)
        assert path.exists()

    def test_saved_json_contains_correct_structure(self, tmp_path):
        """Saved JSON has session_id, created_at, updated_at, and messages fields."""
        messages = make_basic_messages()

        from genie.session import save_session

        path = save_session(messages, workspace=tmp_path)
        data = json.loads(path.read_text())

        assert "session_id" in data
        assert "created_at" in data
        assert "updated_at" in data
        assert "messages" in data
        assert isinstance(data["messages"], list)


# ---------------------------------------------------------------------------
# Message serialization
# ---------------------------------------------------------------------------


class TestMessageSerialization:
    """Tests for the JSON schema produced by save_session."""

    def _save_and_load_raw(self, messages, tmp_path):
        """Save messages and return the raw JSON dict."""
        from genie.session import save_session

        path = save_session(messages, workspace=tmp_path)
        return json.loads(path.read_text())

    def test_system_message_serialized_correctly(self, tmp_path):
        """SystemMessage serializes to role='system'."""
        messages = [SystemMessage(content="sys"), HumanMessage(content="hi")]
        data = self._save_and_load_raw(messages, tmp_path)

        system_msgs = [m for m in data["messages"] if m["role"] == "system"]
        assert len(system_msgs) == 1
        assert system_msgs[0]["content"] == "sys"

    def test_human_message_serialized_correctly(self, tmp_path):
        """HumanMessage serializes to role='human'."""
        messages = [SystemMessage(content="sys"), HumanMessage(content="hello")]
        data = self._save_and_load_raw(messages, tmp_path)

        human_msgs = [m for m in data["messages"] if m["role"] == "human"]
        assert len(human_msgs) == 1
        assert human_msgs[0]["content"] == "hello"

    def test_ai_message_with_tool_calls_serialized(self, tmp_path):
        """AIMessage with tool_calls serializes tool_calls list."""
        messages = make_tool_call_messages()
        data = self._save_and_load_raw(messages, tmp_path)

        ai_with_tools = [m for m in data["messages"] if m["role"] == "ai" and m.get("tool_calls")]
        assert len(ai_with_tools) == 1
        tc = ai_with_tools[0]["tool_calls"][0]
        assert tc["name"] == "read_file"
        assert tc["id"] == "call_1"

    def test_tool_message_serialized_with_tool_call_id(self, tmp_path):
        """ToolMessage serializes to role='tool' with tool_call_id."""
        messages = make_tool_call_messages()
        data = self._save_and_load_raw(messages, tmp_path)

        tool_msgs = [m for m in data["messages"] if m["role"] == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["tool_call_id"] == "call_1"
        assert tool_msgs[0]["content"] == "def main(): pass"


# ---------------------------------------------------------------------------
# load_session
# ---------------------------------------------------------------------------


class TestLoadSession:
    """Tests for load_session()."""

    def _make_session_file(self, tmp_path, messages_data, extra_fields=None):
        """Write a minimal session JSON file and return its path."""
        sessions_dir = tmp_path / ".genie" / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        path = sessions_dir / "2026-03-08T10-00-00_test.json"
        data = {
            "session_id": "2026-03-08T10-00-00",
            "created_at": "2026-03-08T10:00:00",
            "updated_at": "2026-03-08T10:01:00",
            "messages": messages_data,
            **(extra_fields or {}),
        }
        path.write_text(json.dumps(data))
        return path

    def test_round_trip_basic_messages(self, tmp_path):
        """Messages saved with save_session can be loaded back as equivalent objects."""
        original = make_basic_messages()

        from genie.session import load_session, save_session

        path = save_session(original, workspace=tmp_path)
        loaded = load_session(path)

        assert len(loaded) == len(original)
        for orig, load in zip(original, loaded):
            assert type(orig) == type(load)
            assert orig.content == load.content

    def test_loads_system_message(self, tmp_path):
        """load_session reconstructs SystemMessage from role='system'."""
        path = self._make_session_file(
            tmp_path, [{"role": "system", "content": "You are Genie."}]
        )

        from genie.session import load_session

        messages = load_session(path)

        assert len(messages) == 1
        assert isinstance(messages[0], SystemMessage)
        assert messages[0].content == "You are Genie."

    def test_loads_human_message(self, tmp_path):
        """load_session reconstructs HumanMessage from role='human'."""
        path = self._make_session_file(
            tmp_path,
            [
                {"role": "system", "content": "sys"},
                {"role": "human", "content": "hello"},
            ],
        )

        from genie.session import load_session

        messages = load_session(path)

        assert isinstance(messages[1], HumanMessage)
        assert messages[1].content == "hello"

    def test_loads_ai_message_with_tool_calls(self, tmp_path):
        """load_session reconstructs AIMessage with tool_calls intact."""
        path = self._make_session_file(
            tmp_path,
            [
                {"role": "system", "content": "sys"},
                {
                    "role": "ai",
                    "content": "Reading file.",
                    "tool_calls": [
                        {"name": "read_file", "args": {"path": "x.py"}, "id": "call_99"}
                    ],
                },
            ],
        )

        from genie.session import load_session

        messages = load_session(path)

        assert isinstance(messages[1], AIMessage)
        assert len(messages[1].tool_calls) == 1
        assert messages[1].tool_calls[0]["name"] == "read_file"
        assert messages[1].tool_calls[0]["id"] == "call_99"

    def test_loads_tool_message_with_tool_call_id(self, tmp_path):
        """load_session reconstructs ToolMessage with correct tool_call_id."""
        path = self._make_session_file(
            tmp_path,
            [
                {"role": "system", "content": "sys"},
                {"role": "tool", "content": "file content", "tool_call_id": "call_77"},
            ],
        )

        from genie.session import load_session

        messages = load_session(path)

        assert isinstance(messages[1], ToolMessage)
        assert messages[1].content == "file content"
        assert messages[1].tool_call_id == "call_77"

    def test_round_trip_tool_call_conversation(self, tmp_path):
        """Full tool-call conversation survives save + load round-trip."""
        original = make_tool_call_messages()

        from genie.session import load_session, save_session

        path = save_session(original, workspace=tmp_path)
        loaded = load_session(path)

        assert len(loaded) == len(original)
        # Check ToolMessage specifically
        tool_orig = original[3]
        tool_loaded = loaded[3]
        assert isinstance(tool_loaded, ToolMessage)
        assert tool_loaded.tool_call_id == tool_orig.tool_call_id


# ---------------------------------------------------------------------------
# list_sessions
# ---------------------------------------------------------------------------


class TestListSessions:
    """Tests for list_sessions()."""

    def _write_session(self, sessions_dir, filename, messages_data, updated_at):
        """Write a session JSON file directly."""
        data = {
            "session_id": filename.split("_")[0],
            "created_at": updated_at,
            "updated_at": updated_at,
            "messages": messages_data,
        }
        (sessions_dir / filename).write_text(json.dumps(data))

    def test_returns_sessions_sorted_most_recent_first(self, tmp_path):
        """list_sessions returns sessions sorted by updated_at descending."""
        sessions_dir = tmp_path / ".genie" / "sessions"
        sessions_dir.mkdir(parents=True)

        human = {"role": "human", "content": "hi"}
        ai = {"role": "ai", "content": "hello"}
        self._write_session(
            sessions_dir, "2026-03-07T10-00-00_old.json",
            [{"role": "system", "content": "sys"}, human, ai],
            "2026-03-07T10:00:00",
        )
        self._write_session(
            sessions_dir, "2026-03-08T10-00-00_new.json",
            [{"role": "system", "content": "sys"}, human, ai],
            "2026-03-08T10:00:00",
        )

        from genie.session import list_sessions

        sessions = list_sessions(tmp_path)

        assert len(sessions) == 2
        assert "2026-03-08" in sessions[0]["timestamp"]

    def test_skips_system_only_sessions(self, tmp_path):
        """Sessions with only a SystemMessage (no HumanMessage) are skipped."""
        sessions_dir = tmp_path / ".genie" / "sessions"
        sessions_dir.mkdir(parents=True)

        self._write_session(
            sessions_dir, "2026-03-08T09-00-00_empty.json",
            [{"role": "system", "content": "You are Genie."}],
            "2026-03-08T09:00:00",
        )

        from genie.session import list_sessions

        sessions = list_sessions(tmp_path)

        assert len(sessions) == 0

    def test_skips_corrupt_json_without_crash(self, tmp_path):
        """Corrupt JSON files are silently skipped; list_sessions does not crash."""
        sessions_dir = tmp_path / ".genie" / "sessions"
        sessions_dir.mkdir(parents=True)

        (sessions_dir / "corrupt.json").write_text("{{not valid json")

        # Valid session alongside the corrupt one
        human = {"role": "human", "content": "hello"}
        ai = {"role": "ai", "content": "hi"}
        self._write_session(
            sessions_dir, "2026-03-08T10-00-00_valid.json",
            [{"role": "system", "content": "sys"}, human, ai],
            "2026-03-08T10:00:00",
        )

        from genie.session import list_sessions

        sessions = list_sessions(tmp_path)  # should not raise

        assert len(sessions) == 1

    def test_returns_empty_list_when_no_sessions(self, tmp_path):
        """list_sessions returns [] when .genie/sessions/ doesn't exist."""
        from genie.session import list_sessions

        result = list_sessions(tmp_path)

        assert result == []

    def test_session_entry_has_required_keys(self, tmp_path):
        """Each dict returned by list_sessions has 'path', 'timestamp', and 'preview'."""
        sessions_dir = tmp_path / ".genie" / "sessions"
        sessions_dir.mkdir(parents=True)

        human = {"role": "human", "content": "Fix the bug"}
        ai = {"role": "ai", "content": "Sure."}
        self._write_session(
            sessions_dir, "2026-03-08T10-00-00_fix.json",
            [{"role": "system", "content": "sys"}, human, ai],
            "2026-03-08T10:00:00",
        )

        from genie.session import list_sessions

        sessions = list_sessions(tmp_path)

        assert "path" in sessions[0]
        assert "timestamp" in sessions[0]
        assert "preview" in sessions[0]


# ---------------------------------------------------------------------------
# offer_resume
# ---------------------------------------------------------------------------


class TestOfferResume:
    """Tests for offer_resume()."""

    def test_returns_none_when_no_sessions_exist(self, tmp_path):
        """offer_resume returns None if there are no sessions."""
        from genie.session import offer_resume

        result = offer_resume(tmp_path)

        assert result is None

    def test_returns_none_when_user_picks_new(self, tmp_path):
        """offer_resume returns None when user chooses to start a new session."""
        sessions_dir = tmp_path / ".genie" / "sessions"
        sessions_dir.mkdir(parents=True)

        # Write one valid session
        data = {
            "session_id": "2026-03-08T10-00-00",
            "created_at": "2026-03-08T10:00:00",
            "updated_at": "2026-03-08T10:00:00",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "human", "content": "hello"},
                {"role": "ai", "content": "hi"},
            ],
        }
        (sessions_dir / "2026-03-08T10-00-00_hello.json").write_text(json.dumps(data))

        # User picks "N" (start new)
        with patch("builtins.input", return_value="N"):
            from genie.session import offer_resume

            result = offer_resume(tmp_path)

        assert result is None

    def test_returns_messages_when_user_resumes(self, tmp_path):
        """offer_resume returns loaded messages when user picks a session."""
        sessions_dir = tmp_path / ".genie" / "sessions"
        sessions_dir.mkdir(parents=True)

        data = {
            "session_id": "2026-03-08T10-00-00",
            "created_at": "2026-03-08T10:00:00",
            "updated_at": "2026-03-08T10:00:00",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "human", "content": "Create hello.py"},
                {"role": "ai", "content": "Done."},
            ],
        }
        (sessions_dir / "2026-03-08T10-00-00_create-hello.json").write_text(json.dumps(data))

        # User picks session #1
        with patch("builtins.input", return_value="1"):
            from genie.session import offer_resume

            result = offer_resume(tmp_path)

        assert result is not None
        assert isinstance(result, list)
        assert len(result) == 3
        assert isinstance(result[0], SystemMessage)
        assert isinstance(result[1], HumanMessage)
