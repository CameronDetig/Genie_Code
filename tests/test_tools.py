"""
tests/test_tools.py

Tests for local tools (src/genie/tools/).

Covers:
- run_command: user confirms → subprocess runs, output returned
- run_command: user declines → command not run, cancellation message returned
- run_command: command times out → timeout message returned
- run_command: command fails (non-zero exit) → stderr + exit code returned
- write_plan: writes plan.md to workspace/.genie/plan.md with correct format
- write_plan: overwrites existing plan
- update_plan: marks correct step as complete (- [ ] → - [x])
- update_plan: partial match / case-insensitive match works
- update_plan: returns "Step not found" when step doesn't exist
- build_tool_registry: merges local and MCP tools into a flat list
"""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# run_command
# ---------------------------------------------------------------------------


class TestRunCommand:
    """Tests for the run_command tool."""

    def test_user_confirms_runs_subprocess(self, tmp_path):
        """When user enters 'y', the command runs via subprocess."""
        fake_result = MagicMock()
        fake_result.stdout = "hello from script\n"
        fake_result.stderr = ""
        fake_result.returncode = 0

        with (
            patch("builtins.input", return_value="y"),
            patch("subprocess.run", return_value=fake_result) as mock_run,
        ):
            from genie.tools.run_command import run_command

            result = run_command.invoke({"command": "python main.py"})

        mock_run.assert_called_once()
        assert "hello from script" in result

    def test_user_declines_skips_subprocess(self, tmp_path):
        """When user enters 'n', subprocess is NOT called and cancellation is returned."""
        with (
            patch("builtins.input", return_value="n"),
            patch("subprocess.run") as mock_run,
        ):
            from genie.tools.run_command import run_command

            result = run_command.invoke({"command": "rm -rf /"})

        mock_run.assert_not_called()
        assert "cancelled" in result.lower()

    def test_empty_input_treated_as_no(self):
        """When user presses Enter (empty input), command is NOT run (default is No)."""
        with (
            patch("builtins.input", return_value=""),
            patch("subprocess.run") as mock_run,
        ):
            from genie.tools.run_command import run_command

            result = run_command.invoke({"command": "echo hello"})

        mock_run.assert_not_called()
        assert "cancelled" in result.lower()

    def test_command_timeout_returns_timeout_message(self):
        """If subprocess.run raises TimeoutExpired, a timeout message is returned."""
        with (
            patch("builtins.input", return_value="y"),
            patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="sleep 999", timeout=60)),
        ):
            from genie.tools.run_command import run_command

            result = run_command.invoke({"command": "sleep 999"})

        assert "timeout" in result.lower() or "timed out" in result.lower()

    def test_failed_command_returns_stderr_and_exit_code(self):
        """A command that exits non-zero returns stderr output and the exit code."""
        fake_result = MagicMock()
        fake_result.stdout = ""
        fake_result.stderr = "Error: file not found\n"
        fake_result.returncode = 1

        with (
            patch("builtins.input", return_value="y"),
            patch("subprocess.run", return_value=fake_result),
        ):
            from genie.tools.run_command import run_command

            result = run_command.invoke({"command": "python missing.py"})

        assert "file not found" in result
        assert "1" in result  # exit code present

    def test_output_includes_both_stdout_and_stderr(self):
        """Both stdout and stderr from a command are included in the result."""
        fake_result = MagicMock()
        fake_result.stdout = "out line\n"
        fake_result.stderr = "err line\n"
        fake_result.returncode = 0

        with (
            patch("builtins.input", return_value="y"),
            patch("subprocess.run", return_value=fake_result),
        ):
            from genie.tools.run_command import run_command

            result = run_command.invoke({"command": "mixed output"})

        assert "out line" in result
        assert "err line" in result

    def test_long_output_is_truncated(self):
        """Output longer than ~2000 characters is truncated."""
        fake_result = MagicMock()
        fake_result.stdout = "x" * 5000
        fake_result.stderr = ""
        fake_result.returncode = 0

        with (
            patch("builtins.input", return_value="y"),
            patch("subprocess.run", return_value=fake_result),
        ):
            from genie.tools.run_command import run_command

            result = run_command.invoke({"command": "verbose command"})

        assert len(result) < 5000


# ---------------------------------------------------------------------------
# write_plan
# ---------------------------------------------------------------------------


class TestWritePlan:
    """Tests for the write_plan tool."""

    def test_writes_plan_md_to_genie_dir(self, tmp_path):
        """write_plan creates .genie/plan.md in the workspace directory."""
        genie_dir = tmp_path / ".genie"
        genie_dir.mkdir()

        with patch("genie.tools.planning.WORKSPACE", tmp_path):
            from genie.tools.planning import write_plan

            write_plan.invoke({"title": "My Plan", "content": "## Phases\n- [ ] Step 1"})

        plan_file = tmp_path / ".genie" / "plan.md"
        assert plan_file.exists()

    def test_plan_includes_title_prefix(self, tmp_path):
        """Plan file starts with '# Plan: {title}'."""
        genie_dir = tmp_path / ".genie"
        genie_dir.mkdir()

        with patch("genie.tools.planning.WORKSPACE", tmp_path):
            from genie.tools.planning import write_plan

            write_plan.invoke({"title": "Fix Auth Bug", "content": "- [ ] Step 1"})

        content = (tmp_path / ".genie" / "plan.md").read_text()
        assert content.startswith("# Plan: Fix Auth Bug")

    def test_plan_includes_content(self, tmp_path):
        """Plan file contains the provided content after the title."""
        genie_dir = tmp_path / ".genie"
        genie_dir.mkdir()
        plan_content = "## Phases\n- [ ] Write tests\n- [ ] Implement feature"

        with patch("genie.tools.planning.WORKSPACE", tmp_path):
            from genie.tools.planning import write_plan

            write_plan.invoke({"title": "Test Plan", "content": plan_content})

        content = (tmp_path / ".genie" / "plan.md").read_text()
        assert "Write tests" in content
        assert "Implement feature" in content

    def test_write_plan_overwrites_existing_plan(self, tmp_path):
        """Calling write_plan a second time replaces the existing plan."""
        genie_dir = tmp_path / ".genie"
        genie_dir.mkdir()
        plan_file = genie_dir / "plan.md"
        plan_file.write_text("# Plan: Old Plan\n\n- [ ] Old step")

        with patch("genie.tools.planning.WORKSPACE", tmp_path):
            from genie.tools.planning import write_plan

            write_plan.invoke({"title": "New Plan", "content": "- [ ] New step"})

        content = plan_file.read_text()
        assert "Old Plan" not in content
        assert "New Plan" in content

    def test_write_plan_returns_confirmation(self, tmp_path):
        """write_plan returns a confirmation string."""
        genie_dir = tmp_path / ".genie"
        genie_dir.mkdir()

        with patch("genie.tools.planning.WORKSPACE", tmp_path):
            from genie.tools.planning import write_plan

            result = write_plan.invoke({"title": "Plan", "content": "steps"})

        assert "plan.md" in result.lower()


# ---------------------------------------------------------------------------
# update_plan
# ---------------------------------------------------------------------------


class TestUpdatePlan:
    """Tests for the update_plan tool."""

    def _write_plan_file(self, tmp_path, content):
        """Helper to write a plan.md directly for test setup."""
        plan_file = tmp_path / ".genie" / "plan.md"
        plan_file.parent.mkdir(exist_ok=True)
        plan_file.write_text(content)
        return plan_file

    def test_marks_step_as_complete(self, tmp_path):
        """update_plan changes '- [ ]' to '- [x]' for the matching step."""
        self._write_plan_file(
            tmp_path,
            "# Plan: Test\n\n- [ ] Write tests\n- [ ] Implement feature\n",
        )

        with patch("genie.tools.planning.WORKSPACE", tmp_path):
            from genie.tools.planning import update_plan

            update_plan.invoke({"completed_step": "Write tests"})

        content = (tmp_path / ".genie" / "plan.md").read_text()
        assert "- [x] Write tests" in content
        assert "- [ ] Implement feature" in content  # other step unchanged

    def test_partial_match_works(self, tmp_path):
        """update_plan finds the step even with partial text match."""
        self._write_plan_file(
            tmp_path,
            "# Plan: Test\n\n- [ ] Set up ChromaDB vector store\n",
        )

        with patch("genie.tools.planning.WORKSPACE", tmp_path):
            from genie.tools.planning import update_plan

            update_plan.invoke({"completed_step": "ChromaDB"})

        content = (tmp_path / ".genie" / "plan.md").read_text()
        assert "- [x] Set up ChromaDB vector store" in content

    def test_case_insensitive_match(self, tmp_path):
        """update_plan matches step text case-insensitively."""
        self._write_plan_file(
            tmp_path,
            "# Plan: Test\n\n- [ ] Install Dependencies\n",
        )

        with patch("genie.tools.planning.WORKSPACE", tmp_path):
            from genie.tools.planning import update_plan

            update_plan.invoke({"completed_step": "install dependencies"})

        content = (tmp_path / ".genie" / "plan.md").read_text()
        assert "- [x] Install Dependencies" in content

    def test_returns_step_not_found_for_missing_step(self, tmp_path):
        """update_plan returns 'Step not found' when the step doesn't exist in the plan."""
        self._write_plan_file(
            tmp_path,
            "# Plan: Test\n\n- [ ] Existing step\n",
        )

        with patch("genie.tools.planning.WORKSPACE", tmp_path):
            from genie.tools.planning import update_plan

            result = update_plan.invoke({"completed_step": "Nonexistent step"})

        assert "not found" in result.lower()

    def test_returns_success_message_on_completion(self, tmp_path):
        """update_plan returns a confirmation string when a step is found and marked."""
        self._write_plan_file(
            tmp_path,
            "# Plan: Test\n\n- [ ] Deploy to production\n",
        )

        with patch("genie.tools.planning.WORKSPACE", tmp_path):
            from genie.tools.planning import update_plan

            result = update_plan.invoke({"completed_step": "Deploy to production"})

        assert "complete" in result.lower() or "marked" in result.lower()


# ---------------------------------------------------------------------------
# build_tool_registry
# ---------------------------------------------------------------------------


class TestBuildToolRegistry:
    """Tests for build_tool_registry() in src/genie/tools/__init__.py."""

    def test_returns_list_of_base_tools(self, tmp_path):
        """build_tool_registry returns a list of BaseTool objects."""
        from langchain_core.tools import BaseTool

        mock_mcp_tool = MagicMock(spec=BaseTool)
        mock_mcp_tool.name = "read_file"

        from genie.tools import build_tool_registry

        tools = build_tool_registry(mcp_tools=[mock_mcp_tool], workspace=tmp_path)

        assert isinstance(tools, list)
        assert all(isinstance(t, BaseTool) for t in tools)

    def test_local_tools_are_included(self, tmp_path):
        """Registry includes the three local tools: run_command, write_plan, update_plan."""
        from genie.tools import build_tool_registry

        tools = build_tool_registry(mcp_tools=[], workspace=tmp_path)
        tool_names = {t.name for t in tools}

        assert "run_command" in tool_names
        assert "write_plan" in tool_names
        assert "update_plan" in tool_names

    def test_mcp_tools_are_included(self, tmp_path):
        """Registry includes MCP tools passed in."""
        from langchain_core.tools import BaseTool

        mock_mcp_tool = MagicMock(spec=BaseTool)
        mock_mcp_tool.name = "read_file"

        from genie.tools import build_tool_registry

        tools = build_tool_registry(mcp_tools=[mock_mcp_tool], workspace=tmp_path)
        tool_names = {t.name for t in tools}

        assert "read_file" in tool_names

    def test_no_duplicate_tool_names(self, tmp_path):
        """All tool names in the registry are unique."""
        from langchain_core.tools import BaseTool

        mock_mcp_tool = MagicMock(spec=BaseTool)
        mock_mcp_tool.name = "search_docs"

        from genie.tools import build_tool_registry

        tools = build_tool_registry(mcp_tools=[mock_mcp_tool], workspace=tmp_path)
        tool_names = [t.name for t in tools]

        assert len(tool_names) == len(set(tool_names)), "Duplicate tool names found in registry"
