# src/genie/tools/planning.py
# Tools for creating and tracking implementation plans.
#
# The agent calls write_plan at the start of any multi-step task to lay out
# a structured plan with checkbox steps. As each step is completed, update_plan
# checks it off. The plan is persisted to .genie/plan.md so the user can read
# it at any time during execution.

from pathlib import Path

from langchain_core.tools import tool

# Set by build_tool_registry() at startup — same pattern as run_command.py.
WORKSPACE: Path = Path.cwd()


def _plan_path() -> Path:
    """Return the path to the current plan file."""
    return WORKSPACE / ".genie" / "plan.md"


@tool
def write_plan(title: str, content: str) -> str:
    """Write a structured implementation plan to .genie/plan.md.
    Call this at the start of any multi-step task before taking other actions.
    The plan should include: task understanding, phases with checkboxes, files to modify."""

    plan_text = f"# Plan: {title}\n\n{content}"
    _plan_path().write_text(plan_text)
    return "Plan written to .genie/plan.md"


@tool
def update_plan(completed_step: str) -> str:
    """Mark a step as completed in the current plan (.genie/plan.md).
    Pass the exact text of the step to check off."""

    plan_file = _plan_path()

    if not plan_file.exists():
        return "Step not found: no plan file exists at .genie/plan.md"

    lines = plan_file.read_text().splitlines()
    search = completed_step.lower()
    updated = False

    for i, line in enumerate(lines):
        # Case-insensitive partial match: find the unchecked step containing the search text
        if "- [ ]" in line and search in line.lower():
            lines[i] = line.replace("- [ ]", "- [x]", 1)
            updated = True
            break  # mark only the first match

    if not updated:
        return f"Step not found: {completed_step}"

    plan_file.write_text("\n".join(lines))
    return f"Marked as complete: {completed_step}"
