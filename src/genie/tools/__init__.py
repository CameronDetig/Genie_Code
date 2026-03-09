# src/genie/tools/__init__.py
# Assembles the unified tool registry used by the agent.
#
# The agent doesn't care whether a tool is a local Python function or an MCP
# server tool — it calls tool.ainvoke(args) the same way for both. This function
# merges all sources into one flat list so the agent loop sees a single registry.
#
# Spec reference: specs/tools.md § Tool Registry

from pathlib import Path

from langchain_core.tools import BaseTool

# Import local tools and their module-level WORKSPACE variables.
# WORKSPACE is set here (not at module load time) so it uses the actual
# runtime workspace, not the import-time cwd.
from genie.tools import planning, run_command
from genie.tools.planning import update_plan, write_plan
from genie.tools.run_command import run_command as run_command_tool


def build_tool_registry(mcp_tools: list[BaseTool], workspace: Path) -> list[BaseTool]:
    """Merge all tool sources into a single flat list ready for llm.bind_tools().

    Parameters
    ----------
    mcp_tools : list[BaseTool]
        Tools loaded from MCP servers via MultiServerMCPClient.get_tools().
        These are already LangChain BaseTool objects — no conversion needed.
    workspace : Path
        The current workspace directory. Injected into local tools so they
        know where to run commands and write plan files.

    Returns
    -------
    list[BaseTool]
        All tools merged into one list. Tool names must be unique — local tools
        take precedence if there is ever a name collision (shouldn't happen).
    """
    # Inject the workspace into local tools that need it.
    # These module-level variables are read each time the tool runs.
    run_command.WORKSPACE = workspace
    planning.WORKSPACE = workspace

    local_tools: list[BaseTool] = [
        run_command_tool,
        write_plan,
        update_plan,
    ]

    # Build a name set from local tools so we can skip any MCP tool with the
    # same name (local tools take precedence per spec).
    local_names = {t.name for t in local_tools}
    filtered_mcp = [t for t in mcp_tools if t.name not in local_names]

    return local_tools + filtered_mcp
