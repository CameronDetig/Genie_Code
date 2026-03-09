# src/genie/tools/mcp_client.py
# MCP (Model Context Protocol) client configuration.
#
# This module builds the config dict passed to MultiServerMCPClient, which
# spawns the MCP server subprocesses and handles the stdio communication.
#
# Three servers are supported:
#   1. filesystem  — @modelcontextprotocol/server-filesystem (Node.js/npx)
#   2. docs        — docs_server/server.py (Python/FastMCP, this project)
#   3. tavily      — tavily-mcp (Node.js/npx, optional — requires API key)
#
# Spec reference: specs/mcp-integration.md

import sys
from pathlib import Path

from langchain_core.tools import BaseTool


def create_mcp_client_config(workspace: Path, tavily_api_key: str | None = None) -> dict:
    """Return the MultiServerMCPClient configuration dict.

    Parameters
    ----------
    workspace : Path
        The current workspace directory, passed to the filesystem server so it
        restricts all file operations to that directory.
    tavily_api_key : str | None
        Tavily Search API key. If None, the web search server is not started
        and the tavily_search tool will not appear in the registry.

    Returns
    -------
    dict
        Config dict for MultiServerMCPClient. Each key is a server name;
        each value has 'command', 'args', 'transport', and optionally 'env'.
    """
    # Locate docs_server/server.py relative to this file.
    # Structure: src/genie/tools/mcp_client.py → up 4 levels → project root → docs_server/
    docs_server_path = Path(__file__).parent.parent.parent.parent / "docs_server" / "server.py"

    # Env vars applied to all Node.js/npx subprocesses to suppress startup noise:
    #   npm_config_loglevel=silent  — hides npm deprecation warnings
    #   NODE_NO_WARNINGS=1          — suppresses Node.js process warnings
    node_quiet_env = {
        "npm_config_loglevel": "silent",
        "NODE_NO_WARNINGS": "1",
    }

    config = {
        # Filesystem server: scoped to the workspace directory.
        # Provides: read_file, write_file, edit_file, list_directory, etc.
        "filesystem": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", str(workspace)],
            "transport": "stdio",
            "env": node_quiet_env,
        },
        # LangChain docs RAG server: our custom FastMCP server.
        # Provides: search_docs
        # Must be started with the same Python interpreter as the main process
        # so it shares the same virtual environment / installed packages.
        "docs": {
            "command": sys.executable,
            "args": [str(docs_server_path)],
            "transport": "stdio",
        },
    }

    # Only connect to Tavily if an API key is configured.
    # The tool simply won't appear in the registry when this block is skipped.
    if tavily_api_key:
        config["tavily_search"] = {
            "command": "npx",
            "args": ["-y", "tavily-mcp"],
            "transport": "stdio",
            "env": {"TAVILY_API_KEY": tavily_api_key, **node_quiet_env},
        }

    return config


async def get_mcp_tools(client) -> list[BaseTool]:
    """Retrieve all tool schemas from the connected MCP servers.

    Returns a list of LangChain BaseTool objects — one per tool exposed by
    each connected MCP server. These are passed directly to build_tool_registry().
    """
    return await client.get_tools()
