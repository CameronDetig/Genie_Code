# docs_server/server.py
# The LangChain Docs MCP server.
#
# This is a standalone Python process that the main genie agent connects to
# via MCP (stdio transport). It exposes a single tool: search_docs(query),
# which performs a similarity search over indexed LangChain documentation.
#
# Usage (started automatically by the MCP client):
#   python docs_server/server.py
#
# Or manually for testing:
#   python docs_server/server.py
#   # Then send MCP messages over stdin
#
# Spec reference: specs/langchain-docs-mcp-server.md § Module: docs_server/server.py

import os
import sys
from pathlib import Path

# When this file is run as a subprocess script (python docs_server/server.py),
# Python adds docs_server/ to sys.path — not the project root.
# We manually add the project root so that `from docs_server.indexer import ...`
# resolves correctly regardless of where the process is invoked from.
sys.path.insert(0, str(Path(__file__).parent.parent))

# Suppress noisy output from sentence-transformers / HuggingFace before
# those libraries are imported (env vars must be set before import time).
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastmcp import FastMCP

from docs_server.indexer import RETRIEVAL_K, get_or_create_vectorstore

# Create the FastMCP server. The name "langchain-docs" is what the MCP client
# uses to identify this server in the config dict.
mcp = FastMCP("langchain-docs")

# The vector store is loaded once at startup and reused for all search_docs calls.
# Set to None initially; populated in __main__ block below.
vectorstore = None


@mcp.tool
def search_docs(query: str) -> str:
    """Search indexed LangChain documentation.
    Returns relevant documentation passages that help answer questions
    about LangChain concepts, APIs, and usage patterns.
    Prefer this over web search for LangChain-specific questions.

    Args:
        query: Natural language search query
    """
    # Guard: docs haven't been scraped/indexed yet
    if vectorstore is None:
        return (
            "Documentation not available. "
            "Run: python docs_server/scraper.py\n"
            "Then restart the server."
        )

    results = vectorstore.similarity_search(query, k=RETRIEVAL_K)

    if not results:
        return f'No relevant documentation found for: "{query}"'

    # Format each result with its source section label and a separator.
    # The source metadata is the file path, e.g. "docs_server/docs/langchain_python.txt"
    # — we extract just the stem (e.g. "langchain_python") as the label.
    parts = []
    for doc in results:
        source_path = doc.metadata.get("source", "")
        # Extract section name from the file path stem
        section = source_path.split("/")[-1].replace(".txt", "") if source_path else "docs"
        parts.append(f"[{section}]\n{doc.page_content}")

    return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    # Load or build the vector store before accepting MCP connections.
    # If docs haven't been scraped yet, we start anyway — search_docs will
    # return a helpful message instead of crashing.
    try:
        vectorstore = get_or_create_vectorstore()
    except FileNotFoundError as e:
        print(f"Warning: {e}")
        print("Server will start but search_docs will return an error until docs are indexed.")

    # Start the MCP server over stdio.
    # show_banner=False suppresses the FastMCP startup box.
    # log_level="WARNING" suppresses the INFO startup log line.
    mcp.run(show_banner=False, log_level="WARNING")
