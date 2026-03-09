# LangChain Docs MCP Server Specification

## Overview
A standalone Python process named **langchain-docs** built with FastMCP that wraps a LangChain RAG pipeline over indexed LangChain documentation. It exposes a single tool, `search_docs(query)`, that the agent calls like any other tool via MCP. The vector database is built once on first run and persisted to disk with ChromaDB.

The documentation is scraped from `docs.langchain.com` using a dedicated scraper script (`docs_server/scraper.py`) that must be run once before the server can be used. The scraped text is saved to `docs_server/docs/` and then indexed into ChromaDB by the indexer.

---

## Directory Structure

```
docs_server/
├── __init__.py              # Empty, makes it importable
├── server.py                # FastMCP server with search_docs tool
├── indexer.py               # RAG pipeline: load, chunk, embed, store
├── scraper.py               # Web scraper: downloads docs.langchain.com to docs/
├── docs/                    # Scraped documentation (generated, gitignored)
│   ├── langchain_python.txt
│   ├── langgraph_python.txt
│   ├── langsmith.txt
│   └── ...
└── chroma_db/               # Persisted ChromaDB (generated, gitignored)
    ├── chroma.sqlite3
    └── ...
```

Both `docs/` and `chroma_db/` are gitignored — they are generated artifacts.

---

## Module: `docs_server/scraper.py`

A standalone script that crawls `docs.langchain.com` and saves each major section as a single `.txt` file in `docs_server/docs/`. Run this once before first use (or to refresh the docs).

### How the Site Works

`docs.langchain.com` is built on Mintlify, which renders server-side. Plain `requests` fetches work — no browser automation (Playwright) needed. The main content is in an `<article>` tag or a `div#content-area`. Navigation, footer, buttons, and scripts are stripped before saving.

### Sections to Scrape

| Section Name | Start URL | Description |
|---|---|---|
| `langchain_python` | `https://docs.langchain.com/oss/python/langchain/overview` | Core LangChain Python library |
| `langgraph_python` | `https://docs.langchain.com/oss/python/langgraph/overview` | LangGraph for agentic workflows |
| `langsmith` | `https://docs.langchain.com/langsmith/home` | Tracing and evaluation platform |

Optionally also scrape JS docs if needed — but the Python sections are the priority.

### Scraper Design

```python
# docs_server/scraper.py
"""
Scrapes docs.langchain.com and saves each section as a single .txt file.

Usage:
    python docs_server/scraper.py

Output:
    docs_server/docs/langchain_python.txt
    docs_server/docs/langgraph_python.txt
    docs_server/docs/langsmith.txt
"""

import requests
from bs4 import BeautifulSoup
import time
from urllib.parse import urljoin, urlparse
from pathlib import Path

BASE_URL = "https://docs.langchain.com"
OUTPUT_DIR = Path(__file__).parent / "docs"
CRAWL_DELAY = 0.4  # seconds between requests — be a polite crawler
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; genie-docs-scraper/1.0)"}

# Sections to scrape: name → start URL
SECTIONS = {
    "langchain_python": "https://docs.langchain.com/oss/python/langchain/overview",
    "langgraph_python": "https://docs.langchain.com/oss/python/langgraph/overview",
    "langsmith":        "https://docs.langchain.com/langsmith/home",
}
```

### `clean_text(soup) -> str`

Strips navigation noise and extracts the main content text:

1. Remove noisy tags: `nav`, `footer`, `header`, `script`, `style`, `button`, `svg`, `img`, and any element with `sidebar` in its class name
2. Find main content in priority order: `<article>`, `div#content-area`, `<main>`, `<body>`
3. Return `main.get_text(separator="\n", strip=True)`

### `scrape_page(url) -> tuple[str | None, list[str]]`

Fetches a single page and returns `(text, internal_links)`:

1. `requests.get(url, headers=HEADERS, timeout=10)` — return `(None, [])` on non-200
2. Parse with BeautifulSoup and call `clean_text()`
3. Collect internal links: all `<a href>` tags on `docs.langchain.com`, strip fragments (`#`) and query params (`?`), deduplicate
4. Return `(text, links)`

### `scrape_section(start_url, section_name) -> None`

BFS crawl of one section, saves all pages as a single `.txt` file:

1. BFS starting from `start_url`, tracking a global `visited` set across all sections
2. Only follow links whose path starts with the same top-level section prefix (e.g., `/oss/python/langchain/` for langchain_python) — prevents crawling the entire site
3. For each page: append to `all_text` as:
   ```
   ============================================================
   SOURCE: https://docs.langchain.com/...
   ============================================================

   {page text}
   ```
4. Sleep `CRAWL_DELAY` between requests
5. Write all collected text to `OUTPUT_DIR / f"{section_name}.txt"`
6. Print progress: page URLs as they're scraped, final count

### Running the Scraper

```bash
# From project root
pip install requests beautifulsoup4
python docs_server/scraper.py
```

Expected output files:
- `docs_server/docs/langchain_python.txt` — ~500-2000 pages
- `docs_server/docs/langgraph_python.txt`
- `docs_server/docs/langsmith.txt`

Add `requests` and `beautifulsoup4` to `pyproject.toml` dependencies (or a separate `scraper` optional dependency group).

---

## Module: `docs_server/indexer.py`

### RAG Pipeline

```
docs_server/docs/*.txt  (scraped text files)
    │
    ▼
TextLoader / DirectoryLoader    Load all .txt files
    │
    ▼
RecursiveCharacterTextSplitter  Chunk into ~1000 char pieces with 200 char overlap
    │                           Uses separators: ["\n\n", "\n", " "] for natural splits
    ▼
HuggingFaceEmbeddings           Embed chunks locally via sentence-transformers
    │                           Model: all-MiniLM-L6-v2 (~80MB, downloaded once)
    ▼
ChromaDB                        Store + persist to docs_server/chroma_db/
```

### Function: `get_or_create_vectorstore(docs_path, persist_dir) -> Chroma`

**Parameters:**
- `docs_path` (Path): Directory with scraped `.txt` files. Default: `docs_server/docs/`
- `persist_dir` (Path): ChromaDB persistence directory. Default: `docs_server/chroma_db/`

**Behavior:**

1. **Load existing store** — if `persist_dir` exists and is non-empty, load and return immediately (instant startup):
   ```python
   embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
   return Chroma(persist_directory=str(persist_dir), embedding_function=embeddings)
   ```

2. **Build new store** — if no persisted store exists:
   ```python
   # Load scraped .txt files
   loader = DirectoryLoader(str(docs_path), glob="**/*.txt", loader_cls=TextLoader)
   documents = loader.load()

   # Chunk with natural language separators
   splitter = RecursiveCharacterTextSplitter(
       chunk_size=1000,
       chunk_overlap=200,
       separators=["\n\n", "\n", " ", ""],
   )
   chunks = splitter.split_documents(documents)

   # Embed and persist
   embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
   vectorstore = Chroma.from_documents(
       documents=chunks,
       embedding=embeddings,
       persist_directory=str(persist_dir),
   )
   return vectorstore
   ```

### Source Metadata

Each chunk inherits `metadata["source"]` from the loader (the file path). In `search_docs`, this is used to label results with the section name (e.g., `langchain_python`). The `SOURCE: {url}` separator lines embedded in the text also carry per-page attribution within a chunk.

### Chunking Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `chunk_size` | 1000 | Balances context richness vs. retrieval precision |
| `chunk_overlap` | 200 | Prevents cutting off ideas at chunk boundaries |

### Retrieval Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `k` | 4 | Enough context without bloating the LLM's context window |

---

## Module: `docs_server/server.py`

### FastMCP Server

```python
from fastmcp import FastMCP

mcp = FastMCP("langchain-docs")
```

Uses the standalone `fastmcp` package. FastMCP's decorator syntax exposes tools with minimal boilerplate.

### Tool: `search_docs`

```python
@mcp.tool
def search_docs(query: str) -> str:
    """Search indexed LangChain documentation.
    Returns relevant documentation passages that help answer questions
    about LangChain concepts, APIs, and usage patterns.
    Prefer this over web search for LangChain-specific questions.

    Args:
        query: Natural language search query
    """
```

**Behavior:**
1. Query the ChromaDB vector store: `vectorstore.similarity_search(query, k=4)`
2. Format results with source label and separator
3. Return formatted string

**Return format:**
```
[langchain_python]
LangChain provides a unified interface for chat models via the BaseChatModel
abstract class. To use Anthropic's Claude, import ChatAnthropic...

---

[langsmith]
To trace your LangChain application, wrap it with the @traceable decorator
or use the LangSmith client directly...

---
```

### Server Entry Point

```python
if __name__ == "__main__":
    # Load or build the vector store before starting the MCP server
    vectorstore = get_or_create_vectorstore()
    # Run MCP server over stdio (langchain-mcp-adapters connects via subprocess)
    mcp.run()
```

---

## Setup Workflow (One-Time)

```bash
# Step 1: Scrape the docs (takes ~5-20 min depending on site speed)
python docs_server/scraper.py

# Step 2: Index into ChromaDB (takes ~2-5 min, downloads embedding model on first run)
# This happens automatically when the server starts for the first time.
# To trigger it manually:
python -c "from docs_server.indexer import get_or_create_vectorstore; get_or_create_vectorstore()"

# Step 3: Subsequent startups are instant (loads from chroma_db/)
```

---

## Error Handling

### Docs not scraped yet
If `docs_server/docs/` is empty or missing when the server starts:
```
No documentation files found in docs_server/docs/.
Run: python docs_server/scraper.py
```
The server still starts, but `search_docs` returns this message instead of results.

### No relevant results
If similarity search returns no useful results:
```
No relevant documentation found for: "{query}"
```

### Embedding model download
On first indexing run, `HuggingFaceEmbeddings` downloads `all-MiniLM-L6-v2` (~80MB) to the sentence-transformers cache. Print a message: `"Downloading embedding model (first run only)..."` before starting the indexer.

### Scraper rate limiting
If the scraper gets rate-limited (HTTP 429), log a warning and sleep for 5 seconds before retrying. After 3 retries, skip the page and continue.
