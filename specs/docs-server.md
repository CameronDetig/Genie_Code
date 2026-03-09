# Documentation MCP Server Specification

## Overview
A standalone Python process built with FastMCP that wraps a LangChain RAG pipeline over indexed LangChain documentation. It exposes a single tool, `search_docs(query)`, that the agent calls like any other tool via MCP. The vector database is built once on first run and persisted to disk with ChromaDB.

---

## Module: `docs_server/server.py`

### FastMCP Server

```python
from fastmcp import FastMCP

mcp = FastMCP("Genie Documentation Server")
```

Uses the standalone `fastmcp` package (not the official MCP SDK). FastMCP's decorator syntax exposes tools with minimal boilerplate.

### Tool: `search_docs`

```python
@mcp.tool
def search_docs(query: str) -> str:
    """Search indexed LangChain documentation.
    Returns relevant documentation passages that help answer questions
    about LangChain concepts, APIs, and usage patterns.

    Args:
        query: Natural language search query
    """
```

**Parameters:**
- `query` (str): Natural language search query (e.g., "how to use ChatOpenAI", "what is a retriever")

**Behavior:**
1. Query the ChromaDB vector store using LangChain's retriever interface
2. Retrieve top-k (k=4) most relevant document chunks
3. Format results as a single string with source attribution and separators
4. Return the formatted string

**Return format:**
```
**Source: docs/langchain/chat_models.md**
LangChain provides a unified interface for chat models...

---

**Source: docs/langchain/streaming.md**
To stream responses from a chat model, use the astream method...

---

(2 more results)
```

### Server Entry Point

```python
if __name__ == "__main__":
    # Initialize the vector store (load existing or build new)
    vectorstore = get_or_create_vectorstore()

    # Make it available to the tool function
    # (module-level variable or passed via closure)

    # Start the MCP server (stdio transport)
    mcp.run()
```

---

## Module: `docs_server/indexer.py`

### RAG Pipeline

The indexing pipeline uses LangChain components throughout:

```
Raw Docs (markdown files)
    │
    ▼
DirectoryLoader          Load all .md files from docs directory
    │
    ▼
RecursiveCharacterTextSplitter   Chunk into ~1000 char pieces with 200 char overlap
    │
    ▼
HuggingFaceEmbeddings    Embed chunks using sentence-transformers (local, free)
    │
    ▼
ChromaDB                 Store embeddings + text on disk for persistence
```

### Function: `get_or_create_vectorstore(docs_path, persist_dir) -> Chroma`

**Parameters:**
- `docs_path` (Path): Directory containing documentation markdown files. Default: `docs_server/docs/`
- `persist_dir` (Path): Directory for ChromaDB persistence. Default: `docs_server/chroma_db/`

**Behavior:**

1. **Check for existing store:** If `persist_dir` exists and contains data:
   ```python
   embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
   return Chroma(persist_directory=str(persist_dir), embedding_function=embeddings)
   ```
   This is instant — no re-indexing needed.

2. **Build new store:** If `persist_dir` doesn't exist or is empty:
   ```python
   # Load documents
   loader = DirectoryLoader(str(docs_path), glob="**/*.md")
   documents = loader.load()

   # Split into chunks
   splitter = RecursiveCharacterTextSplitter(
       chunk_size=1000,
       chunk_overlap=200,
   )
   chunks = splitter.split_documents(documents)

   # Create embeddings and store
   embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
   vectorstore = Chroma.from_documents(
       documents=chunks,
       embedding=embeddings,
       persist_directory=str(persist_dir),
   )
   return vectorstore
   ```

### Embedding Model

- **Model:** `all-MiniLM-L6-v2` from sentence-transformers
- **Why:** Small, fast, runs locally, no API cost. Good enough for documentation search.
- **Loaded via:** `langchain-huggingface`'s `HuggingFaceEmbeddings`

### Chunking Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `chunk_size` | 1000 | Large enough to capture meaningful context, small enough for precise retrieval |
| `chunk_overlap` | 200 | Prevents losing context at chunk boundaries |

### Retrieval Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `k` (top-k results) | 4 | Enough context without overwhelming the LLM's context window |

---

## Documentation Source: LangChain Docs

The RAG server indexes LangChain documentation. The docs need to be downloaded and placed in `docs_server/docs/` before first indexing.

### Indexing Script

A helper script or command to download LangChain documentation markdown files:

```
docs_server/
├── docs/                    # Raw documentation files (downloaded)
│   ├── chat_models.md
│   ├── retrievers.md
│   ├── tools.md
│   └── ...
├── chroma_db/               # Persisted vector store (generated)
├── indexer.py
└── server.py
```

The exact method for obtaining LangChain docs (scraping, git clone of docs repo, manual copy) is flexible. The indexer just needs markdown files in `docs_server/docs/`.

---

## Directory Structure

```
docs_server/
├── __init__.py              # Empty, makes it importable
├── server.py                # FastMCP server with search_docs tool
├── indexer.py               # RAG pipeline: load, chunk, embed, store
├── docs/                    # Source documentation (markdown files)
│   └── *.md
└── chroma_db/               # Persisted ChromaDB (gitignored)
    ├── chroma.sqlite3
    └── ...
```

---

## Error Handling

### No docs indexed yet
If `search_docs` is called but no vector store exists:
```python
return "No documentation has been indexed yet. Place markdown files in docs_server/docs/ and restart."
```

### No relevant results
If the similarity search returns no results above a reasonable threshold:
```python
return "No relevant documentation found for this query."
```

### Embedding model download
On first run, `HuggingFaceEmbeddings` will download the `all-MiniLM-L6-v2` model (~80MB). This is a one-time download cached by sentence-transformers. The server should log a message indicating the download is in progress.
