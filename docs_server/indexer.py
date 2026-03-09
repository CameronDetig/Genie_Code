# docs_server/indexer.py
# RAG pipeline: load scraped docs → chunk → embed → store in ChromaDB.
#
# The pipeline runs once (on first use) and persists the vector store to disk.
# Subsequent startups load the existing store in milliseconds.
#
# Pipeline:
#   docs/*.txt  →  DirectoryLoader  →  RecursiveCharacterTextSplitter
#               →  HuggingFaceEmbeddings (all-MiniLM-L6-v2, ~80 MB)
#               →  Chroma (persisted to chroma_db/)
#
# Spec reference: specs/langchain-docs-mcp-server.md § Module: docs_server/indexer.py

from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Default paths are relative to this file (docs_server/).
# Both are gitignored — they are generated artifacts, not source code.
_THIS_DIR = Path(__file__).parent
DEFAULT_DOCS_PATH = _THIS_DIR / "docs"
DEFAULT_PERSIST_DIR = _THIS_DIR / "chroma_db"

# Embedding model: small (80 MB), fast, and good enough for doc retrieval.
# Downloaded automatically on first use by sentence-transformers.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Chunking parameters (spec values)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# How many chunks to return per search query
RETRIEVAL_K = 4


def get_or_create_vectorstore(
    docs_path: Path = DEFAULT_DOCS_PATH,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
) -> Chroma:
    """Load an existing ChromaDB vector store or build one from scraped docs.

    Parameters
    ----------
    docs_path : Path
        Directory containing scraped .txt files (docs_server/docs/).
    persist_dir : Path
        Directory where ChromaDB persists its data (docs_server/chroma_db/).

    Returns
    -------
    Chroma
        A ready-to-query vector store.

    Behavior
    --------
    - If persist_dir exists and is non-empty: load and return immediately.
      This makes subsequent server startups near-instant.
    - If persist_dir is missing or empty: run the full RAG pipeline to build
      the store from scratch. This takes 2–5 minutes on first run.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # Fast path: load existing persisted store
    if persist_dir.exists() and any(persist_dir.iterdir()):
        return Chroma(
            persist_directory=str(persist_dir),
            embedding_function=embeddings,
        )

    # Slow path: build from scratch
    print("Building ChromaDB vector store from scraped docs...")
    print("(This runs once and takes a few minutes. Subsequent startups are instant.)")

    if not docs_path.exists() or not any(docs_path.glob("*.txt")):
        raise FileNotFoundError(
            f"No documentation files found in {docs_path}.\n"
            "Run: python docs_server/scraper.py"
        )

    # Load all .txt files from the docs directory.
    # TextLoader reads each file as a single Document with metadata["source"] = filepath.
    loader = DirectoryLoader(
        str(docs_path),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s).")

    # Split into chunks. Using natural language separators so we don't cut
    # sentences mid-word.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")

    # Embed and persist. This downloads the model (~80 MB) on first run.
    print("Embedding chunks (downloading model on first run)...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
    )
    print(f"Vector store built and saved to {persist_dir}")
    return vectorstore
