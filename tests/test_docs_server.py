"""
tests/test_docs_server.py

Tests for the LangChain Docs MCP server (docs_server/).

Covers:
- indexer.get_or_create_vectorstore: builds a new ChromaDB from .txt files
- indexer.get_or_create_vectorstore: loads existing store without re-indexing
- indexer: chunks are created from text content
- server.search_docs: returns relevant passages from indexed content
- server.search_docs: returns "no docs" message when docs dir is empty
- server.search_docs: returns "no results" message when query has no match
- scraper.clean_text: strips nav/footer/script noise, returns main content
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Indexer: get_or_create_vectorstore
# ---------------------------------------------------------------------------


class TestGetOrCreateVectorstore:
    """Tests for docs_server/indexer.py get_or_create_vectorstore()."""

    def test_builds_new_store_from_txt_files(self, tmp_path):
        """Indexes .txt files in docs_path and persists to persist_dir."""
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        chroma_dir = tmp_path / "chroma_db"

        # Write a small sample doc
        (docs_dir / "langchain_python.txt").write_text(
            "LangChain provides a unified interface for chat models.\n"
            "Use init_chat_model to create any supported provider.\n" * 20
        )

        from docs_server.indexer import get_or_create_vectorstore

        vectorstore = get_or_create_vectorstore(docs_path=docs_dir, persist_dir=chroma_dir)

        assert vectorstore is not None
        # ChromaDB directory was created
        assert chroma_dir.exists()

    def test_loads_existing_store_without_rebuilding(self, tmp_path):
        """If persist_dir already exists, loads from disk without re-indexing."""
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        chroma_dir = tmp_path / "chroma_db"
        chroma_dir.mkdir()  # Simulate existing store

        # Docs dir exists but is empty — if re-indexing occurred it would fail
        # The test verifies we do NOT attempt to re-index

        mock_store = MagicMock()

        with patch("docs_server.indexer.Chroma", return_value=mock_store) as mock_chroma:
            from docs_server.indexer import get_or_create_vectorstore

            result = get_or_create_vectorstore(docs_path=docs_dir, persist_dir=chroma_dir)

        # Should have loaded from disk, not called Chroma.from_documents
        mock_chroma.assert_called_once()
        assert result is mock_store

    def test_chunks_created_from_content(self, tmp_path):
        """Documents are split into chunks before indexing."""
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        chroma_dir = tmp_path / "chroma_db"

        # Write content long enough to require splitting (>1000 chars)
        long_content = "LangChain documentation. " * 200  # ~4800 chars
        (docs_dir / "langchain_python.txt").write_text(long_content)

        captured_chunks = []

        original_from_docs = None
        try:
            from langchain_community.vectorstores import Chroma as ChromaOrig
            original_from_docs = ChromaOrig.from_documents
        except ImportError:
            pass

        def capture_chunks(documents, embedding, persist_directory):
            captured_chunks.extend(documents)
            # Return a real mock to avoid actual embedding computation
            mock = MagicMock()
            mock.similarity_search = MagicMock(return_value=[])
            return mock

        with patch("docs_server.indexer.Chroma.from_documents", side_effect=capture_chunks):
            with patch("docs_server.indexer.HuggingFaceEmbeddings"):
                from docs_server.indexer import get_or_create_vectorstore

                get_or_create_vectorstore(docs_path=docs_dir, persist_dir=chroma_dir)

        # Content was split into multiple chunks
        assert len(captured_chunks) > 1

    def test_multiple_txt_files_all_indexed(self, tmp_path):
        """All .txt files in docs_path are loaded and indexed."""
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        chroma_dir = tmp_path / "chroma_db"

        for name in ["langchain_python.txt", "langgraph_python.txt", "langsmith.txt"]:
            (docs_dir / name).write_text(f"Content for {name}. " * 50)

        captured_docs = []

        def capture(documents, embedding, persist_directory):
            captured_docs.extend(documents)
            mock = MagicMock()
            mock.similarity_search = MagicMock(return_value=[])
            return mock

        with patch("docs_server.indexer.Chroma.from_documents", side_effect=capture):
            with patch("docs_server.indexer.HuggingFaceEmbeddings"):
                from docs_server.indexer import get_or_create_vectorstore

                get_or_create_vectorstore(docs_path=docs_dir, persist_dir=chroma_dir)

        # Documents from all 3 files were loaded
        sources = {doc.metadata.get("source", "") for doc in captured_docs}
        assert len(sources) >= 3


# ---------------------------------------------------------------------------
# Server: search_docs
# ---------------------------------------------------------------------------


class TestSearchDocs:
    """Tests for docs_server/server.py search_docs()."""

    def _make_mock_doc(self, content, source="langchain_python"):
        """Build a mock Document for similarity_search results."""
        doc = MagicMock()
        doc.page_content = content
        doc.metadata = {"source": f"docs/{source}.txt"}
        return doc

    def test_returns_relevant_passages(self, tmp_path):
        """search_docs returns formatted passages from the vectorstore."""
        mock_results = [
            self._make_mock_doc("ChatAnthropic is used like this...", "langchain_python"),
            self._make_mock_doc("To enable tracing, use LangSmith...", "langsmith"),
        ]
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = mock_results

        with patch("docs_server.server.vectorstore", mock_store):
            from docs_server.server import search_docs

            result = search_docs("how to use chat models")

        assert "ChatAnthropic" in result
        assert "LangSmith" in result

    def test_result_includes_source_label(self, tmp_path):
        """Each passage in the result is labeled with its source section."""
        mock_doc = self._make_mock_doc("LCEL stands for LangChain Expression Language.", "langchain_python")
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = [mock_doc]

        with patch("docs_server.server.vectorstore", mock_store):
            from docs_server.server import search_docs

            result = search_docs("what is LCEL")

        assert "langchain_python" in result

    def test_returns_no_results_message_on_empty_results(self):
        """search_docs returns a 'no results' message when similarity_search returns []."""
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = []

        with patch("docs_server.server.vectorstore", mock_store):
            from docs_server.server import search_docs

            result = search_docs("completely irrelevant nonsense xyz123")

        assert "no" in result.lower() or "not found" in result.lower()

    def test_returns_docs_not_scraped_message_when_no_vectorstore(self):
        """search_docs returns a setup message when vectorstore is None (docs not ready)."""
        with patch("docs_server.server.vectorstore", None):
            from docs_server.server import search_docs

            result = search_docs("anything")

        assert "scraper" in result.lower() or "not" in result.lower()

    def test_similarity_search_called_with_k_equals_4(self):
        """search_docs queries the vectorstore with k=4."""
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = []

        with patch("docs_server.server.vectorstore", mock_store):
            from docs_server.server import search_docs

            search_docs("test query")

        mock_store.similarity_search.assert_called_once()
        call_kwargs = mock_store.similarity_search.call_args
        # k=4 can be positional or keyword
        assert 4 in call_kwargs.args or call_kwargs.kwargs.get("k") == 4


# ---------------------------------------------------------------------------
# Scraper: clean_text
# ---------------------------------------------------------------------------


class TestCleanText:
    """Tests for docs_server/scraper.py clean_text()."""

    def _make_soup(self, html):
        """Parse HTML string into BeautifulSoup."""
        from bs4 import BeautifulSoup

        return BeautifulSoup(html, "html.parser")

    def test_extracts_article_content(self):
        """clean_text returns text from <article> tag."""
        soup = self._make_soup(
            "<html><body><nav>Nav stuff</nav><article>Main content here</article></body></html>"
        )

        from docs_server.scraper import clean_text

        result = clean_text(soup)

        assert "Main content here" in result
        assert "Nav stuff" not in result

    def test_strips_nav_and_footer(self):
        """clean_text removes nav and footer elements."""
        soup = self._make_soup(
            "<html><body>"
            "<nav>Navigation</nav>"
            "<main>Real content</main>"
            "<footer>Footer text</footer>"
            "</body></html>"
        )

        from docs_server.scraper import clean_text

        result = clean_text(soup)

        assert "Real content" in result
        assert "Navigation" not in result
        assert "Footer text" not in result

    def test_strips_script_and_style_tags(self):
        """clean_text removes <script> and <style> tags."""
        soup = self._make_soup(
            "<html><body>"
            "<script>alert('xss')</script>"
            "<style>.foo { color: red }</style>"
            "<article>Docs content</article>"
            "</body></html>"
        )

        from docs_server.scraper import clean_text

        result = clean_text(soup)

        assert "alert" not in result
        assert "color: red" not in result
        assert "Docs content" in result

    def test_falls_back_to_main_when_no_article(self):
        """clean_text falls back to <main> when no <article> is present."""
        soup = self._make_soup(
            "<html><body><main>Main section content</main></body></html>"
        )

        from docs_server.scraper import clean_text

        result = clean_text(soup)

        assert "Main section content" in result

    def test_strips_sidebar_elements(self):
        """clean_text removes elements with 'sidebar' in their class name."""
        soup = self._make_soup(
            "<html><body>"
            "<div class='sidebar'>Sidebar links</div>"
            "<article>Article body</article>"
            "</body></html>"
        )

        from docs_server.scraper import clean_text

        result = clean_text(soup)

        assert "Sidebar links" not in result
        assert "Article body" in result
