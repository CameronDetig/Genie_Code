# docs_server/scraper.py
# Scrapes docs.langchain.com and saves each major section as a single .txt file.
#
# Run this once before first use (or to refresh the docs):
#   python docs_server/scraper.py
#
# Output:
#   docs_server/docs/langchain_python.txt
#   docs_server/docs/langgraph_python.txt
#   docs_server/docs/langsmith.txt
#
# How the site works:
#   docs.langchain.com is built on Mintlify, which renders server-side.
#   Plain requests work fine — no browser automation needed.
#   Main content lives in <article> or div#content-area or <main>.
#
# Design:
#   BFS crawl within each section's URL prefix. Each page's text is appended
#   with a SOURCE header so the indexer can trace which page each chunk came from.
#   A global visited set prevents re-crawling pages shared across sections.
#
# Spec reference: specs/langchain-docs-mcp-server.md § Module: docs_server/scraper.py

import time
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_URL = "https://docs.langchain.com"
OUTPUT_DIR = Path(__file__).parent / "docs"
CRAWL_DELAY = 0.4   # seconds between requests — be a polite crawler
RETRY_DELAY = 5.0   # seconds to wait after a 429 rate-limit response
MAX_RETRIES = 3     # max retries per page before skipping

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; genie-docs-scraper/1.0; educational-use)",
}

# Sections to scrape: output filename → (start URL, URL path prefix to stay within)
SECTIONS: dict[str, tuple[str, str]] = {
    "langchain_python": (
        "https://docs.langchain.com/docs/introduction",
        "/docs/",
    ),
    "langgraph_python": (
        "https://docs.langchain.com/langgraph",
        "/langgraph",
    ),
    "langsmith": (
        "https://docs.langchain.com/langsmith",
        "/langsmith",
    ),
}

# ---------------------------------------------------------------------------
# HTML cleaning
# ---------------------------------------------------------------------------


def clean_text(soup: BeautifulSoup) -> str:
    """Strip navigation noise and extract the main content text.

    Removes: nav, footer, header, script, style, button, svg, img,
    and any element with 'sidebar' in its class list.

    Returns text from the first of: <article>, div#content-area, <main>, <body>.
    """
    # Remove noisy elements that aren't part of the documentation content
    noisy_tags = ["nav", "footer", "header", "script", "style", "button", "svg", "img"]
    for tag in soup.find_all(noisy_tags):
        tag.decompose()

    # Remove sidebar elements (class name contains 'sidebar')
    for el in soup.find_all(class_=lambda c: c and "sidebar" in " ".join(c).lower()):
        el.decompose()

    # Find the main content in priority order
    content = (
        soup.find("article")
        or soup.find("div", id="content-area")
        or soup.find("main")
        or soup.find("body")
    )

    if content is None:
        return ""

    return content.get_text(separator="\n", strip=True)


# ---------------------------------------------------------------------------
# Page fetching
# ---------------------------------------------------------------------------


def scrape_page(url: str) -> tuple[str | None, list[str]]:
    """Fetch a single page and return (text, internal_links).

    Returns (None, []) on non-200 responses or network errors.
    Respects rate limits with exponential backoff on 429 responses.
    """
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(url, headers=HEADERS, timeout=10)
        except requests.RequestException as e:
            print(f"  Network error fetching {url}: {e}")
            return None, []

        if response.status_code == 429:
            # Rate limited — wait and retry
            wait = RETRY_DELAY * (attempt + 1)
            print(f"  Rate limited. Waiting {wait:.0f}s before retry {attempt + 1}/{MAX_RETRIES}...")
            time.sleep(wait)
            continue

        if response.status_code != 200:
            return None, []

        # Parse and clean the page content
        soup = BeautifulSoup(response.text, "html.parser")
        text = clean_text(soup)

        # Collect internal links, stripping fragments and query strings
        links = []
        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"]
            full_url = urljoin(url, href)
            parsed = urlparse(full_url)

            # Only follow links on the same domain
            if parsed.netloc != urlparse(BASE_URL).netloc:
                continue

            # Strip fragment (#section) and query (?key=val) — normalise the URL
            clean = urlunparse(parsed._replace(fragment="", query=""))
            links.append(clean)

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique_links = []
        for link in links:
            if link not in seen:
                seen.add(link)
                unique_links.append(link)

        return text, unique_links

    # All retries exhausted
    print(f"  Skipping {url} after {MAX_RETRIES} failed attempts.")
    return None, []


# ---------------------------------------------------------------------------
# Section crawl
# ---------------------------------------------------------------------------

# Shared across all sections so pages that appear in multiple sections'
# link graphs are only scraped once.
_global_visited: set[str] = set()


def scrape_section(section_name: str, start_url: str, path_prefix: str) -> None:
    """BFS crawl one section and save all page text to a single .txt file.

    Only follows links whose path starts with path_prefix to avoid crawling
    the entire site.

    Output format per page:
        ============================================================
        SOURCE: https://docs.langchain.com/...
        ============================================================

        {page text}
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / f"{section_name}.txt"

    queue: deque[str] = deque([start_url])
    section_visited: set[str] = set()
    all_text_parts: list[str] = []
    page_count = 0

    print(f"\n[{section_name}] Starting crawl from {start_url}")
    print(f"[{section_name}] Staying within URL prefix: {path_prefix}")

    while queue:
        url = queue.popleft()

        # Skip if already visited (globally or within this section)
        if url in _global_visited or url in section_visited:
            continue

        section_visited.add(url)
        _global_visited.add(url)

        # Only crawl pages within this section's path prefix
        parsed_path = urlparse(url).path
        if not parsed_path.startswith(path_prefix):
            continue

        print(f"  Scraping: {url}")
        text, links = scrape_page(url)

        if text:
            separator = "=" * 60
            all_text_parts.append(
                f"{separator}\nSOURCE: {url}\n{separator}\n\n{text}"
            )
            page_count += 1

        # Add discovered links to the queue (BFS order)
        for link in links:
            if link not in _global_visited and link not in section_visited:
                queue.append(link)

        # Be polite — don't hammer the server
        time.sleep(CRAWL_DELAY)

    # Write all collected text to the output file
    full_text = "\n\n\n".join(all_text_parts)
    output_file.write_text(full_text, encoding="utf-8")
    print(f"[{section_name}] Done: {page_count} pages → {output_file}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Scrape all configured sections."""
    print("Genie Docs Scraper")
    print("=" * 60)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Sections: {', '.join(SECTIONS.keys())}")
    print()

    for section_name, (start_url, path_prefix) in SECTIONS.items():
        scrape_section(section_name, start_url, path_prefix)

    print("\nScraping complete!")
    print("Next step: restart the docs server to index the new content.")
    print("  python -c \"from docs_server.indexer import get_or_create_vectorstore; get_or_create_vectorstore()\"")


if __name__ == "__main__":
    main()
