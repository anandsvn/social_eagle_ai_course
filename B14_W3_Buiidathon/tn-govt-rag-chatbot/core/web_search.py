import re
import time
from typing import Any

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS


class WebSearchFallback:
    """DuckDuckGo web search fallback with automatic keyword retry on empty/throttled hits."""

    def __init__(self, region: str = "in-en", max_results: int = 5) -> None:
        self.region = region
        self.max_results = max_results

    @staticmethod
    def _simplify_query(query: str) -> str:
        """Strip question filler words to create a cleaner keyword search fallback."""
        cleaned = re.sub(r"[^a-zA-Z0-9\s-]", " ", query)
        stopwords = {
            "what", "is", "are", "the", "in", "of", "for", "and", "to", "a",
            "an", "how", "which", "who", "do", "does", "can", "about", "current",
        }
        tokens = [t for t in cleaned.split() if t.lower() not in stopwords]
        return " ".join(tokens[:8]) or query.strip()

    def _run_ddg(self, query: str, limit: int) -> tuple[list[dict[str, Any]], str | None]:
        try:
            with DDGS() as ddgs:
                raw = list(
                    ddgs.text(
                        query,
                        region=self.region,
                        safesearch="moderate",
                        max_results=limit,
                    )
                    or []
                )
            return raw, None
        except Exception as exc:
            return [], f"DuckDuckGo search failed: {exc}"

    def search(self, query: str, max_results: int | None = None) -> dict[str, Any]:
        """Run DuckDuckGo text search; retry once with simplified keywords if 0 hits."""
        limit = max_results or self.max_results
        cleaned_query = " ".join(query.strip().split())

        if not cleaned_query:
            return {
                "query": "",
                "results": [],
                "web_context": "",
                "error": "Empty search query.",
            }

        raw_results, error = self._run_ddg(cleaned_query, limit)
        used_query = cleaned_query

        # Retry once with simplified keywords after a brief pause if throttled / empty
        if not raw_results:
            simplified = self._simplify_query(cleaned_query)
            time.sleep(1.0)
            retry_query = simplified if simplified.lower() != cleaned_query.lower() else cleaned_query
            raw_results, retry_error = self._run_ddg(retry_query, limit)
            used_query = retry_query
            if not raw_results:
                error = retry_error or error or "DuckDuckGo returned 0 results (possible temporary throttling)."
            else:
                error = None

        normalized_results: list[dict[str, str]] = []
        formatted_blocks: list[str] = []

        for idx, item in enumerate(raw_results, start=1):
            title = (item.get("title") or "Untitled").strip()
            url = (item.get("href") or item.get("link") or "").strip()
            snippet = (item.get("body") or item.get("snippet") or "").strip()

            normalized_results.append(
                {"title": title, "url": url, "snippet": snippet}
            )
            formatted_blocks.append(
                f"[Web Result {idx}] {title}\n"
                f"URL: {url}\n"
                f"Snippet: {snippet}"
            )

        return {
            "query": used_query,
            "results": normalized_results,
            "web_context": "\n\n---\n\n".join(formatted_blocks),
            "error": error,
        }
