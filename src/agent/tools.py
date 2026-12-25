"""Research tools with Pydantic schemas, local RAG retrieval, and defensive error handling."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from langchain_core.tools import tool
from pydantic import BaseModel, Field

# Project root & local knowledge base folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
    "or", "our", "please", "should", "tell", "that", "the", "their", "this",
    "to", "us", "was", "we", "what", "when", "where", "which", "who", "why",
    "with", "you", "your", "about", "into", "using", "use", "explain",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9_+-]{2,}", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def _load_kb_chunks(kb_dir: Path | None = None) -> list[dict[str, Any]]:
    """Split local markdown/text files into semantic section chunks."""
    directory = kb_dir or KNOWLEDGE_BASE_DIR
    if not directory.exists():
        return []

    chunks: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.md")):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        doc_title = path.stem.replace("_", " ").title()
        h1_match = re.search(r"^#\s+(.+)$", raw, flags=re.MULTILINE)
        if h1_match:
            doc_title = h1_match.group(1).strip()

        # Split by H2 headings to keep cohesive research passages
        sections = re.split(r"(?m)^##\s+", raw)
        for idx, section in enumerate(sections):
            cleaned = section.strip()
            if not cleaned:
                continue
            lines = cleaned.splitlines()
            if idx == 0 and lines[0].startswith("# "):
                # Document intro (skip if it's only the title line)
                body = "\n".join(lines[1:]).strip()
                if not body:
                    continue
                sec_title = "Overview"
            else:
                sec_title = lines[0].strip()
                body = "\n".join(lines[1:]).strip() or sec_title

            slug = re.sub(r"[^a-z0-9]+", "-", sec_title.lower()).strip("-")
            chunks.append(
                {
                    "doc_title": doc_title,
                    "section_title": sec_title,
                    "title": f"{doc_title} — {sec_title}",
                    "location": f"knowledge_base/{path.name}#{slug}",
                    "content": body,
                    "tokens": _tokenize(f"{doc_title} {sec_title} {body}"),
                    "heading_tokens": set(_tokenize(f"{doc_title} {sec_title}")),
                }
            )
    return chunks


# ---------------------------------------------------------------------------
# Tool Input Schemas
# ---------------------------------------------------------------------------
class KnowledgeBaseInput(BaseModel):
    query: str = Field(
        description="Search keywords or research question to look up in local documents."
    )
    max_results: int = Field(
        default=3,
        ge=1,
        le=6,
        description="Maximum number of matching document sections to return.",
    )


class WebSearchInput(BaseModel):
    query: str = Field(
        description="Concise web search query for current facts, papers, or benchmarks."
    )
    max_results: int = Field(
        default=4,
        ge=1,
        le=6,
        description="Maximum number of web search results to return.",
    )


class FetchWebpageInput(BaseModel):
    url: str = Field(
        description="Full http:// or https:// URL of the webpage to inspect."
    )


# ---------------------------------------------------------------------------
# Tool Implementations
# ---------------------------------------------------------------------------
@tool("search_knowledge_base", args_schema=KnowledgeBaseInput)
def search_knowledge_base(query: str, max_results: int = 3) -> str:
    """Search the local curated research knowledge base using weighted TF-IDF scoring.

    Best for internal domain docs on LangGraph patterns, enterprise ERP/WMS/MES AI
    agents, RAG citations, and LLM tool-calling reliability.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return json.dumps(
            {
                "status": "error",
                "tool": "search_knowledge_base",
                "error_type": "empty_query",
                "message": "Search query cannot be empty.",
                "results": [],
            }
        )

    chunks = _load_kb_chunks()
    if not chunks:
        return json.dumps(
            {
                "status": "error",
                "tool": "search_knowledge_base",
                "error_type": "missing_knowledge_base",
                "message": f"No documents found in {KNOWLEDGE_BASE_DIR}.",
                "results": [],
            }
        )

    query_tokens = _tokenize(cleaned_query)
    if not query_tokens:
        query_tokens = cleaned_query.lower().split()

    # Inverse document frequency across chunks
    num_docs = len(chunks)
    doc_freq: Counter[str] = Counter()
    for chunk in chunks:
        for token in set(chunk["tokens"]):
            doc_freq[token] += 1

    scored: list[tuple[float, dict[str, Any]]] = []
    lowered_query = cleaned_query.lower()

    for chunk in chunks:
        tf = Counter(chunk["tokens"])
        doc_len = max(len(chunk["tokens"]), 1)
        score = 0.0
        for q_tok in query_tokens:
            if q_tok in tf:
                idf = math.log((num_docs + 1) / (doc_freq[q_tok] + 1)) + 1.0
                tf_norm = tf[q_tok] / (tf[q_tok] + 0.5 + 0.5 * (doc_len / 80.0))
                score += tf_norm * idf
            if q_tok in chunk["heading_tokens"]:
                score += 1.4  # Boost exact heading matches
            # Partial prefix match for technical variants (e.g., checkpoint -> checkpointing)
            elif any(tok.startswith(q_tok) or q_tok.startswith(tok) for tok in chunk["heading_tokens"] if len(tok) >= 4 and len(q_tok) >= 4):
                score += 0.6

        if lowered_query in chunk["content"].lower() or lowered_query in chunk["title"].lower():
            score += 2.0

        if score > 0.0:
            scored.append((round(score, 3), chunk))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_hits = scored[:max_results]

    if not top_hits:
        return json.dumps(
            {
                "status": "empty",
                "tool": "search_knowledge_base",
                "query": cleaned_query,
                "message": "No matching local documents found for this query.",
                "results": [],
            }
        )

    results = [
        {
            "title": chunk["title"],
            "location": chunk["location"],
            "snippet": chunk["content"][:900],
            "score": score,
            "retrieved_at": _utc_now(),
        }
        for score, chunk in top_hits
    ]
    return json.dumps(
        {
            "status": "ok",
            "tool": "search_knowledge_base",
            "query": cleaned_query,
            "results": results,
        }
    )


def _clean_web_url(raw_url: str) -> str | None:
    """Keep only canonical http(s) URLs and reject relative/ad redirect paths like '/go/v1/...'."""
    url = (raw_url or "").strip()
    if not url:
        return None
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or "." not in parsed.netloc:
        return None
    lowered = url.lower()
    if "duckduckgo.com/y.js" in lowered or "bing.com/aclick" in lowered:
        return None
    return url


@tool("web_search", args_schema=WebSearchInput)
def web_search(query: str, max_results: int = 4) -> str:
    """Run a live DuckDuckGo web search for up-to-date external information and sources.

    Returns structured JSON and gracefully reports network, timeout, or rate-limit
    failures instead of raising unhandled exceptions.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return json.dumps(
            {
                "status": "error",
                "tool": "web_search",
                "error_type": "empty_query",
                "message": "Web search query cannot be empty.",
                "results": [],
            }
        )

    if os.getenv("ENABLE_LIVE_WEB_SEARCH", "true").strip().lower() in {"0", "false", "no"}:
        return json.dumps(
            {
                "status": "error",
                "tool": "web_search",
                "error_type": "web_search_disabled",
                "message": (
                    "Live web search is disabled via ENABLE_LIVE_WEB_SEARCH=false; "
                    "falling back to local knowledge base."
                ),
                "results": [],
            }
        )

    timeout = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "8"))

    try:
        try:
            from ddgs import DDGS
        except ImportError:  # Backward compatibility if older package installed
            from duckduckgo_search import DDGS  # type: ignore

        def _collect_clean(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            cleaned_list: list[dict[str, Any]] = []
            seen_urls: set[str] = set()
            for item in items:
                raw_url = item.get("href") or item.get("link") or item.get("url") or ""
                url = _clean_web_url(str(raw_url))
                if not url or url.lower() in seen_urls:
                    continue
                seen_urls.add(url.lower())
                title = str(item.get("title") or "Web Result").strip()
                snippet = str(item.get("body") or item.get("snippet") or "").strip()
                cleaned_list.append(
                    {
                        "title": title,
                        "location": url,
                        "snippet": snippet[:700],
                        "retrieved_at": _utc_now(),
                    }
                )
                if len(cleaned_list) >= max_results:
                    break
            return cleaned_list

        fetch_limit = min(max(max_results * 2, 6), 12)
        results: list[dict[str, Any]] = []
        with DDGS(timeout=timeout) as ddgs:
            # Prefer backends that return direct canonical https:// URLs first
            for backend_choice in ("duckduckgo,brave,wikipedia", "auto"):
                try:
                    raw_results = list(
                        ddgs.text(
                            cleaned_query,
                            max_results=fetch_limit,
                            backend=backend_choice,
                        )
                    )
                except TypeError:
                    raw_results = list(ddgs.text(cleaned_query, max_results=fetch_limit))
                except Exception:
                    if backend_choice != "auto":
                        continue
                    raise
                results = _collect_clean(raw_results)
                if results:
                    break

        if not results:
            return json.dumps(
                {
                    "status": "empty",
                    "tool": "web_search",
                    "query": cleaned_query,
                    "message": "Live web search returned no valid http(s) results.",
                    "results": [],
                }
            )

        return json.dumps(
            {
                "status": "ok",
                "tool": "web_search",
                "query": cleaned_query,
                "results": results,
            }
        )
    except Exception as exc:
        return json.dumps(
            {
                "status": "error",
                "tool": "web_search",
                "query": cleaned_query,
                "error_type": type(exc).__name__,
                "message": (
                    f"Live web search failed ({type(exc).__name__}: {exc}). "
                    "Consider falling back to search_knowledge_base."
                ),
                "results": [],
            }
        )


@tool("fetch_webpage", args_schema=FetchWebpageInput)
def fetch_webpage(url: str) -> str:
    """Fetch and extract readable text from a specific http(s) webpage URL.

    Validates URL format and catches timeouts, DNS errors, and HTTP 4xx/5xx codes
    gracefully so the agent can recover cleanly.
    """
    cleaned_url = (url or "").strip()
    parsed = urlparse(cleaned_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or "." not in parsed.netloc:
        return json.dumps(
            {
                "status": "error",
                "tool": "fetch_webpage",
                "url": cleaned_url,
                "error_type": "invalid_url",
                "message": (
                    f"Invalid URL '{cleaned_url}'. Must include a valid http:// or "
                    "https:// domain."
                ),
                "results": [],
            }
        )

    timeout = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "8"))
    headers = {
        "User-Agent": (
            "LangGraphResearchAssistant/1.0 (+https://github.com/research-assistant-agent)"
        )
    }

    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
            resp = client.get(cleaned_url)
            resp.raise_for_status()

        content_type = resp.headers.get("content-type", "")
        if "text/html" in content_type or "<html" in resp.text[:400].lower():
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
                tag.decompose()
            title = (
                soup.title.string.strip()
                if soup.title and soup.title.string
                else parsed.netloc
            )
            text = re.sub(r"\s+", " ", soup.get_text(separator=" ")).strip()
        else:
            title = parsed.netloc
            text = re.sub(r"\s+", " ", resp.text).strip()

        if not text:
            return json.dumps(
                {
                    "status": "empty",
                    "tool": "fetch_webpage",
                    "url": cleaned_url,
                    "message": "Webpage loaded successfully but contained no readable text.",
                    "results": [],
                }
            )

        return json.dumps(
            {
                "status": "ok",
                "tool": "fetch_webpage",
                "url": cleaned_url,
                "results": [
                    {
                        "title": title[:160],
                        "location": str(resp.url),
                        "snippet": text[:1800],
                        "retrieved_at": _utc_now(),
                    }
                ],
            }
        )
    except httpx.TimeoutException:
        return json.dumps(
            {
                "status": "error",
                "tool": "fetch_webpage",
                "url": cleaned_url,
                "error_type": "timeout",
                "message": f"Request to '{cleaned_url}' timed out after {timeout:.0f}s.",
                "results": [],
            }
        )
    except httpx.HTTPStatusError as exc:
        return json.dumps(
            {
                "status": "error",
                "tool": "fetch_webpage",
                "url": cleaned_url,
                "error_type": f"http_{exc.response.status_code}",
                "message": (
                    f"URL '{cleaned_url}' returned HTTP {exc.response.status_code}."
                ),
                "results": [],
            }
        )
    except Exception as exc:
        return json.dumps(
            {
                "status": "error",
                "tool": "fetch_webpage",
                "url": cleaned_url,
                "error_type": type(exc).__name__,
                "message": f"Could not reach '{cleaned_url}' ({type(exc).__name__}).",
                "results": [],
            }
        )


ALL_TOOLS = [search_knowledge_base, web_search, fetch_webpage]
TOOL_REGISTRY = {t.name: t for t in ALL_TOOLS}


def parse_tool_payload(tool_name: str, raw_output: str) -> dict[str, Any]:
    """Safely decode a JSON tool response into a normalized dictionary."""
    try:
        data = json.loads(raw_output)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {
        "status": "error",
        "tool": tool_name,
        "error_type": "malformed_tool_output",
        "message": f"Tool '{tool_name}' returned non-JSON output.",
        "results": [],
    }
