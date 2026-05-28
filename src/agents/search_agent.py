"""Search agent — queries Scopus, arXiv, and Semantic Scholar concurrently.

Deduplicates results by DOI (or arXiv ID when DOI is absent) and hard-filters
any paper published before MIN_PUBLICATION_YEAR (config default: 2016).
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.messages import HumanMessage

from src.config import settings
from src.graph.state import AcademicAgentState, PaperMetadata
from src.tools.arxiv_tool import search_arxiv, search_semantic_scholar
from src.tools.scopus_tool import search_scopus


def _dedup_key(paper: dict[str, Any]) -> str:
    """Derive a stable deduplication key from a paper dict."""
    doi = (paper.get("doi") or "").strip().lower()
    if doi:
        return f"doi:{doi}"
    arxiv_id = (paper.get("arxiv_id") or "").strip().lower()
    if arxiv_id:
        return f"arxiv:{arxiv_id}"
    # Last resort: normalised title
    title = (paper.get("title") or "").strip().lower()[:80]
    return f"title:{title}"


def _merge_duplicates(
    papers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Deduplicate papers preferring the record with the richest data."""
    seen: dict[str, dict[str, Any]] = {}
    for paper in papers:
        key = _dedup_key(paper)
        if key not in seen:
            seen[key] = paper
        else:
            existing = seen[key]
            # Prefer the record with a longer abstract and a pdf_url
            if len(paper.get("abstract", "")) > len(existing.get("abstract", "")):
                seen[key] = paper
            elif paper.get("pdf_url") and not existing.get("pdf_url"):
                existing["pdf_url"] = paper["pdf_url"]
            elif paper.get("fulltext_url") and not existing.get("fulltext_url"):
                existing["fulltext_url"] = paper["fulltext_url"]
    return list(seen.values())


async def search_node(state: AcademicAgentState) -> dict[str, Any]:
    """Run all three search APIs concurrently and merge results."""
    queries: dict[str, Any] = state.get("search_queries", {})
    if not queries:
        return {"error": "No search_queries in state.", "next_agent": "__end__"}

    max_results: int = int(queries.get("max_results", settings.max_results_per_source))
    scopus_query: str = queries.get("scopus_query", "")
    arxiv_query: str = queries.get("arxiv_query", "")
    s2_query: str = queries.get("semantic_scholar_query", "")

    # Fire all three searches concurrently
    scopus_task = search_scopus(scopus_query, max_results=max_results)
    arxiv_task = search_arxiv(arxiv_query, max_results=max_results)
    s2_task = search_semantic_scholar(s2_query, max_results=max_results)

    (scopus_papers, scopus_errors), (arxiv_papers, arxiv_errors), (s2_papers, s2_errors) = (
        await asyncio.gather(scopus_task, arxiv_task, s2_task)
    )

    all_errors = scopus_errors + arxiv_errors + s2_errors
    all_papers: list[dict[str, Any]] = scopus_papers + arxiv_papers + s2_papers

    # Date floor guard (belt-and-suspenders — each tool also checks)
    all_papers = [p for p in all_papers if p.get("year", 0) >= settings.min_publication_year]

    merged = _merge_duplicates(all_papers)

    # Sort by year descending (most recent first)
    merged.sort(key=lambda p: p.get("year", 0), reverse=True)

    summary = (
        f"Search: Scopus={len(scopus_papers)}, arXiv={len(arxiv_papers)}, "
        f"S2={len(s2_papers)} → {len(merged)} unique papers after dedup "
        f"(≥{settings.min_publication_year})."
    )
    if all_errors:
        summary += f" Errors: {len(all_errors)}."

    # Cast to PaperMetadata TypedDict — runtime dicts are already shaped correctly
    paper_metadata: list[PaperMetadata] = merged  # type: ignore[assignment]

    return {
        "paper_metadata": paper_metadata,
        "search_errors": all_errors,
        "next_agent": "fetcher_agent",
        "messages": [HumanMessage(content=summary)],
    }
