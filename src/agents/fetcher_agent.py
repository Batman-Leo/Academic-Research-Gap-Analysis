"""Fetcher agent — downloads full-text content for each paper.

Priority order per paper:
  1. ScienceDirect XML API  (Elsevier papers + insttoken)
  2. Direct open-access PDF URL (from Semantic Scholar / publisher)
  3. arXiv PDF               (arXiv-sourced papers)
  4. Abstract-only fallback  (no full-text available)

All downloads are concurrent with a semaphore to avoid hammering APIs.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from langchain_core.messages import HumanMessage

from src.config import settings
from src.graph.state import AcademicAgentState, FetchedContent, PaperMetadata
from src.tools.arxiv_tool import fetch_arxiv_pdf_bytes
from src.tools.scopus_tool import fetch_sciencedirect_fulltext

_SEMAPHORE_LIMIT = 4   # concurrent downloads


async def _fetch_one(
    paper: PaperMetadata,
    sem: asyncio.Semaphore,
) -> FetchedContent:
    """Attempt to fetch full-text for a single paper, in priority order."""
    doi = paper.get("doi", "")
    arxiv_id = paper.get("arxiv_id", "")

    async with sem:
        # ── 1. ScienceDirect XML ──────────────────────────────────────────────
        if doi and paper.get("source") == "scopus" and settings.scopus_inst_token:
            text, err = await fetch_sciencedirect_fulltext(doi)
            if text:
                return FetchedContent(
                    doi=doi,
                    arxiv_id=arxiv_id,
                    content_type="xml",
                    raw_bytes=None,
                    raw_text=text,
                    fetch_error=None,
                )

        # ── 2. Open-access PDF from recorded url ─────────────────────────────
        pdf_url: str | None = paper.get("pdf_url")
        if pdf_url:
            pdf_bytes, err = await _download_pdf(pdf_url)
            if pdf_bytes:
                return FetchedContent(
                    doi=doi,
                    arxiv_id=arxiv_id,
                    content_type="pdf",
                    raw_bytes=pdf_bytes,
                    raw_text=None,
                    fetch_error=None,
                )

        # ── 3. arXiv PDF ──────────────────────────────────────────────────────
        if arxiv_id:
            pdf_bytes, err = await fetch_arxiv_pdf_bytes(arxiv_id)
            if pdf_bytes:
                return FetchedContent(
                    doi=doi,
                    arxiv_id=arxiv_id,
                    content_type="pdf",
                    raw_bytes=pdf_bytes,
                    raw_text=None,
                    fetch_error=None,
                )

        # ── 4. Fallback — abstract only ───────────────────────────────────────
        return FetchedContent(
            doi=doi,
            arxiv_id=arxiv_id,
            content_type="abstract_only",
            raw_bytes=None,
            raw_text=paper.get("abstract", ""),
            fetch_error="No full-text source available; using abstract only.",
        )


async def _download_pdf(url: str) -> tuple[bytes | None, str | None]:
    """Download a PDF from an arbitrary URL."""
    try:
        async with httpx.AsyncClient(
            timeout=settings.http_timeout,
            follow_redirects=True,
            headers={"User-Agent": settings.http_user_agent},
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "")
            # Accept if content-type is PDF or payload is large enough to be a real PDF
            if "pdf" in content_type or resp.content[:4] == b"%PDF":
                return resp.content, None
            return None, f"Expected PDF but got {content_type} from {url}"
    except Exception as exc:  # noqa: BLE001
        return None, f"PDF download error ({url}): {exc}"


async def fetcher_node(state: AcademicAgentState) -> dict[str, Any]:
    """Fetch full-text for all papers concurrently."""
    papers: list[PaperMetadata] = state.get("paper_metadata", [])
    if not papers:
        return {
            "fetch_errors": ["No papers to fetch — search returned nothing."],
            "next_agent": "parser_agent",
            "messages": [HumanMessage(content="Fetcher: no papers to fetch.")],
        }

    sem = asyncio.Semaphore(_SEMAPHORE_LIMIT)
    tasks = [_fetch_one(p, sem) for p in papers]
    results: list[FetchedContent] = await asyncio.gather(*tasks)

    full_text_count = sum(1 for r in results if r["content_type"] != "abstract_only")
    abstract_only_count = len(results) - full_text_count

    summary = (
        f"Fetcher: {len(results)} papers — "
        f"{full_text_count} with full-text, "
        f"{abstract_only_count} abstract-only."
    )

    return {
        "fetched_contents": results,
        "fetch_errors": [r["fetch_error"] for r in results if r.get("fetch_error")],
        "next_agent": "parser_agent",
        "messages": [HumanMessage(content=summary)],
    }
