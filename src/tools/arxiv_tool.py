"""arXiv API tool — search preprints and return normalised paper metadata.

Uses the official ``arxiv`` Python package which wraps the arXiv Atom API.
No authentication required.

arXiv API docs: https://info.arxiv.org/help/api/index.html
"""

from __future__ import annotations

import asyncio
from typing import Any

import arxiv

from src.config import settings

# arXiv categories most relevant to EV / ML / AI / CS research
_DEFAULT_CATEGORIES = [
    "cs.LG",   # Machine Learning
    "cs.AI",   # Artificial Intelligence
    "eess.SY", # Systems and Control
    "stat.ML", # Statistics - Machine Learning
]


def _normalise_entry(result: arxiv.Result) -> dict[str, Any] | None:
    """Convert an arxiv.Result to our normalised paper dict."""
    year = result.published.year if result.published else 0
    if year < settings.min_publication_year:
        return None

    arxiv_id = result.entry_id.split("/abs/")[-1].split("v")[0]  # strip version
    doi = result.doi or ""

    return {
        "doi": doi.strip(),
        "arxiv_id": arxiv_id,
        "title": result.title.strip().replace("\n", " "),
        "authors": [a.name for a in result.authors],
        "year": year,
        "journal": result.journal_ref or "arXiv preprint",
        "abstract": result.summary.strip().replace("\n", " "),
        "source": "arxiv",
        "pdf_url": result.pdf_url,
        "fulltext_url": result.entry_id,
        "open_access": True,  # arXiv is always open access
    }


async def search_arxiv(
    query: str,
    max_results: int = 25,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Search arXiv and return normalised paper metadata.

    The search runs in a thread pool executor because the ``arxiv`` package
    uses synchronous HTTP calls.

    Args:
        query: arXiv search query string.
            Example: ``"EV charging demand prediction graph neural network"``
        max_results: Maximum number of results to fetch.

    Returns:
        (papers, errors)
    """
    papers: list[dict[str, Any]] = []
    errors: list[str] = []

    def _sync_search() -> list[arxiv.Result]:
        client = arxiv.Client(page_size=min(max_results, 100), delay_seconds=1.0)
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        return list(client.results(search))

    try:
        loop = asyncio.get_event_loop()
        results: list[arxiv.Result] = await loop.run_in_executor(None, _sync_search)

        for result in results:
            normalised = _normalise_entry(result)
            if normalised:
                papers.append(normalised)

    except Exception as exc:  # noqa: BLE001
        errors.append(f"arXiv search error: {exc}")

    return papers, errors


async def fetch_arxiv_pdf_bytes(arxiv_id: str) -> tuple[bytes | None, str | None]:
    """Download the PDF for an arXiv paper by its ID.

    Args:
        arxiv_id: The arXiv paper ID, e.g. ``"2301.01234"``.

    Returns:
        (pdf_bytes, error)
    """
    import httpx

    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
    try:
        async with httpx.AsyncClient(
            timeout=settings.http_timeout,
            follow_redirects=True,
            headers={"User-Agent": settings.http_user_agent},
        ) as client:
            resp = await client.get(pdf_url)
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "")
            if "pdf" not in content_type and len(resp.content) < 1000:
                return None, f"arXiv returned non-PDF response for {arxiv_id}"
            return resp.content, None
    except Exception as exc:  # noqa: BLE001
        return None, f"arXiv PDF download error for {arxiv_id}: {exc}"


async def search_semantic_scholar(
    query: str,
    max_results: int = 25,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Search Semantic Scholar and return normalised paper metadata.

    Semantic Scholar API docs: https://api.semanticscholar.org/api-docs/

    Args:
        query: Free-text search query.
        max_results: Maximum results (API cap: 100 per request).

    Returns:
        (papers, errors)
    """
    import httpx

    papers: list[dict[str, Any]] = []
    errors: list[str] = []

    base_url = "https://api.semanticscholar.org/graph/v1/paper/search"
    fields = (
        "title,authors,year,externalIds,abstract,journal,"
        "openAccessPdf,isOpenAccess,publicationDate"
    )
    headers: dict[str, str] = {"Accept": "application/json"}
    if settings.semantic_scholar_api_key:
        headers["x-api-key"] = settings.semantic_scholar_api_key

    params = {
        "query": query,
        "limit": min(max_results, 100),
        "fields": fields,
    }

    try:
        async with httpx.AsyncClient(timeout=settings.http_timeout) as client:
            resp = await client.get(base_url, params=params, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        for item in data.get("data", []):
            year = item.get("year") or 0
            if year < settings.min_publication_year:
                continue

            ext_ids: dict[str, str] = item.get("externalIds") or {}
            doi = ext_ids.get("DOI", "") or ""
            arxiv_id = ext_ids.get("ArXiv", "") or ""

            open_access_pdf: dict[str, str] | None = item.get("openAccessPdf")
            pdf_url = open_access_pdf.get("url") if open_access_pdf else None

            journal_info: dict[str, str] | None = item.get("journal")
            journal = (journal_info.get("name", "") if journal_info else "") or "Unknown"

            authors_raw: list[dict[str, str]] = item.get("authors") or []
            authors = [a.get("name", "") for a in authors_raw]

            papers.append(
                {
                    "doi": doi.strip(),
                    "arxiv_id": arxiv_id.strip(),
                    "title": (item.get("title") or "").strip(),
                    "authors": authors,
                    "year": year,
                    "journal": journal.strip(),
                    "abstract": (item.get("abstract") or "").strip(),
                    "source": "semantic_scholar",
                    "pdf_url": pdf_url,
                    "fulltext_url": None,
                    "open_access": item.get("isOpenAccess", False),
                }
            )

    except Exception as exc:  # noqa: BLE001
        errors.append(f"Semantic Scholar search error: {exc}")

    return papers, errors
