"""Elsevier Scopus API tool — search for papers and retrieve full-text via ScienceDirect.

Scopus API docs:  https://dev.elsevier.com/sc_apis.html
ScienceDirect API: https://dev.elsevier.com/sd_apis.html

Authentication:
  - SCOPUS_API_KEY   : required for all calls
  - SCOPUS_INST_TOKEN: optional; enables full-text retrieval from ScienceDirect
"""

from __future__ import annotations

import re
from typing import Any

import httpx
import xmltodict

from src.config import settings

_SCOPUS_SEARCH_URL = "https://api.elsevier.com/content/search/scopus"
_SCIDIR_ARTICLE_URL = "https://api.elsevier.com/content/article/doi/{doi}"
_SCIDIR_ENTITLEMENT_URL = "https://api.elsevier.com/content/article/entitlement/doi/{doi}"


def _auth_headers(full_text: bool = False) -> dict[str, str]:
    headers: dict[str, str] = {
        "X-ELS-APIKey": settings.scopus_api_key,
        "Accept": "application/json",
    }
    if full_text and settings.scopus_inst_token:
        headers["X-ELS-Insttoken"] = settings.scopus_inst_token
    return headers


def _parse_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a raw Scopus search entry to a normalised dict."""
    try:
        year_str = entry.get("prism:coverDate", "0000")[:4]
        year = int(year_str) if year_str.isdigit() else 0
        if year < settings.min_publication_year:
            return None

        # Author list
        creators = entry.get("dc:creator", "") or ""
        if isinstance(creators, list):
            authors = [c.get("$", "") for c in creators if isinstance(c, dict)]
        else:
            authors = [str(creators)] if creators else []

        doi = entry.get("prism:doi", "") or ""
        # Elsevier article links
        links: list[dict[str, str]] = entry.get("link", []) or []
        fulltext_url: str | None = None
        for lnk in links:
            if isinstance(lnk, dict) and lnk.get("@ref") == "scidir":
                fulltext_url = lnk.get("@href")
                break

        return {
            "doi": doi.strip(),
            "arxiv_id": "",
            "title": entry.get("dc:title", "").strip(),
            "authors": authors,
            "year": year,
            "journal": entry.get("prism:publicationName", "").strip(),
            "abstract": entry.get("dc:description", "").strip(),
            "source": "scopus",
            "pdf_url": None,
            "fulltext_url": fulltext_url,
            "open_access": entry.get("openaccessFlag", "false").lower() == "true",
        }
    except Exception:  # noqa: BLE001
        return None


async def search_scopus(
    query: str,
    max_results: int = 25,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Search Scopus and return normalised paper metadata.

    Args:
        query: Scopus query string, e.g. ``TITLE-ABS-KEY(EV charging prediction)``.
        max_results: Maximum number of results to return.

    Returns:
        (papers, errors) — papers is a list of normalised dicts;
        errors is a list of human-readable error strings.
    """
    if not settings.scopus_api_key:
        return [], ["SCOPUS_API_KEY not configured — skipping Scopus search."]

    params = {
        "query": query,
        "count": min(max_results, 200),
        "sort": "relevancy",
        "field": (
            "dc:title,dc:creator,prism:publicationName,prism:doi,"
            "prism:coverDate,dc:description,openaccessFlag,link"
        ),
    }

    papers: list[dict[str, Any]] = []
    errors: list[str] = []

    try:
        async with httpx.AsyncClient(timeout=settings.http_timeout) as client:
            resp = await client.get(
                _SCOPUS_SEARCH_URL,
                params=params,
                headers=_auth_headers(),
            )
            resp.raise_for_status()
            data = resp.json()

        entries = (
            data.get("search-results", {})
            .get("entry", [])
        )
        if isinstance(entries, dict):
            entries = [entries]

        for entry in entries:
            parsed = _parse_entry(entry)
            if parsed:
                papers.append(parsed)

    except httpx.HTTPStatusError as exc:
        errors.append(f"Scopus HTTP {exc.response.status_code}: {exc.response.text[:200]}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Scopus search error: {exc}")

    return papers, errors


async def fetch_sciencedirect_fulltext(doi: str) -> tuple[str | None, str | None]:
    """Retrieve full-text XML from ScienceDirect for a given DOI.

    Requires SCOPUS_API_KEY + SCOPUS_INST_TOKEN.

    Returns:
        (plain_text, error) — plain_text is None on failure.
    """
    if not settings.scopus_api_key or not settings.scopus_inst_token:
        return None, "ScienceDirect full-text requires both SCOPUS_API_KEY and SCOPUS_INST_TOKEN."

    url = _SCIDIR_ARTICLE_URL.format(doi=doi)
    headers = {**_auth_headers(full_text=True), "Accept": "text/xml"}

    try:
        async with httpx.AsyncClient(timeout=settings.http_timeout) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()

        # xmltodict → flat text extraction
        parsed = xmltodict.parse(resp.text, force_list=("para",))
        text = _extract_text_from_xml(parsed)
        return text, None

    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code == 401:
            return None, f"ScienceDirect 401: invalid API key or insttoken for DOI {doi}."
        if code == 403:
            return None, f"ScienceDirect 403: no institutional entitlement for DOI {doi}."
        if code == 404:
            return None, f"ScienceDirect 404: article not found for DOI {doi}."
        return None, f"ScienceDirect HTTP {code} for DOI {doi}: {exc.response.text[:200]}"
    except Exception as exc:  # noqa: BLE001
        return None, f"ScienceDirect error for DOI {doi}: {exc}"


def _extract_text_from_xml(obj: Any, _depth: int = 0) -> str:
    """Recursively extract plain text from an xmltodict-parsed object."""
    if _depth > 30:
        return ""
    if isinstance(obj, str):
        return obj.strip()
    if isinstance(obj, list):
        return " ".join(_extract_text_from_xml(item, _depth + 1) for item in obj)
    if isinstance(obj, dict):
        parts = []
        for key, val in obj.items():
            if key.startswith("@"):
                continue
            parts.append(_extract_text_from_xml(val, _depth + 1))
        return " ".join(p for p in parts if p)
    return ""
