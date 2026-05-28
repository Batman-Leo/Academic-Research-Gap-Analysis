"""Parser agent — converts fetched content into structured ParsedPaper objects.

Routing by content_type:
  "pdf"           → pdfplumber extraction + section splitter
  "xml" / "html"  → BeautifulSoup extraction + section splitter
  "abstract_only" → abstract stored as-is; all section fields left empty

Also upserts paper metadata into the SQLite `papers` table.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import HumanMessage

from src.graph.state import AcademicAgentState, FetchedContent, PaperMetadata, ParsedPaper
from src.tools.db_tool import upsert_records
from src.tools.pdf_tool import extract_sections_from_text, extract_text_from_html, extract_text_from_pdf


def _find_metadata(doi: str, arxiv_id: str, all_meta: list[PaperMetadata]) -> PaperMetadata | None:
    """Find the matching PaperMetadata for a FetchedContent record."""
    for m in all_meta:
        if doi and m.get("doi") == doi:
            return m
        if arxiv_id and m.get("arxiv_id") == arxiv_id:
            return m
    return None


def _parse_one(
    fetched: FetchedContent,
    meta: PaperMetadata,
) -> tuple[ParsedPaper | None, str | None]:
    """Parse a single FetchedContent into a ParsedPaper.

    Returns (parsed_paper, error_string_or_None).
    """
    ctype = fetched.get("content_type", "abstract_only")
    abstract = meta.get("abstract", "") or ""

    empty_sections = dict(
        introduction="",
        methodology="",
        results="",
        limitations="",
        future_work="",
        conclusion="",
        full_text="",
    )

    base = dict(
        doi=meta.get("doi", ""),
        arxiv_id=meta.get("arxiv_id", ""),
        title=meta.get("title", ""),
        authors=meta.get("authors", []),
        year=meta.get("year", 0),
        journal=meta.get("journal", ""),
        abstract=abstract,
    )

    if ctype == "abstract_only":
        return ParsedPaper(**base, **empty_sections, parse_method="abstract_only"), None  # type: ignore[arg-type]

    if ctype == "pdf":
        pdf_bytes = fetched.get("raw_bytes")
        if not pdf_bytes:
            return ParsedPaper(**base, **empty_sections, parse_method="abstract_only"), "PDF bytes missing"  # type: ignore[arg-type]
        try:
            full_text, sections = extract_text_from_pdf(pdf_bytes)
            return ParsedPaper(
                **base,  # type: ignore[arg-type]
                introduction=sections.get("introduction", ""),
                methodology=sections.get("methodology", ""),
                results=sections.get("results", ""),
                limitations=sections.get("limitations", ""),
                future_work=sections.get("future_work", ""),
                conclusion=sections.get("conclusion", ""),
                full_text=full_text[:30_000],   # cap to avoid bloated state
                parse_method="pdf",
            ), None
        except Exception as exc:  # noqa: BLE001
            return ParsedPaper(**base, **empty_sections, parse_method="abstract_only"), f"PDF parse error: {exc}"  # type: ignore[arg-type]

    if ctype in ("xml", "html"):
        raw_text = fetched.get("raw_text", "") or ""
        if not raw_text:
            return ParsedPaper(**base, **empty_sections, parse_method="abstract_only"), "XML/HTML text empty"  # type: ignore[arg-type]
        try:
            if ctype == "xml":
                # XML from ScienceDirect is already plain text after xmltodict extraction
                full_text = raw_text
                sections = extract_sections_from_text(full_text)
            else:
                full_text, sections = extract_text_from_html(raw_text)

            return ParsedPaper(
                **base,  # type: ignore[arg-type]
                introduction=sections.get("introduction", ""),
                methodology=sections.get("methodology", ""),
                results=sections.get("results", ""),
                limitations=sections.get("limitations", ""),
                future_work=sections.get("future_work", ""),
                conclusion=sections.get("conclusion", ""),
                full_text=full_text[:30_000],
                parse_method=ctype,
            ), None
        except Exception as exc:  # noqa: BLE001
            return ParsedPaper(**base, **empty_sections, parse_method="abstract_only"), f"HTML/XML parse error: {exc}"  # type: ignore[arg-type]

    return None, f"Unknown content_type: {ctype}"


async def _persist_papers(parsed: list[ParsedPaper]) -> int:
    """Upsert parsed papers into SQLite `papers` table."""
    if not parsed:
        return 0
    rows = [
        {
            "id": (p["doi"] or p["arxiv_id"] or p["title"][:40]),
            "doi": p["doi"],
            "arxiv_id": p["arxiv_id"],
            "title": p["title"],
            "authors": json.dumps(p["authors"]),
            "year": str(p["year"]),
            "journal": p["journal"],
            "abstract": p["abstract"][:2000],
            "limitations": p["limitations"][:3000],
            "future_work": p["future_work"][:3000],
            "conclusion": p["conclusion"][:3000],
            "parse_method": p["parse_method"],
            "parsed_at": datetime.now(UTC).isoformat(),
        }
        for p in parsed
    ]
    result = await upsert_records.ainvoke({"table": "papers", "records": rows})  # type: ignore[attr-defined]
    return result.get("inserted", 0)


async def parser_node(state: AcademicAgentState) -> dict[str, Any]:
    """Parse all fetched contents and persist to DB."""
    fetched_list: list[FetchedContent] = state.get("fetched_contents", [])
    all_meta: list[PaperMetadata] = state.get("paper_metadata", [])

    if not fetched_list:
        return {
            "parsed_papers": [],
            "parse_errors": ["No fetched content to parse."],
            "next_agent": "gap_analyzer",
            "messages": [HumanMessage(content="Parser: nothing to parse.")],
        }

    parsed_papers: list[ParsedPaper] = []
    parse_errors: list[str] = []

    for fetched in fetched_list:
        doi = fetched.get("doi", "")
        arxiv_id = fetched.get("arxiv_id", "")
        meta = _find_metadata(doi, arxiv_id, all_meta)
        if not meta:
            parse_errors.append(f"No metadata found for doi={doi} arxiv={arxiv_id}")
            continue

        parsed, err = _parse_one(fetched, meta)
        if parsed:
            parsed_papers.append(parsed)
        if err:
            parse_errors.append(f"{meta.get('title', doi)}: {err}")

    db_count = await _persist_papers(parsed_papers)

    full_text_count = sum(1 for p in parsed_papers if p["parse_method"] != "abstract_only")
    summary = (
        f"Parser: {len(parsed_papers)} papers parsed "
        f"({full_text_count} full-text, "
        f"{len(parsed_papers) - full_text_count} abstract-only). "
        f"{db_count} rows upserted into DB."
    )

    return {
        "parsed_papers": parsed_papers,
        "parse_errors": parse_errors,
        "db_records_inserted": db_count,
        "next_agent": "gap_analyzer",
        "messages": [HumanMessage(content=summary)],
    }
