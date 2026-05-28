"""Shared state schema for the academic research gap analysis workflow.

All agent nodes read from and write to AcademicAgentState.  LangGraph merges
partial updates returned by each node rather than replacing the whole state.
"""

from __future__ import annotations

from typing import Annotated, Any

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class PaperMetadata(TypedDict):
    """Lightweight record returned by a search API before full-text is fetched."""

    doi: str                        # primary identifier; empty string if unavailable
    arxiv_id: str                   # arXiv identifier, e.g. "2301.01234"
    title: str
    authors: list[str]
    year: int
    journal: str                    # journal / conference / "arXiv preprint"
    abstract: str
    source: str                     # "scopus" | "arxiv" | "semantic_scholar"
    pdf_url: str | None             # direct PDF link if known
    fulltext_url: str | None        # ScienceDirect / publisher HTML URL
    open_access: bool


class FetchedContent(TypedDict):
    """Raw downloaded content for a single paper."""

    doi: str
    arxiv_id: str
    content_type: str               # "pdf" | "html" | "xml" | "abstract_only"
    raw_bytes: bytes | None         # PDF binary
    raw_text: str | None            # HTML/XML/plain text string
    fetch_error: str | None


class ParsedPaper(TypedDict):
    """Structured text extracted from a paper, ready for gap analysis."""

    doi: str
    arxiv_id: str
    title: str
    authors: list[str]
    year: int
    journal: str
    abstract: str
    introduction: str
    methodology: str
    results: str
    limitations: str                # most important for gap analysis
    future_work: str                # most important for gap analysis
    conclusion: str
    full_text: str                  # concatenated full text (fallback)
    parse_method: str               # "pdf" | "html" | "xml" | "abstract_only"


class SupportingQuote(TypedDict):
    """A verbatim quote from a paper that evidences a research gap."""

    doi: str
    arxiv_id: str
    title: str
    year: int
    section: str                    # "limitations" | "future_work" | "conclusion" | "abstract"
    quote: str                      # exact verbatim text from the paper


class ResearchGap(TypedDict):
    """A research gap identified strictly from paper text."""

    gap_id: str                     # short slug, e.g. "lack_real_time_data"
    description: str                # one-sentence summary of the gap
    supporting_quotes: list[SupportingQuote]
    papers_count: int               # number of distinct papers that mention this gap
    confidence: str                 # "high" (full-text) | "low" (abstract_only)


class AcademicAgentState(TypedDict):
    """Full workflow state passed between every agent node."""

    # ── Conversation history ───────────────────────────────────────────────────
    messages: Annotated[list[BaseMessage], add_messages]

    # ── User input ────────────────────────────────────────────────────────────
    topic: str                          # plain-language research topic

    # ── Orchestrator output ───────────────────────────────────────────────────
    search_queries: dict[str, Any]      # {keywords, synonyms, date_from, date_to, max_results}

    # ── Search agent output ───────────────────────────────────────────────────
    paper_metadata: list[PaperMetadata]
    search_errors: list[str]

    # ── Fetcher agent output ──────────────────────────────────────────────────
    fetched_contents: list[FetchedContent]
    fetch_errors: list[str]

    # ── Parser agent output ───────────────────────────────────────────────────
    parsed_papers: list[ParsedPaper]
    parse_errors: list[str]

    # ── Gap analyzer output ───────────────────────────────────────────────────
    research_gaps: list[ResearchGap]

    # ── Reporter output ───────────────────────────────────────────────────────
    report_file: str | None
    gaps_json_file: str | None
    db_records_inserted: int

    # ── Control flow ──────────────────────────────────────────────────────────
    next_agent: str
    error: str | None
