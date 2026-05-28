"""Gap analyzer agent — identifies research gaps strictly from paper text.

This is the second and final node that uses an LLM (Claude Sonnet).

HALLUCINATION GUARD: The system prompt explicitly prohibits Claude from
inferring, extrapolating, or inventing gaps.  Every gap must be backed by
a verbatim quote copied character-for-character from the provided paper
sections (limitations, future_work, conclusion, abstract).

Papers marked parse_method="abstract_only" are analysed with lower
confidence because the full text is unavailable.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import settings
from src.graph.state import AcademicAgentState, ParsedPaper, ResearchGap, SupportingQuote
from src.llm.providers import create_chat_model, validate_llm_settings

# ── System prompt ──────────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """
You are a rigorous academic research assistant.  Your task is to identify
RESEARCH GAPS mentioned in a single academic paper.

STRICT RULES — violating any of these is unacceptable:

1. You may ONLY report a gap that is EXPLICITLY stated in the paper text
   provided below.  Do NOT infer, extrapolate, speculate, or invent gaps.

2. For EVERY gap you report, you MUST include the EXACT verbatim quote
   from the paper that supports it — copy it character-for-character,
   including punctuation.  Do NOT paraphrase.

3. If no explicit gap statement is found in the provided text, return an
   empty "gaps" list — do not fabricate gaps just to have output.

4. Papers with parse_method="abstract_only" have severely limited text.
   If you identify a gap from abstract-only text, set "confidence":"low".
   All gaps from full-text papers should have "confidence":"high".

5. A "research gap" means: something the authors explicitly acknowledge
   they could NOT do, did NOT address, or recommend as future work.
   Limitations the authors explicitly list count as gaps.

OUTPUT FORMAT — return ONLY valid JSON, no markdown fences, no preamble:
{
  "gaps": [
    {
      "gap_id": "short_slug_no_spaces",
      "description": "One-sentence description of the gap.",
      "confidence": "high" | "low",
      "quotes": [
        {
          "section": "limitations" | "future_work" | "conclusion" | "abstract",
          "quote": "Exact verbatim text from the paper."
        }
      ]
    }
  ]
}
""".strip()

_USER_TEMPLATE = """
Paper metadata:
  Title:   {title}
  Authors: {authors}
  Year:    {year}
  Journal: {journal}
  DOI:     {doi}
  arXiv:   {arxiv_id}
  Parse method: {parse_method}

--- ABSTRACT ---
{abstract}

--- LIMITATIONS ---
{limitations}

--- FUTURE WORK ---
{future_work}

--- CONCLUSION ---
{conclusion}

Identify all research gaps explicitly stated in the above text.
""".strip()

# Characters of each section to send — keep well within token budget
_SECTION_LIMIT = 3000
_ABSTRACT_LIMIT = 1000


def _build_llm() -> Any:
    return create_chat_model(settings=settings, max_tokens=2048, temperature=0)


def _build_user_message(paper: ParsedPaper) -> str:
    return _USER_TEMPLATE.format(
        title=paper.get("title", ""),
        authors=", ".join(paper.get("authors", [])),
        year=paper.get("year", ""),
        journal=paper.get("journal", ""),
        doi=paper.get("doi", "n/a"),
        arxiv_id=paper.get("arxiv_id", "n/a"),
        parse_method=paper.get("parse_method", "unknown"),
        abstract=(paper.get("abstract", "") or "")[:_ABSTRACT_LIMIT],
        limitations=(paper.get("limitations", "") or "")[:_SECTION_LIMIT],
        future_work=(paper.get("future_work", "") or "")[:_SECTION_LIMIT],
        conclusion=(paper.get("conclusion", "") or "")[:_SECTION_LIMIT],
    )


def _slugify(text: str) -> str:
    """Convert text to a safe identifier slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower().strip())[:40]
    return slug.strip("_") or "gap"


def _parse_llm_response(
    raw: str,
    paper: ParsedPaper,
) -> list[ResearchGap]:
    """Parse the LLM JSON response into ResearchGap objects."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = "\n".join(raw.split("\n")[1:])
    if raw.endswith("```"):
        raw = raw.rsplit("```", 1)[0]
    raw = raw.strip()

    try:
        data: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError:
        return []

    gaps: list[ResearchGap] = []
    for item in data.get("gaps", []):
        quotes: list[SupportingQuote] = [
            SupportingQuote(
                doi=paper.get("doi", ""),
                arxiv_id=paper.get("arxiv_id", ""),
                title=paper.get("title", ""),
                year=paper.get("year", 0),
                section=q.get("section", "unknown"),
                quote=q.get("quote", ""),
            )
            for q in item.get("quotes", [])
            if q.get("quote", "").strip()
        ]
        if not quotes:
            # No verified quotes — skip (hallucination guard)
            continue

        gap_id = item.get("gap_id") or _slugify(item.get("description", "gap"))
        gaps.append(
            ResearchGap(
                gap_id=gap_id,
                description=item.get("description", ""),
                supporting_quotes=quotes,
                papers_count=1,
                confidence=item.get("confidence", "high"),
            )
        )
    return gaps


async def _analyze_paper(
    paper: ParsedPaper,
    llm: Any,
) -> list[ResearchGap]:
    """Run gap analysis on a single paper."""
    # Skip papers with no substantive text at all
    has_text = any([
        paper.get("limitations", "").strip(),
        paper.get("future_work", "").strip(),
        paper.get("conclusion", "").strip(),
        paper.get("abstract", "").strip(),
    ])
    if not has_text:
        return []

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=_build_user_message(paper)),
    ]

    try:
        response = await llm.ainvoke(messages)
        raw: str = response.content  # type: ignore[assignment]
        return _parse_llm_response(raw, paper)
    except Exception:  # noqa: BLE001
        return []


async def gap_analyzer_node(state: AcademicAgentState) -> dict[str, Any]:
    """Analyze each parsed paper for research gaps using Claude."""
    parsed_papers: list[ParsedPaper] = state.get("parsed_papers", [])

    if not parsed_papers:
        return {
            "research_gaps": [],
            "next_agent": "reporter",
            "messages": [HumanMessage(content="Gap analyzer: no parsed papers to analyze.")],
        }

    llm_err = validate_llm_settings(settings)
    if llm_err:
        return {
            "research_gaps": [],
            "error": llm_err,
            "next_agent": "__end__",
        }

    llm = _build_llm()

    # Analyze papers sequentially to stay within API rate limits
    all_gaps: list[ResearchGap] = []
    for paper in parsed_papers:
        paper_gaps = await _analyze_paper(paper, llm)
        all_gaps.extend(paper_gaps)

    # Assign unique gap_ids across all papers to avoid collisions
    seen_ids: dict[str, int] = {}
    for gap in all_gaps:
        base = gap["gap_id"]
        if base in seen_ids:
            seen_ids[base] += 1
            gap["gap_id"] = f"{base}_{seen_ids[base]}"
        else:
            seen_ids[base] = 0

    high_conf = sum(1 for g in all_gaps if g.get("confidence") == "high")
    summary = (
        f"Gap analyzer: {len(all_gaps)} gaps found across {len(parsed_papers)} papers "
        f"({high_conf} high-confidence, {len(all_gaps) - high_conf} low-confidence)."
    )

    return {
        "research_gaps": all_gaps,
        "next_agent": "reporter",
        "messages": [HumanMessage(content=summary)],
    }
