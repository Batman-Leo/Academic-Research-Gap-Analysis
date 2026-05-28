"""Orchestrator agent — translates a research topic into structured search queries.

The orchestrator is the only node that uses an LLM at this stage.
It asks Claude to decompose the topic into:
  - primary keywords
  - synonyms / alternative phrasings
  - date range (hard floor: MIN_PUBLICATION_YEAR from config)
  - recommended max_results per source
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import settings
from src.graph.state import AcademicAgentState
from src.llm.providers import create_chat_model, validate_llm_settings

_SYSTEM_PROMPT = """
You are a research assistant specialising in academic literature search strategy.

Given a research topic, generate a structured search plan for academic databases
(Scopus, arXiv, Semantic Scholar).  You must return ONLY a valid JSON object
— no markdown fences, no explanation, no preamble.

The JSON must have exactly these keys:
{
  "keywords": ["list", "of", "primary", "search", "terms"],
  "synonyms": ["alternative", "phrasings", "related", "terms"],
  "scopus_query": "TITLE-ABS-KEY(...) AND PUBYEAR > 2015",
  "arxiv_query": "free text query for arXiv search",
  "semantic_scholar_query": "free text query for Semantic Scholar",
  "date_from": "YYYY-01-01",
  "date_to": "YYYY-12-31",
  "max_results": 25
}

Rules:
- "scopus_query" must be valid Scopus query syntax using TITLE-ABS-KEY(), AND, OR, NOT.
  Always add AND PUBYEAR > 2015 to enforce the date floor.
- "arxiv_query" is plain text (the arxiv package handles search internally).
- "date_from" must be no earlier than 2016-01-01.
- "date_to" must be today's date or later (never in the past relative to current year).
- "max_results" should be between 10 and 50; default 25.
- Include methodological terms (e.g. "graph neural network", "LSTM", "Bayesian") as synonyms
  when they are core to the research approach.
""".strip()


def _build_llm() -> Any:
    return create_chat_model(settings=settings, max_tokens=1024, temperature=0)


async def orchestrator_node(state: AcademicAgentState) -> dict[str, Any]:
    """Use Claude to build structured search queries from the research topic."""
    topic = state.get("topic", "").strip()
    if not topic:
        return {"error": "No research topic provided.", "next_agent": "__end__"}

    llm_err = validate_llm_settings(settings)
    if llm_err:
        return {"error": llm_err, "next_agent": "__end__"}

    llm = _build_llm()
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=f"Research topic: {topic}"),
    ]

    response = await llm.ainvoke(messages)
    raw: str = response.content  # type: ignore[assignment]

    # Strip accidental markdown fences
    raw = raw.strip()
    if raw.startswith("```"):
        raw = "\n".join(raw.split("\n")[1:])
    if raw.endswith("```"):
        raw = raw.rsplit("```", 1)[0]
    raw = raw.strip()

    try:
        queries: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {
            "error": f"Orchestrator JSON parse error: {exc}\nRaw response: {raw[:500]}",
            "next_agent": "__end__",
        }

    required_keys = {"keywords", "scopus_query", "arxiv_query", "semantic_scholar_query"}
    missing = required_keys - queries.keys()
    if missing:
        return {
            "error": f"Orchestrator output missing keys: {missing}",
            "next_agent": "__end__",
        }

    # Enforce date floor regardless of what the LLM produced
    queries["date_from"] = max(
        queries.get("date_from", f"{settings.min_publication_year}-01-01"),
        f"{settings.min_publication_year}-01-01",
    )
    queries.setdefault("max_results", settings.max_results_per_source)

    return {
        "search_queries": queries,
        "paper_metadata": [],
        "search_errors": [],
        "fetched_contents": [],
        "fetch_errors": [],
        "parsed_papers": [],
        "parse_errors": [],
        "research_gaps": [],
        "report_file": None,
        "gaps_json_file": None,
        "db_records_inserted": 0,
        "error": None,
        "next_agent": "search_agent",
        "messages": [
            HumanMessage(
                content=(
                    f"Orchestrator built search queries for topic: '{topic}'.\n"
                    f"Keywords: {queries.get('keywords', [])}"
                )
            )
        ],
    }
