"""Reporter agent — aggregates gaps, writes Markdown report + gaps.json.

Report structure:
  1. Header (topic, run date, paper count)
  2. Executive summary (N gaps, N papers analysed)
  3. Gap table (sorted by how many distinct papers cite each gap)
  4. Per-gap detail section with all verbatim quotes + DOI/arXiv links
  5. Bibliography of all analysed papers

Also sends an optional Slack summary if SLACK_BOT_TOKEN is configured.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import aiofiles
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import settings
from src.graph.state import AcademicAgentState, ParsedPaper, ResearchGap, SupportingQuote
from src.llm.providers import create_chat_model
from src.tools.file_tool import write_json_file


def _paper_link(doi: str, arxiv_id: str) -> str:
    """Return a Markdown link to the paper."""
    if doi:
        return f"https://doi.org/{doi}"
    if arxiv_id:
        return f"https://arxiv.org/abs/{arxiv_id}"
    return ""


def _merge_gaps_by_theme(gaps: list[ResearchGap]) -> list[ResearchGap]:
    """Merge gaps with the same gap_id across different papers.

    When the same gap_id appears in results from multiple papers (which
    can happen because gap_ids are LLM-generated slugs), merge their
    supporting_quotes and sum their papers_count.
    """
    merged: dict[str, ResearchGap] = {}
    for gap in gaps:
        gid = gap["gap_id"]
        if gid not in merged:
            merged[gid] = ResearchGap(
                gap_id=gid,
                description=gap["description"],
                supporting_quotes=list(gap["supporting_quotes"]),
                papers_count=gap["papers_count"],
                confidence=gap["confidence"],
            )
        else:
            existing = merged[gid]
            existing["supporting_quotes"].extend(gap["supporting_quotes"])
            existing["papers_count"] = len(
                {q["doi"] or q["arxiv_id"] for q in existing["supporting_quotes"]}
            )
            # Upgrade confidence if any source was high
            if gap["confidence"] == "high":
                existing["confidence"] = "high"
    return sorted(merged.values(), key=lambda g: g["papers_count"], reverse=True)


def _normalize_category_label(raw: str) -> str:
    """Normalize a category label to keep report output consistent."""
    label = " ".join((raw or "").strip().split())
    if not label:
        return "Other / Uncategorized"
    # Title-case for visual consistency while preserving common acronyms.
    if label.isupper():
        return label
    return label[0].upper() + label[1:]


def _extract_response_text(content: Any) -> str:
    """Extract plain text from LangChain response content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    chunks.append(txt)
            elif isinstance(item, str):
                chunks.append(item)
        return "\n".join(chunks)
    return str(content)


async def _categorize_gaps_with_llm(
    gaps: list[ResearchGap],
) -> tuple[dict[str, str], str | None]:
    """Categorize each gap using LLM and return {gap_id: category}.

    Returns:
        (mapping, warning_message)
    """
    if not gaps:
        return {}, None

    fallback = {g["gap_id"]: "Other / Uncategorized" for g in gaps}
    allowed_ids = {g["gap_id"] for g in gaps}

    system_prompt = (
        "You are categorizing research gaps into concise thematic buckets.\n"
        "Return ONLY valid JSON (no markdown). The JSON must be an array of objects:\n"
        "[{\"gap_id\":\"...\",\"category\":\"...\"}]\n"
        "Rules:\n"
        "- Use each provided gap_id exactly once.\n"
        "- category should be short (2-5 words), e.g. 'Data Limitations', "
        "'Methodology Constraints', 'Model Performance', 'Computational Resources'.\n"
        "- Do not invent new gap_ids.\n"
        "- Output must be valid JSON.\n"
    )
    gap_payload = [
        {"gap_id": g["gap_id"], "description": g["description"]}
        for g in gaps
    ]

    try:
        llm = create_chat_model(settings=settings, max_tokens=1500, temperature=0)
        response = await llm.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=json.dumps(gap_payload, ensure_ascii=False, indent=2)),
            ]
        )
        raw = _extract_response_text(response.content).strip()
        if raw.startswith("```"):
            raw = "\n".join(raw.split("\n")[1:])
        if raw.endswith("```"):
            raw = raw.rsplit("```", 1)[0]
        raw = raw.strip()

        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError("Categorizer output must be a JSON array.")

        mapping: dict[str, str] = {}
        for row in parsed:
            if not isinstance(row, dict):
                continue
            gid = str(row.get("gap_id", "")).strip()
            cat = _normalize_category_label(str(row.get("category", "")))
            if gid in allowed_ids:
                mapping[gid] = cat

        # Fill missing IDs with fallback category to keep report deterministic.
        missing = allowed_ids - set(mapping.keys())
        for gid in missing:
            mapping[gid] = "Other / Uncategorized"

        if missing:
            return (
                mapping,
                (
                    f"LLM categorization returned incomplete mapping; "
                    f"{len(missing)} gap(s) placed in 'Other / Uncategorized'."
                ),
            )
        return mapping, None
    except Exception as exc:  # noqa: BLE001
        return fallback, f"LLM categorization failed; fallback used. Reason: {exc}"


def _build_category_aggregate(
    gaps: list[ResearchGap],
    category_map: dict[str, str],
) -> tuple[list[tuple[str, int]], dict[str, list[ResearchGap]]]:
    """Build category counts and grouped gaps."""
    grouped: dict[str, list[ResearchGap]] = {}
    for gap in gaps:
        cat = category_map.get(gap["gap_id"], "Other / Uncategorized")
        grouped.setdefault(cat, []).append(gap)

    counts = sorted(
        [(cat, len(items)) for cat, items in grouped.items()],
        key=lambda x: (-x[1], x[0]),
    )
    return counts, grouped


def _escape_mermaid_label(label: str) -> str:
    return label.replace("\"", "'")


def _render_category_pie(category_counts: list[tuple[str, int]]) -> str:
    """Render a Mermaid pie chart from category counts."""
    # Use broad-compatible Mermaid syntax: some renderers reject `showData`.
    lines = ["```mermaid", "pie", "title Gap Category Distribution"]
    for category, count in category_counts:
        safe = _escape_mermaid_label(category)
        lines.append(f'"{safe}" : {count}')
    lines.append("```")
    return "\n".join(lines)


def _render_markdown(
    topic: str,
    gaps: list[ResearchGap],
    papers: list[ParsedPaper],
    run_date: str,
    category_counts: list[tuple[str, int]],
    category_groups: dict[str, list[ResearchGap]],
    category_warning: str | None,
) -> str:
    lines: list[str] = []

    # ── Header ─────────────────────────────────────────────────────────────────
    lines.append(f"# Research Gap Analysis Report")
    lines.append(f"")
    lines.append(f"**Topic:** {topic}")
    lines.append(f"**Run date:** {run_date}")
    lines.append(f"**Papers analysed:** {len(papers)}")
    lines.append(f"**Unique gaps found:** {len(gaps)}")
    lines.append(f"")
    lines.append(
        "> **Important:** Every gap listed in this report is derived exclusively from "
        "> explicit statements in the source papers.  All supporting quotes are verbatim "
        "> excerpts.  No gaps have been inferred or invented."
    )
    lines.append(f"")
    lines.append("---")
    lines.append(f"")

    # ── Executive summary ─────────────────────────────────────────────────────
    lines.append(f"## Executive Summary")
    lines.append(f"")
    if not gaps:
        lines.append(
            "No research gaps were explicitly stated in the analysed papers.  "
            "Consider expanding the search query or increasing the number of results."
        )
    else:
        high_conf = sum(1 for g in gaps if g["confidence"] == "high")
        lines.append(
            f"The analysis identified **{len(gaps)} research gap(s)** "
            f"across **{len(papers)} paper(s)**:"
        )
        lines.append(f"- {high_conf} gap(s) supported by full-text evidence (high confidence)")
        lines.append(f"- {len(gaps) - high_conf} gap(s) from abstract-only papers (low confidence)")
    lines.append(f"")
    lines.append("---")
    lines.append(f"")

    if not gaps:
        _append_bibliography(lines, papers)
        return "\n".join(lines)

    # ── Gap category summary (LLM synthesized) ────────────────────────────────
    lines.append("## Gap Category Summary")
    lines.append("")
    if category_warning:
        lines.append(f"> Note: {category_warning}")
        lines.append("")

    total = len(gaps)
    lines.append("The following categories synthesize all identified gaps:")
    lines.append("")
    lines.append(_render_category_pie(category_counts))
    lines.append("")

    for category, count in category_counts:
        pct = (count / total) * 100 if total else 0
        reps = category_groups.get(category, [])[:2]
        rep_text = "; ".join(r["description"] for r in reps)
        lines.append(f"- **{category}**: {count} gap(s) ({pct:.1f}%)")
        if rep_text:
            lines.append(f"  - Example(s): {rep_text}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ── Gap table ─────────────────────────────────────────────────────────────
    lines.append(f"## Research Gaps at a Glance")
    lines.append(f"")
    lines.append(f"| # | Gap | Papers | Confidence |")
    lines.append(f"|---|-----|--------|------------|")
    for i, gap in enumerate(gaps, 1):
        conf_badge = "**High**" if gap["confidence"] == "high" else "Low"
        desc_short = gap["description"][:80] + ("…" if len(gap["description"]) > 80 else "")
        lines.append(
            f"| {i} | [{desc_short}](#{gap['gap_id']}) | {gap['papers_count']} | {conf_badge} |"
        )
    lines.append(f"")
    lines.append("---")
    lines.append(f"")

    # ── Per-gap detail sections ───────────────────────────────────────────────
    lines.append(f"## Detailed Gap Analysis")
    lines.append(f"")

    for i, gap in enumerate(gaps, 1):
        lines.append(f"### {i}. {gap['description']}")
        lines.append(f"")
        lines.append(f"**Gap ID:** `{gap['gap_id']}`  ")
        lines.append(f"**Confidence:** {gap['confidence'].capitalize()}  ")
        lines.append(f"**Cited by:** {gap['papers_count']} paper(s)")
        lines.append(f"")
        lines.append(f"**Supporting quotes:**")
        lines.append(f"")

        quotes: list[SupportingQuote] = gap["supporting_quotes"]
        for q in quotes:
            link = _paper_link(q.get("doi", ""), q.get("arxiv_id", ""))
            citation = f"*{q['title']}* ({q['year']})"
            if link:
                citation = f"[{citation}]({link})"
            lines.append(f"> \"{q['quote']}\"")
            lines.append(f">")
            lines.append(f"> — {citation}, section: *{q['section']}*")
            lines.append(f"")

        lines.append("---")
        lines.append(f"")

    # ── Bibliography ─────────────────────────────────────────────────────────
    _append_bibliography(lines, papers)

    return "\n".join(lines)


def _append_bibliography(lines: list[str], papers: list[ParsedPaper]) -> None:
    lines.append(f"## Bibliography")
    lines.append(f"")
    lines.append(f"All papers analysed in this run (sorted by year, descending):")
    lines.append(f"")

    sorted_papers = sorted(papers, key=lambda p: p.get("year", 0), reverse=True)
    for i, p in enumerate(sorted_papers, 1):
        authors = p.get("authors", [])
        author_str = ", ".join(authors[:3])
        if len(authors) > 3:
            author_str += " et al."
        link = _paper_link(p.get("doi", ""), p.get("arxiv_id", ""))
        title_md = f"[{p['title']}]({link})" if link else p["title"]
        parse_badge = f"*(parse: {p['parse_method']})*"
        lines.append(
            f"{i}. {author_str} ({p['year']}). {title_md}. "
            f"*{p['journal']}*. {parse_badge}"
        )
    lines.append(f"")


async def reporter_node(state: AcademicAgentState) -> dict[str, Any]:
    """Aggregate gaps, write Markdown report + gaps.json, optionally notify Slack."""
    raw_gaps: list[ResearchGap] = state.get("research_gaps", [])
    parsed_papers: list[ParsedPaper] = state.get("parsed_papers", [])
    topic: str = state.get("topic", "Unknown topic")

    run_date = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

    merged_gaps = _merge_gaps_by_theme(raw_gaps)
    category_map, category_warning = await _categorize_gaps_with_llm(merged_gaps)
    category_counts, category_groups = _build_category_aggregate(merged_gaps, category_map)

    # ── Write Markdown report (plain text) ───────────────────────────────────
    md_content = _render_markdown(
        topic=topic,
        gaps=merged_gaps,
        papers=parsed_papers,
        run_date=run_date,
        category_counts=category_counts,
        category_groups=category_groups,
        category_warning=category_warning,
    )
    md_filename = f"report_{timestamp}.md"
    from src.config import settings as _cfg
    actual_md_path = _cfg.output_dir / md_filename
    actual_md_path.parent.mkdir(parents=True, exist_ok=True)
    async with aiofiles.open(actual_md_path, "w", encoding="utf-8") as f:
        await f.write(md_content)
    report_path = str(actual_md_path)

    # ── Write gaps.json ───────────────────────────────────────────────────────
    gaps_payload = {
        "topic": topic,
        "run_date": run_date,
        "papers_analysed": len(parsed_papers),
        "gaps": merged_gaps,
        "gap_categories": [
            {"gap_id": g["gap_id"], "category": category_map.get(g["gap_id"], "Other / Uncategorized")}
            for g in merged_gaps
        ],
        "category_counts": [{"category": c, "count": n} for c, n in category_counts],
        "category_warning": category_warning,
        "bibliography": [
            {
                "doi": p.get("doi", ""),
                "arxiv_id": p.get("arxiv_id", ""),
                "title": p["title"],
                "authors": p.get("authors", []),
                "year": p.get("year", 0),
                "journal": p.get("journal", ""),
                "parse_method": p.get("parse_method", ""),
            }
            for p in parsed_papers
        ],
    }
    gaps_json_filename = f"gaps_{timestamp}.json"
    gaps_json_path = await write_json_file.ainvoke(  # type: ignore[attr-defined]
        {"filename": gaps_json_filename, "data": gaps_payload}
    )

    # ── Optional Slack notification ───────────────────────────────────────────
    from src.config import settings as cfg
    if cfg.slack_bot_token:
        from src.tools.slack_tool import send_slack_summary
        await send_slack_summary.ainvoke(  # type: ignore[attr-defined]
            {
                "title": f"Research Gap Analysis: {topic[:60]}",
                "stats": {
                    "Papers analysed": len(parsed_papers),
                    "Gaps found": len(merged_gaps),
                    "Date range": f"{cfg.min_publication_year}–2026",
                },
                "output_file": report_path,
            }
        )

    summary = (
        f"Reporter: {len(merged_gaps)} gaps written to {report_path} "
        f"and {gaps_json_path}."
    )

    return {
        "report_file": report_path,
        "gaps_json_file": str(gaps_json_path),
        "research_gaps": merged_gaps,
        "messages": [HumanMessage(content=summary)],
    }
