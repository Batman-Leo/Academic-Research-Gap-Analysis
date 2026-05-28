"""PDF parsing tool — extract structured text from academic paper PDFs.

Uses ``pdfplumber`` for robust text extraction, then a heuristic section
splitter to isolate the sections most relevant to gap analysis:
Limitations, Future Work, and Conclusion.
"""

from __future__ import annotations

import io
import re
from typing import Any

# Section heading patterns ordered by priority.
# Each entry: (section_key, list_of_regex_patterns)
_SECTION_PATTERNS: list[tuple[str, list[str]]] = [
    ("abstract", [
        r"^\s*abstract\s*$",
    ]),
    ("introduction", [
        r"^\s*1\.?\s*introduction\s*$",
        r"^\s*introduction\s*$",
    ]),
    ("methodology", [
        r"^\s*\d+\.?\s*method(?:ology|s)?\s*$",
        r"^\s*approach\s*$",
        r"^\s*proposed\s+method\s*$",
        r"^\s*model\s+description\s*$",
        r"^\s*framework\s*$",
    ]),
    ("results", [
        r"^\s*\d+\.?\s*(?:experimental\s+)?results?\s*$",
        r"^\s*\d+\.?\s*experiments?\s*(?:and\s+results?)?\s*$",
        r"^\s*evaluation\s*$",
        r"^\s*performance\s+evaluation\s*$",
    ]),
    ("limitations", [
        r"^\s*\d*\.?\s*limitations?\s*$",
        r"^\s*\d*\.?\s*limitations?\s+and\s+future\s+work\s*$",
        r"^\s*\d*\.?\s*discussion\s+and\s+limitations?\s*$",
        r"^\s*\d*\.?\s*constraints?\s*$",
    ]),
    ("future_work", [
        r"^\s*\d*\.?\s*future\s+work\s*$",
        r"^\s*\d*\.?\s*future\s+directions?\s*$",
        r"^\s*\d*\.?\s*limitations?\s+and\s+future\s+work\s*$",
        r"^\s*\d*\.?\s*open\s+(?:issues|problems|questions)\s*$",
    ]),
    ("conclusion", [
        r"^\s*\d*\.?\s*conclusions?\s*$",
        r"^\s*\d*\.?\s*concluding\s+remarks?\s*$",
        r"^\s*\d*\.?\s*summary\s+and\s+conclusions?\s*$",
        r"^\s*\d*\.?\s*conclusions?\s+and\s+future\s+work\s*$",
    ]),
]

_STOP_SECTIONS = frozenset([
    "references", "bibliography", "acknowledgments", "acknowledgements",
    "appendix", "appendices", "supplementary", "conflict of interest",
    "funding", "author contributions",
])

# Compiled heading matchers
_COMPILED: list[tuple[str, list[re.Pattern[str]]]] = [
    (key, [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in pats])
    for key, pats in _SECTION_PATTERNS
]

_STOP_RE = re.compile(
    r"^\s*(?:\d+\.?\s*)?" + r"(?:" + "|".join(re.escape(s) for s in _STOP_SECTIONS) + r")\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def _classify_heading(line: str) -> str | None:
    """Return the section key if this line is a recognised section heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return None
    if _STOP_RE.match(stripped):
        return "__stop__"
    for key, patterns in _COMPILED:
        for pat in patterns:
            if pat.match(stripped):
                return key
    return None


def extract_sections_from_text(full_text: str) -> dict[str, str]:
    """Split plain text into named sections using heading heuristics.

    Args:
        full_text: The raw text of a paper (multi-page, no page headers).

    Returns:
        Dict with keys: introduction, methodology, results,
        limitations, future_work, conclusion, remainder.
        Values are the text of each section (may be empty string).
    """
    sections: dict[str, list[str]] = {
        "introduction": [],
        "methodology": [],
        "results": [],
        "limitations": [],
        "future_work": [],
        "conclusion": [],
        "remainder": [],
    }
    current_section = "remainder"
    stopped = False

    lines = full_text.split("\n")
    for line in lines:
        if stopped:
            break
        heading = _classify_heading(line)
        if heading == "__stop__":
            stopped = True
            continue
        if heading and heading in sections:
            current_section = heading
            continue
        sections[current_section].append(line)

    return {k: "\n".join(v).strip() for k, v in sections.items()}


def extract_text_from_pdf(pdf_bytes: bytes) -> tuple[str, dict[str, str]]:
    """Extract full text and structured sections from a PDF.

    Args:
        pdf_bytes: Raw PDF file contents.

    Returns:
        (full_text, sections) where sections is the dict from
        :func:`extract_sections_from_text`.

    Raises:
        ValueError: If the PDF cannot be parsed or yields no text.
    """
    try:
        import pdfplumber
    except ImportError as exc:
        raise ImportError("pdfplumber is required: pip install pdfplumber") from exc

    pages_text: list[str] = []

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text(layout=False) or ""
            # Strip running headers/footers (lines < 5 chars or all-digit page numbers)
            cleaned_lines = [
                ln for ln in page_text.split("\n")
                if len(ln.strip()) > 4 or not ln.strip().isdigit()
            ]
            pages_text.append("\n".join(cleaned_lines))

    full_text = "\n".join(pages_text).strip()
    if not full_text:
        raise ValueError("pdfplumber extracted no text — PDF may be scanned/image-based.")

    sections = extract_sections_from_text(full_text)
    return full_text, sections


def extract_text_from_html(html: str) -> tuple[str, dict[str, str]]:
    """Extract text from HTML (e.g. Elsevier ScienceDirect HTML article).

    Args:
        html: Raw HTML string.

    Returns:
        (full_text, sections)
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")

    # Remove boilerplate
    for tag in soup.select("nav, header, footer, script, style, .refText, .references"):
        tag.decompose()

    full_text = soup.get_text(separator="\n")
    sections = extract_sections_from_text(full_text)
    return full_text.strip(), sections
