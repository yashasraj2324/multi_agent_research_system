"""Loads the saved sample report so visitors can see a result at zero cost."""
from __future__ import annotations

import re
from pathlib import Path

from research_system.core.schemas import ReportSection, ResearchReport, SourceCitation

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "output" / "sample_report.md"

_SOURCE_LINE = re.compile(r"^\[(\d+)\]\s*\[(.*?)\]\((\S+?)\)\s*$")
_QUERY = re.compile(r"_Original query:\s*(.*?)_\s*\n\s*\n##", re.DOTALL)


def _norm(heading: str) -> str:
    return re.sub(r"[^a-z]+", " ", heading.lower()).strip()


def parse_report_markdown(text: str) -> tuple[str, ResearchReport]:
    """Rebuild a ResearchReport from the Markdown that `report_to_markdown` wrote."""
    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else "Sample report"

    query_match = _QUERY.search(text)
    query = re.sub(r"\s+", " ", query_match.group(1)).strip() if query_match else title

    blocks: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        if line.startswith("## "):
            blocks.append((line[3:].strip(), []))
        elif blocks:
            blocks[-1][1].append(line)

    summary = ""
    sections: list[ReportSection] = []
    sources: list[SourceCitation] = []
    notes: list[str] = []

    for heading, body_lines in blocks:
        body = "\n".join(body_lines).strip()
        key = _norm(heading)
        if key == "executive summary":
            # The pipeline can write this section twice. Keep the first.
            summary = summary or body
        elif key == "sources":
            for line in body_lines:
                m = _SOURCE_LINE.match(line.strip())
                if m:
                    sources.append(SourceCitation(id=m.group(1), title=m.group(2), url=m.group(3)))
        elif key == "quality notes":
            notes = [ln.lstrip("- ").strip() for ln in body_lines if ln.strip().startswith("-")]
        elif body:
            sections.append(ReportSection(heading=heading, body_markdown=body))

    report = ResearchReport(
        title=title,
        executive_summary=summary,
        sections=sections,
        all_sources=sources,
        quality_notes=notes,
    )
    return query, report


def load_sample(path: Path = SAMPLE_PATH) -> tuple[str, ResearchReport]:
    return parse_report_markdown(path.read_text(encoding="utf-8"))
