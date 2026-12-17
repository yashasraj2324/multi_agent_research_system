"""Translate orchestrator trace events into the UI's stream events.

The UI (Multi-Agent-ui) shows five stages. They map onto the real pipeline:

    planner  -> Planner
    searcher -> parallel Search agents
    analyst  -> Summarizer
    writer   -> Outliner + parallel SectionWriters + Compiler
    verifier -> Critique
"""
from __future__ import annotations

import re
import time
from typing import Any, Iterator
from urllib.parse import urlsplit

from demo.progress import DONE, FAILED, WORKING, RunTracker

STAGE_FOR_KEY = {
    "plan": "planner",
    "search": "searcher",
    "summarize": "analyst",
    "write": "writer",
    "critique": "verifier",
}
STAGE_FOR_AGENT = {
    "planner": "planner",
    "search": "searcher",
    "gapfiller": "searcher",
    "summarizer": "analyst",
    "outliner": "writer",
    "sectionwriter": "writer",
    "compiler": "writer",
    "critique": "verifier",
}
AGENT_LABELS = {
    "planner": "Planner",
    "search": "Search",
    "gapfiller": "Gap filler",
    "summarizer": "Summarizer",
    "outliner": "Outliner",
    "sectionwriter": "Writer",
    "compiler": "Compiler",
    "critique": "Critic",
}
_MULTI_CITE = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})+)\]")


def split_citations(markdown: str) -> str:
    """The UI links [1] but not [1, 2]. Rewrite the second form as [1][2]."""
    return _MULTI_CITE.sub(
        lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), markdown
    )


def _norm(text: str) -> str:
    return re.sub(r"[^a-z]+", " ", text.lower()).strip()


def _domain(url: str) -> str:
    host = urlsplit(url).netloc.lower()
    return host[4:] if host.startswith("www.") else (host or "source")


class Translator:
    """Stateful: feed it trace events, get back stream events to send."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self.t0 = clock()
        self.tracker = RunTracker()
        self._seen = dict(self.tracker.state)
        self._started: dict[str, float] = {}
        self._n = 0

    def elapsed_ms(self) -> int:
        return int((self._clock() - self.t0) * 1000)

    def feed(self, event: dict[str, Any]) -> Iterator[dict[str, Any]]:
        self.tracker.feed(event)
        agent = str(event.get("agent", "")).lower()
        message = str(event.get("message", ""))[:200]

        if agent in STAGE_FOR_AGENT and message:
            self._n += 1
            yield {
                "type": "log",
                "entry": {
                    "id": f"e{self._n}",
                    "timestampMs": self.elapsed_ms(),
                    "stage": STAGE_FOR_AGENT[agent],
                    "agentName": AGENT_LABELS[agent],
                    "message": message,
                    "status": self._status(event),
                },
            }
        yield from self._stage_changes()

    @staticmethod
    def _status(event: dict[str, Any]) -> str:
        if event.get("level") == "error" or event.get("stage") == "error":
            return "error"
        return "done" if event.get("stage") == "done" else "info"

    def _stage_changes(self) -> Iterator[dict[str, Any]]:
        for key, ui_id in STAGE_FOR_KEY.items():
            now, before = self.tracker.state[key], self._seen[key]
            if now == before:
                continue
            self._seen[key] = now
            if now == WORKING:
                self._started.setdefault(key, self._clock())
                yield {"type": "stage", "stage": ui_id, "status": "active",
                       "summary": self.tracker.detail(key)}
            elif now in (DONE, FAILED):
                began = self._started.get(key, self.t0)
                yield {
                    "type": "stage", "stage": ui_id,
                    "status": "completed" if now == DONE else "failed",
                    "durationMs": int((self._clock() - began) * 1000),
                    "summary": self.tracker.detail(key),
                }

    def finish(self) -> Iterator[dict[str, Any]]:
        """Close any stage still open once the pipeline has returned."""
        self.tracker.finish()
        yield from self._stage_changes()


def report_events(report) -> Iterator[dict[str, Any]]:
    """Final report -> sources, title and summary, then the body in chunks."""
    sources = []
    for i, src in enumerate(report.all_sources, start=1):
        sid = int(src.id) if str(src.id).isdigit() else i
        item = {"id": sid, "title": src.title or _domain(src.url), "url": src.url,
                "domain": _domain(src.url)}
        if getattr(src, "snippet", None):
            item["snippet"] = src.snippet[:240]
        sources.append(item)
    yield {"type": "sources", "sources": sources}
    yield {"type": "report_meta", "title": report.title,
           "executiveSummary": split_citations(report.executive_summary)}
    for section in report.sections:
        # The UI shows the summary separately, and the pipeline can emit it twice.
        if _norm(section.heading) in ("executive summary", "sources"):
            continue
        yield {"type": "report_delta",
               "text": f"## {section.heading}\n\n{split_citations(section.body_markdown)}\n\n"}
