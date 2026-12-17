"""FastAPI service wrapping the research pipeline for the public demo.

Only the Next.js server should call this. Every request needs the shared
BACKEND_SECRET header, and the service enforces the global daily budget and
concurrency limit itself, so a leaked URL cannot run up the bill.

Run:  uvicorn demo_api.app:app --host 0.0.0.0 --port 8000
Env:  BACKEND_SECRET (required), DEMO_DAILY_REPORTS, DEMO_MAX_CONCURRENT,
      DEMO_FAKE=1 for a keyless stand-in pipeline, plus the usual Azure/Tavily keys.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import queue
import threading
from typing import Iterator

# Cost dials: read by research_system.core.config at import time.
os.environ.setdefault("MAX_SUBAGENTS", "3")
os.environ.setdefault("MAX_SEARCH_RESULTS_PER_AGENT", "4")

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from demo.guard import MIN_DOMAINS, MIN_SOURCES, DemoLimits, UsageLedger, source_shortfall, validate_query

from .events import Translator, report_events

log = logging.getLogger("demo_api")
app = FastAPI(title="Multi-Agent Research demo API", docs_url=None, redoc_url=None)

LIMITS = DemoLimits.from_env()
LEDGER = UsageLedger(LIMITS.daily_reports, LIMITS.max_concurrent)
_DONE = object()


class ResearchRequest(BaseModel):
    question: str


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _make_orchestrator(on_trace):
    if os.environ.get("DEMO_FAKE") == "1":
        from demo.fake_pipeline import FakeOrchestrator

        return FakeOrchestrator(on_trace)
    from research_system.orchestrator import ResearchOrchestrator

    return ResearchOrchestrator(on_trace, deep=False)


def _clear_run_memory(orch) -> None:
    """Drop this run's memory so a long-lived process does not grow per run."""
    session_id = getattr(orch, "session_id", None)
    if not session_id:
        return
    try:
        from research_system.db.memory import MemoryStore

        MemoryStore.delete_session(session_id)
    except Exception:  # noqa: BLE001 - cleanup must never break the stream
        log.warning("could not clear run memory", exc_info=True)


def _worker(question: str, token: int, out: "queue.Queue", translator: Translator) -> None:
    """Runs the pipeline off the request thread and always frees its slot."""

    def on_trace(ev) -> None:
        data = ev.model_dump() if hasattr(ev, "model_dump") else dict(ev)
        for event in translator.feed(data):
            out.put(event)

    orch = None
    try:
        orch = _make_orchestrator(on_trace)
        _plan, _findings, report, _critique = asyncio.run(orch.run(question))
        for event in translator.finish():
            out.put(event)
        short = source_shortfall(report.all_sources)
        if short is not None:
            log.warning("run rejected: %d sources, %d domains", *short)
            out.put({
                "type": "error",
                "message": (f"Not enough sources found: the run found {short[0]} source(s) from "
                            f"{short[1]} site(s), and a report needs at least {MIN_SOURCES} "
                            f"from {MIN_DOMAINS} different sites."),
                "counted": True,
                "nextStep": "Try a more specific question, or open the finished sample report.",
                "code": "NOT_ENOUGH_SOURCES",
            })
            return
        for event in report_events(report):
            out.put(event)
        out.put({"type": "complete", "totalDurationMs": translator.elapsed_ms()})
    except Exception:  # noqa: BLE001 - the visitor gets a friendly message, details go to logs
        log.exception("research run failed")
        out.put({
            "type": "error",
            "message": "The research run stopped before it finished.",
            "counted": True,
            "nextStep": "Try again later, or open the finished sample report.",
            "code": "UPSTREAM_ERROR",
        })
    finally:
        _clear_run_memory(orch)
        LEDGER.release(token)
        out.put(_DONE)


def _stream(out: "queue.Queue") -> Iterator[str]:
    while True:
        item = out.get()
        if item is _DONE:
            return
        yield _sse(item)


def _authorised(supplied: str | None) -> bool:
    expected = os.environ.get("BACKEND_SECRET", "")
    return bool(expected) and hmac.compare_digest((supplied or "").encode(), expected.encode())


@app.get("/health")
def health() -> dict:
    return {"ok": True, "runsLeftToday": LEDGER.remaining_today()}


@app.post("/research")
def research(body: ResearchRequest, x_backend_secret: str | None = Header(default=None)):
    if not _authorised(x_backend_secret):
        return JSONResponse({"error": "UNAUTHORISED"}, status_code=401)
    ok, cleaned = validate_query(body.question, LIMITS)
    if not ok:
        return JSONResponse({"error": "INVALID_QUESTION", "message": cleaned}, status_code=400)

    reservation = LEDGER.reserve()
    if not reservation.ok:
        if reservation.reason == "busy":
            return JSONResponse(
                {"error": "BUSY", "message": "Another report is running.",
                 "nextStep": "Wait a minute and try again, or open the finished sample."},
                status_code=503)
        return JSONResponse(
            {"error": "DAILY_CAP", "message": "Today's live runs are used up.",
             "nextStep": "Open the finished sample, or come back tomorrow."},
            status_code=503)

    out: "queue.Queue" = queue.Queue()
    translator = Translator()
    threading.Thread(
        target=_worker, args=(cleaned, reservation.token, out, translator), daemon=True
    ).start()
    return StreamingResponse(
        _stream(out), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
