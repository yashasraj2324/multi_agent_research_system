"""Run the real pipeline once against the configured provider and report honestly.

    LLM_PROVIDER=nvidia python -m demo.record_run "question" [--out replay.json]

It prints provider/model, wall-clock time, model requests, 429s, final failures,
every pipeline error (including structured-output failures) and every warning.
Nothing is
mocked. With --out it saves the UI event stream, with the delay before each
event and a SHA-256 of the events, but only if the run produced a report with
no pipeline errors. The file is never edited afterwards.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from demo_api.events import Translator, report_events

DEFAULT_QUESTION = (
    "Compare retrieval-augmented generation with long-context models for "
    "answering questions over company documents"
)


def events_digest(events: list[dict]) -> str:
    blob = json.dumps(events, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def verify_recording(data: dict) -> bool:
    return events_digest([e["event"] for e in data["events"]]) == data["sha256"]


async def _run(question: str):
    from research_system.orchestrator import ResearchOrchestrator

    translator = Translator()
    errors: list[str] = []
    warnings: list[str] = []
    out: list[tuple[float, dict]] = []
    t0 = time.monotonic()

    def push(ev: dict) -> None:
        out.append((time.monotonic() - t0, ev))

    def on_trace(ev) -> None:
        data = ev.model_dump() if hasattr(ev, "model_dump") else dict(ev)
        if data.get("level") == "error" or data.get("stage") == "error":
            errors.append(f"[{data.get('agent')}] {data.get('message')}")
        elif data.get("level") in ("warn", "warning"):
            warnings.append(f"[{data.get('agent')}] {data.get('message')}")
        for e in translator.feed(data):
            push(e)

    orch = ResearchOrchestrator(on_trace, deep=False)
    report = None
    try:
        _plan, _findings, report, _critique = await orch.run(question)
        for e in translator.finish():
            push(e)
        for e in report_events(report):
            push(e)
        push({"type": "complete", "totalDurationMs": translator.elapsed_ms()})
    except Exception as exc:  # noqa: BLE001 - reported, not hidden
        errors.append(f"run aborted: {type(exc).__name__}: {str(exc)[:300]}")
    return report, out, errors, warnings, time.monotonic() - t0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    ap.add_argument("--out", help="write a verified replay recording here")
    args = ap.parse_args(argv)

    if os.environ.get("DEMO_FAKE") == "1":
        print("Refusing: DEMO_FAKE=1 would record a fake run.", file=sys.stderr)
        return 2
    os.environ.setdefault("MAX_SUBAGENTS", "3")
    os.environ.setdefault("MAX_SEARCH_RESULTS_PER_AGENT", "4")

    from research_system.core import llm, retry

    provider, model = llm.provider_info()
    if not llm.is_configured() or not os.environ.get("TAVILY_API_KEY"):
        print(f"Not configured for provider {provider!r} (model key/name or TAVILY_API_KEY missing).",
              file=sys.stderr)
        return 2
    retry.STATS.reset()
    print(f"provider={provider} model={model}\nquestion={args.question}\nrunning...", flush=True)

    report, out, errors, warnings, wall = asyncio.run(_run(args.question))
    s = retry.STATS
    print(f"\nwall-clock: {wall:.1f}s")
    print(f"model requests (HTTP, incl. retries): {s.requests}")
    print(f"429 responses: {s.rate_limited}")
    print(f"final failures after retries: {s.final_failures}")
    print(f"pipeline errors: {len(errors)}")
    for e in errors:
        print(f"  - {e}")
    print(f"pipeline warnings: {len(warnings)}")
    for w in warnings:
        print(f"  - {w}")
    if report is not None:
        words = sum(len(sec.body_markdown.split()) for sec in report.sections)
        print(f"report: {report.title!r}, {len(report.sections)} sections, ~{words} words, "
              f"{len(report.all_sources)} sources")
    ok = report is not None and not errors
    print("RESULT:", "ok" if ok else "FAILED (nothing saved)")

    if ok and args.out:
        events, prev = [], 0.0
        for t, ev in out:
            events.append({"delayMs": int((t - prev) * 1000), "event": ev})
            prev = t
        data = {
            "meta": {"provider": provider, "model": model, "question": args.question,
                     "recordedAt": datetime.now(timezone.utc).isoformat(),
                     "wallClockSeconds": round(wall, 1)},
            "sha256": events_digest([e["event"] for e in events]),
            "events": events,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(data, ensure_ascii=False, indent=1))
        print(f"saved {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
