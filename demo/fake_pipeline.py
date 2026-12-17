"""A stand-in pipeline for building and testing the UI without API keys.

Enable with DEMO_FAKE=1. It emits the same trace events as the real
orchestrator and returns the saved sample report. Nothing is sent anywhere.
"""
from __future__ import annotations

import asyncio
import os
from typing import Callable

from research_system.core.schemas import Critique, TraceEvent

from .sample import load_sample

SPEED = float(os.environ.get("DEMO_FAKE_SPEED", "1.0"))


async def _pause(seconds: float) -> None:
    await asyncio.sleep(seconds * SPEED)


class FakeOrchestrator:
    def __init__(
        self,
        on_trace: Callable[[TraceEvent], None] | None = None,
        *,
        deep: bool = False,
        session_id: str | None = None,
        **_: object,
    ) -> None:
        self.on_trace = on_trace or (lambda ev: None)
        self.session_id = session_id

    def _emit(self, agent: str, stage: str, message: str, level: str = "info") -> None:
        self.on_trace(TraceEvent(agent=agent, stage=stage, message=message, level=level))  # type: ignore[arg-type]

    async def run(self, query: str):
        _, report = load_sample()
        self._emit("Planner", "start", f"Decomposing query: {query!r}")
        await _pause(1.2)
        self._emit("Planner", "done", "Plan ready: 3 subtasks, complexity=moderate", "success")
        goals = ["Market size and growth", "Leading companies", "Technical bottlenecks"]
        for i, goal in enumerate(goals, start=1):
            self._emit("Search", "spawn", f"[st{i}] {goal}")
        for i, goal in enumerate(goals, start=1):
            self._emit("Search", "start", f"[st{i}] {goal}")
        for i, delay in enumerate((1.6, 0.9, 1.1), start=1):
            await _pause(delay)
            self._emit("Search", "done", f"[st{i}] {3 + i} findings, {4 + i} sources (medium)", "success")
        self._emit("Summarizer", "start", "Merging findings from all subagents…")
        await _pause(1.0)
        self._emit("Summarizer", "done", "Synthesis brief ready", "success")
        self._emit("Outliner", "start", "Generating hierarchical report outline…")
        await _pause(0.8)
        n = len(report.sections)
        self._emit("Outliner", "done", f"Outline ready: {n} sections.", "success")
        self._emit("SectionWriter", "start", f"Spawning {n} writers in parallel…")
        for i, sec in enumerate(report.sections, start=1):
            await _pause(0.7)
            self._emit("SectionWriter", "done", f"Finished section {i}/{n}: {sec.heading}")
        self._emit("Compiler", "start", "Assembling sections into final ResearchReport…", "success")
        self._emit("Critique", "start", "Critiquing final report for gaps, bias, rigor…")
        await _pause(1.0)
        critique = Critique(
            weaknesses=[
                "Several market figures come from a single analyst report.",
                "Company comparisons mix shipped units with announced targets.",
            ],
            missing_angles=["Regulation and safety standards"],
            unsupported_claims=[],
            overall_score=8,
            recommendations=["Add a second independent source for the 2028 market forecast."],
        )
        self._emit("Critique", "done", "Score 8/10 · 2 weakness(es), 1 missing angle(s)", "success")
        return None, [], report, critique

    async def _answer_from_context(self, user_message: str) -> str:
        await _pause(0.8)
        return (
            "This is a canned answer from the fake pipeline. With live keys, the app "
            "answers from the research it collected for this report."
        )
