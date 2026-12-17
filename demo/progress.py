"""Turns the orchestrator's trace events into progress for the live UI.

The orchestrator already emits `TraceEvent`s (agent, stage, message). This
module only reads them; it never talks to the pipeline.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

WAITING, WORKING, DONE, FAILED = "waiting", "working", "done", "failed"


@dataclass(frozen=True)
class Step:
    key: str
    label: str
    blurb: str
    weight: float


STEPS: tuple[Step, ...] = (
    Step("plan", "Plan", "Splits the question into research tasks", 0.08),
    Step("search", "Search", "Agents read the web in parallel", 0.40),
    Step("summarize", "Summarize", "Merges all findings into one brief", 0.10),
    Step("write", "Write", "One writer per section, in parallel", 0.32),
    Step("critique", "Critique", "Scores the draft and flags weak spots", 0.10),
)
_ORDER = [s.key for s in STEPS]

_SLOT = re.compile(r"\[((?:st|gap)[\w-]*)\]")
_COUNT = re.compile(r"(\d+)\s+(?:sections|writers)")
_FRACTION = re.compile(r"section\s+\d+\s*/\s*(\d+)", re.IGNORECASE)


class RunTracker:
    def __init__(self) -> None:
        self.state: dict[str, str] = {k: WAITING for k in _ORDER}
        self.search_slots: dict[str, str] = {}
        self.write_total = 0
        self.write_done = 0

    # ------------------------------------------------------------------ feed

    def _advance_before(self, key: str) -> None:
        """Starting a step means every earlier step is over."""
        for earlier in _ORDER[: _ORDER.index(key)]:
            if self.state[earlier] in (WAITING, WORKING):
                self.state[earlier] = DONE
        for sid, st in self.search_slots.items():
            if st in (WAITING, WORKING) and _ORDER.index(key) > _ORDER.index("search"):
                self.search_slots[sid] = DONE

    def feed(self, event: dict) -> None:
        agent = str(event.get("agent", "")).lower()
        stage = str(event.get("stage", "")).lower()
        message = str(event.get("message", ""))

        if agent == "planner":
            if stage == "start":
                self.state["plan"] = WORKING
            elif stage == "done":
                self.state["plan"] = DONE

        elif agent in ("search", "gapfiller"):
            match = _SLOT.search(message)
            sid = match.group(1) if match else None
            if sid is None:
                return
            if stage == "spawn":
                self.search_slots.setdefault(sid, WAITING)
            elif stage == "start":
                self._advance_before("search")
                self.search_slots[sid] = WORKING
                self.state["search"] = WORKING
            elif stage in ("done", "error"):
                self.search_slots[sid] = DONE if stage == "done" else FAILED
                if all(s in (DONE, FAILED) for s in self.search_slots.values()):
                    self.state["search"] = DONE

        elif agent == "summarizer":
            if stage == "start":
                self._advance_before("summarize")
                self.state["summarize"] = WORKING
            elif stage == "done":
                self.state["summarize"] = DONE

        elif agent == "outliner":
            if stage == "start":
                self._advance_before("write")
                self.state["write"] = WORKING
            elif stage == "done":
                m = _COUNT.search(message)
                if m:
                    self.write_total = int(m.group(1))

        elif agent == "sectionwriter":
            self.state["write"] = WORKING if self.state["write"] != DONE else DONE
            if stage == "start":
                m = _COUNT.search(message)
                if m:
                    self.write_total = int(m.group(1))
            elif stage == "done":
                self.write_done += 1
                m = _FRACTION.search(message)
                if m:
                    self.write_total = max(self.write_total, int(m.group(1)))

        elif agent == "compiler":
            if stage == "start":
                self._advance_before("critique")

        elif agent == "critique":
            if stage == "start":
                self._advance_before("critique")
                self.state["critique"] = WORKING
            elif stage in ("done", "error"):
                self.state["critique"] = DONE

    def finish(self) -> None:
        for k in _ORDER:
            self.state[k] = DONE
        self.write_done = max(self.write_done, self.write_total)
        for sid in self.search_slots:
            if self.search_slots[sid] in (WAITING, WORKING):
                self.search_slots[sid] = DONE

    # --------------------------------------------------------------- readout

    def _fraction(self, key: str) -> float:
        st = self.state[key]
        if st == DONE:
            return 1.0
        if st == WAITING:
            return 0.0
        if key == "search" and self.search_slots:
            done = sum(1 for s in self.search_slots.values() if s in (DONE, FAILED))
            return 0.1 + 0.9 * done / len(self.search_slots)
        if key == "write":
            # Start low so the bar never drops when the section count arrives.
            if not self.write_total:
                return 0.1
            return 0.1 + 0.9 * min(self.write_done, self.write_total) / self.write_total
        return 0.5

    def progress(self) -> float:
        total = sum(s.weight * self._fraction(s.key) for s in STEPS)
        return max(0.0, min(1.0, total))

    def slots(self, key: str) -> list[str]:
        """Per-agent states for the parallel steps, empty for the others."""
        if key == "search":
            return list(self.search_slots.values())
        if key == "write" and self.write_total:
            done = min(self.write_done, self.write_total)
            rest = WORKING if self.state["write"] == WORKING else WAITING
            if self.state["write"] == DONE:
                return [DONE] * self.write_total
            return [DONE] * done + [rest] * (self.write_total - done)
        return []

    def detail(self, key: str) -> str:
        st = self.state[key]
        slots = self.slots(key)
        if key == "search" and slots:
            done = sum(1 for s in slots if s in (DONE, FAILED))
            return f"{done} of {len(slots)} done" if st != DONE else f"{len(slots)} agents finished"
        if key == "write" and slots:
            done = sum(1 for s in slots if s == DONE)
            return f"{done} of {len(slots)} written" if st != DONE else f"{len(slots)} sections written"
        return {WAITING: "Waiting", WORKING: "Working", DONE: "Done", FAILED: "Failed"}[st]
