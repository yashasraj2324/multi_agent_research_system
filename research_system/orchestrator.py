"""Orchestrator — runs the full multi-agent research pipeline.

Standard mode:  Planner → parallel Search → Summarizer → Writer
Deep mode adds: Planner(deep) → parallel Search(deep) → Lead Review
                    → optional gap-filler Search subagents (iterative loop)
                    → Summarizer → Writer → Citation Agent (audit pass)

Every run gets a `MemoryStore` (per-session KV in Mongo). The orchestrator
pre-populates it with the plan + original query; subagents can fetch them
via a `memory_read` tool. This mirrors Anthropic's "save plan to Memory"
pattern from the multi-agent research article.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from typing import Callable
from urllib.parse import urlsplit, urlunsplit

from pydantic_ai import Agent

from .agents.citation import build_citation_agent
from .agents.critique import build_critique_agent
from .agents.planner import build_planner_agent
from .agents.reviewer import build_reviewer_agent
from .agents.router import build_router_agent
from .agents.search import SearchDeps, build_search_agent
from .agents.summarizer import build_summarizer_agent
from .agents.outliner import build_outliner_agent
from .agents.section_writer import build_section_writer_agent
from .agents.writer import build_writer_agent
from .core.config import config
from .core.llm import get_model
from .db.memory import MemoryStore
from .core.schemas import (
    Critique,
    GapFollowup,
    IntentCategory,
    LeadReview,
    ResearchPlan,
    ResearchReport,
    ReportSection,
    SourceCitation,
    Subtask,
    SubagentFinding,
    TraceEvent,
)
from .tools.search import TavilySearchTool


TraceCallback = Callable[[TraceEvent], None]


LOCAL_ANSWER_PROMPT = """You answer conversational follow-ups for a research session.

Use only the supplied session context. If the context is insufficient, say what
is missing and suggest a targeted follow-up search. Be concise but useful.
Preserve citations/URLs from the context whenever they support the answer."""


FOLLOWUP_ANSWER_PROMPT = """You answer a user's targeted research follow-up.

Use the newly gathered finding plus prior session context. Separate what is
known from what remains uncertain, cite URLs inline, and avoid inventing."""


CONSOLIDATION_KEYWORDS = (
    "consolidated report",
    "consolidate report",
    "consolidate the report",
    "generate a report",
    "generate report",
    "create a report",
    "make a report",
    "final report",
    "compile report",
    "report from above",
    "report based on",
)


class ResearchOrchestrator:
    """Coordinates the multi-agent research flow (standard + deep mode)."""

    def __init__(
        self,
        on_trace: TraceCallback | None = None,
        *,
        deep: bool = False,
        max_followup_rounds: int = 1,
        session_id: str | None = None,
    ) -> None:
        self.on_trace = on_trace or (lambda ev: None)
        self.deep = deep
        self.max_followup_rounds = max_followup_rounds
        self.session_id = session_id or f"run-{uuid.uuid4().hex[:12]}"
        self.memory = MemoryStore(self.session_id)

    # ---------- helpers ----------

    def _emit(self, agent: str, stage: str, message: str, level: str = "info") -> None:
        ev = TraceEvent(agent=agent, stage=stage, message=message, level=level)  # type: ignore[arg-type]
        self.on_trace(ev)

    def _followup_to_subtask(self, gap: GapFollowup) -> Subtask:
        return Subtask(
            id=gap.id,
            objective=gap.objective,
            output_format="Concise bullet list of source-backed facts.",
            suggested_queries=gap.suggested_queries or [],
            scope="narrow",
        )

    def _normalize_source_url(self, url: str) -> str:
        if not url:
            return ""
        parts = urlsplit(url.strip())
        path = parts.path.rstrip("/") or parts.path
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))

    def _dedupe_sources(self, findings: list[SubagentFinding]) -> list[SourceCitation]:
        seen: dict[str, SourceCitation] = {}
        for f in findings:
            for s in f.sources:
                key = self._normalize_source_url(s.url)
                if key and key not in seen:
                    seen[key] = s
        return list(seen.values())

    def _context_snapshot(self, max_chars: int = 14000) -> str:
        keys = self.memory.keys()
        preferred = [
            "original_query",
            "mode",
            "plan",
            "synthesis_brief",
            "report",
            "critique",
            "last_followup_finding",
        ]
        finding_keys = [k for k in keys if k.startswith("finding.")]
        ordered = [k for k in preferred if k in keys] + finding_keys

        parts: list[str] = []
        for key in ordered:
            value = self.memory.read(key)
            if value is None:
                continue
            if isinstance(value, str):
                rendered = value
            else:
                rendered = json.dumps(value, default=str, ensure_ascii=False)
            parts.append(f"## {key}\n{rendered}")
            if sum(len(p) for p in parts) >= max_chars:
                break
        return "\n\n".join(parts)[:max_chars]

    def _looks_like_consolidation_request(self, user_message: str) -> bool:
        lowered = user_message.lower()
        return any(keyword in lowered for keyword in CONSOLIDATION_KEYWORDS)

    def _load_findings_from_memory(self) -> list[SubagentFinding]:
        findings: list[SubagentFinding] = []
        seen_ids: set[str] = set()

        raw_findings = self.memory.read("findings")
        if isinstance(raw_findings, list):
            for raw in raw_findings:
                try:
                    finding = SubagentFinding.model_validate(raw)
                except Exception:  # noqa: BLE001
                    continue
                findings.append(finding)
                seen_ids.add(finding.subtask_id)

        for key in self.memory.keys():
            if not key.startswith("finding."):
                continue
            raw = self.memory.read(key)
            if not raw:
                continue
            try:
                finding = SubagentFinding.model_validate(raw)
            except Exception:  # noqa: BLE001
                continue
            if finding.subtask_id not in seen_ids:
                findings.append(finding)
                seen_ids.add(finding.subtask_id)
        return findings

    async def _answer_from_context(self, user_message: str) -> str:
        self._emit("Context", "read", "Building answer from saved session context")
        context = self._context_snapshot()
        if not context.strip():
            return (
                "I do not have enough saved research context in this session yet. "
                "Ask a full research question first, or turn this into a targeted follow-up search."
            )

        agent: Agent[None, str] = Agent(
            get_model(),
            output_type=str,
            system_prompt=LOCAL_ANSWER_PROMPT,
            retries=1,
        )
        result = await agent.run(
            f"User message:\n{user_message}\n\nSession context:\n{context}\n\nAnswer now."
        )
        return result.output

    async def _answer_gap_followup(self, user_message: str) -> str:
        self._emit("FollowUp", "start", "Running targeted research for the follow-up")
        tool = TavilySearchTool()
        subtask = Subtask(
            id=f"gap-{uuid.uuid4().hex[:6]}",
            objective=user_message,
            output_format="Concise answer with source-backed bullets, uncertainty, and next questions.",
            suggested_queries=[user_message],
            scope="narrow",
        )
        finding = await self._run_subagent(subtask, tool)
        self.memory.write("last_followup_finding", finding.model_dump(mode="json"))

        existing_findings = []
        for key in self.memory.keys():
            if key.startswith("finding."):
                raw = self.memory.read(key)
                if raw:
                    existing_findings.append(SubagentFinding.model_validate(raw))
        all_sources = self._dedupe_sources(existing_findings)
        self.memory.write("all_sources", [s.model_dump(mode="json") for s in all_sources])

        context = self._context_snapshot()
        agent: Agent[None, str] = Agent(
            get_model(),
            output_type=str,
            system_prompt=FOLLOWUP_ANSWER_PROMPT,
            retries=1,
        )
        result = await agent.run(
            f"User follow-up:\n{user_message}\n\n"
            f"New finding:\n{finding.model_dump_json()}\n\n"
            f"Prior session context:\n{context}\n\n"
            "Answer the follow-up directly."
        )
        return result.output

    async def _consolidate_report(self, user_message: str) -> str:
        self._emit("Compiler", "start", "Generating consolidated report from session context")
        query = self.memory.read("original_query") or user_message
        findings = self._load_findings_from_memory()
        if not findings:
            existing_report = self.memory.read("report")
            if existing_report:
                report = ResearchReport.model_validate(existing_report)
                return (
                    f"I found an existing report, **{report.title}**, but no separate findings to consolidate. "
                    "Open the **Export** tab to download it."
                )
            return (
                "I do not have saved research findings to consolidate yet. "
                "Run the initial research first, then ask for the consolidated report."
            )

        plan_raw = self.memory.read("plan")
        try:
            plan = ResearchPlan.model_validate(plan_raw) if plan_raw else ResearchPlan(
                original_query=query,
                interpretation=query,
                approach="Consolidate saved research and follow-up findings into a final report.",
                complexity="moderate",
                subtasks=[],
            )
        except Exception:  # noqa: BLE001
            plan = ResearchPlan(
                original_query=query,
                interpretation=query,
                approach="Consolidate saved research and follow-up findings into a final report.",
                complexity="moderate",
                subtasks=[],
            )

        all_sources = self._dedupe_sources(findings)
        brief = await self._synthesize(query, plan, findings)
        consolidation_brief = (
            f"{brief}\n\n"
            f"User consolidation instruction: {user_message}\n\n"
            "The final report must integrate the original research and every follow-up finding. "
            "Do not explain how to write a report; write the consolidated report itself."
        )
        self.memory.write("synthesis_brief", consolidation_brief)
        self.memory.write("all_sources", [s.model_dump(mode="json") for s in all_sources])

        report = await self._write(query, consolidation_brief, all_sources)
        if self.deep:
            report = await self._audit_citations(report)
        critique = await self._critique(report, query)
        if critique:
            report.quality_notes = [
                *critique.weaknesses[:3],
                *[f"Missing angle: {angle}" for angle in critique.missing_angles[:2]],
            ][:5]
            self.memory.write("critique", critique.model_dump(mode="json"))

        self.memory.write("findings", [f.model_dump(mode="json") for f in findings])
        self.memory.write("report", report.model_dump(mode="json"))
        self._index_research_memory(query, findings, report)
        return (
            f"Generated consolidated report **{report.title}** with "
            f"{len(report.sections)} sections and {len(report.all_sources)} unique sources."
            + (f" Critique score: {critique.overall_score}/10." if critique else "")
            + "\n\nOpen the **Export** tab for Markdown/PDF."
        )

    def _index_research_memory(
        self,
        query: str,
        findings: list[SubagentFinding],
        report: ResearchReport | None = None,
    ) -> None:
        chunks: list[str] = [f"Original query: {query}"]
        for finding in findings:
            source_urls = ", ".join(s.url for s in finding.sources if s.url)
            chunks.append(
                f"Finding {finding.subtask_id}: {finding.objective}\n"
                f"Confidence: {finding.confidence}\n"
                f"Key findings:\n- " + "\n- ".join(finding.key_findings) + "\n"
                f"Gaps: {finding.gaps}\nSources: {source_urls}"
            )
        if report:
            chunks.append(
                f"Report: {report.title}\n"
                f"Executive summary: {report.executive_summary}\n"
                f"Quality notes: {'; '.join(report.quality_notes)}"
            )

        from .db.vector import get_vector_store, semantic_available

        if not semantic_available():
            return  # the "Semantic memory disabled" warning is emitted at the start of run()
        try:
            get_vector_store().add_chunks(
                self.session_id,
                chunks,
                {"kind": "research_context", "query": query},
            )
            self._emit("Memory", "index", f"Indexed {len(chunks)} context chunks")
        except Exception as exc:  # noqa: BLE001
            self._emit("Memory", "index", f"Semantic index skipped: {exc}", level="warn")

    # ---------- individual stages ----------

    async def _plan(self, query: str) -> ResearchPlan:
        self._emit(
            "Planner",
            "start",
            f"{'[DEEP] ' if self.deep else ''}Decomposing query: {query!r}",
        )
        planner = build_planner_agent(deep=self.deep)
        result = await planner.run(query)
        plan = result.output
        cap = 6 if self.deep else config.MAX_SUBAGENTS
        if len(plan.subtasks) > cap:
            plan.subtasks = plan.subtasks[:cap]
        self._emit(
            "Planner",
            "done",
            f"Plan ready: {len(plan.subtasks)} subtasks, complexity={plan.complexity}",
            level="success",
        )
        for st in plan.subtasks:
            # `spawn` events let the UI reserve a chip for each subagent up-front
            self._emit(
                "Search",
                "spawn",
                f"[{st.id}] {st.objective}",
                level="info",
            )
        return plan

    async def _run_subagent(
        self, subtask: Subtask, tool: TavilySearchTool
    ) -> SubagentFinding:
        tag = "Search" if not subtask.id.startswith("gap") else "GapFiller"
        self._emit(tag, "start", f"[{subtask.id}] {subtask.objective}")
        agent = build_search_agent(deep=self.deep)
        min_calls = "4-8" if self.deep else "2-4"
        prompt = (
            f"Subtask id: {subtask.id}\n"
            f"Objective: {subtask.objective}\n"
            f"Expected output format: {subtask.output_format}\n"
            f"Suggested queries: {subtask.suggested_queries}\n"
            f"Scope: {subtask.scope}\n\n"
            f"Use the web_search tool {min_calls} times and return a SubagentFinding."
        )
        deps = SearchDeps(tool=tool, memory=self.memory)
        try:
            result = await agent.run(prompt, deps=deps)
            finding = result.output
            finding.subtask_id = subtask.id
            # Persist finding to shared memory so later stages can look it up
            self.memory.write(f"finding.{subtask.id}", finding.model_dump(mode="json"))
            self._emit(
                tag,
                "done",
                f"[{subtask.id}] {len(finding.key_findings)} findings, "
                f"{len(finding.sources)} sources ({finding.confidence})",
                level="success",
            )
            return finding
        except Exception as exc:  # noqa: BLE001
            self._emit(tag, "error", f"[{subtask.id}] failed: {exc}", level="error")
            return SubagentFinding(
                subtask_id=subtask.id,
                objective=subtask.objective,
                key_findings=[],
                sources=[],
                confidence="low",
                gaps=f"Subagent failed: {exc}",
            )

    async def _review(
        self, query: str, plan: ResearchPlan, findings: list[SubagentFinding]
    ) -> LeadReview:
        """Deep-mode iterative loop: Lead reviews first-pass findings."""
        self._emit("LeadReview", "start", "Reviewing first-pass coverage for gaps…")
        reviewer = build_reviewer_agent()

        parts = [
            f"Original query: {query}",
            f"Plan approach: {plan.approach}",
            "",
            "Findings so far:",
        ]
        for f in findings:
            parts.append(f"### Subtask {f.subtask_id} — {f.objective}")
            parts.append(f"Confidence: {f.confidence}")
            if f.gaps:
                parts.append(f"Gaps: {f.gaps}")
            parts.append("Key findings:")
            for k in f.key_findings:
                parts.append(f"- {k}")
            parts.append("")

        result = await reviewer.run("\n".join(parts))
        review = result.output
        if len(review.followups) > 4:
            review.followups = review.followups[:4]
        self._emit(
            "LeadReview",
            "done",
            f"{'Sufficient.' if review.is_sufficient else 'Gaps found.'} "
            f"{len(review.followups)} follow-up(s).",
            level="success",
        )
        for g in review.followups:
            self._emit("LeadReview", "followup", f"[{g.id}→{g.parent_subtask_id}] {g.objective}")
        return review

    async def _synthesize(
        self, query: str, plan: ResearchPlan, findings: list[SubagentFinding]
    ) -> str:
        self._emit("Summarizer", "start", "Merging findings from all subagents…")
        summarizer = build_summarizer_agent()

        parts = [f"Original query: {query}", f"Plan approach: {plan.approach}", ""]
        for f in findings:
            parts.append(f"### Subtask {f.subtask_id} — {f.objective}")
            parts.append(f"Confidence: {f.confidence}")
            if f.gaps:
                parts.append(f"Gaps: {f.gaps}")
            parts.append("Key findings:")
            for k in f.key_findings:
                parts.append(f"- {k}")
            if f.sources:
                parts.append("Sources:")
                for s in f.sources:
                    parts.append(f"  - {s.title} — {s.url}")
            parts.append("")
        brief = "\n".join(parts)

        result = await summarizer.run(brief)
        self._emit("Summarizer", "done", "Synthesis brief ready", level="success")
        return result.output

    async def _write(
        self, query: str, brief: str, all_sources: list[SourceCitation]
    ) -> ResearchReport:
        self._emit("Outliner", "start", "Generating hierarchical report outline…")
        outliner = build_outliner_agent()

        outline_prompt = (
            f"Original user query:\n{query}\n\n"
            f"Synthesized brief:\n{brief}\n\n"
            "Now produce the ReportOutline."
        )
        
        outline_result = await outliner.run(outline_prompt)
        outline = outline_result.output
        self._emit(
            "Outliner",
            "done",
            f"Outline ready: {len(outline.sections)} sections.",
            level="success",
        )

        numbered = "\n".join(
            f"[{i + 1}] {s.title} — {s.url}" for i, s in enumerate(all_sources)
        )
        
        self._emit("SectionWriter", "start", f"Spawning {len(outline.sections)} writers in parallel…")
        
        async def _write_section(sec_idx: int, sec: object) -> ReportSection:
            writer_agent = build_section_writer_agent()
            prompt = (
                f"Original user query:\n{query}\n\n"
                f"Synthesized brief:\n{brief}\n\n"
                f"Numbered sources you may cite (use [n] inline):\n{numbered}\n\n"
                f"Your assigned Section Outline:\nHeading: {sec.heading}\nFocus Areas: {sec.focus_areas}\n\n"
                "Write your ReportSection now. Be extremely detailed."
            )
            res = await writer_agent.run(prompt)
            self._emit("SectionWriter", "done", f"Finished section {sec_idx + 1}/{len(outline.sections)}: {sec.heading}")
            return res.output

        # Run section writers in parallel
        tasks = [
            _write_section(i, sec)
            for i, sec in enumerate(outline.sections)
        ]
        sections = await asyncio.gather(*tasks)

        self._emit(
            "Compiler",
            "start",
            "Assembling sections into final ResearchReport…",
            level="success",
        )
        
        report = ResearchReport(
            title=outline.title,
            executive_summary=outline.executive_summary,
            sections=list(sections),
            all_sources=all_sources
        )
        
        return report

    async def _audit_citations(self, report: ResearchReport) -> ResearchReport:
        """Deep-mode citation audit pass (Anthropic-style CitationAgent)."""
        self._emit("CitationAgent", "start", "Auditing every claim for source attribution…")
        agent = build_citation_agent()

        numbered = "\n".join(
            f"[{i + 1}] {s.title} — {s.url}" for i, s in enumerate(report.all_sources)
        )
        current_sections = "\n\n".join(
            f"## {sec.heading}\n{sec.body_markdown}" for sec in report.sections
        )
        prompt = (
            f"Report title: {report.title}\n\n"
            f"Executive summary:\n{report.executive_summary}\n\n"
            f"Current sections:\n{current_sections}\n\n"
            f"Available sources (numbered):\n{numbered}\n\n"
            "Audit the citations, renumber consistently, and return the polished sections."
        )
        try:
            result = await agent.run(prompt)
            audit = result.output
        except Exception as exc:  # noqa: BLE001
            self._emit("CitationAgent", "error", f"Skipping audit: {exc}", level="warn")
            return report

        report.sections = audit.fixed_sections or report.sections
        if audit.ordered_sources:
            report.all_sources = audit.ordered_sources
        self._emit(
            "CitationAgent",
            "done",
            f"Audit complete — {len(report.all_sources)} sources, {audit.notes or 'no issues'}",
            level="success",
        )
        return report

    async def _critique(self, report: ResearchReport, query: str) -> Critique | None:
        """Run the Critique Agent — honest quality assessment of the final report."""
        self._emit("Critique", "start", "Critiquing final report for gaps, bias, rigor…")
        agent = build_critique_agent()

        sources_block = "\n".join(
            f"[{i + 1}] {s.title} — {s.url}"
            for i, s in enumerate(report.all_sources)
        )
        body_block = "\n\n".join(
            f"## {sec.heading}\n{sec.body_markdown}" for sec in report.sections
        )
        prompt = (
            f"Original user query:\n{query}\n\n"
            f"Report title: {report.title}\n\n"
            f"Executive summary:\n{report.executive_summary}\n\n"
            f"Body:\n{body_block}\n\n"
            f"Sources cited:\n{sources_block}\n\n"
            "Return a Critique. Be honest, specific, and terse."
        )
        try:
            result = await agent.run(prompt)
            critique = result.output
        except Exception as exc:  # noqa: BLE001
            self._emit("Critique", "error", f"Critique skipped: {exc}", level="warn")
            return None

        self._emit(
            "Critique",
            "done",
            f"Score {critique.overall_score}/10 · "
            f"{len(critique.weaknesses)} weakness(es), "
            f"{len(critique.missing_angles)} missing angle(s)",
            level="success",
        )
        return critique

    # ---------- public API ----------

    async def run(
        self, query: str
    ) -> tuple[ResearchPlan, list[SubagentFinding], ResearchReport, Critique | None]:
        tool = TavilySearchTool()

        from .db.vector import SEMANTIC_DISABLED_MESSAGE, semantic_available

        if not semantic_available():
            self._emit("Memory", "semantic", SEMANTIC_DISABLED_MESSAGE, level="warn")

        self.memory.write("original_query", query)
        self.memory.write("mode", "deep" if self.deep else "standard")
        self._emit("Memory", "init", f"session_id={self.session_id}")

        # 1. Plan
        plan = await self._plan(query)
        self.memory.write("plan", plan.model_dump(mode="json"))
        self._emit("Memory", "write", "plan saved (key='plan')")

        # 2. First-pass parallel search
        findings: list[SubagentFinding] = list(
            await asyncio.gather(
                *[self._run_subagent(st, tool) for st in plan.subtasks]
            )
        )

        # 3. Deep mode: iterative gap-filling loop
        if self.deep:
            rounds = 0
            while rounds < self.max_followup_rounds:
                rounds += 1
                review = await self._review(query, plan, findings)
                if review.is_sufficient or not review.followups:
                    break
                self._emit(
                    "LeadReview",
                    "spawn",
                    f"Spawning {len(review.followups)} gap-filler subagent(s), round {rounds}",
                )
                followup_subtasks = [self._followup_to_subtask(g) for g in review.followups]
                # Emit spawn events so UI reserves chips for gap-fillers too
                for st in followup_subtasks:
                    self._emit("GapFiller", "spawn", f"[{st.id}] {st.objective}")
                followup_findings = await asyncio.gather(
                    *[self._run_subagent(st, tool) for st in followup_subtasks]
                )
                findings.extend(followup_findings)
                plan.subtasks.extend(followup_subtasks)

        # 4. Deduplicate sources
        all_sources = self._dedupe_sources(findings)
        self.memory.write("all_sources", [s.model_dump(mode="json") for s in all_sources])

        # 5. Synthesize + write
        brief = await self._synthesize(query, plan, findings)
        self.memory.write("synthesis_brief", brief)
        report = await self._write(query, brief, all_sources)

        # 6. Deep mode: citation audit
        if self.deep:
            report = await self._audit_citations(report)

        # 7. Critique pass (always) — honest quality signal
        critique = await self._critique(report, query)
        if critique:
            report.quality_notes = [
                *critique.weaknesses[:3],
                *[f"Missing angle: {angle}" for angle in critique.missing_angles[:2]],
            ][:5]
            self.memory.write("critique", critique.model_dump(mode="json"))
        self.memory.write("findings", [f.model_dump(mode="json") for f in findings])
        self.memory.write("report", report.model_dump(mode="json"))
        self._index_research_memory(query, findings, report)

        return plan, findings, report, critique

    async def chat_turn(self, session_id: str, user_message: str) -> IntentCategory:
        """Evaluates an incoming message and routes it based on intent."""
        # 1. Update session / memory context
        self.session_id = session_id
        self.memory = MemoryStore(self.session_id)
        
        self._emit("Router", "start", f"Evaluating intent for message: {user_message!r}")

        # 2. Fetch relevant context to inform the router.
        original_query = self.memory.read("original_query")
        original_query_text = original_query if original_query else "No prior query"
        
        # 3. Call Router Agent
        router = build_router_agent()
        prompt = (
            f"Original Query: {original_query_text}\n"
            f"User Message: {user_message}\n"
        )
        
        try:
            result = await router.run(prompt)
            intent = result.output
        except Exception as exc:  # noqa: BLE001
            self._emit("Router", "error", f"Intent routing failed: {exc}", level="error")
            # Default fallback
            intent = IntentCategory(category="LOCAL_ANSWER", reasoning=f"Error during classification: {exc}")

        if self._looks_like_consolidation_request(user_message) and self._load_findings_from_memory():
            intent = IntentCategory(
                category="CONSOLIDATE_REPORT",
                reasoning="User asked to generate a consolidated report from existing session research.",
            )

        self._emit(
            "Router", 
            "done", 
            f"Intent classified as {intent.category} ({intent.reasoning})", 
            level="success"
        )
        
        # 4. Route based on intent.category
        if intent.category == "LOCAL_ANSWER":
            self._emit("Router", "route", "Handling as LOCAL_ANSWER (using local context)")
            intent.response = await self._answer_from_context(user_message)
            self.memory.write("last_response", intent.response)
        elif intent.category == "GAP_FILLER":
            self._emit("Router", "route", "Handling as GAP_FILLER (spawning targeted subagents)")
            intent.response = await self._answer_gap_followup(user_message)
            self.memory.write("last_response", intent.response)
        elif intent.category == "CONSOLIDATE_REPORT":
            self._emit("Router", "route", "Handling as CONSOLIDATE_REPORT (compiling saved findings)")
            intent.response = await self._consolidate_report(user_message)
            self.memory.write("last_response", intent.response)
        elif intent.category == "FULL_RUN":
            self._emit("Router", "route", "Handling as FULL_RUN (triggering full pipeline)")
            # Execute the full pipeline for a brand new query
            plan, findings, report, critique = await self.run(user_message)
            intent.response = (
                f"Generated **{report.title}** with {len(report.sections)} sections, "
                f"{len(report.all_sources)} unique sources"
                + (f", and a critique score of {critique.overall_score}/10." if critique else ".")
                + "\n\nOpen the **Export** tab for Markdown/PDF, or ask a follow-up question."
            )
            self.memory.write("last_response", intent.response)
            
        return intent
