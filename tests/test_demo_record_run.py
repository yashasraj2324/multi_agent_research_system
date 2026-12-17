from demo import record_run


def _rec(events):
    return {"sha256": record_run.events_digest(events),
            "events": [{"delayMs": 0, "event": e} for e in events]}


def test_digest_detects_one_event_edit():
    events = [{"type": "log", "n": 1}, {"type": "complete"}]
    rec = _rec(events)
    assert record_run.verify_recording(rec)
    rec["events"][0]["event"]["n"] = 2
    assert not record_run.verify_recording(rec)


def test_refuses_fake_mode(monkeypatch):
    monkeypatch.setenv("DEMO_FAKE", "1")
    assert record_run.main(["q"]) == 2


def test_run_collects_warnings_and_errors_separately(monkeypatch):
    import asyncio

    import research_system.orchestrator as orch_mod
    from research_system.core.schemas import ReportSection, ResearchReport

    report = ResearchReport(title="T", executive_summary="S",
                            sections=[ReportSection(heading="B", body_markdown="x")], all_sources=[])

    class Stub:
        def __init__(self, on_trace, **kw):
            self.on_trace = on_trace

        async def run(self, q):
            self.on_trace({"agent": "Memory", "stage": "semantic", "level": "warn",
                           "message": "Semantic memory disabled"})
            self.on_trace({"agent": "Search", "stage": "error", "level": "error", "message": "bad json"})
            self.on_trace({"agent": "Planner", "stage": "done", "level": "info", "message": "ok"})
            return None, [], report, None

    monkeypatch.setattr(orch_mod, "ResearchOrchestrator", Stub)
    _report, _out, errors, warnings, _wall = asyncio.run(record_run._run("q"))
    assert errors == ["[Search] bad json"]
    assert warnings == ["[Memory] Semantic memory disabled"]
