import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from demo_api.events import Translator, report_events, split_citations  # noqa: E402
from research_system.core.schemas import ReportSection, ResearchReport, SourceCitation  # noqa: E402


def ev(agent, stage, message="", level="info"):
    return {"agent": agent, "stage": stage, "message": message, "level": level}


def test_split_citations():
    assert split_citations("a [1, 2] b [3] c [4,5,6]") == "a [1][2] b [3] c [4][5][6]"


def test_stage_events_follow_the_pipeline():
    t = Translator()
    out = []
    for e in [ev("Planner", "start", "go"), ev("Planner", "done", "ok"),
              ev("Search", "spawn", "[st1] a"), ev("Search", "start", "[st1] a"),
              ev("Search", "done", "[st1] 3 findings"), ev("Summarizer", "start", "m")]:
        out += list(t.feed(e))
    stages = [(x["stage"], x["status"]) for x in out if x["type"] == "stage"]
    assert stages == [("planner", "active"), ("planner", "completed"),
                      ("searcher", "active"), ("searcher", "completed"),
                      ("analyst", "active")]
    logs = [x for x in out if x["type"] == "log"]
    assert logs[0]["entry"]["agentName"] == "Planner" and logs[-1]["entry"]["stage"] == "analyst"
    assert all(x["entry"]["id"] for x in logs)


def test_report_events_skip_duplicate_summary_and_fix_citations():
    report = ResearchReport(
        title="T", executive_summary="Sum [1, 2].",
        sections=[ReportSection(heading="Executive summary", body_markdown="dup"),
                  ReportSection(heading="Body", body_markdown="Text [1, 2].")],
        all_sources=[SourceCitation(id="1", title="A", url="https://www.a.example/x"),
                     SourceCitation(id="2", title="B", url="https://b.example/y")],
    )
    events = list(report_events(report))
    assert events[0]["sources"][0]["domain"] == "a.example"
    assert events[1]["executiveSummary"] == "Sum [1][2]."
    deltas = [e["text"] for e in events if e["type"] == "report_delta"]
    assert deltas == ["## Body\n\nText [1][2].\n\n"]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("BACKEND_SECRET", "s3cret")
    monkeypatch.setenv("DEMO_FAKE", "1")
    monkeypatch.setenv("DEMO_FAKE_SPEED", "0")
    import demo.fake_pipeline as fp
    import demo_api.app as api
    from demo.guard import UsageLedger

    monkeypatch.setattr(fp, "SPEED", 0.0)
    monkeypatch.setattr(api, "LEDGER", UsageLedger(2, 1))
    return TestClient(api.app)


def _events(resp):
    return [json.loads(c[6:]) for c in resp.text.split("\n\n") if c.startswith("data: ")]


def test_requires_secret(client):
    assert client.post("/research", json={"question": "a valid question here"}).status_code == 401
    r = client.post("/research", json={"question": "a valid question here"},
                    headers={"X-Backend-Secret": "nope"})
    assert r.status_code == 401


def test_rejects_bad_question(client):
    r = client.post("/research", json={"question": "short"}, headers={"X-Backend-Secret": "s3cret"})
    assert r.status_code == 400


def test_full_fake_run_streams_everything_the_ui_needs(client):
    r = client.post("/research", json={"question": "How do humanoid robots work?"},
                    headers={"X-Backend-Secret": "s3cret"})
    assert r.status_code == 200
    events = _events(r)
    kinds = [e["type"] for e in events]
    assert kinds[-1] == "complete" and "error" not in kinds
    assert {"stage", "log", "sources", "report_meta", "report_delta"} <= set(kinds)
    done = {e["stage"] for e in events if e["type"] == "stage" and e["status"] == "completed"}
    assert done == {"planner", "searcher", "analyst", "writer", "verifier"}
    assert kinds.index("sources") < kinds.index("report_delta")


def test_daily_cap_applies_across_requests(client):
    h = {"X-Backend-Secret": "s3cret"}
    for _ in range(2):
        assert client.post("/research", json={"question": "a valid question here"}, headers=h).status_code == 200
    r = client.post("/research", json={"question": "a valid question here"}, headers=h)
    assert r.status_code == 503 and r.json()["error"] == "DAILY_CAP"


def _src(n, domain):
    return SourceCitation(id=str(n), title=f"S{n}", url=f"https://{domain}/p{n}")


def test_source_shortfall_thresholds():
    from demo.guard import source_shortfall

    ok = [_src(i, f"d{i % 4}.example") for i in range(6)]
    assert source_shortfall(ok) is None
    assert source_shortfall(ok[:5]) == (5, 4)                       # too few sources
    same_site = [_src(i, "a.example") for i in range(8)]
    assert source_shortfall(same_site) == (8, 1)                    # too few domains
    www = [_src(i, "www.a.example" if i % 2 else "a.example") for i in range(8)]
    assert source_shortfall(www)[1] == 1                            # www. is the same site


def test_live_run_with_too_few_sources_returns_error_not_report(client, monkeypatch):
    import demo_api.app as api

    thin = ResearchReport(title="T", executive_summary="S",
                          sections=[ReportSection(heading="Body", body_markdown="x")],
                          all_sources=[_src(1, "a.example"), _src(2, "b.example")])

    class Thin:
        def __init__(self, on_trace):
            pass

        async def run(self, q):
            return None, [], thin, None

    monkeypatch.setattr(api, "_make_orchestrator", lambda on_trace: Thin(on_trace))
    r = client.post("/research", json={"question": "How do humanoid robots work?"},
                    headers={"X-Backend-Secret": "s3cret"})
    events = _events(r)
    kinds = [e["type"] for e in events]
    assert kinds[-1] == "error" and events[-1]["code"] == "NOT_ENOUGH_SOURCES"
    assert "Not enough sources found" in events[-1]["message"]
    assert not {"sources", "report_meta", "report_delta", "complete"} & set(kinds)


def _run_stub(monkeypatch, report, boom=False):
    import demo_api.app as api
    from research_system.db import memory as mem

    class Stub:
        session_id = "run-test-1"

        def __init__(self, on_trace):
            mem._memory_fallback[self.session_id] = {"plan": {"value": 1}}

        async def run(self, q):
            if boom:
                raise RuntimeError("model down")
            return None, [], report, None

    monkeypatch.setattr(api, "_make_orchestrator", lambda on_trace: Stub(on_trace))
    return mem


def test_worker_clears_run_memory_after_success(client, monkeypatch):
    ok = ResearchReport(title="T", executive_summary="S",
                        sections=[ReportSection(heading="B", body_markdown="x")],
                        all_sources=[_src(i, f"d{i}.example") for i in range(6)])
    mem = _run_stub(monkeypatch, ok)
    mem._memory_fallback.clear()
    r = client.post("/research", json={"question": "How do humanoid robots work?"},
                    headers={"X-Backend-Secret": "s3cret"})
    assert _events(r)[-1]["type"] == "complete"
    assert "run-test-1" not in mem._memory_fallback


def test_worker_clears_run_memory_after_failure(client, monkeypatch):
    mem = _run_stub(monkeypatch, None, boom=True)
    mem._memory_fallback.clear()
    r = client.post("/research", json={"question": "How do humanoid robots work?"},
                    headers={"X-Backend-Secret": "s3cret"})
    assert _events(r)[-1]["code"] == "UPSTREAM_ERROR"
    assert "run-test-1" not in mem._memory_fallback
