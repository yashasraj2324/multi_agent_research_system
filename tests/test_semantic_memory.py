"""Semantic memory is optional: no sentence_transformers means no tool, no index, a visible warning."""
import asyncio

import research_system.db.vector as vec
from research_system.agents import search as search_mod


class RecordingAgent:
    def __init__(self):
        self.tools = []

    def tool(self, fn):
        self.tools.append(fn.__name__)
        return fn


def test_tool_not_registered_without_dependency(monkeypatch):
    monkeypatch.setattr(vec, "semantic_available", lambda: False)
    agent = RecordingAgent()
    search_mod.register_shared_agent_tools(agent)
    assert "semantic_search_memory" not in agent.tools
    assert "scratchpad_read" in agent.tools  # the other shared tools still register


def test_tool_registered_with_dependency(monkeypatch):
    monkeypatch.setattr(vec, "semantic_available", lambda: True)
    agent = RecordingAgent()
    search_mod.register_shared_agent_tools(agent)
    assert "semantic_search_memory" in agent.tools


def test_run_emits_visible_warning_and_skips_indexing(orch_env, monkeypatch):
    monkeypatch.setattr(vec, "semantic_available", lambda: False)
    monkeypatch.setattr(vec, "get_vector_store", lambda: (_ for _ in ()).throw(AssertionError("must not build")))
    traces = []
    o = orch_env.orch.ResearchOrchestrator(traces.append, deep=False)
    asyncio.run(o.run("q"))
    warns = [t for t in traces if getattr(t, "level", None) == "warn" or (isinstance(t, dict) and t.get("level") == "warn")]
    assert any("Semantic memory disabled" in (getattr(t, "message", None) or t.get("message", "")) for t in warns)


def test_vector_store_is_built_once(monkeypatch):
    built = []

    class Fake:
        def __init__(self):
            built.append(1)

    monkeypatch.setattr(vec, "VectorStore", Fake)
    monkeypatch.setattr(vec, "_store", None)
    a, b = vec.get_vector_store(), vec.get_vector_store()
    assert a is b and len(built) == 1
    monkeypatch.setattr(vec, "_store", None)  # do not leak the fake into other tests
