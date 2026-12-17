"""Offline tests for research_system.db.memory. MongoClient is always mocked."""
import pytest

pytest.importorskip("pymongo")

from pymongo.errors import PyMongoError  # noqa: E402

import research_system.db.memory as m  # noqa: E402


class FakeColl:
    def __init__(self, fail=False):
        self.fail = fail
        self.docs = []

    def delete_one(self, *a, **k):
        if self.fail:
            raise PyMongoError("boom")

    def delete_many(self, *a, **k):
        if self.fail:
            raise PyMongoError("boom")


class FakeAdmin:
    def command(self, *a, **k):
        return {"ok": 1}


def make_client(coll):
    class FakeClient:
        admin = FakeAdmin()

        def __init__(self, *a, **k):
            pass

        def __getitem__(self, name):
            return {"chat_sessions": coll, "sessions": coll}

    return FakeClient


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    m._memory_fallback.clear()
    m._session_fallback.clear()
    yield
    m._memory_fallback.clear()
    m._session_fallback.clear()


def test_delete_session_survives_mongo_error_after_connecting(monkeypatch):
    monkeypatch.setenv("MONGO_URL", "mongodb://mock")
    monkeypatch.setattr(m, "MongoClient", make_client(FakeColl(fail=True)))
    sm = m.SessionManager()
    assert sm._use_mongodb is True
    m._session_fallback["s1"] = m.ResearchSession(session_id="s1")
    sm.delete_session("s1")  # used to raise AttributeError: no attribute '_lock'
    assert "s1" not in m._session_fallback


def test_session_manager_has_lock_in_every_mode(monkeypatch):
    monkeypatch.delenv("MONGO_URL", raising=False)
    assert hasattr(m.SessionManager(), "_lock")
