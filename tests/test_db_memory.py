"""Offline tests for research_system.db.memory. MongoClient is always mocked."""
import pytest

pytest.importorskip("pymongo")

from pymongo.errors import PyMongoError  # noqa: E402

import research_system.db.memory as m  # noqa: E402


class FakeColl:
    def __init__(self, fail=False):
        self.fail = fail
        self.docs = []

    def create_index(self, *a, **k):
        pass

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

        def close(self):
            pass

        def __getitem__(self, name):
            return {"chat_sessions": coll, "sessions": coll}

    return FakeClient


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    # Module globals must not leak a fake client or cooldown into other test files.
    monkeypatch.setattr(m, "_client", None)
    monkeypatch.setattr(m, "_index_ready", False)
    monkeypatch.setattr(m, "_down_until", 0.0)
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


# ---- MemoryStore: cooldown retry instead of a permanent shutoff -------------

class KVColl:
    """Tiny in-memory Mongo collection for (session_id, key) documents."""

    def __init__(self):
        self.docs = {}
        self.fail = False
        self.calls = 0

    def _check(self):
        self.calls += 1
        if self.fail:
            raise PyMongoError("down")

    def update_one(self, flt, upd, upsert=False):
        self._check()
        self.docs[(flt["session_id"], flt["key"])] = {"key": flt["key"], **upd["$set"]}

    def find_one(self, flt):
        self._check()
        return self.docs.get((flt["session_id"], flt["key"]))

    def find(self, flt, projection=None):
        self._check()
        return [d for (sid, _), d in self.docs.items() if sid == flt["session_id"]]

    def delete_many(self, flt):
        self._check()
        for k in [k for k in self.docs if k[0] == flt["session_id"]]:
            del self.docs[k]

    def delete_one(self, flt):
        self._check()


@pytest.fixture
def kv(monkeypatch):
    coll = KVColl()
    monkeypatch.setattr(m, "_coll", lambda: (_ for _ in ()).throw(
        m._Skipped("cooldown")) if m.mongo_is_down() else coll)
    monkeypatch.setattr(m, "_down_until", 0.0)
    monkeypatch.setenv("MONGO_RETRY_COOLDOWN_S", "30")
    return coll


def test_failure_pauses_mongo_then_it_is_retried(kv, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])
    store = m.MemoryStore("s")
    kv.fail = True
    store.write("a", 1)                       # Mongo fails -> fallback, cooldown starts
    assert m.mongo_is_down()
    kv.fail = False
    calls = kv.calls
    store.write("b", 2)                       # during cooldown Mongo is not touched
    assert kv.calls == calls and store.read("b") == 2
    clock[0] += 31                            # cooldown over: Mongo is used again
    store.write("c", 3)
    assert ("s", "c") in kv.docs and not m.mongo_is_down()


def test_data_written_during_outage_stays_visible_after_recovery(kv, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])
    store = m.MemoryStore("s2")
    kv.fail = True
    store.write("during", "x")
    kv.fail = False
    clock[0] += 31
    store.write("after", "y")
    assert store.read("during") == "x" and store.read("after") == "y"
    assert store.keys() == ["after", "during"]
    m.MemoryStore.delete_session("s2")
    assert store.keys() == [] and "s2" not in m._memory_fallback


# ---- unique (session_id, key) index -----------------------------------------

class IndexColl(KVColl):
    def __init__(self, index_error=None):
        super().__init__()
        self.indexes = []
        self.index_error = index_error

    def create_index(self, keys, **kw):
        self.calls += 1
        if self.index_error:
            raise self.index_error
        self.indexes.append((keys, kw))


def _use_real_coll(monkeypatch, coll):
    class C:
        def __init__(self, *a, **k):
            pass

        def __getitem__(self, name):
            return {"sessions": coll}

        def close(self):
            pass

    monkeypatch.setenv("MONGO_URL", "mongodb://mock")
    monkeypatch.setattr(m, "MongoClient", C)
    monkeypatch.setattr(m, "_client", None)
    monkeypatch.setattr(m, "_index_ready", False)
    monkeypatch.setattr(m, "_down_until", 0.0)


def test_unique_index_created_once(monkeypatch):
    coll = IndexColl()
    _use_real_coll(monkeypatch, coll)
    store = m.MemoryStore("i1")
    store.write("a", 1)
    store.write("b", 2)
    assert coll.indexes == [([("session_id", 1), ("key", 1)],
                             {"unique": True, "name": "session_key_unique"})]


def test_index_build_failure_on_old_duplicates_does_not_disable_mongo(monkeypatch):
    coll = IndexColl(index_error=m.OperationFailure("E11000 duplicate key"))
    _use_real_coll(monkeypatch, coll)
    m.MemoryStore("i2").write("a", 1)
    assert ("i2", "a") in coll.docs and not m.mongo_is_down()


def test_duplicate_key_race_on_upsert_is_retried_once(monkeypatch):
    coll = IndexColl()
    real = coll.update_one
    state = {"n": 0}

    def flaky(flt, upd, upsert=False):
        state["n"] += 1
        if state["n"] == 1:
            raise m.DuplicateKeyError("race")
        return real(flt, upd, upsert)

    coll.update_one = flaky
    _use_real_coll(monkeypatch, coll)
    m.MemoryStore("i3").write("a", 1)
    assert ("i3", "a") in coll.docs and state["n"] == 2 and not m.mongo_is_down()


def test_calls_skipped_during_cooldown_do_not_extend_it(kv, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])
    store = m.MemoryStore("s3")
    kv.fail = True
    store.write("a", 1)                      # failure at t=0 -> cooldown until t=30
    kv.fail = False
    for t in (5, 10, 15, 20, 25):            # steady traffic while Mongo is skipped
        clock[0] = t
        store.write(f"k{t}", t)
        store.read("a")
    clock[0] = 31                            # cooldown must have ended despite the traffic
    store.write("late", 1)
    assert ("s3", "late") in kv.docs


# ---- one MONGO_URL rule, shared client, closing -------------------------------

def test_without_mongo_url_nothing_connects_and_memory_still_works(monkeypatch):
    monkeypatch.delenv("MONGO_URL", raising=False)

    def boom(*a, **k):
        raise AssertionError("MongoClient must not be created without MONGO_URL")

    monkeypatch.setattr(m, "MongoClient", boom)
    store = m.MemoryStore("u1")
    store.write("a", 1)
    assert store.read("a") == 1 and store.keys() == ["a"]
    assert m.SessionManager()._use_mongodb is False   # same rule for both classes
    assert not m.mongo_is_down()                       # "not configured" is not an outage
    m.MemoryStore.delete_session("u1")


def test_empty_mongo_url_counts_as_unset(monkeypatch):
    monkeypatch.setenv("MONGO_URL", "  ")
    assert m.mongo_url() is None and m.SessionManager()._use_mongodb is False


def test_one_shared_client_is_closed_once(monkeypatch):
    made, closed = [], []

    class C:
        admin = FakeAdmin()

        def __init__(self, *a, **k):
            made.append(self)

        def __getitem__(self, name):
            return {"sessions": IndexColl(), "chat_sessions": IndexColl()}

        def close(self):
            closed.append(self)

    monkeypatch.setenv("MONGO_URL", "mongodb://mock")
    monkeypatch.setattr(m, "MongoClient", C)
    m.MemoryStore("c1").write("a", 1)
    m.SessionManager(); m.SessionManager(); m.delete_session("c1")
    assert len(made) == 1                      # MemoryStore and every SessionManager share it
    m.SessionManager().close()
    assert closed == made and m._client is None
    m.MemoryStore("c1").write("b", 2)          # reopens on demand
    assert len(made) == 2
