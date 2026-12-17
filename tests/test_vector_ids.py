import subprocess
import sys

import research_system.db.vector as vec


class FakeCollection:
    def __init__(self):
        self.rows = {}

    def upsert(self, documents, metadatas, ids):
        assert len(set(ids)) == len(ids), "duplicate IDs inside one batch"
        for i, d, md in zip(ids, documents, metadatas):
            self.rows[i] = (d, md)


def make_store():
    store = vec.VectorStore.__new__(vec.VectorStore)  # skip client/embedder setup
    store.collection = FakeCollection()
    return store


def test_chunk_id_is_content_based_and_session_scoped():
    assert vec.chunk_id("s", "hello") == vec.chunk_id("s", "hello")
    assert vec.chunk_id("s", "hello") != vec.chunk_id("s", "world")
    assert vec.chunk_id("s", "hello") != vec.chunk_id("t", "hello")


def test_chunk_id_is_stable_across_processes():
    code = "from research_system.db.vector import chunk_id; print(chunk_id('s','hello'))"
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={"PYTHONHASHSEED": str(seed), "PATH": ""}, cwd=".").stdout.strip()
            for seed in (1, 2, 3)}
    assert len(outs) == 1 and outs != {""}


def test_reindexing_same_chunks_does_not_duplicate():
    store = make_store()
    store.add_chunks("s", ["a", "b", "a"], {"kind": "x", "tags": ["p", "q"]})
    store.add_chunks("s", ["a", "b"], {"kind": "x"})
    assert len(store.collection.rows) == 2
    assert store.collection.rows[vec.chunk_id("s", "a")][1]["session_id"] == "s"
    assert store.collection.rows[vec.chunk_id("s", "a")][1]["kind"] == "x"
