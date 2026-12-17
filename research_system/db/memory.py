"""Per-run memory store — MongoDB-backed key/value scoped by session_id.

Motivation (from Anthropic's multi-agent research article):
> "The LeadResearcher begins by thinking through the approach and saving
>  its plan to Memory to persist the context, since if the context window
>  exceeds 200,000 tokens it will be truncated…"

Kept intentionally tiny: 3 methods (write / read / keys). No expiry, no
namespaces beyond `session_id`. The orchestrator pre-populates memory
with the plan + original query; subagents can pull them back via a
`memory_read` tool when useful.
"""

from __future__ import annotations

import atexit
import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

from pymongo.errors import DuplicateKeyError, OperationFailure, PyMongoError, ServerSelectionTimeoutError
from pymongo import MongoClient
from pydantic import BaseModel, Field


log = logging.getLogger("research_system.memory")

_client: MongoClient | None = None
_index_ready = False
_down_until = 0.0  # monotonic time before which Mongo is skipped after a failure
_memory_fallback: dict[str, dict[str, dict[str, Any]]] = {}
_session_fallback: dict[str, "ResearchSession"] = {}
_fallback_lock = threading.Lock()


def _cooldown_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("MONGO_RETRY_COOLDOWN_S", "30")))
    except ValueError:
        return 30.0


def _mark_down() -> None:
    """Skip Mongo for a while after a failure, then try it again (no permanent shutoff)."""
    global _down_until
    _down_until = time.monotonic() + _cooldown_seconds()


class _Skipped(ServerSelectionTimeoutError):
    """Mongo was not contacted (cooldown). Must not extend the cooldown."""


def _note_failure(exc: BaseException) -> None:
    if not isinstance(exc, _Skipped):
        _mark_down()


def mongo_is_down() -> bool:
    return time.monotonic() < _down_until


def mongo_url() -> str | None:
    """The one rule for using Mongo: only when MONGO_URL is set (and non-empty)."""
    value = (os.environ.get("MONGO_URL") or "").strip()
    return value or None


def _get_client() -> MongoClient:
    """One shared MongoClient for the process (it pools connections itself)."""
    global _client
    url = mongo_url()
    if url is None:
        raise _Skipped("MONGO_URL is not set; using in-process memory")
    if mongo_is_down():
        raise _Skipped("MongoDB unavailable; retrying after cooldown")
    if _client is None:
        _client = MongoClient(url, serverSelectionTimeoutMS=1000)
    return _client


def close_mongo() -> None:
    """Close the shared client; the next use opens a fresh one."""
    global _client, _index_ready
    client, _client = _client, None
    _index_ready = False
    if client is not None:
        try:
            client.close()
        except PyMongoError:
            pass


atexit.register(close_mongo)


def _db():
    return _get_client()[os.environ.get("DB_NAME", "research_agents")]


def _coll():
    coll = _db()["sessions"]
    _ensure_index(coll)
    return coll


def _ensure_index(coll) -> None:
    """One unique (session_id, key) index: fast lookups and no duplicate upserts."""
    global _index_ready
    if _index_ready:
        return
    try:
        coll.create_index([("session_id", 1), ("key", 1)], unique=True, name="session_key_unique")
    except OperationFailure as exc:  # e.g. old duplicates block the build; still usable
        log.warning("could not create unique index on sessions: %s", exc)
    _index_ready = True  # connection errors propagate and are retried after the cooldown


def _fallback_session(session_id: str) -> dict[str, dict[str, Any]]:
    with _fallback_lock:
        return _memory_fallback.setdefault(session_id, {})


def _fallback_peek(session_id: str) -> dict[str, dict[str, Any]]:
    """Read-only view: never creates an entry, so reads cannot grow the fallback."""
    with _fallback_lock:
        return dict(_memory_fallback.get(session_id, {}))


class MemoryStore:
    """Per-session key/value memory. Mongo upserts, with an in-process fallback.

    While Mongo is unreachable, writes go to the fallback. Reads and key listings
    consult both, so data written during an outage stays visible after Mongo returns.
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id

    def write(self, key: str, value: Any) -> None:
        now = datetime.now(timezone.utc).isoformat()
        flt = {"session_id": self.session_id, "key": key}
        upd = {"$set": {"value": value, "updated_at": now}}
        try:
            try:
                _coll().update_one(flt, upd, upsert=True)
            except DuplicateKeyError:  # two writers upserted the same key at once
                _coll().update_one(flt, upd, upsert=True)
        except (PyMongoError, ServerSelectionTimeoutError) as exc:
            _note_failure(exc)
            _fallback_session(self.session_id)[key] = {"value": value, "updated_at": now}

    def read(self, key: str) -> Any:
        doc = None
        try:
            doc = _coll().find_one({"session_id": self.session_id, "key": key})
        except (PyMongoError, ServerSelectionTimeoutError) as exc:
            _note_failure(exc)
        if doc is None:
            doc = _fallback_peek(self.session_id).get(key)
        return doc["value"] if doc else None

    def keys(self) -> list[str]:
        found: set[str] = set(_fallback_peek(self.session_id))
        try:
            found.update(
                d["key"] for d in _coll().find(
                    {"session_id": self.session_id}, projection={"key": 1}
                ) if "key" in d
            )
        except (PyMongoError, ServerSelectionTimeoutError) as exc:
            _note_failure(exc)
        return sorted(found)

    @staticmethod
    def delete_session(session_id: str) -> None:
        """Delete all key/value memory entries for a session."""
        try:
            _coll().delete_many({"session_id": session_id})
        except (PyMongoError, ServerSelectionTimeoutError) as exc:
            _note_failure(exc)
        finally:
            with _fallback_lock:
                _memory_fallback.pop(session_id, None)


class ResearchSession(BaseModel):
    """
    Stores messages and metadata for a research session.
    """
    session_id: str
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def append_message(self, role: str, content: str) -> None:
        """
        Add a new message to the session.

        Args:
            role: Message sender role (e.g., "user", "assistant", "system")
            content: Message content
        """
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat()
        })
        self.updated_at = datetime.now(timezone.utc).isoformat()


class SessionManager:
    """
    Manages research sessions with MongoDB fallback to in-memory storage.

    Uses MongoDB when MONGO_URL environment variable is set, otherwise
    falls back to an in-memory dictionary store (thread-safe).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()  # always present: the in-memory fallback needs it
        self._use_mongodb = mongo_url() is not None
        if self._use_mongodb:
            try:
                client = _get_client()
                client.admin.command("ping")
                self._collection = _db()["chat_sessions"]
            except (PyMongoError, ServerSelectionTimeoutError) as exc:
                _note_failure(exc)
                self._use_mongodb = False

    def close(self) -> None:
        """Close the shared Mongo connection (it is reopened on next use)."""
        close_mongo()

    def _get_collection(self):
        """Get MongoDB collection, ensuring it's initialized."""
        return self._collection

    def get_or_create_session(self, session_id: str) -> ResearchSession:
        """
        Get existing session or create a new one.

        Args:
            session_id: Unique identifier for the session

        Returns:
            ResearchSession instance
        """
        if self._use_mongodb:
            # Attempt to retrieve existing session from MongoDB
            doc = self._collection.find_one({"session_id": session_id})
            if doc:
                return ResearchSession(**doc)
            # If not found, create a new session
            session = ResearchSession(session_id=session_id)
            self._collection.insert_one(session.model_dump())
            return session
        else:
            # In-memory fallback
            with self._lock:
                if session_id not in _session_fallback:
                    _session_fallback[session_id] = ResearchSession(
                        session_id=session_id
                    )
                return _session_fallback[session_id]

    def save_session(self, session: ResearchSession) -> None:
        """
        Persist session to storage.

        Args:
            session: ResearchSession to save
        """
        if self._use_mongodb:
            self._collection.update_one(
                {"session_id": session.session_id},
                {"$set": session.model_dump()},
                upsert=True
            )
        else:
            with self._lock:
                _session_fallback[session.session_id] = session

    def append_message(
        self, session_id: str, role: str, content: str
    ) -> None:
        """
        Append a message to an existing session.

        Args:
            session_id: Session identifier
            role: Message role (e.g., "user", "assistant")
            content: Message content
        """
        session = self.get_or_create_session(session_id)
        session.append_message(role, content)
        self.save_session(session)

    def list_sessions(self, limit: int = 30) -> list[ResearchSession]:
        """List recent sessions, ordered by updated_at descending."""
        if self._use_mongodb:
            docs = self._collection.find().sort("updated_at", -1).limit(limit)
            return [ResearchSession(**doc) for doc in docs]
        else:
            with self._lock:
                sessions = list(_session_fallback.values())
                sessions.sort(key=lambda s: s.updated_at, reverse=True)
                return sessions[:limit]

    def delete_session(self, session_id: str) -> None:
        """Delete a chat session and its associated MemoryStore entries."""
        if self._use_mongodb:
            try:
                self._collection.delete_one({"session_id": session_id})
            except (PyMongoError, ServerSelectionTimeoutError):
                with self._lock:
                    _session_fallback.pop(session_id, None)
        else:
            with self._lock:
                _session_fallback.pop(session_id, None)
        MemoryStore.delete_session(session_id)


def delete_session(session_id: str) -> None:
    """Delete a full conversation session from chat history and research memory."""
    SessionManager().delete_session(session_id)
