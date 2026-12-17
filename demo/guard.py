"""Usage limits for the public demo.

One full report costs roughly 300K tokens, so a public link needs hard limits:

* per visitor: how many live reports and follow-up questions one browser
  session may use (resets on refresh, so it is a courtesy, not a defence);
* per process: a daily report budget and a concurrency cap that no visitor can
  get around by refreshing. This is the real guard.

The process-wide counters live in memory, so they reset when the host restarts
the app. Set a spend limit or token quota on the model deployment as the final
backstop.
"""
from __future__ import annotations

import hmac
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class DemoLimits:
    reports_per_visitor: int = 1
    followups_per_visitor: int = 3
    daily_reports: int = 15
    max_concurrent: int = 1
    min_query_chars: int = 12
    max_query_chars: int = 280
    access_code: str = ""

    @classmethod
    def from_env(cls) -> "DemoLimits":
        return cls(
            reports_per_visitor=_env_int("DEMO_REPORTS_PER_VISITOR", 1),
            followups_per_visitor=_env_int("DEMO_FOLLOWUPS_PER_VISITOR", 3),
            daily_reports=_env_int("DEMO_DAILY_REPORTS", 15),
            max_concurrent=max(1, _env_int("DEMO_MAX_CONCURRENT", 1)),
            access_code=os.environ.get("DEMO_ACCESS_CODE", "").strip(),
        )


@dataclass(frozen=True)
class Reservation:
    ok: bool
    reason: str = ""  # "", "daily_cap" or "busy"
    token: int = 0


class UsageLedger:
    """Thread-safe daily budget and concurrency gate shared by all visitors."""

    def __init__(
        self,
        daily_cap: int,
        max_concurrent: int = 1,
        stale_after: float = 20 * 60,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.daily_cap = daily_cap
        self.max_concurrent = max_concurrent
        self.stale_after = stale_after
        self._clock = clock
        self._lock = threading.Lock()
        self._day = self._today()
        self._used = 0
        self._active: dict[int, float] = {}
        self._next_token = 1

    def _today(self) -> str:
        return datetime.fromtimestamp(self._clock(), timezone.utc).strftime("%Y-%m-%d")

    def _roll(self) -> None:
        today = self._today()
        if today != self._day:
            self._day = today
            self._used = 0
        # A run that never reported back must not block the demo forever.
        now = self._clock()
        for token, started in list(self._active.items()):
            if now - started > self.stale_after:
                del self._active[token]

    def reserve(self) -> Reservation:
        """Claim one report. Spent budget is not refunded: tokens were used."""
        with self._lock:
            self._roll()
            if self._used >= self.daily_cap:
                return Reservation(False, "daily_cap")
            if len(self._active) >= self.max_concurrent:
                return Reservation(False, "busy")
            token = self._next_token
            self._next_token += 1
            self._used += 1
            self._active[token] = self._clock()
            return Reservation(True, "", token)

    def release(self, token: int) -> None:
        with self._lock:
            self._active.pop(token, None)

    def remaining_today(self) -> int:
        with self._lock:
            self._roll()
            return max(0, self.daily_cap - self._used)

    def active_runs(self) -> int:
        with self._lock:
            self._roll()
            return len(self._active)


def check_access_code(supplied: str, expected: str) -> bool:
    """True when no code is required, or the supplied one matches."""
    if not expected:
        return True
    return hmac.compare_digest(supplied.strip().encode(), expected.encode())


def validate_query(raw: str, limits: DemoLimits) -> tuple[bool, str]:
    """Return (ok, cleaned_query_or_message)."""
    query = re.sub(r"\s+", " ", raw or "").strip()
    if len(query) < limits.min_query_chars:
        return False, f"Write a question of at least {limits.min_query_chars} characters."
    if len(query) > limits.max_query_chars:
        return False, f"Keep the question under {limits.max_query_chars} characters."
    return True, query


MIN_SOURCES = 6
MIN_DOMAINS = 4


def source_shortfall(sources, min_sources: int = MIN_SOURCES, min_domains: int = MIN_DOMAINS):
    """Return None if the report has enough sources, else (count, distinct_domains)."""
    from urllib.parse import urlsplit

    urls = {str(getattr(s, "url", "") or "") for s in sources}
    urls.discard("")
    domains = set()
    for u in urls:
        host = urlsplit(u).netloc.lower()
        domains.add(host[4:] if host.startswith("www.") else host)
    domains.discard("")
    if len(urls) < min_sources or len(domains) < min_domains:
        return len(urls), len(domains)
    return None
