"""Retry only HTTP 429 from the model provider, with backoff and jitter.

Implemented as an httpx transport so it covers every model request. The OpenAI
SDK's own retries are switched off (max_retries=0) so nothing is retried twice.
"""
from __future__ import annotations

import asyncio
import os
import random
from dataclasses import dataclass

import httpx

MAX_RETRY_AFTER_S = 60.0
BASE_DELAY_S = 1.0


@dataclass
class RetryStats:
    requests: int = 0
    rate_limited: int = 0      # 429 responses seen (including ones later retried)
    final_failures: int = 0    # 429s that exhausted all retries

    def reset(self) -> None:
        self.requests = self.rate_limited = self.final_failures = 0


STATS = RetryStats()


def max_retries() -> int:
    try:
        return max(0, int(os.environ.get("LLM_MAX_RETRIES", "5")))
    except ValueError:
        return 5


def retry_after_seconds(value: str | None) -> float | None:
    """Parse a numeric Retry-After header, capped at 60 s. HTTP-date form is ignored."""
    if not value:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return min(max(seconds, 0.0), MAX_RETRY_AFTER_S)


def backoff_delay(attempt: int, retry_after: str | None = None, rng=random.random) -> float:
    """Delay before retry number `attempt` (0-based)."""
    hinted = retry_after_seconds(retry_after)
    if hinted is not None:
        return hinted
    base = min(BASE_DELAY_S * (2 ** attempt), MAX_RETRY_AFTER_S)
    return base * (0.5 + rng() / 2)  # jitter in [0.5x, 1.0x]


class RetryOn429Transport(httpx.AsyncBaseTransport):
    def __init__(self, inner: httpx.AsyncBaseTransport | None = None,
                 retries: int | None = None, sleep=asyncio.sleep) -> None:
        self._inner = inner or httpx.AsyncHTTPTransport()
        self._retries = max_retries() if retries is None else retries
        self._sleep = sleep

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        attempt = 0
        while True:
            STATS.requests += 1
            response = await self._inner.handle_async_request(request)
            if response.status_code != 429:
                return response
            STATS.rate_limited += 1
            if attempt >= self._retries:
                STATS.final_failures += 1
                return response
            retry_after = response.headers.get("retry-after")
            await response.aclose()
            await self._sleep(backoff_delay(attempt, retry_after))
            attempt += 1

    async def aclose(self) -> None:
        await self._inner.aclose()


def make_http_client(timeout: float | None = None) -> httpx.AsyncClient:
    """Per-request timeout in seconds; LLM_TIMEOUT_S overrides the 120 s default."""
    if timeout is None:
        try:
            timeout = float(os.environ.get("LLM_TIMEOUT_S", "120"))
        except ValueError:
            timeout = 120.0
    return httpx.AsyncClient(transport=RetryOn429Transport(), timeout=timeout)
