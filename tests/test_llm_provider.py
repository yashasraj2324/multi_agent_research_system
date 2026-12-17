import asyncio

import httpx
import pytest

from research_system.core import llm, retry


def test_default_provider_is_azure(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert llm.provider_name() == "azure"


def test_unknown_provider_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bogus")
    with pytest.raises(RuntimeError, match="Unknown LLM_PROVIDER"):
        llm.provider_name()


def test_nvidia_requires_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    monkeypatch.delenv("NVIDIA_MODEL", raising=False)
    assert not llm.is_configured()
    with pytest.raises(RuntimeError, match="NVIDIA_MODEL"):
        llm.get_model()


def test_nvidia_requires_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_MODEL", "m")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        llm.get_model()


def test_nvidia_model_uses_nvidia_base_url(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    monkeypatch.setenv("NVIDIA_MODEL", "vendor/model")
    model = llm.get_model()
    assert model.model_name == "vendor/model"
    assert str(model.client.base_url).startswith(llm.NVIDIA_BASE_URL)
    assert model.client.max_retries == 0
    assert llm.provider_info() == ("nvidia", "vendor/model")


def test_retry_after_parsing_and_cap():
    assert retry.retry_after_seconds("3") == 3.0
    assert retry.retry_after_seconds("9999") == 60.0
    assert retry.retry_after_seconds("soon") is None
    assert retry.retry_after_seconds(None) is None


def test_backoff_grows_and_has_jitter():
    lo = retry.backoff_delay(2, rng=lambda: 0.0)
    hi = retry.backoff_delay(2, rng=lambda: 1.0)
    assert lo == 2.0 and hi == 4.0
    assert retry.backoff_delay(0, "7") == 7.0


class _Seq(httpx.AsyncBaseTransport):
    def __init__(self, codes):
        self.codes, self.calls = list(codes), 0

    async def handle_async_request(self, request):
        self.calls += 1
        return httpx.Response(self.codes.pop(0), headers={"retry-after": "0"}, request=request)


def _send(codes, retries):
    retry.STATS.reset()
    inner = _Seq(codes)
    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)

    async def go():
        t = retry.RetryOn429Transport(inner, retries=retries, sleep=fake_sleep)
        async with httpx.AsyncClient(transport=t) as c:
            return await c.post("http://x/y", json={})

    return asyncio.run(go()), inner, sleeps


def test_retries_429_then_succeeds():
    r, inner, sleeps = _send([429, 429, 200], retries=5)
    assert r.status_code == 200 and inner.calls == 3 and len(sleeps) == 2
    assert retry.STATS.rate_limited == 2 and retry.STATS.final_failures == 0


def test_gives_up_after_max_retries():
    r, inner, _ = _send([429] * 3, retries=2)
    assert r.status_code == 429 and inner.calls == 3
    assert retry.STATS.final_failures == 1


def test_other_errors_not_retried():
    r, inner, sleeps = _send([500], retries=5)
    assert r.status_code == 500 and inner.calls == 1 and not sleeps
