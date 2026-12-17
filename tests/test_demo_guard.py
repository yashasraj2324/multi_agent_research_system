from demo.guard import (
    DemoLimits,
    UsageLedger,
    check_access_code,
    validate_query,
)


class Clock:
    def __init__(self, now: float = 1_700_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_daily_cap_blocks_after_budget_is_spent():
    ledger = UsageLedger(daily_cap=2, max_concurrent=5, clock=Clock())
    first, second = ledger.reserve(), ledger.reserve()
    assert first.ok and second.ok
    third = ledger.reserve()
    assert not third.ok and third.reason == "daily_cap"
    assert ledger.remaining_today() == 0


def test_budget_is_not_refunded_when_a_run_finishes():
    ledger = UsageLedger(daily_cap=1, clock=Clock())
    res = ledger.reserve()
    ledger.release(res.token)
    assert ledger.reserve().reason == "daily_cap"


def test_concurrency_cap_and_release():
    ledger = UsageLedger(daily_cap=10, max_concurrent=1, clock=Clock())
    first = ledger.reserve()
    assert ledger.reserve().reason == "busy"
    ledger.release(first.token)
    assert ledger.reserve().ok


def test_budget_resets_at_utc_midnight():
    clock = Clock()
    ledger = UsageLedger(daily_cap=1, clock=clock)
    res = ledger.reserve()
    ledger.release(res.token)
    assert ledger.remaining_today() == 0
    clock.now += 24 * 3600
    assert ledger.remaining_today() == 1


def test_stale_run_does_not_block_forever():
    clock = Clock()
    ledger = UsageLedger(daily_cap=10, max_concurrent=1, stale_after=60, clock=clock)
    assert ledger.reserve().ok  # never released, e.g. the worker died
    assert ledger.reserve().reason == "busy"
    clock.now += 61
    assert ledger.reserve().ok


def test_access_code():
    assert check_access_code("anything", "")
    assert check_access_code(" s3cret ", "s3cret")
    assert not check_access_code("wrong", "s3cret")
    assert not check_access_code("", "s3cret")


def test_validate_query():
    limits = DemoLimits(min_query_chars=12, max_query_chars=40)
    ok, cleaned = validate_query("  How do   RAG systems\n work?  ", limits)
    assert ok and cleaned == "How do RAG systems work?"
    assert not validate_query("too short", limits)[0]
    assert not validate_query("x" * 41, limits)[0]
    assert not validate_query("", limits)[0]


def test_limits_from_env(monkeypatch):
    monkeypatch.setenv("DEMO_DAILY_REPORTS", "7")
    monkeypatch.setenv("DEMO_REPORTS_PER_VISITOR", "2")
    monkeypatch.setenv("DEMO_ACCESS_CODE", " abc ")
    monkeypatch.setenv("DEMO_MAX_CONCURRENT", "not-a-number")
    limits = DemoLimits.from_env()
    assert limits.daily_reports == 7
    assert limits.reports_per_visitor == 2
    assert limits.access_code == "abc"
    assert limits.max_concurrent == 1
