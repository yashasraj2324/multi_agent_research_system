from demo import record_run


def _rec(events):
    return {"sha256": record_run.events_digest(events),
            "events": [{"delayMs": 0, "event": e} for e in events]}


def test_digest_detects_one_event_edit():
    events = [{"type": "log", "n": 1}, {"type": "complete"}]
    rec = _rec(events)
    assert record_run.verify_recording(rec)
    rec["events"][0]["event"]["n"] = 2
    assert not record_run.verify_recording(rec)


def test_refuses_fake_mode(monkeypatch):
    monkeypatch.setenv("DEMO_FAKE", "1")
    assert record_run.main(["q"]) == 2
