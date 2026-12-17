import re

from demo.export_sample import build, render


def test_build_uses_the_saved_report():
    sample = build()
    assert len(sample["sources"]) == 31
    assert sample["bodyMarkdown"].startswith("## ")
    assert "## Executive summary" not in sample["bodyMarkdown"]
    assert "## Sources" not in sample["bodyMarkdown"]
    # The UI links [1] but not [1, 2].
    assert not re.search(r"\[\d+\s*,\s*\d+\]", sample["bodyMarkdown"])


def test_render_has_no_invented_timings_or_log():
    ts = render(build())
    assert "totalDurationMs: null" in ts
    assert "activityLog: []" in ts
