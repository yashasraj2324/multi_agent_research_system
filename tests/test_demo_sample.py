from demo.sample import load_sample, parse_report_markdown

MARKDOWN = """# A Title

_Original query: What is
 the question?_

## Executive summary

The summary.

## Executive summary

The summary, repeated.

## First section

Body with a claim [1] and another [2, 3].

### Inner heading

More text.

## Quality notes

- Note one
- Note two

## Sources

[1] [Alpha](https://a.example/x)
[2] [Beta](https://b.example/y)
[3] [Gamma (with parens)](https://c.example/z)
"""


def test_parse_keeps_one_summary_and_real_sections():
    query, report = parse_report_markdown(MARKDOWN)
    assert report.title == "A Title"
    assert query == "What is the question?"
    assert report.executive_summary == "The summary."
    assert [s.heading for s in report.sections] == ["First section"]
    assert report.quality_notes == ["Note one", "Note two"]
    assert [s.id for s in report.all_sources] == ["1", "2", "3"]
    assert report.all_sources[2].title == "Gamma (with parens)"


def test_repo_sample_report_loads():
    query, report = load_sample()
    assert report.title and query
    assert len(report.sections) >= 3
    assert len(report.all_sources) >= 10
    headings = [s.heading.lower() for s in report.sections]
    assert "executive summary" not in headings and "sources" not in headings
