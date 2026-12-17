"""Удалять можно только параметр из списка меток ИИ-инструментов."""

import pytest

from aiw_ru import analyze, validate

BASE = "https://example.org/park"
TRACKING = "utm_source=chatgpt.com"


@pytest.mark.parametrize(
    "template",
    [
        "Карта {url}.",
        '[Карта]({url} "Дорожки парка")',
        '<a href="{url}" title="Дорожки парка">Карта</a>',
        "<img src='{url}' alt='План парка'>",
    ],
)
@pytest.mark.parametrize(
    ("before", "after"),
    [
        (f"?{TRACKING}&q=birch&path=a%2Fb#trees", "?q=birch&path=a%2Fb#trees"),
        (f"?q=birch&{TRACKING}&q=oak", "?q=birch&q=oak"),
        ("?q=birch&referrer=grok.com", "?q=birch"),
        (f"?{TRACKING}#trees", "#trees"),
    ],
)
def test_removing_tracking_preserves_the_remaining_query(template: str, before: str, after: str) -> None:
    source = template.format(url=BASE + before)
    revised = template.format(url=BASE + after)

    assert validate(source, revised).ok


def test_html_escaped_separator_after_first_parameter() -> None:
    source = f'<a href="{BASE}?{TRACKING}&amp;q=oak&amp;lang=ru#top">Парк</a>'
    assert validate(source, source.replace(f"{TRACKING}&amp;", "")).ok


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (f"?{TRACKING}&q=birch", "&q=birch"),
        (f"?{TRACKING}&q=birch", "?q=oak"),
        (f"?{TRACKING}&q=birch", ""),
        (f"?{TRACKING}&q=birch&q=oak", "?q=oak&q=birch"),
        (f"?{TRACKING}&q=a%2Fb", "?q=a/b"),
        (f"?{TRACKING}#trees", "#grass"),
        (f"#trees?{TRACKING}", "#trees"),
        (f"/trail&{TRACKING}", "/trail"),
        (f"/trail?{TRACKING}", "/road"),
        (f"?{TRACKING}.example", ".example"),
        (f"?{TRACKING}.example", ""),
        (f"?next=?{TRACKING}", "?next="),
    ],
)
def test_url_changes_cannot_hide_behind_a_tracking_parameter(before: str, after: str) -> None:
    result = validate(BASE + before, BASE + after)
    assert "URL" in {item.kind for item in result.violations}


@pytest.mark.parametrize(
    "suffix",
    [f"?{TRACKING}.example&q=oak", f"#trees?{TRACKING}", f"/trail&{TRACKING}", f"?next=?{TRACKING}"],
)
def test_tracking_source_requires_a_whole_query_parameter(suffix: str) -> None:
    source = f"Карта {BASE}{suffix}."
    assert all(item.type != "ai-url" for item in analyze(source).issues)
