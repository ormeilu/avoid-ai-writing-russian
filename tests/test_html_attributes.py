"""Кавычки в разметке и в соседней прозе."""

import pytest

from aiw_ru import analyze, validate
from aiw_ru.changes import describe_changes


@pytest.mark.parametrize(
    "source",
    [
        '<img src="atlas.png" alt="План сада" />',
        'Вход <a href="/park" title="План сада">здесь</a>.',
        '<IMG\n  data-size="ширина > высоты"\n  ALT = "План сада">',
        """<span title='Указатель "Парк"' data-hint="План сада">Парк</span>""",
    ],
)
def test_html_attribute_quotes_are_part_of_the_syntax(source: str) -> None:
    broken = source.replace('"План сада"', "«План сада»")

    assert not any(issue.type == "straight-quotes" for issue in analyze(source, "academic").issues)
    assert validate(source, source).ok
    violations = validate(source, broken).violations
    assert {item.kind for item in violations} == {"атрибут HTML"}
    assert all("План сада" in item.detail for item in violations)
    changes = describe_changes(source, broken).items
    assert changes and all(item.protected for item in changes)


@pytest.mark.parametrize(
    "source",
    [
        '[карта](https://example.org/map "План сада")',
        '![карта](atlas.png "План сада")',
        '[карта](<https://example.org/map_(old)> "План сада")',
        '[карта](atlas(park).md\n "План сада")',
        '[карта]: https://example.org/map "План сада"\n\n[карта]',
        '[карта]: garden.png\n  "План сада"\n\n![пруд][карта]',
    ],
)
def test_markdown_link_title_keeps_its_delimiters(source: str) -> None:
    broken = source.replace('"План сада"', "«План сада»")

    assert not any(issue.type == "straight-quotes" for issue in analyze(source, "academic").issues)
    assert validate(source, source).ok
    assert {item.kind for item in validate(source, broken).violations} == {"заголовок ссылки"}
    changes = describe_changes(source, broken).items
    assert changes and all(item.protected for item in changes)


@pytest.mark.parametrize(
    "source",
    [
        'На схеме <img alt="План сада" src="map.png"> стоит "Беседка".',
        '<a title="План сада" href="#park">"Беседка"</a>',
        '["Беседка"](park.md "План сада")',
        '"Беседка" рядом с ![вход](park.png "План сада").',
    ],
)
def test_prose_quotes_remain_editable(source: str) -> None:
    [issue] = [item for item in analyze(source, "academic").issues if item.type == "straight-quotes"]
    assert issue.text == '"Беседка"'
    assert issue.index == source.index('"Беседка"')
    assert validate(source, source.replace('"Беседка"', "«Беседка»")).ok


def test_quote_around_a_tag_is_reported_as_written() -> None:
    label = 'Вход <span title="Схема парка">у реки</span>'
    source = f'Надпись "{label}" видна издали.'
    [issue] = [item for item in analyze(source).issues if item.type == "straight-quotes"]
    assert issue.text == f'"{label}"'
    assert validate(source, source.replace(issue.text, f"«{label}»")).ok


@pytest.mark.parametrize(
    "source",
    [
        '<a href="https://example.org/park?utm_source=chatgpt.com" title="План сада">Вход</a>',
        '[Вход](https://example.org/park?utm_source=chatgpt.com "План сада")',
    ],
)
def test_tracking_parameter_removal_does_not_change_quotes(source: str) -> None:
    assert any(issue.type == "ai-url" for issue in analyze(source).issues)
    assert validate(source, source.replace("?utm_source=chatgpt.com", "")).ok
    assert not validate(source, source.replace("/park", "/road")).ok


def test_examples_inside_code_are_only_code() -> None:
    source = 'Пример `<img alt="План сада">` и `[схема](map "План сада")`.'
    result = validate(source, source.replace('"План сада"', "«План сада»"))
    assert {item.kind for item in result.violations} == {"инлайн-код"}


def test_ordinary_quotes_after_a_link_definition_still_count() -> None:
    source = '[карта]: garden.png\n\n"План сада" висит у входа.'
    [issue] = [item for item in analyze(source).issues if item.type == "straight-quotes"]
    assert issue.line == 3
    assert validate(source, source.replace('"План сада"', "«План сада»")).ok
