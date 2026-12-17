"""Проверка формул и покрытие соседней прозы при validate --marked (#59, #62)."""

import json
from pathlib import Path

import pytest

from aiw_ru.changes import describe_changes
from aiw_ru.cli import main
from aiw_ru.markdown import formula_spans
from aiw_ru.text import prepare
from aiw_ru.validate import validate

EXPRESSION = r"\displaystyle S = a_{1} b_{1} + a_{2} b_{2} + a_{3} b_{3} + a_{4} b_{4}"
FORMULA = f"${EXPRESSION}$"
PANDOC_BLOCK = f"``` math\n{EXPRESSION}\n```"
PROSE = (
    "Утром мастер измерил длину и ширину каждой доски, вычислил общую площадь заготовок и записал результат в журнал."
)
WITH_FORMULA = PROSE.replace("заготовок", f"заготовок по формуле {FORMULA}")
UNEDITED = "красный абзац без правки"


def test_formula_spans_use_original_offsets_and_skip_code() -> None:
    inline = "$`S = a b`$"
    block = "``` math\r\nS = a b\r\n```"
    display = "$$\r\nS = a b\r\n$$"
    source = (
        f"Пример `$x$` и формула {inline}.\r\n\r\n"
        f"```python\r\nprint('$y$')\r\n```\r\n\r\n{block}\r\n\r\n{display}\r\n\r\nПлощадь $S$."
    )

    assert [source[start:end] for start, end in formula_spans(source)] == [inline, block, display, "$S$"]


def test_pandoc_math_ends_before_next_line() -> None:
    source = f"{PANDOC_BLOCK}\n{PROSE}\n"
    assert formula_spans(source) == [(0, len(PANDOC_BLOCK))]


@pytest.mark.parametrize(
    "formula",
    [FORMULA, f"$$\n{EXPRESSION}\n$$", f"$`{EXPRESSION}`$", PANDOC_BLOCK, rf"\({EXPRESSION}\)"],
    ids=["inline", "display", "pandoc-inline", "pandoc-block", "parentheses"],
)
def test_marked_formula_is_protected_without_warning(formula: str) -> None:
    result = validate(formula, formula, marked=[EXPRESSION])

    assert result.ok
    assert result.marked_paragraphs
    assert [(item.line, item.status) for item in result.marked_paragraphs] == [(1, "protected")]
    [item] = result.marked_paragraphs
    assert item.covered_words == item.total_words > 0
    assert all(warning.kind != UNEDITED for warning in result.warnings)


def test_pandoc_math_block_is_still_checked_as_code() -> None:
    changed = PANDOC_BLOCK.replace("b_{4}", "b_{5}")
    result = validate(PANDOC_BLOCK, changed)

    assert not result.ok
    assert {violation.kind for violation in result.violations} == {"код"}


def test_marked_formula_index_change_fails_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    before, after, marked = tmp_path / "formula.md", tmp_path / "changed.md", tmp_path / "marked.txt"
    before.write_text(FORMULA, encoding="utf-8")
    after.write_text(FORMULA.replace("b_{4}", "b_{5}"), encoding="utf-8")
    marked.write_text(FORMULA, encoding="utf-8")

    code = main(["validate", str(before), str(after), "--marked", str(marked), "--json"])
    report = json.loads(capsys.readouterr().out)

    assert code == 1
    assert any(item["kind"] == "формула" for item in report["violations"])
    assert all(item["kind"] != UNEDITED for item in report["warnings"])
    assert [item["status"] for item in report["markedParagraphs"]] == ["protected"]


@pytest.mark.parametrize(("formula", "prose_line"), [(FORMULA, 3), (PANDOC_BLOCK, 5)], ids=["inline", "pandoc-block"])
def test_one_mark_covers_formula_and_next_paragraph(formula: str, prose_line: int) -> None:
    source = f"{formula}\n\n{PROSE}"
    result = validate(source, source, marked=[source])

    assert result.marked_paragraphs
    assert [(item.line, item.status) for item in result.marked_paragraphs] == [
        (1, "protected"),
        (prose_line, "unchanged"),
    ]
    [warning] = [warning for warning in result.warnings if warning.kind == UNEDITED]
    assert f"строка {prose_line}" in warning.detail


def test_inline_formula_does_not_exempt_marked_prose() -> None:
    result = validate(WITH_FORMULA, WITH_FORMULA, marked=[WITH_FORMULA])

    assert result.marked_paragraphs
    assert sorted(item.status for item in result.marked_paragraphs) == ["protected", "unchanged"]
    assert sum(warning.kind == UNEDITED for warning in result.warnings) == 1


def test_mark_on_inline_formula_alone_does_not_mark_prose() -> None:
    result = validate(WITH_FORMULA, WITH_FORMULA, marked=[FORMULA])

    assert result.marked_paragraphs
    assert [item.status for item in result.marked_paragraphs] == ["protected"]
    assert all(warning.kind != UNEDITED for warning in result.warnings)


def test_parenthesized_formula_change_fails_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = r"Сумма \(a+b\)."
    before, after = tmp_path / "source.md", tmp_path / "changed.md"
    before.write_text(source, encoding="utf-8")
    after.write_text(source.replace("+", "-"), encoding="utf-8")

    code = main(["validate", str(before), str(after), "--changes", "--json"])
    report = json.loads(capsys.readouterr().out)

    assert code == 1
    assert {item["kind"] for item in report["violations"]} == {"формула"}
    [change] = report["changes"]["items"]
    assert change["protected"]
    assert change["before"]["text"] == "+"
    assert change["after"]["text"] == "-"


def test_parenthesized_formula_keeps_offsets_and_mask_across_lines() -> None:
    formula = "\\(a +\r\nb\\)"
    source = f"Сумма {formula} и $c$."
    assert [source[left:right] for left, right in formula_spans(source)] == [formula, "$c$"]
    assert "a" not in prepare(source).prose
    assert validate(source, source).ok
    revised = source.replace("b", "c")
    assert "формула" in {item.kind for item in validate(source, revised).violations}
    [change] = describe_changes(source, revised).items
    assert change.protected and change.before.line == 2


@pytest.mark.parametrize(
    ("source", "kind"),
    [
        (r"Код `\(a+b\)`.", "инлайн-код"),
        ("```tex\n\\(a+b\\)\n```", "код"),
        (r"[Схема](map\(a+b\).svg)", "адрес ссылки"),
        (r"https://example.org/map\(a+b\).svg", "URL"),
    ],
)
def test_escaped_parentheses_in_code_and_links_are_not_math(source: str, kind: str) -> None:
    assert not formula_spans(source)
    assert {item.kind for item in validate(source, source.replace("+", "-")).violations} == {kind}


def test_escaped_citations_are_not_display_math() -> None:
    source = r"Запись \[3, с. 15\] и расчёт \(a+b\)."
    assert [source[left:right] for left, right in formula_spans(source)] == [r"\(a+b\)"]
    assert validate(source, source.replace(r"\[3, с. 15\]", "[3, с. 15]")).ok


@pytest.mark.parametrize(
    ("block", "kind"),
    [
        ("~~~\n" + "подпись " * 18 + "\n~~~", "код"),
        (
            "код | количество\n---|---\n" + "синий | три подарка\n" * 6 + "белый | $x$ и `y`",
            "таблица",
        ),
        ("> " + "рассказ " * 16, "цитата-блок"),
    ],
)
def test_marked_block_does_not_count_as_unedited_prose(block: str, kind: str) -> None:
    text = f"{block}\n\n{PROSE}"
    result = validate(text, text, marked=[text])
    assert result.ok
    assert result.marked_paragraphs
    block_row, paragraph = result.marked_paragraphs
    assert (block_row.status, block_row.protected_kind, block_row.warn) == ("protected", kind, False)
    assert paragraph.status == "unchanged" and paragraph.warn
    assert [w.kind for w in result.warnings] == [UNEDITED]
    changed = text.replace(block, block.replace(" ", " правка ", 1))
    assert kind in {item.kind for item in validate(text, changed, marked=[text]).violations}
