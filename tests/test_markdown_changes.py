"""Markdown в детекторе, проверка сохранности и CLI-отчёт о правках."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aiw_ru.changes import describe_changes
from aiw_ru.detect import analyze
from aiw_ru.text import ignored_ranges, model_text
from aiw_ru.validate import validate


@pytest.mark.parametrize(
    ("source", "kind"),
    [
        ("- ```text\n  pass\n  ```\n", "код"),
        ("Пример.\n\n    pass\n", "код"),
        ("Вызов ``pass`mode``.", "инлайн-код"),
        ("датчик | статус\n--- | ---\nлевый | pass\n", "таблица"),
        ("цитата „слово pass“ в протоколе", "цитата"),
        ("цитата «слово\npass» в протоколе", "цитата"),
        ("цитата «" + "ветер стих " * 37 + "pass» в протоколе", "цитата"),
    ],
)
def test_changes_in_protected_content(source: str, kind: str) -> None:
    revised = source.replace("pass", "идти")
    result = validate(source, revised)
    assert any(v.kind == kind for v in result.violations)
    changes = describe_changes(source, revised)
    assert changes.status == "ok"
    [item] = changes.items
    assert item.protected
    assert source[item.before.start : item.before.end] == "pass"
    assert revised[item.after.start : item.after.end] == "идти"


def test_scan_skips_tables_without_outer_pipes() -> None:
    table = "Тема | Статус\n--- | ---\nТезис | Следует отметить, что это имеет ключевое значение.\n"
    assert not analyze(table).issues


def test_scan_skips_chat_markup_shown_as_code_inside_table_or_quote() -> None:
    source = "Тема | Пример\n--- | ---\nСсылка | `[web:1]`\n\n> Для справки: `[web:1]`.\n"
    assert not analyze(source).issues


def test_list_fence_masks_model_input_and_ignore_marker() -> None:
    source = "- ```md\n  <!-- aiw-ru:ignore-start -->\n  пример\n  ```\n\nТекст.\n"
    assert ignored_ranges(source) == []
    assert "пример" not in model_text(source)
    assert "Текст." in model_text(source)


def test_diff_ignores_prose_rewrap_but_preserves_markdown_hard_break() -> None:
    assert not describe_changes("Ночью было\nхолодно.", "Ночью было холодно.").items
    assert describe_changes("Ночью было  \nхолодно.", "Ночью было холодно.").items
    assert not describe_changes("1. Запишите показания\n   в журнал.", "1. Запишите показания в журнал.").items
    assert describe_changes("1. Запишите показания  \n   в журнал.", "1. Запишите показания в журнал.").items


@pytest.mark.parametrize(("before", "after"), [("guide.md#start", "other.md#start"), ("#intro", "#end")])
def test_validate_protects_relative_link_targets(before: str, after: str) -> None:
    original = f"См. [раздел]({before})."
    revised = f"См. [раздел]({after})."
    assert any(v.kind == "адрес ссылки" for v in validate(original, revised).violations)
    assert describe_changes(original, revised).items[0].protected


def test_validate_accepts_line_ending_conversion() -> None:
    source = "---\ntitle: Карта\n---\n\n- ```text\n  pass\n  ```\n\n«Линия\nсвязи».\n"
    revised = source.replace("\n", "\r\n")
    assert validate(source, revised).ok
    assert not describe_changes(source, revised).items


def test_dates_with_existing_months_and_days() -> None:
    before = "Старт 12 мая, а сверка 18 июня."
    result = validate(before, "Старт 12 июня, а сверка 18 мая.")
    assert result.ok
    assert any(w.kind == "дата" and "12 июня" in w.detail for w in result.warnings)
    reordered = validate(before, "Сверка 18 июня, а старт 12 мая.")
    assert all(w.kind != "дата" for w in reordered.warnings)


def test_scope_is_a_warning() -> None:
    result = validate("Это первый экземпляр.", "Это первый экземпляр в мире.")
    assert result.ok
    assert any(w.kind == "утверждение" and "в мире" in w.detail for w in result.warnings)


@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
def test_validate_changes_cli(tmp_path: Path, encoding: str) -> None:
    before, after = tmp_path / "before.md", tmp_path / "after.md"
    before.write_text("- ```text\n  pass\n  ```\n", encoding="utf-8")
    after.write_text("- ```text\n  stop\n  ```\n", encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "-m", "aiw_ru", "validate", str(before), str(after), "--changes", "--json"],
        capture_output=True,
        check=False,
        env={**os.environ, "PYTHONIOENCODING": encoding, "AIW_RU_CONFIG": ""},
    )
    assert run.returncode == 1, run.stderr
    assert not run.stderr
    [item] = json.loads(run.stdout)["changes"]["items"]
    assert item["protected"] is True
    assert item["before"]["line"] == 2
    assert item["before"]["column"] == 3
