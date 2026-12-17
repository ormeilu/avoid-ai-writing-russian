"""Ссылки из скиллов и справок в выводе aiw-ru skill."""

from pathlib import Path

import pytest

from aiw_ru import skills
from aiw_ru.cli import main


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("domate.md", "pdf-map.md"),
        ("journal.md", "pdf-map.md"),
        ("pdf-map.md", "journal.md"),
        ("pdf-map.md", "domate.md"),
    ],
)
def test_cli_reference_links(source: str, target: str, capsys: pytest.CaptureFixture[str]) -> None:
    """По команде из одной справки можно открыть другую без рабочей копии."""
    assert main(["skill", "antiplagiat", f"references/{source}"]) == 0
    output = capsys.readouterr().out
    command = f"aiw-ru skill antiplagiat references/{target}"
    assert f"`{command}`" in output
    assert f"]({target})" not in output
    assert main(command.split()[1:]) == 0
    assert capsys.readouterr().out.startswith("# ")


def test_rewrite_links_relative_to_open_file() -> None:
    """У одинаковых ссылок в корне скилла и в его справках разные цели."""
    text = "[Начало](../SKILL.md) и [словарь](vocabulary.md)"
    assert skills.rewrite(text, skills.MAIN) == text
    assert skills.rewrite(text, skills.MAIN, file="references/profiles.md") == (
        "Начало (`aiw-ru skill avoid-ai-writing-russian`) и "
        "словарь (`aiw-ru skill avoid-ai-writing-russian references/vocabulary.md`)"
    )


@pytest.fixture
def package(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Два скилла с одноимёнными справками в папке установленного пакета."""
    monkeypatch.setattr(skills, "PACKAGED", tmp_path)
    for name in ("one", "two"):
        folder = tmp_path / name
        (folder / "references").mkdir(parents=True)
        (folder / "SKILL.md").write_text("# Правила", encoding="utf-8")
        (folder / "references/topic.md").write_text("# Справка", encoding="utf-8")
    return tmp_path / "one"


def test_reference_resolves_its_own_siblings_and_parent(package: Path) -> None:
    source = package / "references/start.md"
    source.write_text(
        "[topic.md](topic.md) и [`тема`](./topic.md).\n[Договор](../SKILL.md) и `../SKILL.md`.",
        encoding="utf-8",
    )
    assert skills.read("one", "references/start.md") == (
        "`aiw-ru skill one references/topic.md` и `тема` (`aiw-ru skill one references/topic.md`).\n"
        "Договор (`aiw-ru skill one`) и SKILL.md (`aiw-ru skill one`)."
    )


def test_entry_point_keeps_cross_skill_links_and_ignores_unknown_files(package: Path) -> None:
    other = "[1](topic.md) [2](../SKILL.md) [3](references/missing.md) [4](../other/SKILL.md)"
    sample = "`[Тема](references/topic.md)`\n\n```md\n[two](../two/SKILL.md)\n```"
    (package / "SKILL.md").write_text(
        f"[Тема](references/topic.md) [Другое](../two/references/topic.md) [two](../two/SKILL.md)\n{other}\n{sample}",
        encoding="utf-8",
    )
    output = skills.read("one")
    assert "Тема (`aiw-ru skill one references/topic.md`)" in output
    assert "Другое (`aiw-ru skill two references/topic.md`)" in output
    assert "two (`aiw-ru skill two`)" in output
    assert other in output
    assert sample in output


@pytest.mark.parametrize(
    "example",
    [
        "[Нет](missing.md) [Сайт](https://example.org/topic.md) [Вне](../topic.md) [Файл](/topic.md)",
        "[Вне](../../SKILL.md) [Тема](other/topic.md) [Тема](../two/references/topic.md)",
        "![Картинка](topic.md) \\[Экранировано](topic.md)",
        "`[Тема](topic.md)` и ``[Договор](../SKILL.md) `../SKILL.md` здесь``",
        "```md\n[Тема](topic.md) [Договор](../SKILL.md) `../SKILL.md`\n```",
        "~~~\n[Тема](topic.md)\n~~~",
        "    [Тема](topic.md)",
    ],
)
def test_reference_preserves_examples_and_other_paths(package: Path, example: str) -> None:
    (package / "references/start.md").write_text(example + "\n\n[Тема](topic.md)", encoding="utf-8")
    assert skills.read("one", "references/start.md") == example + "\n\nТема (`aiw-ru skill one references/topic.md`)"
