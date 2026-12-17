"""Скиллы aiw-ru для агента, у которого есть только команда `aiw-ru`, без плагина.

В пакет скиллы кладёт сборка (`skills/` из корня репозитория становится
`aiw_ru/data/skills/`), а в рабочей копии репозитория они читаются прямо из `skills/`.
В тексте SKILL.md вызовы детектора из репозитория (`uv run --project ../.. aiw-ru`)
заменяются на `aiw-ru`, а ссылки на соседние файлы на команды, которые их выводят.
Абзацы между `<!-- repo-only:start -->` и `<!-- repo-only:end -->` (как позвать детектор
из репозитория, если `aiw-ru` не в PATH) в этом виде не нужны и вырезаются.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from aiw_ru.markdown import CODE_KINDS, markdown_regions

PACKAGED = Path(__file__).resolve().parent / "data" / "skills"
SOURCE = Path(__file__).resolve().parents[2] / "skills"
MAIN = "avoid-ai-writing-russian"
REPOSITORY = "https://github.com/ormeilu/avoid-ai-writing-russian"

# Абзац только для работы из репозитория вместе с пустой строкой после него.
_REPO_ONLY = re.compile(r"<!-- repo-only:start -->\n.*?<!-- repo-only:end -->\n+", re.DOTALL)
# Вызов детектора из папки скилла в репозитории, с extra ml или без.
_REPO_COMMAND = re.compile(r"uv run --project \.\./\.\.(?: --extra ml)? aiw-ru")
# В старых справках ссылкой на родительский скилл служит путь в обратных кавычках.
_FILE_LINK = re.compile(r"(?<![!\\])\[([^\[\]\n]+)\]\(([^()\s]+)\)|`\.\./SKILL\.md`")
_REFERENCE = re.compile(r"references/([\w.-]+\.md)")
_FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
# Заголовок раздела каталога: темы файла (##) и подразделы (###), как уровни словаря.
_HEADING = re.compile(r"^#{2,3} (.+?)\s*$", re.MULTILINE)
# Фразы о расположении файлов в репозитории: без репозитория они ни к чему.
_REPO_NOTES = (
    (" Пути к командам детектора считай от корня репозитория (`../../` от этого файла).", ""),
    (" (проект детектора лежит в корне репозитория, `../..` от этого файла)", ""),
    (" (путь `../..` в них считается от папки скилла, то есть от корня репозитория)", ""),
    ("`../../examples/<имя>.json`", "`examples/<имя>.json` из репозитория " + REPOSITORY),
)


class SkillError(Exception):
    """Нет такого скилла или файла в нём."""


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    description: str
    # Файлы скилла кроме SKILL.md, пути от папки скилла через «/».
    files: tuple[str, ...]


def root() -> Path:
    """Папка со скиллами: копия в пакете, иначе `skills/` рабочей копии репозитория."""
    for path in (PACKAGED, SOURCE):
        if path.is_dir():
            return path
    raise SkillError("скиллы не найдены: пакет собран без них")


def _description(skill_md: str) -> str:
    """Поле description из шапки SKILL.md, в том числе многострочное (`>-`)."""
    frontmatter = _FRONTMATTER.match(skill_md)
    lines = frontmatter[1].split("\n") if frontmatter else []
    for i, line in enumerate(lines):
        if not line.startswith("description:"):
            continue
        value = line.removeprefix("description:").strip()
        if value not in (">-", ">", "|", "|-"):
            return value.strip("\"'")
        block = []
        for continuation in lines[i + 1 :]:
            if continuation and not continuation.startswith(" "):
                break
            block.append(continuation.strip())
        return " ".join(part for part in block if part)
    return ""


def first_sentence(text: str) -> str:
    """Первое предложение описания: для списка скиллов в терминале."""
    match = re.match(r"(.+?[.!?])\s+(?=[A-ZА-ЯЁ«])", text)
    return match[1] if match else text


def _files(folder: Path) -> tuple[str, ...]:
    """Файлы скилла без SKILL.md и скрытых. Скрытость проверяется внутри папки скилла:
    сам пакет может лежать под скрытой папкой, например в кэше uv (~/.cache/uv)."""
    found = (path.relative_to(folder) for path in folder.rglob("*") if path.is_file())
    return tuple(
        sorted(
            relative.as_posix()
            for relative in found
            if relative.name != "SKILL.md" and not any(part.startswith(".") for part in relative.parts)
        )
    )


def all_skills() -> list[Skill]:
    """Скиллы по порядку: основной первым."""
    base = root()
    found = [
        Skill(folder.name, _description((folder / "SKILL.md").read_text(encoding="utf-8")), _files(folder))
        for folder in sorted(base.iterdir())
        if (folder / "SKILL.md").is_file()
    ]
    return sorted(found, key=lambda skill: skill.name != MAIN)


@cache
def catalog() -> dict[str, str]:
    """Раздел каталога основного скилла → файл, где он описан (`references/…`).

    По этой карте `scan` называет, какой файл каталога открыть для найденной приметы.
    Если скиллов нет, карта пустая.
    """
    try:
        folder = root() / MAIN / "references"
    except SkillError:
        return {}
    found: dict[str, str] = {}
    for path in sorted(folder.glob("*.md")):
        for heading in _HEADING.finditer(path.read_text(encoding="utf-8")):
            found.setdefault(heading[1], f"references/{path.name}")
    return found


def _command(skill: str, file: str) -> str:
    return f"`aiw-ru skill {skill}`" if file == "SKILL.md" else f"`aiw-ru skill {skill} {file}`"


def _link_commands(skills: dict[str, Skill], name: str, file: str | None) -> dict[str, str]:
    """Пути относительно открытого файла, только к справкам из пакета и точкам входа."""
    links: dict[str, str] = {}
    if file is not None and not _REFERENCE.fullmatch(file):
        return links

    for owner, skill in skills.items():
        if not re.fullmatch(r"[\w-]+", owner) or (file is not None and owner != name):
            continue
        prefix = "" if owner == name else f"../{owner}/"
        links["../SKILL.md" if file else prefix + "SKILL.md"] = _command(owner, "SKILL.md")
        for path in skill.files:
            if reference := _REFERENCE.fullmatch(path):
                links[reference[1] if file else prefix + path] = _command(owner, path)
    return links


def rewrite(text: str, name: str, file: str | None = None, *, skills: dict[str, Skill] | None = None) -> str:
    """Замени пути в тексте скилла на команды. Без file ссылки считаются от SKILL.md."""
    text = _REPO_ONLY.sub("", text)
    text = _REPO_COMMAND.sub("aiw-ru", text)
    for old, new in _REPO_NOTES:
        text = text.replace(old, new)

    if skills is None:
        skills = {skill.name: skill for skill in all_skills()}
    commands = _link_commands(skills, name, file)
    protected = [r for r in markdown_regions(text) if r.kind in CODE_KINDS or r.kind == "yaml"]

    def link(match: re.Match[str]) -> str:
        if match[1] is None:
            # Только отдельное `../SKILL.md`, а не часть примера внутри кода.
            parent = commands.get("../SKILL.md")
            if parent and any(r.kind == "инлайн-код" and (r.start, r.end) == match.span() for r in protected):
                return f"SKILL.md ({parent})"
            return match[0]
        command = commands.get(match[2].removeprefix("./"))
        if not command or any(r.start <= match.start() < r.end for r in protected):
            return match[0]
        # Подпись-путь («../x/SKILL.md») заменяется командой целиком.
        return command if "/" in match[1] or match[1].endswith(".md") else f"{match[1]} ({command})"

    return _FILE_LINK.sub(link, text)


def for_cli(text: str, name: str, *, skills: dict[str, Skill] | None = None) -> str:
    """SKILL.md для агента без репозитория, с пояснением сверху."""
    text = rewrite(text, name, skills=skills)
    note = (
        "> Скилл выведен командой `aiw-ru skill`. Детектор вызывается как `aiw-ru …`; флаг `--extra ml` "
        "нужен только при запуске из репозитория, здесь его пропускай. Остальные файлы скилла выводит "
        f"`aiw-ru skill {name} <файл>`.\n\n"
    )
    frontmatter = _FRONTMATTER.match(text)
    return (
        text[: frontmatter.end()] + "\n" + note + text[frontmatter.end() :].lstrip("\n") if frontmatter else note + text
    )


def read(name: str, file: str | None = None) -> str:
    """SKILL.md или другой файл скилла в виде для `aiw-ru`."""
    skills = {skill.name: skill for skill in all_skills()}
    if name not in skills:
        raise SkillError(f"нет скилла {name}; есть: {', '.join(skills)}")
    folder = root() / name
    if file is None:
        return for_cli((folder / "SKILL.md").read_text(encoding="utf-8"), name, skills=skills)
    if file not in skills[name].files:
        listed = ", ".join(skills[name].files) or "других файлов нет"
        raise SkillError(f"в скилле {name} нет файла {file}; есть: {listed}")
    return rewrite((folder / file).read_text(encoding="utf-8"), name, file, skills=skills)
