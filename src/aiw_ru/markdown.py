"""Границы защищённых областей в исходном Markdown."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from markdown_it import MarkdownIt
from markdown_it.token import Token

Kind = Literal["yaml", "код", "инлайн-код", "таблица", "цитата-блок", "цитата"]
CODE_KINDS = frozenset({"код", "инлайн-код"})
PARSER = MarkdownIt("commonmark").enable("table")
FRONTMATTER_RE = re.compile(r"\A\ufeff?---\r?\n[\s\S]*?^---(?:\r?\n|\Z)", re.MULTILINE)
LEGACY_ROWS = re.compile(r"^[ \t]*\|[^\r\n]*", re.MULTILINE)
BACKTICKS = re.compile(r"`+")
MARKDOWN_BLOCK = re.compile(r"`|~|\||>|(?:\A|\n)(?: {4}| {0,3}\t)")
QUOTE = re.compile(r'["«»„“”]|\r?\n[ \t]*\r?\n')
OPEN_TO_CLOSE = {"«": "»", "„": "“", "“": "”", '"': '"'}


@dataclass(frozen=True, slots=True)
class Region:
    kind: Kind
    start: int
    end: int


def _escaped(text: str, offset: int) -> bool:
    start = offset
    while start and text[start - 1] == "\\":
        start -= 1
    return (offset - start) % 2 == 1


def _inline_code(text: str, start: int, end: int) -> list[Region]:
    # Ближайшая справа серия той же длины закрывает код в пределах блока.
    following: dict[int, int] = {}
    matches = list(BACKTICKS.finditer(text, start, end))
    right: dict[int, int] = {}
    for match in reversed(matches):
        length = match.end() - match.start()
        if length in right:
            following[match.start()] = right[length] + length
        right[length] = match.start()
    regions: list[Region] = []
    cursor = start
    for match in matches:
        stop = following.get(match.start())
        if stop is not None and match.start() >= cursor and not _escaped(text, match.start()):
            regions.append(Region("инлайн-код", match.start(), stop))
            cursor = stop
    return regions


def quote_regions(text: str) -> list[Region]:
    """Парные кавычки на протяжении абзаца, включая вложенные."""
    regions: list[Region] = []
    pending: list[tuple[str, int]] = []
    for match in QUOTE.finditer(text):
        mark = match.group()
        if len(mark) > 1:
            pending.clear()
        elif not _escaped(text, match.start()):
            if pending and mark == pending[-1][0]:
                _, start = pending.pop()
                if match.start() > start + 1:
                    regions.append(Region("цитата", start, match.end()))
            elif mark in OPEN_TO_CLOSE:
                pending.append((OPEN_TO_CLOSE[mark], match.start()))
    # Вложенная цитата уже входит в текст внешней.
    result: list[Region] = []
    for region in sorted(regions, key=lambda item: item.start):
        if not result or region.start >= result[-1].end:
            result.append(region)
    return result


def prose_line_breaks(text: str) -> set[int]:
    """Позиции LF внутри одного абзаца Markdown, в том числе в продолжении пункта списка."""
    header = FRONTMATTER_RE.match(text)
    start = header.end() if header else 0
    body = text[start:]
    tokens: list[Token] = []
    PARSER.block.parse(body.replace("\r\n", "\n"), PARSER, {}, tokens)
    newlines = [start + match.start() for match in re.finditer("\n", body)]
    return {
        newlines[index]
        for token in tokens
        if token.type == "inline" and token.map
        for index in range(token.map[0], min(token.map[1] - 1, len(newlines)))
    }


def markdown_regions(text: str) -> list[Region]:
    """Блоки, подтверждённые разбором Markdown, плюс старый формат строк с начальным |."""
    regions: list[Region] = []
    header = FRONTMATTER_RE.match(text)
    start = header.end() if header else 0
    if header:
        regions.append(Region("yaml", 0, start))
    body = text[start:]
    if not MARKDOWN_BLOCK.search(body):
        return regions
    tokens: list[Token] = []
    # Разбираем блоки. Позиции инлайн-кода ищем в исходнике, до обработки пробелов и экранирования.
    PARSER.block.parse(body.replace("\r\n", "\n"), PARSER, {}, tokens)
    lines = [start, *(start + match.end() for match in re.finditer("\n", body)), len(text)]
    kinds: dict[str, Kind] = {
        "fence": "код",
        "code_block": "код",
        "table_open": "таблица",
        "blockquote_open": "цитата-блок",
    }
    for token in tokens:
        kind = kinds.get(token.type)
        if token.map and kind:
            first, last = token.map
            left = lines[first]
            right = lines[last]
            if kind == "код":
                # Пустые строки после блока с отступом входят в map, хотя к коду не относятся.
                right = left + len(text[left:right].rstrip("\r\n"))
            regions.append(Region(kind, left, right))

    # Строки с | в выдержке из таблицы раньше тоже считались защищёнными.
    blocks = sorted(regions, key=lambda item: item.start)
    block_index = 0
    block_end = 0
    for row in LEGACY_ROWS.finditer(text, start):
        while block_index < len(blocks) and blocks[block_index].start <= row.start():
            block_end = max(block_end, blocks[block_index].end)
            block_index += 1
        if row.start() >= block_end:
            regions.append(Region("таблица", row.start(), row.end()))
    inline: list[Region] = []
    for region in regions:
        if region.kind == "таблица":
            # У токенов ячеек нет позиций. В исходнике граница строки ограничивает инлайн-код.
            for row in re.finditer(r"[^\r\n]+", text[region.start : region.end]):
                inline.extend(_inline_code(text, region.start + row.start(), region.start + row.end()))
    blocks = sorted((region for region in regions if region.kind != "цитата-блок"), key=lambda item: item.start)
    block_index = 0
    for token in tokens:
        if token.type != "inline" or token.map is None:
            continue
        left, right = (lines[index] for index in token.map)
        while block_index < len(blocks) and blocks[block_index].end <= left:
            block_index += 1
        cursor = left
        while block_index < len(blocks) and blocks[block_index].start < right:
            block = blocks[block_index]
            if cursor < block.start:
                inline.extend(_inline_code(text, cursor, block.start))
            cursor = max(cursor, block.end)
            if block.end > right:
                break
            block_index += 1
        if cursor < right:
            inline.extend(_inline_code(text, cursor, right))
    regions.extend(inline)
    return sorted(regions, key=lambda item: item.start)
