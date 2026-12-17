"""Сравнение правки с исходником с сохранением позиций."""

from __future__ import annotations

import re
from bisect import bisect_left
from difflib import SequenceMatcher
from typing import Literal

from aiw_ru.markdown import inline_regions, markdown_regions, mask_regions, prose_line_breaks, quote_regions
from aiw_ru.text import blank, line_col, service_ranges
from aiw_ru.types import Record
from aiw_ru.validate import CITATION_RE, LINK_TARGET_RE, PANDOC_RE, URL_RE

TOKEN = re.compile(r"\w+|[^\w\s]|\s+")
SOFT_BREAK = re.compile(r" ?\n[ \t]*")
# SequenceMatcher работает квадратично в худшем случае. На больших документах
# проверка сохранности всё равно выполняется, но точечный список правок не строится.
MAX_TOKENS = 16_000
MAX_CHARS = 240_000


class ChangePart(Record):
    start: int
    end: int
    line: int
    column: int
    text: str


class Change(Record):
    before: ChangePart
    after: ChangePart
    protected: bool


class Changes(Record):
    status: Literal["ok", "too-large"]
    items: list[Change]


class _Document:
    def __init__(self, source: str) -> None:
        self.source = source
        blocks = markdown_regions(source)
        ranges = [(r.start, r.end) for r in blocks]
        prose = blank(source, ranges)
        markup = inline_regions(prose)
        ranges.extend((r.start, r.end) for r in markup)
        ranges.extend((r.start, r.end) for r in quote_regions(mask_regions(prose, markup)))
        for pattern in (CITATION_RE, LINK_TARGET_RE, PANDOC_RE, URL_RE):
            ranges.extend(match.span() for match in pattern.finditer(prose))
        ranges.extend(service_ranges(source))
        self.ranges = sorted(ranges)
        self.starts = [start for start, _ in self.ranges]
        self.ends: list[int] = []
        for _, end in self.ranges:
            self.ends.append(max(self.ends[-1], end) if self.ends else end)
        self.lines = [0, *(m.end() for m in re.finditer("\n", source))]
        self.prose_breaks = prose_line_breaks(source)
        self.tokens = list(TOKEN.finditer(source))
        self.keys = [self._key(match) for match in self.tokens]

    def touches(self, start: int, end: int) -> bool:
        index = bisect_left(self.starts, end) - 1
        return index >= 0 and self.ends[index] > start

    def _key(self, match: re.Match[str]) -> str:
        value = match.group().replace("\r\n", "\n")
        if SOFT_BREAK.fullmatch(value) and not self.touches(*match.span()):
            newline = self.source.find("\n", match.start(), match.end())
            if newline in self.prose_breaks and (match.start() == 0 or self.source[match.start() - 1] != "\\"):
                return " "
        return value

    def part(self, start: int, end: int) -> ChangePart:
        position = self.tokens[start].start() if start < len(self.tokens) else len(self.source)
        stop = self.tokens[end - 1].end() if end > start else position
        line, column = line_col(self.lines, position)
        return ChangePart(start=position, end=stop, line=line, column=column, text=self.source[position:stop])


def describe_changes(before: str, after: str) -> Changes:
    if max(len(before), len(after)) > MAX_CHARS:
        return Changes(status="too-large", items=[])
    original, revised = _Document(before), _Document(after)
    if max(len(original.tokens), len(revised.tokens)) > MAX_TOKENS:
        return Changes(status="too-large", items=[])
    result: list[Change] = []
    for action, old_start, old_end, new_start, new_end in SequenceMatcher(
        None, original.keys, revised.keys
    ).get_opcodes():
        if action == "equal":
            continue
        old, new = original.part(old_start, old_end), revised.part(new_start, new_end)
        protected = original.touches(old.start, old.end) or revised.touches(new.start, new.end)
        result.append(Change(before=old, after=new, protected=protected))
    return Changes(status="ok", items=result)
