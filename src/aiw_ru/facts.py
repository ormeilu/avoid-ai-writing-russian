"""Сверка реестра с исходником и нового текста с подтверждёнными фактами."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterator
from typing import Annotated, Literal, Self

import regex
from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from aiw_ru.text import LIST_ITEM_RE, TABLE_RE, Sentence, blank, blocks, prepare, sentences
from aiw_ru.types import FactFinding, FactsResult
from aiw_ru.validate import check_fact_wording

Nonempty = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
Status = Literal["pending", "confirmed", "corrected", "removed"]
Kind = Literal[
    "данные",
    "метод",
    "результат",
    "определение",
    "утверждение",
    "толкование",
    "ограничение",
    "вывод",
    "рекомендация",
    "контекст",
]
Origin = Literal["данные автора", "расчёт", "литература", "толкование"]
CAPTION = regex.compile(r"^\s*(?:рис(?:унок|\.)|табл(?:ица|\.))\s+\d+\s*[.\-–—:]", regex.IGNORECASE)
NUMBER = regex.compile(r"(?<![\d])(?:[+\-−](?=\d))?\d+(?:[ \u00a0\u202f]\d{3}(?!\d))*(?:[.,]\d+)*")
CITATION = regex.compile(r"\\?\[\d+(?:[,;–-]\s*\d+)*(?:,\s*с\.\s*\d+(?:[–-]\d+)?)?\\?\]")
SQUARE_INTERVAL = regex.compile(
    r"(?<=\b(?:интервал\p{L}*|диапазон\p{L}*|ДИ)\b[^\n.!?;\[\]]{0,32})\[\d+,[ \t]*\d+\]",
    regex.IGNORECASE,
)


class RegistryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Fact(RegistryEntry):
    id: Nonempty
    section: Nonempty
    evidence: Nonempty
    also: list[Nonempty] = []
    fact: Nonempty
    kind: Kind
    origin: Origin
    flags: list[Nonempty] = []
    note: Nonempty | None = None
    status: Status = "pending"
    previous: Nonempty | None = None
    author_note: Nonempty | None = None

    @model_validator(mode="after")
    def check_correction(self) -> Self:
        if self.status == "corrected" and (self.previous is None or self.author_note is None):
            raise ValueError("для corrected нужны previous и author_note")
        return self

    @property
    def source_fact(self) -> str:
        return self.previous if self.status == "corrected" and self.previous is not None else self.fact


class Discarded(RegistryEntry):
    evidence: Nonempty
    reason: Nonempty


class Registry(RegistryEntry):
    facts: list[Fact]
    discarded: list[Discarded] = []

    @model_validator(mode="after")
    def check_ids(self) -> Self:
        counts = Counter(fact.id for fact in self.facts)
        if duplicate := next((key for key, count in counts.items() if count > 1), None):
            raise ValueError(f"id повторяется: {duplicate}")
        return self


def _keep_intervals(text: str) -> str:
    # Только в копии для разбора: скобки и разделитель меняются без сдвига позиций.
    return SQUARE_INTERVAL.sub(lambda match: f"({match[0][1:-1].replace(',', ';')})", text)


def _numbers(text: str) -> set[str]:
    text = CITATION.sub("", _keep_intervals(text))
    return {
        match.group().replace(",", ".").replace("−", "-").translate(str.maketrans("", "", " \u00a0\u202f+"))
        for match in NUMBER.finditer(text)
    }


def _body(source: str) -> Iterator[Sentence]:
    prepared = prepare(_keep_intervals(source))
    for block in blocks(prepared):
        if block.kind not in ("prose", "list"):
            continue
        offset = block.start
        for line in block.text.split("\n"):
            if not CAPTION.match(line):
                marker = LIST_ITEM_RE.match(line)
                start = marker.end() if marker else 0
                for sentence in sentences(line[start:], offset + start):
                    sentence.start = prepared.to_source[sentence.start]
                    sentence.end = prepared.to_source[sentence.end - 1] + 1
                    yield sentence
            offset += len(line) + 1


def _spans(source: str, quotes: Counter[str], body: list[Sentence]) -> tuple[list[tuple[int, int]], set[str]]:
    spans: list[tuple[int, int]] = []
    missing: set[str] = set()
    starts = [sentence.start for sentence in body]
    ends = [sentence.end for sentence in body]
    for quote, claimed_count in quotes.items():
        offset = 0
        count = 0
        while count < claimed_count and (start := source.find(quote, offset)) >= 0:
            end = start + len(quote)
            first = bisect_right(ends, start)
            last = bisect_left(starts, end) - 1
            if first <= last and start <= starts[first] and end >= ends[last]:
                spans.append((start, end))
                count += 1
                offset = end
            else:
                offset = start + 1
        if count < claimed_count:
            missing.add(quote)
    return sorted(spans), missing


def check(source: str, registry: Registry, draft: str | None = None) -> FactsResult:
    violations: list[FactFinding] = []
    warnings: list[FactFinding] = []
    quotes: Counter[str] = Counter(item.evidence for item in registry.discarded)
    for fact in registry.facts:
        for quote, count in Counter([fact.evidence, *fact.also]).items():
            quotes[quote] = max(quotes[quote], count)
    body = list(_body(source))
    spans, missing = _spans(source, quotes, body)
    for quote in sorted(missing):
        violations.append(FactFinding(kind="evidence", detail=f"нет полной выдержки или её повтора: {quote}"))
    span_starts: list[int] = []
    span_ends: list[int] = []
    for start, end in spans:
        span_starts.append(start)
        span_ends.append(max(end, span_ends[-1] if span_ends else 0))
    source_numbers: dict[str, int] = {}
    source_lines = [match.start() for match in regex.finditer("\n", source)]
    for sentence in body:
        line = bisect_right(source_lines, sentence.start) + 1
        span_index = bisect_right(span_starts, sentence.start) - 1
        if span_index < 0 or span_ends[span_index] < sentence.end:
            violations.append(FactFinding(kind="coverage", line=line, detail=f"нет в реестре: {sentence.text}"))
        for number in _numbers(sentence.text):
            source_numbers.setdefault(number, line)
    if not body:
        violations.append(FactFinding(kind="empty-source", detail="в исходнике нет прозы для сверки"))

    registered: set[str] = set()
    for fact in registry.facts:
        actual = _numbers(fact.source_fact)
        registered.update(actual)
        for number in sorted(actual - _numbers("\n".join([fact.evidence, *fact.also]))):
            # Число из соседнего предложения требует ручной проверки контекста.
            where = warnings if number in source_numbers else violations
            where.append(
                FactFinding(kind="fact-number", fact_id=fact.id, detail=f"числа {number} нет в доказательстве")
            )
    for number, line in sorted(source_numbers.items()):
        if number not in registered:
            violations.append(FactFinding(kind="source-number", line=line, detail=f"числа {number} нет в фактах"))

    if draft is not None:
        _check_draft(registry, draft, violations, warnings)
    return FactsResult(ok=not violations, violations=violations, warnings=warnings)


def _check_draft(registry: Registry, draft: str, violations: list[FactFinding], warnings: list[FactFinding]) -> None:
    accepted = [fact for fact in registry.facts if fact.status in ("confirmed", "corrected")]
    if not accepted:
        violations.append(FactFinding(kind="unconfirmed", detail="нет подтверждённых фактов для сверки черновика"))
        return
    body = list(_body(draft))
    wording = "\n\n".join(fact.fact for fact in accepted)
    allowed = _numbers("\n".join(fact.author_note or "" for fact in accepted)) | _numbers(wording)
    draft_numbers = {number for sentence in body for number in _numbers(sentence.text)}
    prepared = prepare(draft)
    # Строки таблицы могут идти сразу за абзацем: blocks тогда оставляет их в блоке прозы.
    table_lines = [
        line
        for line in blank(prepared.no_code, prepared.service).splitlines()
        if TABLE_RE.match(line) and any(char.isalnum() for char in line)
    ]
    if not (body or table_lines):
        violations.append(FactFinding(kind="empty-draft", detail="в черновике нет прозы или таблицы для сверки"))
        return
    for line in table_lines:
        draft_numbers.update(_numbers(line))
    for number in sorted(draft_numbers - allowed):
        violations.append(FactFinding(kind="new-number", detail=f"число {number} не подтверждено"))
    for fact in accepted:
        for number in sorted(_numbers(fact.fact) - draft_numbers):
            violations.append(FactFinding(kind="missing-number", fact_id=fact.id, detail=f"пропало число {number}"))
    approved_notes = "\n\n".join(fact.author_note for fact in accepted if fact.author_note)
    unexpected, cautions = check_fact_wording(wording, draft, approved_notes)
    violations.extend(FactFinding(kind=issue.kind, detail=issue.detail) for issue in unexpected)
    warnings.extend(FactFinding(kind=issue.kind, detail=issue.detail) for issue in cautions)
