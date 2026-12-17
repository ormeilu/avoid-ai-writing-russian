"""Привязка видимой подсветки сохранённого PDF «Думейта» к отправленному DOCX."""

import argparse
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Annotated, NoReturn

from pydantic import ConfigDict, Field, ValidationError
from pydantic.alias_generators import to_camel

from aiw_ru.antiplagiat import HEAT_RED, MATCH_LABELS, HeatFragment, MarkedMatch, match_marked, match_problems
from aiw_ru.docx import DocxBlock, DocxDocument, read_docx
from aiw_ru.journal import report_info
from aiw_ru.types import Record

USAGE = """aiw-ru pdf-map ОТПРАВЛЕННЫЙ.docx ОТЧЁТ.pdf УЧАСТКИ.json --journal ЖУРНАЛ --revision РЕДАКЦИЯ [--json]

Сверяет отпечатки с журналом и ищет в Word участки, которые вы отметили на страницах PDF «Думейта».
Как разметить подсветку глазами, см. antiplagiat/references/pdf-map.md.
Без --json печатает покрытие и адреса в Word. В --json есть текст работы, храните файл локально.
Код 0 — карта для --marked готова, 1 — нужна сверка, 2 — ошибка вызова, данных или редакции."""

Level = Annotated[int, Field(ge=1, le=HEAT_RED)]
Color = Annotated[str, Field(pattern=r"^\S([^\r\n]*\S)?$")]
Coordinate = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class _Input(Record):
    model_config = ConfigDict(alias_generator=to_camel, strict=True, extra="forbid")


class _Label(_Input):
    color: Color
    level: Level
    count: int | None = Field(default=None, ge=0)


class _Part(_Input):
    page: int = Field(ge=1)
    box: tuple[Coordinate, Coordinate, Coordinate, Coordinate]
    text: str
    verified: bool
    ignore: list[tuple[int, int]] = Field(default_factory=list, exclude_if=lambda spans: not spans)

    def for_search(self, where: str) -> str:
        left, top, right, bottom = self.box
        if left >= right or top >= bottom:
            raise ValueError(f"{where} — неверные границы прямоугольника box")
        pieces: list[str] = []
        cursor = 0
        for start, end in self.ignore:
            if not cursor <= start < end <= len(self.text):
                raise ValueError(f"{where} — проверьте границы и порядок вставок ignore")
            pieces.append(self.text[cursor:start])
            cursor = end
        pieces.append(self.text[cursor:])
        text = "".join(pieces)
        if not text.strip():
            raise ValueError(f"{where} — нет текста для поиска")
        return text


class _Region(_Input):
    color: Color
    level: Level
    parts: list[_Part] = Field(min_length=1)

    def for_search(self, number: int) -> str:
        # Разрыв слова может прийтись на границу двух страниц.
        lines = [part.for_search(f"участок {number}, часть {i}").strip() for i, part in enumerate(self.parts, 1)]
        text = re.sub(r"(?<=[^\W\d_])[-\u2010\u00ad][ \t]*\r?\n[ \t]*(?=[^\W\d_])", "", "\n".join(lines))
        return " ".join(text.replace("\u00ad", "").split())


class _Annotations(_Input):
    docx_sha256: Digest
    pdf_sha256: Digest
    legend: list[_Label] = Field(min_length=1)
    regions: list[_Region]


class _Coverage(Record):
    match: MarkedMatch
    text: str
    objects: list[DocxBlock]


class _Report(Record):
    revision: str
    journal_areas: int | None
    annotations: _Annotations
    counts: dict[int, int]
    coverage: list[_Coverage]
    problems: list[str]
    fragments: list[HeatFragment] | None = None


def _read(path: Path) -> _Annotations:
    try:
        data = _Annotations.model_validate_json(path.read_bytes())
    except ValidationError as error:
        # Сообщения pydantic включают фрагменты исходника. Показываем только адрес поля.
        location = ".".join(map(str, error.errors(include_input=False)[0]["loc"]))
        raise ValueError(f"не удалось прочитать разметку, проверьте {location or 'формат JSON'}") from None
    colors = {label.color.casefold() for label in data.legend}
    levels = {label.level for label in data.legend}
    if len(colors) != len(data.legend) or len(levels) != len(data.legend) or HEAT_RED not in levels:
        raise ValueError("в легенде нужен уровень 3, каждый цвет и уровень укажите один раз")
    return data


def _objects(doc: DocxDocument, start: int, end: int) -> list[DocxBlock]:
    """Только пересечения с подсветкой, без соседнего текста абзаца."""
    objects: list[DocxBlock] = []
    for block in doc.blocks:
        if block.start >= end:
            break
        if block.end <= start:
            continue
        left, right = max(start, block.start), min(end, block.end)
        objects.append(DocxBlock(block.kind, block.location, doc.text[left:right], left, right))
    return objects


def _content(text: str) -> list[str]:
    # Как в match_marked, берём текст от первого до последнего слова. Внутри
    # сверяем и знаки, и регистр букв. В формуле A и a могут быть разными величинами.
    inner = re.search(r"[^\W_].*[^\W_]", text, re.DOTALL)
    return re.findall(r"[^\W_]+|\S", inner.group()) if inner else []


def _map(doc: DocxDocument, data: _Annotations, revision: str, journal_areas: int | None) -> _Report:
    texts = [region.for_search(i) for i, region in enumerate(data.regions, 1)]
    matches = match_marked(doc.text, texts)
    problems = match_problems(matches)
    colors = {label.level: label.color.casefold() for label in data.legend}
    counts = Counter(region.level for region in data.regions)
    if journal_areas is not None and counts[HEAT_RED] != journal_areas:
        problems.append(f"уровень {HEAT_RED} — в журнале {journal_areas}, в разметке {counts[HEAT_RED]}")
    for label in data.legend:
        actual = counts[label.level]
        if label.count is not None and actual != label.count:
            problems.append(f"уровень {label.level} — в сводке {label.count}, в разметке {actual}")
        if label.level == HEAT_RED and not actual and label.count is None and journal_areas is None:
            problems.append("отсутствие областей уровня 3 не подтверждено сводкой")

    coverage: list[_Coverage] = []
    fragments: list[HeatFragment] = []
    ranges: list[tuple[int, int, int]] = []
    boxes: set[tuple[int, tuple[float, ...]]] = set()
    for region, text, match in zip(data.regions, texts, matches, strict=True):
        prefix = f"участок {match.number}"
        if colors.get(region.level) != region.color.casefold():
            problems.append(f"{prefix} — цвет и уровень расходятся с легендой")
        pages = [part.page for part in region.parts]
        if pages != sorted(pages):
            problems.append(f"{prefix} — нарушен порядок страниц")
        for i, part in enumerate(region.parts, 1):
            key = (part.page, part.box)
            if key in boxes:
                problems.append(f"{prefix}, часть {i} — прямоугольник на странице {part.page} уже отмечен")
            boxes.add(key)
            if not part.verified:
                problems.append(f"{prefix}, часть {i} — сверьте цвет и границы на странице {part.page}")
        objects: list[DocxBlock] = []
        if match.start is not None and match.end is not None:
            ranges.append((match.start, match.end, match.number))
            objects = _objects(doc, match.start, match.end)
            if _content(text) != _content(doc.text[match.start : match.end]):
                problems.append(f"{prefix} — между найденными границами текст PDF и Word различается")
        coverage.append(_Coverage(match=match, text=text, objects=objects))
        fragments.append(HeatFragment(level=region.level, pages=list(dict.fromkeys(pages)), text=text))
    last_end = last_number = 0
    for start, end, number in sorted(ranges):
        if start < last_end:
            problems.append(f"участки {last_number} и {number} пересекаются в Word")
        if end > last_end:
            last_end, last_number = end, number
    return _Report(
        revision=revision,
        journal_areas=journal_areas,
        annotations=data,
        counts={level: counts[level] for level in colors.keys() | counts.keys()},
        coverage=coverage,
        problems=problems,
        fragments=None if problems else fragments,
    )


def _show(report: _Report) -> None:
    found = sum(row.match.status == "matched" for row in report.coverage)
    print(f"Редакция {report.revision}. Покрытие по границам в Word — {found} из {len(report.coverage)}.")
    for label in report.annotations.legend:
        summary = "нет числа в сводке" if label.count is None else f"в сводке {label.count}"
        if label.level == HEAT_RED and report.journal_areas is not None:
            summary += f", в журнале {report.journal_areas}"
        print(f"Уровень {label.level} — областей {report.counts[label.level]}, {summary}.")
    for region, row in zip(report.annotations.regions, report.coverage, strict=True):
        boxes = ", ".join(f"с. {part.page} {part.box}" for part in region.parts)
        print(f"Участок {row.match.number}, уровень {region.level}, {boxes} — {MATCH_LABELS[row.match.status]}")
        for block in row.objects:
            print(f"  {block.location} [{block.start}, {block.end})")
    for problem in report.problems:
        print(f"Проверьте — {problem}.")
    if report.problems:
        print("Карта для --marked не готова.")
    else:
        print("Карта для --marked готова. Вывод --json содержит текст работы, храните его локально.")


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ValueError("проверьте параметры команды\n" + USAGE)


def main(argv: list[str]) -> int:
    if "--help" in argv or "-h" in argv:
        print(USAGE)
        return 0
    parser = _Parser(add_help=False, allow_abbrev=False)
    parser.add_argument("docx", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
        document, report_file, areas = report_info(args.journal, args.revision, system="domate")
        data = _read(args.annotations)
        doc = read_docx(args.docx)
        with args.pdf.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ValueError("нет заголовка PDF в файле отчёта")
            stream.seek(0)
            pdf_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if (document, report_file) != (doc.sha256, pdf_hash):
            raise ValueError("SHA-256 файла DOCX или PDF не совпадает с журналом")
        if (document, report_file) != (data.docx_sha256, data.pdf_sha256):
            raise ValueError("SHA-256 файла DOCX или PDF в разметке не совпадает с журналом")
        report = _map(doc, data, args.revision, areas)
    except OSError as error:
        print(f"aiw-ru pdf-map: не удалось прочитать файл {error.filename or ''}", file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"aiw-ru pdf-map: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(report.model_dump_json(exclude_none=True, indent=2))
    else:
        _show(report)
    return 1 if report.problems else 0
