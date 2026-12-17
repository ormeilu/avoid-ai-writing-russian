"""Сверка объектов в основном тексте Word. Сам текст редактор проверяет через validate."""

import io
import json
import posixpath
import re
import sys
import zlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from html import escape
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
VML = "{urn:schemas-microsoft-com:vml}"
OLE = "{urn:schemas-microsoft-com:office:office}OLEObject"
DOCUMENT = "word/document.xml"
RELS = "word/_rels/document.xml.rels"
MIB = 1024 * 1024
MAX_ARCHIVE = 64 * MIB
MAX_XML = 16 * MIB
MAX_MEDIA = 64 * MIB


class DocxError(ValueError):
    """Файл нельзя безопасно прочитать как документ Word."""


@dataclass(frozen=True, slots=True)
class DocxBlock:
    """Часть абзаца, текст ячейки или формула. Границы в DocxDocument.text, конец не входит."""

    kind: Literal["paragraph", "cell", "formula"]
    location: str
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class _Object:
    kind: str
    location: str
    value: str


@dataclass(slots=True)
class DocxDocument:
    text: str
    blocks: list[DocxBlock]
    sha256: str
    objects: dict[tuple[str, str, int], _Object]
    unsupported: list[_Object]


class _Tree(ET.TreeBuilder):
    """Отсекаем DTD и слишком глубокие деревья до обхода содержимого."""

    depth = 0
    count = 0

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise DocxError("XML с DTD не поддерживается")

    def start(self, tag: str, attrs: dict[str, str]) -> ET.Element:
        self.depth += 1
        self.count += 1
        if self.depth > 128 or self.count > 300_000:
            raise DocxError("слишком много элементов XML или уровней вложенности")
        return super().start(tag, attrs)

    def end(self, tag: str) -> ET.Element:
        self.depth -= 1
        return super().end(tag)


def _part(archive: ZipFile, name: str, limit: int) -> bytes:
    info = archive.getinfo(name)
    if info.compress_type not in (ZIP_STORED, ZIP_DEFLATED) or info.flag_bits & 1:
        raise DocxError("неподдерживаемое сжатие или шифрование ZIP")
    if info.file_size > limit:
        raise DocxError(f"превышен предел размера данных DOCX при чтении {name}")
    with archive.open(info) as stream:
        data = stream.read(limit + 1)
    if len(data) != info.file_size:
        raise DocxError(f"не совпадает размер части {name}")
    return data


def _xml(archive: ZipFile, name: str) -> ET.Element:
    raw = _part(archive, name, MAX_XML)
    try:
        return ET.fromstring(raw, parser=ET.XMLParser(target=_Tree()))
    except (ET.ParseError, LookupError, UnicodeError) as error:
        raise DocxError(f"не удалось разобрать XML в {name}") from error


def _relationships(archive: ZipFile) -> dict[str, tuple[str, bool]]:
    links: dict[str, tuple[str, bool]] = {}
    if RELS in archive.namelist():
        for item in _xml(archive, RELS):
            key, target = item.get("Id"), item.get("Target")
            if not key or not target or key in links:
                raise DocxError("ошибка в связях документа Word")
            links[key] = (target, item.get("TargetMode") == "External")
    return links


def read_docx(path: Path) -> DocxDocument:
    """Читает один снимок файла в порядке документа. ZIP остаётся в памяти, ссылки не открываются."""
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_ARCHIVE + 1)
        if len(raw) > MAX_ARCHIVE:
            raise DocxError("размер файла больше 64 МиБ")
        with ZipFile(io.BytesIO(raw)) as archive:
            names = archive.namelist()
            if len(names) > 4096 or len(names) != len(set(names)):
                raise DocxError("слишком много частей ZIP или повторяются имена")
            if DOCUMENT not in names:
                raise DocxError(f"в архиве нет {DOCUMENT}")
            root = _xml(archive, DOCUMENT)
            body = root.find(W + "body")
            if root.tag != W + "document" or body is None:
                raise DocxError("не найден основной текст Word")
            reader = _Reader(archive, _relationships(archive))
            reader.walk(body)
            return DocxDocument(
                "".join(reader.parts), reader.blocks, sha256(raw).hexdigest(), reader.objects, reader.unsupported
            )
    except DocxError as error:
        raise DocxError(f"{path}: {error}") from error
    except OSError as error:
        raise DocxError(f"{path}: не удалось прочитать файл") from error
    except (BadZipFile, RuntimeError, EOFError, ValueError, zlib.error) as error:
        raise DocxError(f"{path}: повреждённый или неподдерживаемый DOCX") from error


def _math(node: ET.Element) -> str:
    """Склеиваем части текста, сохраняя вложение индексов, дробей и свойства операторов."""
    if node.tag in (W + "rPr", M + "rPr", M + "ctrlPr"):
        return ""
    if node.tag in (M + "t", W + "t"):
        return escape(node.text or "")
    content = "".join(_math(child) for child in node)
    if node.tag in (W + "r", M + "r", M + "oMath"):
        return content
    tag = node.tag.removeprefix(M)
    attrs = "".join(f' {key.removeprefix(M)}="{escape(value)}"' for key, value in sorted(node.items()))
    return f"<{tag}{attrs}>{content}</{tag}>"


_LABELS = {
    "cell": "Ячейка",
    "formula": "Формула",
    "link": "Ссылка",
    "image": "Рисунок",
    "table": "Таблица",
    "object": "Вложенный объект",
    "field": "Поле",
}
_SPACES = {W + "tab": "\t", W + "br": "\n", W + "cr": "\n", W + "noBreakHyphen": "\u2011"}
_REFERENCE = re.compile(r"^(REF|PAGEREF|NOTEREF|HYPERLINK)\b", re.IGNORECASE)
_WRAPPERS = {W + name for name in ("sdt", "sdtContent", "customXml", "ins", "moveTo")}


def _children(parent: ET.Element, tag: str) -> Iterator[ET.Element]:
    """Пропускаем оболочки Word, не захватывая ячейки из вложенных таблиц."""
    for node in parent:
        if node.tag == tag:
            yield node
        elif node.tag in _WRAPPERS:
            yield from _children(node, tag)


class _Reader:
    def __init__(self, archive: ZipFile, links: dict[str, tuple[str, bool]]) -> None:
        self.archive = archive
        self.links = links
        self.images: dict[str, str] = {}
        self.remaining = MAX_MEDIA
        self.parts: list[str] = []
        self.blocks: list[DocxBlock] = []
        self.offset = 0
        self.paragraphs = 0
        self.tables = 0
        self.objects: dict[tuple[str, str, int], _Object] = {}
        self.counts: Counter[tuple[str, str]] = Counter()
        self.unsupported: list[_Object] = []

    def record(self, kind: str, location: str, value: str, cell: str = "") -> str:
        # Добавленный абзац с прозой сдвигает номер абзаца, но не очередность формул.
        self.counts[kind, cell] += 1
        number = self.counts[kind, cell]
        if kind not in ("cell", "table"):
            location += f", {_LABELS[kind].lower()} {number}"
        self.objects[kind, cell, number] = _Object(kind, location, value)
        return location

    def walk(self, parent: ET.Element, cell: str = "") -> None:
        for node in parent:
            if node.tag in (W + "p", M + "oMathPara", M + "oMath"):
                if not cell:
                    self.paragraphs += 1
                self.paragraph(node, cell or f"абзац {self.paragraphs}", cell)
            elif node.tag == W + "tbl":
                self.table(node, cell)
            elif node.tag in (W + "altChunk", W + "object", OLE):
                self.unsupported.append(_Object("object", cell or "текст документа", "вложение Word или OLE"))
            elif node.tag not in (W + "del", W + "moveFrom"):
                self.walk(node, cell)

    def table(self, table: ET.Element, parent: str) -> None:
        self.tables += 1
        location = f"таблица {self.tables}"
        if parent:
            location = f"{parent}, {location}"
        rows = [list(_children(row, W + "tc")) for row in _children(table, W + "tr")]
        self.record("table", location, str([len(row) for row in rows]), location)
        if not rows or not all(rows):
            self.unsupported.append(_Object("table", location, "не удалось разобрать все строки и ячейки"))
        for row_number, row in enumerate(rows, 1):
            for column, cell in enumerate(row, 1):
                address = f"{location}, строка {row_number}, столбец {column}"
                start = len(self.parts)
                self.walk(cell, address)
                # Пропускаем разделитель между абзацами, но сохраняем переносы внутри ячейки.
                text = "".join(self.parts[start + 1 if start else 0 :])
                for prop in ("gridSpan", "vMerge", "hMerge"):
                    element = cell.find(f"{W}tcPr/{W}{prop}")
                    if element is not None:
                        text += f" [{prop}={element.get(W + 'val', 'continue')}]"
                self.record("cell", address, text, address)

    def picture(self, node: ET.Element, location: str, cell: str) -> None:
        images = [part for part in node.iter() if part.tag in (A + "blip", VML + "imagedata")]
        if not images:
            self.unsupported.append(_Object("image", location, "нет встроенного изображения"))
        for image in images:
            key = image.get(R + "embed") or image.get(R + "id") or image.get(R + "link", "")
            target, external = self.links.get(key, ("", False))
            name = posixpath.normpath(posixpath.join("word", target)).lstrip("/")
            if external or name not in self.archive.NameToInfo:
                self.unsupported.append(_Object("image", location, "рисунок недоступен внутри DOCX"))
                continue
            if name not in self.images:
                data = _part(self.archive, name, self.remaining)
                self.remaining -= len(data)
                self.images[name] = sha256(data).hexdigest()
            self.record("image", location, self.images[name], cell)

    def paragraph(self, paragraph: ET.Element, location: str, cell: str) -> None:
        if self.parts:
            self.parts.append("\n")
            self.offset += 1
        runs: list[str] = []
        text: list[str] = []
        fields: list[tuple[list[str], int]] = []

        def flush() -> None:
            if runs:
                value = "".join(runs)
                runs.clear()
                self.parts.append(value)
                self.blocks.append(
                    DocxBlock("cell" if cell else "paragraph", location, value, self.offset, self.offset + len(value))
                )
                self.offset += len(value)

        def field(code: str, start: int) -> None:
            instruction = " ".join(code.split())
            if _REFERENCE.match(instruction):
                self.record("link", location, f"{instruction} → {''.join(text[start:])}", cell)

        def visit(node: ET.Element) -> None:
            tag = node.tag
            if tag in (W + "del", W + "moveFrom"):
                return
            if tag == W + "t" or tag in _SPACES:
                value = _SPACES.get(tag, node.text or "")
                runs.append(value)
                text.append(value)
            elif tag in (W + "object", OLE) or (
                tag in (W + "drawing", W + "pict", M + "oMath")
                and any(part.tag in (W + "object", OLE) for part in node.iter())
            ):
                # Превью OLE может выглядеть как обычный рисунок. Оно не заменяет проверку вложения.
                self.unsupported.append(_Object("object", location, "вложенный объект OLE (возможна формула MathType)"))
            elif tag == M + "oMath":
                flush()
                value = "".join(part.text or "" for part in node.iter() if part.tag in (M + "t", W + "t"))
                where = self.record("formula", location, _math(node), cell)
                self.blocks.append(DocxBlock("formula", where, value, self.offset, self.offset + len(value)))
                self.parts.append(value)
                self.offset += len(value)
                text.append(value)
            elif tag in (W + "drawing", W + "pict"):
                self.picture(node, location, cell)
            elif tag == W + "instrText":
                if fields:
                    fields[-1][0].append(node.text or "")
                else:
                    self.unsupported.append(_Object("field", location, "инструкция вне поля Word"))
            elif tag == W + "fldChar":
                action = node.get(W + "fldCharType")
                if action == "begin":
                    fields.append(([], len(text)))
                elif action == "end" and fields:
                    parts, start = fields.pop()
                    field("".join(parts), start)
            else:
                start = len(text)
                for child in node:
                    visit(child)
                if tag == W + "fldSimple":
                    field(node.get(W + "instr", ""), start)
                elif tag == W + "hyperlink":
                    anchor = node.get(W + "anchor", "")
                    key = node.get(R + "id")
                    target, _ = self.links.get(key or "", ("", False))
                    if (key and not target) or not (target or anchor):
                        self.unsupported.append(_Object("link", location, "цель ссылки не найдена"))
                    if anchor:
                        target += "#" + anchor
                    self.record("link", location, f"{target} → {''.join(text[start:])}", cell)

        visit(paragraph)
        flush()
        if fields:
            self.unsupported.append(_Object("field", location, "нет конца поля Word"))


_SCOPE = (
    "Проверка охватывает формулы OMML, таблицы, ссылки и встроенные рисунки в основном тексте Word. "
    "Запустите validate для текста. Смысл и вёрстку сверьте вручную."
)
_USAGE = "aiw-ru docx исходник.docx правка.docx [--json]"


def _compare(before: DocxDocument, after: DocxDocument) -> dict:
    changes = []
    for key in dict.fromkeys((*before.objects, *after.objects)):
        original, revised = before.objects.get(key), after.objects.get(key)
        if original and revised and original.value == revised.value:
            continue
        item = revised or original
        assert item is not None
        changes.append(
            {
                "kind": item.kind,
                "location": item.location,
                "before": original.value if original else None,
                "after": revised.value if revised else None,
            }
        )
    unsupported = [
        {"document": side, "kind": item.kind, "location": item.location, "reason": item.value}
        for side, document in (("before", before), ("after", after))
        for item in document.unsupported
    ]
    return {"ok": not (changes or unsupported), "changes": changes, "unsupported": unsupported, "scope": _SCOPE}


def _show(report: dict) -> None:
    if report["ok"]:
        print("Различий в проверяемых объектах не найдено.")
    for change in report["changes"]:
        label = _LABELS[change["kind"]]
        before, after = change["before"], change["after"]
        old = f"«{before}»" if before is not None else "отсутствует"
        new = f"«{after}»" if after is not None else "отсутствует"
        print(f"{label} ({change['location']}) — {old} → {new}")
    for item in report["unsupported"]:
        side = "исходник" if item["document"] == "before" else "правка"
        print(f"Не проверено ({side}, {item['location']}) — {item['reason']}.")
    print(_SCOPE)


def main(argv: list[str]) -> int:
    """Аргументы после docx. Справка и ошибки вызова возвращают код без SystemExit."""
    if argv in (["--help"], ["-h"]):
        print(f"{_USAGE}\nСравнить формулы, таблицы, ссылки и рисунки в двух документах Word.")
        print("С параметром --json вывести отчёт в JSON.")
        return 0
    paths = [arg for arg in argv if arg != "--json"]
    if len(paths) != 2 or argv.count("--json") > 1 or any(arg.startswith("-") for arg in paths):
        print(f"Ожидается вызов {_USAGE}", file=sys.stderr)
        return 2
    try:
        report = _compare(read_docx(Path(paths[0])), read_docx(Path(paths[1])))
    except DocxError as error:
        print(f"Ошибка чтения DOCX — {error}", file=sys.stderr)
        return 2
    if "--json" in argv:
        print(json.dumps(report, ensure_ascii=False))
    else:
        _show(report)
    return 0 if report["ok"] else 1
