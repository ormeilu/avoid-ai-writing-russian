"""Локальный журнал редакций. Храним отпечатки, без путей и содержимого документов."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from datetime import date as Date
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal, NoReturn

from pydantic import AwareDatetime, ConfigDict, Field, TypeAdapter, ValidationError
from pydantic.alias_generators import to_camel

from aiw_ru.antiplagiat import SYSTEMS, System, match_problems, split_marked
from aiw_ru.types import Record
from aiw_ru.validate import validate

Identifier = Annotated[str, Field(pattern=r"^[\w.-]{1,80}$")]
_IDENTIFIER = TypeAdapter(Identifier)
Digest = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
Percent = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
Version = Annotated[str, Field(pattern=r"^\S[^\r\n]{0,99}$")]


class _Entry(Record):
    model_config = ConfigDict(alias_generator=to_camel, validate_by_name=True, extra="forbid", strict=True)


class _Report(_Entry):
    recorded: AwareDatetime
    system: System = "antiplagiat"
    date: Date | None = None
    system_version: Version | None = None
    share: Percent | None = None
    originality: Percent | None = None
    areas: int | None = Field(default=None, ge=0)
    report_sha256: Digest | None = None
    marked_sha256: Digest | None = None
    marked_count: int | None = Field(default=None, ge=0)

    def check_areas(self, count: int | None) -> None:
        if self.system != "domate" or self.areas is None or self.marked_sha256 is None:
            return
        if count is None:
            raise ValueError("для сверки числа областей в старой записи повторно передайте карту --marked")
        if count != self.areas:
            raise ValueError(f"число красных областей расходится. В сводке {self.areas}, на карте {count}")

    @property
    def order(self) -> tuple[Date, datetime]:
        return self.date or self.recorded.date(), self.recorded


class _Revision(_Entry):
    parent: Identifier | None = None
    branch: Identifier
    sha256: Digest
    format: Literal["docx", "pdf", "txt", "md"]
    text_sha256: Digest
    converter: Version
    sent: bool = False
    report: _Report | None = None
    preserved: bool | None = None
    map_from: Identifier | None = None

    def check_file(self, path: Path) -> None:
        if _digest(path) != self.sha256:
            raise ValueError("SHA-256 файла не совпадает с редакцией в журнале")

    def check_text(self, path: Path) -> str:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.text_sha256:
            raise ValueError(f"не совпал отпечаток текста из {path}")
        return raw.decode("utf-8-sig")


class _Journal(_Entry):
    version: Literal[1] = 1
    work: Identifier
    original: Identifier
    revisions: dict[Identifier, _Revision]

    def get(self, name: str) -> _Revision:
        if name not in self.revisions:
            raise ValueError(f"в журнале нет редакции {name}")
        return self.revisions[name]

    def check_tree(self) -> None:
        # Родитель уже был в журнале при добавлении потомка. Циклы исключены.
        seen: set[str] = set()
        for name, revision in self.revisions.items():
            if (name == self.original and revision.parent is not None) or (
                name != self.original and revision.parent not in seen
            ):
                raise ValueError(f"в журнале неверно указан родитель редакции {name}")
            seen.add(name)
        self.get(self.original)


def _read(raw: bytes) -> _Journal:
    try:
        journal = _Journal.model_validate_json(raw)
    except ValidationError:
        raise ValueError("не удалось разобрать журнал, проверьте формат и версию") from None
    journal.check_tree()
    return journal


def _save(path: Path, journal: _Journal, previous: bytes | None) -> None:
    data = (journal.model_dump_json(indent=2, exclude_none=True) + "\n").encode()
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temporary:
        temporary.write(data)
        temporary.flush()
        os.fsync(temporary.fileno())
        temporary.close()
        if previous is None:
            os.link(temporary.name, path)
        else:
            if path.read_bytes() != previous:
                raise ValueError("журнал изменился, повторите команду")
            os.replace(temporary.name, path)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        if not os.fstat(stream.fileno()).st_size:
            raise ValueError(f"пустой файл {path}")
        return hashlib.file_digest(stream, "sha256").hexdigest()


def report_info(path: Path, revision: str, *, system: System | None = None) -> tuple[str, str, int | None]:
    """SHA-256 отправленного файла и отчёта, число областей из сводки, если оно известно."""
    entry = _read(path.read_bytes()).get(revision)
    if not entry.sent or not entry.report or not entry.report.report_sha256:
        raise ValueError(f"для {revision} нужна подтверждённая отправка и файл отчёта (--report)")
    if system is not None and entry.report.system != system:
        raise ValueError(f"отчёт для {revision} получен в другой системе")
    return entry.sha256, entry.report.report_sha256, entry.report.areas


def report_hashes(path: Path, revision: str, *, system: System | None = None) -> tuple[str, str]:
    """SHA-256 отправленного файла и самого отчёта. Разметка отдельно отчёт не заменяет."""
    return report_info(path, revision, system=system)[:2]


def _prepare(args: argparse.Namespace) -> _Revision:
    suffix = args.file.suffix.lower().lstrip(".")
    if suffix in ("docx", "pdf"):
        if not args.text or not args.converter:
            raise ValueError("для DOCX и PDF укажите --text и --converter с версией")
        digest = _digest(args.file)
        text = args.text.read_bytes()
    elif suffix in ("md", "txt"):
        if args.text or args.converter:
            raise ValueError("для Markdown и TXT текст читается из самого файла")
        text = args.file.read_bytes()
        digest = hashlib.sha256(text).hexdigest()
    else:
        raise ValueError("нужен файл .md, .txt, .docx или .pdf")
    if not text.decode("utf-8-sig").strip():
        raise ValueError("нет текста для проверки")
    return _Revision(
        parent=args.parent,
        branch=args.branch,
        sha256=digest,
        format=suffix,
        text_sha256=hashlib.sha256(text).hexdigest(),
        converter=args.converter or "utf-8/1",
    )


def _map_info(path: Path, revision: str, document: str, report: str | None) -> tuple[str, int]:
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    count = len(split_marked(text, expect_json=path.suffix.lower() == ".json"))
    # У карты из pdf-map есть ещё и отпечатки исходной пары. Их проверяем
    # до первой записи карты, даже если на двух ветках совпадает вся подсветка.
    if text.lstrip().startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = {}  # Обычный текст с фигурной скобкой, уже принятый split_marked.
        source = data.get("annotations")
        if "annotations" in data and (
            not isinstance(source, dict)
            or data.get("revision") != revision
            or source.get("docxSha256") != document
            or not report
            or source.get("pdfSha256") != report
        ):
            raise ValueError("редакция или SHA-256 в карте pdf-map расходятся с записью о проверке")
    return hashlib.sha256(raw).hexdigest(), count


def _record(journal: _Journal, entry: _Revision, args: argparse.Namespace) -> None:
    fields = {
        "date": args.date,
        "system": args.system,
        "system_version": args.system_version,
        "share": args.share,
        "originality": args.originality,
        "areas": args.areas,
    }
    if args.report:
        digest = _digest(args.report)
        for name, other in journal.revisions.items():
            if name != args.revision and other.report and other.report.report_sha256 == digest:
                raise ValueError(f"этот файл отчёта уже записан для {name}")
        fields["report_sha256"] = digest
    if args.marked:
        report_hash = fields.get("report_sha256") or (entry.report.report_sha256 if entry.report else None)
        fields["marked_sha256"], fields["marked_count"] = _map_info(
            args.marked, args.revision, entry.sha256, report_hash
        )
    if not entry.report and not any(
        fields.get(key) is not None for key in ("share", "originality", "areas", "report_sha256", "marked_sha256")
    ):
        raise ValueError("передайте файл отчёта, разметку, долю или число областей")

    # Дополнять сводку можно, переносить на неё итоги другой проверки нельзя.
    saved = entry.report.model_dump(by_alias=False, exclude_none=True) if entry.report else {}
    for key, value in fields.items():
        if value is not None:
            if key in saved and saved[key] != value:
                raise ValueError("данные отчёта расходятся с записью, для новой проверки заведите другую редакцию")
            saved[key] = value
    saved.setdefault("recorded", datetime.now(UTC))
    report = _Report.model_validate(saved)
    report.check_areas(report.marked_count)
    entry.report = report


def _coverage(journal: _Journal, entry: _Revision, after: str, args: argparse.Namespace) -> None:
    if not (args.map_from and args.map_text and args.marked):
        raise ValueError("для сверки карты нужны вместе --map-from, --map-text и --marked")
    source = journal.get(args.map_from)
    ancestor = entry
    while ancestor is not source and ancestor.parent is not None:
        ancestor = journal.get(ancestor.parent)
    if ancestor is not source:
        raise ValueError("редакция из отчёта не входит в историю этой ветки")
    if not source.sent:
        raise ValueError("связь карты с редакцией не проверена, нет подтверждения отправки")
    if not source.report or not source.report.marked_sha256:
        raise ValueError("нет карты, по сводке нельзя установить цвет абзаца")
    raw = args.marked.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source.report.marked_sha256:
        raise ValueError("SHA-256 карты не совпадает с отчётом")
    before = source.check_text(args.map_text)
    marked = split_marked(raw.decode("utf-8-sig"), expect_json=args.marked.suffix.lower() == ".json")
    source.report.check_areas(len(marked))
    result = validate(before, after, marked=marked)
    entry.map_from = args.map_from
    matches = result.marked_matches or []
    lost = match_problems(matches)
    print(f"Карта {args.map_from} → {args.revision}. Сопоставлено {len(matches) - len(lost)} из {len(matches)}.")
    for problem in lost:
        print(problem)
    labels = {
        "unchanged": "без правки",
        "outside": "правка снаружи",
        "changed": "правка внутри",
        "protected": "формула",
    }
    for part in result.marked_paragraphs or []:
        print(
            f"Строка {part.line}, подсвечено слов {part.covered_words} из {part.total_words}, {part.protected_kind or labels[part.status]}"
        )


def _check(journal: _Journal, entry: _Revision, args: argparse.Namespace) -> int:
    before = journal.get(journal.original).check_text(args.original_text)
    after = entry.check_text(args.text)
    if args.map_from or args.map_text or args.marked:
        _coverage(journal, entry, after, args)
    result = validate(before, after)
    entry.preserved = result.ok
    print(f"Сохранность {journal.original} → {args.revision} " + ("проверена" if result.ok else "нарушена"))
    for issue in result.violations + result.warnings:
        print(issue.kind, issue.detail)
    return 0 if result.ok else 1


def _summary(name: str, entry: _Revision) -> str:
    parts = [name, entry.branch, entry.format]
    if report := entry.report:
        parts += ["карта" if report.marked_sha256 else "сводка", SYSTEMS[report.system][0]]
        if report.system_version:
            parts.append(report.system_version)
        if report.date:
            parts.append(str(report.date))
        if report.share is not None:
            parts.append(f"ИИ {report.share:g} %")
        if report.originality is not None:
            parts.append(f"оригинальность {report.originality:g} %")
        if report.areas is not None:
            parts.append(f"областей {report.areas}")
        if not entry.sent:
            parts.append("связь не проверена")
    else:
        parts.append("отправлена" if entry.sent else "подготовлена")
    if entry.preserved is False:
        parts.append("сохранность нарушена")
    elif entry.preserved is None:
        parts.append("сохранность не проверялась")
    return ", ".join(parts)


def _status(journal: _Journal) -> None:
    print(f"Работа {journal.work}, исходник {journal.original}")
    confirmed: list[tuple[_Report, str]] = []
    queue: list[str] = []
    for name, entry in journal.revisions.items():
        if entry.sent and entry.report:
            confirmed.append((entry.report, name))
        elif name != journal.original or entry.sent or entry.report:
            queue.append(_summary(name, entry))
    confirmed.sort(key=lambda pair: pair[0].order, reverse=True)
    last = _summary(confirmed[0][1], journal.get(confirmed[0][1])) if confirmed else "нет"
    print("Последняя проверенная копия —", last)
    best: dict[tuple[System, str | None], tuple[float, str]] = {}
    for report, name in confirmed:
        key = report.system, report.system_version
        if report.share is None or not journal.get(name).preserved:
            continue
        if key not in best or report.share < best[key][0]:
            best[key] = report.share, name
    print("Лучший результат —", " / ".join(_summary(name, journal.get(name)) for _, name in best.values()) or "нет")
    print("Ожидают подтверждения —", " / ".join(queue) or "нет")


class _Parser(argparse.ArgumentParser):
    def format_help(self) -> str:
        return (
            super()
            .format_help()
            .replace("usage:", "Вызов:")
            .replace("positional arguments:", "Аргументы:")
            .replace("options:", "Параметры:")
        )

    def error(self, message: str) -> NoReturn:
        raise ValueError(f"проверьте аргументы команды, см. {self.prog} --help")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="aiw-ru journal", description="Локальный журнал редакций и проверок.", add_help=False)
    parser.add_argument("-h", "--help", action="help", help="показать справку")
    commands = parser.add_subparsers(dest="action", required=True, metavar="КОМАНДА")

    def command(name: str, description: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=description, description=description, add_help=False, allow_abbrev=False)
        sub.add_argument("-h", "--help", action="help", help="показать справку")
        sub.add_argument("path", type=Path, metavar="ЖУРНАЛ", help="путь к локальному JSON")
        if name == "init":
            sub.add_argument("work", metavar="РАБОТА", help="идентификатор работы")
        if name != "status":
            sub.add_argument(
                "revision",
                metavar="РЕДАКЦИЯ",
                type=_IDENTIFIER.validate_python,
                help="идентификатор редакции в этой работе",
            )
        if name in ("init", "add", "sent", "verify"):
            sub.add_argument("file", type=Path, metavar="ФАЙЛ", help="сам документ")
        return sub

    initial = command("init", "Создать журнал с согласованным исходником")
    initial.set_defaults(parent=None, branch="main")
    add = command("add", "Записать подготовленную редакцию")
    add.add_argument("--parent", required=True, metavar="ID", help="от какой редакции правили")
    add.add_argument("--branch", required=True, metavar="ВЕТКА", help="имя ветки")
    for sub in (initial, add):
        sub.add_argument("--text", type=Path, metavar="ТЕКСТ", help="текст из DOCX или PDF в UTF-8")
        sub.add_argument("--converter", metavar="ВЕРСИЯ", help="название и версия конвертера")
    command("sent", "Подтвердить отправку именно этого файла")
    report = command("report", "Записать сводку или карту, дополнить прежнюю сводку")
    report.add_argument("--system", choices=SYSTEMS, help="система проверки, по умолчанию antiplagiat")
    report.add_argument("--report", type=Path, metavar="ФАЙЛ", help="файл отчёта для SHA-256")
    report.add_argument("--date", type=Date.fromisoformat, metavar="ГГГГ-ММ-ДД", help="дата отчёта")
    report.add_argument("--system-version", metavar="ВЕРСИЯ", help="версия модели в отчёте")
    report.add_argument("--share", type=float, metavar="N", help="доля ИИ-текста в процентах")
    report.add_argument("--originality", type=float, metavar="N", help="оригинальность в процентах")
    report.add_argument("--areas", type=int, metavar="N", help="число областей в сводке, для «Думейта» только красных")
    check = command("check", "Сверить сохранность с исходником, охват с картой выбранной редакции")
    check.add_argument("original_text", type=Path, metavar="ИСХОДНИК", help="текст согласованного исходника")
    check.add_argument("text", type=Path, metavar="ИТОГ", help="текст проверяемой редакции")
    check.add_argument("--map-from", metavar="ID", help="редакция из отчёта")
    check.add_argument("--map-text", type=Path, metavar="ТЕКСТ", help="текст редакции из отчёта")
    for sub in (report, check):
        sub.add_argument("--marked", type=Path, metavar="КАРТА", help="тепловая карта JSON или файл с фрагментами")
    command("status", "Показать последнюю проверку, лучший результат и очередь")
    command("verify", "Сверить SHA-256 файла перед выдачей")
    return parser


def _run(args: argparse.Namespace) -> int:
    path: Path = args.path.resolve()
    if args.action == "init":
        if path.exists():
            raise ValueError("файл журнала уже существует")
        journal = _Journal(work=args.work, original=args.revision, revisions={args.revision: _prepare(args)})
        _save(path, journal, None)
        print(f"Работа {args.work}, согласованный исходник {args.revision}")
        return 0

    raw = path.read_bytes()
    journal = _read(raw)
    if args.action == "status":
        _status(journal)
        return 0
    if args.action == "add":
        if args.revision in journal.revisions:
            raise ValueError("редакция уже записана, укажите другой идентификатор")
        journal.get(args.parent)
        journal.revisions[args.revision] = _prepare(args)
    entry = journal.get(args.revision)
    code = 0
    if args.action in ("sent", "verify"):
        entry.check_file(args.file)
        if args.action == "verify":
            print(f"SHA-256 совпадает с {args.revision} — {entry.sha256}")
            print(_summary(args.revision, entry))
            return 0
        entry.sent = True
    elif args.action == "report":
        _record(journal, entry, args)
    elif args.action == "check":
        code = _check(journal, entry, args)
    _save(path, journal, raw)
    print(_summary(args.revision, entry))
    return code


def main(argv: list[str]) -> int:
    """Аргументы после journal. Возвращает код и при вызове справки."""
    try:
        return _run(_parser().parse_args(argv))
    except SystemExit as error:
        return 0 if error.code == 0 else 2
    except ValidationError as error:
        fields = ", ".join(str(item["loc"][0]) for item in error.errors() if item["loc"])
        print(f"aiw-ru journal: проверьте значения полей {fields}", file=sys.stderr)
    except UnicodeError:
        print("aiw-ru journal: нужен текст в UTF-8", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"aiw-ru journal: {error}", file=sys.stderr)
    return 2
