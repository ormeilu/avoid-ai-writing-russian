"""Локальный журнал проверок на вымышленных редакциях одной работы."""

import hashlib
import json
from pathlib import Path

import pytest

from aiw_ru.journal import main, report_hashes, report_info

BOOK = Path("book.json")
OPENING = "В феврале смотритель обычно меняет линзу фонаря."
MARK = "По утрам смотритель протирает стёкла на верхней площадке."
ORIGINAL = OPENING + "\n\nУтром он моет окна наверху."
SOURCE = OPENING + "\n\n" + MARK
MAP = "--map-from B --map-text B.md --marked heat.txt"


def run(command: str, *, code: int = 0) -> None:
    action, *arguments = command.split()
    assert main([action, str(BOOK), *arguments]) == code


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    Path("A.md").write_text(ORIGINAL, encoding="utf-8")
    Path("B.md").write_text(SOURCE, encoding="utf-8")
    Path("heat.txt").write_text(MARK, encoding="utf-8")
    Path("result.pdf").write_bytes(b"%PDF-1.7 synthetic report")
    run("init beacon A A.md")


def test_branch_rename_reuse_and_export_preserve_exact_file_identity(capsys: pytest.CaptureFixture[str]) -> None:
    run("add B B.md --parent A --branch main")
    run("sent B B.md")
    run("report B --share 24 --date 2026-03-05 --system-version 4 --marked heat.txt")
    run("check B A.md B.md")

    draft = Path("draft.docx")
    draft.write_bytes(b"PK synthetic C")
    Path("C.md").write_text(SOURCE.replace(MARK, "Он моет окна на рассвете."), encoding="utf-8")
    run("add C draft.docx --parent B --branch map --text C.md --converter pandoc-3.1")
    draft.rename("other.docx")
    draft.write_bytes(b"PK synthetic D")
    Path("D.md").write_text(SOURCE.replace("В феврале", "Зимой"), encoding="utf-8")
    run("add D draft.docx --parent B --branch alt --text D.md --converter pandoc-3.1")
    capsys.readouterr()

    run(f"check C A.md C.md {MAP}")
    assert "правка внутри" in capsys.readouterr().out
    run(f"check D A.md D.md {MAP}")
    output = capsys.readouterr().out
    assert "Сохранность A → D проверена" in output
    assert "Карта B → D" in output and "без правки" in output
    run("sent C draft.docx", code=2)
    run("sent D draft.docx")
    run("report D --date 2026-03-06 --share 7.5 --originality 82 --areas 3 --system-version 4 --report result.pdf")
    sent = draft.rename("sent.docx")
    Path("other.docx").rename(draft)
    run("verify D sent.docx")
    run("verify D draft.docx", code=2)
    run("verify C draft.docx")
    run("report C --report result.pdf", code=2)

    Path("export.pdf").write_bytes(b"%PDF-1.7 synthetic D")
    run("add E export.pdf --parent D --branch alt --text D.md --converter pdftotext-24")
    run("verify D export.pdf", code=2)
    run("verify E export.pdf")
    with pytest.raises(ValueError):
        report_hashes(BOOK, "E")
    file_hash, report_hash = report_hashes(BOOK, "D")
    assert file_hash == hashlib.sha256(sent.read_bytes()).hexdigest()
    assert report_hash == hashlib.sha256(Path("result.pdf").read_bytes()).hexdigest()

    raw = BOOK.read_text(encoding="utf-8")
    assert all(value not in raw for value in (OPENING, MARK, "draft.docx", "result.pdf", "synthetic", "D.md"))
    book = json.loads(raw)
    assert book["work"] == "beacon" and book["original"] == "A"
    records = book["revisions"]
    assert records["C"]["parent"] == records["D"]["parent"] == records["D"]["mapFrom"] == "B"
    assert records["D"]["branch"] == "alt" and records["D"]["converter"] == "pandoc-3.1"
    assert records["D"]["textSha256"] == records["E"]["textSha256"]
    assert records["D"]["sha256"] != records["E"]["sha256"]
    assert "report" not in records["C"] and "report" not in records["E"]
    capsys.readouterr()
    run("status")
    output = capsys.readouterr().out
    assert "Последняя проверенная копия — D" in output and "Лучший результат — D" in output
    assert "сводка" in output and "ИИ 7.5 %" in output and "оригинальность 82 %" in output and "областей 3" in output
    assert "Ожидают подтверждения — C, map, docx, подготовлена / E, alt, pdf, подготовлена" in output


def test_preservation_uses_original_even_when_map_source_already_lost_hedge(capsys: pytest.CaptureFixture[str]) -> None:
    Path("B.md").write_text(SOURCE.replace("обычно ", ""), encoding="utf-8")
    Path("D.md").write_text(SOURCE.replace("обычно ", "").replace(MARK, "Он моет окна."), encoding="utf-8")
    Path("heat.txt").write_text(MARK + "\n\nВ сумерках рыбаки зажигают фонари в гавани.", encoding="utf-8")
    run("add B B.md --parent A --branch main")
    run("sent B B.md")
    run("report B --marked heat.txt")
    run("add D D.md --parent B --branch alt")
    run("sent D D.md")
    run("report D --share 0")
    capsys.readouterr()
    run(f"check D A.md D.md {MAP}", code=1)
    run("status")
    output = capsys.readouterr().out
    assert "Сохранность A → D нарушена" in output and "оговорка" in output
    assert "Сопоставлено 1 из 2" in output and "участок 2" in output and "правка внутри" in output
    assert "Последняя проверенная копия — D" in output and "Лучший результат — нет" in output
    assert "обычно" not in BOOK.read_text(encoding="utf-8")


def test_summary_does_not_prove_upload_or_paragraph_color(capsys: pytest.CaptureFixture[str]) -> None:
    run("add B B.md --parent A --branch main")
    run("report B --share 0 --report result.pdf --system domate")
    run("check B A.md B.md")
    run("status")
    output = capsys.readouterr().out
    assert "связь не проверена" in output and "Последняя проверенная копия — нет" in output
    assert "Лучший результат — нет" in output and "Ожидают подтверждения — B" in output
    with pytest.raises(ValueError, match="подтверждённая отправка"):
        report_hashes(BOOK, "B")
    run("sent B B.md")
    run(f"check B A.md B.md {MAP}", code=2)
    assert "по сводке" in capsys.readouterr().err
    with pytest.raises(ValueError, match="другой системе"):
        report_hashes(BOOK, "B", system="antiplagiat")
    pair = report_hashes(BOOK, "B", system="domate")
    run("report B --marked heat.txt")
    run(f"check B A.md B.md {MAP}")
    assert report_hashes(BOOK, "B") == pair
    run("status")
    output = capsys.readouterr().out
    assert "Лучший результат — B" in output and "карта" in output and "ИИ 0 %" in output


def test_status_distinguishes_latest_best_and_pending(capsys: pytest.CaptureFixture[str]) -> None:
    run("add B B.md --parent A --branch main")
    run("add C B.md --parent B --branch retry")
    run("add D B.md --parent C --branch retry")
    for name in "ABCD":
        run(f"sent {name} {name if name == 'A' else 'B'}.md")
        run(f"check {name} A.md {name if name == 'A' else 'B'}.md")
    run("report B --share 10 --system-version 4 --date 2026-04-04")
    run("report A --share 7 --system-version 4 --date 2026-04-03")
    run("report C --share 12 --system-version 3 --date 2026-04-01")
    capsys.readouterr()
    run("status")
    output = capsys.readouterr().out
    assert "Последняя проверенная копия — B" in output
    assert "Лучший результат — A" in output and " / C, retry" in output
    assert "Ожидают подтверждения — D, retry, md, отправлена" in output


def test_wrong_map_or_text_cannot_replace_the_last_check(capsys: pytest.CaptureFixture[str]) -> None:
    run("add B B.md --parent A --branch main")
    run("add C A.md --parent A --branch side")
    run("report B --marked heat.txt")
    run(f"check B A.md B.md {MAP}", code=2)
    assert "нет подтверждения отправки" in capsys.readouterr().err
    run("sent B B.md")
    with pytest.raises(ValueError, match="--report"):
        report_hashes(BOOK, "B")
    saved = BOOK.read_bytes()
    run(f"check C A.md A.md {MAP}", code=2)
    run(f"check B B.md B.md {MAP}", code=2)
    run(f"check B A.md A.md {MAP}", code=2)
    run("check B A.md B.md --map-from B --map-text A.md --marked heat.txt", code=2)
    run("check B A.md B.md --marked heat.txt", code=2)
    Path("heat.txt").write_text(OPENING, encoding="utf-8")
    run(f"check B A.md B.md {MAP}", code=2)
    run("report B --marked heat.txt", code=2)
    assert BOOK.read_bytes() == saved


def test_pdf_map_must_match_document_report_and_revision_on_first_import() -> None:
    Path("B.docx").write_bytes(b"PK synthetic B")
    run("add B B.docx --parent A --branch main --text B.md --converter pandoc-3.1")
    run("sent B B.docx")
    run("report B --system domate --report result.pdf")
    docx, pdf = report_hashes(BOOK, "B", system="domate")
    saved = BOOK.read_bytes()
    for revision, document, report in [("A", docx, pdf), ("B", pdf, pdf), ("B", docx, docx), ("B", docx, pdf)]:
        heat = {
            "revision": revision,
            "annotations": {"docxSha256": document, "pdfSha256": report},
            "fragments": [{"level": 3, "text": MARK}],
        }
        Path("map.json").write_text(json.dumps(heat), encoding="utf-8")
        assert BOOK.read_bytes() == saved
        run("report B --marked map.json", code=0 if (revision, document, report) == ("B", docx, pdf) else 2)
    run("check B A.md B.md --map-from B --map-text B.md --marked map.json")


@pytest.mark.parametrize("first", ["", "--areas 3", "--marked heat.json"])
def test_domate_rejects_an_incomplete_map_in_either_order(first: str, capsys: pytest.CaptureFixture[str]) -> None:
    fragments = [{"level": level, "text": MARK} for level in (1, 2, 3, 3)]
    heat = Path("heat.json")
    heat.write_text(json.dumps(fragments), encoding="utf-8")
    run("sent A A.md")
    if first:
        run(f"report A --system domate --report result.pdf {first}")
    saved = BOOK.read_bytes()
    if first == "--areas 3":
        run("report A --marked heat.json", code=2)
    elif first:
        run("report A --areas 3", code=2)
    else:
        run("report A --system domate --areas 3 --marked heat.json", code=2)
    assert "В сводке 3, на карте 2" in capsys.readouterr().err
    assert BOOK.read_bytes() == saved

    if first == "--areas 3":
        heat.write_text(json.dumps([*fragments, {"level": 3, "text": OPENING}]), encoding="utf-8")
        run("report A --marked heat.json")
    elif first:
        assert report_info(BOOK, "A")[-1] is None
        run("report A --areas 2")
    else:
        run("report A --system domate --report result.pdf --areas 2 --marked heat.json")
    pair = report_hashes(BOOK, "A", system="domate")
    assert report_info(BOOK, "A", system="domate") == (*pair, 3 if first == "--areas 3" else 2)


def test_zero_areas_is_a_known_count_and_only_domate_requires_equal_counts() -> None:
    run("sent A A.md")
    run("report A --system domate --areas 0 --report result.pdf")
    assert report_info(BOOK, "A") == (*report_hashes(BOOK, "A"), 0)
    run("report A --marked heat.txt", code=2)
    Path("empty.txt").touch()
    run("report A --marked empty.txt")
    run("add B B.md --parent A --branch main")
    run("report B --system antiplagiat --areas 3 --marked heat.txt")


def test_legacy_record_without_count_requires_original_map_to_add_areas() -> None:
    run("sent A A.md")
    run("report A --system domate --report result.pdf --marked heat.txt")
    pair = report_hashes(BOOK, "A")
    book = json.loads(BOOK.read_bytes())
    del book["revisions"]["A"]["report"]["markedCount"]
    BOOK.write_text(json.dumps(book), encoding="utf-8")
    assert report_info(BOOK, "A") == (*pair, None)
    run("status")
    run("report A --areas 1", code=2)
    run("report A --areas 2 --marked heat.txt", code=2)
    run("report A --areas 1 --marked heat.txt")
    assert report_info(BOOK, "A") == (*pair, 1)


@pytest.mark.parametrize(
    "command",
    [
        "init new-work A A.md",
        "sent absent A.md",
        "add A B.md --parent A --branch main",
        "add C B.md --parent fake --branch alt",
        "add B result.pdf --parent A --branch main",
        "report A --share nan",
        "report A --share -1",
        "report A --originality 101",
        "report A --areas -1",
        "report A --date 2026-02-31",
        "report A",
        "verify A missing.docx",
        "report A --marked invalid.json",
        "report A --report empty.pdf",
    ],
)
def test_bad_input_leaves_journal_unchanged(command: str) -> None:
    Path("invalid.json").write_text('{"fragments": [{}]}', encoding="utf-8")
    Path("empty.pdf").touch()
    before = BOOK.read_bytes()
    run(command, code=2)
    assert BOOK.read_bytes() == before


def test_help_and_errors_return_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--help"]) == main(["check", "--help"]) == 0
    assert "--map-from" in capsys.readouterr().out
    assert main([]) == main(["bad-command"]) == 2
    BOOK.write_text("{}", encoding="utf-8")
    run("status", code=2)
    assert "формат" in capsys.readouterr().err
