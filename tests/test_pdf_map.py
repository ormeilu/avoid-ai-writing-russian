"""Выдуманная разметка PDF «Думейта» и редакция Word с оглавлением и таблицей."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from aiw_ru import journal, pdf_map
from aiw_ru.antiplagiat import HeatMapError, split_marked
from aiw_ru.cli import main
from aiw_ru.docx import read_docx

HEADING = "Расчёт длины нити для паруса"
FORMULA = "L=a+b"
PARAGRAPH = "Мастер измерил обе кромки и сложил результаты"
CELL = "Катушку синей нити оставили на верстаке"
NEIGHBOR = "Ученица занесла расход хлопка в журнал."
HEADER = "Лист 8\n"


def _docx(path: Path) -> None:
    xml = f"""<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">
      <w:body>
        <w:p><w:r><w:t>{HEADING} ...... 7</w:t></w:r></w:p>
        <w:p><w:r><w:t>{HEADING}</w:t></w:r></w:p>
        <w:p><m:oMath><m:r><m:t>{FORMULA}</m:t></m:r></m:oMath></w:p>
        <w:p><w:r><w:t>{PARAGRAPH}. Остаток ткани свернули.</w:t></w:r></w:p>
        <w:tbl><w:tr>
          <w:tc><w:p><w:r><w:t>{CELL}</w:t></w:r></w:p></w:tc>
          <w:tc><w:p><w:r><w:t>Две штуки</w:t></w:r></w:p></w:tc>
        </w:tr></w:tbl>
        <w:p><w:r><w:t>{NEIGHBOR}</w:t></w:r></w:p>
      </w:body>
    </w:document>"""
    with ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", xml)


@pytest.fixture
def args(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> list[str]:
    docx, pdf, areas = tmp_path / "sail.docx", tmp_path / "map.pdf", tmp_path / "areas.json"
    text = tmp_path / "sail.txt"
    log = str(tmp_path / "log.json")
    _docx(docx)
    text.write_text(read_docx(docx).text, encoding="utf-8")
    # Команда проверяет подпись и отпечаток файла. Видимую подсветку описывает разметчик.
    pdf.write_bytes(b"%PDF-1.7\n% test\n%%EOF")
    assert journal.main(["init", log, "sail", "A", str(docx), "--text", str(text), "--converter", "test-1"]) == 0
    assert journal.main(["sent", log, "A", str(docx)]) == 0
    assert journal.main(["report", log, "A", "--system", "domate", "--report", str(pdf)]) == 0
    capsys.readouterr()

    first = f"{HEADING}\n[[{FORMULA}]]\n{PARAGRAPH}."
    start = first.index("[[")
    end = first.index("]]")
    annotations = {
        "docxSha256": hashlib.sha256(docx.read_bytes()).hexdigest(),
        "pdfSha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "legend": [{"color": "красный", "level": 3, "count": 2}, {"color": "рыжий", "level": 2}],
        "regions": [
            {
                "color": "красный",
                "level": 3,
                "parts": [
                    {
                        "page": 7,
                        "box": [0.1, 0.1, 0.8, 0.6],
                        "verified": True,
                        "text": first,
                        "ignore": [[start, start + 2], [end, end + 2]],
                    }
                ],
            },
            {
                "color": "красный",
                "level": 3,
                "parts": [
                    {"page": 7, "box": [0.1, 0.7, 0.8, 0.9], "verified": True, "text": "Остаток тка-"},
                    {
                        "page": 8,
                        "box": [0, 0, 1, 0.3],
                        "verified": True,
                        "text": HEADER + "ни свернули.\nКатушку си\u00adней нити оста-\nвили на верстаке Две штуки",
                        "ignore": [[0, len(HEADER)]],
                    },
                ],
            },
            {
                "color": "рыжий",
                "level": 2,
                "parts": [{"page": 8, "box": [0, 0.4, 1, 0.5], "verified": True, "text": NEIGHBOR}],
            },
        ],
    }
    areas.write_text(json.dumps(annotations, ensure_ascii=False), encoding="utf-8")
    return [str(docx), str(pdf), str(areas), "--journal", log, "--revision", "A"]


def test_map_preserves_coordinates_and_binds_word_objects(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    source = json.loads(Path(args[2]).read_text(encoding="utf-8"))
    assert main(["pdf-map", *args, "--json"]) == 0
    output = capsys.readouterr().out
    report = json.loads(output)
    assert report["counts"] == {"3": 2, "2": 1}
    assert report["problems"] == []
    assert report["revision"] == "A"
    assert report["annotations"] == source
    first, second, neighbor = report["coverage"]
    assert first["match"]["line"] == 2  # Совпадение в оглавлении отброшено.
    assert [block["kind"] for block in first["objects"]] == ["paragraph", "formula", "paragraph"]
    assert [block["text"] for block in first["objects"]] == [HEADING, FORMULA, PARAGRAPH]
    assert [block["kind"] for block in second["objects"]] == ["paragraph", "cell", "cell"]
    assert [block["text"] for block in second["objects"]] == ["Остаток ткани свернули.", CELL, "Две штуки"]
    assert "столбец 2" in second["objects"][-1]["location"]
    assert neighbor["text"] == NEIGHBOR
    assert report["fragments"][1]["pages"] == [7, 8]
    assert split_marked(output) == [f"{HEADING} {FORMULA} {PARAGRAPH}.", f"Остаток ткани свернули. {CELL} Две штуки"]
    heat = Path(args[2]).with_name("heat.json")
    heat.write_text(output, encoding="utf-8")
    assert main(["journal", "report", args[4], "A", "--marked", str(heat)]) == 0


def test_terminal_shows_addresses_without_manuscript(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert pdf_map.main(args) == 0
    output = capsys.readouterr().out
    assert "3 из 3" in output and "с. 7" in output and "с. 8" in output
    assert "формула" in output and "таблица" in output and "нет числа в сводке" in output
    assert all(text not in output for text in (HEADING, FORMULA, PARAGRAPH, CELL, NEIGHBOR))


@pytest.mark.parametrize(
    ("text", "status"),
    [
        (HEADING, "ambiguous"),
        ("Расчёт длины нити", "short"),
        ("На восходе в море вышли четыре лодки", "missing"),
        (f"{HEADING} Ветер оборвал верёвку на мачте", "partial"),
    ],
)
def test_incomplete_coverage_keeps_unmapped_regions(
    args: list[str], capsys: pytest.CaptureFixture[str], text: str, status: str
) -> None:
    path = Path(args[2])
    data = json.loads(path.read_bytes())
    data["regions"][2]["parts"][0]["text"] = text
    path.write_text(json.dumps(data), encoding="utf-8")
    assert pdf_map.main([*args, "--json"]) == 1
    output = capsys.readouterr().out
    report = json.loads(output)
    unresolved = report["coverage"][2]
    assert unresolved["match"]["status"] == status
    assert "start" not in unresolved["match"] and unresolved["objects"] == []
    assert "fragments" not in report
    with pytest.raises(HeatMapError):
        split_marked(output)


@pytest.mark.parametrize("formula", ["L=a-b", "L=A+b"])
def test_counts_color_visual_boundary_and_formula_discrepancies(
    args: list[str], capsys: pytest.CaptureFixture[str], formula: str
) -> None:
    path = Path(args[2])
    data = json.loads(path.read_bytes())
    data["legend"][0]["count"] = 3
    data["regions"][2]["color"] = "красный"
    data["regions"][1]["parts"][1]["verified"] = False
    first = data["regions"][0]["parts"][0]
    first["text"] = first["text"].replace(FORMULA, formula)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert pdf_map.main([*args, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert "fragments" not in report
    problems = " ".join(report["problems"])
    assert "в сводке 3" in problems and "легенд" in problems and "часть 2" in problems and "различается" in problems
    assert report["coverage"][0]["match"]["status"] == "matched"


def test_region_count_cannot_be_filled_with_duplicate_boxes(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    path = Path(args[2])
    data = json.loads(path.read_bytes())
    data["regions"][1] = data["regions"][0]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert pdf_map.main([*args, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert "fragments" not in report
    problems = " ".join(report["problems"])
    assert "пересекаются" in problems and "прямоугольник" in problems


def test_zero_highlights_requires_explicit_count(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    path = Path(args[2])
    data = json.loads(path.read_bytes())
    data["regions"] = []
    del data["legend"][0]["count"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert pdf_map.main([*args, "--json"]) == 1
    assert "fragments" not in json.loads(capsys.readouterr().out)
    data["legend"][0]["count"] = 0
    path.write_text(json.dumps(data), encoding="utf-8")
    assert pdf_map.main([*args, "--json"]) == 0
    assert split_marked(capsys.readouterr().out) == []


@pytest.mark.parametrize(("areas", "code"), [(2, 0), (3, 1), (0, 1)])
def test_journal_count_applies_even_without_legend_count(
    args: list[str], capsys: pytest.CaptureFixture[str], areas: int, code: int
) -> None:
    assert journal.main(["report", args[4], "A", "--areas", str(areas)]) == 0
    capsys.readouterr()
    path = Path(args[2])
    data = json.loads(path.read_bytes())
    del data["legend"][0]["count"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert main(["pdf-map", *args, "--json"]) == code
    report = json.loads(capsys.readouterr().out)
    assert report["journalAreas"] == areas
    if code:
        assert "fragments" not in report
        assert f"в журнале {areas}, в разметке 2" in " ".join(report["problems"])
    else:
        assert len(report["fragments"]) == 3  # Две красные области и одна соседняя.


@pytest.mark.parametrize("field", ["docxSha256", "pdfSha256", "docx", "pdf", "revision"])
def test_rejects_wrong_files_or_wrong_edition(args: list[str], capsys: pytest.CaptureFixture[str], field: str) -> None:
    path = Path(args[2])
    if field == "revision":
        args[-1] = "B"
    elif field in ("pdf", "docx"):
        with Path(args[0 if field == "docx" else 1]).open("ab") as stream:
            stream.write(b"\n")
    else:
        data = json.loads(path.read_bytes())
        data[field] = "0" * 64
        path.write_text(json.dumps(data), encoding="utf-8")
    assert pdf_map.main([*args, "--json"]) == 2
    output = capsys.readouterr()
    assert not output.out
    assert "журнал" in output.err


@pytest.mark.parametrize(
    ("field", "value"),
    [("box", [0.2, 0, 0.2, 1]), ("box", [0, 0, 1.1, 1]), ("verified", "да"), ("ignore", [[1, 500]]), ("page", 0)],
)
def test_rejects_invalid_parts_without_printing_text(
    args: list[str], capsys: pytest.CaptureFixture[str], field: str, value: object
) -> None:
    path = Path(args[2])
    data = json.loads(path.read_bytes())
    data["regions"][0]["parts"][0][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    assert pdf_map.main(args) == 2
    output = capsys.readouterr()
    assert field in output.err and HEADING not in output.err


def test_help_and_usage_return_codes(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["pdf-map", "--help"]) == 0
    assert "подсветку" in capsys.readouterr().out
    assert pdf_map.main(["--unknown"]) == 2
    assert "--revision" in capsys.readouterr().err
