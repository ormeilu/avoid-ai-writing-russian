"""Два выдуманных отчёта о сушке образцов. Все части DOCX собираем в каталоге теста."""

import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from aiw_ru import docx, validate

CONTENT_TYPES = """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
    <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
    <Default Extension="png" ContentType="image/png"/>
    <Override PartName="/word/document.xml"
              ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
    </Types>"""
PACKAGE = """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
    <Relationship Id="main" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
                  Target="word/document.xml"/>
    </Relationships>"""

DOCUMENT = """<w:document
    xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"
    xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
    xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
    xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"
    xmlns:o="urn:schemas-microsoft-com:office:office"
    xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
    <w:body>{body}</w:body></w:document>"""

RELATIONS = """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
    <Relationship Id="photo" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
                  Target="media/photo.png"/>
    <Relationship Id="chart" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"
                  Target="https://example.org/plot" TargetMode="External"/>
    </Relationships>"""

FORMULA = """<m:oMath><m:sSub>
    <m:e><m:r><m:t>Тс</m:t></m:r></m:e>
    <m:sub><m:r><m:t>1</m:t></m:r></m:sub>
    </m:sSub></m:oMath>"""

# Одноцветные PNG 1 × 1 для проверки замены рисунка без переименования файла.
PNG_HEADER = "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c49444154"
PNG = bytes.fromhex(PNG_HEADER + "789c63607049030000f200abd157420b0000000049454e44ae426082")
OTHER_PNG = bytes.fromhex(PNG_HEADER + "789c636070f90f00018b01444cd237c20000000049454e44ae426082")

FIGURE = """<w:p><w:r><w:drawing><wp:inline>
    <wp:extent cx="100000" cy="100000"/><wp:docPr id="1" name="Образец"/>
    <a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
    <pic:pic><pic:nvPicPr><pic:cNvPr id="1" name="photo.png"/><pic:cNvPicPr/></pic:nvPicPr>
    <pic:blipFill><a:blip r:embed="photo"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
    <pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="100000" cy="100000"/></a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>
    </a:graphicData></a:graphic></wp:inline></w:drawing></w:r>
    <w:bookmarkStart w:id="0" w:name="fig1"/><w:r><w:t>Рисунок 1</w:t></w:r>
    <w:bookmarkEnd w:id="0"/></w:p>
    <w:p><w:hyperlink w:anchor="fig1"><w:r><w:t>Рис. 1</w:t></w:r></w:hyperlink></w:p>"""


def run(text: str) -> str:
    return f"<w:r><w:t>{text}</w:t></w:r>"


def row(*values: str) -> str:
    cells = "".join(f"<w:tc><w:p>{run(value)}</w:p></w:tc>" for value in values)
    return f"<w:tr>{cells}</w:tr>"


def article(first: str = "18", second: str = "26") -> str:
    heading = row("Образец", "Температура, °C", "Время, мин")
    table = heading + row("А", "60", first) + row("Б", "70", second)
    return f"<w:p>{run('Измерили ')}{FORMULA}{run('.')}</w:p><w:tbl>{table}</w:tbl>{FIGURE}"


def write(path: Path, body: str, *, links: str = RELATIONS, picture: bytes = PNG) -> Path:
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", CONTENT_TYPES)
        archive.writestr("_rels/.rels", PACKAGE)
        archive.writestr("word/document.xml", DOCUMENT.format(body=body))
        archive.writestr("word/_rels/document.xml.rels", links)
        archive.writestr("word/media/photo.png", picture)
    return path


def compare(before: Path, after: Path, capsys: pytest.CaptureFixture[str], *, status: int = 1) -> dict:
    assert docx.main([str(before), str(after), "--json"]) == status
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is (status == 0)
    return report


def test_reading_order_and_half_open_offsets(tmp_path: Path):
    body = article().replace(run("Б"), run("Б") + FORMULA + run("!"))
    path = write(tmp_path / "исходник.docx", body)
    result = docx.read_docx(path)

    assert result.sha256 == sha256(path.read_bytes()).hexdigest()
    assert (
        result.text
        == "Измерили Тс1.\nОбразец\nТемпература, °C\nВремя, мин\nА\n60\n18\nБТс1!\n70\n26\nРисунок 1\nРис. 1"
    )
    assert [block.kind for block in result.blocks] == [
        "paragraph",
        "formula",
        "paragraph",
        *["cell"] * 7,
        "formula",
        "cell",
        "cell",
        "cell",
        "paragraph",
        "paragraph",
    ]
    assert "таблица 1, строка 3, столбец 1" in result.blocks[10].location
    end = 0
    for block in result.blocks:
        assert block.start >= end and result.text[block.start : block.end] == block.text
        end = block.end


def test_prose_run_boundaries_formatting_and_relationship_ids_are_not_content(tmp_path: Path, capsys):
    before = write(tmp_path / "до.docx", article())
    edited = (
        article()
        .replace("Измерили", "Определили")
        .replace("<m:r><m:t>Тс", "<m:r><m:t>Т</m:t></m:r><m:r><w:rPr><w:b/></w:rPr><m:t>с")
        .replace(run("18"), run("1") + run("8"))
        .replace(run("Рис. 1"), run("Рис.") + run(" 1"))
        .replace('r:embed="photo"', 'r:embed="rId9"')
    )
    after = write(
        tmp_path / "после.docx",
        f"<w:p>{run('Условия сушки.')}</w:p>{edited}",
        links=RELATIONS.replace('Id="photo"', 'Id="rId9"'),
    )

    report = compare(before, after, capsys, status=0)
    assert report["changes"] == report["unsupported"] == []
    assert "validate" in report["scope"] and "вёрстк" in report["scope"]


@pytest.mark.parametrize(
    "formula",
    [
        FORMULA.replace(">1<", ">2<"),
        FORMULA.replace("sSub", "sSup").replace("m:sub", "m:sup"),
    ],
)
def test_formula_index_and_structure_are_compared(tmp_path: Path, capsys, formula: str):
    before = write(tmp_path / "до.docx", article())
    after = write(tmp_path / "после.docx", article().replace(FORMULA, formula))

    (change,) = compare(before, after, capsys)["changes"]
    assert change["kind"] == "formula" and "абзац 1" in change["location"]
    assert change["before"] != change["after"]


def test_swapped_drying_times_keep_numbers_but_change_two_cells(tmp_path: Path, capsys):
    before = write(tmp_path / "до.docx", article())
    after = write(tmp_path / "после.docx", article("26", "18"))

    assert compare(before, after, capsys)["changes"] == [
        {"kind": "cell", "location": "таблица 1, строка 2, столбец 3", "before": "18", "after": "26"},
        {"kind": "cell", "location": "таблица 1, строка 3, столбец 3", "before": "26", "after": "18"},
    ]
    assert docx.main([str(before), str(after)]) == 1
    output = capsys.readouterr().out
    assert "Ячейка" in output and "строка 3" in output and "«26» → «18»" in output


def test_unchanged_objects_do_not_cancel_validate_on_a_calculated_number(tmp_path: Path, capsys):
    before = write(tmp_path / "до.docx", article())
    after = write(tmp_path / "после.docx", article() + f"<w:p>{run('Разница составила 8 минут.')}</w:p>")
    compare(before, after, capsys, status=0)
    result = validate(docx.read_docx(before).text, docx.read_docx(after).text, "academic")
    assert any(item.kind == "число" and "8" in item.detail for item in result.violations)


def test_added_cell_removed_formula_and_replaced_image(tmp_path: Path, capsys):
    before = write(tmp_path / "до.docx", article())
    after = write(
        tmp_path / "после.docx",
        article().replace(FORMULA, "").replace("</w:tbl>", row("В") + "</w:tbl>"),
        picture=OTHER_PNG,
    )

    changes = {item["kind"]: item for item in compare(before, after, capsys)["changes"]}
    assert changes["cell"]["before"] is None and changes["cell"]["after"] == "В"
    assert changes["formula"]["after"] is None
    assert "строка 4" in changes["cell"]["location"]
    assert changes["image"]["after"] == sha256(OTHER_PNG).hexdigest()
    assert "table" in changes


def complex_field(instruction: str) -> str:
    return (
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        f"<w:r><w:instrText>{instruction}</w:instrText></w:r>"
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        + run("Рис. 1")
        + '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
    )


@pytest.mark.parametrize(
    "original",
    [
        '<w:hyperlink w:anchor="fig1">' + run("Рис. 1") + "</w:hyperlink>",
        '<w:fldSimple w:instr=" REF fig1 ">' + run("Рис. 1") + "</w:fldSimple>",
        complex_field(" PAGEREF fig1 "),
    ],
)
def test_reference_target_changed_with_same_visible_label(tmp_path: Path, capsys, original: str):
    body = f"<w:p>{original}</w:p>"
    before = write(tmp_path / "до.docx", body)
    after = write(tmp_path / "после.docx", body.replace("fig1", "fig2"))

    (change,) = compare(before, after, capsys)["changes"]
    assert change["kind"] == "link" and "абзац 1" in change["location"]
    assert "fig1" in change["before"] and "fig2" in change["after"]


def test_complex_field_code_may_span_word_runs(tmp_path: Path, capsys):
    original = complex_field(" REF fig1 ")
    split = original.replace("fig1", "fi</w:instrText></w:r><w:r><w:instrText>g1")
    before = write(tmp_path / "до.docx", f"<w:p>{original}</w:p>")
    after = write(tmp_path / "после.docx", f"<w:p>{split}</w:p>")

    assert docx.read_docx(after).text == "Рис. 1"
    assert not compare(before, after, capsys, status=0)["changes"]


def test_hyperlink_resolves_the_target_without_following_it(tmp_path: Path, capsys):
    body = f'<w:p><w:hyperlink r:id="chart">{run("Схема")}</w:hyperlink></w:p>'
    before = write(tmp_path / "до.docx", body)
    after = write(tmp_path / "после.docx", body, links=RELATIONS.replace("/plot", "/other"))

    (change,) = compare(before, after, capsys)["changes"]
    assert "https://example.org/other" in change["after"]


def test_embedded_mathtype_is_reported_even_when_unchanged(tmp_path: Path, capsys):
    body = '<w:tbl><w:tr><w:tc><w:p><w:r><w:object><o:OLEObject ProgID="Equation.DSMT4"/></w:object></w:r></w:p></w:tc></w:tr></w:tbl>'
    before = write(tmp_path / "до.docx", body)
    report = compare(before, before, capsys)
    assert report["changes"] == []
    assert [item["document"] for item in report["unsupported"]] == ["before", "after"]
    assert all("MathType" in item["reason"] and "таблица 1" in item["location"] for item in report["unsupported"])


@pytest.mark.parametrize(
    "content",
    [
        "<broken>",
        "<document/>",
        '<!DOCTYPE x [<!ENTITY x "значение">]>' + DOCUMENT.format(body="&x;"),
        DOCUMENT.format(body="<w:r>" * 140 + "</w:r>" * 140),
    ],
)
def test_invalid_or_unsafe_xml(tmp_path: Path, capsys, content: str):
    path = tmp_path / "ошибка.docx"
    with ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", content)
    with pytest.raises(docx.DocxError):
        docx.read_docx(path)
    assert docx.main([str(path), str(path)]) == 2
    assert "ошибка.docx" in capsys.readouterr().err


def test_size_limit_applies_before_expanding_a_compressed_part(tmp_path: Path, monkeypatch):
    path = write(tmp_path / "слишком большой.docx", run("а" * 10000))
    monkeypatch.setattr(docx, "MAX_XML", 4096)
    with pytest.raises(docx.DocxError, match="размера"):
        docx.read_docx(path)


def test_usage_missing_file_and_non_zip_do_not_raise_system_exit(tmp_path: Path, capsys):
    assert docx.main(["--help"]) == 0
    assert "aiw-ru docx" in capsys.readouterr().out
    for args in ([], ["а"], ["а", "б", "--marked"], ["а", "б", "--json", "--json"]):
        assert docx.main(args) == 2
    path = tmp_path / "файл.docx"
    assert docx.main([str(path), str(path)]) == 2
    path.write_bytes(b"bad")
    assert docx.main([str(path), str(path)]) == 2
    assert "DOCX" in capsys.readouterr().err


def test_table_controls_do_not_hide_cells_or_nested_formulas(tmp_path: Path, capsys):
    wrapped = f"<w:sdt><w:sdtContent><w:tc><w:p>{run('тест')}{FORMULA}</w:p></w:tc></w:sdtContent></w:sdt>"
    body = f"<w:tbl><w:tr>{wrapped}</w:tr></w:tbl>"
    before = write(tmp_path / "до.docx", body)
    after = write(tmp_path / "после.docx", body.replace("тест", "образец"))

    assert docx.read_docx(before).text == "тестТс1"
    (change,) = compare(before, after, capsys)["changes"]
    assert change["kind"] == "cell" and "столбец 1" in change["location"]


@pytest.mark.parametrize("wrapper", ["w:pict", "m:oMath"])
def test_preview_does_not_verify_embedded_equation(tmp_path: Path, capsys, wrapper: str):
    body = f'<w:p><{wrapper}><a:blip r:embed="photo"/><o:OLEObject ProgID="Equation.DSMT4"/></{wrapper}></w:p>'
    path = write(tmp_path / "до.docx", body)
    report = compare(path, path, capsys)
    assert all("MathType" in item["reason"] for item in report["unsupported"])
    assert len(report["unsupported"]) == 2


def test_unresolved_link_and_external_drawing_are_not_checked(tmp_path: Path, capsys):
    body = '<w:p><w:hyperlink r:id="missing"/><w:drawing><a:blip r:link="chart"/></w:drawing></w:p>'
    path = write(tmp_path / "до.docx", body)
    report = compare(path, path, capsys)
    assert {item["kind"] for item in report["unsupported"]} == {"link", "image"}


def test_missing_document_and_duplicate_parts_are_rejected(tmp_path: Path):
    path = tmp_path / "архив.docx"
    with ZipFile(path, "w") as archive:
        archive.writestr("not-a-docx", "text")
    with pytest.raises(docx.DocxError, match="word/document.xml"):
        docx.read_docx(path)

    write(path, article())
    with ZipFile(path, "a") as archive, pytest.warns(UserWarning):
        archive.writestr("word/document.xml", DOCUMENT.format(body=""))
    with pytest.raises(docx.DocxError, match="повторяются"):
        docx.read_docx(path)


def test_changed_operator_in_omml_property_with_unchanged_text(tmp_path: Path, capsys):
    body = (
        '<w:p><m:oMath><m:nary><m:naryPr><m:chr m:val="∑"/></m:naryPr><m:sub/><m:sup/>'
        "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:nary></m:oMath></w:p>"
    )
    before = write(tmp_path / "до.docx", body)
    after = write(tmp_path / "после.docx", body.replace("∑", "∏"))
    assert docx.read_docx(before).text == docx.read_docx(after).text
    (change,) = compare(before, after, capsys)["changes"]
    assert change["kind"] == "formula" and "∏" in change["after"]


@pytest.mark.parametrize("prop", ["gridSpan", "vMerge"])
def test_cell_merge_changes_even_if_text_is_identical(tmp_path: Path, capsys, prop: str):
    body = f"<w:tbl>{row('60', '18')}</w:tbl>"
    value = "2" if prop == "gridSpan" else "restart"
    merged = body.replace("<w:tc>", f'<w:tc><w:tcPr><w:{prop} w:val="{value}"/></w:tcPr>', 1)
    before = write(tmp_path / "до.docx", body)
    after = write(tmp_path / "после.docx", merged)
    (change,) = compare(before, after, capsys)["changes"]
    assert change["kind"] == "cell" and prop in change["after"]


def test_same_reference_field_in_simple_and_complex_form(tmp_path: Path, capsys):
    simple = f'<w:fldSimple w:instr="REF fig1">{run("Рис. 1")}</w:fldSimple>'
    before = write(tmp_path / "до.docx", f"<w:p>{simple}</w:p>")
    after = write(tmp_path / "после.docx", f"<w:p>{complex_field(' REF fig1 ')}</w:p>")
    assert not compare(before, after, capsys, status=0)["changes"]
    write(after, f"<w:p>{simple.replace('Рис. 1', 'Рис. 2')}</w:p>")
    (change,) = compare(before, after, capsys)["changes"]
    assert change["kind"] == "link" and "Рис. 2" in change["after"]
