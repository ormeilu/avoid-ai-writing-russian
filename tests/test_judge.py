"""Разметка из отчёта (тепловая карта, многоабзацные куски), калибровка по системам и слепой судья."""

import json
import math
import re
from collections.abc import Callable

import pytest

from aiw_ru import DEFAULT_MODEL, antiplagiat
from aiw_ru.antiplagiat import (
    Calibration,
    CalibrationFile,
    HeatMapError,
    Sample,
    empty_calibration_file,
    marked_fragments,
    marked_from_heatmap,
)
from aiw_ru.judge import PROMPT, PROMPT_VERSION, auc, judge_fragments, judge_prompt, judge_score, parse_answer

Read = Callable[[str], str]


@pytest.fixture
def doc(read_fixture: Read) -> str:
    """Человеческий и ИИ-текст в жанре ВАК подряд: пять фрагментов."""
    return f"{read_fixture('corpus/human/vak.md')}\n\n{read_fixture('corpus/ai/vak.md')}"


def fragments(text: str) -> list[str]:
    """Тексты фрагментов antiplagiat: три человеческих, затем два ИИ (последний — два абзаца)."""
    return [text[f.start : f.end] for f in antiplagiat(text).fragments]


# ─── тепловая карта ─────────────────────────────────────────────────────


def test_heatmap_list_and_object_red_only():
    """тепловая карта: список или объект с fragments, берутся только красные"""
    frs = [{"level": 3, "text": "красный"}, {"level": 2, "text": "оранжевый"}, {"level": 1, "text": "жёлтый"}]
    assert marked_from_heatmap(json.dumps(frs)) == ["красный"]
    assert marked_from_heatmap(json.dumps({"share": 0.38, "fragments": frs})) == ["красный"]
    assert marked_from_heatmap(json.dumps(frs), min_level=2) == ["красный", "оранжевый"]


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param("Обычный текст из отчёта.\n\nВторой кусок.", id="текст"),
        pytest.param("[не json", id="скобка и текст"),
        pytest.param("[1] Кладовщик сверил остатки с накладной и нашёл две лишние коробки.", id="ссылка в начале"),
        pytest.param("", id="пустой файл"),
    ],
)
def test_heatmap_not_recognized(raw: str):
    """не разбирается как JSON — None, файл читается как текст, как до проверки формата карты"""
    assert marked_from_heatmap(raw) is None


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param("[]", id="пустой список"),
        pytest.param('{"share": 0, "fragments": []}', id="объект без фрагментов"),
        pytest.param('  \n[{"level": 2, "text": "оранжевый", "pages": [1, 2]}]', id="только оранжевый"),
    ],
)
def test_heatmap_without_red_is_empty(raw: str):
    """карта без красных фрагментов — пустая разметка: отчёт без подсветки ИИ"""
    assert marked_from_heatmap(raw) == []


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        pytest.param('[{"level": 3, "text": "обрыв', "повреждён JSON", id="оборванный JSON"),
        pytest.param('{"fragments": [}', "повреждён JSON", id="лишняя скобка"),
        pytest.param('[{"level": 3, "text": " "}]', "нет текста подсветки", id="пустой красный фрагмент"),
        pytest.param(
            '[{"level": "bad", "text": "т"}]', 'фрагмент 1: level — 1, 2 или 3, а не "bad"', id="level словом"
        ),
        pytest.param('{"share":0.21,"fragments":[]}', "нет фрагментов уровня 3", id="пропали все участки"),
        pytest.param(
            '{"share":0.21,"fragments":[{"level":2,"text":"Птицы сели на ограду у ворот."}]}',
            "нет фрагментов уровня 3",
            id="остались только оранжевые",
        ),
        pytest.param('[{"level":true,"text":"Запись."}]', "level — 1, 2 или 3", id="логический уровень"),
        pytest.param('{"share":false,"fragments":[]}', "share —", id="логическая доля"),
        pytest.param('{"share":"ошибка","fragments":[]}', "share —", id="доля не число"),
        pytest.param('[{"level": 4, "text": "т"}]', "фрагмент 1: level — 1, 2 или 3, а не 4", id="level больше 3"),
        pytest.param('[{"level": 0, "text": "т"}]', "фрагмент 1: level — 1, 2 или 3, а не 0", id="level 0"),
        pytest.param('[{"level": 2.5, "text": "т"}]', "фрагмент 1: level — 1, 2 или 3, а не 2.5", id="level дробный"),
        pytest.param('[{"level": 3, "text": "т"}, {"text": "т"}]', "фрагмент 2: нет поля level", id="без уровня"),
        pytest.param('[{"level": 3}]', "фрагмент 1: нет поля text", id="без текста"),
        pytest.param('[{"level": 3, "text": 5}]', "фрагмент 1: text — строка, а не 5", id="text число"),
        pytest.param('[{"level": 3, "text": "т", "pages": "1"}]', "фрагмент 1: pages", id="pages строкой"),
        pytest.param('["красный"]', 'фрагмент 1: не объект {"level", "text"}, а "красный"', id="строка"),
        pytest.param("[1]", "фрагмент 1: не объект", id="число вместо объекта"),
        pytest.param('{"share": 0.4}', "нет списка fragments", id="объект без fragments"),
        pytest.param('{"fragments": "текст"}', "нет списка fragments", id="fragments не список"),
    ],
)
def test_heatmap_broken_raises(raw: str, reason: str):
    """разобранный JSON, который не проходит формат тепловой карты, — ошибка с причиной, а не текстовая разметка"""
    with pytest.raises(HeatMapError, match=re.escape(reason)):
        marked_from_heatmap(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param('[{"level": "3", "text": "красный"}]', ["красный"], id="уровень строкой"),
        pytest.param('[{"level": 3.0, "text": "красный"}]', ["красный"], id="уровень 3.0"),
        pytest.param('[{"level": 3, "text": "красный", "pages": ["2"]}]', ["красный"], id="страница строкой"),
        pytest.param(
            '{"share": 0.38, "fragments": [{"level": 3, "pages": [1, 2], "text": "красный"}], "extra": 1}',
            ["красный"],
            id="лишнее поле",
        ),
    ],
)
def test_heatmap_lenient_types_still_read(raw: str, expected: list[str]):
    """что читалось до проверки формата карты, читается и теперь: числа строкой, 3.0, лишние поля"""
    assert marked_from_heatmap(raw) == expected


def test_heatmap_error_shows_long_value_shortened():
    """длинное неверное значение в сообщении обрезается"""
    with pytest.raises(HeatMapError) as error:
        marked_from_heatmap(json.dumps([{"level": "x" * 200, "text": "т"}]))
    assert len(str(error.value)) < 120
    assert str(error.value).endswith("…")


# ─── сопоставление с документом ─────────────────────────────────────────


def test_piece_spanning_paragraphs_marks_all_of_them(doc: str):
    """кусок через несколько абзацев подсвечивает каждый, а не только первый"""
    marks = marked_fragments(doc, [" ".join(fragments(doc)[-2:])])
    assert [m.marked for m in marks] == [False, False, False, True, True]
    assert marks[-1].coverage == 1


def test_piece_inside_paragraph_marks_it(doc: str):
    """короткая подсветка внутри абзаца засчитывает абзац, как подсветка предложениями в «Антиплагиате»"""
    sentence = fragments(doc)[-1].split(". ")[1]
    marks = marked_fragments(doc, [sentence])
    assert [m.marked for m in marks] == [False, False, False, False, True]
    assert marks[-1].holds_piece
    assert 0 < marks[-1].coverage < 0.5


def test_pdf_text_layer_differences_do_not_matter(doc: str):
    """переносы строк, ё, регистр и знаки из текстового слоя PDF не мешают найти кусок"""
    p = fragments(doc)[-1]
    copied = p.replace(" ", "\n", 3).replace("е", "ё", 1).upper().replace(",", " ,")
    assert marked_fragments(doc, [copied])[-1].coverage == 1


def test_piece_starting_with_heading_skips_table_of_contents():
    """кусок с заголовком раздела в начале ищется в самом разделе, а не в оглавлении"""
    from aiw_ru.antiplagiat import marked_spans

    toc = "Содержание\n\n1 Учёт товаров на складе 6\n\n2 Камеры и датчики веса на полках 9\n\n"
    intro = (
        "Введение\n\nНа складе электроники за смену проходит несколько тысяч коробок, и каждую нужно найти, "
        "взвесить и поставить на своё место. Ошибки копятся незаметно: коробку кладут на соседнюю полку, путают "
        "похожие артикулы, забывают отметить возврат. До плановой инвентаризации такие расхождения обычно не "
        "видны, а после неё их уже трудно объяснить.\n\n"
    )
    body = (
        "2 Камеры и датчики веса на полках\n\nКамеры над проходами и весы под полками дают два независимых "
        "источника данных об остатках, и расхождение между ними сразу показывает, где искать ошибку."
    )
    doc = toc + intro + body
    ((a, _),) = marked_spans(doc, [body.replace("\n\n", " ")])
    assert a == doc.index(body)


def test_short_pieces_ignored(doc: str):
    """куски короче пяти слов не ищутся"""
    assert not any(m.marked for m in marked_fragments(doc, ["В работе рассмотрены"]))


def test_heatmap_drives_calibration_labels(doc: str):
    """красный фрагмент тепловой карты размечает фрагменты для калибровки"""
    from aiw_ru import label_fragments

    heat = json.dumps([{"level": 3, "text": fragments(doc)[-1]}, {"level": 2, "text": fragments(doc)[0]}])
    marked = marked_from_heatmap(heat)
    assert marked is not None
    assert [s.y for s in label_fragments(doc, marked)] == [0, 0, 0, 0, 1]


# ─── калибровка по системам ─────────────────────────────────────────────


def test_old_file_is_antiplagiat_calibration():
    """файл без systems — калибровка «Антиплагиата», «Думейта» в нём нет"""
    old = CalibrationFile.model_validate_json(
        json.dumps({"version": 1, "model": DEFAULT_MODEL.to_dict(), "samples": [{"f": [0.1] * 7, "y": 1}]})
    )
    cal = old.get("antiplagiat")
    assert cal is not None and len(cal.samples) == 1
    assert old.get("domate") is None


def test_systems_are_kept_apart():
    """калибровки систем не затирают друг друга"""
    model = DEFAULT_MODEL.model_copy(update={"threshold": 0.4})
    domate = Calibration(model=model, samples=[Sample(f=[0.0] * 7, y=0)])
    file = empty_calibration_file().put("domate", domate)
    assert file.get("antiplagiat") is None
    got = file.get("domate")
    assert got is not None and got.model.threshold == 0.4

    both = file.put("antiplagiat", Calibration(model=DEFAULT_MODEL, samples=[Sample(f=[1.0] * 7, y=1)]))
    data = json.loads(json.dumps(both.to_dict()))
    assert data["version"] == 1 and len(data["samples"]) == 1
    assert data["systems"]["domate"]["model"]["threshold"] == 0.4


def test_report_names_system(doc: str):
    """отчёт antiplagiat называет систему"""
    assert antiplagiat(doc).system == "antiplagiat"
    assert antiplagiat(doc, system="domate").to_dict()["system"] == "domate"


# ─── слепой судья ───────────────────────────────────────────────────────


def test_prompt_numbers_fragments_like_antiplagiat(doc: str):
    """задание нумерует те же фрагменты, что и antiplagiat, и не оставляет заглушек"""
    frs = judge_fragments(doc)
    assert [f.n for f in frs] == [1, 2, 3, 4, 5]
    assert [f.line for f in frs] == [f.line for f in antiplagiat(doc).fragments]
    prompt = judge_prompt(doc)
    assert prompt.startswith(PROMPT.split("\n", 1)[0])
    assert "[P1]…[P5]" in prompt and "\n[P5]\n" in prompt and "\nP5 ...\n" in prompt
    assert "{count}" not in prompt and "{fragments}" not in prompt


def test_parse_answer_formats():
    """ответ судьи читается в разных оформлениях, повтор номера берёт первый ответ"""
    answer = "P1 high шаблон\n**P2** — Medium: гладко\nP3: low\n- P4 none\nP1 none повтор\nP5 unknown\nвывод: high"
    assert parse_answer(answer) == {1: 3, 2: 2, 3: 1, 4: 0}


def test_auc():
    """ROC AUC с ничьими пополам; без одного из классов — nan"""
    assert auc([3, 2, 1, 0], [True, True, False, False]) == 1
    assert auc([1, 1], [True, False]) == 0.5
    assert math.isnan(auc([1, 2], [True, True]))


def test_score_means_agreement_and_auc(doc: str):
    """сводка: средний уровень, пропуски, совпадение прогонов, AUC против разметки"""
    runs = ["P1 none\nP2 none\nP3 low\nP4 high\nP5 medium", "P1 none\nP2 low\nP3 none\nP4 medium"]
    r = judge_score(doc, runs, marked=[" ".join(fragments(doc)[-2:])])
    assert r.runs == 2
    assert [f.mean for f in r.fragments] == [0, 0.5, 0.5, 2.5, 2]
    assert r.fragments[4].levels == [2, None]
    assert r.missing == []
    assert r.agreement == 0.2
    assert r.auc == 1
    assert r.detector_auc is not None
    words = [f.words for f in r.fragments]
    assert r.share_medium == round(sum(words[3:]) * 100 / sum(words), 1)


def test_score_without_marked_and_missing(doc: str):
    """без разметки AUC нет; фрагмент без ответа попадает в missing"""
    r = judge_score(doc, ["P1 none\nP2 low"])
    assert r.auc is None and r.detector_auc is None and r.agreement is None
    assert r.missing == [3, 4, 5]


# ─── проверяемость судьи ────────────────────────────────────────────────


def test_prompt_levels_are_ordinal():
    """шкала судьи порядковая: без неизмеренных частот вроде «менее 1 % человеческих текстов»"""
    assert "%" not in PROMPT
    assert PROMPT_VERSION == 2


def test_prompt_json_names_version_and_document(doc: str):
    """задание в JSON несёт версию задания и отпечаток документа"""
    from aiw_ru.calibration import doc_fingerprint

    report = judge_score(doc, ["P1 none"])
    assert (report.prompt_version, report.document_hash) == (PROMPT_VERSION, doc_fingerprint(doc))
    assert judge_score(doc + "\n\nДописанный абзац.", ["P1 none"]).document_hash != report.document_hash


def test_run_reports_coverage_extra_and_duplicates(doc: str):
    """покрытие ответа, лишние номера, повторы и повторы с разными уровнями видны в сводке"""
    count = len(fragments(doc))
    answer = "# model: свежий агент\n# temperature: 0\nP1 high\nP1 low\nP2 none\nP2 none\nP99 medium\n"
    report = judge_score(doc, [answer])
    assert report.coverage == [round(2 / count, 3)]
    assert report.extra == [[99]]
    assert report.duplicates == [[1, 2]]
    assert report.conflicts == [[1]]
    assert report.run_meta == [{"model": "свежий агент", "temperature": "0"}]
    assert report.fragments[0].levels == [3], "повтор номера берёт первый ответ, как раньше"


def test_disagreements_between_runs(doc: str):
    """фрагменты, где прогоны разошлись на два уровня и больше, перечислены отдельно"""
    report = judge_score(doc, ["P1 none\nP2 low\nP3 high", "P1 high\nP2 medium\nP3 high"])
    assert report.disagreements == [1]


def test_clean_runs_have_no_problems(doc: str):
    """полные ответы без повторов: всё покрыто, лишнего и разногласий нет"""
    answer = "\n".join(f"P{n} none" for n in range(1, len(fragments(doc)) + 1))
    report = judge_score(doc, [answer, answer])
    assert report.coverage == [1.0, 1.0]
    assert (report.extra, report.duplicates, report.conflicts, report.disagreements) == (
        [[], []],
        [[], []],
        [[], []],
        [],
    )
    assert report.run_meta == [{}, {}]
