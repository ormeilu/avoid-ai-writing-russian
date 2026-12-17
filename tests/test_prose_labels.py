"""Подсветка отчёта в склеенных фрагментах прозы и списков."""

import pytest

from aiw_ru import antiplagiat, label_fragments
from aiw_ru.antiplagiat import marked_fragments, marked_spans
from aiw_ru.calibration import ReportInput, import_reports

INTRO = "Утром открыли лодочную станцию."
SHORT = "Дежурный вынес на причал вёсла."
BODY = f"{SHORT} Рыбаки проверили снасти и заняли две лодки у пристани. За камышами уже показался первый катер."
CART = "С берега послышался скрип колёс."
ROAD = f"{CART} По узкой тропе к мосткам катили телегу с ящиками. Грузчики по очереди снимали с неё корзины."
CELLS = "Пять свободных лодок у дальнего причала"
TABLE = "| Флот | Место |\n|---|---|\n| Пять свободных лодок | у дальнего причала |" + "\n| Один катер | в затоне |" * 6


def test_table_does_not_dilute_highlight_or_change_samples() -> None:
    plain = f"{INTRO}\n\n{BODY}\n\n# Дорога\n\n{ROAD}"
    source = f"{INTRO}\n\n{TABLE}\n\n{BODY}\n\n# Дорога\n\n{ROAD}"
    marked = [f"{BODY} Дорога {CART}"]

    first, second = marked_fragments(source, marked)
    samples = label_fragments(source, marked)

    assert (first.coverage, second.coverage) == (20 / 24, 5 / 21)
    assert not first.holds_piece
    assert [sample.y for sample in samples] == [1, 0]
    assert samples == label_fragments(plain, marked)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(f"{INTRO}\n\n{TABLE}\n\n{BODY}", id="таблица"),
        pytest.param(f"{INTRO}\n\n# {CELLS}\n\n{BODY}", id="заголовок"),
        pytest.param(f"{INTRO} `{CELLS}` {BODY}", id="инлайн-код"),
    ],
)
def test_skipped_words_alone_do_not_mark_prose(source: str) -> None:
    assert marked_spans(source, [CELLS])
    (fragment,) = marked_fragments(source, [CELLS])

    assert fragment.coverage == 0
    assert not fragment.holds_piece
    assert label_fragments(source, [CELLS])[0].y == 0


def test_highlight_across_table_counts_only_prose_in_calibration() -> None:
    source = f"{ROAD}\n\n# Причал\n\n{INTRO}\n\n{TABLE}\n\n{BODY}"
    marked = [f"{ROAD} Причал {INTRO} {TABLE} {SHORT}"]
    report = ReportInput(name="станция.md", text=source, marked=marked)

    first, second = marked_fragments(source, marked)
    samples = label_fragments(source, marked)
    imported = import_reports(None, [report], today="2026-12-18")

    assert (first.coverage, second.coverage) == (1, 9 / 24)
    assert [sample.y for sample in samples] == [1, 0]
    assert [sample.y for sample in imported.calibration.samples] == [sample.y for sample in samples]
    assert imported.outcomes[0].positives == 1


def test_short_piece_in_paragraph_after_table_still_marks_fragment() -> None:
    source = f"{INTRO}\n\n{TABLE}\n\n{BODY}"
    (fragment,) = marked_fragments(source, [SHORT])

    assert fragment.coverage == 5 / 24
    assert fragment.holds_piece
    assert label_fragments(source, [SHORT])[0].y == 1


def test_overlapping_edges_and_separate_cells_do_not_add_a_whole_piece() -> None:
    source = f"{INTRO}\n\n{TABLE}\n\n{BODY}\n\n# Дорога\n\n{ROAD}"
    edge = f"За камышами уже показался первый катер. Дорога {CART}"
    marked = [edge, CELLS, f"лодки у пристани. {edge}"]

    first, second = marked_fragments(source, marked)

    assert (first.coverage, second.coverage) == (9 / 24, 5 / 21)
    assert not first.holds_piece
    assert not first.marked


def test_short_list_merged_back_preserves_source_offsets() -> None:
    tail = "В залив пришли первые яхты."
    source = f"\ufeff{BODY} {ROAD}\n\n{TABLE}\n\n- `{CELLS}`\n- {tail}".replace("\n", "\r\n")

    (fragment,) = marked_fragments(source, [tail])
    (original,) = antiplagiat(source).fragments

    assert (fragment.start, fragment.end) == (original.start, original.end) == (1, len(source))
    assert fragment.coverage == 5 / 46
    assert fragment.holds_piece
