"""Оценка по фрагментам в духе модулей поиска сгенерированного текста «Антиплагиата» и «Думейта».

Настоящие классификаторы закрыты, поэтому здесь приближение: каждый фрагмент
(абзац или склейка коротких абзацев) описывается набором интерпретируемых
признаков, логистическая модель переводит их в вероятность, а доля ИИ-текста
считается как доля знаков во фрагментах выше порога — так же выглядит итог в
отчёте системы.

Веса по умолчанию подобраны вручную. Команда `calibrate` дообучает их на
фрагментах, которые система реально подсветила в ваших отчётах; у каждой системы
своя калибровка.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Annotated, Literal

from pydantic import AliasChoices, Field, ValidationError

from aiw_ru.compat import fixed, jsre, num_str, to_fixed, total, trim
from aiw_ru.detect import WEIGHTS, Internals, analyze_internal
from aiw_ru.markdown import mask_regions, protected_blocks
from aiw_ru.text import PLAIN_SPACES, cv, line_col, mattr, mean, plural, sentences, words
from aiw_ru.types import ContextMode, Issue, Light, Record

FEATURE_NAMES: tuple[str, ...] = (
    "плотность примет",
    "однообразие длины предложений",
    "типичная длина предложения",
    "канцелярит",
    "бедная пунктуация",
    "однообразные начала предложений",
    "бедный словарь",
)


System = Literal["antiplagiat", "domate"]

# Системы проверки, под которые калибруется оценка: название и родительный падеж для подсказок.
SYSTEMS: dict[System, tuple[str, str]] = {
    "antiplagiat": ("«Антиплагиат»", "«Антиплагиата»"),
    "domate": ("«Думейт»", "«Думейта»"),
}


# Конечное число: NaN и бесконечность в калибровке ломают логит и выбор порога.
Finite = Annotated[float, Field(allow_inf_nan=False)]


class Model(Record):
    """Логистическая модель фрагмента: свободный член, по весу на признак и порог вероятности.

    Файл калибровки проверяется до расчёта: числа конечные, весов столько же, сколько признаков,
    порог строго между 0 и 1.
    """

    bias: Finite
    weights: list[Finite] = Field(min_length=len(FEATURE_NAMES), max_length=len(FEATURE_NAMES))
    threshold: Finite = Field(gt=0, lt=1)


DEFAULT_MODEL = Model(bias=-4.4, weights=[1.1, 2.6, 1.4, 0.35, 1.2, 1.3, 1.6], threshold=0.5)


# Ширина жёлтой зоны под порогом. Фрагмент в ней переходит порог от правки соседнего предложения
# и между замерами, поэтому правка по карте детектора берёт и его, а цель правки — зелёная зона.
YELLOW_BAND = 0.1

Zone = Literal["red", "yellow", "green"]


def zone_of(probability: float, threshold: float) -> Zone:
    """Цвет фрагмента на карте детектора: красный — выше порога, жёлтый — в YELLOW_BAND под ним."""
    if probability >= threshold:
        return "red"
    return "yellow" if probability >= threshold - YELLOW_BAND else "green"


def green_below(threshold: float) -> float:
    """Верх зелёной зоны: до этой вероятности правка по карте детектора доводит фрагмент."""
    return max(threshold - YELLOW_BAND, 0.01)


class FragmentMeasures(Record):
    """Замеры фрагмента, из которых считаются признаки."""

    sentences: int
    mean_length: float
    length_cv: float
    lengths: list[int]
    # Первые слова, с которых начинается больше одного предложения, и сколько раз.
    repeated_openers: dict[str, int]
    # Предложения с точкой с запятой, двоеточием, скобками, ! ? … или тире.
    rare_punctuation: int
    # MATTR по окну 50 слов; None, если слов меньше 30.
    mattr: float | None
    # Суммарный вес примет (без советов по стилю) и сами приметы.
    signal: float
    markers: list[str]
    # Находки канцелярита.
    clerical: list[str]


class Contribution(Record):
    """Вклад признака в логит фрагмента и цель, при которой фрагмент уходит в зелёную зону."""

    feature: str
    value: float
    weight: float
    contribution: float
    # Замер, от которого зависит признак: «средняя длина 19,3 слова».
    now: str
    # Значение признака, при котором фрагмент уходит в зелёную зону, если менять только этот признак.
    # Если одного признака мало (enough = False), это пол, докуда признак ведут цели (`_floors`); у
    # признака, который правка не сдвигает (словарь фрагмента короче 30 слов), пол равен значению.
    goal: float
    enough: bool
    # Цель в замерах, если менять только этот признак: «средняя длина не больше 12 или не меньше
    # 26 слов». Пусто, если одного признака мало, и у зелёного фрагмента.
    target: str
    # Сколько предложений должно стать в абзаце из одного-двух предложений, чтобы цель однообразия
    # сработала: деление сдвигает и среднюю длину, и пунктуацию, goal — однообразие после деления.
    # None, если делить не нужно или деление не помогает.
    split_into: int | None = None


class Explanation(Record):
    """Что тянет фрагмент вверх (`antiplagiat --explain`)."""

    logit: float
    # Верх зелёной зоны: порог минус YELLOW_BAND.
    target_probability: float
    measures: FragmentMeasures
    # Признаки с положительным вкладом, по убыванию вклада.
    contributions: list[Contribution]
    # Цели нескольких признаков сразу, если одного мало; пусто у зелёного фрагмента.
    plan: list[str]
    # План уводит фрагмент в зелёную зону; False, если не хватает даже всех признаков на их полу
    # (`_floors`), а у абзаца из одного-двух предложений — и деления на три предложения и больше.
    reachable: bool


class Fragment(Record):
    start: int
    end: int
    line: int
    end_line: int
    words: int
    features: list[float]
    probability: float
    ai: bool
    reasons: list[str]
    preview: str
    zone: Zone = "green"
    explain: Explanation | None = None


class AntiplagiatReport(Record):
    # Доля знаков текста во фрагментах, помеченных как ИИ, 0–100.
    ai_share: float
    fragments: list[Fragment]
    suspicious: bool
    suspicious_reasons: list[str]
    # Светофор символов и следов чата, как у scan.
    light: Light
    model: Literal["default", "calibrated"]
    # Что за число вероятность фрагмента: эвристика с весами, подобранными вручную, или логистическая
    # модель, подогнанная под отчёты пользователя. Ни то ни другое не проверено как вероятность на
    # независимых данных (Brier, надёжность по диапазонам).
    score_kind: Literal["heuristic", "fitted-to-reports"] = "heuristic"
    threshold: float
    # Система, под которую калибровалась модель (`--system`).
    system: System = "antiplagiat"
    # Вероятность фрагмента, у которого из признаков только типичная длина предложения (около 19
    # слов): куда модель ставит ровную научную прозу. Рядом с порогом такие фрагменты переходят
    # его от правки пары слов.
    typical_prose: float = 0


MIN_FRAGMENT_WORDS = 40
# Признаки ровной научной прозы: средняя длина предложения около 19 слов, остальные признаки нулевые.
TYPICAL_PROSE = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
RARE_PUNCT_RE = jsre("[;:()!?…]|\\s—\\s")
SPACES_RE = jsre("\\s+", "g")


def _sigmoid(z: float) -> float:
    """Логистическая функция без переполнения: exp берётся только от неположительного числа."""
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1 + exp_z)


def predict(model: Model, f: list[float]) -> float:
    logit = model.bias
    for i, value in enumerate(f):
        logit += (model.weights[i] if i < len(model.weights) else 0) * value
    return _sigmoid(logit)


@dataclass(slots=True)
class _Measures:
    """Сырые замеры фрагмента; признаки считаются из них."""

    word_count: int
    lengths: list[int]
    first_words: list[str]
    rare: int
    signal: float
    markers: list[str]
    clerical: list[str]
    # MATTR; None, если слов меньше 30 и признак берёт значение по умолчанию.
    diversity: float | None


# Средняя длина предложения, на которой признак «типичная длина» равен 1, и его ширина.
TYPICAL_LENGTH = 19
TYPICAL_WIDTH = 7
# При таком разбросе длин (cv) признак «однообразие» равен нулю.
VARIED_CV = 0.6
# Доля предложений с редкой пунктуацией, при которой признак «бедная пунктуация» равен нулю.
RARE_SHARE = 0.5
# MATTR, начиная с которого словарь не считается бедным, и ширина перехода.
RICH_MATTR = 0.85
MATTR_SPAN = 0.2
# Номера признаков в FEATURE_NAMES, которые меняет деление абзаца на предложения.
UNIFORMITY, TYPICAL, PUNCTUATION = 1, 2, 4
# Номер признака «бедный словарь»: у фрагмента короче 30 слов он постоянный (`_floor`).
VOCABULARY = 6


def _measure(text: str, fragment_issues: list[Issue]) -> _Measures:
    text_words = words(text)
    fragment_sentences = [sentence for sentence in sentences(text) if sentence.words >= 2]
    signal_issues = [issue for issue in fragment_issues if not issue.style_only]
    # Признак «канцелярит» и веса калибровок подобраны под канцелярит и многословие; жаргон тоже
    # совет по стилю (style_only), но в этот признак не идёт.
    clerical_issues = [issue for issue in fragment_issues if issue.style_only and issue.type != "jargon"]
    return _Measures(
        word_count=max(len(text_words), 1),
        lengths=[sentence.words for sentence in fragment_sentences],
        first_words=[(words(sentence.text) or [""])[0].lower() for sentence in fragment_sentences],
        rare=sum(1 for sentence in fragment_sentences if RARE_PUNCT_RE.search(sentence.text)),
        signal=total(WEIGHTS.get(issue.type, 1) for issue in signal_issues),
        markers=[issue.text for issue in signal_issues],
        clerical=[issue.text for issue in clerical_issues],
        diversity=mattr(text_words, min(50, len(text_words))) if len(text_words) >= 30 else None,
    )


def _typical(mean_length: float) -> float:
    """Признак «типичная длина»: 1 при средней длине TYPICAL_LENGTH слов, к краям спадает."""
    return math.exp(-(((mean_length - TYPICAL_LENGTH) / TYPICAL_WIDTH) ** 2))


def _poor_punctuation(rare: int, sentence_count: int) -> float:
    """Признак «бедная пунктуация»: 0, когда редкие знаки стоят хотя бы в доле RARE_SHARE предложений."""
    return max(0, 1 - rare / sentence_count / RARE_SHARE)


def _features(measures: _Measures) -> list[float]:
    lengths = measures.lengths
    density = min(4, measures.signal * 100 / measures.word_count / 3)
    uniformity = max(0, 1 - cv(lengths) / VARIED_CV) if len(lengths) >= 3 else 0.3
    typical = _typical(mean(lengths)) if lengths else 0
    clerical = min(3, len(measures.clerical) * 100 / measures.word_count / 2)
    poor_punct = _poor_punctuation(measures.rare, len(lengths)) if len(lengths) >= 3 else 0.3
    first_words = measures.first_words
    opener_repeat = 1 - len(set(first_words)) / len(first_words) if len(first_words) >= 3 else 0
    diversity = 0.8 if measures.diversity is None else measures.diversity
    poor_vocab = max(0, min(1, (RICH_MATTR - diversity) / MATTR_SPAN))
    return [density, uniformity, typical, clerical, poor_punct, opener_repeat, poor_vocab]


def features_for(text: str, fragment_issues: list[Issue]) -> list[float]:
    return _features(_measure(text, fragment_issues))


def _logit(probability: float) -> float:
    return math.log(probability / (1 - probability))


def _num(value: float, digits: int = 2) -> str:
    """Число для подсказки: десятичная запятая, без лишних нулей."""
    return num_str(float(to_fixed(value, digits))).replace(".", ",")


def _quoted(items: list[str], limit: int = 4) -> str:
    unique = list(dict.fromkeys(item.strip() for item in items if item.strip()))
    shown = ", ".join(f"«{item}»" for item in unique[:limit])
    return f"{shown} и ещё {len(unique) - limit}" if len(unique) > limit else shown


def _words(value: float) -> str:
    """«15,3 слова» при дробном числе, «13 слов» при целом."""
    text = _num(value, 1)
    return f"{text} слова" if "," in text else plural(int(text), "слово", "слова", "слов")


def typical_window(goal: float) -> str:
    """Средняя длина, при которой признак «типичная длина» не больше goal."""
    spread = TYPICAL_WIDTH * math.sqrt(-math.log(goal))
    low, high = math.floor(TYPICAL_LENGTH - spread), math.ceil(TYPICAL_LENGTH + spread)
    if low < 3:
        return f"средняя длина не меньше {high} слов"
    return f"средняя длина не больше {low} или не меньше {high} слов"


def _now(k: int, measures: _Measures) -> str:
    """Замер, от которого зависит признак k."""
    lengths = measures.lengths
    if k == 0:
        return f"приметы {_quoted(measures.markers)}, вес {_num(measures.signal)}"
    if k == 1:
        if len(lengths) < 3:
            return "меньше трёх предложений, признак постоянный"
        shown = ", ".join(map(str, lengths[:12])) + (", …" if len(lengths) > 12 else "")
        return f"cv длин {_num(cv(lengths))} ({shown} слов)"
    if k == 2:
        return f"средняя длина {_words(mean(lengths))}"
    if k == 3:
        return f"канцелярит {_quoted(measures.clerical)}"
    if k == 4:
        if len(lengths) < 3:
            return "меньше трёх предложений, признак постоянный"
        return f"предложений с ; : ( ) ! ? … или тире: {measures.rare} из {len(lengths)}"
    if k == 5:
        repeated = Counter(measures.first_words)
        return "начала повторяются: " + ", ".join(
            f"«{word}» ×{count}" for word, count in repeated.most_common() if count > 1
        )
    if measures.diversity is None:
        return "меньше 30 слов, признак постоянный"
    return f"MATTR {_num(measures.diversity)}"


def _target(k: int, measures: _Measures, goal: float, sentence_count: int | None = None) -> str:
    """Цель в замерах: при ней признак k не больше goal.

    sentence_count — число предложений, если абзац уже разделён по совету (`_splits`); у однообразия
    и пунктуации абзаца из одного-двух предложений без деления цели нет, их ведёт `_splits`. У словаря
    фрагмента короче 30 слов цели нет: `_floor` держит его на месте."""
    sentence_count = sentence_count or len(measures.lengths)
    if k == 0:
        allowed = goal * 3 * measures.word_count / 100
        return "убери приметы" if allowed < 0.5 else f"вес примет не больше {_num(allowed, 1)}"
    if k == 1:
        need = math.ceil(VARIED_CV * (1 - goal) * 100) / 100
        return f"cv длин от {_num(need)}"
    if k == 2:
        if sentence_count < 3:
            # Среднюю длину двух предложений поднимает только слияние, а опускает деление (`_splits`).
            return f"слей предложения в одно: средняя длина станет {_words(sum(measures.lengths))}"
        return typical_window(goal)
    if k == 3:
        allowed_count = math.floor(goal * 2 * measures.word_count / 100)
        return "убери канцелярит" if allowed_count == 0 else f"канцелярита не больше {allowed_count}"
    if k == 4:
        need = math.ceil(RARE_SHARE * (1 - goal) * sentence_count)
        return f"предложений с ; : ( ) или тире не меньше {need} из {sentence_count}"
    if k == 5:
        allowed_repeats = math.floor(goal * sentence_count + 1e-9)
        return "все начала разные" if allowed_repeats == 0 else f"повторов начал не больше {allowed_repeats}"
    need = math.ceil((RICH_MATTR - MATTR_SPAN * goal) * 100) / 100
    return f"MATTR от {_num(need)}"


# Признак «типичная длина» не бывает нулём: дальше этого значения цель его не ведёт
# (средняя длина не больше 8 или не меньше 30 слов).
TYPICAL_FLOOR = 0.1


# Средняя длина предложения, короче которой деление абзаца не советуется: на ней «типичная длина»
# опускается до TYPICAL_FLOOR (около 8 слов), дальше цели длину не ведут.
SPLIT_FLOOR_LENGTH = TYPICAL_LENGTH - TYPICAL_WIDTH * math.sqrt(-math.log(TYPICAL_FLOOR))


# Наименьшее снижение логита, ради которого признак попадает в план правки.
PLAN_MIN_SHARE = 0.05


def _floor(k: int, measures: _Measures, features: list[float]) -> float:
    """Докуда цели ведут признак k, пока предложения не делят и не сливают.

    «Типичная длина» не опускается ниже TYPICAL_FLOOR. «Бедный словарь» фрагмента короче 30 слов
    стоит на месте: MATTR по нему не считается, и признак сдвинули бы только новые слова, а дописывать
    текст ради оценки нельзя. Остальные признаки цели ведут до нуля."""
    if k == TYPICAL:
        return TYPICAL_FLOOR
    if k == VOCABULARY and measures.diversity is None:
        return features[k]
    return 0


def _floors(measures: _Measures, features: list[float]) -> list[float]:
    """Докуда цели ведут каждый признак фрагмента (`_floor`).

    В абзаце из одного предложения «типичная длина» без деления не двигается, а в абзаце из двух
    снижается только слиянием в одно предложение: до признака на длине всего абзаца, если слияние его
    снижает. Опустить среднюю длину значит разделить абзац, а это цель однообразия (`_splits`)."""
    floors = [_floor(k, measures, features) for k in range(len(features))]
    if len(measures.lengths) == 1:
        floors[TYPICAL] = features[TYPICAL]
    elif len(measures.lengths) == 2:
        floors[TYPICAL] = max(TYPICAL_FLOOR, min(features[TYPICAL], _typical(sum(measures.lengths))))
    return floors


@dataclass(frozen=True, slots=True)
class _Split:
    """Абзац из одного-двух предложений после деления на sentences предложений разной длины."""

    sentences: int
    mean_length: float
    # Признаки после деления: однообразие 0 (cv длин от VARIED_CV), «типичная длина» по новой средней,
    # пунктуация по прежнему числу предложений с редкими знаками; остальные признаки прежние.
    features: list[float]


def _splits(measures: _Measures, features: list[float]) -> list[_Split]:
    """Деления абзаца из одного-двух предложений на три предложения и больше, по возрастанию числа.

    Пока предложений меньше трёх, однообразие и пунктуация стоят на постоянных 0,3. Деление включает
    их и заодно сдвигает среднюю длину: у двух предложений по 30 слов она падает к пику «типичной
    длины», и вероятность растёт. Поэтому совет делить считается по признакам после деления, а
    средняя длина не короче SPLIT_FLOOR_LENGTH: дробить дальше значит ломать текст.
    """
    if len(measures.lengths) >= 3:
        return []
    word_total = sum(measures.lengths)
    splits: list[_Split] = []
    for count in range(3, math.floor(word_total / SPLIT_FLOOR_LENGTH) + 1):
        after = list(features)
        after[UNIFORMITY] = 0.0
        after[TYPICAL] = _typical(word_total / count)
        after[PUNCTUATION] = _poor_punctuation(measures.rare, count)
        splits.append(_Split(count, word_total / count, after))
    return splits


def _split_text(split: _Split, allowed: float) -> str:
    """Совет разделить абзац; allowed — однообразие, которое остаётся допустимым после деления."""
    need = math.ceil(VARIED_CV * (1 - min(allowed, 1)) * 100) / 100
    count = plural(split.sentences, "предложение", "предложения", "предложений")
    if need <= 0:
        return f"раздели на {count}, в среднем {_words(split.mean_length)}"
    return f"раздели на {count} разной длины, в среднем {_words(split.mean_length)}: cv длин от {_num(need)}"


def _shared_plan(
    order: list[int],
    values: list[float],
    weights: list[float],
    excess: float,
    measures: _Measures,
    floors: list[float],
    sentence_count: int | None = None,
) -> tuple[list[str], float]:
    """Цели признаков из order, которые вместе снимают excess логита, и сколько они могут снять всего.

    Каждому признаку достаётся доля снижения по тому, сколько он может снять до своего пола в floors.
    Признаки, которые снимают меньше PLAN_MIN_SHARE логита, в план не идут, если хватает остальных."""
    reducible = {k: max(0, (values[k] - floors[k]) * weights[k]) for k in order}
    movers = [k for k in order if reducible[k] >= PLAN_MIN_SHARE]
    if total(reducible[k] for k in movers) < excess:
        movers = [k for k in order if reducible[k] > 0]
    available = total(reducible[k] for k in movers)
    if excess <= 0 or available <= 0:
        return [], available
    fraction = min(1, excess / available)
    steps = [_target(k, measures, values[k] - fraction * (values[k] - floors[k]), sentence_count) for k in movers]
    return steps, available


def explain_fragment(model: Model, measures: _Measures, threshold: float) -> Explanation:
    """Вклад признаков в логит и цели, при которых фрагмент уходит в зелёную зону.

    У каждого признака своя цель на случай, если менять только его. План делит снижение логита
    между признаками пропорционально тому, сколько каждый может снять: так ни один признак не
    уходит в крайность (средняя длина в 8 слов), пока остальные стоят на месте.

    У абзаца из одного-двух предложений однообразие и пунктуация без деления не двигаются, а деление
    двигает и среднюю длину. Их цель — деление на столько предложений (`_splits`), после которого
    фрагмент уходит в зелёную зону; если такого нет, цели нет. В план деление идёт, только когда без
    него зелёной зоны не достать.

    Словарь фрагмента короче 30 слов без новых слов не сдвинуть (`_floor`): цели у него нет, в план он
    не идёт и достижимость не завышает.
    """
    features = _features(measures)
    weights = [model.weights[k] if k < len(model.weights) else 0 for k in range(len(features))]

    def logit_of(values: list[float]) -> float:
        return model.bias + total(weight * value for weight, value in zip(weights, values, strict=True))

    logit = logit_of(features)
    target_probability = green_below(threshold)
    target_logit = _logit(target_probability)
    excess = logit - target_logit
    floors = _floors(measures, features)
    splits = _splits(measures, features)
    # Признаки, которые у абзаца из одного-двух предложений сдвигает только деление.
    split_only = (UNIFORMITY, PUNCTUATION) if len(measures.lengths) < 3 else ()
    pulling = sorted(
        (k for k, value in enumerate(features) if weights[k] > 0 and value > 0),
        key=lambda k: -weights[k] * features[k],
    )
    contributions: list[Contribution] = []
    for k in pulling:
        value, weight = features[k], weights[k]
        goal = value - excess / weight
        enough = excess <= 0 or goal > floors[k]
        target = _target(k, measures, goal) if enough and excess > 0 else ""
        split_into = None
        if excess > 0 and k in split_only:
            # Пунктуацию одну не сдвинуть: деление меняет и длину, и её разброс.
            fitting = next((split for split in splits if logit_of(split.features) <= target_logit), None)
            enough = k == UNIFORMITY and fitting is not None
            goal, target = floors[k], ""
            if enough and fitting is not None:
                goal = min((target_logit - logit_of(fitting.features)) / weight, 1)
                target, split_into = _split_text(fitting, goal), fitting.sentences
        contributions.append(
            Contribution(
                feature=FEATURE_NAMES[k],
                value=fixed(value, 3),
                weight=fixed(weight, 4),
                contribution=fixed(value * weight, 3),
                now=_now(k, measures),
                goal=fixed(goal if split_into else min(goal, value) if enough else floors[k], 3),
                enough=enough,
                target=target,
                split_into=split_into,
            )
        )
    base = [k for k in pulling if k not in split_only]
    plan, available = _shared_plan(base, features, weights, excess, measures, floors)
    reachable = excess <= available
    if not reachable:
        split_plan = _split_plan(splits, logit_of, target_logit, weights, measures)
        if split_plan:
            plan, reachable = split_plan, True
    lengths = measures.lengths
    repeated = Counter(measures.first_words)
    return Explanation(
        logit=fixed(logit, 3),
        target_probability=fixed(target_probability, 3),
        measures=FragmentMeasures(
            sentences=len(lengths),
            mean_length=fixed(mean(lengths), 1),
            length_cv=fixed(cv(lengths), 3),
            lengths=lengths,
            repeated_openers={word: count for word, count in repeated.most_common() if count > 1},
            rare_punctuation=measures.rare,
            mattr=None if measures.diversity is None else fixed(measures.diversity, 3),
            signal=fixed(measures.signal, 2),
            markers=measures.markers,
            clerical=measures.clerical,
        ),
        contributions=contributions,
        plan=plan,
        reachable=reachable,
    )


def _split_plan(
    splits: list[_Split],
    logit_of: Callable[[list[float]], float],
    target_logit: float,
    weights: list[float],
    measures: _Measures,
) -> list[str]:
    """План с делением абзаца из одного-двух предложений: самое короткое деление, после которого
    зелёной зоны можно достать. После деления среднюю длину задаёт оно само, однообразие уже на нуле,
    а остальное снижение делят приметы, канцелярит, пунктуация и словарь (у фрагмента короче 30 слов
    словарь и после деления постоянный). Пусто, если не помогает и деление."""
    for split in splits:
        rest = logit_of(split.features) - target_logit
        if rest <= 0:
            allowed = -rest / weights[UNIFORMITY] if weights[UNIFORMITY] > 0 else 1
            return [_split_text(split, allowed)]
        after = sorted(
            (
                k
                for k, value in enumerate(split.features)
                if k not in (UNIFORMITY, TYPICAL) and weights[k] > 0 and value > 0
            ),
            key=lambda k: -weights[k] * split.features[k],
        )
        floors = [_floor(k, measures, split.features) for k in range(len(split.features))]
        steps, available = _shared_plan(after, split.features, weights, rest, measures, floors, split.sentences)
        if rest <= available:
            return [_split_text(split, 0), *steps]
    return []


def _reasons_for(model: Model, features: list[float]) -> list[str]:
    contributions = [
        (i, value * (model.weights[i] if i < len(model.weights) else 0)) for i, value in enumerate(features)
    ]
    top = sorted((item for item in contributions if item[1] > 0.5), key=lambda item: -item[1])[:3]
    return [FEATURE_NAMES[i] if i < len(FEATURE_NAMES) else "" for i, _ in top]


@dataclass(slots=True)
class _RawFragment:
    text: str
    # Границы каждого склеенного блока в prepared.prose. Между блоками могут быть таблицы и заголовки.
    block_ranges: list[tuple[int, int]]

    @property
    def start(self) -> int:
        return self.block_ranges[0][0]

    @property
    def end(self) -> int:
        return self.block_ranges[-1][1]


def _fragments_of(internals: Internals) -> list[_RawFragment]:
    """Абзацы прозы и списков; короткие склеиваются со следующими."""
    fragments: list[_RawFragment] = []
    current: _RawFragment | None = None
    for block in internals.blocks:
        if block.kind not in ("prose", "list"):
            if block.kind == "heading" and current and len(words(current.text)) >= MIN_FRAGMENT_WORDS / 2:
                fragments.append(current)
                current = None
            continue
        if current is None:
            current = _RawFragment(block.text, [(block.start, block.end)])
        else:
            current.block_ranges.append((block.start, block.end))
            current.text += f"\n\n{block.text}"
        if len(words(current.text)) >= MIN_FRAGMENT_WORDS:
            fragments.append(current)
            current = None
    if current is not None:
        if fragments and len(words(current.text)) < MIN_FRAGMENT_WORDS / 2:
            fragments[-1].block_ranges.extend(current.block_ranges)
            fragments[-1].text += f"\n\n{current.text}"
        else:
            fragments.append(current)
    return fragments


def _chars(text: str) -> int:
    """Длина текста без лишних пробелов."""
    return len(trim(SPACES_RE.sub(" ", text)))


def antiplagiat(
    source: str,
    context: ContextMode = "academic",
    model: Model | None = None,
    system: System = "antiplagiat",
    *,
    explain: bool = False,
) -> AntiplagiatReport:
    """Доля ИИ-текста по фрагментам; с explain у каждого фрагмента вклад признаков и цели правки."""
    result, internals = analyze_internal(source, context)
    active_model = model or DEFAULT_MODEL
    prepared = internals.prepared

    def to_source(index: int) -> int:
        return prepared.to_source[index] if index < len(prepared.to_source) else index

    ai_chars = 0
    all_chars = 0
    fragments: list[Fragment] = []
    for raw in _fragments_of(internals):
        start, end = to_source(raw.start), to_source(raw.end)
        inside = [issue for issue in result.issues if start <= issue.index < end]
        measures = _measure(raw.text, inside)
        fragment_features = _features(measures)
        probability = predict(active_model, fragment_features)
        chars = _chars(raw.text)
        all_chars += chars
        ai = probability >= active_model.threshold
        if ai:
            ai_chars += chars
        fragments.append(
            Fragment(
                start=start,
                end=end,
                line=line_col(prepared.line_starts, start)[0],
                end_line=line_col(prepared.line_starts, end)[0],
                words=len(words(raw.text)),
                features=[fixed(value, 3) for value in fragment_features],
                probability=fixed(probability, 3),
                ai=ai,
                reasons=_reasons_for(active_model, fragment_features),
                preview=trim(SPACES_RE.sub(" ", prepared.source[start : min(end, start + 90)])),
                zone=zone_of(probability, active_model.threshold),
                explain=explain_fragment(active_model, measures, active_model.threshold) if explain else None,
            )
        )

    reasons: list[str] = []
    if prepared.invisible:
        reasons.append(f"невидимые символы: {len(prepared.invisible)}")
    if prepared.homoglyphs:
        reasons.append(f"слова со смешанной латиницей и кириллицей: {len(prepared.homoglyphs)}")
    return AntiplagiatReport(
        ai_share=fixed(ai_chars * 100 / all_chars, 1) if all_chars else 0,
        fragments=fragments,
        suspicious=bool(reasons),
        suspicious_reasons=reasons,
        light=result.light,
        model="calibrated" if model else "default",
        score_kind="fitted-to-reports" if model else "heuristic",
        threshold=active_model.threshold,
        system=system,
        typical_prose=fixed(predict(active_model, TYPICAL_PROSE), 3),
    )


# ─── Калибровка по реальным отчётам ─────────────────────────────────────


class Sample(Record):
    f: list[Finite]
    y: Literal[0, 1]
    # Отпечаток текста документа, из отчёта по которому взят фрагмент (`calibration.doc_fingerprint`).
    # У образцов из файлов до версии с отпечатками его нет: они считаются одной группой без документа.
    doc: str | None = None
    # Отпечаток текста самого фрагмента (`fragment_fingerprint`). Правленая версия документа делит
    # с прежней неизменённые абзацы, и проверка переноса по ним считает обе версии одним документом.
    part: str | None = None


class DocFragment(Record):
    f: list[Finite]
    chars: int = Field(ge=0)


class DocSample(Record):
    """Документ, для которого известна только итоговая доля ИИ-текста из отчёта.

    Разметки фрагментов нет; для каждого фрагмента хранятся признаки и длина в знаках.
    """

    fragments: list[DocFragment]
    # Доля ИИ-текста по отчёту, 0–100.
    share: Finite = Field(ge=0, le=100)
    # Отпечаток текста документа, как у `Sample.doc`.
    doc: str | None = None


class ReportRecord(Record):
    """Отчёт, по которому шла калибровка: какой документ, какая разметка, когда и какой версией системы.

    По отпечаткам `calibrate` узнаёт повторный импорт того же отчёта и не дублирует образцы.
    Сам текст документа и разметки в файл не попадает.
    """

    # Отпечаток текста документа.
    doc: str
    # Отпечаток разметки (кусков или доли) вместе с версией системы.
    report: str
    kind: Literal["marked", "share"]
    # Сколько фрагментов документа дал отчёт.
    fragments: int = Field(ge=0)
    # Дата импорта и, если её назвали, дата самого отчёта (ГГГГ-ММ-ДД).
    imported: str
    date: str | None = None
    # Версия модели системы проверки из отчёта, если её назвали (`--system-version`). В файле поле
    # называется systemVersion; имя из Python тоже принимается.
    system_version: str | None = Field(default=None, validation_alias=AliasChoices("systemVersion", "system_version"))


class Calibration(Record):
    """Калибровка под одну систему проверки."""

    model: Model
    samples: list[Sample] = Field(default_factory=list)
    # Документы с одной итоговой долей (`calibrate --share`).
    documents: list[DocSample] = Field(default_factory=list)
    # Импортированные отчёты; у файлов до версии с отпечатками список пуст.
    reports: list[ReportRecord] = Field(default_factory=list)


class CalibrationFile(Record):
    """Файл `.aiw-ru.json`.

    Поля верхнего уровня — калибровка «Антиплагиата», как в файлах до появления `--system`;
    калибровки других систем лежат в `systems` под их именем. Старые версии aiw-ru поле
    `systems` пропускают и читают файл как раньше. Поля `reports` и `doc` у образцов тоже
    только добавлены: старые версии их пропускают, а образцы без `doc` читаются как прежде.
    """

    version: Literal[1]
    model: Model
    samples: list[Sample] = Field(default_factory=list)
    documents: list[DocSample] = Field(default_factory=list)
    reports: list[ReportRecord] = Field(default_factory=list)
    systems: dict[str, Calibration] = Field(default_factory=dict)

    def get(self, system: System) -> Calibration | None:
        """Калибровка системы; None, если по её отчётам ещё не калибровали."""
        if system != "antiplagiat":
            return self.systems.get(system)
        if not self.samples and not self.documents:
            return None
        return Calibration(model=self.model, samples=self.samples, documents=self.documents, reports=self.reports)

    def put(self, system: System, cal: Calibration) -> CalibrationFile:
        if system == "antiplagiat":
            update = {"model": cal.model, "samples": cal.samples, "documents": cal.documents, "reports": cal.reports}
            return self.model_copy(update=update)
        return self.model_copy(update={"systems": {**self.systems, system: cal}})


def empty_calibration_file() -> CalibrationFile:
    return CalibrationFile(version=1, model=DEFAULT_MODEL)


# ─── Разметка из отчёта ─────────────────────────────────────────────────

# Слово для сверки текста из отчёта с документом: буквы и цифры, без разметки и знаков.
WORD_RE = re.compile(r"[^\W_]+")
# Куски короче не ищутся: столько слов подряд встречаются в документе случайно.
MIN_MARKED_WORDS = 5
# Красный уровень тепловой карты «Думейта»: только он входит в итоговый процент ИИ-текста.
HEAT_RED = 3


def _tokens(text: str) -> list[tuple[int, int, str]]:
    return [(match.start(), match.end(), match.group().lower().replace("ё", "е")) for match in WORD_RE.finditer(text)]


class MarkedMatch(Record):
    """Результат поиска одной области. Смещения в исходнике есть только у однозначной пары границ."""

    number: int
    status: Literal["matched", "missing", "partial", "ambiguous", "short"]
    start_found: bool = False
    end_found: bool = False
    start: int | None = None
    end: int | None = None
    line: int | None = None
    end_line: int | None = None
    changed_lines: list[int] = Field(default_factory=list, exclude_if=lambda lines: not lines)


MATCH_LABELS = {
    "matched": "найден",
    "missing": "не найден в документе",
    "partial": "границы не подтверждены",
    "ambiguous": "несколько совпадений",
    "short": f"меньше {MIN_MARKED_WORDS} слов",
}


def _anchors(words: list[str], piece: list[str], positions: dict[str, list[int]], *, last: bool) -> list[int]:
    """Все совпадения наиболее длинного края, от шести слов до трёх."""
    for size in range(min(6, len(piece)), 2, -1):
        edge = piece[-size:] if last else piece[:size]
        hits = [i + (size if last else 0) for i in positions.get(edge[0], []) if words[i : i + size] == edge]
        if hits:
            return hits
    return []


def match_marked(source: str, marked: list[str]) -> list[MarkedMatch]:
    """Сначала ищем весь кусок. При расхождениях внутри PDF сверяем обе границы.

    Если кандидатов несколько или пропал конец, примерную длину нельзя выдавать за границу.
    """
    if not marked:
        return []
    tokens = _tokens(source)
    words = [word for _, _, word in tokens]
    positions: dict[str, list[int]] = {}
    for i, word in enumerate(words):
        positions.setdefault(word, []).append(i)
    lines = [0, *(i + 1 for i, char in enumerate(source) if char == "\n")]
    matches: list[MarkedMatch] = []
    for number, text in enumerate(marked, 1):
        piece = [word for _, _, word in _tokens(text)]
        size = len(piece)
        if size < MIN_MARKED_WORDS:
            matches.append(MarkedMatch(number=number, status="short"))
            continue
        starts = _anchors(words, piece, positions, last=False)
        stops = _anchors(words, piece, positions, last=True)
        match = MarkedMatch(number=number, status="missing", start_found=bool(starts), end_found=bool(stops))
        matches.append(match)
        if not starts and not stops:
            continue
        match.status = "partial"
        # Полное совпадение важнее повторного заголовка в оглавлении. При расхождениях
        # не соединяем начало с далёким концом или концом того же короткого повтора.
        pairs: list[tuple[int, int]] = []
        for i in starts:
            if i + size <= len(words) and words[i : i + size] == piece:
                pairs.append((i, i + size))
                if len(pairs) == 2:
                    break
        if not pairs:
            for i in starts:
                left = bisect_left(stops, i + max(MIN_MARKED_WORDS, size // 2 + 1))
                right = bisect_right(stops, i + size * 1.5 + 20)
                pairs.extend((i, j) for j in stops[left : min(right, left + 2)])
                if len(pairs) > 1:
                    break
        if len(pairs) > 1:
            match.status = "ambiguous"
        elif pairs:
            first, stop = pairs[0]
            match.status = "matched"
            match.start, match.end = tokens[first][0], tokens[stop - 1][1]
            match.line = bisect_right(lines, match.start)
            match.end_line = bisect_right(lines, match.end - 1)
    return matches


def marked_spans(source: str, marked: list[str]) -> list[tuple[int, int]]:
    """Однозначно найденные области отчёта, полуинтервалы в исходном тексте."""
    return [(m.start, m.end) for m in match_marked(source, marked) if m.start is not None and m.end is not None]


def match_problems(matches: list[MarkedMatch]) -> list[str]:
    problems: list[str] = []
    for match in matches:
        if match.status == "matched":
            continue
        reason = MATCH_LABELS[match.status]
        if match.status == "partial" and match.start_found != match.end_found:
            reason = "не найден конец" if match.start_found else "не найдено начало"
        problems.append(f"участок {match.number}: {reason}")
    return problems


@dataclass(slots=True)
class MarkedFragment:
    start: int
    end: int
    # Доля слов фрагмента внутри кусков из отчёта.
    coverage: float
    # Хотя бы один кусок целиком лежит внутри фрагмента: короткая подсветка в одном абзаце.
    holds_piece: bool

    @property
    def marked(self) -> bool:
        return self.holds_piece or self.coverage >= 0.5


def marked_fragments(source: str, marked: list[str], context: ContextMode = "academic") -> list[MarkedFragment]:
    """Фрагменты документа (те же, что у `antiplagiat`) с тем, насколько их подсветил отчёт.

    Учитываем только слова прозы и списков. Фрагмент получает метку, если подсвечено
    не меньше половины его слов. Засчитываем и короткий кусок, если он целиком лежит
    внутри фрагмента и захватывает хотя бы одно его слово.
    """
    _, internals = analyze_internal(source, context)
    prepared = internals.prepared
    spans = sorted(marked_spans(source, marked))
    fragments: list[MarkedFragment] = []
    for raw in _fragments_of(internals):
        start, end = prepared.to_source[raw.start], prepared.to_source[raw.end]
        starts = [
            prepared.to_source[word.start()]
            for left, right in raw.block_ranges
            for word in WORD_RE.finditer(prepared.prose, left, right)
        ]
        pieces, holds_piece = _word_ranges(starts, spans, start, end)
        covered = sum(stop - first for first, stop in pieces)
        fragments.append(
            MarkedFragment(
                start=start,
                end=end,
                coverage=covered / len(starts) if starts else 0,
                holds_piece=holds_piece,
            )
        )
    return fragments


# Абзац под подсветкой считается неправленым, если ближайший абзац итога совпадает с ним хотя бы
# на столько после замены особых пробелов и дефисов обычными. На реферате с «Думейтом» абзацы, которые
# потеряли только неразрывные пробелы, остались на прежнем уровне, а правка с сохранением 90 % букв
# вывела из красного 13 абзацев из 16.
UNEDITED_SIMILARITY = 0.98
# Короткие абзацы показываем в покрытии без предупреждения: подписи часто нельзя менять.
UNEDITED_MIN_WORDS = 15
PARAGRAPH_RE = re.compile(r"^[^\S\n]*\S[^\n]*(?:\n[^\S\n]*\S[^\n]*)*", re.MULTILINE)


NOT_PROSE_PREFIXES = ("#", "<", "![", "|")


class MarkedParagraph(Record):
    """Покрытие абзаца или защищённого объекта в исходнике. Предупреждение зависит от всего абзаца."""

    line: int
    covered_words: int
    total_words: int
    status: Literal["unchanged", "changed", "outside", "protected"]
    warn: bool
    protected_kind: str | None = Field(default=None, exclude_if=lambda value: value is None)
    text: str = Field(exclude=True, repr=False)
    start: int = Field(exclude=True, repr=False)
    similarity: float = Field(exclude=True, repr=False)


@dataclass(slots=True)
class UneditedParagraph:
    """Абзац исходника под подсветкой отчёта, который в итоге остался прежним."""

    start: int
    line: int
    text: str
    similarity: float


def _normalized_paragraph(paragraph: str) -> str:
    """Абзац для сравнения: особые пробелы и дефисы обычными, пробелы схлопнуты."""
    plain = paragraph.translate(PLAIN_SPACES).replace(chr(0x2010), "-").replace(chr(0x2011), "-")
    return " ".join(plain.split())


class AfterParagraphs:
    """Абзацы итога для сравнения: точные совпадения и отбор кандидатов по длине.

    Совпадение двух строк не больше 2·min(длин)/(сумма длин). Поэтому до SequenceMatcher
    доходят только абзацы, чья длина позволяет набрать UNEDITED_SIMILARITY, и проверка
    не сравнивает каждый абзац исходника с каждым абзацем итога.
    """

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self.exact = set(texts)
        self._by_length = sorted(texts, key=len)
        self._lengths = [len(text) for text in self._by_length]

    def within_reach(self, paragraph: str) -> list[str]:
        """Абзацы итога, с которыми paragraph может совпасть на пороге, по возрастанию длины."""
        length = len(paragraph)
        # 2·min(a, b)/(a + b) ≥ t, если b от a·t/(2 − t) до a·(2 − t)/t; по знаку запаса с каждой стороны на округление.
        shortest = math.ceil(length * UNEDITED_SIMILARITY / (2 - UNEDITED_SIMILARITY)) - 1
        longest = math.floor(length * (2 - UNEDITED_SIMILARITY) / UNEDITED_SIMILARITY) + 1
        return self._by_length[bisect_left(self._lengths, shortest) : bisect_right(self._lengths, longest)]

    def replacements(self, originals: dict[int, str]) -> dict[int, list[str]]:
        """Для каждого изменённого абзаца ищем замену между соседними совпадениями.

        Так повтор той же фразы в другом месте документа не скрывает правку под подсветкой.
        При разбиении или слиянии абзацев проверяем все абзацы замены.
        """
        starts = list(originals)
        replacements: dict[int, list[str]] = {}
        matcher = SequenceMatcher(None, list(originals.values()), self.texts)
        for action, old_start, old_end, new_start, new_end in matcher.get_opcodes():
            if action != "replace":
                continue
            candidates = self.texts[new_start:new_end]
            paired = old_end - old_start == len(candidates)
            for i, start in enumerate(starts[old_start:old_end]):
                replacements[start] = [candidates[i]] if paired else candidates
        return replacements


def _best_similarity(paragraph: str, candidates: AfterParagraphs) -> float:
    """Наибольшее совпадение абзаца с абзацами итога, которые могут дойти до порога."""
    if paragraph in candidates.exact:
        return 1.0
    best = 0.0
    for candidate in candidates.within_reach(paragraph):
        matcher = SequenceMatcher(None, paragraph, candidate, autojunk=False)
        if matcher.real_quick_ratio() >= UNEDITED_SIMILARITY and matcher.quick_ratio() >= UNEDITED_SIMILARITY:
            best = max(best, matcher.ratio())
    return best


def _kept_parts(tokens: list[re.Match[str]], pieces: list[tuple[int, int]], candidates: list[str]) -> bool:
    """Сверяем подсветку в контексте соседних слов, чтобы различать повторы одной фразы."""
    original_words = [token.group() for token in tokens]
    for candidate in candidates:
        revised = list(WORD_RE.finditer(candidate))
        matches = SequenceMatcher(None, original_words, [token.group() for token in revised]).get_matching_blocks()
        for first, stop in pieces:
            block = next((match for match in matches if match.a <= first and stop <= match.a + match.size), None)
            if block is None:
                break
            # Слова совпали. Проверяем ещё пунктуацию между ними после нормализации пробелов и дефисов.
            shift = block.b - block.a
            original = tokens[first].string[tokens[first].start() : tokens[stop - 1].end()]
            replacement = candidate[revised[first + shift].start() : revised[stop - 1 + shift].end()]
            if _normalized_paragraph(original) != replacement:
                break
        else:
            return True
    return False


def _word_ranges(
    starts: list[int], spans: list[tuple[int, int]], start: int, end: int
) -> tuple[list[tuple[int, int]], bool]:
    """Переводит упорядоченные отрезки в номера слов, заодно проверяет наличие целого куска."""
    pieces: list[tuple[int, int]] = []
    holds_piece = False
    for left, right in spans:
        first, stop = bisect_left(starts, left), bisect_left(starts, right)
        if first == stop:
            continue
        holds_piece |= start <= left and right <= end
        # Объединяем только пересекающиеся участки. Между отдельными кусками возможна правка.
        if pieces and first < pieces[-1][1]:
            previous, previous_stop = pieces.pop()
            first, stop = previous, max(stop, previous_stop)
        pieces.append((first, stop))
    return pieces, holds_piece


def marked_paragraphs(before: str, after: str, marked: list[str]) -> list[MarkedParagraph]:
    """Все пересечения прозы и защищённых объектов с подсветкой, включая короткие края длинного куска.

    Для статуса сверяем саму подсветку. Для предупреждения сохраняем прежний порог
    сходства всего абзаца, если в нём подсвечена хотя бы половина слов или есть целый кусок.
    """
    return coverage_for_matches(before, after, match_marked(before, marked))


def coverage_for_matches(before: str, after: str, matches: list[MarkedMatch]) -> list[MarkedParagraph]:
    """Связывает правки с каждой областью и считает суммарное покрытие без повторов слов."""
    marked_ranges = sorted((m.start, m.end, m.number) for m in matches if m.start is not None and m.end is not None)
    if not marked_ranges:
        return []
    protected = protected_blocks(before)
    prose = mask_regions(before, protected)
    revised = mask_regions(after, protected_blocks(after))
    after_paragraphs = AfterParagraphs(
        [_normalized_paragraph(match.group()) for match in PARAGRAPH_RE.finditer(revised)]
    )
    paragraphs = list(PARAGRAPH_RE.finditer(prose))
    originals = {match.start(): _normalized_paragraph(match.group()) for match in paragraphs}
    replacements = after_paragraphs.replacements(originals)
    line_starts = [0, *(index + 1 for index, char in enumerate(before) if char == "\n")]
    regions = [(match.start(), match.end(), "") for match in paragraphs]
    regions.extend((region.start, region.end, region.kind) for region in protected)
    rows: list[MarkedParagraph] = []
    for start, end, kind in sorted(regions):
        intersections = [(left, right, number) for left, right, number in marked_ranges if left < end and start < right]
        spans = [(left, right) for left, right, _ in intersections]
        if not spans:
            continue
        source = before if kind else prose
        content_start = start
        if kind == "формула" and not source.startswith(("$", r"\("), start):
            # Строка открытия блока Pandoc содержит метку math. Она не входит в формулу.
            newline = source.find("\n", start, end)
            content_start = newline + 1 if newline != -1 else end
        tokens = list(WORD_RE.finditer(source, content_start, end))
        starts = [token.start() for token in tokens]
        pieces, holds_piece = _word_ranges(starts, spans, start, end)
        line = line_col(line_starts, start)[0]
        if not pieces and not kind:
            continue
        covered = sum(stop - first for first, stop in pieces)
        similarity = 0.0
        if kind:
            status = "protected"
        else:
            text = originals[start]
            if (
                len(tokens) >= UNEDITED_MIN_WORDS
                and (2 * covered >= len(tokens) or holds_piece)
                and not text.startswith(NOT_PROSE_PREFIXES)
            ):
                similarity = _best_similarity(text, after_paragraphs)
            if text in after_paragraphs.exact:
                status = "unchanged"
            else:
                status = "outside"
                for left, right, number in intersections:
                    piece = (bisect_left(starts, left), bisect_left(starts, right))
                    if piece[0] < piece[1] and not _kept_parts(tokens, [piece], replacements.get(start, [])):
                        status = "changed"
                        matches[number - 1].changed_lines.append(line)
        rows.append(
            MarkedParagraph(
                start=start,
                line=line,
                text=_normalized_paragraph(before[start:end]),
                covered_words=covered,
                total_words=len(tokens),
                status=status,
                protected_kind=kind or None,
                similarity=similarity,
                warn=similarity >= UNEDITED_SIMILARITY,
            )
        )
    return rows


def unedited_marked(before: str, after: str, marked: list[str]) -> list[UneditedParagraph]:
    """Прежний формат списка предупреждений для абзацев под подсветкой."""
    return [
        UneditedParagraph(start=row.start, line=row.line, text=row.text, similarity=row.similarity)
        for row in marked_paragraphs(before, after, marked)
        if row.warn
    ]


def label_fragments(source: str, marked: list[str]) -> list[Sample]:
    """Размечает фрагменты документа по кускам, которые система подсветила в отчёте.

    Куски скопированы из отчёта в текстовый файл и разделены пустой строкой или взяты из
    тепловой карты (`marked_from_heatmap`).
    """
    result, internals = analyze_internal(source, "academic")
    samples: list[Sample] = []
    for raw, mark in zip(_fragments_of(internals), marked_fragments(source, marked), strict=True):
        inside = [issue for issue in result.issues if mark.start <= issue.index < mark.end]
        samples.append(
            Sample(f=features_for(raw.text, inside), y=1 if mark.marked else 0, part=fragment_fingerprint(raw.text))
        )
    return samples


# Длина отпечатка фрагмента в шестнадцатеричных знаках, как у отпечатков документа и разметки.
FRAGMENT_FINGERPRINT_CHARS = 16


def fragment_fingerprint(text: str) -> str:
    """Отпечаток фрагмента без различий в пробелах и переносах строк; сам текст в файл не попадает."""
    normalized = " ".join(unicodedata.normalize("NFC", text).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:FRAGMENT_FINGERPRINT_CHARS]


class HeatFragment(Record):
    """Фрагмент тепловой карты отчёта: уровень 3 — красный, 2 — оранжевый, 1 — жёлтый.

    Типы проверяются нестрого, как до проверки формата карты: уровень `"3"` или `3.0` читается как 3.
    """

    level: int = Field(ge=1, le=3)
    text: str
    pages: list[int] = Field(default_factory=list)


# Что ждёт поле фрагмента: для сообщения об ошибке в карте.
HEAT_FIELDS = {"level": "1, 2 или 3", "text": "строка", "pages": "список номеров страниц"}
# Сколько знаков неверного значения показывать в сообщении.
SHOWN_VALUE_CHARS = 60


class HeatMapError(ValueError):
    """Повреждённая тепловая карта: нет списка фрагментов, неверный уровень, текст или страницы."""


def _shown(value: object) -> str:
    shown = json.dumps(value, ensure_ascii=False)
    return shown if len(shown) <= SHOWN_VALUE_CHARS else shown[: SHOWN_VALUE_CHARS - 1] + "…"


def _heat_fragment(item: object, number: int) -> HeatFragment:
    where = f"фрагмент {number}"
    if not isinstance(item, dict):
        raise HeatMapError(f'{where}: не объект {{"level", "text"}}, а {_shown(item)}')
    if isinstance(item.get("level"), bool):
        raise HeatMapError(f"{where}: level — {HEAT_FIELDS['level']}, а не {_shown(item['level'])}")
    try:
        return HeatFragment.model_validate(item)
    except ValidationError as error:
        first = error.errors()[0]
        field = str(first["loc"][0])
        if first["type"] == "missing":
            raise HeatMapError(f"{where}: нет поля {field}") from None
        raise HeatMapError(f"{where}: {field} — {HEAT_FIELDS[field]}, а не {_shown(item.get(field))}") from None


def marked_from_heatmap(raw: str, min_level: int = HEAT_RED) -> list[str] | None:
    """Куски из тепловой карты в JSON; None для обычного текста.

    Тепловая карта — список `{"level", "text"}` или объект с ним в поле `fragments` (так его
    отдаёт скрипт из `skills/antiplagiat/references/domate.md`). По умолчанию берутся только
    красные фрагменты: в «Думейте» только они входят в процент ИИ-текста. Пустой список —
    отчёт без подсветки, все фрагменты документа человеческие.

    Если JSON разобрался, но не проходит формат карты (нет `fragments`, уровень не 1–3, текста нет
    или он не строка), поднимается HeatMapError: прочитанная как текст, такая карта дала бы калибровке
    одни человеческие метки. Текстовый файл с фрагментами целиком JSON не бывает, поэтому в эту
    ветку не попадает, даже если начинается со скобки («[1] Иванов…»).
    """
    stripped = raw.removeprefix(chr(0xFEFF)).strip()
    if not stripped.startswith(("[", "{")):
        return None
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError as error:
        # Не принимаем оборванный массив объектов за текст. Ссылка «[1] …» остаётся текстом.
        if re.match(r'^\s*(?:\{\s*(?:"|$)|\[\s*(?:\{|$))', stripped):
            raise HeatMapError(f"повреждён JSON, строка {error.lineno}, столбец {error.colno}") from None
        return None
    share = data.get("share") if isinstance(data, dict) else None
    if isinstance(data, dict):
        data = data.get("fragments")
        if not isinstance(data, list):
            raise HeatMapError("в объекте нет списка fragments")
    if not isinstance(data, list):
        return None
    items = [_heat_fragment(item, number) for number, item in enumerate(data, 1)]
    for number, item in enumerate(items, 1):
        if item.level >= min_level and not item.text.strip():
            raise HeatMapError(f"фрагмент {number}: нет текста подсветки")
    if share is not None:
        try:
            value = float(share)
        except (ValueError, TypeError, OverflowError):
            raise HeatMapError("share — доля в виде числа") from None
        if isinstance(share, bool) or not math.isfinite(value) or value < 0:
            raise HeatMapError("share — неотрицательная доля в виде числа")
        if value > 0 and not any(item.level == HEAT_RED for item in items):
            raise HeatMapError("share больше нуля, но нет фрагментов уровня 3. Проверьте выгрузку всех страниц")
    return [item.text for item in items if item.level >= min_level]


MARKED_SPLIT_RE = jsre("\\n\\s*(?:---+\\s*)?\\n")


def split_marked(text: str, *, expect_json: bool = False) -> list[str]:
    """Куски из отчёта: тепловая карта в JSON (красные фрагменты) или текст через пустую строку.

    Неверная тепловая карта поднимает HeatMapError, а не читается как текст.
    """
    heat = marked_from_heatmap(text)
    if heat is not None:
        return heat
    if expect_json:
        raise HeatMapError("ожидалась тепловая карта в JSON")
    return [piece for piece in (trim(part) for part in MARKED_SPLIT_RE.split(text)) if piece]


def fit(samples: list[Sample], start: Model = DEFAULT_MODEL) -> Model:
    """Логистическая регрессия с L2 и выбором порога по сбалансированной точности."""
    positives = sum(1 for sample in samples if sample.y == 1)
    negatives = len(samples) - positives
    if positives == 0 or negatives == 0:
        return start
    positive_weight = len(samples) / (2 * positives)
    negative_weight = len(samples) / (2 * negatives)
    weights = list(start.weights)
    bias = start.bias
    learning_rate = 0.05
    l2 = 0.01
    for _ in range(4000):
        weight_grads = [0.0] * len(weights)
        bias_grad = 0.0
        current = Model(bias=bias, weights=weights, threshold=0.5)
        for sample in samples:
            error = (predict(current, sample.f) - sample.y) * (positive_weight if sample.y == 1 else negative_weight)
            for k in range(len(weights)):
                weight_grads[k] += error * (sample.f[k] if k < len(sample.f) else 0)
            bias_grad += error
        for k in range(len(weights)):
            weights[k] = weights[k] - learning_rate * (
                weight_grads[k] / len(samples) + l2 * (weights[k] - start.weights[k])
            )
        bias -= learning_rate * bias_grad / len(samples)
    model = Model(bias=bias, weights=weights, threshold=0.5)
    best_threshold, best_score = 0.5, -1.0
    threshold = 0.2
    while threshold <= 0.8001:
        true_positives = true_negatives = 0
        for sample in samples:
            hit = predict(model, sample.f) >= threshold
            if hit and sample.y == 1:
                true_positives += 1
            if not hit and sample.y == 0:
                true_negatives += 1
        balanced = (true_positives / positives + true_negatives / negatives) / 2
        if balanced > best_score:
            best_threshold, best_score = threshold, balanced
        threshold += 0.02
    return Model(
        bias=fixed(model.bias, 4),
        weights=[fixed(weight, 4) for weight in model.weights],
        threshold=fixed(best_threshold, 2),
    )


def balanced_accuracy(model: Model, samples: list[Sample]) -> float:
    positives = [sample for sample in samples if sample.y == 1]
    negatives = [sample for sample in samples if sample.y == 0]
    if not positives or not negatives:
        return math.nan
    true_positives = sum(1 for sample in positives if predict(model, sample.f) >= model.threshold)
    true_negatives = sum(1 for sample in negatives if predict(model, sample.f) < model.threshold)
    return (true_positives / len(positives) + true_negatives / len(negatives)) / 2


def document_sample(source: str, share: float) -> DocSample:
    """Признаки и длины фрагментов документа с долей ИИ-текста из отчёта."""
    report = antiplagiat(source)
    return DocSample(
        fragments=[
            DocFragment(f=fragment.features, chars=_chars(source[fragment.start : fragment.end]))
            for fragment in report.fragments
        ],
        share=share,
    )


def predict_share(model: Model, doc: DocSample) -> float:
    """Доля ИИ-текста по знакам, которую модель предскажет для документа."""
    ai_chars = 0
    all_chars = 0
    for fragment in doc.fragments:
        all_chars += fragment.chars
        if predict(model, fragment.f) >= model.threshold:
            ai_chars += fragment.chars
    return ai_chars * 100 / all_chars if all_chars else 0


def share_error(model: Model, docs: list[DocSample]) -> float:
    """Средняя ошибка доли ИИ-текста в процентных пунктах."""
    if not docs:
        return math.nan
    return total(abs(predict_share(model, doc) - doc.share) for doc in docs) / len(docs)


def fit_share(model: Model, docs: list[DocSample]) -> Model:
    """Подстройка под итоговые доли из отчётов.

    Сдвиг свободного члена, при котором предсказанные доли ближе всего к отчётным.
    Веса признаков не меняются: одной цифры на документ хватает только на общий
    уровень строгости системы.
    """
    if not docs:
        return model
    best_bias, best_error = model.bias, share_error(model, docs)
    shift = -8.0
    while shift <= 8.0001:
        bias = model.bias + shift
        error = share_error(model.model_copy(update={"bias": bias}), docs)
        closer = abs(shift) < abs(best_bias - model.bias)
        if error < best_error - 1e-9 or (abs(error - best_error) <= 1e-9 and closer):
            best_bias, best_error = bias, error
        shift += 0.02
    return model.model_copy(update={"bias": fixed(best_bias, 4)})
