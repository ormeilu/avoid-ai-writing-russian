"""Проверка сохранности: правка прозы не должна портить защищённое содержимое
и менять факты исходника.

Сравнивает исходник и исправленный текст и сообщает, что пропало или изменилось.

Разрешённые скиллом изменения не считаются нарушением: смена прямых кавычек на
«ёлочки», десятичной точки на запятую, Title Case в заголовке на обычный регистр,
удаление параметра utm_source ИИ-инструмента.

Факты. Идея взята из humanizer-ru (MIT, © 2026 Ilya Utov): правка не должна
снимать оговорки и добавлять то, чего в исходнике не было. Морфологии здесь нет,
поэтому проверки опираются на словари и регистр букв и настроены на точность:
лучше пропустить подмену, чем обвинить законную правку. Защищённое содержимое
(код, формулы, цитаты, URL, таблицы) в фактах не участвует, его сверяют точно.

- `оговорка` — правка сняла оговорку: «обычно», «как правило», «примерно»,
  «около 40», «от 5000», «до 1 ноября», «вероятно», «по-видимому», «может»,
  «не всегда», «в среднем» и подобные. Соседние оговорки без числовой привязки
  образуют стопку, если в одной части предложения между ними не больше трёх слов.
  Из стопки достаточно сохранить одну модальность. Например, «потенциально может»
  можно сократить до «может». В «обычно до 12» границу проверяем отдельно.
  Для каждой стопки ищем оговорку того же семейства с учётом чисел, направления
  границы и слов вокруг неё. Допускаются замены «обычно» на «как правило» и
  «от 0,15 до 0,40» на «0,15–0,40». Если оба утверждения сохранились, перенос
  оговорки между ними считается потерей. При сомнительном переносе после пересказа
  или снятом «до» в обороте «цена упала до 17» выдаём предупреждение.
  Стопки внутри находок детектора (нагромождённая
  оговорка, туманный прогноз) и в предложениях, которые скилл вправе удалить
  целиком (след чат-бота, пустой вывод, размытая ссылка на авторитет и т. п.),
  не считаются. Не нашедшая пары стопка — нарушение. Если в стопке только «может»
  или «способен», это предупреждение: без морфологии не отличить возможность от
  умения, а «может быть использован» → «подходит» законная правка.
- `имя` — в правке появилось имя собственное или название: слово с заглавной
  не в начале предложения, строки или реплики после двоеточия, любое латинское
  слово (Python, PyTorch) или аббревиатура (ГОСТ, ВАК), которых нет в исходнике.
  Падежи сравниваются по общему началу слова: «Москва» и «Москве», «Павел» и
  «Павла», «ГОСТ» и «ГОСТа» — одно имя. Аббревиатура из первых букв слов
  исходника («искусственный интеллект» → «ИИ») не новая. «Вы» из вежливости
  именем не считается.
- `число словами` — появилось числительное, которого нет в исходнике ни словом,
  ни цифрами: «пятьдесят», «десятки», «тысяча», «третий», «втрое». Числа
  цифрами проверяет `число`. Мелкие («один», «два», «оба», «второй»,
  «половина», «вдвое») — предупреждение: они идиоматичны («с одной стороны»,
  «оба варианта»). «Во-вторых», «в-третьих» числом не считаются.
- `месяц` — появился месяц, которого в исходнике не было («в марте»).
- `дата` — знакомое число оказалось при другом знакомом месяце. Это предупреждение.
- `повтор числа` — число цифрами из исходника встречается в правке чаще: скилл
  советует ставить в абзац конкретику из той же работы, поэтому это не
  повреждение. Всегда предупреждение: повтор мог встать при чужих словах. Число,
  которого в исходнике нет, и пропавшее число остаются нарушениями `число`.
- `перестановка` — все числа на месте, но стоят при чужих словах: «Кира собрала
  12 400 подписей, Лев 8 900» → «Кира собрала 8 900 подписей, Лев 12 400». Опора
  числа — слова его части (предложения, части через запятую, точку с запятой,
  «и», «а», «но», «или»); единицы и счётные слова опорой не считаются. Число
  переехало, если в правке при нём нет ни одного своего слова и есть слово
  другого числа. Сообщается только замкнутый обмен (пара или цикл): одно число
  в новом окружении чаще даёт пересказ. Части, переставленные вместе с числами,
  и пункты списка в другом порядке не задевают. Числа, которые встречаются
  дважды или стоят в одной части с другим числом, не сверяются. Глагол без
  морфологии от существительного не отличить, поэтому обмен, где число
  переехало вместе с глаголом («выросла на 10 %»), не виден. Всегда
  предупреждение.
- `утверждение` — слов-претензий стало больше: «впервые», «первый»,
  «единственный», «уникальный», «лучший», «всегда», «никогда», «все», «никто»,
  «гарантирует», «доказали», «самый», «крупнейший», «рекордный». Всегда
  предупреждение: у этих слов много законных оборотов («первый шаг», «всё
  равно»). Устойчивые обороты («в первую очередь», «на первый взгляд», «всё
  ещё», «тем самым», «в лучшем случае») и отрицания («не всегда», «не все»)
  не считаются.

Нарушения делают `ok` ложным (код выхода 1), предупреждения — нет: их стоит
проверить глазами.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, field

import regex
from pydantic import Field

from aiw_ru.antiplagiat import MarkedMatch, MarkedParagraph, coverage_for_matches, match_marked, match_problems
from aiw_ru.compat import jsre, trim
from aiw_ru.detect import AI_URL_RE, analyze
from aiw_ru.lexicon import phrase
from aiw_ru.markdown import (
    CODE_KINDS,
    FRONTMATTER_RE,
    Region,
    inline_regions,
    markdown_regions,
    mask_regions,
    quote_regions,
)
from aiw_ru.text import WORD_END, WORD_START, Prepared, Sentence, blank, blocks, prepare, sentences, service_ranges
from aiw_ru.types import ContextMode, Issue, Record


class Violation(Record):
    kind: str
    detail: str


class NumberSwap(Record):
    # Числа, обменявшиеся словами при них, в порядке исходника и как написаны.
    numbers: list[str]
    # Часть исходника с первым из чисел и часть правки, где оно оказалось.
    before: str
    after: str


class ValidationResult(Record):
    ok: bool
    violations: list[Violation]
    # Возможные подмены фактов, которые код выхода не меняют: проверить глазами.
    warnings: list[Violation] = Field(default_factory=list)
    # Перестановки чисел подробно; каждая есть и в `warnings` с видом «перестановка».
    swapped_numbers: list[NumberSwap] = Field(default_factory=list)
    issues_before: int
    issues_after: int
    marked_paragraphs: list[MarkedParagraph] | None = None
    marked_matches: list[MarkedMatch] | None = None


URL_RE = jsre('https?:\\/\\/[^\\s)>\\]»"]+', "g")
# После адреса идут знаки препинания или закрывающая кавычка атрибута.
URL_END_RE = jsre("[.,;:!?…']+$")
# Адрес ссылки в Markdown: [текст](адрес), в том числе относительный.
LINK_TARGET_RE = jsre("\\]\\([^)\\n]*\\)", "g")
LOOSE_URL_RE = jsre("https?:\\/\\/\\S+", "g")
NUMBER_RE = jsre("\\d+(?:[.,]\\d+)*", "g")
# Скобки после pandoc -t gfm бывают экранированы: \[12\]; сравниваются без обратной косой.
CITATION_RE = jsre("\\\\?\\[\\d+(?:[,;–-]\\s*\\d+)*(?:,\\s*с\\.\\s*\\d+(?:[–-]\\d+)?)?\\\\?\\]", "g")
PANDOC_RE = jsre("\\[-?@[^\\]\\n]+\\]", "g")
HEADING_SHAPE_RE = jsre("^#{1,6}(?=\\s)", "gm")

# Сколько сообщений одного вида показывать.
LIMIT = 5
# Что делать с числом из исходника, которое в правке повторено: проверить, к тому ли оно относится.
REPEAT_HINT = "сверь, что оно стоит при тех же словах"


def _all(pattern, text: str) -> list[str]:
    return [match.group() for match in pattern.finditer(text)]


def _frontmatter(text: str) -> str:
    match = FRONTMATTER_RE.search(text)
    return match.group().lstrip("\ufeff") if match else ""


def _service_texts(text: str) -> list[str]:
    """Служебные части статьи (service_ranges) построчно, без пустых строк и пробелов по краям."""
    lines: list[str] = []
    for start, end in service_ranges(text):
        lines.extend(line for line in (trim(raw_line) for raw_line in text[start:end].split("\n")) if line)
    return lines


def _region_values(text: str, regions: list[Region], kind: str) -> list[str]:
    return [text[r.start : r.end].replace("\r\n", "\n").rstrip("\n") for r in regions if r.kind == kind]


def _strip_code(text: str, regions: list[Region]) -> str:
    return blank(text, [(r.start, r.end) for r in regions if r.kind in CODE_KINDS])


def _without_ai_params(url: str) -> str:
    """Сохраняем путь, порядок, повторы, кодировку параметров и якорь в исходном виде."""
    address, hash_mark, fragment = url.partition("#")
    path, question, query = address.partition("?")
    if not question:
        return url
    # В HTML разделителем бывает &amp;. Первый из оставшихся параметров всегда идёт после ?.
    parts = regex.split(r"(&amp;|&)", query)
    kept: list[str] = []
    for index in range(0, len(parts), 2):
        if AI_URL_RE.fullmatch("?" + parts[index]):
            continue
        if kept:
            kept.append(parts[index - 1])
        kept.append(parts[index])
    return path + ("?" + "".join(kept) if kept else "") + hash_mark + fragment


def _urls(text: str) -> list[str]:
    return [_without_ai_params(URL_END_RE.sub("", url)) for url in _all(URL_RE, text)]


def _html_attribute(attribute: str) -> str:
    name, _, value = attribute.partition("=")
    if name.rstrip().lower() not in {"href", "src"}:
        return attribute
    url = value.strip()
    if url.startswith(('"', "'")):
        url = url[1:-1]
    return attribute.replace(url, _without_ai_params(url), 1)


def _local_link_targets(text: str, inline: list[Region]) -> list[str]:
    # Заголовок сверяется отдельно. Его правка не означает, что изменился адрес.
    text = mask_regions(text, [r for r in inline if r.kind == "заголовок ссылки"])
    # HTTP(S) сверяются отдельно, там разрешено убрать служебные параметры.
    targets = (target[2:-1].strip() for target in _all(LINK_TARGET_RE, text))
    return [target for target in targets if not target.lstrip("<").startswith(("http://", "https://"))]


def _numbers(text: str) -> list[str]:
    prose = LOOSE_URL_RE.sub("", text)
    return [number.replace(",", ".") for number in _all(NUMBER_RE, prose)]


def _multiset_diff(before: list[str], after: list[str]) -> tuple[list[str], list[str]]:
    remaining = Counter(before)
    added: list[str] = []
    for item in after:
        if remaining[item] > 0:
            remaining[item] -= 1
        else:
            added.append(item)
    missing = [item for item, count in remaining.items() for _ in range(count)]
    return missing, added


def _link_numbers(text: str) -> set[str]:
    """Числа в адресах: URL и цели ссылок Markdown."""
    targets = _all(LOOSE_URL_RE, text) + _all(LINK_TARGET_RE, text)
    return {number.replace(",", ".") for target in targets for number in _all(NUMBER_RE, target)}


def _report(kind: str, missing: list[str], added: list[str], violations: list[Violation]) -> None:
    violations.extend(Violation(kind=kind, detail=f"пропало или изменено: {item[:120]}") for item in missing[:LIMIT])
    violations.extend(Violation(kind=kind, detail=f"появилось: {item[:120]}") for item in added[:LIMIT])


def _compare_exact(kind: str, before: list[str], after: list[str], violations: list[Violation]) -> None:
    _report(kind, *_multiset_diff(before, after), violations)


def _compare_numbers(before: str, after: str, violations: list[Violation], warnings: list[Violation]) -> None:
    """Числа прозы. Число, перешедшее из адреса ссылки в её текст или обратно («[отчёт 2025](…/2025)»),
    не пропало и не появилось: оно было в документе и осталось в нём.

    Число из исходника, которое в правке встречается чаще, тоже не повреждение: так абзац получает
    конкретику из той же работы. Оно идёт предупреждением, потому что могло встать при чужих словах.
    Пропавшие числа считаются по счёту: число, заменённое другим числом из исходника, пропало."""
    before_numbers = _numbers(before)
    missing, added = _multiset_diff(before_numbers, _numbers(after))
    before_links, after_links = _link_numbers(before), _link_numbers(after)
    missing = [number for number in missing if number not in after_links]
    added = [number for number in added if number not in before_links]
    known = set(before_numbers)
    _report("число", missing, [number for number in added if number not in known], violations)
    repeated = list(dict.fromkeys(number for number in added if number in known))
    warnings.extend(
        Violation(kind="повтор числа", detail=f"{number} встречается чаще, чем в исходнике: {REPEAT_HINT}")
        for number in repeated[:LIMIT]
    )


# ─── Словари фактов ──────────────────────────────────────────────────────

WS = "[\\s\\u00A0]+"
# Слово не после дефиса: «во-вторых», «в-третьих» — не числа.
NO_HYPHEN = "(?<!-)"
# Не после отрицания «не»: «не всегда», «не может».
NOT_NEGATED = f"(?<!(?:^|[^\\p{{L}}])не{WS})"


@dataclass(frozen=True, slots=True)
class Numeral:
    key: str
    forms: str
    # Значение для сверки с числами цифрами; None — приблизительное («десятки»).
    value: float | None
    soft: bool = False


def _ordinal(stem: str) -> str:
    return f"{stem}(ый|ой|ая|ое|ые|ого|ому|ым|ыми|ых|ую|ом)"


def _cardinal(stem: str) -> str:
    return f"{stem}(ь|и|ью)"


_TEENS = ("одиннадцат", "двенадцат", "тринадцат", "четырнадцат", "пятнадцат")
_TEENS2 = ("шестнадцат", "семнадцат", "восемнадцат", "девятнадцат")
_HUNDREDS = (("пятьсот", "пяти", 500), ("шестьсот", "шести", 600), ("семьсот", "семи", 700))
_HUNDREDS2 = (("восемьсот", "восьми", 800), ("девятьсот", "девяти", 900))

NUMERALS: list[Numeral] = [
    Numeral("один", "(один|одна|одно|одного|одной|одному|одним|одною|одну|одном)", 1, soft=True),
    Numeral("два", "(два|две|двух|двум|двумя|оба|обе|обоих|обеих|обоим|обеим|обоими|обеими)", 2, soft=True),
    Numeral("три", "(три|трех|трем|тремя)", 3),
    Numeral("четыре", "(четыре|четырех|четырем|четырьмя)", 4),
    Numeral("пять", _cardinal("пят"), 5),
    Numeral("шесть", _cardinal("шест"), 6),
    Numeral("семь", "(семь|семи)", 7),
    Numeral("восемь", "(восемь|восьми|восемью|восьмью)", 8),
    Numeral("девять", _cardinal("девят"), 9),
    Numeral("десять", _cardinal("десят"), 10),
    *(Numeral(stem + "ь", _cardinal(stem), 11 + i) for i, stem in enumerate(_TEENS + _TEENS2)),
    Numeral("двадцать", _cardinal("двадцат"), 20),
    Numeral("тридцать", _cardinal("тридцат"), 30),
    Numeral("сорок", "(сорок|сорока)", 40),
    Numeral("пятьдесят", "(пятьдесят|пятидесяти|пятьюдесятью)", 50),
    Numeral("шестьдесят", "(шестьдесят|шестидесяти|шестьюдесятью)", 60),
    Numeral("семьдесят", "(семьдесят|семидесяти|семьюдесятью)", 70),
    Numeral("восемьдесят", "(восемьдесят|восьмидесяти|восемьюдесятью|восьмьюдесятью)", 80),
    Numeral("девяносто", "(девяносто|девяноста)", 90),
    Numeral("сто", "(сто|ста)", 100),
    Numeral("двести", "(двести|двухсот|двумстам|двумястами|двухстах)", 200),
    Numeral("триста", "(триста|трехсот|тремстам|тремястами|трехстах)", 300),
    Numeral("четыреста", "(четыреста|четырехсот|четыремстам|четырьмястами|четырехстах)", 400),
    *(
        Numeral(name, f"({name}|{oblique}сот|{oblique}стам|{oblique}стах)", value)
        for name, oblique, value in _HUNDREDS + _HUNDREDS2
    ),
    Numeral("тысяча", "тысяч(а|и|е|у|ей|ею|ам|ами|ах)?", 1000),
    Numeral("миллион", "миллион*", 1e6),
    Numeral("миллиард", "миллиард*", 1e9),
    Numeral("триллион", "триллион*", 1e12),
    Numeral("десяток", "десят(ок|ка|ку|ком|ке|ки|ков|кам|ками|ках)", None),
    Numeral("сотня", "(сотня|сотни|сотне|сотню|сотней|сотнею|сотням|сотнями|сотнях|сотен)", None),
    Numeral("дюжина", "дюжин*", 12),
    Numeral("полтора", "(полтора|полторы|полутора)", 1.5, soft=True),
    Numeral("половина", "половин(а|ы|е|у|ой|ою)", 0.5, soft=True),
    Numeral("треть", "трет(ь|и|ью)", None),
    Numeral("четверть", "четверт(ь|и|ью)", 0.25),
    Numeral("вдвое", "(вдвое|дважды)", 2, soft=True),
    Numeral("втрое", "(втрое|трижды)", 3),
    Numeral("вчетверо", "(вчетверо|четырежды)", 4),
    Numeral("впятеро", "впятеро", 5),
    Numeral("вдесятеро", "вдесятеро", 10),
    Numeral("второй", _ordinal("втор"), 2, soft=True),
    Numeral("третий", "треть(ий|я|е|и|его|ему|им|ими|их|ю|ем|ей)", 3),
    Numeral("четвертый", _ordinal("четверт"), 4),
    Numeral("пятый", _ordinal("пят"), 5),
    Numeral("шестой", _ordinal("шест"), 6),
    Numeral("седьмой", _ordinal("седьм"), 7),
    Numeral("восьмой", _ordinal("восьм"), 8),
    Numeral("девятый", _ordinal("девят"), 9),
    Numeral("десятый", _ordinal("десят"), 10),
    *(Numeral(stem + "ый", _ordinal(stem), 11 + i) for i, stem in enumerate(_TEENS + _TEENS2)),
    Numeral("двадцатый", _ordinal("двадцат"), 20),
    Numeral("тридцатый", _ordinal("тридцат"), 30),
    Numeral("сороковой", _ordinal("сороков"), 40),
    Numeral("пятидесятый", _ordinal("пятидесят"), 50),
    Numeral("шестидесятый", _ordinal("шестидесят"), 60),
    Numeral("семидесятый", _ordinal("семидесят"), 70),
    Numeral("восьмидесятый", _ordinal("восьмидесят"), 80),
    Numeral("девяностый", _ordinal("девяност"), 90),
    Numeral("сотый", _ordinal("сот"), 100),
    Numeral("тысячный", _ordinal("тысячн"), 1000),
]

MONTHS: list[tuple[str, str]] = [
    ("январь", "январ(ь|я|е|ю|ем)"),
    ("февраль", "феврал(ь|я|е|ю|ем)"),
    ("март", "март(а|е|у|ом)?"),
    ("апрель", "апрел(ь|я|е|ю|ем)"),
    ("май", "(май|мая|мае|маю|маем)"),
    ("июнь", "июн(ь|я|е|ю|ем)"),
    ("июль", "июл(ь|я|е|ю|ем)"),
    ("август", "август(а|е|у|ом)?"),
    ("сентябрь", "сентябр(ь|я|е|ю|ем)"),
    ("октябрь", "октябр(ь|я|е|ю|ем)"),
    ("ноябрь", "ноябр(ь|я|е|ю|ем)"),
    ("декабрь", "декабр(ь|я|е|ю|ем)"),
]

# Число после оговорки-границы: цифра или числительное («около 40», «до десяти»).
_NUMERAL_BODY = "|".join(numeral.forms.replace("*", "\\p{L}*") for numeral in NUMERALS)
AHEAD_NUMBER = f"(?={WS}(?:[~≈]?\\d|(?:{_NUMERAL_BODY}|нескольк\\p{{L}}*){WORD_END}))"
_NUMBER_WORD = f"(?:\\d+(?:[.,]\\d+)*|(?:{_NUMERAL_BODY}){WORD_END})"
_DASH = "[\\s\\u00A0]*[–—-][\\s\\u00A0]*"


def _word(spec: str, before: str = "", after: str = "") -> str:
    return f"{before}{phrase(spec)}{after}"


# Семейства оговорок: замена внутри семейства законна («обычно» → «как правило»).
_EXCEED = "превы(сил[аои]?|сит|сят|шал[аои]?|шает|шают)"
_AHEAD_DIGITS = rf"(?={WS}[~≈]?\d)"
HEDGES: list[tuple[str, str]] = [
    # Границы и интервалы — раньше одиночных «от», «до», чтобы интервал был одним местом.
    ("граница", f"{WORD_START}от{WS}{_NUMBER_WORD}{WS}до{WS}{_NUMBER_WORD}"),
    ("граница", f"(?<![\\d.,])\\d+(?:[.,]\\d+)?{_DASH}\\d+(?:[.,]\\d+)?"),
    ("граница", f"{WORD_START}(?:{_NUMERAL_BODY}){_DASH}(?:{_NUMERAL_BODY}){WORD_END}"),
    ("граница", f"{WORD_START}между{WS}{_NUMBER_WORD}{WS}и{WS}{_NUMBER_WORD}"),
    ("граница", _word("между", after=AHEAD_NUMBER)),
    # «Превышает один из лимитов» не задаёт числовой границы.
    ("до", _word(f"не {_EXCEED}", after=_AHEAD_DIGITS)),
    ("от", _word(_EXCEED, before=NOT_NEGATED, after=_AHEAD_DIGITS)),
    ("до", _word("(вплоть )?до( достижения)?", after=AHEAD_NUMBER)),
    (
        "до",
        _word("(менее|меньше|ниже|не (более|больше|выше|свыше))( чем)?|максимум", after=AHEAD_NUMBER),
    ),
    (
        "от",
        _word("(более|больше|выше|свыше|не (менее|меньше|ниже))( чем)?|(как )?минимум|от", after=AHEAD_NUMBER),
    ),
    ("приближение", _word("около|порядка|где-то|в районе", after=AHEAD_NUMBER)),
    ("приближение", _word("примерно|приблизительно|ориентировочно|почти|практически|плюс-минус")),
    ("среднее", _word("в среднем")),
    (
        "частота",
        _word("обычно|как правило|в большинстве случаев|чаще всего|часто|зачастую|нередко|преимущественно"),
    ),
    (
        "редкость",
        _word(
            "иногда|порой|подчас|временами|время от времени|в (ряде|некоторых|отдельных) случа(ев|ях)|"
            "в части (случаев|сценариев)|не всегда|не обязательно|необязательно|не во всех случаях|редко|изредка"
        ),
    ),
    (
        "вероятность",
        _word(
            "вероятно|вероятнее всего|по всей вероятности|вероятн(ый|ая|ое|ые|ого|ой|ую|ым|ых)|по-видимому|"
            "видимо|по всей видимости|судя по всему|скорее всего|предположительно|наверное|наверно|пожалуй|"
            "возможно|не исключено|по (предварительным |некоторым |нашим )?оценкам|ожида(ется|ются)|"
            "(мне |нам )?кажется,|похоже,|по-моему|на мой взгляд|по (моему|нашему) мнению|кмк|имхо|"
            "возмож(ен|на|ны)|применим(а|о|ы)?"
        ),
    ),
    # Модальность «может»: без морфологии не отличить возможность от умения.
    (
        "может",
        _word(
            "могу|можем|можете|может|могут|мог|могла|могло|могли|смогу|сможем|сможете|сможет|смогут|"
            "способ(ен|на|но|ны)",
            before=NOT_NEGATED,
            after=f"(?!{WS}показаться)",
        ),
    ),
]

# Семейства, которые вместе считаются одной модальностью: «может помочь» → «возможно, поможет».
FAMILY_GROUP = {"может": "вероятность"}

# Находки, при которых скилл вправе удалить предложение целиком.
REMOVABLE = frozenset(
    (
        "chatbot sycophancy cutoff placeholder future-narrative generic-conclusion significance "
        "vague-attribution lets reasoning acknowledgment narrated-candor hook social-closer launch-intro "
        "speculative-opener vague-endorsement novelty false-concession"
    ).split()
)

# Устойчивые обороты со словами-претензиями: претензией не считаются.
CLAIM_IDIOMS = jsre(
    "|".join(
        phrase(idiom)
        for idiom in (
            "в первую очередь",
            "на первый взгляд",
            "первым делом",
            "первое время",
            "все (равно|еще|же|больше|меньше|чаще|реже)",
            "все-таки",
            "как всегда",
            "тем самым",
            "самое время",
            "в лучшем случае",
            "прежде всего",
            "лучше всего",
        )
    ),
    "giu",
)

CLAIMS: list[tuple[str, str]] = [
    ("впервые", "впервые"),
    ("первый", "перв(ый|ая|ое|ые|ого|ой|ому|ым|ыми|ых|ую|ом)"),
    ("единственный", "единствен*"),
    ("уникальный", "уникальн*"),
    ("лучший", "(наи)?лучш(ий|ая|ее|ие|его|ей|ему|им|ими|их|ую|ем)"),
    ("всегда", "всегда|навсегда"),
    ("никогда", "никогда"),
    ("все", "все|всех|всем|всеми|весь|вся|всю"),
    ("никто", "никто|никого|никому|никем"),
    ("гарантирует", "гарантир*|гаранти(я|и|ю|ей|ям|ями|ях)"),
    (
        "доказано",
        "доказал|доказала|доказало|доказали|доказан|доказана|доказано|доказаны|доказанн*|доказыва*|доказать|докаж*",
    ),
    ("самый", "сам(ый|ая|ые|ых|ую|ыми)"),
    (
        "крупнейший",
        "крупнейш*|величайш*|сильнейш*|мощнейш*|новейш*|важнейш*|наивысш*|наибольш*|наименьш*",
    ),
    ("рекордный", "рекордн*|беспрецедентн*|непревзойденн*"),
    ("в мире", "в мире|во всем мире|по всему миру|на всей планете"),
    ("по всей стране", "по всей стране|во всей стране"),
]

# Вежливое «Вы» с заглавной — не имя.
POLITE = frozenset("вы вас вам вами ваш ваша ваше ваши вашего вашей вашему вашим вашими ваших вашу вашем".split())
# Одна сущность под разными именами.
ALIASES = {"ai": ("ии",), "ии": ("ai",)}


def _combined(entries: list[tuple[str, str]], flags: str = "giu") -> regex.Pattern[str]:
    """Один проход по тексту: у каждой записи своя именованная группа."""
    return jsre("|".join(f"(?P<g{i}>{source})" for i, (_, source) in enumerate(entries)), flags)


# Оговорки ищутся каждая своим выражением: общее выражение из всех семейств в разы медленнее.
HEDGE_RES = [jsre(source, "giu") for _, source in HEDGES]
NUMERAL_RE = _combined([(numeral.key, NO_HYPHEN + phrase(numeral.forms)) for numeral in NUMERALS])
MONTH_RE = _combined([(key, phrase(forms)) for key, forms in MONTHS])
DATE_RE = jsre(
    rf"(?<![\p{{L}}\d_.,-])(?P<day>0?[1-9]|[12]\d|3[01])[ \t\u00a0\u202f]+"
    rf"(?P<month>января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря){WORD_END}",
    "giu",
)
CLAIM_RE = _combined([(key, NO_HYPHEN + NOT_NEGATED + phrase(forms)) for key, forms in CLAIMS])
LETTERS_RE = jsre("\\p{L}+", "gu")
PART_RE = jsre("[\\p{L}\\p{N}]+", "gu")
LATIN_WORD_RE = jsre("\\p{Script=Latin}", "u")
# Беглая гласная перед последней согласной: «Павел», «Орёл», «Египет» (после ё→е).
FLEETING_RE = jsre("\\p{L}{2,}[ео][бвгджзклмнпрстфхцчшщ]$", "u")
# Аббревиатура: две и больше заглавных в начале слова («ГОСТ», «ГОСТа», «ИИ»).
UPPER_HEAD_RE = jsre("\\p{Lu}{2,}", "u")
# После двоеточия, точки с запятой и открывающей скобки или кавычки бывает заглавная
# у обычного слова («Итог: Модель…»); такие места считаются началом предложения.
OPENER_RE = jsre('[:;(«„“"][^\\p{L}\\p{N}\\n]*', "gu")
# После точки, «!», «?» и многоточия: разбивка на предложения детектора осторожнее
# («RLDD. Во-вторых» она принимает за инициал), а здесь лишнее начало безопасно.
AFTER_STOP_RE = jsre("[.!?…]+[^\\p{L}\\p{N}\\n]*", "gu")
LINE_LEAD_RE = jsre("(?:^|\\n)[^\\p{L}\\p{N}\\n]*(?:\\d{1,3}[.)][^\\p{L}\\p{N}\\n]*)?", "gu")


def _scan(patterns: list[regex.Pattern[str]], text: str) -> list[tuple[int, int, int]]:
    """Совпадения нескольких выражений без пересечений, как у одного выражения с альтернативами:
    левое раньше, при равном начале — выражение из списка раньше. Возвращает (начало, конец, номер).
    """
    found = sorted(
        (match.start(), index, match.end())
        for index, pattern in enumerate(patterns)
        for match in pattern.finditer(text)
    )
    matches: list[tuple[int, int, int]] = []
    for start, index, end in found:
        if matches and start < matches[-1][1]:
            continue
        matches.append((start, end, index))
    return matches


def _sentences(prepared: Prepared) -> list[Sentence]:
    """Предложения прозы, заголовков и списков, как их делит детектор: по блокам."""
    kinds = ("prose", "heading", "list")
    return [
        sentence for block in blocks(prepared) if block.kind in kinds for sentence in sentences(block.text, block.start)
    ]


def _index(match: regex.Match[str]) -> int:
    name = match.lastgroup
    if name is None or not name.startswith("g"):  # pragma: no cover — группы всегда именованные
        name = next(group for group, value in match.groupdict().items() if value is not None)
    return int(name[1:])


def _surface(prepared: Prepared, start: int, end: int) -> str:
    """Фрагмент исходного текста (с «ё» и без маскирования) по смещениям в `prepared.prose`."""
    if start >= end:
        return ""
    return prepared.source[prepared.to_source[start] : prepared.to_source[end - 1] + 1]


def _mask(text: str, pattern: regex.Pattern[str]) -> str:
    return pattern.sub(lambda match: " " * len(match.group()), text)


# ─── Оговорки ────────────────────────────────────────────────────────────

HEDGE_PART_RE = regex.compile(r";|,\s+(?:а|но|и|или)\s+", regex.IGNORECASE)
# «Цена упала до 17» и «плата выросла до 4, а доставка — до 18» описывают достигнутое значение.
REACHED_RE = jsre(
    rf"{NOT_NEGATED}{WORD_START}(?:упал[аои]?|(?:вы|воз)рос(?:л[аои])?|"
    r"(?:снизил|повысил|увеличил|уменьшил|сократил)(?:ся|[аои]сь))"
    r"\s+(?:до\s+\d+(?:[.,]\d+)?[^,;]*,\s+а\s+(?:\p{L}+\s+)+[—–-]\s+)?$",
    "iu",
)


def _group(family: str) -> str:
    return FAMILY_GROUP.get(family, family)


@dataclass(slots=True)
class _Hedge:
    start: int
    end: int
    family: str
    first: int
    last: int
    sentence: int
    part: int
    # У границы без цифр («до десяти») пустой список, у свободной оговорки — None.
    numbers: list[str] | None


@dataclass(slots=True)
class _Stack:
    hedges: list[_Hedge] = field(default_factory=list)

    def accepts(self, candidate: _Hedge) -> bool:
        return any(
            _group(hedge.family) == _group(candidate.family)
            and (hedge.numbers is None or candidate.numbers is None or hedge.numbers == candidate.numbers)
            for hedge in self.hedges
        )

    @property
    def only_modal(self) -> bool:
        return all(hedge.family == "может" for hedge in self.hedges)


@dataclass(slots=True)
class _Doc:
    prepared: Prepared
    sentence_starts: list[int]
    sentence_ends: list[int]
    part_words: list[frozenset[str]]
    stacks: list[_Stack]


def _hedge_doc(prepared: Prepared) -> _Doc:
    prose = prepared.prose
    doc_sentences = _sentences(prepared) or [Sentence(0, len(prose), prose, 0)]
    starts = [sentence.start for sentence in doc_sentences]
    ends = [sentence.end for sentence in doc_sentences]
    parts = sorted([*starts, *(match.end() for match in HEDGE_PART_RE.finditer(prose))])
    token_starts: list[int] = []
    token_ends: list[int] = []
    for match in PART_RE.finditer(prose):
        token_starts.append(match.start())
        token_ends.append(match.end())
    hedges: list[_Hedge] = []
    for start, end, family_index in _scan(HEDGE_RES, prose):
        first = bisect_right(token_ends, start)
        last = max(first, bisect_left(token_starts, end) - 1)
        sentence = max(0, bisect_right(starts, start) - 1)
        part = max(0, bisect_right(parts, start) - 1)
        family = HEDGES[family_index][0]
        # У интервала числа внутри оговорки, у «до 12» и «примерно 12» — сразу за ней.
        numbers = _numbers(prose[start:end]) if family in {"граница", "от", "до"} else None
        if family in {"до", "от", "приближение", "среднее"} and last + 1 < len(token_starts):
            number = SWAP_NUMBER_RE.match(prose, token_starts[last + 1], ends[sentence])
            if number:
                numbers = _numbers(number.group())
        hedges.append(_Hedge(start, end, family, first, last, sentence, part, numbers))
    # Убираем слова оговорок, сохраняя числа интервалов.
    spans = [word.span() for hedge in hedges for word in LETTERS_RE.finditer(prose, hedge.start, hedge.end)]
    context = blank(prose, spans)
    part_words = [
        frozenset(word.lower() for word in PART_RE.findall(context, start, end)) - SWAP_STOP_WORDS
        for start, end in zip(parts, [*parts[1:], len(prose)], strict=True)
    ]
    stacks: list[_Stack] = []
    for hedge in hedges:
        previous = stacks[-1].hedges[-1] if stacks else None
        # У «обычно до 12» две независимые оговорки. Сохранив «обычно», нельзя убрать границу.
        if (
            previous is not None
            and previous.part == hedge.part
            and previous.numbers is None
            and hedge.numbers is None
            and hedge.first - previous.last - 1 <= 3
        ):
            stacks[-1].hedges.append(hedge)
        else:
            stacks.append(_Stack([hedge]))
    return _Doc(prepared, starts, ends, part_words, stacks)


def _exempt(doc: _Doc, stack: _Stack, issues: list[Issue]) -> bool:
    """Стопка внутри находки детектора или в предложении, которое скилл вправе удалить."""
    prepared = doc.prepared
    for hedge in stack.hedges:
        hedge_start, hedge_end = prepared.to_source[hedge.start], prepared.to_source[hedge.end]
        sentence_start = prepared.to_source[doc.sentence_starts[hedge.sentence]]
        sentence_end = prepared.to_source[doc.sentence_ends[hedge.sentence]]
        for issue in issues:
            issue_start, issue_end = issue.index, issue.index + len(issue.text)
            if issue_start < hedge_end and hedge_start < issue_end:
                return True
            if issue.type in REMOVABLE and sentence_start <= issue_start < sentence_end:
                return True
    return False


def _match(stacks: list[_Stack], before: _Doc, after: _Doc) -> dict[int, _Hedge]:
    """Паросочетание стопок исходника с оговорками правки по номеру стопки.

    Если оба утверждения сохранились, перенос оговорки с одного на другое виден и при
    одинаковых числах. При пересказе, разбивке и склейке сходство задаёт порядок перебора.
    """

    originals, revisions = set(before.part_words), set(after.part_words)
    candidates = [hedge for stack in after.stacks for hedge in stack.hedges]
    options: list[list[int]] = []
    priority: list[float] = []
    for stack in stacks:
        left = before.part_words[stack.hedges[0].part]
        scores: dict[int, float] = {}
        for j, candidate in enumerate(candidates):
            if not stack.accepts(candidate):
                continue
            right = after.part_words[candidate.part]
            if left and right and left != right:
                retained = left in revisions, right in originals
                if all(retained) or (any(retained) and left.isdisjoint(right)):
                    continue
            scores[j] = len(left & right) / len(left | right) if left or right else 0
        options.append(sorted(scores, key=scores.__getitem__, reverse=True))
        priority.append(max(scores.values(), default=0))
    owner: dict[int, int] = {}

    def augment(i: int, seen: set[int]) -> bool:
        for j in options[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    # При нехватке пар оставляем за неизменённой фразой её собственную оговорку.
    for i in sorted(range(len(stacks)), key=priority.__getitem__, reverse=True):
        augment(i, set())
    return {i: candidates[j] for j, i in owner.items()}


def _snippet(doc: _Doc, hedge: _Hedge, width: int = 100) -> str:
    sentence_start, sentence_end = doc.sentence_starts[hedge.sentence], doc.sentence_ends[hedge.sentence]
    lo = max(sentence_start, min(hedge.start - width // 2, sentence_end - width))
    hi = min(sentence_end, lo + width)
    text = " ".join(_surface(doc.prepared, lo, hi).split())
    return ("…" if lo > sentence_start else "") + text + ("…" if hi < sentence_end else "")


def _check_hedges(
    before_prepared: Prepared,
    after_prepared: Prepared,
    issues: list[Issue],
    violations: list[Violation],
    warnings: list[Violation],
) -> None:
    before_doc, after_doc = _hedge_doc(before_prepared), _hedge_doc(after_prepared)
    stacks = [stack for stack in before_doc.stacks if not _exempt(before_doc, stack, issues)]
    matches = _match(stacks, before_doc, after_doc)
    for i, stack in enumerate(stacks):
        hedge = stack.hedges[0]
        if candidate := matches.get(i):
            # Оба утверждения переписаны. Общие слова нашлись только в других частях текста.
            left, right = before_doc.part_words[hedge.part], after_doc.part_words[candidate.part]
            if (
                left.isdisjoint(right)
                and any(left & part for part in after_doc.part_words)
                and any(right & part for part in before_doc.part_words)
            ):
                detail = f"проверьте, к тому ли утверждению относится оговорка «{_snippet(before_doc, hedge)}»"
                warnings.append(Violation(kind="оговорка", detail=detail))
            continue
        detail = (
            f"пропала «{' '.join(_surface(before_prepared, hedge.start, hedge.end).split())}»: "
            f"{_snippet(before_doc, hedge)}"
        )
        reached = before_prepared.prose[hedge.start : hedge.end].lower() == "до" and REACHED_RE.search(
            before_prepared.prose, before_doc.sentence_starts[hedge.sentence], hedge.start
        )
        (warnings if stack.only_modal or reached else violations).append(Violation(kind="оговорка", detail=detail))


# ─── Имена, числа словами, месяцы, утверждения ──────────────────────────


def _starts(prepared: Prepared) -> set[int]:
    """Смещения слов, у которых заглавная буква ничего не говорит: начала предложений и строк."""
    prose = prepared.prose
    starts: set[int] = set()
    for sentence in _sentences(prepared):
        match = LETTERS_RE.search(prose, sentence.start, sentence.end)
        if match:
            starts.add(match.start())
    for pattern in (LINE_LEAD_RE, OPENER_RE, AFTER_STOP_RE):
        for match in pattern.finditer(prose):
            starts.add(match.end())
    return starts


def _common_prefix(left: str, right: str) -> int:
    length = 0
    for left_char, right_char in zip(left, right, strict=False):
        if left_char != right_char:
            break
        length += 1
    return length


def _same_stem(left: str, right: str) -> bool:
    """Одно слово в разных падежах: общее начало без последних двух букв короткого слова."""
    short = min(len(left), len(right))
    common = _common_prefix(left, right)
    if short <= 3:
        return common == short and max(len(left), len(right)) - short <= 3
    return common >= max(3, short - 2)


class _Vocabulary:
    """Слова исходника (с кодом, цитатами и URL) для сверки имён.

    Для слов с беглой гласной в конце основы хранится и форма без неё: «Орёл» → «орл»,
    чтобы «Орла» совпало по началу.
    """

    def __init__(self, text: str) -> None:
        self.sequence = [word.lower() for word in LETTERS_RE.findall(text)]
        self.words = set(self.sequence)
        self.buckets: dict[str, list[str]] = {}
        for word in self.words:
            forms = [word, word[:-2] + word[-1]] if FLEETING_RE.search(word) else [word]
            for form in forms:
                self.buckets.setdefault(form[:2], []).append(form)

    def covers(self, word: str) -> bool:
        if word in self.words or any(alias in self.words for alias in ALIASES.get(word, ())):
            return True
        return any(_same_stem(word, known) for known in self.buckets.get(word[:2], ()))

    def acronym(self, letters: str) -> bool:
        """Аббревиатура из первых букв подряд идущих слов: «искусственный интеллект» → «ИИ»."""
        length = len(letters)
        if not 2 <= length <= 6:
            return False
        sequence = self.sequence
        return any(
            all(sequence[i + k][0] == letters[k] for k in range(length)) for i in range(len(sequence) - length + 1)
        )


def _check_names(before_prepared: Prepared, after_prepared: Prepared, violations: list[Violation]) -> None:
    vocab = _Vocabulary(before_prepared.text)
    starts = _starts(after_prepared)
    seen: set[str] = set()
    added: list[str] = []
    for match in LETTERS_RE.finditer(after_prepared.prose):
        word = match.group()
        if len(word) < 2:
            continue
        lowered = word.lower()
        upper_head = UPPER_HEAD_RE.match(word)
        abbreviation = upper_head is not None
        latin = bool(LATIN_WORD_RE.search(word))
        if not (latin or abbreviation or (word[0].isupper() and match.start() not in starts)):
            continue
        if lowered in POLITE or lowered in seen:
            continue
        seen.add(lowered)
        if vocab.covers(lowered):
            continue
        if upper_head is not None and not latin and vocab.acronym(upper_head.group().lower()):
            continue
        added.append(_surface(after_prepared, match.start(), match.end()))
    violations.extend(Violation(kind="имя", detail=f"появилось: {name}") for name in added[:LIMIT])


def _values(text: str) -> set[float]:
    values: set[float] = set()
    for number in _numbers(text):
        try:
            values.add(float(number))
        except ValueError:
            continue
    return values


def _check_numerals(
    before_prepared: Prepared,
    after_prepared: Prepared,
    before: str,
    violations: list[Violation],
    warnings: list[Violation],
) -> None:
    known = {NUMERALS[_index(match)].key for match in NUMERAL_RE.finditer(before_prepared.text)}
    values = _values(before)
    reported: set[str] = set()
    hard: list[str] = []
    soft: list[str] = []
    for match in NUMERAL_RE.finditer(after_prepared.prose):
        numeral = NUMERALS[_index(match)]
        if numeral.key in known or numeral.key in reported or (numeral.value is not None and numeral.value in values):
            continue
        reported.add(numeral.key)
        (soft if numeral.soft else hard).append(_surface(after_prepared, match.start(), match.end()))
    violations.extend(Violation(kind="число словами", detail=f"появилось: {word}") for word in hard[:LIMIT])
    warnings.extend(Violation(kind="число словами", detail=f"появилось: {word}") for word in soft[:LIMIT])

    months = {MONTHS[_index(match)][0] for match in MONTH_RE.finditer(before_prepared.text)}
    added: list[str] = []
    for match in MONTH_RE.finditer(after_prepared.prose):
        key = MONTHS[_index(match)][0]
        if key not in months:
            months.add(key)
            added.append(_surface(after_prepared, match.start(), match.end()))
    violations.extend(Violation(kind="месяц", detail=f"появилось: {month}") for month in added[:LIMIT])


def _dates(prepared: Prepared) -> list[tuple[int, str]]:
    return [(int(m["day"]), m["month"].lower()) for m in DATE_RE.finditer(prepared.prose)]


def _check_dates(before: Prepared, after: Prepared, warnings: list[Violation]) -> None:
    original = Counter(_dates(before))
    revised = Counter(_dates(after))
    missing, added = original - revised, revised - original
    known_days = {day for day, _ in original}
    known_months = {month for _, month in original}
    replacements = [
        (day, month)
        for day, month in added
        if (day, month) not in original and day in known_days and month in known_months
    ]
    if missing and replacements:
        old = ", ".join(f"{day} {month}" for day, month in list(missing)[:LIMIT])
        new = ", ".join(f"{day} {month}" for day, month in replacements[:LIMIT])
        warnings.append(Violation(kind="дата", detail=f"было «{old}», стало «{new}»"))


def _claims(prepared: Prepared) -> tuple[Counter[str], dict[str, str]]:
    text = _mask(prepared.prose, CLAIM_IDIOMS)
    count: Counter[str] = Counter()
    surface: dict[str, str] = {}
    for match in CLAIM_RE.finditer(text):
        key = CLAIMS[_index(match)][0]
        count[key] += 1
        surface[key] = _surface(prepared, match.start(), match.end())
    return count, surface


def _check_claims(before_prepared: Prepared, after_prepared: Prepared, warnings: list[Violation]) -> None:
    before_counts, _ = _claims(before_prepared)
    after_counts, surface = _claims(after_prepared)
    for key, count in after_counts.items():
        if count <= before_counts[key]:
            continue
        word = surface[key].lower()
        detail = (
            f"появилось: {word}"
            if before_counts[key] == 0
            else f"стало больше «{word}»: {before_counts[key]} → {count}"
        )
        warnings.append(Violation(kind="утверждение", detail=detail))


# ─── Смысл: отрицания, единицы, роли ────────────────────────────────────
# Эти проверки неточны, поэтому дают только предупреждения: деление и слияние предложений,
# перестановка частей и обороты вместо придаточных их не задевают, но законный пересказ
# («не принял» → «отказался принять») может задеть.

NEGATIONS = frozenset({"не", "ни"})
# Столько имён должны сменить падеж, чтобы правка выглядела как подмена ролей.
ROLE_MIN_NAMES = 2
# Связка однородных слов в перечне: запятая, «и», «или», «либо», «да».
COORDINATION = r"\s*(?:,\s*|\s(?:и|или|либо|да)\s+)"
# Слова после «не», с которыми снятое отрицание — правка штампа («не просто X, а Y»), а не смысла.
NEGATION_IDIOMS = frozenset(
    {"просто", "только", "столько", "так", "менее", "более", "раз", "всегда", "совсем", "очень", "то", "же", "бы", "ли"}
)
NUMBER_UNIT_RE = regex.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s?(%|₽|\$|€|\p{L}+)")
# Сокращения единиц. Однобуквенных («м», «г», «с») нет: «2020 г.» и «с коллегами» не единицы.
UNIT_ABBREVIATIONS = {
    "мс": "миллисекунд",
    "см": "сантиметр",
    "мм": "миллиметр",
    "км": "километр",
    "мг": "миллиграмм",
    "кг": "килограмм",
    "мл": "миллилитр",
    "кб": "килобайт",
    "мб": "мегабайт",
    "гб": "гигабайт",
    "тб": "терабайт",
    "квт": "киловатт",
    "кгц": "килогерц",
    "мгц": "мегагерц",
    "ггц": "гигагерц",
    "гц": "герц",
    "мин": "минут",
    "сек": "секунд",
    "руб": "рубл",
    "%": "процент",
    "₽": "рубл",
    "$": "доллар",
    "€": "евро",
}
# Основы единиц, длинные раньше коротких: «сантиметр» не должен стать «метром».
UNIT_STEMS = (
    "миллисекунд",
    "сантиметр",
    "миллиметр",
    "километр",
    "миллиграмм",
    "килограмм",
    "миллилитр",
    "килобайт",
    "мегабайт",
    "гигабайт",
    "терабайт",
    "киловатт",
    "килогерц",
    "мегагерц",
    "гигагерц",
    "процент",
    "секунд",
    "минут",
    "грамм",
    "литр",
    "метр",
    "тонн",
    "байт",
    "вольт",
    "ампер",
    "ватт",
    "герц",
    "градус",
    "рубл",
    "доллар",
    "евро",
    "недел",
    "месяц",
)
# Короткие единицы только в этих формах: иначе «частей» стало бы «часом».
UNIT_FORMS = {
    "час": {"час", "часа", "часов", "часу", "часам"},
    "день": {"день", "дня", "дней", "дням", "днях"},
    "год": {"год", "года", "годов", "году", "лет"},
    "сутки": {"сутки", "суток"},
}


def _negations(prepared: Prepared) -> tuple[list[tuple[str, str, int]], list[str]]:
    """Слова после «не» и «ни» (частица, слово, смещение) и остальные слова прозы в нижнем регистре."""
    matches = list(LETTERS_RE.finditer(prepared.prose))
    negated: list[tuple[str, str, int]] = []
    plain: list[str] = []
    for index, match in enumerate(matches):
        word = match.group().lower()
        if word in NEGATIONS:
            continue
        previous = matches[index - 1].group().lower() if index else ""
        if previous in NEGATIONS:
            negated.append((previous, word, matches[index - 1].start()))
        else:
            plain.append(word)
    return negated, plain


def _covered(word: str, words: list[str]) -> bool:
    return any(_same_stem(word, other) for other in words)


def _check_negations(before_prepared: Prepared, after_prepared: Prepared, warnings: list[Violation]) -> None:
    """Отрицание появилось у слова, которое было без него, или пропало у слова, которое осталось."""
    before_negated, before_plain = _negations(before_prepared)
    after_negated, after_plain = _negations(after_prepared)
    before_words = [word for _, word, _ in before_negated]
    after_words = [word for _, word, _ in after_negated]
    details: list[str] = []
    for particle, word, start in after_negated:
        if word not in NEGATION_IDIOMS and not _covered(word, before_words) and _covered(word, before_plain):
            details.append(f"появилось: «{_surface(after_prepared, start, start + len(particle) + 1 + len(word))}»")
    for particle, word, start in before_negated:
        if word not in NEGATION_IDIOMS and not _covered(word, after_words) and _covered(word, after_plain):
            details.append(f"пропало: «{_surface(before_prepared, start, start + len(particle) + 1 + len(word))}»")
    warnings.extend(Violation(kind="отрицание", detail=detail) for detail in list(dict.fromkeys(details))[:LIMIT])


def _unit(word: str) -> str | None:
    lowered = word.lower()
    if lowered in UNIT_ABBREVIATIONS:
        return UNIT_ABBREVIATIONS[lowered]
    for unit, forms in UNIT_FORMS.items():
        if lowered in forms:
            return unit
    return next((stem for stem in UNIT_STEMS if lowered.startswith(stem)), None)


def _number_units(prepared: Prepared) -> dict[str, dict[str, str]]:
    """Число → единицы после него (основа → слово, как в тексте)."""
    units: dict[str, dict[str, str]] = {}
    for match in NUMBER_UNIT_RE.finditer(prepared.prose):
        unit = _unit(match.group(2))
        if unit is not None:
            number = match.group(1).replace(",", ".")
            units.setdefault(number, {}).setdefault(unit, _surface(prepared, match.start(2), match.end(2)))
    return units


def _check_units(before_prepared: Prepared, after_prepared: Prepared, warnings: list[Violation]) -> None:
    """Число осталось, а единица после него другая: «12 метров» → «12 сантиметров»."""
    before_units, after_units = _number_units(before_prepared), _number_units(after_prepared)
    details = [
        f"у числа {number}: {next(iter(before_units[number].values()))} → {next(iter(units.values()))}"
        for number, units in after_units.items()
        if number in before_units and not set(units) & set(before_units[number])
    ]
    warnings.extend(Violation(kind="единица", detail=detail) for detail in details[:LIMIT])


def _capitalized(prepared: Prepared) -> list[tuple[str, bool]]:
    """Слова кириллицей с заглавной буквы (без аббревиатур): слово и стоит ли оно в начале предложения."""
    starts = _starts(prepared)
    found: list[tuple[str, bool]] = []
    for match in LETTERS_RE.finditer(prepared.prose):
        word = _surface(prepared, match.start(), match.end())
        if len(word) >= 2 and word[0].isupper() and not UPPER_HEAD_RE.match(word) and not LATIN_WORD_RE.search(word):
            found.append((word, match.start() in starts))
    return found


def _coordinated(text: str, first: str, second: str) -> bool:
    """Два слова стоят одним перечнем: «Иванова и Петрова», «Казань, Самара», «Олег или Нина»."""
    left, right = regex.escape(first.lower()), regex.escape(second.lower())
    pattern = rf"(?<!\w)(?:{left}{COORDINATION}{right}|{right}{COORDINATION}{left})(?!\w)"
    return regex.search(pattern, text.lower()) is not None


def _check_roles(before_prepared: Prepared, after_prepared: Prepared, warnings: list[Violation]) -> None:
    """Имя осталось, но в другом падеже: «Олег передал ключ Нине» → «Нина передала ключ Олегу»."""
    before_words, after_words = _capitalized(before_prepared), _capitalized(after_prepared)
    # Имя — слово с заглавной не в начале предложения хотя бы в одном из текстов.
    names = [word.lower() for word, at_start in before_words + after_words if not at_start]
    changed: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name in names:
        if any(_same_stem(name, done) for done in seen):
            continue
        seen.add(name)
        before_forms = list(dict.fromkeys(word for word, _ in before_words if _same_stem(word.lower(), name)))
        after_forms = list(dict.fromkeys(word for word, _ in after_words if _same_stem(word.lower(), name)))
        lost = [form for form in before_forms if form not in after_forms]
        new = [form for form in after_forms if form not in before_forms]
        if lost and new:
            changed.append((lost[0], new[0]))
    # Имена одного перечня играют одну роль и меняют падеж вместе («по данным Иванова и Петрова» →
    # «Иванов и Петров показали»): такие считаются одним именем.
    groups: list[list[tuple[str, str]]] = []
    for pair in changed:
        joined = [
            group
            for group in groups
            if any(
                _coordinated(before_prepared.source, pair[0], other[0])
                or _coordinated(after_prepared.source, pair[1], other[1])
                for other in group
            )
        ]
        merged = [pair] + [other for group in joined for other in group]
        groups = [group for group in groups if group not in joined] + [merged]
    # Одно имя в другом падеже — обычная правка («Москва» → «в Москве»); подмену ролей выдают
    # хотя бы два имени в разных ролях, сменивших падеж в одной правке.
    if len(groups) >= ROLE_MIN_NAMES:
        details = [f"{lost} → {new}: имя в другом падеже, проверьте, кто что делает" for lost, new in changed]
        warnings.extend(Violation(kind="роль", detail=detail) for detail in details[:LIMIT])


# ─── Перестановка чисел ─────────────────────────────────────────────────
# Числа на месте, но стоят при чужих словах. Текст режется на части, опора числа — слова его
# части. Сверяются только числа, которые встречаются в тексте один раз и стоят в своей части
# одни: иначе не понять, к какому числу относится слово.

# Число с разрядами через пробел («12 400») или обычное, с дробной частью и датой («12.03.2026»).
SWAP_NUMBER_RE = regex.compile(r"(?<![\p{L}\p{N}.,])(?:\d{1,3}(?:[ \u00A0\u202F]\d{3})+(?!\d)|\d+)(?:[.,]\d+)*")
# Границы частей: конец предложения, перевод строки, точка с запятой, запятая не в числе, союзы.
# Двоеточие не граница: в «Кира: 12 400» имя и число из одной части.
SWAP_PART_RE = regex.compile(r"[.!?…]+(?=\s|$)|[;\n]|,(?!\d)|\s(?:и|а|но|или)\s", regex.IGNORECASE)
# Служебные слова опорой не считаются: они есть почти в каждой части.
SWAP_STOP_WORDS = frozenset(
    (
        "в во на по до от из за со ко об обо при для без под над про через после перед между около у "
        "и а но или либо же ли бы не ни то это этот эта эти тот та те так как что чем тоже также "
        "еще уже всего лишь только его ее их он она оно они мы вы ты"
    ).split()
)
# Счётные слова и сокращения ходят вместе с числом, как единицы.
SWAP_COUNT_WORDS = frozenset("тыс млн млрд трлн шт чел раз раза".split())
SWAP_COUNT_STEMS = ("тысяч", "миллион", "миллиард", "триллион", "штук", "человек")


@dataclass(slots=True)
class _NumberPart:
    # Число как написано и границы его части в `prepared.prose`.
    number: str
    start: int
    end: int
    words: list[str]


def _anchor(word: str) -> bool:
    return (
        len(word) >= 2
        and word not in SWAP_STOP_WORDS
        and word not in SWAP_COUNT_WORDS
        and not word.startswith(SWAP_COUNT_STEMS)
        and _unit(word) is None
    )


def _keep_newlines(match: regex.Match[str]) -> str:
    return "".join(char if char == "\n" else " " for char in match.group())


def _number_parts(prepared: Prepared) -> dict[str, _NumberPart]:
    """Число (ключ без пробелов, с точкой) → часть, где оно стоит одно; только числа, встреченные один раз."""
    # Номера пунктов списка («1.», «2)») не числа текста: при перестановке пунктов они остаются на месте.
    prose = LINE_LEAD_RE.sub(_keep_newlines, prepared.prose)
    seen: Counter[str] = Counter()
    alone: dict[str, _NumberPart] = {}
    bounds = [0, *(position for match in SWAP_PART_RE.finditer(prose) for position in match.span()), len(prose)]
    for start, end in zip(bounds[::2], bounds[1::2], strict=True):
        numbers = list(SWAP_NUMBER_RE.finditer(prose, start, end))
        keys = ["".join(match.group().split()).replace(",", ".") for match in numbers]
        seen.update(keys)
        if len(numbers) != 1:
            continue
        letters = list(LETTERS_RE.finditer(prose, start, end))
        first = min(numbers[0].start(), letters[0].start()) if letters else numbers[0].start()
        last = max(numbers[0].end(), letters[-1].end()) if letters else numbers[0].end()
        number = " ".join(_surface(prepared, numbers[0].start(), numbers[0].end()).split())
        words = [word for word in (match.group().lower() for match in letters) if _anchor(word)]
        alone[keys[0]] = _NumberPart(number, first, last, words)
    return {key: part for key, part in alone.items() if seen[key] == 1}


def _without(words: list[str], others: list[str]) -> list[str]:
    """Слова, которых нет среди `others` ни в какой форме."""
    return [word for word in words if not _covered(word, others)]


def _moved(before: dict[str, _NumberPart], after: dict[str, _NumberPart]) -> dict[str, str]:
    """Число → число, на чьё место оно встало: в правке при нём нет ни одного своего слова, но есть
    слова другого числа. Если подходят два места поровну, число пропускается."""
    common = [key for key in before if key in after]
    moved: dict[str, str] = {}
    for key in common:
        now = after[key].words
        best: list[tuple[int, str]] = []
        for other in common:
            if other == key:
                continue
            own = _without(before[key].words, before[other].words)
            if not own or any(_covered(word, now) for word in own):
                continue
            taken = [word for word in _without(before[other].words, before[key].words) if _covered(word, now)]
            if taken:
                best.append((len(taken), other))
        best.sort(reverse=True)
        if best and (len(best) == 1 or best[0][0] > best[1][0]):
            moved[key] = best[0][1]
    return moved


def _check_swaps(before_prepared: Prepared, after_prepared: Prepared, warnings: list[Violation]) -> list[NumberSwap]:
    """Замкнутые обмены чисел: пара («30 и 50») или цикл («40 → 70 → 90 → 40»).

    Одно число, оказавшееся в новом окружении, чаще всего даёт пересказ, а не подмена, поэтому
    сообщается только цепочка, которая вернулась к первому числу.
    """
    before, after = _number_parts(before_prepared), _number_parts(after_prepared)
    moved = _moved(before, after)
    order = {key: index for index, key in enumerate(before)}
    reported: set[str] = set()
    swaps: list[NumberSwap] = []
    for key in before:
        if key not in moved or key in reported:
            continue
        cycle = [key]
        while moved.get(cycle[-1]) in moved and moved[cycle[-1]] not in cycle:
            cycle.append(moved[cycle[-1]])
        if moved.get(cycle[-1]) != key:
            continue
        reported.update(cycle)
        cycle.sort(key=order.__getitem__)
        first_before, first_after = before[cycle[0]], after[cycle[0]]
        swaps.append(
            NumberSwap(
                numbers=[before[number].number for number in cycle],
                before=" ".join(_surface(before_prepared, first_before.start, first_before.end).split()),
                after=" ".join(_surface(after_prepared, first_after.start, first_after.end).split()),
            )
        )
    for swap in swaps[:LIMIT]:
        numbers = ", ".join(swap.numbers[:-1]) + " и " + swap.numbers[-1]
        detail = f"{numbers} поменялись местами: было «{swap.before}», стало «{swap.after}»"
        warnings.append(Violation(kind="перестановка", detail=detail))
    return swaps


def validate(
    before: str, after: str, context: ContextMode = "general", marked: list[str] | None = None
) -> ValidationResult:
    """Сохранность правки и, если передана разметка, покрытие подсвеченных абзацев."""
    before, after = before.replace("\r\n", "\n"), after.replace("\r\n", "\n")
    violations: list[Violation] = []
    warnings: list[Violation] = []
    if _frontmatter(before) != _frontmatter(after):
        violations.append(Violation(kind="yaml", detail="YAML-шапка изменена"))
    before_regions, after_regions = markdown_regions(before), markdown_regions(after)
    for kind in ("код", "инлайн-код", "таблица", "цитата-блок"):
        _compare_exact(
            kind, _region_values(before, before_regions, kind), _region_values(after, after_regions, kind), violations
        )
    before_no_code, after_no_code = _strip_code(before, before_regions), _strip_code(after, after_regions)
    before_inline, after_inline = inline_regions(before_no_code), inline_regions(after_no_code)
    for kind in ("формула", "атрибут HTML", "заголовок ссылки"):
        original = _region_values(before, before_inline, kind)
        revised = _region_values(after, after_inline, kind)
        if kind == "атрибут HTML":
            # В адресах внутри тегов тоже можно удалить метку ИИ-инструмента.
            original = [_html_attribute(value) for value in original]
            revised = [_html_attribute(value) for value in revised]
        _compare_exact(kind, original, revised, violations)
    _compare_exact("URL", _urls(before_no_code), _urls(after_no_code), violations)
    _compare_exact(
        "адрес ссылки",
        _local_link_targets(before_no_code, before_inline),
        _local_link_targets(after_no_code, after_inline),
        violations,
    )
    _compare_exact(
        "ссылка на литературу",
        [citation.replace("\\", "") for citation in _all(CITATION_RE, before_no_code)],
        [citation.replace("\\", "") for citation in _all(CITATION_RE, after_no_code)],
        violations,
    )
    # Список литературы, ключевые слова, английская аннотация и сведения об авторах — защищённое
    # содержимое, как YAML-шапка; prose их не видит, поэтому сверяются целиком.
    _compare_exact("служебная часть", _service_texts(before), _service_texts(after), violations)
    _compare_exact("ссылка pandoc", _all(PANDOC_RE, before_no_code), _all(PANDOC_RE, after_no_code), violations)
    before_quotes = mask_regions(before_no_code, before_inline)
    after_quotes = mask_regions(after_no_code, after_inline)
    _compare_exact(
        "цитата",
        [before_no_code[r.start + 1 : r.end - 1] for r in quote_regions(before_quotes)],
        [after_no_code[r.start + 1 : r.end - 1] for r in quote_regions(after_quotes)],
        violations,
    )
    _compare_numbers(before_no_code, after_no_code, violations, warnings)
    before_headings = " ".join(_all(HEADING_SHAPE_RE, before_no_code))
    after_headings = " ".join(_all(HEADING_SHAPE_RE, after_no_code))
    if before_headings != after_headings:
        violations.append(
            Violation(
                kind="заголовки",
                detail=f"структура заголовков изменилась: [{before_headings}] → [{after_headings}]",
            )
        )

    analysis = analyze(before, context)
    before_prepared, after_prepared = prepare(before), prepare(after)
    _check_hedges(before_prepared, after_prepared, analysis.issues, violations, warnings)
    _check_names(before_prepared, after_prepared, violations)
    _check_numerals(before_prepared, after_prepared, before_no_code, violations, warnings)
    _check_dates(before_prepared, after_prepared, warnings)
    _check_claims(before_prepared, after_prepared, warnings)
    _check_negations(before_prepared, after_prepared, warnings)
    _check_units(before_prepared, after_prepared, warnings)
    _check_roles(before_prepared, after_prepared, warnings)
    swapped = _check_swaps(before_prepared, after_prepared, warnings)

    issues_before = len(analysis.issues)
    issues_after = len(analyze(after, context).issues)
    if issues_after > issues_before:
        violations.append(Violation(kind="находки", detail=f"находок стало больше: {issues_before} → {issues_after}"))
    matches = match_marked(before, marked) if marked is not None else None
    coverage = coverage_for_matches(before, after, matches) if matches is not None else None
    warnings.extend(Violation(kind="сопоставление карты", detail=problem) for problem in match_problems(matches or []))
    for paragraph in coverage or []:
        if not paragraph.warn:
            continue
        preview = trim(paragraph.text[:80])
        warnings.append(Violation(kind="красный абзац без правки", detail=f"строка {paragraph.line}: «{preview}…»"))
    return ValidationResult(
        ok=not violations,
        violations=violations,
        warnings=warnings,
        issues_before=issues_before,
        issues_after=issues_after,
        marked_paragraphs=coverage,
        marked_matches=matches,
        swapped_numbers=swapped,
    )
