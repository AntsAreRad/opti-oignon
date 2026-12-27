"""What a statement says that the sentence quoted for it does not, and the reverse: read by rules, with no model.

``differences(statement, sentence)`` gives a closed list of entries ``{"kind", "statement", "sentence"}``, each side
the words found there, or '' where that side says nothing of the kind:

* ``number``: a number of the statement that the sentence does not hold, whatever its writing (1,000 or 1 000,
  2 June 2026 or 2026-06-02, 5 km or 5000 m, 30 % or 0.30, three or 3). A number close to one of the sentence's
  (five parts in a hundred), or said to be approximate, is no difference; the numbers of a name (H5N1) are not read;
* ``negation``: two sentences of the same words, one of which denies;
* ``hedged``: two sentences of the same words, the sentence with a reserve (may, suggests) the statement drops;
* ``direction``: one says up where the other says down;
* ``cause``: the statement says a cause where the sentence says an association.

An empty list says that no rule found a difference, never that the sentence supports the statement: a statement drawn
from two sentences, or worded apart from its source, is beyond these rules."""

import functools
import re
from fractions import Fraction

from . import scope

checkpoint_before_apply = True

COMPARE_VERSION = 1
KINDS = ("number", "negation", "direction", "cause", "hedged")
MAX_CHARS = 2_000           # characters of each side; a longer one is not compared
MAX_NUMBERS = 60            # numbers of each side; one that holds more is a table
MAX_ENTRIES = 6
CLOSE = Fraction(1, 20)     # two numbers this near, relatively, are one rounded
LOOSE = Fraction(1, 4)      # ... and this near when the statement says "about"

_SUPERSCRIPT = {0x2070: "0", 0xB9: "1", 0xB2: "2", 0xB3: "3", 0x2074: "4", 0x2075: "5", 0x2076: "6", 0x2077: "7",
                0x2078: "8", 0x2079: "9", 0x207B: "-"}
_SPACES = {0xA0: " ", 0x202F: " ", 0x2009: " ", 0x2007: " "}
_SIGNS = {0x2212: "-", 0x2013: "-", 0x2014: "-", 0x2011: "-", 0xD7: "x", 0x2019: "'"}
_TABLE = {**_SPACES, **_SIGNS}
_POWER = re.compile("(?<=10)([" + chr(0x2070) + chr(0xB9) + chr(0xB2) + chr(0xB3) + chr(0x2074) + chr(0x2075) + chr(0x2076)
                    + chr(0x2077) + chr(0x2078) + chr(0x2079) + chr(0x207B) + "]{1,4})")

ISO_DATE = re.compile(r"(?<![\w.-])(\d{4})-(\d{2})(?:-(\d{2}))?(?![\w-])")
SLASH_DATE = re.compile(r"(?<![\w./])(\d{1,2})[/.](\d{1,2})[/.](\d{4})(?![\w/])")
VERSION = re.compile(r"(?<![\w.])\d+(?:\.\d+){2,}(?![\w])")
NUMERAL = re.compile(r"(?<![\w.,])\d{1,3}(?:[ ,.']\d{3})+(?:[.,]\d+)?(?!\d)|(?<![\w.,])\d+(?:[.,]\d+)?(?!\d)"
                     r"|(?<=\d-)\d+(?:[.,]\d+)?(?!\d)")
IN_NAME = re.compile(r"[^\W\d_]-?(\d{1,6})(?!\d)|(?<!\d)(\d{1,6})(?=[^\W\d_])")
NAMED = re.compile(r"(?:(?<![^\W_])[A-Z]{2,}|[^\W\d_]-|#) ?$")
# A title's: Part 2, The Equalizer 2; not the first word of a sentence, which every sentence capitalises.
TITLED = re.compile(r"(?:[^\W\d_] |[^\W\d_]: )[A-Z][^\W\d_A-Z]+ $")
NUMBERED = re.compile(r"(?<![^\W_])(?:type|factor|figure|fig\.|table|tableau|chapter|chapitre|section|page|phase|day|"
                      r"jour|grade|stage|stade|group|groupe|part|partie|step|appendix) $")
EXPONENT = re.compile(r"\s?(?:x|\*)\s?10(?:\^|\*\*)?\s?(-?\d{1,3})(?!\d)|[eE]([-+]?\d{1,3})(?![\w])")
SCALE = re.compile(r"[ -]?(thousand|mille|millions?|billions?|milliards?|trillions?|k|bn)(?![^\W_])")
SCALES = {"thousand": (3,), "mille": (3,), "million": (6,), "billion": (9, 12), "milliard": (9,), "trillion": (12, 18),
          "k": (3,), "bn": (9,)}
UNIT = re.compile(r"[ -]?(%|percent|per cent|pour cent|pourcent|[^\W\d_]{1,12})(?![^\W_])")
PERCENTS = frozenset({"%", "percent", "per cent", "pour cent", "pourcent"})
# (dimension, how many of its base): conversions that are exact and never read two ways.
UNITS = {"mm": ("length", Fraction(1, 1000)), "cm": ("length", Fraction(1, 100)), "m": ("length", 1),
         "km": ("length", 1000), "metre": ("length", 1), "metres": ("length", 1), "meter": ("length", 1),
         "meters": ("length", 1), "kilometres": ("length", 1000), "kilometers": ("length", 1000),
         "mg": ("mass", Fraction(1, 1000)), "g": ("mass", 1), "kg": ("mass", 1000), "grams": ("mass", 1),
         "grammes": ("mass", 1), "kilograms": ("mass", 1000), "ms": ("time", Fraction(1, 1000)), "s": ("time", 1),
         "seconds": ("time", 1), "secondes": ("time", 1), "min": ("time", 60), "minutes": ("time", 60),
         "h": ("time", 3600), "hours": ("time", 3600), "heures": ("time", 3600), "hour": ("time", 3600),
         "days": ("time", 86400), "jours": ("time", 86400), "weeks": ("time", 604800), "semaines": ("time", 604800),
         "ml": ("volume", Fraction(1, 1000)), "l": ("volume", 1), "litres": ("volume", 1), "liters": ("volume", 1)}
WORDS = {
    0: ("zero", "none", "aucun", "aucune"), 1: ("one", "once", "first", "single", "un", "une", "premier", "premiere", "seul", "seule"),
    2: ("two", "twice", "second", "both", "double", "doubled", "pair", "couple", "deux", "deuxieme", "seconde"),
    3: ("three", "third", "triple", "tripled", "trois", "troisieme"), 4: ("four", "fourth", "quatre", "quatrieme"),
    5: ("five", "fifth", "cinq", "cinquieme"), 6: ("six", "sixth", "sixieme"), 7: ("seven", "seventh", "sept", "septieme"),
    8: ("eight", "eighth", "huit", "huitieme"), 9: ("nine", "ninth", "neuf", "neuvieme"), 10: ("ten", "tenth", "dix", "dixieme", "decade"),
    11: ("eleven", "eleventh", "onze"), 12: ("twelve", "twelfth", "dozen", "douze", "douzaine"), 13: ("thirteen", "thirteenth", "treize"),
    14: ("fourteen", "fourteenth", "quatorze"), 15: ("fifteen", "fifteenth", "quinze"), 16: ("sixteen", "sixteenth", "seize"),
    17: ("seventeen", "seventeenth"), 18: ("eighteen", "eighteenth"), 19: ("nineteen", "nineteenth"),
    20: ("twenty", "twentieth", "vingt"), 30: ("thirty", "trente"), 40: ("forty", "quarante"),
    50: ("fifty", "cinquante", "half", "moitie"), 60: ("sixty", "soixante"), 70: ("seventy",), 80: ("eighty",), 90: ("ninety",),
    100: ("hundred", "cent", "century", "siecle"), 1000: ("thousand", "mille", "millennium"),
}
FRACTIONS = {"half": Fraction(1, 2), "moitie": Fraction(1, 2), "quarter": Fraction(1, 4), "quart": Fraction(1, 4),
             "third": Fraction(1, 3), "tiers": Fraction(1, 3)}
_WORD_VALUE = {word: value for value, words in WORDS.items() for word in words}
_UNIT_WORDS = {word: value for value, words in WORDS.items() if 0 < value < 10 for word in words}
MONTHS = {"january": 1, "janvier": 1, "february": 2, "fevrier": 2, "march": 3, "mars": 3, "april": 4, "avril": 4,
          "may": 5, "mai": 5, "june": 6, "juin": 6, "july": 7, "juillet": 7, "august": 8, "aout": 8, "september": 9,
          "septembre": 9, "october": 10, "octobre": 10, "november": 11, "novembre": 11, "december": 12, "decembre": 12}
_LEAD = r"(?:[ $" + chr(0xA3) + chr(0x20AC) + r"]|de |d'|the |le |la |les |us |a )*$"
ABOUT = re.compile(r"(?:about|around|approximately|roughly|circa|nearly|almost|some|environ|pres de|presque|quelque|"
                   r"autour de|approximativement|a peu pres|~)" + _LEAD)
ABOVE = re.compile(r"(?:more than|over|above|at least|a minimum of|minimum|exceeds|exceeding|exceeded|higher than|"
                   r"greater than|plus de|plus d'|au moins|superieure? a|depasse|>=?)" + _LEAD)
BELOW = re.compile(r"(?:less than|fewer than|under|below|at most|up to|a maximum of|maximum|lower than|moins de|moins d'|"
                   r"au plus|jusqu'a|jusqu'en|inferieure? a|<=?)" + _LEAD)
# Of a date alone: "by 30 %" is no bound.
LATER = re.compile(r"(?:after|since|from|apres|depuis)" + _LEAD)
EARLIER = re.compile(r"(?:before|until|by|prior to|avant|jusqu'en|jusqu'au)" + _LEAD)
_MONTH = (r"(january|janvier|february|fevrier|march|mars|april|avril|may|mai|june|juin|july|juillet|august|aout|"
          r"september|septembre|october|octobre|november|novembre|december|decembre)(?![^\W_])")
_YEAR = r"(1[0-9]\d\d|20\d\d)(?![\d.,]\d|\w)"
DAY_FIRST = re.compile(r"(?<![\w.,])(\d{1,2})(?:er|st|nd|rd|th)?(?: of| de)? " + _MONTH + r"(?:,? " + _YEAR + ")?")
MONTH_FIRST = re.compile(r"(?<![^\W_])" + _MONTH + r"(?: (\d{1,2})(?:er|st|nd|rd|th)?(?![\w%]|[.,]\d))?(?:,? (?:of )?" + _YEAR + ")?")
SEASON = re.compile(r"(?<![\w.,])(1[0-9]\d\d|20\d\d)[-/](\d\d)(?![\w-])")
YEAR = re.compile(r"(?<![\w.,])" + _YEAR)
_DATED = re.compile(r"(?:in|since|by|before|after|until|of|from|en|depuis|avant|apres|de|the|early|late|mid|debut|fin|"
                    r"annee|year|and|et|to|-|\()\s*$")
MANY = re.compile(r" ([a-z]{3,20}(?:s|x)|people|children|men|women|mice)(?![^\W_])")
_NOT_MANY = frozenset("this thus plus dans sans tous toutes nous vous elles mais alors apres depuis vers hors across "
                      "always does less unless perhaps whereas versus was has puis jamais moins parfois lors "
                      "toujours certes selon besides sometimes towards afterwards".split())
LIST_MARK = re.compile(r"^\s*(?:[-*+]\s+)?(?:\d{1,3}[.)]\s+|[-*+]\s+|#{1,6}\s+)")

NEGATIONS = ("not", "never", "cannot", "without", "no", "none", "nor", "neither", "fails to", "failed to", "fail to",
             "lack", "lacks", "lacked", "absent", "pas", "jamais", "aucun", "aucune", "sans", "ni", "nullement",
             "false", "untrue", "faux", "fausse", "no longer", "ne plus", "unable")
_NOT = re.compile(r"(?<![^\W_])(?:can|do|does|did|is|are|was|were|has|have|had|wo|would|could|should|must)n't(?![^\W_])")
UP = ("increase", "increases", "increased", "increasing", "rise", "rises", "rose", "risen", "grew", "grows", "grown",
      "higher", "gain", "gained", "gains", "improved", "improves", "augmente", "augmentent", "augmentation", "hausse",
      "accru", "accrue", "croissance", "superieur", "superieure", "eleve", "elevee")
DOWN = ("decrease", "decreases", "decreased", "decreasing", "decline", "declines", "declined", "fall", "falls", "fell",
        "fallen", "drop", "drops", "dropped", "lower", "lowered", "lowers", "reduce", "reduces", "reduced", "reduction",
        "diminue", "diminuent", "diminution", "baisse", "baissent", "recul", "inferieur", "inferieure", "reduit",
        "reduite", "reduisent")
CAUSES = ("cause", "causes", "caused", "causing", "leads to", "led to", "provokes", "triggers", "results in",
          "because of", "provoque", "provoquent", "entraine", "entrainent", "a cause de", "due to")
LINKS = ("associated with", "association", "associations", "correlated", "correlates", "correlation", "linked to",
         "related to", "associe a", "associee a", "associes a", "associees a", "lie a", "liee a", "lies a", "liees a",
         "correle", "correlee", "correles")
HEDGES = ("may", "might", "could", "possibly", "probably", "likely", "perhaps", "preliminary", "suggest", "suggests",
          "suggested", "suggesting", "appears to", "appear to", "seems to", "seem to", "is thought to", "is believed to",
          "hypothesized", "hypothesised", "putative", "unclear", "peut-etre", "pourrait", "pourraient", "probablement",
          "possiblement", "potentiellement", "suggere", "suggerent", "semble", "semblent", "il est possible",
          "preliminaire", "preliminaires", "hypothese")
# What a statement may keep of the sentence's reserve, said another way.
RESERVES = HEDGES + ("can", "possible", "potential", "potentially", "expected", "estimated", "would", "peut", "peuvent",
                     "possibles", "potentiel", "potentielle", "prevu", "estime", "estimee", "probable", "selon",
                     "according to", "propose", "proposed", "hypothesis", "believed", "thought", "reported")
_STOP = frozenset(
    "the a an of in on at to for and or is are was were be been by with as that this it its from which has have had "
    "not no le la les un une des du de d l et ou est sont a ete au aux en dans par pour avec que qui se ce cette il elle "
    "ne pas sur son sa ses".split())


def _plain(text):
    text = _POWER.sub(lambda m: "^" + "".join(_SUPERSCRIPT[ord(c)] for c in m.group(1)), text[:MAX_CHARS])
    return LIST_MARK.sub("", text.translate(_TABLE))


def _values(literal):
    """Every reading of a numeral: a lone separator before three digits is a group's or a decimal's."""
    parts = re.split(r"[ ,.']", literal)
    marks = re.findall(r"[ ,.']", literal)
    whole = Fraction(int("".join(parts)))
    if not marks:
        return {whole}
    if len(marks) == 1:
        if marks[0] in " '":
            return {whole}
        decimal = Fraction(int("".join(parts)), 10 ** len(parts[1]))
        return {decimal, whole} if len(parts[1]) == 3 and parts[0] != "0" else {decimal}
    if marks[-1] in ".," and marks[-1] != marks[0]:
        return {Fraction(int("".join(parts)), 10 ** len(parts[-1]))}
    return {whole}


class _Number:
    """A number read: the words it was read from, its readings, its unit, and how it is said: about, above or below."""

    __slots__ = ("said", "values", "unit", "about", "bound")

    def __init__(self, said, values, unit="", about=False, bound=0):
        self.said, self.values, self.unit, self.about, self.bound = said, frozenset(values), unit, about, bound


class _Date:
    """A date read: its words, its ``(year, month, day)``, None for what is not said, and whether it is a bound."""

    __slots__ = ("said", "parts", "bound")

    def __init__(self, said, parts, bound=0):
        self.said, self.parts, self.bound = said, tuple(int(part) if part else None for part in parts), bound


def _bound(head, above=ABOVE, below=BELOW):
    return 1 if above.search(head) else -1 if below.search(head) else 0


def _dates(text, folded):
    """The dates of a text, and the places they stand at; a lone year only where a word dates it."""
    out, taken = [], []

    def add(match, year, month, day):
        start, end = match.span()
        if any(low < end and start < high for low, high in taken):
            return
        if month and not 1 <= int(month) <= 12 or day and not 1 <= int(day) <= 31:
            return
        taken.append((start, end))
        out.append(_Date(text[start:end], (year, month, day), _bound(folded[max(0, start - 24):start], LATER, EARLIER)))

    for match in SEASON.finditer(folded):
        if int(match.group(2)) == int(match.group(1)[2:]) + 1:
            add(match, match.group(1), None, None)      # 2019-20, a season
    for match in ISO_DATE.finditer(folded):
        add(match, match.group(1), match.group(2), match.group(3))
    for match in SLASH_DATE.finditer(folded):
        # Day first or month first is not known: the year alone is read.
        add(match, match.group(3), None, None)
    for match in DAY_FIRST.finditer(folded):
        add(match, match.group(3), MONTHS[match.group(2)], match.group(1))
    for match in MONTH_FIRST.finditer(folded):
        if match.group(2) or match.group(3) or match.group(1) not in ("may", "march", "mars", "mai"):
            add(match, match.group(3), MONTHS[match.group(1)], match.group(2))
    for match in YEAR.finditer(folded):
        if _DATED.search(folded[max(0, match.start() - 12):match.start()]) and not _counts(folded, match):
            add(match, match.group(1), None, None)
    return out, taken


def _counts(folded, match):
    """Whether what stands after a number of a year's size says it counts: a unit, a scale, or, but after "the", the
    name of many things."""
    after = UNIT.match(folded, match.end())
    if SCALE.match(folded, match.end()) or after and (after.group(1) in PERCENTS or after.group(1) in UNITS):
        return True
    many = MANY.match(folded, match.end())
    return bool(many) and many.group(1) not in _NOT_MANY and not re.search(
        r"(?:the|le|la|les|l'|this|cette?) ?$", folded[max(0, match.start() - 6):match.start()])


@functools.lru_cache(maxsize=256)
def _read(text, words, names=False):
    """``(numbers, dates)`` of a text: the numbers written in digits, in order, those of a name left out without
    ``names``; with ``words``, those written in letters and those inside names as well."""
    folded = scope.key(text)[0]
    folded = folded if len(folded) == len(text) else text.lower()
    dates, taken = _dates(text, folded)
    out = []

    def free(start, end):
        return not any(low < end and start < high for low, high in taken)

    for match in VERSION.finditer(text):
        if free(*match.span()):
            taken.append(match.span())
            out.append(_Number(match.group(0), (), unit="version"))
    said_end = 0
    for match in NUMERAL.finditer(text):
        start, end = match.span()
        if start < said_end or not free(start, end) or text[end:end + 1] == "_":
            continue
        values, said_end, unit = _values(match.group(0)), end, ""
        power = EXPONENT.match(text, end)
        if power:
            step = int(power.group(1) or power.group(2))
            values = {value * Fraction(10) ** step for value in values}
            said_end = power.end()
        elif match.group(0) == "10" and re.match(r"\^-?\d{1,3}", text[end:]):
            step = re.match(r"\^(-?\d{1,3})", text[end:])
            values, said_end = {Fraction(10) ** int(step.group(1))}, end + step.end()
        scale = SCALE.match(folded, said_end)
        if scale:
            word = scale.group(1)
            steps = SCALES[word if word in SCALES else word.rstrip("s")]
            values, said_end = {value * 10 ** step for value in values for step in steps}, scale.end()
        after = UNIT.match(folded, said_end)
        if after and (after.group(1) in PERCENTS or after.group(1) in UNITS):
            unit = "%" if after.group(1) in PERCENTS else after.group(1)
            said_end = after.end()
        head = folded[max(0, start - 24):start]
        before = text[max(0, start - 24):start]
        if not words and not unit and not scale and (re.match(r"-?[^\W\d_]", text[said_end:]) or not names and (
                NAMED.search(before) or TITLED.search(before) or NUMBERED.search(head))):
            continue        # a name's number, or one written into a word
        out.append(_Number(text[start:said_end], values, unit, bool(ABOUT.search(head)), _bound(head)))
    if words:
        out += _written(folded)
        out += [_Number(m.group(0), {Fraction(int(m.group(1) or m.group(2)))}) for m in IN_NAME.finditer(text)]
        for date in dates:      # the numbers of a date are there to be said, as a year's or a day's
            out += [_Number(date.said, {Fraction(part)}, "date") for part in date.parts if part]
    return tuple(out), tuple(dates)


def _written(folded):
    """The numbers written in letters: each word's, the two of twenty-one, and a word of scale after another."""
    out = []
    found = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[^\W\d_]+", folded)]
    for n, (_start, end, word) in enumerate(found):
        if word in FRACTIONS:
            out.append(_Number(word, {FRACTIONS[word]}))
        if word not in _WORD_VALUE:
            continue
        value = _WORD_VALUE[word]
        out.append(_Number(word, {Fraction(value)}))
        after = found[n + 1] if n + 1 < len(found) and found[n + 1][0] - end <= 2 else None
        if after and 20 <= value <= 90 and after[2] in _UNIT_WORDS:
            out.append(_Number(word, {Fraction(value + _UNIT_WORDS[after[2]])}))
        if after and after[2].rstrip("s") in SCALES:
            out.append(_Number(word, {Fraction(value) * 10 ** step for step in SCALES[after[2].rstrip("s")]}))
        if after and after[2] in ("hundred", "cent", "cents"):
            out.append(_Number(word, {Fraction(value * 100)}))
    return out


def _near(a, b, loose, exact=False):
    if a == b:
        return True
    if exact and not loose:
        return False
    top = max(abs(a), abs(b))
    return abs(a - b) <= top * (LOOSE if loose else CLOSE)


def _same(one, other, exact=False):
    """Whether the statement's number ``one`` is held by the sentence's ``other``: the same, close to it, or on the
    right side of it when it is said as a bound."""
    if "version" in (one.unit, other.unit):
        return one.unit == other.unit and one.said == other.said
    a, b = one.values, other.values
    known = UNITS.get(one.unit), UNITS.get(other.unit)
    if all(known):
        if known[0][0] != known[1][0]:
            return False
        a, b = {value * known[0][1] for value in a}, {value * known[1][1] for value in b}
    elif "%" in (one.unit, other.unit) and one.unit != other.unit:
        a = a | {value / 100 for value in a} if one.unit == "%" else a
        b = b | {value / 100 for value in b} if other.unit == "%" else b
    if other.unit == "date":
        return bool(a & b)
    return any(_near(x, y, one.about or other.about, exact) or (one.bound and (y - x) * one.bound > 0) for x in a for y in b)


def _dated(one, other):
    """Whether two dates may be one, as far as both say: a part one of them leaves out is no difference."""
    pairs = [(a, b) for a, b in zip(one.parts, other.parts) if a and b]
    if not pairs or all(a == b for a, b in pairs):
        return True
    if not one.bound:
        return False
    if (one.parts[0] is None) != (other.parts[0] is None):
        return True
    a, b = next((a, b) for a, b in pairs if a != b)
    return (b - a) * one.bound > 0


def _numbers(statement, sentence, alike, exact):
    """The statement's numbers and dates the sentence does not hold, each with the sentence's own where only one can
    stand against it."""
    said, dates = _read(statement, False, alike)
    held, known = _read(sentence, True)
    if len(said) > MAX_NUMBERS or len(held) > MAX_NUMBERS * 3:
        return []
    written = [one for one in _read(sentence, False)[0] if one.unit != "version"]
    out = []
    for one in said:
        if any(_same(one, other, exact) for other in held):
            continue
        rivals = {other.said for other in written if other.unit == one.unit or UNITS.get(one.unit, "a")[0] ==
                  UNITS.get(other.unit, "b")[0]}
        out.append(_pair("number", one.said, rivals.pop() if len(rivals) == 1 else ""))
    for one in dates:
        # A year or a day the sentence leaves out is its context's; one that differs from its own is not.
        rivals = [other for other in known if any(a and b for a, b in zip(one.parts, other.parts))]
        if rivals and not any(_dated(one, other) for other in rivals):
            out.append(_pair("number", one.said, rivals[0].said if len(rivals) == 1 else ""))
    return [entry for n, entry in enumerate(out) if entry not in out[:n]]


def _reserve(text, phrases):
    """The first word of ``phrases`` in ``text``; the month May is no reserve."""
    for found in scope.find_markers(text, phrases):
        if found != "may" or re.search(r"(?<![^\W_])may(?![^\W_])(?! \d)", text):
            return found
    return ""


def _stems(text):
    words = re.findall(r"[^\W\d_]{2,}", scope.key(text)[0])
    return {word[:6] for word in words if word not in _STOP}


# The words that a denial, a rise or a fall is said with, and those that carry no subject.
SAID = _STOP | frozenset(word for some in (NEGATIONS, UP, DOWN) for one in some for word in one.split()) | {
    "do", "does", "did", "can", "could", "would", "should", "will"}


def _denials(text):
    """The words of a denial in ``text``, one for each."""
    folded = scope.key(text)[0]
    found = _NOT.findall(folded) + scope.find_markers(text, NEGATIONS)
    return found


def _alike(statement, sentence):
    """Whether the two say much the same words: only then is a word one of them lacks a difference."""
    mine, theirs = _stems(statement), _stems(sentence)
    both = len(mine & theirs)
    return len(mine) >= 2 and both * 4 >= len(mine) * 3 and both * 5 >= len(theirs) * 3


def _negation(statement, sentence):
    a, b = _denials(statement), _denials(sentence)
    if bool(a) == bool(b):
        return None
    return {"kind": "negation", "statement": a[0] if a else "", "sentence": b[0] if b else ""}


def _pair(kind, statement, sentence):
    return {"kind": kind, "statement": statement, "sentence": sentence}


def _opposed(kind, statement, sentence, mine, theirs, alike):
    """The entry of a statement that says ``mine`` where the sentence says ``theirs``: each says only its own, or,
    of two sentences alike, each has the word the other lacks."""
    a, b = scope.find_markers(statement, mine), scope.find_markers(sentence, theirs)
    also, same = scope.find_markers(statement, theirs), scope.find_markers(sentence, mine)
    if alike:
        a, b = [word for word in a if word not in same], [word for word in b if word not in also]
    elif also or same:
        return None
    return _pair(kind, a[0], b[0]) if a and b else None


def differences(statement, sentence, *, code=False, exact=False):
    """What the rules find different between ``statement`` and the ``sentence`` quoted for it, MAX_ENTRIES at most;
    of a line of ``code``, its numbers only; ``exact``, two near numbers are two, but where one is said "about"."""
    if not isinstance(statement, str) or not isinstance(sentence, str) or max(len(statement), len(sentence)) > MAX_CHARS:
        return []       # one read in part would lack what its end says
    statement, sentence = _plain(statement), _plain(sentence)
    if not re.search(r"\w", statement) or not re.search(r"\w", sentence):
        return []
    alike = _alike(statement, sentence)
    out = _numbers(statement, sentence, alike, exact)
    if code:
        return out[:MAX_ENTRIES]
    found = _negation(statement, sentence) if alike else None
    if found:
        out.append(found)
    for kind, mine, theirs in (("direction", UP, DOWN), ("direction", DOWN, UP), ("cause", CAUSES, LINKS)):
        found = _opposed(kind, statement, sentence, mine, theirs, alike)
        if found:
            out.append(found)
    mark = _reserve(sentence, HEDGES) if alike else ""
    if mark and not _reserve(statement, RESERVES):
        out.append(_pair("hedged", "", mark))
    return out[:MAX_ENTRIES]


# What keeps a "may": a "can" does not, in English; a "peut" does, it translates both.
_KEEPS = tuple(word for word in RESERVES if word != "can") + ("has the potential", "have the potential")
_ABLE = RESERVES + ("able to", "capable", "capacity", "ability", "capable de", "capables de", "permet")
_HOPES = ("promising", "encouraging", "prometteur", "prometteurs", "prometteuse", "encourageant", "encourageants")
_MOVES = tuple(word for word in UP + DOWN if word != "croissance") + (
    "reducing", "lowering", "limit", "limits", "limiting", "hinder", "hinders", "hindering", "lessen", "lessens", "impair",
    "impairs", "enhance", "enhances", "enhancing", "raise", "raises", "improve", "improving", "worsen", "worsens",
    "reduisant", "augmentant", "limite", "limitent", "limitant", "ameliore", "ameliorent", "aggrave", "aggravent")
_MOVED = _MOVES + ("more", "less", "fewer", "greater", "smaller", "loss", "losses", "growth", "stunt", "stunted", "mitigate",
                   "mitigates", "amplifies", "plus", "moins", "perte", "pertes", "croissance")
_CAUSED = CAUSES + ("leading to", "lead to", "resulting in", "result in", "results", "resulted in", "due to", "induce",
                    "induces", "induced", "thereby", "making", "effect", "effects", "effet", "effets", "conduit a",
                    "conduisent a")
# A denial said another way, and a word that says all of them.
_DENIED = NEGATIONS + ("fail", "fails", "failed", "failure", "absence", "lacking", "unchanged", "unaffected", "nothing", "nobody",
                       "hardly", "barely", "non", "nul", "nulle", "rien", "manque", "inchange", "inchangee", "echoue", "ne", "rather than",
                       "instead of", "unrelated", "plutot que", "au lieu de")
_ALL = ("all", "every", "always", "tous", "toutes", "toujours", "chaque")
_WHOLLY = _ALL + ("each", "both", "any", "whole", "entire", "entirely", "throughout", "everywhere", "across", "none", "never", "no",
                  "tout", "toute", "entier", "entiere", "partout", "aucun", "aucune")
_BUT = re.compile(r"(?<![^\W_])(?:not only|non seulement|at all)(?![^\W_])")
_LINKED = LINKS + ("associated", "associate", "associates", "linked", "link", "links", "related", "relation", "relationship",
                   "correlate", "tied to", "lien", "liens", "lie", "liee", "lies", "liees", "associe", "associee")


# A reason given, and what a sentence gives one with. What only follows, or is known by its traits, is no reason.
_REASON = ("because", "because of", "due to", "thanks to", "owing to", "as a result of", "parce que", "a cause de", "grace a")
_REASONS = CAUSES + _REASON + ("as", "since", "given", "attributed", "attributable", "explained", "explains", "explain",
                               "explaining", "driven", "by", "so", "thus", "hence", "therefore", "thereby", "leading to",
                               "lead to", "resulting in", "result in", "resulted in", "car", "puisque", "comme", "donc", "par",
                               "attribue", "attribuee", "explique", "expliquent")
_CAUSING = tuple(word for word in CAUSES if word not in _REASON)
_NO_REASON = re.compile(r"(?<![^\W_])(?:(?:characteri[sz]ed|followed|accompanied|measured|estimated|found|reported|conducted|"
                        r"studied|led) by|by (?=\d)|such as|as well as|as much as|as many as|known as|same as|as an? |"
                        r"(?:caracterise|suivi|accompagne|mesure|estime)e?s? par|par (?=\d))")
_MORE_THAN = re.compile(r"(?<![^\W_])(?:higher|larger|greater|more|longer|bigger|better|stronger|faster) than(?![^\W_])|"
                        r"(?<![^\W_])plus [^\W\d_]{1,20} que(?![^\W_])")
_LESS_THAN = re.compile(r"(?<![^\W_])(?:lower|smaller|less|fewer|shorter|worse|weaker|slower) than(?![^\W_])|"
                        r"(?<![^\W_])moins [^\W\d_]{1,20} que(?![^\W_])")
_LETTERS = re.compile(r"[^\W\d_]+(?:[ -][^\W\d_]+)*")


_SHARES = re.compile(r"(?:(\d{1,9}(?:[.,]\d{1,9})?|[^\W\d_]{2,20}(?:-[^\W\d_]{2,20})?)%? ?(?:-|to|and|or|a|et|ou) ?)?"
                     r"(\d{1,9}(?:[.,]\d{1,9})?|[^\W\d_]{2,20}(?:-[^\W\d_]{2,20})?) ?(?:%|percent(?![^\W_])|per cent|pour ?cent)")


def _shares(text):
    """``(said, values)`` for each share in percent of a folded text, both ends of a range."""
    for match in _SHARES.finditer(text):
        ends = []
        for end in match.groups():
            if end and end[0].isdigit():
                ends.append({Fraction(end.replace(",", "."))})
            elif end:
                ends.append(set().union(*(one.values for one in _written(end))))
        yield match.group(0), [end for end in ends if end]


def _shared(statement, sentence):
    """The share in percent ``statement`` gives that is none of those ``sentence`` gives: a figure is not held by the
    same figure said of something else."""
    held = [value for _said, ends in _shares(sentence) for end in ends for value in end]
    for said, ends in _shares(statement) if held else ():
        if not all(any(_near(a, b, False) for a in end for b in held) for end in ends):
            return said
    return ""


def denies(text):
    """Whether ``text`` holds a denial, said any way."""
    folded = _BUT.sub(" ", _plain(text))
    return bool(_NOT.search(folded) or _reserve(folded, _DENIED))


def _denied(statement, sentence):
    """The denial one of the two holds and the other does not, whatever their other words."""
    if denies(statement) == denies(sentence):
        return ""
    found = [_BUT.sub(" ", one) for one in (sentence, statement) if denies(one)][0]
    return next(iter([*_NOT.findall(found), _reserve(found, NEGATIONS) or _reserve(found, _DENIED)]))


def _counted(statement, sentence):
    """The first number ``statement`` writes in letters that ``sentence`` does not hold; "one" is no count."""
    held = None
    for match in _LETTERS.finditer(scope.key(statement)[0]):
        run = []
        for word in [*re.split(r"[ -]", match.group(0)), ""]:
            if word in _WORD_VALUE or word in FRACTIONS or run and word.rstrip("s") in SCALES:
                run.append(word)
                continue
            said, run = " ".join(run), []
            values = _written(said) if said else []
            if not values or all(one.values == {Fraction(1)} for one in values):
                continue
            held = _read(sentence, True)[0] if held is None else held
            if not any(_same(one, other) for one in values for other in held):
                return said
    return ""


def bolder(statement, sentence):
    """The word by which ``statement`` says more than ``sentence`` does, whatever their other words: a reserve, a hope
    or a link that is no cause, that the statement leaves out; a rise, a fall, a cause, a reason or a number in letters
    it adds; a denial one of them lacks, an "all" the sentence does not say; a comparison taken from a sentence that compares both ways, where what is compared is easily exchanged.
    '' when there is none."""
    if not isinstance(statement, str) or not isinstance(sentence, str) or max(len(statement), len(sentence)) > MAX_CHARS:
        return ""
    statement, sentence = _plain(statement), _plain(sentence)
    for asked, kept in ((HEDGES, _KEEPS), (("can", "peut", "peuvent"), _ABLE), (_HOPES, _HOPES + _KEEPS), (LINKS, _LINKED)):
        mark = _reserve(sentence, asked)
        if mark and not _reserve(statement, kept):
            return mark
    for said, held in ((_MOVES, _MOVED), (_CAUSING, _CAUSED)):
        added = _reserve(statement, said)
        if added and not _reserve(sentence, held):
            return added
    denied = _denied(statement, sentence)
    if denied:
        return denied
    added = _reserve(statement, _ALL)
    if added and not _reserve(sentence, _WHOLLY):
        return added
    added = _reserve(statement, _REASON)
    if added and not _reserve(_NO_REASON.sub(" ", sentence), _REASONS):
        return added
    compared = _MORE_THAN.search(statement) or _LESS_THAN.search(statement)
    if compared and _MORE_THAN.search(sentence) and _LESS_THAN.search(sentence):
        return compared.group(0)
    return _shared(statement, sentence) or _counted(statement, sentence)


def years(text):
    """The years a text is dated by."""
    return frozenset(one.parts[0] for one in _read(_plain(text), False)[1] if one.parts[0])


def told(one):
    """One entry in words: what each side says, and no judgement of which is right."""
    if one["statement"] and one["sentence"]:
        return f'the answer says "{one["statement"]}", the source "{one["sentence"]}"'
    if one["statement"]:
        return f'the answer says "{one["statement"]}", the source does not'
    return f'the source says "{one["sentence"]}", the answer does not'
