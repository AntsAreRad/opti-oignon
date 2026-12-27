"""A quotation found word for word in a text, and where: what says that words put between quotation marks are the
source's own, and that they are a complete sentence of it (``judged``).

Both are folded one character at a time, by a closed table (``_table``): any white space, a line's end included, is
one space; typographic apostrophes, quotation marks, dashes and ellipses are the plain ones; a printer's ligature is
its letters; an accent written apart is joined to its letter; what is invisible goes, and in a document the marks that
only set words in bold, in italics or as code. Nothing else: no case (but a quotation's first letter), no accent, no
digit -- 10 with a raised nine is never 109. A word a page's end of line cut at a hyphen is met whole, or with its
hyphen (``_joined``). Each folded character keeps the place it came from, so a passage is given by its
place in the text as written, and one that would start or end inside a ligature is none.

A sentence is read by rules, never by a model (``sentences``): it ends at a ``.``, ``!`` or ``?`` before a space unless
what follows starts in lower case or what precedes is an abbreviation or an initial, and at the end of its paragraph,
list item, heading, table row or title line; a line's end alone ends none. In a file that is no document, a whole line
is as good as a sentence."""
import functools
import re
import unicodedata

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

MIN_QUOTE = 12              # folded characters under which a quotation is too short to say anything
MAX_FOUND = 20
FENCES = ("```", "~~~")       # what opens and closes a block of code in a document
AROUND = 4000               # characters read on each side of a quotation for the sentence that holds it
PAGE = re.compile(r"^\[Page \d+\]$", re.MULTILINE)     # the line a PDF's reader opens a page with: none of its words
UNSEEN = chr(0x200B)
# The files whose text is sentences; any other's unit is its line too.
DOCUMENTS = (".md", ".txt", ".rst", ".pdf", ".docx", ".tex", ".html", ".org")

BLOCK = re.compile(r"\s*(?:#{1,6}\s|[-*+]\s|[" + chr(0x2022) + chr(0x25AA) + r"]\s?|\d{1,3}[.)]\s|\||```|~~~)")
MARK = re.compile(r"\s*(?:#{1,6}\s+|[-*+]\s+|[" + chr(0x2022) + chr(0x25AA) + r"]\s*|\d{1,3}[.)]\s+|>\s*)*")
_CLOSING = "\"')\\]*_" + chr(0x2019) + chr(0x201D) + chr(0xBB)
# The marks that set words in bold, in italics or as code, in pairs around them, in one paragraph.
_SPAN = r"(?:[^\n]|\n(?!\s*\n))"
EMPHASIS = {"*": re.compile(r"(?<![\w*\\])(\*{1,3})(?=[^\s*])" + _SPAN + r"{1,500}?(?<=[^\s*])\1(?![\w*])"),
            "_": re.compile(r"(?<![\w\\])(_{1,3})(?=[^\s_])" + _SPAN + r"{1,500}?(?<=[^\s_])\1(?!\w)"),
            "`": re.compile(r"(?<!`)(`)(?=[^`\s])[^`\n]{1,200}`(?!`)")}
# What a page puts after a sentence's words and is none of them: a reference's number or its authors and year.
_REFERENCE = r"(?:\[[\d,;\s" + chr(0x2013) + r"-]{1,40}\]|\([^()\n]{0,200}\b(?:1[89]|20)\d\d[a-z]?[^()\n]{0,200}\))"
# Each starts where its run of marks, or of spaces, does: a long run is read once, not once from each of its places.
STOP = re.compile(r"(?<![.!?" + chr(0x2026) + r"])[.!?" + chr(0x2026) + r"]+(?:(?<=\D\.)\d{1,3}(?:[," + chr(0x2013) + r"-]\d{1,3})*)?[" + _CLOSING
                  + r"]*(?:\s*" + _REFERENCE + r")*(?=\s|$)")
AFTER = re.compile(r"(?<!\s)(?:\s*" + _REFERENCE + r")+")
# A period after one of these ends no sentence: names, titles, references. "etc." and "al." end one before a capital.
ABBREVIATED = frozenset("e.g i.e cf vs fig figs eq eqs ref refs dr mr mrs ms prof st no nos vol pp p ch sec approx ca "
                        "resp ex env mm spp sp var subsp tab art inc".split())
# Of these, the ones that are words too: they end no sentence only before a number.
BEFORE_NUMBER = frozenset(("no", "nos"))
# Words that start a sentence and are no name: after one, a lone capital ("vitamin C. They") is no initial.
STARTERS = frozenset("The They It This These Those That There We In At For From With When While After Before But And "
                     "However Thus Therefore As If Our Its Their Il Elle Ils Elles Un Une Ce Cette Ces Dans Pour Par "
                     "Avec Mais Et Nous Vous Je Les".split())


def _table():
    out = {}
    for codes, to in (((0xAD, 0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF), ""),
                      ((0x2018, 0x2019, 0x201A, 0x201B, 0x2BC, 0x2032, 0xB4, 0x60, 0xFF07), "'"),
                      ((0x201C, 0x201D, 0x201E, 0x201F, 0xAB, 0xBB, 0x2033, 0xFF02), '"'),
                      ((*range(0x2010, 0x2016), 0x2212, 0xFE63, 0xFF0D), "-"), ((0x2026,), "...")):
        out.update({chr(code): to for code in codes})
    out.update({chr(0xFB00 + n): letters for n, letters in enumerate(("ff", "fi", "fl", "ffi", "ffl", "st", "st"))})
    return out


FOLD = _table()
_TRANSLATED = str.maketrans(FOLD)


def _marks(text):
    """The places of the marks of emphasis in ``text``."""
    out = set()
    for mark, pattern in EMPHASIS.items():
        for match in pattern.finditer(text) if mark in text else ():
            wide = len(match.group(1))
            out.update(range(match.start(), match.start() + wide))
            out.update(range(match.end() - wide, match.end()))
    return out


@functools.lru_cache(maxsize=32)
def _words(text, document=True):
    """``folded(text)``'s words without their places, many times faster: what says that a quotation is not there."""
    if document:
        dropped, at, kept = sorted(_marks(text)), 0, []
        for place in dropped:
            kept.append(text[at:place])
            at = place + 1
        text = "".join(kept) + text[at:]
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).translate(_TRANSLATED))


@functools.lru_cache(maxsize=16)
def folded(text, document=True):
    """``(folded, places)`` of ``text``: for each folded character, the place it came from, whether it is the first and
    the last of what that place became, and where that place ends (past the accents written after a letter)."""
    out, places = [], []
    dropped = _marks(text) if document else ()
    apart = not text.isascii() and not unicodedata.is_normalized("NFC", text)
    until = 0
    for at, char in enumerate(text):
        if at < until or at in dropped:
            continue
        if char.isspace():
            if not out or out[-1] != " ":
                out.append(" ")
                places.append((at, True, True, at + 1))
            continue
        until = at + 1
        if apart:
            while until < len(text) and unicodedata.combining(text[until]):
                until += 1
            char = unicodedata.normalize("NFC", text[at:until])
        to = FOLD.get(char, char)
        for n, one in enumerate(to):
            out.append(one)
            places.append((at, n == 0, n == len(to) - 1, until))
    return "".join(out), tuple(places)


@functools.lru_cache(maxsize=16)
def _joined(text, document=True):
    """``(words, places, hyphens)``: ``text`` folded, its hyphens inside words left out and kept apart, by the place of
    the letter that follows: True for one that is written, False for one at a line's end, where the word may have
    had none."""
    held, from_ = folded(text, document)
    out, places, hyphens, at = [], [], {}, 0
    while at < len(held):
        if held[at] == "-" and at and held[at - 1].isalpha():
            after = held[at + 1:at + 3]
            if after[:1].isalpha():
                hyphens[len(out)] = True
                at += 1
                continue
            if after[:1] == " " and after[1:].isalpha() and after[1:].islower() \
                    and "\n" in text[from_[at + 1][0]:from_[at + 2][0]]:
                hyphens[len(out)] = False
                at += 2
                continue
        out.append(held[at])
        places.append(from_[at])
        at += 1
    return "".join(out), tuple(places), hyphens


def _places(held, places, words, fits=lambda at: True):
    at = held.find(words)
    count = 0
    while at != -1 and count < MAX_FOUND:
        first, last = places[at], places[at + len(words) - 1]
        if first[1] and last[2] and fits(at):
            count += 1
            yield first[0], last[3]
        at = held.find(words, at + 1)


def locate(text, quote, document=True):
    """The places ``(start, end)`` of ``quote`` in ``text`` as written, MAX_FOUND at most, in order; None when the
    quotation is too short to look for. A quotation's first letter is met in either case (a sentence quoted inside
    another), and the mark that ends it is left out."""
    asked = _asked(quote, document)
    if len(asked) < MIN_QUOTE:
        return None
    return _located(text, asked, document)


def _asked(quote, document=True):
    return folded(quote, document)[0].strip().rstrip(".,;:!? ")


def _located(text, asked, document=True):
    held, tail = _words(text, document), asked[1:]
    # Its first letter aside, met in either case: words that are not there at all are found nowhere.
    if tail not in held and ("- " not in held or tail.replace("-", "") not in held.replace("- ", "").replace("-", "")):
        return []
    held, places = folded(text, document)
    found = []
    for words in dict.fromkeys((asked, asked[0].swapcase() + asked[1:])):
        found += _places(held, places, words)
    if found or "- " not in held:
        return sorted(found)[:MAX_FOUND]
    held, places, hyphens = _joined(text, document)
    if all(hyphens.values()):
        return []
    asked, _own, written = _joined(asked, document)

    def fits(at):
        return all(hyphens.get(n) is not True or n - at in written for n in range(at + 1, at + len(asked))) and all(
            at + n in hyphens for n in written)

    for words in dict.fromkeys((asked, asked[0].swapcase() + asked[1:])):
        found += _places(held, places, words, fits)
    return sorted(found)[:MAX_FOUND]


def holds(text, quote, document=True):
    """Whether ``text`` holds ``quote`` word for word; one with words left out (``...``, ``[...]``) by each of its
    pieces, in order. None when no piece is long enough to look for."""
    pieces = folded(quote, document)[0].replace("[...]", "...").replace("(...)", "...").split("...")
    looked, after = False, 0
    for piece in pieces:
        found = locate(text, piece, document)
        if found is None:
            continue
        looked = True
        place = next((end for start, end in found if start >= after), None)
        if place is None:
            return False
        after = place
    return True if looked else None


def paged(text):
    """``text`` with the marks of its pages made invisible, each place kept: a sentence goes on over a page's end."""
    return PAGE.sub(lambda mark: UNSEEN * len(mark.group(0)), text)


def said(text):
    """A passage as it is shown: on one line, nothing invisible."""
    return " ".join(text.replace(UNSEEN, "").split())


def _title(line, following):
    """Whether ``line`` stands for a title: no mark ends it, the line after it starts none of its words (no lower
    case), and it is well short of the lines after it (a paragraph's line is wrapped where the page ends)."""
    said = line.strip()
    if not following or following[0].strip()[:1].islower():
        return False
    widest = max((len(one.strip()) for one in following), default=0)
    return bool(said) and said[-1] not in ".,;:!?-" and len(said) < 0.6 * widest


def _ends_at(text, match, high):
    """Whether the mark ``match`` ends its sentence, in a paragraph that ends at ``high``."""
    after = text[match.end():min(high, match.end() + 40)].lstrip()
    if after[:1].islower():
        return False
    if match.group(0)[0] != ".":
        return True
    word = text[max(0, match.start() - 14):match.start()].split()
    word = word[-1].lstrip("(['\"") if word else ""
    if word.lower() in ("al", "etc") and after:
        return after[0].isupper()
    if word.lower() in BEFORE_NUMBER:
        return not after[:1].isdigit()
    if len(word) == 1 and word.isalpha() and word.isupper():
        return not after or after.split()[0].rstrip(",") in STARTERS
    return word.lower() not in ABBREVIATED


def _fenced(text, at):
    """Whether the place ``at`` of a document is inside a block of code."""
    return sum(line.lstrip().startswith(FENCES) for line in text[:at].split("\n")[:-1]) % 2 == 1 if any(
        mark in text for mark in FENCES) else False


def sentences(text, fenced=False):
    """The places ``(start, end)`` of the sentences of ``text``, in order, their marks included; ``fenced`` when it
    starts inside a block of code, whose lines stand alone."""
    blocks, at, open_ = [], 0, None
    lines = text.split("\n")
    for n, line in enumerate(lines):
        start, at = at, at + len(line) + 1
        if line and not line.strip(UNSEEN):
            continue        # a page's mark
        fence = line.lstrip().startswith(FENCES)
        alone = fenced or fence or line.lstrip().startswith(("#", "|"))
        if not line.strip() or alone or BLOCK.match(line):
            open_ = None
        if fence:
            fenced = not fenced
        if not line.strip():
            continue
        if open_ is None:
            blocks.append([start, start + len(line)])
            open_ = blocks[-1]
        else:
            open_[1] = start + len(line)
        if alone or _title(line, lines[n + 1:n + 3]):
            open_ = None
    out = []
    for low, high in blocks:
        low += MARK.match(text[low:high]).end()
        for match in STOP.finditer(text, low, high):
            if match.start() >= low and _ends_at(text, match, high):
                out.append((low, match.end()))
                low = match.end()
                while low < high and (text[low].isspace() or text[low] == UNSEEN):
                    low += 1
        if text[low:high].strip():
            out.append((low, high))
    return out


def _short(text, asked, document):
    """``judged`` for a quotation of a few letters: whole when a sentence of ``text`` that a mark ends (a title is
    none), or a line of code, is it and nothing more; None for any other, which would be met anywhere."""
    if not re.search(r"\w", asked):
        return None
    for start, end in _located(text, asked, document):
        low, high = text.rfind("\n", 0, start) + 1, text.find("\n", end)
        high = len(text) if high == -1 else high
        units = sentences(text[low:high]) if document else [(0, high - low)]
        for a, b in units:
            around = text[a + low:start] + text[end:b + low]
            if a + low <= start and end <= b + low and not re.search(r"\w", around) and (
                    not document or re.search(r"[.!?]", text[end:b + low])):
                return "whole", a + low, b + low
    return None


def judged(text, quote, document=True, near=None):
    """What ``quote`` is of ``text``: ``(state, start, end)`` -- ``whole``, a complete sentence or several, word for
    word; ``cut``, words of it that are not; ``absent`` -- with the place of the complete sentence that holds it (None
    when absent). A quotation too short to look for is ``whole`` when it is a complete sentence of its own, else None.
    With ``document`` false a complete line is ``whole`` too; with ``near``, a place of ``text``, the nearest one first;
    ``text`` with its pages' marks (``paged``) made invisible first."""
    if folded(quote, document)[0].strip(" .").replace("[...]", "...").count("..."):
        # Words left out: none of the source's sentences is complete, unless the source has these very marks.
        found = locate(text, quote, document)
        if not found:
            held = holds(text, quote, document)
            return None if held is None else ("absent", None, None) if not held else ("cut", None, None)
    else:
        found = locate(text, quote, document)
    if found is None:
        return _short(text, _asked(quote, document), document)
    if near is not None:
        found = sorted(found, key=lambda place: abs(place[0] - near))
    first = None
    for start, end in found:
        if not document:
            low = text.rfind("\n", 0, start) + 1
            high = text.find("\n", end)
            high = len(text) if high == -1 else high
            if not re.search(r"\w", text[low:start] + text[end:high]):
                return "whole", low + len(text[low:high]) - len(text[low:high].lstrip()), high
        floor, ceiling = max(0, start - AROUND), min(len(text), end + AROUND)
        near = [(a + floor, b + floor) for a, b in sentences(text[floor:ceiling], document and _fenced(text, floor)) if b + floor > start and a + floor < end]
        if not near:
            continue
        low, high = near[0][0], near[-1][1]
        stop = STOP.match(text, end, high)
        # An underscore is a mark in a document, a letter of a name in code.
        letter = r"[^\W_]" if document else r"\w"
        ended = not re.search(letter, AFTER.sub(" ", text[end:high])) or (stop is not None and stop.end() == high)
        if ended and not re.search(letter, text[low:start]):
            return "whole", low, high
        first = first or ("cut", low, high)
    return first or ("absent", None, None)
