"""What ties a sentence of a long text to its source, by rules and never by a model.

A draft comes in lines (``read``): ``S:`` a sentence, ``Q:`` the complete source sentence that justifies it with its
file and lines, ``O:`` words the model says state nothing, marked as such (``link``). A source is kept only when its sentence is found
in a passage, complete; a sentence with none is ``bare``, and said so. A line said to be the writer's own that holds a
figure is a statement like another. What a sentence says and its source does not is kept beside it
(``factcheck.compare``).

``follow`` looks for each source sentence in its file as it stands now: found at its place, or elsewhere (its lines are
moved with it), or no longer there as a complete sentence, which is ``lost``: a sign, a unit or a question mark that
came or went makes another sentence. A file that cannot be read is said to be
unread, and says nothing of its sentences."""
import bisect
import copy
import re

from . import plan

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

MAX_DRAFT = 60000           # characters of a draft read
MAX_ASKED = 20              # sentences asked for again
_HEAD = re.compile(r"[ \t>*_#-]{0,8}(?:\d{1,3}[.)][ \t]{0,4})?([SQO])[ \t*_]{0,4}:[*_]{0,4}")
_QUOTES = "\"'*_` " + "".join(map(chr, (0xA0, 0x202F, 0x2018, 0x2019, 0x201C, 0x201D, 0xAB, 0xBB)))

_APART = re.compile(r"\n[ \t]*\n|\n(?=[ \t]{0,8}(?:[-*+]|\d{1,3}[.)])[ \t])")    # an empty line, or a list's next line
_MARK = re.compile(r"\A(?:[ \t]{0,8}(?:[-*+>]|#{1,6}|\d{1,3}[.)])[ \t]+){1,4}")
# A quotation mark after a figure may be its unit, a star between two their product.
_DRESS = re.compile(r"""["'`\u2018\u2019\u201C\u201D](?<!\d.)|[*_](?!(?<=\d.)\d)""")
_ALIKE = str.maketrans({**dict.fromkeys((0xAB, 0xBB, 0xAD), None), **dict.fromkeys((0x2018, 0x2019), "'"),
                        **dict.fromkeys((0x201C, 0x201D), '"'),
                        **dict.fromkeys((0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2212), "-"),
                        0x2026: "...", 0xA0: " ", 0x202F: " "})
_ENDS = tuple(".!?:;" + chr(0x2026)) + ('"', ")", chr(0x201D), chr(0xBB))
_CLOSES = ('"', chr(0x201D), chr(0xBB))


def _rules():
    """The rules that read a quotation and compare it, asked for when a text is read."""
    from .. import quotations
    from ..factcheck import compare
    from ..mycelium import passage

    return quotations, compare, passage


def split(text):
    """The sentences of a line, a list's mark left out."""
    _quotations, _compare, passage = _rules()
    return [" ".join(text[low:high].split()) for low, high in passage.sentences(text)][:plan.MAX_SENTENCES]


def _bare(text, own=False):
    return {"text": text[:plan.MAX_SENTENCE], "own": False if re.search(r"\d", text) else own, "supports": [], "differs": []}


def _source(line, passages):
    """The support a ``Q:`` line gives, or None."""
    quotations, _compare, _passage = _rules()
    # The place comes after the quotation, which may hold brackets of its own.
    ends = max(line.rfind(mark) for mark in _CLOSES)
    at = line.find("[", ends + 1) if ends > 0 else line.rfind("[")
    words, cited = (line[:at], line[at:]) if at != -1 else (line, "")
    found = quotations.proof(words.strip(_QUOTES), cited, passages)
    if found is None or not found["said"] or len(found["said"]) > plan.MAX_SENTENCE:
        return None
    return {"file": found["name"][:plan.MAX_TITLE], "first": found["first"], "last": found["last"],
            "page": found["page"], "said": found["said"], "lost": False}


def _support(one, source):
    """``source`` added to a sentence, and what the two do not both say."""
    if source is None or len(one["supports"]) >= plan.MAX_SUPPORTS or source in one["supports"]:
        return
    one["supports"].append(source)
    one["own"] = False
    compared(one)


def compared(one):
    """Puts beside a sentence what it says and its sources do not; nothing found is no support said."""
    _quotations, compare, passage = _rules()
    one["differs"] = compare.differences(
        one["text"], "\n".join(source["said"] for source in one["supports"]),
        code=not all(source["file"].lower().endswith(passage.DOCUMENTS) for source in one["supports"]),
    ) if one["supports"] else []


def read(draft, passages):
    """``(paragraphs, refused)`` of a draft: its sentences, each with the sources found for it, and how many of the
    sources it gave were in no passage."""
    paragraphs, now, refused, fenced = [], [], 0, False
    for line in (draft or "")[:MAX_DRAFT].split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if not line.strip():
            if now:
                paragraphs.append(now)
                now = []
            continue
        head = _HEAD.match(line)
        kind, said = (head.group(1), line[head.end():].strip()) if head else ("S", line.strip())
        if not head and said.startswith("#") or not re.search(r"\w", said):
            continue
        if kind != "Q":
            now += [_bare(one, kind == "O" and plan.LINK) for one in split(said)][:plan.MAX_SENTENCES - len(now)]
            continue
        source = _source(said, passages)
        if source is None:
            refused += 1
        elif now:
            _support(now[-1], source)
    return paragraphs + ([now] if now else []), refused


def _parted(text, known):
    """The sentences of a person's paragraph, cut first around those of ``known`` that stand in it whole: one with no
    last mark, or followed by a small letter, is not run into the next."""
    text, out, low = " ".join(text.split()), [], 0
    for at, one in enumerate(known):
        start = text.find(one, low)
        if start == -1:
            continue
        end = start + len(one)
        after = text[end:].lstrip()
        follows = (not after or one[-1:] in _ENDS or after[:1].isupper()
                   or any(after.split()[0] == next_.split()[0] for next_ in known[at + 1:at + 2] if next_.split()))
        if follows and (start == low or text[:start].rstrip()[-1:] in _ENDS) and text[end:end + 1] in ("", " "):
            out += _said(text[low:start]) if text[low:start].strip() else []
            out.append(one)
            low = end + (text[end:end + 1] == " ")
    return out + (_said(text[low:]) if text[low:].strip() or not out else [])


def _said(text):
    """The sentences of a text: every word of it, in the sentence it stands before or in."""
    text = " ".join(text.split())
    spans, low, out = _rules()[2].sentences(text), 0, []
    for number, (_start, high) in enumerate(spans, 1):
        high = high if number < len(spans) else len(text)
        out.append(text[low:high].strip())
        low = high
    return out or [text]


def retold(sentences, text):
    """The paragraphs of ``text``, a person's words in place of ``sentences``: a sentence that is as it was is the
    same, one that is only reworded (half its words are there) keeps the sources of the one it was, compared again."""
    text = (text or "").strip()
    known = [one["text"] for one in sentences]
    paragraphs = [_parted(one, known) for one in _APART.split(text) if one.strip()] if len(text) <= MAX_DRAFT else ()
    if len(text) > MAX_DRAFT or any(len(one) > plan.MAX_SENTENCES or max(map(len, one)) > plan.MAX_SENTENCE
                                    for one in paragraphs):
        raise plan.Refused("the paragraph is too long: cut it in two")
    paragraphs = [[_bare(one) for one in some] for some in paragraphs]
    out = [one for some in paragraphs for one in some]
    left = list(range(len(sentences)))
    words = [set(re.findall(r"\w+", one["text"].lower())) for one in sentences]
    for same in (True, False):
        for at, one in enumerate(out):
            if "from" in one:
                continue
            said, best = set(re.findall(r"\w+", one["text"].lower())), None
            for old in left:
                near = one["text"] == sentences[old]["text"] if same else (
                    2 * len(said & words[old]) >= max(len(said), len(words[old]), 1))
                if near and (best is None or abs(old - at) < abs(best - at)):
                    best = old
            if best is None:
                continue
            left.remove(best)
            was = copy.deepcopy(sentences[best])
            if same:
                one.update(was)
            else:
                one.update(supports=was["supports"], own=False if re.search(r"\d", one["text"]) else was["own"])
                compared(one)
            one["from"] = best
    return [[{key: value for key, value in one.items() if key != "from"} for one in some] for some in paragraphs]


def bare(paragraphs):
    """The sentences with no source, in order, MAX_ASKED at most."""
    return [one for sentences in paragraphs for one in sentences if plan.state(one) == "bare"][:MAX_ASKED]


def ask(paragraphs):
    """What the writer is asked, once, for the sentences with no source; '' when each has one."""
    from ..agent import untrusted_context

    lines = [f"{number}. {one['text']}" for number, one in enumerate(bare(paragraphs), 1)]
    if not lines:
        return ""
    return ("These sentences of yours have no source. For each number, copy from the passages above the one complete "
            "sentence that justifies it, word for word, on one line written as:\n"
            'number. "complete source sentence" [file name, lines first-last]\n'
            "Write NONE after the number when no sentence of the passages says it. Write nothing else.\n\n"
            + untrusted_context.wrap_items([("retrieved", "\n".join(lines))]))


def completed(paragraphs, reply, passages):
    """``paragraphs`` with the sources ``reply`` gave to ``ask``, and how many: a new value, the sentences' words as
    they were."""
    out, given = copy.deepcopy(paragraphs), 0
    wanted = bare(out)
    for match in re.finditer(r"^[ \t*]{0,8}(\d{1,3})[.):][ \t]*(\S[^\n]*)$", (reply or "")[:MAX_DRAFT], re.MULTILINE):
        number = int(match.group(1))
        if 1 <= number <= len(wanted) and not wanted[number - 1]["supports"]:
            _support(wanted[number - 1], _source(match.group(2), passages))
            given += bool(wanted[number - 1]["supports"])
    return out, given


# -- The register of lost sources ------------------------------------------------------------------------------------


def _alike(text):
    """A sentence as it is compared with itself, later: its marks of a list, its emphasis, its quotation marks and its
    spaces apart, every other character counts."""
    return " ".join(_DRESS.sub("", _MARK.sub("", text, count=1)).translate(_ALIKE).split())


def _still(text, places, said, document, near):
    """Where the complete sentence ``said`` stands in ``text``, the nearest to ``near``; None when it does not."""
    held = places.get(_alike(said))
    if held:
        return min(held, key=lambda place: abs(place[0] - near))
    found = _rules()[2].judged(text, said, document, near)
    # Its words are there: so must be its sign, its unit and its end.
    if found is None or found[0] != "whole" or _alike(text[found[1]:found[2]]) != _alike(said):
        return None
    return found[1:]


def follow(document, read_file):
    """``(document, report)``: each source sentence looked for in its file now. ``read_file(name)`` gives the file's
    text, '' when there is no such file any more, or None when it cannot be read. The report: how many were
    ``checked``, how many are ``gone`` now, those ``moved`` and those newly ``lost`` or ``found`` again (``(block,
    place of the sentence, file, source sentence)``), and the files ``unread``."""
    _quotations, _compare, passage = _rules()
    out = copy.deepcopy(document)
    by_file = {}
    for name, block in out["blocks"].items():
        for at, one in enumerate(block["sentences"]):
            for source in one["supports"]:
                by_file.setdefault(source["file"], []).append((name, at, source))
    report = {"checked": 0, "gone": 0, "moved": [], "lost": [], "found": [], "unread": []}
    for file, held in by_file.items():
        try:
            text = read_file(file)
        except Exception:  # noqa: BLE001 - a file that cannot be read says nothing of its sentences
            text = None
        if not isinstance(text, str):
            report["unread"].append(file)
            continue
        text = passage.paged(text)
        starts = [0]
        for line in text.split("\n"):
            starts.append(starts[-1] + len(line) + 1)
        written, places = file.lower().endswith(passage.DOCUMENTS), {}
        for low, high in passage.sentences(text):
            places.setdefault(_alike(text[low:high]), []).append((low, high))
        for name, at, source in held:
            report["checked"] += 1
            near = starts[min(max(source["first"], 1), len(starts) - 1) - 1]
            found = _still(text, places, source["said"], written, near)
            here = (name, at, file, source["said"])
            if found is None:
                report["gone"] += 1
                if not source["lost"]:
                    report["lost"].append(here)
                source["lost"] = True
                continue
            if source["lost"]:
                report["found"].append(here)
            source["lost"] = False
            if source["first"]:
                first = bisect.bisect_right(starts, found[0])
                last = bisect.bisect_right(starts, max(found[0], found[1] - 1))
                if (first, last) != (source["first"], source["last"]):
                    report["moved"].append(here)
                    source["first"], source["last"] = first, last
    return out, report


def touched(document, blocks):
    """What a change of ``blocks`` reaches: ``(sections, above)`` in reading order -- those that hold them, and the
    sections over these, whose own words may rest on them. Nothing else of the document is concerned."""
    homes, above = plan.homes(document), plan.parents(document)
    held = {homes[name] for name in blocks if name in homes}
    over = set()
    for name in held:
        at = above[name]
        while at is not None:
            over.add(at)
            at = above[at]
    reading = [name for name, _depth in plan.walk(document)]
    return [name for name in reading if name in held], [name for name in reading if name in over - held]
