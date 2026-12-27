"""What a long document already says, for the section being written and for the person who reads it: ``earlier`` finds
its paragraphs that bear on a section, ``clashes`` its sentences that say nearly the same but for a figure, a
denial or a direction.

Both read the document as it is held, when they are asked: nothing is kept beside it, so nothing is late, and nothing
is left when it goes. What the document says is never a source of what it says: an error on one page is no proof on
another."""
import re

from . import plan

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

ROOM = 6000                 # characters of the document's own text in one section's window, their titles with them
MAX_CLASHES = 50            # looked for at most: past them, a document is corrected and read again
KINDS = ("number", "negation", "direction")
FEWEST = 2                  # the full words of the shortest sentence compared; two more when the other has one more
FIGURES = 3                 # the figures one sentence is said with at most: with more, it is a series, a log or a list
LOOKS = 2000                # the pairs compared at most among the sentences of the same words: a form filled in often
_MONTHS = frozenset("january february march april may june july august september october november december janvier "
                    "fevrier mars avril mai juin juillet aout septembre octobre novembre decembre".split())
_ENDING = re.compile(r"(?:ed|es|s|e)$")
# A name inside a sentence, a letter alone, a code, a thing with its number.
_NAMES = re.compile(r"(?<!\w)(?:[^\W\d_]+[-_]?\d[\w-]*|(?i:type|table|tableau|figure|fig\.?|chapter|chapitre|section|page|phase|"
                    r"day|jour|stage|stade|step|etape|level|niveau|group|groupe|part|partie|version|lot|site|zone)[ ]\d+(?:\.\d+)*"
                    r"|[A-Z][\w-]*)(?!\w)")
_OPENS = re.compile(r"(?:[Ii]n|[Ee]n|[Oo]n|[Ss]ince|[Bb]y|[Dd]epuis|[Dd]uring|[Aa]u|[Ll]e|[Aa]fter|[Bb]efore)[ ][^,]{0,24}\d{4}|\d{4}\b")


def _paragraphs(document):
    """``(block, section, text)`` of each paragraph, in reading order."""
    return [(block, name, " ".join(one["text"] for one in document["blocks"][block]["sentences"]))
            for name, _depth in plan.walk(document) for block in document["sections"][name]["blocks"]]


def earlier(document, name, question, room=ROOM, without=None):
    """The paragraphs outside the section ``name`` that hold the rarest words of ``question``, the best ones that fit
    ``room`` characters, whole and in reading order: ``[{"section", "text"}]``. A search by words: what says the same
    in others is not found. ``without``: a paragraph given another way."""
    import sqlite3

    from ..mycelium import lexis

    held = [one for one in _paragraphs(document) if one[1] != name and one[0] != without and one[2]]
    terms = lexis.question_terms(question)
    if not held or not terms:
        return []
    table = sqlite3.connect(":memory:")
    try:
        table.execute("CREATE VIRTUAL TABLE said USING fts5(body, words, tokenize = "
                      "\"porter unicode61 remove_diacritics 2\")")
        table.executemany("INSERT INTO said(rowid, body, words) VALUES (?, ?, ?)",
                          [(at, text, lexis.subwords(text)) for at, (_block, _section, text) in enumerate(held)])
        ranked = [row[0] for row in table.execute("SELECT rowid FROM said WHERE said MATCH ? ORDER BY rank, rowid LIMIT 200",
                                                  (lexis.match_expression(terms),))]
    finally:
        table.close()
    kept, used = [], 0
    for at in ranked:
        size = len(held[at][2]) + len(document["sections"][held[at][1]]["title"])
        if used + size <= room:
            kept.append(at)
            used += size
    return [{"section": held[at][1], "text": held[at][2]} for at in sorted(kept)]


def _rules():
    """The rules that compare two sentences, asked for when a document is read."""
    from ..factcheck import compare

    return compare


def _name(match):
    """A word that tells one subject from another: a name, a letter, a code, a numbered thing."""
    word = match.group(0)
    return "" if word.lower().rstrip("s") in _MONTHS else word.lower()


def _about(text):
    """``(names, words, turns)`` a sentence is about: its names, letters, codes and numbered things; its other full
    words, their endings cut, those of a denial, of a rise and of a fall, and "million", left out; and whether it says a
    rise or a fall."""
    compare = _rules()
    text = " ".join(text.split())
    names = frozenset(filter(None, map(_name, _NAMES.finditer(text[:1].lower() + text[1:]))))
    out = set()
    for word in re.findall(r"[^\W\d_]{2,}", compare.scope.key(text)[0]):
        if word not in compare.SAID and word.rstrip("s") not in compare.SCALES:
            out.add(_ENDING.sub("", word)[:8] if len(word) > 4 else word)
    return names, frozenset(out), bool(compare.scope.find_markers(text, compare.UP + compare.DOWN))


def clashes(document):
    """``(pairs, whole)``: the sentences that say nearly the same but for a figure, a denial or a direction, in reading
    order: ``[{"here": (block, place), "there": (block, place), "differs": [...]}]``, MAX_CLASHES at most, and whether
    every sentence was compared.

    Nearly the same: they name the same things, and hold the same words, but one more in one of the two. Two sentences
    that each have a word the other has not may speak of two things, and so may two that are dated of two years; they
    are left out; so is a sentence said with more figures than FIGURES. What is found may still speak of two things: that is for the person to say."""
    said, alike = [], {}
    for block, _name_, _text in _paragraphs(document):
        for at, one in enumerate(document["blocks"][block]["sentences"]):
            names, words, turns = _about(one["text"])
            if words and len(words) + turns >= FEWEST and "://" not in one["text"]:
                # A sentence said again word for word is the same one.
                alike.setdefault((names, words), {}).setdefault(one["text"], len(said))
                said.append((block, at, one["text"]))
    out, whole = [], True
    for (names, words), held in alike.items():
        near = [list(held.values())]
        if len(words) > FEWEST + 1:
            near += [list(alike[names, words - {word}].values()) for word in words if (names, words - {word}) in alike]
        looks, found = 0, []
        for number, others in enumerate(near):
            for place, one in enumerate(near[0]):
                for other in others[place + 1:] if number == 0 else others:
                    looks += 1
                    if looks > LOOKS:
                        whole = False
                        break
                    early, late = min(one, other), max(one, other)
                    differs = _differs(said[early][2], said[late][2])
                    if differs:
                        found.append((early, late, differs))
                else:
                    continue
                break
        figures = {gap[side] for _early, _late, differs in found for gap in differs if gap["kind"] == "number"
                   for side in ("statement", "sentence")}
        out += [one for one in found if len(figures) <= FIGURES or one[2][0]["kind"] != "number"]
        if len(out) > MAX_CLASHES:
            whole = False
            break
    return [{"here": said[late][:2], "there": said[early][:2], "differs": differs}
            for early, late, differs in sorted(out, key=lambda one: one[:2])[:MAX_CLASHES]], whole


def _differs(early, late):
    """What two sentences of the same words do not both say; nothing when their years tell them apart."""
    compare = _rules()
    found = [one for one in compare.differences(late, early, exact=True) if one["kind"] in KINDS
             and (one["kind"] != "number" or one["sentence"] or re.search(r"\d", early))]
    first, second = compare.years(early), compare.years(late)
    if first != second and (len(found) > 1 or not first or not second or _OPENS.match(early) or _OPENS.match(late)):
        return []
    return found
