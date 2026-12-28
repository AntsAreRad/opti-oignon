"""One section written in a small window, by a model the caller hands (``say(messages)``, its text): the document's
brief, the goals above the section, its neighbours' titles, the passages it may use, and the paragraphs already written
that bear on it (``recall.earlier``), in a room of their own. Nothing else of the text is sent, so a long document asks
no longer window than a short one.

``write`` gives operations on the document, for the caller to apply: nothing is changed here. A sentence with no
source is asked for once more, and stays marked when none is found. ``outline`` reads a plan a model proposed, as
operations too."""
import logging
import re

from . import plan, recall, support

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

ROOM = 24000                # characters of passages in one section's window
WORDS = 500                 # the length of a section that says none
LAST = 1200                 # characters of the text just before, shown for the thread
TOLD = """You write one section of a long document, from the passages given and nothing else.
Write one line for each sentence, in these forms only:
S: one sentence of the text
Q: "complete source sentence" [file name, lines first-last]
O: a sentence of your own that states no fact, only to link two ideas
After each S line, give one Q line for each source sentence that justifies it, copied whole, word for word. Never \
shorten, merge or reword it. What no passage says is not written. What the document says already is given apart: keep \
its names and its figures, do not say it again, and never copy it on a Q line, it proves nothing. Leave an empty line between two paragraphs. No title, \
no comment."""
PLANNED = """You propose the plan of a long document. Write it in these forms only:
# title of a part (length in words)
## title of a section (length in words)
goal: what the section must show, in one line
- a point it must cover
Use ## or ### under a part. No text of the document, no comment."""
# The same beside passages of the files it will be written from: what they do not say would stay empty. The passages
# come first, what is asked last.
FROM_FILES = """You propose the plan of a long document, which will be written from the user's files and nothing else. \
Passages of these files are given."""
ASKED = """Write the plan of this document in these forms only:
# title of a part
## title of a section (length in words)
goal: what the section must show, in one line
- a question
Use ## or ### under a part. Each line that begins with "-" is one short question on one thing, which ends with a \
question mark and which a sentence of the passages answers. Two to five questions a section. What no passage says has \
no place in the plan. Write it in the language of the document asked for. No text of the document, no comment."""
ASKS = 8                    # questions one section keeps, of a plan made from files
AGAIN = """This plan gives one section too many questions. Write it whole again: several sections, two to five questions \
each, no question twice."""
_TITLE = re.compile(r"(#{1,6})[ \t]{1,4}(\S[^\n]*)")
_LENGTH = re.compile(r"\((\d{1,5})[ \t]{0,2}(?:words|mots)?\)$")
_NUMBERED = re.compile(r"(?:\d{1,3}\.){1,6}\d{0,3}[ \t]+|\d{1,3}[ \t]*[).:-][ \t]+")


def _label(one):
    lines = f", lines {one['first']}-{one['last']}" if one["first"] else ""
    page = f", {one['page']}" if one.get("page") else ""
    return f"[{one['name']}{lines}{page}]"


def kept(passages, room=ROOM):
    """The passages that fit ``room`` characters, whole and in their order, and how many are left out."""
    out, used = [], 0
    for one in passages:
        size = len(one["text"]) + len(_label(one)) + 3
        if used + size <= room:
            out.append(one)
            used += size
    return out, len(passages) - len(out)


def _before(document, name):
    """``(block, text)``: the end of the text that comes just before ``name``; ``(None, '')`` when nothing is there."""
    last, text = None, ""
    for one, _depth in plan.walk(document):
        if one == name:
            break
        blocks = document["sections"][one]["blocks"]
        if blocks:
            last = blocks[-1]
            text = " ".join(sentence["text"] for sentence in document["blocks"][last]["sentences"])
    return last, text[-LAST:]


def question(document, name):
    """What the section ``name`` is about, in the words of the plan: what is searched for it."""
    section = document["sections"][name]
    above = [document["sections"][one]["title"] for one in plan.path(document, name)[:-1]]
    return ". ".join(part for part in (*above[-1:], section["title"], section["goal"], *section["points"][:6]) if part)


def messages(document, name, passages):
    """What the model is sent for ``name``. The passages and what is written already are data, in one envelope."""
    from ..agent import untrusted_context

    number, section = plan.numbers(document), document["sections"][name]
    reading = [one for one, _depth in plan.walk(document)]
    at = reading.index(name)

    def line(one):
        held = document["sections"][one]
        return f"{number[one]} {held['title']}" + (f" -- {held['goal']}" if held["goal"] else "")

    parts = [f"Document: {document['title']}" if document["title"] else "", document["brief"],
             "Above it in the plan:\n" + "\n".join(map(line, plan.path(document, name)[:-1]))
             if len(plan.path(document, name)) > 1 else "",
             "Just before it: " + line(reading[at - 1]) if at else "",
             "Just after it: " + line(reading[at + 1]) if at + 1 < len(reading) else "",
             "The section to write: " + line(name),
             "It must cover:\n" + "\n".join("- " + point for point in section["points"]) if section["points"] else "",
             f"Its length: about {section['words'] or WORDS} words."]
    last, before = _before(document, name)
    said = recall.earlier(document, name, question(document, name), without=last)
    data = untrusted_context.wrap_items(
        [("file", "\n\n".join(f"{_label(one)}\n{one['text']}" for one in passages)),
         ("retrieved", "What the document says already, elsewhere:\n" + "\n\n".join(
             f"[section {number[one['section']]} {document['sections'][one['section']]['title']}]\n{one['text']}" for one in said) if said else ""),
         ("retrieved", "The end of the text written before this section:\n" + before if before else "")])
    asked = "\n\n".join(part for part in parts if part)
    return [{"role": "system", "content": TOLD}, {"role": "user", "content": f"{data}\n\n{asked}" if data else asked}]


def write(document, name, passages, say, stopped=lambda: False, room=ROOM):
    """``(operations, report)`` for the section ``name``: its blocks replaced by what ``say`` wrote. No operation when
    it wrote nothing, or when it was stopped. The report counts the sentences by what they stand on, the sources given
    that no passage holds (``refused``), the sentences a second request gave a source (``asked``), the passages left
    out of the window, and whether the answer was ``cut`` at its limit (``say.cut``), its last line then left out. A
    second request that fails leaves the draft as it was."""
    plan.leaf(document, name)
    passages, left = kept(passages, room)
    report = {**dict.fromkeys(plan.STATES, 0), "refused": 0, "asked": 0, "left_out": left, "words": 0, "cut": False}
    if not passages:
        return [], report
    sent = messages(document, name, passages)
    draft = say(sent)
    if stopped():
        return [], report
    if getattr(say, "cut", False):
        # Its last line is not whole: a sentence cut in two is not the model's.
        report["cut"], draft = True, draft.rpartition("\n")[0]
    paragraphs, report["refused"] = support.read(draft, passages)
    request = support.ask(paragraphs)
    if request:
        try:
            reply = say([*sent, {"role": "assistant", "content": draft}, {"role": "user", "content": request}])
        except Exception:  # noqa: BLE001 - the draft stands: its sentences without a source stay marked
            logger.warning("the sentences without a source were not asked for again", exc_info=True)
            reply = ""
        if stopped():
            return [], report
        paragraphs, report["asked"] = support.completed(paragraphs, reply, passages)
    for sentences in paragraphs:
        for one in sentences:
            report[plan.state(one)] += 1
            report["words"] += len(one["text"].split())
    if not paragraphs:
        return [], report
    gone = [{"op": "remove_block", "id": block} for block in document["sections"][name]["blocks"]]
    return gone + [{"op": "add_block", "in": name, "sentences": sentences} for sentences in paragraphs], report


def propose(brief, say, passages=()):
    """The operations of the plan a model proposes for ``brief``, for the person to read before any is applied. Beside
    ``passages`` of the files it will be written from, its points are questions they answer: each once, a few a section. A
    model that lists them all in one is asked again, once."""
    from ..agent import untrusted_context

    passages, _left = kept(passages)
    if not passages:
        return outline(say([{"role": "system", "content": PLANNED}, {"role": "user", "content": brief}]))
    data = untrusted_context.wrap_items([("file", "\n\n".join(f"{_label(one)}\n{one['text']}" for one in passages))])
    sent = [{"role": "system", "content": FROM_FILES},
            {"role": "user", "content": f"{data}\n\nThe document asked for:\n{brief}\n\n{ASKED}"}]
    said = say(sent)
    planned = outline(said)
    if any(len(one["points"]) > ASKS for one in planned):
        try:
            more = outline(say([*sent, {"role": "assistant", "content": _shown(planned)}, {"role": "user", "content": AGAIN}]))
        except Exception:  # noqa: BLE001 - the first plan stands, its questions bounded
            logger.warning("the plan was not asked for again", exc_info=True)
            more = []
        planned = more if sum(bool(one["points"]) for one in more) > sum(bool(one["points"]) for one in planned) else planned
    asked = set()
    for one in planned:
        new = [point for point in dict.fromkeys(one["points"]) if point.casefold() not in asked][:ASKS]
        asked.update(point.casefold() for point in new)
        one["points"] = new
    return planned


def _shown(planned):
    """A plan as it was asked for, each section with its first questions: a model shown its own endless list goes on."""
    return "\n".join("\n".join([f"## {one['title']}", f"goal: {one['goal']}", *("- " + point for point in one["points"][:ASKS])]) for one in planned)


def outline(text):
    """The operations that make the plan written in ``text`` (see ``PLANNED``); the words that are of no form are left
    out, and a level that is skipped is the next one down."""
    out, above = [], []
    for line in (text or "")[:support.MAX_DRAFT].split("\n"):
        line = line.strip()
        title = _TITLE.fullmatch(line)
        if title:
            said = title.group(2).strip(" *_#")
            length = _LENGTH.search(said)
            words = min(int(length.group(1)), plan.MAX_WORDS) if length else 0
            said = _NUMBERED.sub("", said[:length.start()] if length else said, count=1).strip(" *_:")
            if not said or len(out) >= plan.MAX_SECTIONS:
                continue
            depth = min(len(title.group(1)), len(above) + 1, plan.MAX_DEPTH)
            out.append({"op": "add_section", "in": f"@{above[depth - 2]}" if depth > 1 else None,
                        "title": said[:plan.MAX_TITLE], "words": words, "goal": "", "points": []})
            above = [*above[:depth - 1], len(out)]
        elif out and line.lower().startswith(("goal:", "goal :", "but:", "but :")):
            out[-1]["goal"] = line.split(":", 1)[1].strip()[:plan.MAX_LINE]
        elif out and line[:2] in ("- ", "* ") and len(out[-1]["points"]) < plan.MAX_POINTS:
            out[-1]["points"].append(line[2:].strip()[:plan.MAX_LINE])
    return out


def page(document):
    """The document in Markdown: its titles numbered by their order, each sentence with the number of its sources, and
    the list of these, each the complete sentence with its file and lines. What has no source, or a source that is
    gone or says otherwise, is marked in the text."""
    number, notes, out = plan.numbers(document), {}, []
    if document["title"]:
        out.append("# " + document["title"])
    for name, depth in plan.walk(document):
        section = document["sections"][name]
        out.append(f"{'#' * min(depth + 1, 6)} {number[name]} {section['title']}")
        for block in section["blocks"]:
            said = []
            for one in document["blocks"][block]["sentences"]:
                marks = "".join(f"[{notes.setdefault(_noted(source), len(notes) + 1)}]" for source in one["supports"])
                said.append(_inert(one["text"]) + (" " + marks if marks else "") + MARKS[plan.state(one)])
            out.append(" ".join(said))
    if notes:
        out.append("## Sources")
        out.append("\n".join(f'{at}. "{_inert(said)}" {place}' for (said, place), at in notes.items()))
    return "\n\n".join(out) + "\n"


MARKS = {"sourced": "", "own": "", "link": " (the model's own words)", "bare": " (no source)",
         "lost": " (source changed)", "differs": " (to check)"}


_TAG = re.compile(r"<(?=[a-zA-Z/!])")
_ORDERS = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def _inert(text):
    """A sentence as text alone: a tag or a picture a source holds is shown, never fetched by what opens the file."""
    return _ORDERS.sub("", _TAG.sub("&lt;", text)).replace("![", "!\\[")


def _noted(source):
    return source["said"], _label({"name": source["file"], **source})
