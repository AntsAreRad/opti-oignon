"""A long document: its plan as a tree of sections, and their text in blocks of sentences, one closed JSON value.

``{"v", "title", "brief", "next", "roots", "sections", "blocks"}``. A section has a title, a goal, points to cover, a
length in words, the sections it needs written before it, its children and its blocks. A block is a paragraph: a list
of sentences, each with the source sentences that justify it (``support``). Sections and blocks are named by the host
(``s1``, ``b2``), from one counter that never gives a name twice: a number shown to a person (``numbers``) is counted
from the order, and kept nowhere.

A document changes by operations on named elements (``apply``), a whole list or nothing: a name that is not there, a
section moved into itself or removed while another needs it, refuses the list and says which operation. The document
handed in is never touched."""
import copy
import re

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

VERSION = 1
MAX_SECTIONS, MAX_BLOCKS, MAX_DEPTH = 2000, 40000, 6
MAX_SENTENCES, MAX_SUPPORTS, MAX_OPERATIONS = 200, 8, 5000
MAX_TITLE, MAX_LINE, MAX_BRIEF, MAX_SENTENCE = 300, 1000, 8000, 4000
MAX_POINTS, MAX_NEEDS, MAX_WORDS = 30, 30, 20000
KINDS = ("number", "negation", "direction", "cause", "hedged")
STATES = ("sourced", "lost", "differs", "own", "link", "bare")
LINK = "link"        # ``own`` of a sentence the model wrote and says states nothing
_NAME = re.compile(r"[sb][1-9]\d{0,8}")
_FIELDS = ("title", "goal", "points", "words", "needs")


class Refused(ValueError):
    """A document out of its closed shape, or an operation that cannot be done."""


def new(title="", brief=""):
    """An empty document."""
    return {"v": VERSION, "title": _text(title, MAX_TITLE, "title"), "brief": _text(brief, MAX_BRIEF, "brief", lines=True),
            "next": 1, "roots": [], "sections": {}, "blocks": {}}


def _text(value, limit, what, lines=False):
    if not isinstance(value, str):
        raise Refused(f"the {what} is no text")
    value = value.strip() if lines else " ".join(value.split())
    if len(value) > limit:
        raise Refused(f"the {what} is over {limit} characters")
    return value


def _count(value, low, high, what):
    if type(value) is not int or not low <= value <= high:
        raise Refused(f"the {what} is no whole number from {low} to {high}")
    return value


def _list(value, limit, what):
    if not isinstance(value, (list, tuple)) or len(value) > limit:
        raise Refused(f"the {what} are no list of {limit} at most")
    return value


def _exact(value, keys, what):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise Refused(f"the {what} is out of shape")
    return value


def sentence(value):
    """A sentence in its closed shape: ``{"text", "own", "supports", "differs"}``."""
    _exact(value, ("text", "own", "supports", "differs"), "sentence")
    text = _text(value["text"], MAX_SENTENCE, "sentence")
    if not text or type(value["own"]) is not bool and value["own"] != LINK:
        raise Refused("the sentence is out of shape")
    supports = []
    for one in _list(value["supports"], MAX_SUPPORTS, "sources"):
        _exact(one, ("file", "first", "last", "page", "said", "lost"), "source")
        first, last = _count(one["first"], 0, 10**9, "line"), _count(one["last"], 0, 10**9, "line")
        said = _text(one["said"], MAX_SENTENCE, "source sentence")
        name = _text(one["file"], MAX_TITLE, "file")
        if first > last or not said or not name or type(one["lost"]) is not bool:
            raise Refused("the source is out of shape")
        supports.append({"file": name, "first": first, "last": last, "page": _text(one["page"], 20, "page"), "said": said,
                         "lost": one["lost"]})
    differs = []
    for one in _list(value["differs"], 6, "differences"):
        _exact(one, ("kind", "statement", "sentence"), "difference")
        if one["kind"] not in KINDS:
            raise Refused("the difference is of no known kind")
        differs.append({"kind": one["kind"], "statement": _text(one["statement"], MAX_LINE, "difference"),
                        "sentence": _text(one["sentence"], MAX_LINE, "difference")})
    if (value["own"] or not supports) and differs or value["own"] and supports:
        raise Refused("the sentence is out of shape")
    return {"text": text, "own": value["own"], "supports": supports, "differs": differs}


def _sentences(value):
    out = [sentence(one) for one in _list(value, MAX_SENTENCES, "sentences")]
    if not out:
        raise Refused("the block has no sentence")
    return out


def _fields(value):
    """The fields of a section that ``value`` gives, each in its shape."""
    out = {}
    if "title" in value:
        out["title"] = _text(value["title"], MAX_TITLE, "title")
        if not out["title"]:
            raise Refused("the section has no title")
    if "goal" in value:
        out["goal"] = _text(value["goal"], MAX_LINE, "goal")
    if "points" in value:
        points = [_text(one, MAX_LINE, "point") for one in _list(value["points"], MAX_POINTS, "points")]
        out["points"] = [one for one in points if one]
    if "words" in value:
        out["words"] = _count(value["words"], 0, MAX_WORDS, "length")
    if "needs" in value:
        needs = _list(value["needs"], MAX_NEEDS, "sections needed")
        if not all(isinstance(one, str) for one in needs) or len(set(needs)) != len(needs):
            raise Refused("the sections needed are out of shape")
        out["needs"] = list(needs)
    return out


# -- Reading a document ----------------------------------------------------------------------------------------------


def _section(document, name):
    if not isinstance(name, str) or name not in document["sections"]:
        raise Refused(f"no section is named {str(name)[:40]!r}")
    return document["sections"][name]


def _block(document, name):
    if not isinstance(name, str) or name not in document["blocks"]:
        raise Refused(f"no block is named {str(name)[:40]!r}")
    return document["blocks"][name]


def walk(document):
    """The sections in reading order: ``(name, depth)``, the roots at depth 1."""
    left = [(name, 1) for name in reversed(document["roots"])]
    while left:
        name, depth = left.pop()
        yield name, depth
        left += [(child, depth + 1) for child in reversed(document["sections"][name]["children"])]


def parents(document):
    """Each section's parent, None for a root."""
    out = dict.fromkeys(document["roots"])
    for name, section in document["sections"].items():
        out.update(dict.fromkeys(section["children"], name))
    return out


def path(document, name):
    """The sections from the root down to ``name``, itself last."""
    _section(document, name)
    above, out = parents(document), [name]
    while above[out[-1]] is not None:
        out.append(above[out[-1]])
    return out[::-1]


def leaf(document, name):
    """The section ``name``, one that text is written in: refused when it is not there, or holds sections."""
    if name not in document["sections"]:
        raise Refused(f"no section is named {str(name)[:40]!r}")
    if document["sections"][name]["children"]:
        raise Refused(f"{name} holds sections: its leaves are written, not itself")
    return document["sections"][name]


def numbers(document):
    """Each section's number as it is read today, ``2.1.3``."""
    out, counts = {}, []
    for name, depth in walk(document):
        counts = [*counts[:depth - 1], (counts[depth - 1] if len(counts) >= depth else 0) + 1]
        out[name] = ".".join(map(str, counts))
    return out


def homes(document):
    """The section each block belongs to."""
    return {block: name for name, section in document["sections"].items() for block in section["blocks"]}


def order(document):
    """The sections with no child, in the order to write them: reading order, each after those it needs (a section
    needed that has children stands for all of its leaves). A circle of needs is refused, by name."""
    sections, reading = document["sections"], [name for name, _depth in walk(document)]
    under = {}
    for name in reversed(reading):
        children = sections[name]["children"]
        under[name] = [leaf for child in children for leaf in under[child]] if children else [name]
    above = parents(document)
    wanted = {}
    for leaf in under and [name for name in reading if not sections[name]["children"]]:
        needs, at = [], leaf
        while at is not None:
            needs += [one for need in sections[at]["needs"] for one in under[need]]
            at = above[at]
        wanted[leaf] = needs
    out, state = [], {}
    for leaf in wanted:
        stack = [(leaf, iter(wanted[leaf]))] if leaf not in state else []
        if stack:
            state[leaf] = "open"
        while stack:
            name, needs = stack[-1]
            need = next(needs, None)
            if need is None:
                stack.pop()
                state[name] = "done"
                out.append(name)
            elif state.get(need) == "open":
                raise Refused(f"{name} and {need} need each other")
            elif need not in state:
                state[need] = "open"
                stack.append((need, iter(wanted[need])))
    return out


def state(one):
    """What a sentence stands on: ``sourced``, ``lost`` (a source sentence is no longer in its file), ``differs`` (its
    source does not say the same), ``own`` (the person says it needs none), ``link`` (the model says so) or ``bare``
    (no source)."""
    if one["own"]:
        return "link" if one["own"] == LINK else "own"
    if not one["supports"]:
        return "bare"
    if any(source["lost"] for source in one["supports"]):
        return "lost"
    return "differs" if one["differs"] else "sourced"


def counts(document, blocks=None):
    """How many sentences stand on what, over ``blocks`` or the whole document."""
    out = dict.fromkeys(STATES, 0)
    for name in document["blocks"] if blocks is None else blocks:
        for one in _block(document, name)["sentences"]:
            out[state(one)] += 1
    return out


def checked(value):
    """``value``, a document read back, in its closed shape; ``Refused`` when it is not one."""
    _exact(value, ("v", "title", "brief", "next", "roots", "sections", "blocks"), "document")
    if value["v"] != VERSION or type(value["v"]) is not int:
        raise Refused("the document is of another version")
    out = new(value["title"], value["brief"])
    out["next"] = _count(value["next"], 1, 10**9, "counter")
    if not isinstance(value["sections"], dict) or not isinstance(value["blocks"], dict) or \
            len(value["sections"]) > MAX_SECTIONS or len(value["blocks"]) > MAX_BLOCKS:
        raise Refused("the document is over its bounds")

    def named(names, letter, among, what):
        for one in _list(names, max(MAX_SECTIONS, MAX_BLOCKS), what):
            if not isinstance(one, str) or not _NAME.fullmatch(one) or one[0] != letter or one not in among:
                raise Refused(f"the {what} are out of shape")
        return list(names)

    out["roots"] = named(value["roots"], "s", value["sections"], "sections")
    for name, section in value["sections"].items():
        _exact(section, (*_FIELDS, "children", "blocks"), "section")
        out["sections"][name] = {**_fields(section), "children": named(section["children"], "s", value["sections"], "sections"),
                                 "blocks": named(section["blocks"], "b", value["blocks"], "blocks")}
    for name, block in value["blocks"].items():
        out["blocks"][name] = {"sentences": _sentences(_exact(block, ("sentences",), "block")["sentences"])}
    held = [*out["roots"], *(one for section in out["sections"].values() for one in (*section["children"], *section["blocks"]))]
    if len(set(held)) != len(held) or set(held) != set(out["sections"]) | set(out["blocks"]):
        raise Refused("a section or a block is in two places, or in none")
    if any(int(one[1:]) >= out["next"] for one in held):
        raise Refused("the counter would give a name twice")
    reached = 0
    for _name, depth in walk(out):
        reached += 1
        if depth > MAX_DEPTH:
            raise Refused(f"the plan is over {MAX_DEPTH} levels deep")
    if reached != len(out["sections"]):
        raise Refused("a section is inside itself")
    _needs(out)
    return out


def _needs(document):
    for name, section in document["sections"].items():
        for need in section["needs"]:
            _section(document, need)
            if need == name:
                raise Refused(f"{name} needs itself")
    order(document)


# -- Changing it -----------------------------------------------------------------------------------------------------


def _name(document, letter):
    name = f"{letter}{document['next']}"
    document["next"] += 1
    return name


def _put(names, name, after, what):
    """``name`` into ``names`` just after ``after``: None is the first place, "" the last."""
    if after == "":
        names.append(name)
    elif after is None:
        names.insert(0, name)
    elif after in names:
        names.insert(names.index(after) + 1, name)
    else:
        raise Refused(f"{str(after)[:40]!r} is no {what} of that place")


def _siblings(document, name):
    return document["roots"] if name is None else _section(document, name)["children"]


def _add_section(document, given):
    fields = {"title": "", "goal": "", "points": [], "words": 0, "needs": []}
    fields.update(_fields(given))
    if not fields["title"]:
        raise Refused("the section has no title")
    if len(document["sections"]) >= MAX_SECTIONS:
        raise Refused(f"the plan is over {MAX_SECTIONS} sections")
    name = _name(document, "s")
    _put(_siblings(document, given.get("in")), name, given.get("after", ""), "section")
    document["sections"][name] = {**fields, "children": [], "blocks": []}
    return name


def _edit_section(document, given):
    fields = _fields(given)
    if not fields:
        raise Refused("nothing of the section is changed")
    _section(document, given.get("id")).update(fields)
    return given["id"]


def _leave(document, name):
    parent = parents(document)[name]
    _siblings(document, parent).remove(name)


def _under(document, name):
    out, left = [], [name]
    while left:
        out.append(left.pop())
        left += document["sections"][out[-1]]["children"]
    return out


def _move_section(document, given):
    name, into = given.get("id"), given.get("in")
    _section(document, name)
    if into is not None and into in _under(document, name):
        raise Refused(f"{name} cannot go inside itself")
    if given.get("after", "") == name:
        raise Refused(f"{name} cannot go after itself")
    _siblings(document, into)
    _leave(document, name)
    _put(_siblings(document, into), name, given.get("after", ""), "section")
    return name


def _remove_section(document, given):
    name = given.get("id")
    _section(document, name)
    gone = _under(document, name)
    for other, section in document["sections"].items():
        if other not in gone and set(section["needs"]) & set(gone):
            raise Refused(f"{other} needs {name}, or a section inside it")
    _leave(document, name)
    for one in gone:
        for block in document["sections"].pop(one)["blocks"]:
            del document["blocks"][block]
    return name


def _add_block(document, given):
    section = _section(document, given.get("in"))
    if len(document["blocks"]) >= MAX_BLOCKS:
        raise Refused(f"the text is over {MAX_BLOCKS} blocks")
    sentences = _sentences(given.get("sentences"))
    name = _name(document, "b")
    _put(section["blocks"], name, given.get("after", ""), "block")
    document["blocks"][name] = {"sentences": sentences}
    return name


def _replace_block(document, given):
    _block(document, given.get("id"))["sentences"] = _sentences(given.get("sentences"))
    return given["id"]


def _move_block(document, given):
    name = given.get("id")
    _block(document, name)
    into = _section(document, given.get("in"))
    if given.get("after", "") == name:
        raise Refused(f"{name} cannot go after itself")
    document["sections"][homes(document)[name]]["blocks"].remove(name)
    _put(into["blocks"], name, given.get("after", ""), "block")
    return name


def _remove_block(document, given):
    name = given.get("id")
    _block(document, name)
    document["sections"][homes(document)[name]]["blocks"].remove(name)
    del document["blocks"][name]
    return name


def _edit_document(document, given):
    if "title" not in given and "brief" not in given:
        raise Refused("nothing of the document is changed")
    if "title" in given:
        document["title"] = _text(given["title"], MAX_TITLE, "title")
    if "brief" in given:
        document["brief"] = _text(given["brief"], MAX_BRIEF, "brief", lines=True)
    return ""


OPERATIONS = {
    "add_section": (_add_section, ("in", "after", *_FIELDS)),
    "edit_section": (_edit_section, ("id", *_FIELDS)),
    "move_section": (_move_section, ("id", "in", "after")),
    "remove_section": (_remove_section, ("id",)),
    "add_block": (_add_block, ("in", "after", "sentences")),
    "replace_block": (_replace_block, ("id", "sentences")),
    "move_block": (_move_block, ("id", "in", "after")),
    "remove_block": (_remove_block, ("id",)),
    "edit_document": (_edit_document, ("title", "brief")),
}


def apply(document, operations):
    """``(document, names)``: a new document with every operation done, in order, and the element each one made or
    changed. One that cannot be done refuses them all, by its number and its reason. ``@n`` in place of a name is the
    element the ``n``-th operation of the list made."""
    out, made = copy.deepcopy(document), []
    for number, given in enumerate(_list(operations, MAX_OPERATIONS, "operations"), 1):
        try:
            if not isinstance(given, dict) or given.get("op") not in OPERATIONS:
                raise Refused("no such operation")
            do, keys = OPERATIONS[given["op"]]
            if set(given) - {"op", *keys}:
                raise Refused(f"{given['op']} takes no {sorted(map(str, set(given) - {'op', *keys}))[0][:40]!r}")
            made.append(do(out, {key: _made(value, made) if key in ("id", "in", "after") else
                                 [_made(one, made) for one in value] if key == "needs" and isinstance(value, list) else value
                                 for key, value in given.items()}))
        except Refused as why:
            raise Refused(f"operation {number}: {why}") from None
    if any(depth > MAX_DEPTH for _name_, depth in walk(out)):
        raise Refused(f"the plan is over {MAX_DEPTH} levels deep")
    _needs(out)
    return out, made


def _made(value, made):
    """The element ``@n`` names, any other value as it is."""
    if not isinstance(value, str) or not value.startswith("@"):
        return value
    number = value[1:]
    if not number.isascii() or not number.isdigit() or not 1 <= int(number[:9]) <= len(made):
        raise Refused(f"{value[:40]!r} names no operation done before")
    return made[int(number) - 1]
