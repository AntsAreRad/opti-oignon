#!/usr/bin/env python3
"""The window composer: registry state plus budget plus retrieval set gives a prompt.

A pure function. Given the system prompt, the Core, the receipt ledger and
its Cellar, the retrieval set, the Flesh, the tail and the current turn, it
assembles the window in a fixed order -- system, Core, receipts digest,
selected Peels, Flesh, tail, current turn -- under the caps of one rung of
``onion.yaml`` and returns the same prompt for the same inputs, having
mutated none of them. Two kinds of layer get two kinds of
treatment. Peels are a selection, so a retrieval set that does not fit is
cut to whole items and the cut is counted. Core, Flesh and the current turn
are not the composer's to cut: an oversize Core is refused because its bytes
must be the registry's, an oversize Flesh is refused because a turn leaves
the window only with a receipt, an oversize turn is refused because
truncating what the user just said is a lie about the question; the system
prompt and the tail are refused by name the same way, never cut.

Every recalled segment -- receipts, Peels, Flesh, the tail -- carries its
provenance and is marked as data, never as instruction; only the system
prompt, the Core and the current turn bear instruction. Rendering keeps the
tag. The token estimator is a seam: the default is the retriever's own
fallback and a caller injects its own count, so the window is counted once,
with the counter of the turn it is sent in. The budgets are one table per
rung of the context ladder (``ctx_ladder``, read from the governor's file)
and one reserve for all; a configuration where a rung has no table, a table
holds for no rung, a layer is missing or unknown, a table does not hold at
its rung, or a layer shrinks as the rung grows, is refused by name. A caller
that names no rung composes under ``home_rung``'s table without the system
prompt and the tail, which it does not lay, nor the room they hold: the
window before rungs, cap for cap.

The files the onion reads, ``onion.yaml`` and the governor's, are parsed
once for each text of the file (``read_onion``): every read reads the file
as the loaders read it before, and a text the kept parse was made from is
not parsed again. Every loader of the onion -- the budgets, the journal and
the ladder here, the gate, the queue's ladder and the librarian's own --
reads that parse, each with a copy of its own, and a file that does not
read is refused as each loader refused it.
"""

import json
import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path

checkpoint_before_apply = True

LAYERS = ("system", "core", "receipts", "peels", "flesh", "tail", "turn")
_INSTRUCTION_BEARING = frozenset({"system", "core", "turn"})
_CONFIG = Path(__file__).resolve().parent.parent / "config" / "onion.yaml"
# The governor's file, read as a file for its ladder: the governor's module is
# not the onion's to import.
_GOVERNOR_CONFIG = Path(__file__).resolve().parent.parent / "config" / "resource_governor.yaml"

# A frame marker found inside a segment's own text: the closing tag, bare or
# with attributes, or the opening bracket of a frame with its first attribute.
# Only ``render`` writes frames, so one found in a text was forged there and is
# defanged; a bracket holding the bare word is ordinary code and stays.
_FRAME_RE = re.compile(
    r"\[\s*/\s*data(?:\s*\]|\s+[^\]\n]*\]?)|\[\s*data(?:\s*:\s*|\s+)[\"']?\w+[\"']?\s*=[^\]\n]*\]?",
    re.IGNORECASE,
)
_FRAME_REDACTED = "[redacted-frame-marker]"
# The start of a marker left open at the very end of a text: segments are
# joined by blank lines, which a marker may hold, so ``[data`` closing one
# segment and ``]`` opening the next would make a frame between them. An
# opening is read on up to its first attribute's name, whose sign the next
# segment may hold. Its spaces are read one way only, so a long run of them
# costs their length, not its square.
_FRAME_TAIL_RE = re.compile(r"\[\s*(?:/\s*)?(?:data(?:(?:\s*:\s*|\s+)(?:[\"']?\w+[\"']?\s*)?)?)?$", re.IGNORECASE)
# What a frame header may carry from a tag: no bracket, no line break.
_TAG_UNSAFE = re.compile(r"[\[\]\r\n]")
# The head of a frame marker -- the closing tag, closed at once or not, or the
# opening bracket with its first attribute and its sign -- and no word after
# it: every match of ``_FRAME_RE`` opens on one, so a text with none left
# holds no marker, and the words a marker left open would have run on to stay.
# The same language as that pattern's head, its spaces read one way only.
_FRAME_HEAD_RE = re.compile(r"\[\s*/\s*data(?:\s*\])?|\[\s*data(?:\s*:\s*|\s+)[\"']?\w+[\"']?\s*=", re.IGNORECASE)
# The head of a marker of the untrusted-data envelope the executor wraps the
# window in -- its tag's name, open or closing, with the bracket that closes it
# at once -- and no word after it. The wrapper's pattern reads a marker from
# such a name to the next ``>``, across lines: a name left in the window would
# take every later byte with it, references included. Its spaces are read one
# way only.
_ENVELOPE_HEAD_RE = re.compile(r"</?\s*untrusted_data\b(?:\s*(?:/\s*)?>)?", re.IGNORECASE)
# The start of such a marker left open at the very end of a text: its
# bracket, with the slash of a closing tag or not -- the name may open the
# next part, past the line break that joins them.
_ENVELOPE_TAIL_RE = re.compile(r"</?\s*$")
_ENVELOPE_REDACTED = "[redacted-untrusted-marker]"


def defanged(text):
    """``text`` as the window and its envelope carry it, and how many markers that took.

    Each marker is defanged by its head alone: a frame's, then one left open
    at the very end, then the envelope's tag's name, then the start of one
    left open at the very end -- the words after it are kept, so a marker the
    user typed costs the reader its name and nothing more. A text defanged
    here holds no head the composer or the wrapper read a marker from, nor the
    start of one a part after it could finish, so both pass it unchanged: a
    caller that shows it shows the bytes the model reads, and can say how many
    it changed.
    """
    count = 0

    def counted(redacted):
        def sub(_match):
            nonlocal count
            count += 1
            return redacted
        return sub

    text = _FRAME_HEAD_RE.sub(counted(_FRAME_REDACTED), str(text))
    text = _FRAME_TAIL_RE.sub(counted(_FRAME_REDACTED), text)
    text = _ENVELOPE_HEAD_RE.sub(counted(_ENVELOPE_REDACTED), text)
    text = _ENVELOPE_TAIL_RE.sub(counted(_ENVELOPE_REDACTED), text)
    return text, count


class BudgetError(ValueError):
    """The window cannot be assembled under this budget without cutting what may not be cut.

    ``motive`` says what refused it, from a closed set -- a layer of
    ``LAYERS``, or ``window``, ``rung``, ``count``, ``config``, ``document``,
    ``tools`` or ``wrap`` -- and ``figures`` its whole numbers, the count then
    the cap where there are both: what a caller shows of a refusal, never its
    words.
    """

    def __init__(self, message="", *, motive="", figures=()):
        super().__init__(message)
        self.motive = motive
        self.figures = tuple(figures)


def estimate_tokens(text):
    """The fallback estimate, the same as the retriever's; a tokenizer replaces it."""
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.3))


def _whole(value):
    """Whether ``value`` is a whole number of tokens: an integer, never a bool, never negative."""
    return type(value) is int and value >= 0


@dataclass(frozen=True)
class Budget:
    window: int
    reserve: int
    core: int
    receipts: int
    peels: int
    flesh: int
    turn: int
    system: int = 0
    tail: int = 0
    # The share of the Core's cap a pin, a supersession or an accepted
    # proposal leaves free: the Core is counted with a turn's counter, and the
    # next turn may count it with another model's.
    core_margin: float = 0.0

    def core_room(self):
        """What the Core may grow to: its cap, less the share held back for the counts of other models and, with
        any share held back, one token for the counts' rounding down."""
        return self.core - int(self.core * self.core_margin) - (1 if self.core_margin else 0)

    def validate(self):
        """Every reason this budget cannot be assembled under, or an empty list."""
        errors = []
        for name in ("window", "reserve") + LAYERS:
            value = getattr(self, name)
            if not _whole(value):
                errors.append(f"{name}: {value!r} is not a non-negative integer")
        margin = self.core_margin
        if type(margin) not in (int, float) or not 0.0 <= margin < 1.0:
            errors.append(f"core_margin: {margin!r} is not a share in [0, 1)")
        if errors:
            return errors
        if self.core <= 0 or self.turn <= 0:
            errors.append("core and turn caps must be positive: both are refused when over, never cut")
        caps = sum(getattr(self, layer) for layer in LAYERS)
        if caps + self.reserve > self.window:
            errors.append(
                f"oversubscribed: layer caps {caps} + reserve {self.reserve} exceed the window {self.window}"
            )
        return errors


@dataclass(frozen=True)
class Budgets:
    """One budget per rung of the context ladder, one reserve for all, the rung whose table a caller that names
    none composes under, where a conversation starts (``home``), the last one it may grow to (``grow``; 0 when it
    stays at home), and the one it stands at (``stand``; 0 for home)."""

    reserve: int
    home: int
    tables: tuple
    grow: int = 0
    stand: int = 0

    @property
    def rungs(self):
        return tuple(rung for rung, _budget in self.tables)

    def at(self, num_ctx):
        """The budget of the largest rung at or under ``num_ctx``; refused by name under the smallest."""
        if not _whole(num_ctx):
            raise BudgetError(f"num_ctx {num_ctx!r} is not a whole number of tokens", motive="rung")
        held = [budget for rung, budget in self.tables if rung <= num_ctx]
        if not held:
            raise BudgetError(f"num_ctx {num_ctx} is under the smallest rung {self.rungs[0]}: no table holds there",
                              motive="rung", figures=(num_ctx, self.rungs[0]))
        return held[-1]

    def unnamed(self):
        """What a caller that names no rung composes under: ``home_rung``'s table without the system prompt and
        the tail, which such a caller does not lay, nor the room they hold."""
        home = self.at(self.home)
        return replace(home, window=home.window - home.system - home.tail, system=0, tail=0)


# The one parse kept of each file the onion reads, by the file's absolute path, the last ``_PARSES`` of them, keyed
# on the text it was made from. Every read reads the file by the call each loader made before any parse was kept, so
# a read that fails fails there, as it did; a text equal to the kept one is served the kept parse, and any other is
# parsed, and kept unless the parse refused anything: a refusal is never kept, and the next read parses again. Equal
# text is a test no clock, attribute cache or file system can get wrong, and nothing of the file but its text is
# read. One reload at a time, the kept parse looked for again under the lock; a read of a kept text takes no lock.
_PARSES = 8
_parses = {}
_parse_lock = threading.Lock()


@dataclass(frozen=True)
class _Parse:
    """One parse of a file: the text it was made from (``key``), and what each reader takes of it -- the document
    ``yaml.safe_load`` builds, and the keys named twice that the budgets' and the journal's readers find on the
    composed node -- each as ``(value, refusal)``."""

    key: str
    document: tuple
    budgets: tuple
    journal: tuple

    @property
    def whole(self):
        """Whether every reader reads it: no refusal on the way."""
        return all(refusal is None for _value, refusal in (self.document, self.budgets, self.journal))

    def value(self):
        """The document, a copy of its own for each caller; raises what refused it."""
        import copy

        value, refusal = self.document
        if refusal is not None:
            raise refusal
        return copy.deepcopy(value)

    def twice(self, reader):
        """The keys ``reader`` -- ``budgets`` or ``journal`` -- finds named twice, a new list; raises what refused it."""
        found, refusal = getattr(self, reader)
        if refusal is not None:
            raise refusal
        return list(found)


def _attempt(call, *args):
    """``(call(*args), None)``, or ``(None, what it raised)``."""
    try:
        return call(*args), None
    except Exception as exc:  # noqa: BLE001 - kept, and raised by the reader that reads it
        return None, exc


def _read_twice(check, root, name):
    """``check`` read on ``root`` with a constructor of its own: a key one reader cannot build stops no other."""
    import yaml

    loader = yaml.SafeLoader("")
    try:
        return check(loader, root, name)
    finally:
        loader.dispose()


def _parse(text, name, key=None):
    """``text`` composed once and read by every reader of the onion: the keys named twice read off the composed
    node first, the budgets' and the journal's -- a merge key rewrites the node as the document is built -- then the
    document; a text the reader or the composer refuses is refused to every reader."""
    import yaml

    try:
        loader = yaml.SafeLoader(text)
    except Exception as exc:  # noqa: BLE001 - kept, and raised by the reader that reads it
        refused = (None, exc)
        return _Parse(key, refused, refused, refused)
    try:
        root, refusal = _attempt(loader.get_single_node)
        if refusal is not None:
            refused = (None, refusal)
            return _Parse(key, refused, refused, refused)
        budgets = _attempt(_read_twice, _named_twice, root, name)
        journal = _attempt(_read_twice, _journal_twice, root, name)
        document = _attempt(lambda: loader.construct_document(root) if root is not None else None)
    finally:
        loader.dispose()
    return _Parse(key, document, budgets, journal)


def _parsed(target):
    """The parse of the file at ``target`` as it reads now: the one kept for its text, or a new one.

    The file is read as each loader read it before any parse was kept, and
    its text compared with the one the kept parse was made from: a parse is
    made only for a text none was kept for, and kept only when it refused
    nothing.
    """
    import os

    target = Path(target)
    text = target.read_text(encoding="utf-8")
    spelled = os.path.abspath(target)
    key = text
    held = _parses.get(spelled)
    if held is not None and held.key == key:
        return held
    with _parse_lock:
        held = _parses.get(spelled)
        if held is not None and held.key == key:
            return held
        parse = _parse(text, target.name, key)
        _parses.pop(spelled, None)
        if parse.whole:
            _parses[spelled] = parse
            while len(_parses) > _PARSES:
                _parses.pop(next(iter(_parses)))
        return parse


def read_onion(path=None):
    """The onion's file -- ``onion.yaml``, or the file at ``path`` -- as ``yaml.safe_load`` reads it, from the one
    parse kept for the file's text, and refused as that read refuses it. Every caller has a copy of its own: what
    one does to it reaches no other caller, nor the next read."""
    return _parsed(path or _CONFIG).value()


def read_ladder(path=None):
    """The context ladder of the governor's file, ascending, and "" -- or None and why it cannot be read.

    The onion holds the ladder to what was written: a list of distinct
    positive whole numbers. The governor reads it more loosely -- it keeps
    its own default where its file holds no list, an empty one, or a value
    it cannot read as a positive integer; it truncates a value it can read
    as a number (4096.0, "4096", 4096.7); it keeps a rung named twice -- and
    the onion refuses each of these by name: a budget for a ladder nobody
    wrote is a guess. The file is read from its one parse (``_parsed``).
    """
    target = Path(path or _GOVERNOR_CONFIG)
    try:
        raw = _parsed(target).value() or {}
    except Exception as exc:  # noqa: BLE001 - said, and refused by name
        return None, f"ctx_ladder unreadable in {target.name}: {type(exc).__name__}"
    ladder = raw.get("ctx_ladder") if isinstance(raw, dict) else None
    if not isinstance(ladder, list) or not ladder:
        return None, f"ctx_ladder unreadable in {target.name}: missing or empty"
    if not all(_whole(rung) and rung > 0 for rung in ladder):
        return None, f"ctx_ladder unreadable in {target.name}: {ladder!r} holds a value that is no positive whole number"
    if len(set(ladder)) != len(ladder):
        return None, f"ctx_ladder unreadable in {target.name}: {ladder!r} names a rung twice"
    return tuple(sorted(ladder)), ""


def _named_twice(loader, root, name):
    """The keys named twice where the budgets are read -- at the top of the file, in ``budgets`` and in each of its
    tables -- which a load takes at their last value without a word: keys compared as the load builds them, read
    off the composed node before a merge key rewrites it; a merge key is a merge, never a key named twice."""
    import yaml

    found = []

    def keys(node, where):
        if not isinstance(node, yaml.MappingNode):
            return {}
        held = {}
        for key, value in node.value:
            if key.tag == "tag:yaml.org,2002:merge" or not isinstance(key, yaml.ScalarNode):
                continue
            built = loader.construct_object(key)
            if built in held:
                found.append(f"{where} names {built!r} twice: the last would win without a word")
            held[built] = value
        return held

    rows = keys(keys(root, name).get("budgets"), "budgets")
    for rung, row in rows.items():
        keys(row, f"the table of {rung}")
    return found


def load_budgets(path=None, *, governor_path=None):
    """The budgets of ``onion.yaml``, one per rung of the governor's ladder; refused by name, every reason at once."""
    target = Path(path or _CONFIG)
    parse = _parsed(target)
    errors = parse.twice("budgets")
    raw = parse.value() or {}
    if not isinstance(raw, dict):
        raise BudgetError(f"{target.name} holds no mapping: no budget to read", motive="config")
    ladder, why = read_ladder(governor_path)
    if why:
        errors.append(why)
    if "window" in raw or "layers" in raw:
        errors.append("window and layers are gone: the budget is a table per rung (budgets)")
    reserve = raw.get("reserve")
    if not _whole(reserve):
        errors.append(f"reserve: {reserve!r} is not a non-negative integer")
    margin = raw.get("core_margin")
    margin_reads = type(margin) in (int, float) and 0.0 <= margin < 1.0
    if not margin_reads:
        errors.append(f"core_margin: {margin!r} is not a share in [0, 1)")
    rows = raw.get("budgets")
    if not isinstance(rows, dict) or not rows:
        errors.append("budgets: no table per rung")
        rows = {}
    tables = {}
    for key, row in rows.items():
        if not (_whole(key) and key > 0):
            errors.append(f"table key {key!r} is no positive whole number of tokens")
            continue
        if ladder is not None and key not in ladder:
            errors.append(f"table {key} is for no rung of ctx_ladder {list(ladder)}")
        if not isinstance(row, dict):
            errors.append(f"rung {key}: its table is not a mapping of layers")
            continue
        unknown = sorted(str(name) for name in row if name not in LAYERS)
        missing = [name for name in LAYERS if name not in row]
        errors.extend(f"rung {key}: unknown layer {name!r}" for name in unknown)
        errors.extend(f"rung {key}: {name} is missing" for name in missing)
        if unknown or missing:
            # The caps it does hold are still read: every reason at once.
            errors.extend(f"rung {key}: {name}: {row[name]!r} is not a non-negative integer"
                          for name in LAYERS if name in row and not _whole(row[name]))
            continue
        # A reserve or a margin that does not read is refused on its own; the
        # tables are still read, held at their rungs and compared.
        budget = Budget(window=key, reserve=reserve if _whole(reserve) else 0, **{name: row[name] for name in LAYERS},
                        core_margin=margin if margin_reads else 0.0)
        found = budget.validate()
        errors.extend(f"rung {key}: {error}" for error in found)
        if not found:
            tables[key] = budget
    if ladder is not None:
        errors.extend(f"rung {rung} of ctx_ladder {list(ladder)} has no table" for rung in ladder if rung not in rows)
    ordered = sorted(tables.items())
    for (low, below), (high, above) in zip(ordered, ordered[1:]):
        for name in LAYERS:
            if getattr(above, name) < getattr(below, name):
                errors.append(f"rung {high}: {name} {getattr(above, name)} is under rung {low}'s "
                              f"{getattr(below, name)}: a layer never shrinks as the rung grows")
    home = raw.get("home_rung")
    if not (_whole(home) and home in rows and (ladder is None or home in ladder)):
        errors.append(f"home_rung {home!r} is no rung with a table")
    grow = raw.get("grow_rung", home)
    if not (_whole(grow) and grow in rows and (ladder is None or grow in ladder) and _whole(home) and grow >= home):
        errors.append(f"grow_rung {grow!r} is no rung with a table at or past home_rung")
    if errors:
        raise BudgetError("; ".join(errors), motive="config")
    return Budgets(reserve=reserve, home=home, tables=tuple(ordered), grow=grow)


def load_budget(path=None, *, rung=None, governor_path=None):
    """The budget of ``onion.yaml`` at ``rung`` -- the largest rung at or under it -- or, when none is named,
    what a caller that names none composes under (``Budgets.unnamed``)."""
    budgets = load_budgets(path, governor_path=governor_path)
    return budgets.unnamed() if rung is None else budgets.at(rung)


@dataclass(frozen=True)
class Peel:
    """One retrieved summary, with where it came from."""

    text: str
    provenance: str
    score: float = 0.0


@dataclass(frozen=True)
class Segment:
    layer: str
    text: str
    provenance: str
    tokens: int
    instruction_bearing: bool


@dataclass(frozen=True)
class Prompt:
    segments: tuple
    tokens: int
    core_root: str
    dropped_peels: int
    # How many open receipts the digest folded into one line to keep the
    # receipts layer within its cap.
    folded_receipts: int = 0

    def render(self):
        """The window as text. Recalled segments are framed as quoted data with their tag.

        No segment text opens or closes a frame: a marker found in any of
        them, the Core and the turn included, is defanged first, so the only
        frames in the window are the ones written here. Nor does one hold the
        name of the envelope's tag, which the wrapper reads a marker from up to
        its next ``>``: the names are defanged here, each alone, so no segment
        takes the bytes of the next ones with it; nor the start of either
        marker left open at its end, which the next segment -- the turn after
        the Core, with no frame between them -- could finish.
        """
        parts = []
        for seg in self.segments:
            text = _defang(seg.text)
            parts.append(text if seg.instruction_bearing else _framed(seg.layer, seg.provenance, text))
        return "\n\n".join(parts)


def _defang(text):
    """``text`` with every frame and envelope marker defanged, and the start of either left open at its end."""
    text = _FRAME_TAIL_RE.sub(_FRAME_REDACTED, _FRAME_RE.sub(_FRAME_REDACTED, str(text)))
    return _ENVELOPE_TAIL_RE.sub(_ENVELOPE_REDACTED, _ENVELOPE_HEAD_RE.sub(_ENVELOPE_REDACTED, text))


def _framed(layer, provenance, text):
    """A recalled part as the window frames it, quoted data with its tag: ``text`` defanged already."""
    layer = _TAG_UNSAFE.sub("", str(layer))
    provenance = _TAG_UNSAFE.sub("", str(provenance))
    return f"[data layer={layer} provenance={provenance}]\n{text}\n[/data]"


def _segment(layer, text, provenance, estimate):
    return Segment(
        layer=layer,
        text=text,
        provenance=provenance,
        tokens=estimate(text),
        instruction_bearing=layer in _INSTRUCTION_BEARING,
    )


def _refuse_over(layer, tokens, cap, why):
    if tokens > cap:
        raise BudgetError(f"{layer} is {tokens} tokens against a cap of {cap}: {why}", motive=layer,
                          figures=(tokens, cap))


# The words of a refusal over a cap, as both assemblies write them: its layer, then its count and its cap.
_OVER_RE = re.compile(r"(\w+) is (\d+) tokens against a cap of (\d+):")


def _refused_in(words):
    """The refusal ``words`` say, its motive and figures read back from them; words that name no cap are the
    count's."""
    found = _OVER_RE.match(words)
    if found is None:
        return BudgetError(words, motive="count")
    return BudgetError(words, motive=found.group(1), figures=(int(found.group(2)), int(found.group(3))))


# The shape of the native assembly's arguments: a core whose COMPOSE_FORMAT
# says another is not asked, and the reference assembles.
_COMPOSE_FORMAT = 2
# A count stays under this: far past any window, and low enough that no sum
# of parts leaves the native core's integers.
_MOST_TOKENS = 2 ** 32

_WHY = {
    "system": "the system prompt is never cut",
    "core": "the Core is never cut, it is the registry's bytes",
    "receipts": "resolve or archive receipts first",
    "flesh": "a turn leaves the window only with a receipt; evict first, the composer drops nothing",
    "tail": "the tail is never cut here; its caller fits its sources to the cap",
    "turn": "the current turn is never truncated",
    "window": "the generation reserve is not assembled into",
}


def _native_compose():
    """The native assembly of counted parts, or None: asked at the call, never at import, and only of a core that
    takes the parts' shape."""
    try:
        from opti_oignon.native import load
    except Exception:  # noqa: BLE001 - absence is the reference path
        return None
    core = load()
    if core is None or getattr(core, "COMPOSE_FORMAT", None) != _COMPOSE_FORMAT:
        return None
    return getattr(core, "compose_counted", None)


@dataclass(frozen=True)
class _Parts:
    """Every part of one window, in order, each counted once: ``(text, provenance, tokens)``, or None for a part
    that is not laid."""

    system: tuple | None
    core: tuple
    receipts: tuple | None
    peels: tuple
    flesh: tuple
    tail: tuple | None
    turn: tuple
    core_root: str
    folded: int


def _part(layer, text, provenance, estimate):
    tokens = estimate(text)
    if not (_whole(tokens) and tokens < _MOST_TOKENS):
        raise BudgetError(f"the counter gave {tokens!r} for a part of the {layer}: no whole number of tokens "
                          f"under {_MOST_TOKENS}", motive="count")
    return text, provenance, tokens


def _count(core, ledger, cellar, retrieval, flesh, turn, budget, estimate, system, tail):
    """The parts of the window, each counted once, before anything is laid: both assemblies take the same counts."""
    core_text = core.text()
    core_root = core.root()
    # The ledger folds its digest with the same counter, each of its counts
    # held to what a part's count is held to.
    digest, folded = ledger.render(
        cellar, cap=budget.receipts, estimate=lambda text: _part("receipts", text, "receipts", estimate)[2],
    )
    turns = flesh.turns() if hasattr(flesh, "turns") else [dict(t) for t in flesh]
    return _Parts(
        system=_part("system", system, "system", estimate) if system else None,
        core=_part("core", core_text, f"core:{core_root}", estimate),
        receipts=_part("receipts", digest, "receipts", estimate) if digest else None,
        peels=tuple(_part("peels", peel.text, peel.provenance, estimate) for peel in retrieval),
        flesh=tuple(
            _part("flesh", str(t.get("text", "")), f"flesh:{t.get('turn_id', '')}:{t.get('role', '')}", estimate)
            for t in turns
        ),
        tail=_part("tail", tail, "tail", estimate) if tail else None,
        turn=_part("turn", turn, "turn", estimate),
        core_root=core_root,
        folded=folded,
    )


def _assemble(parts, budget):
    """The reference assembly of counted parts: ``(segments, total, dropped)``.

    What may not be cut is refused by name over its cap; the peels are cut
    to whole items and the cut is counted; the total is held under the
    window less the reserve.
    """
    segments = []

    def lay(layer, part, refused=True):
        text, provenance, tokens = part
        if refused:
            _refuse_over(layer, tokens, getattr(budget, layer), _WHY[layer])
        segments.append(Segment(layer, text, provenance, tokens, layer in _INSTRUCTION_BEARING))

    if parts.system is not None:
        lay("system", parts.system)
    lay("core", parts.core)
    # The digest folds its oldest lines to keep within its cap, so the
    # receipts layer can no longer refuse the block; the check stays as the
    # statement of the bound.
    if parts.receipts is not None:
        lay("receipts", parts.receipts)
    used, dropped = 0, 0
    for part in parts.peels:
        if used + part[2] > budget.peels:
            dropped += 1
            continue
        used += part[2]
        lay("peels", part, refused=False)
    _refuse_over("flesh", sum(part[2] for part in parts.flesh), budget.flesh, _WHY["flesh"])
    for part in parts.flesh:
        lay("flesh", part, refused=False)
    if parts.tail is not None:
        lay("tail", parts.tail)
    lay("turn", parts.turn)
    total = sum(s.tokens for s in segments)
    _refuse_over("window", total, budget.window - budget.reserve, _WHY["window"])
    return segments, total, dropped


def _assemble_natively(assemble, parts, budget):
    """The same assembly through the native core; its refusals are the reference's words. A text or a number the
    core cannot carry -- a lone surrogate, a cap past its integers -- goes to the reference."""

    def carried(part):
        return None if part is None else (str(part[0]), str(part[1]), part[2])

    try:
        segments, total, dropped = assemble(
            carried(parts.system),
            carried(parts.core),
            carried(parts.receipts),
            [carried(part) for part in parts.peels],
            [carried(part) for part in parts.flesh],
            carried(parts.tail),
            carried(parts.turn),
            (budget.window, budget.reserve) + tuple(getattr(budget, layer) for layer in LAYERS),
        )
    except (UnicodeError, OverflowError):
        return _assemble(parts, budget)
    except ValueError as exc:
        raise _refused_in(str(exc)) from None
    return [Segment(*segment) for segment in segments], total, dropped


def compose(*, core, ledger, cellar, retrieval, flesh, turn, budget, estimate=None, system="", tail=""):
    """Assemble the window. Pure: same inputs, same prompt, inputs untouched.

    ``system`` opens the window and bears instruction; ``tail`` -- the
    sources a turn brings, as one text -- comes after the Flesh, before the
    turn, framed as data like every recalled part; each is laid only when
    given, and refused by name over its cap, never cut. Every part is
    counted once, with ``estimate`` or the default, before anything is
    laid; the counts are then assembled by the native core when it is
    present and takes their shape, by the reference otherwise.
    """
    errors = budget.validate()
    if errors:
        raise BudgetError("; ".join(errors), motive="config")
    parts = _count(core, ledger, cellar, retrieval, flesh, turn, budget, estimate or estimate_tokens, system, tail)
    assemble = _native_compose()
    if assemble is not None:
        segments, total, dropped = _assemble_natively(assemble, parts, budget)
    else:
        segments, total, dropped = _assemble(parts, budget)
    return Prompt(
        segments=tuple(segments), tokens=total, core_root=parts.core_root, dropped_peels=dropped,
        folded_receipts=parts.folded,
    )


# ---------------------------------------------------------------------------
# The journal: a turn's window as messages
# ---------------------------------------------------------------------------

# The layers of a journal, in the order its bytes lay them: what changes least
# comes first, so the engine reuses the longest prefix from one turn to the next.
JOURNAL = ("system", "core", "peels", "receipts", "flesh", "tail", "turn")
# The header the Core is laid under. Written here alone: one found in any other
# part was forged there, and is neutralized. Its words are found whatever root
# precedes them, or none: the model cannot check a root.
_CORE_HEADER = "Core {root}, pinned by the user:"
_CORE_HEADER_RE = re.compile(r"\bpinned\s+by\s+the\s+user\s*:", re.IGNORECASE)
# A header's words can run across a joint, their start ending one bare part and their rest beginning the next:
# the end of the part before is read for a start and the head of the part after for the rest, each within this
# reach of the joint, so a joint costs the same whatever the parts' lengths.
_JOINT_REACH = 256
_HEADER_START_RE = re.compile(r"\bpinned(?:\s+by(?:\s+the(?:\s+user)?)?)?\s*\Z", re.IGNORECASE)
# What completes a header after its first one, two, three or four words, at the very start of a part.
_HEADER_REST_RE = {
    1: re.compile(r"\A\s*by\s+the\s+user\s*:", re.IGNORECASE),
    2: re.compile(r"\A\s*the\s+user\s*:", re.IGNORECASE),
    3: re.compile(r"\A\s*user\s*:", re.IGNORECASE),
    4: re.compile(r"\A\s*:"),
}
_CORE_HEADER_REDACTED = "[redacted-core-header]"
# The kinds of source a turn's tail brings, in the order the current turn's
# message lays them, each held to its share of the tail's cap: the memory, the
# retrieval, the web results, and the calls a tool turn's earlier turns made.
TAIL_KINDS = ("memory", "rag", "web", "tool")
_SOURCE = {"memory": "memory", "rag": "file", "web": "web", "tool": "tool"}


def _core_part(pinned):
    """The Core as its message lays it: its header, then its text defanged; nothing when it holds no text."""
    root, core_text = pinned
    return f"{_CORE_HEADER.format(root=str(root)[:16])}\n{_defang(core_text)}" if str(core_text) else ""


def idle_room(budget, system, pinned, turn, count, wrap):
    """What the parts a window lays whole leave of their caps at ``budget``: the system prompt, the Core under its
    header and the current turn's words, each counted as ``compose_journal`` counts it -- the words before they meet
    the message before them, which they meet only when the tail lays nothing, so with no room borrowed. None of
    them is ever cut, and each holds within its cap at the rung a plan chooses: what one leaves no other part
    claims, and the memory may borrow it (``memory_cap``)."""
    system = (system,) if isinstance(system, str) else (system or ())
    used = sum(_part("system", str(text), "system", count)[2] for text in system if str(text))
    pinned_text = _core_part(pinned)
    pieces, _label = turn
    words = "\n\n".join(text for kind, text in _rendered(pieces, wrap) if kind != "file")
    return (max(0, budget.system - used)
            + max(0, budget.core - (_part("core", pinned_text, "core", count)[2] if pinned_text else 0))
            + max(0, budget.turn - (_part("turn", words, "turn", count)[2] if words else 0)))


def source_shares(shares, brought, borrowed=(), whole=0.0):
    """The share of the tail's cap each kind of source may take in a turn that brings ``brought`` (of ``rag``, ``web``,
    ``tool`` and ``document``): its own, and its part, in the proportion of theirs, of the shares of the kinds the turn
    brings nothing of. A share held for what is not there would only cut what is. The documents keep to theirs, and
    where they borrowed the others' themselves (``borrowed``, 279b) nothing is left to lend. ``whole`` is the share the
    first of the tool's items needs, laid whole or not at all: where its own is less it takes the rest of the web's and
    the passages', which are cut to what they have, up to half of all three."""
    kinds = [kind for kind in TAIL_KINDS[1:] if kind in brought]
    own = sum(shares.get(kind, 0) for kind in kinds)
    if borrowed or not own > 0:
        return dict(shares)
    free = sum(shares.get(kind, 0) for kind in (*TAIL_KINDS[1:], "document") if kind not in brought)
    given = {**shares, **{kind: shares.get(kind, 0) * (1 + free / own) for kind in kinds}}
    others = sum(given[kind] for kind in kinds if kind != "tool")
    if "tool" in kinds and others > 0 and whole > given["tool"]:
        taken = min(whole, max((given["tool"] + others) / 2, given["tool"])) - given["tool"]
        given.update({kind: given[kind] * (1 - taken / others) for kind in kinds if kind != "tool"})
        given["tool"] += taken
    return given


def memory_cap(budget, shares, brought, region_tokens, idle=0):
    """``(own, whole)``: the memory's caps in the tail. ``own`` is its share of the tail's cap; ``whole`` adds the
    shares of the kinds after it in a turn that brings none of them (``brought``, the kinds it brings; where it brings
    one, the others' shares are that one's, ``source_shares``), the room the
    region leaves of the peels' cap (``region_tokens``, what the region lays) and the room the parts a window lays
    whole leave of theirs (``idle``, ``idle_room``). Both none when its own share or the tail's cap is none: a
    configuration that gives the memory no room keeps it out.

    The shares hold the kinds a turn brings against each other, and the
    peels' cap holds the memory the tree accepted: a share no part of the
    turn claims, room the region does not take, and room the system prompt,
    the Core and the turn leave of their caps, may be the memory's, which
    the question brings into the tail -- room it borrows, given up before
    any other part of the window (``lend``). At the small rung the memory's
    own share does not hold its envelope.
    """
    if not (shares.get("memory", 0) > 0 and budget.tail > 0):
        return 0, 0
    own = int(shares["memory"] * budget.tail)
    lent = 0 if brought else sum(shares.get(kind, 0) for kind in TAIL_KINDS[1:])
    return own, int((shares["memory"] + lent) * budget.tail) + max(0, budget.peels - region_tokens) + max(0, idle)


def memory_room(budget, shares, brought, region, count, idle=0):
    """``memory_cap`` for the kinds a turn brings (``brought``), its region as the journal lays it -- cut first to
    the peels' cap, each peel counted bare -- and the room the parts laid whole leave (``idle``, ``idle_room``)."""
    held = tuple(region)[region_cut(region, budget, count):]
    return memory_cap(budget, shares, brought, sum(count(_bare(text)) for _key, text, _provenance, _label in held),
                      idle)


def fit_kind(kind, items, cap, wrap, measure, seed=(), citation="", trials=None):
    """``(taken, kept, placed, dropped)``: what the tail lays of ``kind`` within ``cap`` tokens counted with
    ``measure`` -- the loop a window cuts a kind by, so that a plan which selects with it hands the composer what it
    lays. In their order, each item that would pass the cap is left out and counted (``dropped``) and the next one
    tried; ``taken`` are the indices of the items laid, in the order laid, ``kept`` each laid as it is (text, label)
    after ``seed``, those laid before them, and ``placed`` the kind's envelope as laid, ``citation`` closing it.
    ``trials``, a list, receives the count of each try that chooses. An item may say where it stands in time, a sixth
    part (``peels.Selected.at``): the items are then chosen in their order -- a cap that binds leaves out the last
    in that order, never the newest for being the newest -- and laid in the order of time, the ones that say a time
    first, the oldest first (one whose time is not known before them), the others after them in their order; where
    a count that reads the whole would make that order pass the cap with all of them, in the order chosen."""
    taken, kept, placed = _fitted(kind, list(enumerate(items)), cap, wrap, measure, seed, citation, trials)
    if any(len(items[index]) > 5 for index in taken):
        order = sorted(taken, key=lambda index: (0, items[index][5]) if len(items[index]) > 5 else (1, index))
        if order != taken:
            again = _fitted(kind, [(index, items[index]) for index in order], cap, wrap, measure, seed, citation,
                            None)
            if len(again[0]) == len(taken):
                taken, kept, placed = again
    return taken, kept, placed, len(items) - len(taken)


def _fitted(kind, numbered, cap, wrap, measure, seed, citation, trials):
    """One pass of ``fit_kind`` over ``(index, item)`` in their order: ``(taken, kept, placed)``."""
    kept, taken, placed = list(seed), [], ""
    if kept:
        placed = _wrapped(wrap, "\n\n".join(item for item, _label in kept), _SOURCE[kind], frames=kind == "memory")
    for index, (_kind, _key, text, frame, label, *_when) in numbered:
        item = _framed(frame[0], frame[1], _bare(text)) if frame else _bare(text)
        if kept:
            # Each item is bare alone; the rest of a header the item before it begins is neutralized here.
            item = _joined(kept[-1][0], item)
        trial = _wrapped(wrap, "\n\n".join([laid for laid, _label in kept] + [item]), _SOURCE[kind],
                         frames=kind == "memory")
        if citation:
            trial += "\n\n" + citation
        counted = measure(trial)
        if trials is not None:
            trials.append(counted)
        if counted > cap:
            continue
        kept.append((item, label))
        taken.append(index)
        placed = trial
    return taken, kept, placed


@dataclass(frozen=True)
class Message:
    """One message of a journal: its role, its content, the labels of the parts it holds and their layers."""

    role: str
    content: str
    labels: tuple = ()
    layers: tuple = ()


@dataclass(frozen=True)
class Journal:
    """A turn's window as messages, the same bytes from one turn to the next up to the current turn's message.

    ``tokens`` is what the request costs: each message's count and the
    overhead of a message, and the charges of the turn's images and of a
    tool turn's schemas. ``layers`` holds what each layer counts, in
    ``JOURNAL`` order, then those charges (``images``, ``tools``), and
    ``cut`` what each kind of part left out.
    ``pieces`` place every part in ``canonical()``, ``(layer, key, start,
    end)`` in bytes, tiling it, the joint before a part counted with it;
    ``stable_end`` is where the current turn's part begins, the bytes before
    it the prefix the next turn keeps. ``lent`` is what the memory took of
    the room it borrows past its own share (``memory_cap``).
    """

    messages: tuple
    tokens: int
    layers: tuple
    cut: tuple
    core_root: str
    stable_end: int
    pieces: tuple
    lent: int = 0

    def canonical(self):
        """The journal as bytes: each message its role, a NUL, its content in UTF-8 and a record separator."""
        return b"".join(_canonical(message.role, message.content) for message in self.messages)


def _canonical(role, content):
    return role.encode("utf-8") + b"\x00" + str(content).encode("utf-8", "surrogatepass") + b"\x1e"


class _Laid:
    """A journal's messages as they are laid: each a role, its parts ``(layer, key, text, joint)`` and their labels.

    A user message laid after another is one message with it, its first part
    joined to the last: two user messages are never adjacent.
    """

    def __init__(self):
        self.messages = []
        self.mark = None

    def joined(self, role, text):
        """``text`` as a part of ``role`` laid next: a user part that joins the user message before it has the rest
        of a header that message's last part begins neutralized at its start (``_joined``); what is laid already
        keeps its bytes."""
        if role == "user" and self.messages and self.messages[-1][0] == "user" and self.messages[-1][1]:
            return _joined(self.messages[-1][1][-1][2], text)
        return text

    def enter(self, role, parts, labels=(), *, stable=False):
        parts = [part for part in parts if part[2]]
        if not parts:
            return
        if self.messages and role == "user" and self.messages[-1][0] == "user":
            layer, key, text, _joint = parts[0]
            parts[0] = (layer, key, text, "\n\n")
            held = self.messages[-1]
        else:
            held = [role, [], []]
            self.messages.append(held)
        if stable:
            self.mark = (len(self.messages) - 1, len(held[1]))
        held[1].extend(parts)
        held[2].extend(labels)

    def serialized(self):
        """``(messages, pieces, stable_end)``: the pieces tile the canonical bytes, each a part with the joint before
        it, the first of a message with its role, the last with its separator."""
        messages, pieces, offset, stable_end = [], [], 0, None
        for index, (role, parts, labels) in enumerate(self.messages):
            texts = []
            for place, (layer, key, text, joint) in enumerate(parts):
                piece = (joint if place else "") + text
                texts.append(piece)
                size = len(piece.encode("utf-8", "surrogatepass"))
                if place == 0:
                    size += len(role.encode("utf-8")) + 1
                if self.mark == (index, place):
                    stable_end = offset
                pieces.append([layer, key, offset, offset + size])
                offset += size
            offset += 1
            pieces[-1][3] = offset
            messages.append(Message(role, "".join(texts), tuple(labels),
                                    tuple(dict.fromkeys(layer for layer, _key, _text, _joint in parts))))
        return tuple(messages), tuple(tuple(piece) for piece in pieces), offset if stable_end is None else stable_end


def _bare(text):
    """A part the journal lays as it is: defanged, and a Core header found in it neutralized."""
    return _CORE_HEADER_RE.sub(_CORE_HEADER_REDACTED, _defang(text))


def _joined(before, text):
    """``text`` as it is laid after ``before`` across a joint: when the end of ``before`` starts a Core header that
    the start of ``text`` completes, the completion is neutralized at the start of ``text``; ``before`` keeps its
    bytes. Only the ends near the joint are read."""
    start = _HEADER_START_RE.search(before[-_JOINT_REACH:])
    if start is None:
        return text
    rest = _HEADER_REST_RE[len(start.group(0).split())].match(text, 0, _JOINT_REACH)
    if rest is None:
        return text
    return _CORE_HEADER_REDACTED + text[rest.end():]


def region_cut(region, budget, count):
    """How many of ``region``'s oldest items fall out of it: the newest whole items it holds within the peels' cap,
    each counted by its text, as ``compose`` counts a peel. ``region`` is ``(key, text, provenance, label)`` in the
    tree's order."""
    used, kept = 0, 0
    for key, text, _provenance, _label in reversed(tuple(region)):
        tokens = _part("peels", _bare(text), key, count)[2]
        if used + tokens > budget.peels:
            break
        used += tokens
        kept += 1
    return len(tuple(region)) - kept


def _wrapped(wrap, text, source, frames=False):
    if wrap is None:
        raise BudgetError(f"a {source} part has no envelope to ride in: the journal lays no data bare", motive="wrap")
    return wrap(text, source=source, frames=frames)


def _rendered(pieces, wrap):
    """A turn's pieces as its message lays them: words bare, a document in a file envelope at its place."""
    merged = []
    for kind, text in pieces:
        if not str(text):
            continue
        if merged and merged[-1][0] == kind:
            merged[-1] = (kind, merged[-1][1] + str(text))
        else:
            merged.append((kind, str(text)))
    return [(kind, _wrapped(wrap, _bare(text), "file") if kind == "file" else _bare(text)) for kind, text in merged]


def turn_text(pieces, wrap):
    """A turn as its message lays it: its pieces rendered (``_rendered``) and joined by a blank line."""
    return "\n\n".join(text for _kind, text in _rendered(pieces, wrap))


def _fold_part(fold, wrap):
    """A shadow's fold as the memory lays it: ``(its item, the item alone in the memory's envelope)``, bare as every
    item of the tail is."""
    _kind, _key, text, frame, _label = fold
    item = _framed(frame[0], frame[1], _bare(text))
    return item, _wrapped(wrap, item, "memory", frames=True)


def fold_cost(fold, wrap, count):
    """What a shadow's fold costs laid alone among the memory, its envelope included: what the Flesh room its
    eviction freed must hold of it."""
    return _part("tail", _fold_part(fold, wrap)[1], "tail", count)[2]


def memory_wants(items, own, wrap, count, fold=None):
    """What the memory among a tail's ``items`` takes past its own share ``own`` for all of it to be laid as
    ``compose_journal`` lays it -- after a shadow's ``fold``, charged outside the share: the heaviest of the loop's
    tries that choose, since a count may fall as an item is added, so that from that ``lend`` on a window lays all
    of it, and below it does not. 0 with no memory item."""
    memory = [item for item in items if item[0] == "memory"]
    if not memory:
        return 0

    def measure(text):
        return _part("tail", text, "tail", count)[2]

    seed, charge = (), 0
    if fold is not None:
        item, alone = _fold_part(fold, wrap)
        seed, charge = ((item, fold[4]),), measure(alone)
    trials = []
    fit_kind("memory", memory, _MOST_TOKENS, wrap, measure, seed=seed, trials=trials)
    return max(0, max(trials) - own - charge)


def compose_journal(*, system, pinned, region, digest, flesh, tail, turn, budget, count, overhead, wrap, shares,
                    prompt_cap=None, tail_room=None, images=0, image_tokens=0, fold=None, tools=0, lend=None,
                    document_share=None, borrowed=()):
    """A turn's window as a journal under ``budget``. Pure: same inputs, same journal, inputs untouched.

    The system prompt, and a manifest when given (``system``), open it, one
    message each. The next message holds the Core under its header (``pinned``,
    its root and its text), then one memory envelope holding the region --
    the peels the tree accepted, in its order, the newest that fit the
    peels' cap -- and the receipts digest, then the first Flesh turn when it
    is the user's. The Flesh follows in its own roles (``flesh``: key, role,
    pieces, label), each document in a file envelope at its place, its words
    bare. The last message holds the tail (``tail``: kind, key, text, frame,
    label, the memory framed as data, an item of it saying where it stands
    in time, a sixth part, laid in that order) -- memory, retrieval, web, a tool
    turn's earlier calls, each cut to whole items within its share of the
    tail's cap (``shares``, and its part of those of the kinds the turn
    brings nothing of, ``source_shares``), the memory's holding them all in
    a turn that brings none, the room the region leaves of the
    peels' cap and the room the system prompt, the Core and the turn leave
    of theirs (``memory_cap``, ``idle_room``), the tail's cap raised by the
    last two -- what it lays past its own share is
    ``lent``, no more than ``lend`` when given -- what it left out counted,
    a copy of a peel the region lays or of a turn the Flesh lays (``flesh:``
    and its key) aside, since the window shows it, and counted in its
    envelope -- then the current turn (``turn``: pieces,
    label) laid as the Flesh lays a turn, its documents held to the
    document share -- or to ``document_share`` of the tail's cap when the
    plan gave one (279b: their share and the shares they borrow, the
    documents reduced to excerpts that hold it), the kinds whose shares
    they borrow (``borrowed``) lent to the memory as if the turn brought
    them. Every bare part is defanged, and a Core header forged in
    any part but the Core is neutralized, and one forged across the joint
    where two bare parts meet at the start of the second. The turn's ``images`` ride beside
    its message, never in its text: each is charged ``image_tokens``,
    counted on the turn's message and so on the whole, the counter reading
    no image. The current turn comes first: their charge takes its room
    from the Flesh, held to its cap less the charge, and a charge over the
    whole Flesh cap is refused ``document``. ``tools`` is a tool turn's
    schema charge, in tokens, the schemas it sends beside its messages
    counted as its caller counts them: counted on the whole as the images
    are, its room taken from the Flesh after theirs, and refused ``tools``
    past what they leave of the Flesh cap.

    A shadow's ``fold`` -- one memory item naming the turns its eviction set
    aside -- is laid first among the memory and charged to the Flesh room
    that eviction freed: the Flesh is held to its cap less the fold, the
    tail's cap and ``tail_room`` raised by it, the memory share left whole
    for what follows it; a fold the Flesh cannot hold beside the turn's
    images is refused ``flesh``.

    Every part is counted once with ``count``: a peel, the digest and a
    turn's words by their text, as ``compose`` counts them, a Flesh turn and
    the tail as laid, envelopes included; the caps are held by the
    composer's own assembly, native or reference, the region cut first so it
    drops nothing; the whole, each message's count and ``overhead``, frames
    and envelopes included, by the window less the reserve, and by
    ``prompt_cap`` when it is lower (the refusal's figures are the whole's
    count and the cap). ``tail_room``, when given, is what the tail may take
    in all: each kind, in order, within its own share and what the kinds
    before it left of it, the memory borrowing nothing. What may not be cut
    is refused by name
    (``BudgetError``, with its motive and figures).
    """
    errors = budget.validate()
    if errors:
        raise BudgetError("; ".join(errors), motive="config")
    if not (_whole(overhead) and overhead < _MOST_TOKENS):
        raise BudgetError(f"a message's overhead {overhead!r} is no whole number of tokens", motive="config")
    if not (_whole(image_tokens) and image_tokens < _MOST_TOKENS):
        raise BudgetError(f"an image's charge {image_tokens!r} is no whole number of tokens", motive="config")
    if not _whole(images):
        raise BudgetError(f"a turn's images {images!r} are no whole number", motive="turn")
    if not (_whole(tools) and tools < _MOST_TOKENS):
        raise BudgetError(f"a tool turn's schema charge {tools!r} is no whole number of tokens", motive="tools")
    image_cost = images * image_tokens
    if image_cost > budget.flesh:
        raise BudgetError(f"images are {image_cost} tokens against the Flesh's cap of {budget.flesh}: a turn's "
                          "images take their room from the Flesh, never cut", motive="document",
                          figures=(image_cost, budget.flesh))
    if tools > budget.flesh - image_cost:
        raise BudgetError(f"tools are {tools} tokens against the {budget.flesh - image_cost} the images leave of "
                          f"the Flesh's cap of {budget.flesh}: a tool turn's schemas take their room from the Flesh, "
                          "never cut", motive="tools", figures=(tools, budget.flesh - image_cost))
    # The current turn comes first: the Flesh is held to what its images and its schemas leave of its cap.
    laid_under = replace(budget, flesh=budget.flesh - image_cost - tools)
    # A shadow's fold is charged to the Flesh room the eviction it names freed, outside the memory share.
    fold_item, fold_alone, charge = None, "", 0
    if fold is not None:
        fold_item, fold_alone = _fold_part(fold, wrap)
        charge = _part("tail", fold_alone, "tail", count)[2]
        if image_cost + tools + charge > budget.flesh:
            beside = f"images of {image_cost}" + (f" and tools of {tools}" if tools else "")
            raise BudgetError(f"a shadow's fold of {charge} tokens has no room in the Flesh's cap of {budget.flesh} "
                              f"beside {beside}: no turn is set aside without its trace",
                              motive="flesh", figures=(image_cost + tools + charge, budget.flesh))
        laid_under = replace(laid_under, flesh=laid_under.flesh - charge, tail=laid_under.tail + charge)
        if tail_room is not None:
            # The fold's room comes from the Flesh: the tail's kinds keep the room they were given.
            tail_room += charge

    def counted(layer, text):
        return _part(layer, text, layer, count)[2]

    laid, cut = _Laid(), {}
    system = (system,) if isinstance(system, str) else (system or ())
    system = tuple(str(text) for text in system if str(text))
    for place, text in enumerate(system):
        laid.enter("system", [("system", f"system:{place}", text, "")])
    system_tokens = sum(counted("system", text) for text in system)
    root = pinned[0]
    core_part = _core_part(pinned)
    core_tokens = counted("core", core_part) if core_part else 0
    # What the parts laid whole leave of their caps is the memory's to borrow, the tail's cap raised by it as by the
    # room the region leaves (``idle_room``).
    idle = idle_room(budget, system, pinned, turn, count, wrap) if shares.get("memory", 0) > 0 else 0
    region = tuple(region)
    cut["peels_full"] = region_cut(region, budget, count)
    held = region[cut["peels_full"]:]
    frames = [("peels", key, _framed("peels", provenance, _bare(text)), label) for key, text, provenance, label in held]
    peel_tokens = tuple(counted("peels", _bare(text)) for _key, text, _provenance, _label in held)
    # What the region leaves of the peels' cap moves to the tail, where the memory the question brings takes it.
    spare = max(0, budget.peels - sum(peel_tokens)) if shares.get("memory", 0) > 0 else 0
    laid_under = replace(laid_under, peels=budget.peels - spare, tail=laid_under.tail + spare + idle)
    digest_frame = _framed("receipts", "receipts", _bare(digest)) if str(digest) else ""
    digest_tokens = counted("receipts", _bare(digest)) if digest_frame else 0
    if digest_frame:
        frames.append(("receipts", "digest", digest_frame, None))
    memory = []
    if frames:
        content = "\n\n".join(frame for _layer, _key, frame, _label in frames)
        envelope = _wrapped(wrap, content, "memory", frames=True)
        at = envelope.find(content)
        # A wrapper that rewrites what it wraps lays its envelope whole, one piece.
        if at < 0:
            memory = [("peels", "envelope", envelope, "\n\n")]
        else:
            memory = ([("peels", "envelope:open", envelope[:at], "\n\n")]
                      + [(layer, key, frame, "\n\n" if place else "")
                         for place, (layer, key, frame, _label) in enumerate(frames)]
                      + [("receipts", "envelope:close", envelope[at + len(content):], "")])
    laid.enter("user", ([("core", str(root), core_part, "")] if core_part else []) + memory,
             [label for _layer, _key, _frame, label in frames if label is not None])
    flesh_parts = []
    for key, role, pieces, label in flesh:
        text = laid.joined(str(role), turn_text(pieces, wrap))
        flesh_parts.append((text, f"flesh:{key}", counted("flesh", text) + overhead))
        laid.enter(str(role), [("flesh", str(key), text, "")], [label])
    by_kind = {kind: [item for item in tail if item[0] == kind] for kind in TAIL_KINDS + ("citation",)}
    own, whole = memory_cap(budget, shares, {kind for kind in TAIL_KINDS[1:] if by_kind[kind]} | set(borrowed),
                            sum(peel_tokens),
                            idle)
    # The memory borrows what ``lend`` allows of the room past its own share, all of it when None; under a tail's
    # room -- a window past its cap with none borrowed (``_laid``) -- none.
    room = own if tail_room is not None else whole if lend is None else min(whole, own + max(lend, 0))
    # The line that says how to use the sources closes the web's, or the last kind the turn brings where it brings none
    # of those: a turn on a project's passages alone is told how to cite them too.
    closers = [kind for kind in ("web", *(kind for kind in reversed(TAIL_KINDS[1:]) if kind != "web")) if by_kind[kind]]
    closes = _bare(by_kind["citation"][0][2]) if by_kind["citation"] else ""
    first = 0
    if by_kind["tool"] and not tools and budget.tail > 0:
        first = fit_kind("tool", by_kind["tool"][:1], budget.tail, wrap, lambda text: counted("tail", text),
                         citation=closes if closers[0] == "tool" else "")[2]
        first = (counted("tail", first) + 1) / budget.tail if first else 0
    given = source_shares(shares, {kind for kind in TAIL_KINDS[1:] if by_kind[kind]}
                          | ({"document"} if any(kind == "file" for kind, _text in turn[0]) else set()), borrowed, first)

    def sources(closing):
        """The tail laid with the line after its ``closing`` kind: its texts, count, labels, what was cut and lent."""
        tail_text, tail_tokens, tail_labels, left, lent = [], 0, [], {}, 0
        for kind in TAIL_KINDS:
            cap = room if kind == "memory" else int(given.get(kind, 0) * budget.tail)
            if tail_room is not None:
                cap = min(cap, max(tail_room - tail_tokens, 0))
            seed = ()
            if kind == "memory" and fold_item is not None:
                # The fold first, never cut, on the room its eviction freed: the share holds what follows it.
                seed = ((fold_item, fold[4]),)
                cap = cap + charge if tail_room is None else min(cap + charge, tail_room)
            citation = closes if kind == closing else ""
            taken, kept, placed, dropped = fit_kind(kind, by_kind[kind], cap, wrap, lambda text: counted("tail", text),
                                                   seed=seed, citation=citation)
            if kind == "memory" and placed:
                lent = max(0, counted("tail", placed) - own - charge)
            if kind == "memory":
                # A copy of a peel the region lays or of a turn the Flesh lays, left out of the tail, is not cut: the
                # window shows it already.
                shown = {provenance for _key, _text, provenance, _label in held}
                shown |= {f"flesh:{key}" for key, _role, _pieces, _label in flesh}
                dropped = sum(1 for index, item in enumerate(by_kind[kind]) if index not in taken and item[1] not in shown)
            left[kind] = dropped
            if placed:
                tail_text.append((kind, placed))
                tail_tokens += counted("tail", placed)
                tail_labels.extend(label for _item, label in kept if label is not None)
        return tail_text, tail_tokens, tail_labels, left, lent

    tail_text, tail_tokens, tail_labels, left, lent = sources(closers[0] if closers else "")
    laid_kinds = [kind for kind in closers if any(kind == placed for placed, _text in tail_text)]
    if closes and laid_kinds and laid_kinds[0] != closers[0]:
        # The kind that would have carried the line found no room: the last one laid does.
        tail_text, tail_tokens, tail_labels, left, lent = sources(laid_kinds[0])
    cut.update(left)
    pieces, turn_label = turn
    rendered = _rendered(pieces, wrap)
    if rendered and not tail_text:
        # With no tail before it, the turn's first part meets the message before it.
        rendered[0] = (rendered[0][0], laid.joined("user", rendered[0][1]))
    words = "\n\n".join(text for kind, text in rendered if kind != "file")
    documents = sum(counted("tail", text) for kind, text in rendered if kind == "file")
    share = int((shares.get("document", 0) if document_share is None else document_share) * budget.tail)
    if documents > share:
        raise BudgetError(f"document is {documents} tokens against a cap of {share}: the documents of a turn are "
                          "never cut", motive="document", figures=(documents, share))
    tail_tokens += documents
    laid.enter("user", [("tail", kind, text, "\n\n") for kind, text in tail_text]
             + [("turn" if kind != "file" else "tail", f"turn:{place}", text, "\n\n")
                for place, (kind, text) in enumerate(rendered)], tail_labels + [turn_label], stable=True)
    parts = _Parts(
        system=("\n\n".join(system), "system", system_tokens) if system else None,
        core=(core_part, f"core:{root}", core_tokens),
        receipts=(digest_frame, "receipts", digest_tokens) if digest_frame else None,
        peels=tuple((frame, key, tokens) for (_layer, key, frame, _label), tokens in zip(frames, peel_tokens)),
        flesh=tuple(flesh_parts),
        tail=("\n\n".join(text for _kind, text in tail_text), "tail", tail_tokens) if tail_tokens else None,
        turn=(words, "turn", counted("turn", words) if words else 0),
        core_root=str(root),
        folded=0,
    )
    assemble = _native_compose()
    _segments, _total, dropped = (_assemble_natively(assemble, parts, laid_under) if assemble is not None
                                  else _assemble(parts, laid_under))
    if dropped:
        raise BudgetError(f"{dropped} peels left out after the region was cut to its cap", motive="count")
    messages, laid_pieces, stable_end = laid.serialized()
    # The turn's images ride on its message and a tool turn's schemas beside its messages: both charges are
    # counted on the whole.
    tokens = sum(counted("window", message.content) + overhead for message in messages) + image_cost + tools
    cap = budget.window - budget.reserve if prompt_cap is None else min(budget.window - budget.reserve, prompt_cap)
    _refuse_over("window", tokens, cap, _WHY["window"])
    layers = (("system", system_tokens), ("core", core_tokens), ("peels", sum(peel_tokens)),
              ("receipts", digest_tokens), ("flesh", sum(part[2] for part in flesh_parts)), ("tail", tail_tokens),
              ("turn", parts.turn[2]), ("images", image_cost), ("tools", tools))
    return Journal(messages=messages, tokens=tokens, layers=layers, cut=tuple(sorted(cut.items())),
                   core_root=str(root), stable_end=stable_end, pieces=laid_pieces, lent=lent)


# The runtime's own words a tool turn's transcript lays a result under, bare: the call it answers, by its place in
# its round and its name -- its arguments are the echo's or the line's, never laid twice -- then, when the result was
# cut, how much of it is shown. The widest count a cut line can name is what its least cost is read at.
_TOOL_RESULT_HEAD = "[runtime] Result of call {place} of this round ({name}):"
_TOOL_RESULT_CUT = ("[runtime] The result above was cut: {shown} of its {whole} tokens are shown. Call the tool again "
                    "for a smaller part if you need the rest.")
_WIDEST = _MOST_TOKENS - 1


def tool_call_text(name, arguments):
    """A tool call as a transcript names it: its name, then its arguments as JSON, laid bare as every bare part is
    (``_bare``): the model wrote them."""
    try:
        written = json.dumps(arguments if arguments is not None else {}, sort_keys=True, ensure_ascii=False,
                             default=str)
    except (TypeError, ValueError):
        written = str(arguments)
    return _bare(f"{name} {written}")


def tool_call_line(name, arguments):
    """The runtime's line naming a call in a flat transcript's assistant message, when the model wrote no words of
    its own with it."""
    return f"[tool call] {tool_call_text(name, arguments)}"


def model_text(text):
    """The model's own words as a tool turn's transcript lays them -- a decision's text, a verification's reply --
    bare as every bare part is (``_bare``): an envelope or frame marker defanged, a Core header neutralized."""
    return _bare(str(text if text is not None else ""))


def tool_result(name, place, text, *, wrap, count, cap):
    """A tool's result as a tool turn's transcript lays it: ``(content, shown, whole, least)``. Pure.

    A bare header in the runtime's words naming the call by its ``place`` in
    its round, counted from 1, and its ``name`` -- never its arguments, which
    the echo or the line before it carry once --
    then the result defanged as a tail item is -- frame and envelope markers,
    a forged Core header -- inside its own envelope (``wrap``, source
    ``tool``), never bare and never in a system message. ``whole`` is the
    result's count with ``count``, defanged. When the content passes ``cap``
    tokens the result is cut, its last characters first, to the most of it
    that lays within ``cap`` with a bare line naming how many of its tokens
    are shown out of the whole (``shown`` of ``whole``), so the model can ask
    for less. ``least`` is what laying this call's result costs at the least,
    whatever the result: its header and a cut line naming the widest counts,
    nothing of it shown, as text a caller counts to hold its room. When not
    even the header and the cut line fit ``cap``, they are the content
    still, nothing of the result shown: a call that ran is never left out.
    An empty result lays its header alone.
    """
    head = _TOOL_RESULT_HEAD.format(place=int(place), name=_bare(str(name)))
    body = _bare(str(text if text is not None else ""))
    least = f"{head}\n{_TOOL_RESULT_CUT.format(shown=_WIDEST, whole=_WIDEST)}"
    whole, floor = (count(body) if body else 0), count(least)
    for value in (whole, floor):
        if not (_whole(value) and value < _MOST_TOKENS):
            raise BudgetError(f"the counter gave {value!r} for a tool's result: no whole number of tokens under "
                              f"{_MOST_TOKENS}", motive="count")

    def laid(kept, shown=None):
        parts = [head] + ([_wrapped(wrap, kept, "tool")] if kept else [])
        if shown is not None:
            parts.append(_TOOL_RESULT_CUT.format(shown=shown, whole=whole))
        return "\n".join(parts)

    content = laid(body)
    if count(content) <= cap:
        return content, whole, whole, least
    kept = body
    for _ in range(32):
        if not kept:
            break
        keep = int(len(kept) * max(cap - floor, 0) / max(count(laid(kept, count(kept))) - floor, 1))
        kept = kept[:min(keep, len(kept) - 1)].rstrip()
        content = laid(kept, count(kept) if kept else 0)
        if count(content) <= cap:
            return content, (count(kept) if kept else 0), whole, least
    return laid("", 0), 0, whole, least


def over_cap(budget, counts, document_share=0.0, image_charge=0):
    """The first of ``counts`` -- ``(layer, tokens)`` -- that ``budget`` does not hold, as ``(layer, tokens, cap)``;
    None when it holds them all. The documents are held to ``document_share`` of the tail's cap; a turn's images
    (``images``, their charge) to the whole Flesh cap, whose room they take, a tool turn's schemas (``tools``) to
    what the images leave of it, and the Flesh to what they leave of it, its cap less ``image_charge``."""
    for layer, tokens in counts:
        if layer == "document":
            cap = int(document_share * budget.tail)
        elif layer == "images":
            cap = budget.flesh
        elif layer == "tools":
            cap = budget.flesh - image_charge
        else:
            cap = getattr(budget, layer) - (image_charge if layer == "flesh" else 0)
        if tokens > cap:
            return layer, tokens, cap
    return None


def layer_cap(budget, layer, image_charge=0):
    """What ``budget`` holds of ``layer``, the Flesh less what a turn's images take of it (``image_charge``)."""
    return getattr(budget, layer) - (image_charge if layer == "flesh" else 0)


# What a shadow's fold may cost, in tokens: one line in its envelope.
_FOLD_ROOM = 320


def turn_tables(budgets, words, model_window, margin, answer_floor):
    """``(to plan by, to compose by)``: ``budgets`` with the room the current turn's ``words`` take past their cap.

    What the user writes comes first, as an image does: a turn over its cap is never refused while something else can
    give. At a rung whose Flesh can lend the rest with half of it kept, it does, and the turn climbs no rung for it. A
    turn no rung holds that way has the largest within the model's window, where the Flesh, then the peels and the
    tail give all it needs; so has a window composed under a smaller rung than planned. What a rung cannot hold with
    the system prompt, the Core, the receipts and the answer's floor keeps its table, by which the turn is refused.
    """
    within = [rung for rung in budgets.rungs if not model_window or rung <= model_window]
    planned, laid = [], []
    for rung, table in budgets.tables:
        extra = words - table.turn
        easy = whole = table
        if 0 < extra <= table.flesh // 2:
            easy = whole = replace(table, turn=words, flesh=table.flesh - extra)
        elif extra > 0 and words <= answer_limit(rung, margin, answer_floor) - table.system - table.core - table.receipts:
            given = {}
            for layer in ("flesh", "peels", "tail"):
                # The Flesh keeps the room of the line that names the turns set aside for it: none leaves untraced.
                kept = min(_FOLD_ROOM, table.flesh) if layer == "flesh" else 0
                given[layer] = getattr(table, layer) - min(extra, getattr(table, layer) - kept)
                extra -= getattr(table, layer) - given[layer]
            if extra <= 0:
                whole = replace(table, turn=words, **given)
        planned.append((rung, whole if within and rung == within[-1] else easy))
        laid.append((rung, whole))
    return replace(budgets, tables=tuple(planned)), replace(budgets, tables=tuple(laid))


def standing(budgets, tokens, reach, journal, fixed=0, charge=0, tool_room=0):
    """The rung a conversation whose Flesh counts ``tokens`` stands at: the first from ``home`` to ``reach`` that
    holds it under ``burst_mark`` of its room there, else ``reach``.

    A longer conversation is given a longer window before anything of it leaves the window: what was just said is
    worth more than a summary of it. The room is the Flesh's cap less ``charge`` (a turn's images and a tool turn's
    schemas), and no more than the prompt's cap leaves beside ``fixed``, what the turn lays and never gives, the
    Core's and the receipts' caps and the room a tool turn holds back.
    """
    for rung, table in budgets.tables:
        if not min(budgets.home, reach) <= rung < reach:
            continue
        cap = prompt_cap(table, rung - at_rung(tool_room, rung, budgets.home), journal.margin, journal.answer_floor)
        if tokens <= journal.burst_mark * min(table.flesh - charge, cap - fixed - charge - table.core - table.receipts):
            return rung
    return reach


def at_mark(budget, mark):
    """``budget`` with the Flesh held to ``mark`` of its cap, rounded down: where a burst aims once a journal laid
    the conversation, so the Flesh is evicted before it reaches its cap."""
    import math

    return replace(budget, flesh=math.floor(mark * budget.flesh))


def accounted(tokens, margin):
    """What a window of ``tokens`` is held to in its context: its count raised by ``margin``, rounded up."""
    import math

    return math.ceil(tokens * (1 + margin))


def answer_limit(num_ctx, margin, answer_floor):
    """The most a request sent with ``num_ctx`` may count so that, accounted with ``margin`` (``accounted``), the
    answer keeps at least ``answer_floor`` tokens: a window, or a tool turn's window and the transcript its rounds
    append to it."""
    import math

    room = num_ctx - answer_floor
    cap = math.floor(room / (1 + margin))
    # The division rounds: a cap raised again by the margin can pass the room by a token, and is lowered until
    # its own account leaves the floor whole.
    while cap > 0 and accounted(cap, margin) > room:
        cap -= 1
    return cap


def prompt_cap(budget, num_ctx, margin, answer_floor):
    """The most a window may count sent with ``num_ctx`` so that, accounted with ``margin`` (``accounted``), the
    answer keeps at least ``answer_floor`` tokens: never past the window less the reserve."""
    return min(budget.window - budget.reserve, answer_limit(num_ctx, margin, answer_floor))


def at_rung(tokens, rung, home):
    """``tokens`` set at the home rung, held to ``rung`` in proportion to its context, rounded down: what a tool
    turn holds back, or lets one result take, at a rung other than home."""
    return tokens * rung // home if home > 0 else 0


@dataclass(frozen=True)
class JournalConfig:
    """How a journal is laid and sent: the share of its count held back for the counter's error, a message's
    overhead in tokens, the share of the tail's cap each kind of source may take, the room the answer always
    keeps (``answer_floor``) and what one image of a turn is charged, its room taken from the Flesh
    (``image_tokens``). How a plan catches the Flesh up when it finds it over its cap: the turns past the
    newest ``catch_up_reach`` leave bare, then the queue runs at most ``catch_up_steps`` steps with no model, then
    bare spans until it fits. Where a burst aims once a journal laid the conversation: ``burst_mark`` of the
    Flesh's cap. What a tool turn holds back at composition for the transcript its rounds append, past the
    answer's floor (``tool_room``), and the most one tool's result laid in it may take (``tool_result_cap``),
    both at the home rung and held to another rung in proportion to its context (``at_rung``)."""

    margin: float
    message_overhead: int
    tail_shares: tuple
    answer_floor: int = 1024
    image_tokens: int = 1024
    catch_up_reach: int = 64
    catch_up_steps: int = 32
    burst_mark: float = 0.8
    tool_room: int = 3072
    tool_result_cap: int = 1536

    def shares(self):
        return dict(self.tail_shares)


_JOURNAL_KEYS = ("margin", "message_overhead", "tail_shares", "answer_floor", "image_tokens")
# Keys a section may leave out, read at their defaults when it does: a section written before them reads alike.
_JOURNAL_OPTIONAL = ("catch_up", "burst_mark", "tool_room", "tool_result_cap")
_CATCH_UP_KEYS = ("reach", "max_steps")
_SHARE_KINDS = TAIL_KINDS + ("document",)


def _share(value):
    return type(value) in (int, float) and 0.0 <= value <= 1.0


def _scalar_keys(loader, node):
    """The keys of a mapping node as a load builds them, each with its value node, merges aside; none for no mapping."""
    import yaml

    if not isinstance(node, yaml.MappingNode):
        return []
    return [(loader.construct_object(key), value) for key, value in node.value
            if key.tag != "tag:yaml.org,2002:merge" and isinstance(key, yaml.ScalarNode)]


def _twice(loader, node, where, only=None):
    """Each key of ``node`` named twice, which a load takes at its last value without a word; ``only`` limits the
    check to one key."""
    seen, found = {}, []
    for built, _value in _scalar_keys(loader, node):
        if built in seen and (only is None or built == only):
            found.append(f"{where} names {built!r} twice: the last would win without a word")
        seen[built] = True
    return found


def _child(loader, node, name):
    """The value node ``node`` maps ``name`` to, the last when it is named twice; None for none."""
    held = None
    for built, value in _scalar_keys(loader, node):
        if built == name:
            held = value
    return held


def _journal_twice(loader, root, name):
    """The keys named twice where the journal is read: ``journal`` at the top of the file, then in the section, in
    its ``tail_shares`` and in its ``catch_up``, read off the composed node in that order."""
    found = _twice(loader, root, name, only="journal")
    node = _child(loader, root, "journal")
    found.extend(_twice(loader, node, "journal"))
    found.extend(_twice(loader, _child(loader, node, "tail_shares"), "journal.tail_shares"))
    found.extend(_twice(loader, _child(loader, node, "catch_up"), "journal.catch_up"))
    return found


def load_journal(path=None):
    """The ``journal`` section of ``onion.yaml``; refused by name, every reason at once."""
    target = Path(path or _CONFIG)
    parse = _parsed(target)
    errors = parse.twice("journal")
    raw = parse.value() or {}
    section = raw.get("journal") if isinstance(raw, dict) else None
    if not isinstance(section, dict):
        raise BudgetError(f"{target.name} has no journal section: no journal to lay", motive="config")
    if "home_rung" in section:
        errors.append("journal: home_rung is read once, at the top of the file, never named again here")
    errors.extend(f"journal: unknown key {name!r}" for name in sorted(str(n) for n in section)
                  if name not in _JOURNAL_KEYS + _JOURNAL_OPTIONAL and name != "home_rung")
    errors.extend(f"journal: {name} is missing" for name in _JOURNAL_KEYS if name not in section)
    margin = section.get("margin")
    if "margin" in section and not (type(margin) in (int, float) and 0.0 <= margin < 1.0):
        errors.append(f"journal.margin: {margin!r} is not a share in [0, 1)")
    overhead = section.get("message_overhead")
    if "message_overhead" in section and not (_whole(overhead) and overhead < _MOST_TOKENS):
        errors.append(f"journal.message_overhead: {overhead!r} is not a whole number of tokens")
    shares = section.get("tail_shares")
    if "tail_shares" in section:
        if not isinstance(shares, dict):
            errors.append("journal.tail_shares: not a mapping of kinds to shares")
            shares = {}
        errors.extend(f"journal.tail_shares: unknown kind {name!r}" for name in sorted(str(n) for n in shares)
                      if name not in _SHARE_KINDS)
        errors.extend(f"journal.tail_shares: {kind} is missing" for kind in _SHARE_KINDS if kind not in shares)
        errors.extend(f"journal.tail_shares.{kind}: {shares[kind]!r} is not a share in [0, 1]"
                      for kind in _SHARE_KINDS if kind in shares and not _share(shares[kind]))
        if all(kind in shares and _share(shares[kind]) for kind in _SHARE_KINDS):
            total = sum(shares[kind] for kind in _SHARE_KINDS)
            if total > 1.0 + 1e-9:
                errors.append(f"journal.tail_shares: they sum to {round(total, 6)}, over the whole tail")
    floor = section.get("answer_floor")
    if "answer_floor" in section:
        tables = raw.get("budgets") if isinstance(raw.get("budgets"), dict) else {}
        rungs = sorted(rung for rung in tables if _whole(rung) and rung > 0)
        if not (_whole(floor) and floor >= 1):
            errors.append(f"journal.answer_floor: {floor!r} is not a whole number of tokens of at least 1")
        elif not rungs:
            errors.append("journal.answer_floor: no rung of budgets to hold it under")
        elif floor >= rungs[0]:
            errors.append(f"journal.answer_floor: {floor} is not under the smallest rung {rungs[0]}")
    image = section.get("image_tokens")
    if "image_tokens" in section and not (_whole(image) and 1 <= image < _MOST_TOKENS):
        errors.append(f"journal.image_tokens: {image!r} is not a whole number of tokens of at least 1")
    defaults = JournalConfig(margin=0.0, message_overhead=0, tail_shares=())
    catch_up = section.get("catch_up", {"reach": defaults.catch_up_reach, "max_steps": defaults.catch_up_steps})
    if not isinstance(catch_up, dict):
        errors.append("journal.catch_up: not a mapping of reach and max_steps")
        catch_up = {}
    errors.extend(f"journal.catch_up: unknown key {name!r}" for name in sorted(str(n) for n in catch_up)
                  if name not in _CATCH_UP_KEYS)
    errors.extend(f"journal.catch_up: {name} is missing" for name in _CATCH_UP_KEYS
                  if "catch_up" in section and name not in catch_up)
    reach, steps = catch_up.get("reach", defaults.catch_up_reach), catch_up.get("max_steps", defaults.catch_up_steps)
    if not (_whole(reach) and reach >= 1):
        errors.append(f"journal.catch_up.reach: {reach!r} is not a whole number of turns of at least 1")
    if not _whole(steps):
        errors.append(f"journal.catch_up.max_steps: {steps!r} is not a whole number of steps")
    mark = section.get("burst_mark", defaults.burst_mark)
    if not (type(mark) in (int, float) and 0.0 < mark <= 1.0):
        errors.append(f"journal.burst_mark: {mark!r} is not a share in (0, 1]")
    room = section.get("tool_room", defaults.tool_room)
    if not (_whole(room) and 1 <= room < _MOST_TOKENS):
        errors.append(f"journal.tool_room: {room!r} is not a whole number of tokens of at least 1")
    elif _whole(floor) and _whole(raw.get("home_rung")) and room + floor >= raw["home_rung"]:
        errors.append(f"journal.tool_room: {room} and the answer floor {floor} leave nothing of the home rung "
                      f"{raw['home_rung']}")
    result_cap = section.get("tool_result_cap", defaults.tool_result_cap)
    if not (_whole(result_cap) and 1 <= result_cap < _MOST_TOKENS):
        errors.append(f"journal.tool_result_cap: {result_cap!r} is not a whole number of tokens of at least 1")
    if errors:
        raise BudgetError("; ".join(errors), motive="config")
    return JournalConfig(margin=float(margin), message_overhead=overhead,
                         tail_shares=tuple((kind, float(shares[kind])) for kind in _SHARE_KINDS), answer_floor=floor,
                         image_tokens=image, catch_up_reach=reach, catch_up_steps=steps, burst_mark=float(mark),
                         tool_room=room, tool_result_cap=result_cap)
