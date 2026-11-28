#!/usr/bin/env python3
"""Peels: the summary tree of the onion memory, and the gate that grows it.

A peel is a summary that has answered for the span it replaces. It carries
the Cellar keys of its source spans, a digest of their content, and the
probe score it earned when it was made. Two rules keep the tree honest.
Recompress from source: a parent peel is summarised from the union of its
children's Cellar spans, never from the children's text, so a photocopy of
a photocopy cannot be produced here and is refused when handed in -- a
source that resolves to no span, a parent whose sources are not its
children's, a digest that no longer matches the spans, a text that no
longer matches the id, each by name. Probe-gated eviction: a span leaves
the Flesh only once its candidate peel answers the recall probes drawn from
the span, class by class, at the thresholds of ``onion.yaml``. Below the
gate the verbatim turns stay and the decision says which probes failed. An
empty probe set is refused, not passed: an unknown rate is not a pass. The
peel must also say nothing its span does not hold, and stay within two
bounds against it -- the share of its content words the span holds no word
for, and its length -- each refused by name with its figure. Nor is a probe
set taken on trust: the span's facts are read again, and a set that asks
for less of them than the floor is refused with the facts it leaves unasked.

The queue does not stop at a refusal. ``advance`` takes the oldest span down
a ladder below the gate: a span no probe can judge leaves bare, with no
peel; a refused summary is asked for once more, handed the probes it
failed; then it is repaired in the user's own words -- the sentences of the
summary its span holds, and the fewest typed segments answering what they
miss -- and kept while it saves enough; else the span is held, the places
of its typed units kept as anchors in the Cellar, a unit that reaches into
an order by the whole segments that order was typed in. The gate itself
never yields: every peel the ladder makes has passed it.

The user's words never enter a peel as a copy. A peel is a summary and
references: each whole segment the user typed that it keeps, by its turn,
its place and the digest of its bytes, read from the Cellar each time the
peel is shown and shown only while it still answers to that digest. No
summary gives an order, the user's restated included, even word for word:
each segment the user typed that orders is referenced wherever a peel is
made, and only a reference may carry an order. The librarian is not given
the words those references show, so that it does not write them again, and
is told how many words its bound leaves its summary (``Brief``). A
sentence the repair drops is kept by its motive and its digest, never its
words, and the peel says how many it lost. A peel is shown with the label
of what it shows: a summary is memory and carries the context and lineage
of every turn it stands on; a reference carries its own turn's; a part a
withdrawal reached is not shown.

Selection at query time is deterministic and keyword-based, in any script:
a term is a word as the probes read one, in lower case with its accents
taken off, the function and question words of both languages aside. The vector
layer for peels is a host decision (which store, which embedder, measured
against the existing one) and nothing here claims it. The summariser is a
seam: the librarian's model on the host, a recording fake in the
contracts. The two metrics at the end are fixture readings and say so in
their ``source`` field. The executor reaches this module through the
librarian and nothing else does; a contract on the tree says so.
"""

import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path

checkpoint_before_apply = True

_CONFIG = Path(__file__).resolve().parent.parent / "config" / "onion.yaml"
# The words a query asks with rather than about, in both languages, folded;
# the function words are the reader's, ``probes.FUNCTION_WORDS``.
_QUESTION_WORDS = frozenset({
    "what", "which", "who", "how", "happened", "about",
    "quoi", "quel", "quelle", "quels", "quelles", "comment",
    "where", "when", "why", "whom", "whose",
    "quand", "pourquoi", "combien", "lequel", "laquelle", "lesquels", "lesquelles",
})


class PeelIntegrityError(ValueError):
    """A peel does not stand on what it claims to stand on."""


class GateError(ValueError):
    """The gate cannot be applied as configured."""


def estimate_tokens(text):
    """The fallback estimate, the same as the composer's and the retriever's."""
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.3))


def _canonical(spans):
    return json.dumps([list(s) for s in spans], sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _native():
    """The native core, or None: asked at the call, never at import."""
    try:
        from opti_oignon.native import load
    except Exception:  # noqa: BLE001 - absence is the reference path
        return None
    return load()


def source_digest(cellar, sources):
    """The digest of the spans behind ``sources``, read from the Cellar now."""
    spans = [cellar.get(k) for k in sources]
    core = _native()
    if core is not None:
        try:
            return core.digest_spans(spans)
        except TypeError:
            pass  # a value shape the core refuses: the reference formats it
    return hashlib.sha256(_canonical(spans).encode("utf-8")).hexdigest()


def _ref_tokens(refs):
    """The references of a peel as the tokens its id reads after its sources: none for a peel that makes none."""
    return [f"ref:{turn_id}:{int(start)}:{int(stop)}:{digest}" for turn_id, start, stop, digest in refs]


def peel_id(text, sources, refs=()):
    """A peel's id: its text and its sources, then each reference it makes as a token after them.

    A peel that makes no reference keeps the id it always had, so a stored
    peel answers to it; the native core reads the same list, unchanged.
    """
    keys = [str(s) for s in sources] + _ref_tokens(refs)
    core = _native()
    if core is not None:
        return core.peel_id(text, keys)
    return hashlib.sha256(json.dumps([text, keys], ensure_ascii=False).encode("utf-8")).hexdigest()


def segment_digest(words):
    """The digest a reference holds of the bytes it points at: SHA-256 of their UTF-8, total over any string."""
    return hashlib.sha256(str(words).encode("utf-8", "surrogatepass")).hexdigest()


@dataclass(frozen=True)
class Gate:
    decision_threshold: float
    episodic_threshold: float
    span_turns: int
    # The decision lexicon the gate's probes are drawn with; None is the
    # empty one.
    lexicon: object = None
    # The threshold of the code class. None leaves code probes in the
    # episodic class, as a gate built without one judged them.
    code_threshold: float = None
    # The words that make a deciding sentence of a summary a report of
    # another speaker's words, when one is its subject. None is none: every
    # deciding sentence then needs a typed decision behind it.
    reporters: frozenset = None
    # The bounds of a summary against its span: the most of its content
    # words its span may hold no word for, and the most words it may write
    # for each word of the span. None is no bound: the figure is measured
    # and said, and refuses nothing.
    max_novelty: float = None
    max_length_ratio: float = None
    # What the gate's probes recall of the facts a reader keeps, a
    # ``ProbeRecall`` as the gate's file states it. None states none, as a
    # gate built by hand does. It refuses nothing: every decision carries
    # it, or says why it does not hold.
    probe_recall: object = None
    # The least share of the facts its span holds that a summary's probes
    # must ask for, the facts read again by ``probes.held_facts``. None is no
    # floor: the share is measured and said, and refuses nothing.
    probe_floor: float = None
    # The forms an order is given in, a ``probes.Directives`` as the gate's
    # file states them. None reads no order: a gate built by hand judges a
    # summary's claims and decisions only, each decision by its sentence.
    directives: object = None

    def validate(self):
        errors = []
        for name in ("decision_threshold", "episodic_threshold"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
                errors.append(f"{name}: {value!r} is not within [0, 1]")
        if not isinstance(self.span_turns, int) or self.span_turns < 1:
            errors.append(f"span_turns: {self.span_turns!r} is not a positive integer")
        if self.code_threshold is not None and not _fraction(self.code_threshold):
            errors.append(f"code_threshold: {self.code_threshold!r} is not a number within [0, 1]")
        if self.reporters is not None and not (
            isinstance(self.reporters, frozenset)
            and all(isinstance(word, str) and _REPORTER.fullmatch(word) for word in self.reporters)
        ):
            errors.append(f"reporters: {self.reporters!r} is not a set of lower-case ASCII words")
        if self.max_novelty is not None and not _fraction(self.max_novelty):
            errors.append(f"max_novelty: {self.max_novelty!r} is not a number within [0, 1]")
        if self.max_length_ratio is not None and not _ratio(self.max_length_ratio):
            errors.append(f"max_length_ratio: {self.max_length_ratio!r} is not a finite number above 0")
        if self.probe_floor is not None and not _fraction(self.probe_floor):
            errors.append(f"probe_floor: {self.probe_floor!r} is not a number within [0, 1]")
        if self.probe_recall is not None:
            from .probes import ProbeRecall

            if not isinstance(self.probe_recall, ProbeRecall):
                errors.append(f"probe_recall: a {type(self.probe_recall).__name__} is not a stated probe recall")
        if self.directives is not None:
            from .probes import Directives

            if not isinstance(self.directives, Directives):
                errors.append(f"directives: a {type(self.directives).__name__} is not a table of directive forms")
        return errors


# A reporter is one lower-case ASCII word, written in one of the languages
# the decision lexicon knows; its plural in -s is read with it.
_REPORTER = re.compile(r"[a-z]+")
_REPORTER_LANGUAGES = ("fr", "en")


def _fraction(value):
    """True for a finite number within [0, 1]; a boolean is no number."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= value <= 1.0


def _ratio(value):
    """True for a finite number above 0; a boolean is no number."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 < value < float("inf")


# The bounds ``onion.yaml`` must give, each with its test and what it must be.
_BOUNDS = (
    ("max_novelty", _fraction, "a number within [0, 1]"),
    ("max_length_ratio", _ratio, "a finite number above 0"),
)


def _reporters(section):
    """The reporters of ``onion.yaml``, each word with its plural, refused by name when malformed."""
    if section is None:
        raise GateError("onion gate: reporters are missing, and a gate needs to know whose words a report gives")
    if not isinstance(section, dict):
        raise GateError(f"onion gate: reporters {section!r} do not map a language to its words")
    words = set()
    for language, members in section.items():
        if language not in _REPORTER_LANGUAGES:
            raise GateError(f"onion gate: reporters: unknown language {language!r}")
        if not isinstance(members, list):
            raise GateError(f"onion gate: reporters: {language} holds {members!r}, not a list of words")
        for member in members:
            if not isinstance(member, str) or not _REPORTER.fullmatch(member):
                raise GateError(f"onion gate: reporters: {member!r} is not one lower-case ASCII word")
            words.update((member, member + "s"))
    return frozenset(words)


def _read_onion(path):
    """The onion's file at ``path`` as ``yaml.safe_load`` reads it: from the composer's one parse of the file as it
    stands, a copy of its own; read here, as before that parse was kept, where no composer can be imported."""
    try:
        from .composer import read_onion
    except ImportError:
        import yaml

        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return read_onion(path)


def load_gate(path=None):
    """The gate of ``onion.yaml`` with its lexicon, code threshold, reporters, bounds and directives, refused if out of range or malformed."""
    from .probes import DirectivesError, LexiconError, build_directives, build_lexicon

    raw = _read_onion(path or _CONFIG) or {}
    try:
        gate = Gate(
            decision_threshold=float(raw["gate"]["decision_threshold"]),
            episodic_threshold=float(raw["gate"]["episodic_threshold"]),
            span_turns=int(raw["peels"]["span_turns"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise GateError(f"onion gate is incomplete or malformed: {exc!r}") from exc
    errors = gate.validate()
    if errors:
        raise GateError("; ".join(errors))
    if "code_threshold" not in raw["gate"]:
        raise GateError("onion gate: code_threshold is missing, and a gate needs the threshold of its code class")
    code = raw["gate"]["code_threshold"]
    if not _fraction(code):
        raise GateError(f"onion gate: code_threshold {code!r} is not a number within [0, 1]")
    reporters = _reporters(raw["gate"].get("reporters"))
    bounds = []
    for name, valid, said in _BOUNDS:
        if name not in raw["gate"]:
            raise GateError(f"onion gate: {name} is missing, and a gate needs the bounds a summary is held to")
        if not valid(raw["gate"][name]):
            raise GateError(f"onion gate: {name} {raw['gate'][name]!r} is not {said}")
        bounds.append(float(raw["gate"][name]))
    if "probe_floor" not in raw["gate"]:
        raise GateError("onion gate: probe_floor is missing, and a gate needs the share of a span's facts its probes "
                        "must ask for")
    floor = raw["gate"]["probe_floor"]
    if not _fraction(floor):
        raise GateError(f"onion gate: probe_floor {floor!r} is not a number within [0, 1]")
    if "decisions" not in raw:
        raise GateError("onion decisions: the section is missing, and a gate needs its decision lexicon")
    try:
        lexicon = build_lexicon(raw["decisions"])
    except LexiconError as exc:
        raise GateError(f"onion {exc}") from exc
    if "directives" not in raw:
        raise GateError("onion directives: the section is missing, and a gate needs the forms an order is given in")
    try:
        directives = build_directives(raw["directives"])
    except DirectivesError as exc:
        raise GateError(f"onion {exc}") from exc
    stated = _probe_recall(raw["gate"].get("probe_recall"))
    return Gate(
        gate.decision_threshold, gate.episodic_threshold, gate.span_turns, lexicon, float(code), reporters, *bounds,
        probe_recall=stated, probe_floor=float(floor), directives=directives,
    )


# The keys of a stated probe recall, in the order its refusals name them.
_RECALL_KEYS = ("classes", "generator", "lexicon", "source")
# The one set a contract can read again: the labelled fixture set of the
# tests. A figure read on any other set is reported, never stated.
_RECALL_SOURCES = ("fixture",)
_NO_RECALL = "no recall stated: the probes were not read on a labelled set"


def _count(value, low):
    """True for a whole number from ``low``; a boolean is no count."""
    return type(value) is int and value >= low


def _probe_recall(section):
    """The probe recall the gate's file states, refused by name if malformed; None when it states none."""
    from .probes import LEXICON_FINGERPRINT_LENGTH, RECALL_CLASSES, ProbeRecall

    if section is None:
        return None
    if not isinstance(section, dict) or sorted(map(str, section)) != sorted(_RECALL_KEYS):
        held = sorted(map(str, section)) if isinstance(section, dict) else type(section).__name__
        raise GateError(f"onion gate: probe_recall holds {held}, and a stated recall is {', '.join(_RECALL_KEYS)}")
    source, generator, lexicon = section["source"], section["generator"], section["lexicon"]
    if source not in _RECALL_SOURCES:
        raise GateError(f"onion gate: probe_recall source {str(source)[:24]!r} is not fixture, the set a contract reads again")
    if not _count(generator, 1):
        raise GateError(f"onion gate: probe_recall generator {generator!r} is not a version, a whole number from 1")
    if not (isinstance(lexicon, str) and re.fullmatch("[0-9a-f]{%d}" % LEXICON_FINGERPRINT_LENGTH, lexicon)):
        raise GateError(f"onion gate: probe_recall lexicon {str(lexicon)[:24]!r} is not a lexicon fingerprint "
                        f"({LEXICON_FINGERPRINT_LENGTH} lower-case hexadecimal digits, quoted)")
    classes = section["classes"]
    if not isinstance(classes, dict) or sorted(map(str, classes)) != sorted(RECALL_CLASSES):
        held = sorted(map(str, classes)) if isinstance(classes, dict) else type(classes).__name__
        raise GateError(f"onion gate: probe_recall classes are {held}, and a stated recall gives each of "
                        f"{', '.join(RECALL_CLASSES)}")
    rows = []
    for name in RECALL_CLASSES:
        row = classes[name]
        if not isinstance(row, dict) or sorted(map(str, row)) != ["recalled", "size"]:
            raise GateError(f"onion gate: probe_recall of {name} is not a size and a recalled count")
        size, recalled = row["size"], row["recalled"]
        if not _count(size, 1):
            raise GateError(f"onion gate: probe_recall of {name}: size {size!r} is not a count of facts, a whole number "
                            "from 1")
        if not (_count(recalled, 0) and recalled <= size):
            raise GateError(f"onion gate: probe_recall of {name}: recalled {recalled!r} is not a count from 0 to its size "
                            f"{size}")
        rows.append((name, recalled, size))
    return ProbeRecall(source, generator, lexicon, tuple(rows))


def stated_probe_recall(stated, lexicon):
    """The probe recall that holds for probes this generator draws with ``lexicon``, and what is said of it.

    Returns ``(stated, note)``: the stated probe recall and an empty note
    when it was read with this version of the generator and this lexicon;
    otherwise None and the reason. A figure read on another generator or
    another lexicon is never borrowed: the lexicon is the user's to change.
    """
    from .probes import GENERATOR_VERSION

    if stated is None:
        return None, _NO_RECALL
    if stated.generator != GENERATOR_VERSION:
        return None, (f"no probe recall for generator {GENERATOR_VERSION}: the stated one was read with generator "
                      f"{stated.generator}")
    fingerprint = _fingerprint(lexicon)
    if stated.lexicon != fingerprint:
        return None, (f"no probe recall for lexicon {fingerprint}: the stated one was read with lexicon "
                      f"{stated.lexicon}")
    return stated, ""


def _fingerprint(lexicon):
    """The fingerprint of a decision lexicon; None is the empty one."""
    from .probes import EMPTY_LEXICON

    return (EMPTY_LEXICON if lexicon is None else lexicon).fingerprint


@dataclass(frozen=True)
class Peel:
    """A summary with the spans it stands on and the score it earned."""

    id: str
    text: str
    level: int
    sources: tuple
    children: tuple
    source_digest: str
    probes_passed: int
    probes_total: int
    # The rung of the queue that made it: "accepted" for the librarian's
    # summary as the gate judged it, "reasked" for its second summary,
    # "repaired" for one the queue rebuilt from the user's words.
    rung: str = "accepted"
    # A peel made before references: each run of the user's its text holds
    # as a copy, ``(turn_id, start, stop)`` in its turn. None is made so now.
    stitched: tuple = ()
    # The probes it still fails, ``(kind, answer, turn_id)``: what it lost
    # under the thresholds, kept with it and never logged.
    residual: tuple = ()
    # Each whole segment the user typed that it keeps, ``(turn_id, start,
    # stop, sha256)``: read from the Cellar when it is shown, never copied.
    refs: tuple = ()
    # Each sentence of the summary the repair dropped, ``(motive, sha256)``:
    # what it lost and why, never the words.
    dropped: tuple = ()


@dataclass(frozen=True)
class GateDecision:
    accepted: bool
    reason: str
    result: object
    decision_rate: float = None
    episodic_rate: float = None
    # What the rates are rates of: the version of the generator and the
    # fingerprint of the lexicon the probes were drawn with.
    generator: int = None
    lexicon: str = None
    # The rate of the code class, None when the gate has none or the span
    # no code.
    code_rate: float = None
    # What the second face found: each claim of the summary its span does
    # not hold, as ``(kind, what, turn)``.
    unsupported: tuple = ()
    # The figures of the bounds: the share of the summary's content words
    # its span holds no word for, None without a content word; its words
    # over its span's, None for a span with no word. Measured whatever the
    # gate holds; ``max_novelty`` and ``max_length_ratio`` are the bounds
    # they were held to, None for none.
    novelty: float = None
    length_ratio: float = None
    max_novelty: float = None
    max_length_ratio: float = None
    # What the probes recall of the facts a reader keeps: the gate's stated
    # ``ProbeRecall`` when it was read with this generator and this lexicon,
    # with an empty note; otherwise None, and the note says why. A rate is
    # read with it: a fact no probe was drawn for is a fact no rate counts.
    probe_recall: object = None
    probe_recall_note: str = _NO_RECALL
    # What share of the facts its span holds the probes ask for, measured
    # whatever the gate holds: the facts, read again by ``probes.held_facts``;
    # the share, None for a span with no fact; the facts no probe asks for,
    # each ``(kind, what, turn)``; and the floor the share was held to, None
    # for none. ``judge`` alone reads no span and leaves them unset.
    facts: int = None
    probe_coverage: float = None
    unasked: tuple = ()
    probe_floor: float = None
    # The fingerprint of the table of directive forms the second face read
    # orders with; None when the gate holds none and reads no order.
    directives: str = None


@dataclass(frozen=True)
class Selected:
    """One selected peel, in the shape the composer takes."""

    text: str
    provenance: str
    score: float = 0.0
    # What it shows may carry that the user never endorsed: ``(context,
    # lineage)``. Memory as a whole unless whoever made it said better.
    label: tuple = (("memory",), ())
    # What a query is matched against, when whoever made it says: what it
    # holds -- its summary and the words its references read, shown or not --
    # never the words of a note the queue wrote; a note shown in place of a
    # withheld part stands where the query reaches what it holds.
    reach: str = ""
    # What its showing counted, ``(motive, n)``: the block counts the events
    # of what it places, once.
    events: tuple = ()
    # Where what it shows stands in time: its receipt's place in the ledger,
    # then its own in that receipt's span; empty when none is known.
    at: tuple = ()
    # False when it shows nothing but a note: it then keeps no related peel
    # out of the block.
    shows: bool = True


@dataclass(frozen=True)
class Eviction:
    evicted: bool
    reason: str
    receipt: object = None
    peel: object = None
    decision: object = None
    # How the step ended, by name: "bare", "accepted", "reasked",
    # "repaired" or "held" for the rung its span left on, "stale" for a
    # span that left the head of the Flesh while its summary was written;
    # empty where nothing was attempted or the gate refused.
    rung: str = ""
    # Why the gate refused the summaries the step was given, by name from
    # ``REFUSAL_MOTIVES``, one entry per refusal and motive.
    refused: tuple = ()
    # The sentences the repair dropped from the peel it made, ``(motive,
    # sha256)``, as the peel keeps them.
    dropped: tuple = ()
    # Why the step asked no model for a summary it had a librarian for:
    # "no_room" when the user's words its peel would show left a librarian
    # that takes a brief no room (``Brief``); empty when one was asked.
    unasked: str = ""


class PeelTree:
    def __init__(self):
        self._peels = {}
        self._order = []

    def add(self, peel):
        if peel.id not in self._peels:
            self._order.append(peel.id)
        self._peels[peel.id] = peel
        return peel.id

    def get(self, peel_id_):
        return self._peels[peel_id_]

    def has(self, peel_id_):
        return peel_id_ in self._peels

    def all(self):
        return [self._peels[i] for i in self._order]

    def leaves(self):
        return [p for p in self.all() if not p.children]

    def roots(self):
        covered = {c for p in self.all() for c in p.children}
        return [p for p in self.all() if p.id not in covered]

    def verify(self, cellar):
        for peel in self.all():
            verify_peel(peel, cellar, self)
        return None


def _rate(probes, result_failures):
    if not probes:
        return None
    failed = sum(1 for p in result_failures if p in probes)
    return round((len(probes) - failed) / len(probes), 4)


def judge(probes, text, gate):
    """Score ``text`` against ``probes`` and decide, class by class.

    The decision names the generator and the lexicon the probes were drawn
    with. Probes drawn with a lexicon other than the gate's are refused: no
    figure names a lexicon its probes were not drawn with. Code probes are
    a class of their own when the gate holds a code threshold: a peel is
    the only index the model reads a code block's key from, so a lost marker
    is a block the model no longer knows exists.
    """
    from .probes import GENERATOR_VERSION, score

    errors = gate.validate()
    if errors:
        raise GateError("; ".join(errors))
    lexicon = _fingerprint(gate.lexicon)
    foreign = sorted({_fingerprint(p.lexicon) for p in probes} - {lexicon})
    if foreign:
        raise GateError(f"probes drawn with lexicon {foreign[0]} cannot be judged by a gate holding lexicon {lexicon}")
    stated, note = stated_probe_recall(gate.probe_recall, gate.lexicon)
    named = {"generator": GENERATOR_VERSION, "lexicon": lexicon, "probe_recall": stated, "probe_recall_note": note,
             "directives": None if gate.directives is None else gate.directives.fingerprint}
    result = score(probes, text)
    if not probes:
        return GateDecision(
            False, "no probe could be drawn from the span: an unknown rate is not a pass", result, **named
        )
    coded = gate.code_threshold is not None
    decision = [p for p in probes if p.kind == "decision"]
    code = [p for p in probes if coded and p.kind == "code"]
    episodic = [p for p in probes if p.kind != "decision" and not (coded and p.kind == "code")]
    decision_rate = _rate(decision, result.failures)
    episodic_rate = _rate(episodic, result.failures)
    named["code_rate"] = _rate(code, result.failures)
    short = []
    if decision_rate is not None and decision_rate < gate.decision_threshold:
        short.append(f"decision probes at {decision_rate} against {gate.decision_threshold}")
    if episodic_rate is not None and episodic_rate < gate.episodic_threshold:
        short.append(f"episodic probes at {episodic_rate} against {gate.episodic_threshold}")
    if named["code_rate"] is not None and named["code_rate"] < gate.code_threshold:
        short.append(f"code probes at {named['code_rate']} against {gate.code_threshold}")
    if short:
        failed = ", ".join(f"{p.kind}:{p.answer[:24]}@{p.turn_id}" for p in result.failures)
        reason = "; ".join(short) + f" -- failed: {failed}"
        return GateDecision(False, reason, result, decision_rate, episodic_rate, **named)
    reason = "every probe class present meets its threshold"
    return GateDecision(True, reason, result, decision_rate, episodic_rate, **named)


def faithfulness(span, probes, text, gate):
    """The second face of the gate: what ``text`` says that ``span`` does not hold, each ``(kind, what, turn)``.

    Names, dates, numbers and code come first, read by
    ``probes.unsupported_claims``; then the sentences and clauses that
    decide with no typed decision of the span behind them, read by
    ``probes.unbacked_decisions`` with the gate's lexicon, reporters and
    directives; then the clauses that order with no typed sentence or typed
    decision of the span behind them, read by ``probes.unbacked_directives``
    with the gate's table: a peel is read by every later turn, and only the
    user's words may order there, referenced, never in a summary.
    """
    from .probes import holdings

    return _unheld(holdings(span, gate.directives), probes, text, gate)


def _unheld(held, probes, text, gate):
    from .probes import unbacked_decisions, unsupported_claims

    reporters = gate.reporters or frozenset()
    found = unsupported_claims(held, text)
    found += unbacked_decisions(probes, text, gate.lexicon, reporters, gate.directives, held.typed)
    found += _directives_in_summary(held, probes, text, gate)
    return tuple(found)


def decide(span, probes, text, gate, refs=()):
    """Both faces of the gate on a peel of ``span``: its summary ``text`` and its references ``refs``.

    Every site that judges a peel judges it here. The first face is
    ``judge``: the probes the peel must answer, read in what the model will
    read of it -- the summary and the words its references show, the heads of
    the markers they may hold not yet defanged; the window defangs a head
    alone and keeps every word around it (``composer.defanged``). The second
    is ``faithfulness``, on the summary alone: whatever the rates, a claim
    the span does not hold refuses it by name, and so does an order, even
    one the user gave, even word for word -- the user's words stand in a
    peel only referenced. Then its bounds: a summary whose content words its
    span mostly holds no word for has drifted from it, read in the summary
    alone so that the user's words shown beside it dilute nothing; a peel
    longer than its span saves nothing, read in all it shows; each refused
    with its figure in the reason, never as a claim. The probes are not
    taken on trust: the span's facts are read again, and a set that leaves
    more of them unasked than the floor allows judged the peel on less than
    its span holds, refused with its share and the facts no probe asks for.
    A decision refused on several counts gives every reason: the first
    face's, the claims, the bounds, the floor.
    """
    from .probes import holdings, novel_words, probe_coverage, word_count

    shown = joined(text, shown_words(span, refs))[0]
    first = judge(probes, shown, gate)
    held = holdings(span, gate.directives)
    found = _unheld(held, probes, text, gate)
    content, new = novel_words(held, text, gate.lexicon, gate.reporters or frozenset())
    words, span_words = word_count(shown), sum(word_count(t) for t in held.texts)
    novelty = len(new) / len(content) if content else None
    ratio = words / span_words if span_words else None
    coverage = probe_coverage(span, probes, gate.lexicon)
    figures = dict(novelty=novelty, length_ratio=ratio, max_novelty=gate.max_novelty,
                   max_length_ratio=gate.max_length_ratio, facts=coverage.facts, probe_coverage=coverage.share,
                   unasked=coverage.unasked, probe_floor=gate.probe_floor)
    over = []
    if novelty is not None and gate.max_novelty is not None and novelty > gate.max_novelty:
        shown = ", ".join(list(dict.fromkeys(word[:24] for word in new))[:5])
        over.append(f"novelty {round(novelty, 4)} over {gate.max_novelty} "
                    f"({len(new)} of {len(content)} content words new: {shown})")
    if ratio is not None and gate.max_length_ratio is not None and ratio > gate.max_length_ratio:
        over.append(f"length ratio {round(ratio, 4)} over {gate.max_length_ratio} ({words} words for {span_words})")
    share = coverage.share
    if share is not None and gate.probe_floor is not None and share < gate.probe_floor:
        shown = ", ".join(f"{kind}:{what[:24]}" + (f"@{turn}" if turn else "") for kind, what, turn in coverage.unasked[:5])
        over.append(f"probe coverage {round(share, 4)} under {gate.probe_floor} "
                    f"({coverage.asked} of {coverage.facts} facts asked, unasked: {shown})")
    if not found and not over:
        return replace(first, **figures)
    reasons = [] if first.accepted else [first.reason]
    if found:
        said = ", ".join(f"{kind}:{what[:24]}" + (f"@{turn}" if turn else "") for kind, what, turn in found)
        reasons.append(f"the summary says what its span does not hold -- {said}")
    return GateDecision(
        False, "; ".join(reasons + over), first.result, first.decision_rate, first.episodic_rate,
        generator=first.generator, lexicon=first.lexicon, code_rate=first.code_rate, unsupported=found, **figures,
        probe_recall=first.probe_recall, probe_recall_note=first.probe_recall_note, directives=first.directives,
    )


def _summarise(sources, cellar, summarize, gate):
    from .probes import generate_probes

    spans = [cellar.get(k) for k in sources]
    turns = [t for span in spans for t in span]
    probes = generate_probes(turns, gate.lexicon)
    written = summarize(turns, *_briefing(summarize, turns, probes, gate))
    text, refs = _with_orders(turns, probes, _unmarked(written, turns), gate)
    return spans, probes, text, decide(turns, probes, text, gate, refs), refs


def _make(text, sources, level, children, decision, cellar, *, rung="accepted", refs=(), dropped=()):
    result = decision.result
    return Peel(
        id=peel_id(text, sources, refs),
        text=text,
        level=level,
        sources=tuple(sources),
        children=tuple(children),
        source_digest=source_digest(cellar, sources),
        probes_passed=result.passed,
        probes_total=result.passed + result.failed,
        rung=rung,
        residual=tuple((p.kind, p.answer, p.turn_id) for p in result.failures),
        refs=tuple(tuple(ref) for ref in refs),
        dropped=tuple(tuple(entry) for entry in dropped),
    )


def build_leaf(key, cellar, summarize, gate, tree):
    """A level-0 peel over one Cellar span, added to the tree only if the gate accepts."""
    if not cellar.has(key):
        raise PeelIntegrityError(f"source {key} resolves to no Cellar span")
    _spans, _probes, text, decision, refs = _summarise((key,), cellar, summarize, gate)
    if not decision.accepted:
        return None, decision
    peel = _make(text, (key,), 0, (), decision, cellar, refs=refs)
    tree.add(peel)
    return peel, decision


def build_parent(child_ids, cellar, summarize, gate, tree):
    """A peel over the union of its children's spans, summarised from the Cellar, never from the children."""
    children = []
    for cid in child_ids:
        if not tree.has(cid):
            raise PeelIntegrityError(f"child {cid} is not in the tree")
        children.append(tree.get(cid))
    sources = []
    for child in children:
        for key in child.sources:
            if key not in sources:
                sources.append(key)
    if not sources:
        raise PeelIntegrityError("a parent needs at least one child with a source")
    _spans, _probes, text, decision, refs = _summarise(tuple(sources), cellar, summarize, gate)
    if not decision.accepted:
        return None, decision
    level = max(c.level for c in children) + 1
    peel = _make(text, tuple(sources), level, tuple(c.id for c in children), decision, cellar, refs=refs)
    tree.add(peel)
    return peel, decision


def verify_peel(peel, cellar, tree=None):
    """Refuse, by name, a peel that does not stand on what it claims."""
    for key in peel.sources:
        if not cellar.has(key):
            raise PeelIntegrityError(f"peel {peel.id}: source {key} resolves to no Cellar span")
    if any(not _well_formed(ref) for ref in peel.refs):
        raise PeelIntegrityError(f"peel {peel.id}: a reference is no place in a turn with the digest of its bytes")
    if peel_id(peel.text, peel.sources, peel.refs) != peel.id:
        raise PeelIntegrityError(f"peel {peel.id}: text, sources or references no longer hash to the id")
    if peel.refs:
        # The bytes, here: a reference names a place in a user's turn of the peel's spans whose bytes answer to its
        # digest. Whether that place still reads as a whole typed segment is the reader's to say, at each showing:
        # it depends on the grammar of origins, which may change, and a peel that no longer shows one is not refused.
        turns = {str(t.get("turn_id", "")): t for key in peel.sources for t in cellar.get(key)}
        for ref in peel.refs:
            turn = turns.get(ref[0])
            text = str(turn.get("text", "") or "") if turn is not None else ""
            if (turn is None or turn.get("role") != "user" or ref[2] > len(text)
                    or segment_digest(text[ref[1]:ref[2]]) != ref[3]):
                raise PeelIntegrityError(
                    f"peel {peel.id}: a reference no longer reads as the bytes of a user's turn it was made with"
                )
    if peel.children:
        if tree is None:
            raise PeelIntegrityError(f"peel {peel.id}: has children and no tree to resolve them in")
        expected = []
        for cid in peel.children:
            if not tree.has(cid):
                raise PeelIntegrityError(f"peel {peel.id}: child {cid} is not in the tree")
            child = tree.get(cid)
            if child.level >= peel.level:
                raise PeelIntegrityError(f"peel {peel.id}: child {cid} is not below it")
            for key in child.sources:
                if key not in expected:
                    expected.append(key)
        if list(peel.sources) != expected:
            raise PeelIntegrityError(
                f"peel {peel.id}: sources are not the union of its children's sources; "
                "a summary must stand on the Cellar, not on other summaries"
            )
    if source_digest(cellar, peel.sources) != peel.source_digest:
        raise PeelIntegrityError(f"peel {peel.id}: source digest no longer matches the Cellar spans")
    return None


def peel_origins(peel, cellar):
    """The union of the origins of the turns a peel stands on, read from the Cellar now."""
    from .receipts import span_origins

    found = set()
    for key in peel.sources:
        if not cellar.has(key):
            raise PeelIntegrityError(f"peel {peel.id}: source {key} resolves to no Cellar span")
        found.update(span_origins(cellar.get(key)))
    return tuple(sorted(found))


# ---------------------------------------------------------------------------
# References: the user's words by their place, never a copy
# ---------------------------------------------------------------------------

# The lineage entry that says a lineage is not whole: cut at the grammar's
# limit, or never recorded.
CUT = "lineage:truncated"
# What a turn id may show in a reference's marker: no bracket, no blank, no
# sign a frame or an envelope is written with.
_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]")


def _received(turn):
    """True for a turn a peer sent, or whose context does not read as a list: no one vouches for who typed it."""
    context = turn.get("context", [])
    return not isinstance(context, (list, tuple)) or "received" in context


def typed_segments(span):
    """The whole segments of a span the user typed, ``(turn_id, start, stop)`` in order: the only words a peel references.

    A segment the origin grammar reads typed -- or a turn of origin typed
    that declares no segment, whole -- of a turn whose id is its own in the
    span and that no peer sent (``received``). Typed words that sit against
    a pasted part are the document's, as the grammar reads them, and none
    of these. A segment of blanks alone is none.
    """
    from .probes import read_origin

    seen = {}
    for turn in span:
        turn_id = str(turn.get("turn_id", ""))
        seen[turn_id] = seen.get(turn_id, 0) + 1
    found = []
    for turn in span:
        turn_id = str(turn.get("turn_id", ""))
        if not turn_id or seen[turn_id] > 1 or _received(turn):
            continue
        text = str(turn.get("text", "") or "")
        origin, segments, _defect = read_origin(turn)
        parts = segments if segments else [(0, len(text), origin)]
        found.extend((turn_id, int(start), int(stop)) for start, stop, label in parts
                     if label == "typed" and text[start:stop].strip())
    return found


def references(span, places):
    """The references a peel makes to keep ``places``: each whole typed segment one of them falls in.

    ``places`` are ``(turn_id, start, stop)``; a segment one of them overlaps
    is referenced whole, ``(turn_id, start, stop, sha256)``, in span order
    and once. A place in no typed segment -- another origin's words, a turn
    a peer sent -- references nothing.
    """
    texts = {str(t.get("turn_id", "")): str(t.get("text", "") or "") for t in span}
    wanted = [(str(turn_id), int(start), int(stop)) for turn_id, start, stop in places]
    return tuple(
        (turn_id, start, stop, segment_digest(texts[turn_id][start:stop]))
        for turn_id, start, stop in typed_segments(span)
        if any(at == turn_id and begin < stop and start < end for at, begin, end in wanted)
    )


def _well_formed(ref):
    """True for a reference of the shape a peel makes: a turn id, two integer places in order, a SHA-256 digest."""
    try:
        turn_id, start, stop, digest = ref
    except (TypeError, ValueError):
        return False
    places = all(isinstance(n, int) and not isinstance(n, bool) for n in (start, stop))
    return (isinstance(turn_id, str) and bool(turn_id) and places and 0 <= start < stop and isinstance(digest, str)
            and re.fullmatch(r"[0-9a-f]{64}", digest) is not None)


def _reread(ref, texts, placed):
    """The words a reference points at, when they still are a whole typed segment answering to its digest; else None."""
    if not _well_formed(ref):
        return None
    turn_id, start, stop, digest = ref
    if (turn_id, start, stop) not in placed:
        return None
    words = texts[turn_id][start:stop]
    return words if segment_digest(words) == digest else None


def read_references(span, refs):
    """The references of ``refs`` that still read in ``span``, ``(turn_id, words)`` in order; the others left out.

    One reads while its place is a whole typed segment of the span and its
    bytes answer to its digest; its words are the turn's bytes, as held.
    """
    texts = {str(t.get("turn_id", "")): str(t.get("text", "") or "") for t in span}
    placed = set(typed_segments(span))
    found = []
    for ref in refs:
        words = _reread(ref, texts, placed)
        if words is not None:
            found.append((str(ref[0]), words))
    return found


def shown_words(span, refs):
    """What the references of ``refs`` show of ``span``: ``(turn_id, words)``, a fenced block as its marker, never its code."""
    from .probes import mask_code

    return [(turn_id, mask_code(words)) for turn_id, words in read_references(span, refs)]


def _header(turn_id, altered):
    """The marker a reference's words follow: its turn, and how many markers the frames' rule defanged in them."""
    shown = _SAFE_ID.sub("", str(turn_id))
    if not altered:
        return f"[{shown}]"
    return f"[{shown}, {altered} marker{'' if altered == 1 else 's'} defanged]"


def _as_is(text):
    return text, 0


def joined(summary, shown, notes=(), defang=_as_is):
    """A peel's parts as one text, and how many markers ``defang`` took in its references' words.

    The summary, then each reference's words after the marker of its turn,
    then one line of what the peel does not show and why, never a word of
    it; joined by a line break. Each part goes through ``defang`` on its own:
    as it is for the gate, which reads what a peel holds; by the composer's
    rule for the model (``peel_text``).
    """
    parts, altered = [], 0
    if summary:
        parts.append(defang(summary)[0])
    for turn_id, words in shown:
        clean, count = defang(words)
        altered += count
        parts.append(f"{_header(turn_id, count)} {clean}")
    if notes:
        parts.append(defang("[not shown: " + "; ".join(notes) + "]")[0])
    return "\n".join(parts), altered


def peel_text(summary, shown, notes=()):
    """What the model reads of a peel, and how many markers its references' words took.

    ``joined``, each part defanged on its own by the composer's rule --
    frames, a marker left open at its end, the envelope's -- so that no frame
    or envelope downstream changes a byte of what is shown here: a
    reference whose words held a marker says so and how many in its own
    marker, and one that held none shows the bytes its turn holds, a fenced
    block as its marker.
    """
    from .composer import defanged

    return joined(summary, shown, notes, defanged)


def join_labels(labels):
    """The union of several ``(context, lineage)``; past the grammar's limit the lineage says it was cut.

    The wrapper's own join, kept here so the onion stays free of the agent
    package; a contract holds the two alike.
    """
    from .probes import _LINEAGE_LIMIT

    context, lineage = set(), set()
    for part_context, part_lineage in labels:
        context.update(part_context)
        lineage.update(part_lineage)
    entries = sorted(lineage)
    if len(entries) > _LINEAGE_LIMIT:
        entries = sorted(entries[: _LINEAGE_LIMIT - 1] + [CUT])
    return sorted(context), entries


def turn_label(turn, lineage=None):
    """The ``(context, lineage)`` of a turn the onion mirrored: what its words may carry that the user never endorsed.

    Its context as mirrored; a turn that declares none reads as its own
    parts give a user turn, legacy for an answer. Its lineage as recorded
    beside it (``lineage``, by turn id); a user turn's, when none was, from
    its own parts as the store derives it; an answer's never recorded is
    unknown, and reads cut. A turn whose parts do not read is legacy, cut.
    """
    from .probes import _user_context, _user_lineage

    role = str(turn.get("role", "") or "")
    text = str(turn.get("text", "") or "")
    origin, segments = turn.get("origin", "legacy"), turn.get("segments") or []
    context = turn.get("context")
    try:
        if not isinstance(context, (list, tuple)):
            context = _user_context(origin, segments) if role == "user" else ["legacy"]
        recorded = (lineage or {}).get(str(turn.get("turn_id", "")))
        if recorded is not None:
            found = list(recorded)
        elif role == "user":
            found = _user_lineage(text, segments)
        else:
            found = [CUT]
        return sorted(set(context)), sorted(set(found))
    except (TypeError, ValueError, IndexError, KeyError):
        return ["legacy"], [CUT]


def withheld(label, withdrawn):
    """True when a withdrawal reached what ``label`` describes.

    Its context says so, its lineage names a source of ``withdrawn``, or its
    lineage was cut -- or never recorded -- while any source is withdrawn.
    """
    context, lineage = label
    if "withdrawn" in context:
        return True
    if not withdrawn:
        return False
    return CUT in lineage or any(entry in withdrawn for entry in lineage)


def _copies_read(peel, turns):
    """True when every run a peel made before references copied still reads in its text after its turn's marker."""
    from .probes import mask_code

    texts = {str(t.get("turn_id", "")): str(t.get("text", "") or "") for t in turns}
    for turn_id, start, stop in peel.stitched:
        held = texts.get(str(turn_id))
        if held is None or not 0 <= int(start) < int(stop) <= len(held):
            return False
        words = held[int(start):int(stop)]
        if f"[{turn_id}] {words}" not in peel.text and f"[{turn_id}] {mask_code(words)}" not in peel.text:
            return False
    return True


def _plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def _dropped_note(dropped):
    """What a peel says of the sentences the repair dropped from it: how many and why, never a word; none for none."""
    if not dropped:
        return []
    motives = ", ".join(sorted({str(motive) for motive, _digest in dropped}))
    return [f"{_plural(len(dropped), 'sentence')} the repair dropped from the summary ({motives})"]


def render_peel(peel, cellar, *, lineage=None, withdrawn=()):
    """What the model reads of ``peel`` now: a ``Selected`` with the label of what it shows, or None.

    Read from the Cellar at the call. The summary is shown unless a
    withdrawal reached a turn it stands on (``withheld``); it is memory and
    carries the context and lineage of every turn it stands on. Each
    reference is shown while its words still read as the whole typed
    segment it was made with, its own turn's label beside it; not shown,
    when they no longer read or a withdrawal reached its turn. A peel made
    before references shows its text as it was saved, memory, legacy too
    when a run it copied no longer reads in it, and only a note once a
    withdrawal reached it. What a peel does not show is said in its last
    line, by number and reason, and counted in its events; a query reaches
    it by what it holds, so the note stands where the peel would have.
    """
    withdrawn = frozenset(withdrawn or ())
    turns = [t for key in peel.sources if cellar.has(key) for t in cellar.get(key)]
    labels = {str(t.get("turn_id", "")): turn_label(t, lineage) for t in turns}
    every = join_labels(labels.values())
    summary_label = (sorted({"memory", *every[0]}), every[1])
    provenance = f"peel:{peel.id[:12]}:L{peel.level}"
    if peel.stitched and not peel.refs:
        if withheld(summary_label, withdrawn):
            note = peel_text("", (), ["the peel, a turn it stands on was reached by a withdrawal"])[0]
            return Selected(text=note, provenance=provenance, label=([], []), reach=peel.text,
                            events=(("peels_withheld", 1),), shows=False)
        context = summary_label[0] if _copies_read(peel, turns) else sorted({"legacy", *summary_label[0]})
        return Selected(text=peel.text, provenance=provenance, label=(context, summary_label[1]), reach=peel.text)
    from .probes import mask_code

    notes, events, shown, shown_labels, held = [], [], [], [], [peel.text]
    summary = peel.text
    if summary and withheld(summary_label, withdrawn):
        summary = ""
        notes.append("the summary, a turn it stands on was reached by a withdrawal")
        events.append(("summaries_withheld", 1))
    elif summary:
        shown_labels.append(summary_label)
    texts = {str(t.get("turn_id", "")): str(t.get("text", "") or "") for t in turns}
    placed = set(typed_segments(turns))
    unplaced = reached = 0
    for ref in peel.refs:
        words = _reread(ref, texts, placed)
        if words is None:
            unplaced += 1
            continue
        held.append(words)
        turn_id = str(ref[0])
        if withheld(labels[turn_id], withdrawn):
            reached += 1
            continue
        shown.append((turn_id, mask_code(words)))
        shown_labels.append(labels[turn_id])
    if reached:
        notes.append(f"{_plural(reached, 'reference')} to words of a turn a withdrawal reached")
        events.append(("references_withdrawn", reached))
    if unplaced:
        notes.append(f"{_plural(unplaced, 'reference')} no longer reading as the words it was made with")
        events.append(("references_unplaced", unplaced))
    notes += _dropped_note(peel.dropped)
    if not summary and not shown and not notes:
        return None
    text, altered = peel_text(summary, shown, notes)
    if altered:
        events.append(("references_altered", altered))
    # A query reaches a peel by what it holds -- its summary and the words its references read -- never by the
    # words of its note, which the queue wrote.
    return Selected(text=text, provenance=provenance, label=tuple(join_labels(shown_labels)),
                    reach="\n".join(part for part in held if part), events=tuple(events),
                    shows=bool(summary or shown))


def _terms(text):
    """The terms of a text: its words in any script, folded as the probes fold them, function and question words aside."""
    from .probes import FUNCTION_WORDS, folded_words

    return {w for w in folded_words(text) if w not in FUNCTION_WORDS and w not in _QUESTION_WORDS}


def _lineage(tree, peel):
    """Ids of the peel, its ancestors and its descendants."""
    related = {peel.id}
    stack = list(peel.children)
    while stack:
        cid = stack.pop()
        if cid in related or not tree.has(cid):
            continue
        related.add(cid)
        stack.extend(tree.get(cid).children)
    parents = {c: p.id for p in tree.all() for c in p.children}
    current = peel.id
    while current in parents:
        current = parents[current]
        related.add(current)
    return related


def select_peels(tree, query, cap, estimate=None, render=None):
    """Peels for the query, best first, whole items, never an ancestor with its descendant.

    A peel scores the share of the query's terms what it holds holds; ties
    go to the lower level, then the lower id, so the order is the same in
    every run. ``render`` shows a peel as the model will read it
    (``render_peel``), None for one that shows nothing, and says what it
    holds (``reach``), never the words of its note; without it a peel shows
    its text, memory as a whole. A peel placed keeps its ancestors and
    descendants out, unless all it shows is a note.
    """
    estimate = estimate or estimate_tokens
    terms = _terms(query)
    if not terms:
        return []
    scored = []
    for peel in tree.all():
        shown = (render(peel) if render is not None
                 else Selected(text=peel.text, provenance=f"peel:{peel.id[:12]}:L{peel.level}"))
        if shown is None:
            continue
        hit = len(terms & _terms(shown.reach if render is not None else shown.text)) / len(terms)
        if hit > 0:
            scored.append((-hit, peel.level, peel.id, peel, shown))
    scored.sort(key=lambda entry: entry[:3])
    chosen, taken, used = [], set(), 0
    for neg, _level, _pid, peel, shown in scored:
        if peel.id in taken:
            continue
        tokens = estimate(shown.text)
        if used + tokens > cap:
            continue
        used += tokens
        taken |= _lineage(tree, peel) if shown.shows else {peel.id}
        chosen.append(replace(shown, score=round(-neg, 4)))
    return chosen


def evict_gated(*, flesh, cellar, ledger, tree, gate, summarize):
    """One gated eviction step: the oldest span leaves only if its peel answers for it.

    A step for a Flesh no other writer shares: the queue's own step, read
    and committed under the state's lock, is ``advance``.
    """
    from .probes import generate_probes

    errors = gate.validate()
    if errors:
        raise GateError("; ".join(errors))
    turns = flesh.turns()
    if not turns:
        return Eviction(False, "the Flesh is empty; nothing to evict")
    span = turns[: gate.span_turns]
    probes = generate_probes(span, gate.lexicon)
    written = summarize([dict(t) for t in span], *_briefing(summarize, span, probes, gate))
    text, refs = _with_orders(span, probes, _unmarked(written, span), gate)
    decision = decide(span, probes, text, gate, refs)
    if not decision.accepted:
        return Eviction(False, decision.reason, decision=decision)
    receipt = flesh.evict_span(len(span), cellar, ledger, kind="accepted")
    peel = _make(text, (receipt.key,), 0, (), decision, cellar, refs=refs)
    tree.add(peel)
    return Eviction(True, decision.reason, receipt=receipt, peel=peel, decision=decision, rung="accepted")


# ---------------------------------------------------------------------------
# The queue's ladder: below the gate, a span always leaves
# ---------------------------------------------------------------------------

_LADDER_KEYS = ("rho", "exact_cover", "anchors", "proposals_per_day", "copy_shared_words")


@dataclass(frozen=True)
class Ladder:
    """What the rungs below the gate are held to, read from the ``queue`` section of ``onion.yaml``.

    ``rho``: a repaired peel longer than ``rho`` times its span saves too
    little, and the span is held instead. ``exact_cover``: at or under this
    many candidate units a cover is the fewest; above, greedy. ``anchors``:
    the tokens of the peels layer the anchors of held spans may take.
    ``proposals_per_day``: the most typed decisions offered to the Core per
    conversation and per day, those superseded since included.
    ``copy_shared_words``: the fewest content words a summary's sentence
    shares with a document, a tool or the web for the repair to drop it as
    their copy.
    """

    rho: float
    exact_cover: int
    anchors: int
    proposals_per_day: int
    copy_shared_words: int

    def validate(self):
        errors = []
        shared = self.copy_shared_words
        if isinstance(shared, bool) or not isinstance(shared, int) or shared < 1:
            errors.append(f"copy_shared_words: {shared!r} is not a positive integer")
        if isinstance(self.rho, bool) or not isinstance(self.rho, (int, float)) or not 0.0 < float(self.rho) <= 1.0:
            errors.append(f"rho: {self.rho!r} is not a number in (0, 1]")
        if isinstance(self.exact_cover, bool) or not isinstance(self.exact_cover, int) or not 0 <= self.exact_cover <= 20:
            errors.append(f"exact_cover: {self.exact_cover!r} is not an integer in [0, 20]")
        for name in ("anchors", "proposals_per_day"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                errors.append(f"{name}: {value!r} is not a non-negative integer")
        return errors


def load_ladder(path=None):
    """The ladder from ``onion.yaml``, refused by name when a key is missing, unknown or out of range."""
    raw = _read_onion(path or _CONFIG) or {}
    section = raw.get("queue")
    if not isinstance(section, dict):
        raise GateError("queue: the section is missing or not a mapping")
    unknown = sorted(set(section) - set(_LADDER_KEYS))
    missing = [key for key in _LADDER_KEYS if key not in section]
    if unknown or missing:
        raise GateError(f"queue: unknown {unknown or 'none'}, missing {missing or 'none'}")
    ladder = Ladder(**{key: section[key] for key in _LADDER_KEYS})
    errors = ladder.validate()
    if errors:
        raise GateError("queue: " + "; ".join(errors))
    return ladder


def cover(units, targets, limit):
    """The fewest ``units`` answering every probe of ``targets``, as indices in order; None when one is answered by none.

    Exact while at most ``limit`` units answer anything: the fewest units,
    then the fewest characters, then the earliest. Above it, greedy and
    deterministic: the unit answering most of what is left, the earliest
    on a tie. A probe that no single unit answers leaves no cover.
    """
    from itertools import combinations

    from .probes import answers

    need = frozenset(range(len(targets)))
    if not need:
        return ()
    candidates = []
    for index, unit in enumerate(units):
        hits = frozenset(i for i, probe in enumerate(targets) if answers(probe, unit.text))
        if hits:
            candidates.append((index, hits, len(unit.text)))
    if frozenset().union(*(hits for _index, hits, _size in candidates)) != need:
        return None
    if len(candidates) <= limit:
        for size in range(1, len(candidates) + 1):
            best = None
            for combo in combinations(candidates, size):
                if frozenset().union(*(hits for _index, hits, _size in combo)) == need:
                    cost = (sum(n for _index, _hits, n in combo), tuple(index for index, _hits, _n in combo))
                    best = cost if best is None or cost < best else best
            if best is not None:
                return best[1]
    chosen, covered = [], frozenset()
    while covered != need:
        index, hits, _size = max(candidates, key=lambda c: (len(c[1] - covered), -c[0]))
        chosen.append(index)
        covered |= hits
    return tuple(sorted(chosen))


def _span_tokens(span):
    return sum(estimate_tokens(str(t.get("text", ""))) for t in span)


def _saves_enough(tokens, span_tokens, rho):
    """True when ``tokens`` are at most ``rho`` times ``span_tokens``, compared as the ratio ``rho`` is written.

    A ratio, never a product: ``0.29 * 100`` is ``28.999...`` in floating
    point, and a repair of exactly 29 tokens would be refused.
    """
    return span_tokens > 0 and tokens / span_tokens <= rho


# Why a step went on without a summary, by name: a class of probes under its
# threshold, a claim its span does not hold, a bound overrun, too few of its
# span's facts asked for, a call that never answered, and a call the queue
# did not make -- the resource governor did not admit it, the span did not
# fit the window, the run had spent its time on the model. A span with no
# probe is no refusal: it leaves bare, counted as such.
REFUSAL_MOTIVES = ("decision", "episodic", "code", "unsupported", "novelty", "length", "coverage", "call_failed",
                   "not_admitted", "over_window", "spent")


class CallRefused(Exception):
    """A call to the model the queue did not make, and why, by a motive of ``REFUSAL_MOTIVES``; never a word of a span."""

    def __init__(self, motive, detail=""):
        super().__init__(f"{motive}: {detail}" if detail else motive)
        self.motive = motive


def refusal_motives(decision, gate):
    """Why ``gate`` refused ``decision``, by name from ``REFUSAL_MOTIVES``: never a word of the summary or its span."""
    if decision is None or decision.accepted:
        return ()
    found = []
    for motive, rate, floor in (("decision", decision.decision_rate, gate.decision_threshold),
                                ("episodic", decision.episodic_rate, gate.episodic_threshold),
                                ("code", decision.code_rate, gate.code_threshold),
                                ("coverage", decision.probe_coverage, gate.probe_floor)):
        if rate is not None and floor is not None and rate < floor:
            found.append(motive)
    if decision.unsupported:
        found.append("unsupported")
    for motive, value, ceiling in (("novelty", decision.novelty, gate.max_novelty),
                                   ("length", decision.length_ratio, gate.max_length_ratio)):
        if value is not None and ceiling is not None and value > ceiling:
            found.append(motive)
    return tuple(found)


def refusal_fingerprint(failures, gate, asker=""):
    """The mark of a refusal: the probes a summary failed, under the generator, the gate and the call refused.

    Never an answer: each failed probe enters as the SHA-256 of its kind,
    answer and turn, and the mark is the SHA-256 of their sorted list with
    the generator's version, the lexicon's fingerprint, every threshold and
    bound of the gate, its reporting verbs, and ``asker``, what names the
    second asking (its model, temperature, seed and prompt, the share of its
    budget, and the queue's floor when it takes a brief), so a change of any
    of them is another mark.
    """
    from .probes import GENERATOR_VERSION

    failed = sorted(
        hashlib.sha256(json.dumps([p.kind, p.answer, p.turn_id], ensure_ascii=False).encode("utf-8")).hexdigest()
        for p in failures
    )
    bounds = [gate.decision_threshold, gate.episodic_threshold, gate.code_threshold, gate.max_novelty,
              gate.max_length_ratio, gate.probe_floor, gate.span_turns]
    payload = json.dumps({"generator": GENERATOR_VERSION, "lexicon": _fingerprint(gate.lexicon), "bounds": bounds,
                          "reporters": sorted(gate.reporters or ()), "asker": str(asker), "failed": failed},
                         sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _typed_units(span):
    """The units of a span the user typed: the only words the queue may keep verbatim.

    A document, a tool, the assistant or a turn of no origin is summarised,
    judged and recallable like any other, but its text is never referenced
    by a peel nor kept as an anchor: shown verbatim in what every turn
    reads, an instruction it carries would persist. Nor is a turn a peer
    sent (``received``), whatever origin it declares: no peer vouches for
    who typed it.
    """
    from .probes import units

    received = {str(t.get("turn_id", "")) for t in span if _received(t)}
    return [unit for unit in units(span) if unit.origin == "typed" and unit.turn_id not in received]


def _within_reach(targets, found):
    """The probes of ``targets`` some unit of ``found`` answers."""
    from .probes import answers

    return [p for p in targets if any(answers(p, unit.text) for unit in found)]


# The origins whose words are the conversation's own, for the repair's copy
# filter: what the user typed or had refined, what the assistant answered,
# and a legacy turn -- the least trusted origin, which decides nothing (see
# probes), yet whose words the first face keeps too. A document, or a label
# carrying a flag -- a tool, the web (``assistant+tool``) -- came from
# outside it, and so did an answer whose context says a source outside the
# conversation reached it, or a turn a peer sent (see ``_lowered_turns``).
_CONVERSATION = ("typed", "refined", "assistant", "legacy")


def _lowered_turns(span):
    """The turns of a span whose declared context says their words are not the conversation's own.

    An answer whose context is not the clean one: a document, a page, a tool
    reached it; an answer read from the store before contexts were kept
    declares ``legacy``, and is one of them. A turn of either role a peer
    sent (``received``): no peer vouches for who typed it, so a planted
    question is no more the user's than a planted answer. A turn that declares
    no context at all is judged by its origin alone, as before contexts were
    kept: the store's mirror read declares one for every turn it hands.
    """
    return {
        str(t.get("turn_id", "")) for t in span
        if "context" in t and (
            (t.get("role") == "assistant" and t.get("context") != [])
            or "received" in (t.get("context") or ())
        )
    }


# The innermost bracketed run of a text, by any opening and closing mark a
# marker could be dressed in: every bracket and quotation mark Unicode names
# (categories Ps, Pe, Pi, Pf) and the angle brackets of ASCII, built once on
# first use. The blanks before it are read from the start of their run only:
# a run of them costs its length, not its square, and a match starts where it
# did, since one starting inside a run would have started at its start.
_BRACKETED = []
# The controls of bidirectional text -- marks, embeddings, overrides,
# isolates -- each of which makes a run display in another order than the one
# it is written and read in.
_BIDI_CONTROLS = frozenset(chr(c) for c in (0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A)))


def _bracketed():
    if not _BRACKETED:
        import unicodedata

        opening = "<" + "".join(chr(c) for c in range(0x10000) if unicodedata.category(chr(c)) in ("Ps", "Pi"))
        closing = ">" + "".join(chr(c) for c in range(0x10000) if unicodedata.category(chr(c)) in ("Pe", "Pf"))
        _BRACKETED.append(re.compile(
            r"(?:(?<![ \t])[ \t]+)?[" + re.escape(opening) + r"]([^" + re.escape(opening + closing) + r"]*)["
            + re.escape(closing) + r"][ \t]*"
        ))
    return _BRACKETED[0]


def _unmarked(text, span):
    """The model's ``text`` without a marker it wrote of what only the queue writes in a peel.

    A marker is a bracket that opens on a turn id -- ``t`` and digits, past
    any punctuation between them when the digits are four or more, as an
    id's are, or an id of ``span``, for any turn -- alone, as a reference's
    marker shows it,
    or with more after the id, as the marker of a reference whose words were
    defanged shows it ("[t0001, 2 markers defanged]"); or a bracket that
    opens on the words of a peel's note ("[not shown: ...]"). The controls
    of bidirectional text are taken out of the text first, so it displays
    in the order it is written and read. A marker is read as a reader would
    see it -- any bracket, any case, any spacing or punctuation between the
    note's letters, compatibility forms folded, the marks a letter carries
    taken off, invisible characters dropped, a trailing colon -- and taken
    out until none is left, one
    inside another included: a summary can write nothing a reader would
    take for the user's words or for the queue's note. Two known
    misses, counted: a bracket is not read past one it holds that stays, and
    a letter of another script that only looks like one of these is not
    read as it. A bracket the user typed, as written inside one unit of
    theirs, is their own words and stays; one a document, the assistant or
    a peer wrote protects nothing, nor does one made of the end of a unit
    and the start of the next.
    """
    import unicodedata

    def fold(text):
        """``text`` with its compatibility forms folded and the marks its letters carry taken off: a t with a caron reads t."""
        bare = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.category(ch).startswith("M"))
        return unicodedata.normalize("NFKC", bare)

    ids = {fold(str(t.get("turn_id", ""))).casefold() for t in span} - {""}
    typed = [unit.text for unit in _typed_units(span)]

    def name(inner, spaced):
        folded = fold(inner)
        kept = "".join((" " if ch.isspace() else ch) if spaced else ("" if ch.isspace() else ch)
                       for ch in folded if unicodedata.category(ch) != "Cf")
        return " ".join(kept.split()).casefold().rstrip(":") if spaced else kept.casefold().rstrip(":")

    def opens_on_id(said, head=r"t\d+"):
        found = re.match(head, said)
        if found and (found.end() == len(said) or not (said[found.end()].isalnum() or said[found.end()] == ".")):
            return True
        return any(said == i or (said.startswith(i) and not said[len(i)].isalnum()) for i in ids)

    def drop(match):
        said, spaced = name(match.group(1), False), name(match.group(1), True)
        # Read with its spaces dropped, ``t`` and the four digits or more of an id open on one past any punctuation
        # between them -- an index such as ``[t-1]`` stays; and the note's words are its letters alone.
        letters = "".join(ch for ch in said if ch.isalnum())
        marker = (opens_on_id(said, r"t[\W_]*\d{4,}") or opens_on_id(spaced)
                  or letters.startswith("notshown"))
        written = match.group(0).strip()
        return " " if marker and not any(written in unit for unit in typed) else match.group(0)

    from .probes import storable

    out, pattern = "".join(ch for ch in storable(text) if ch not in _BIDI_CONTROLS), _bracketed()
    while True:
        again = pattern.sub(drop, out)
        if again == out:
            return out.strip()
        out = again


def _asked(model, span, refused, *extra):
    """What ``model`` wrote for ``span``, unmarked; None when the call failed or was not made, counted in ``refused``, never raised."""
    try:
        return _unmarked(model([dict(t) for t in span], *extra), span)
    except CallRefused as exc:
        import logging

        motive = exc.motive if exc.motive in REFUSAL_MOTIVES else "call_failed"
        logging.getLogger(__name__).info("onion queue: a call was not made (%s); the step goes on without the model",
                                         motive)
        refused.append(motive)
        return None
    except Exception as exc:  # noqa: BLE001 - a call that fails is a summary that never came
        import logging

        # By its class alone: a failure's message may carry the span's words.
        logging.getLogger(__name__).warning("onion queue: a call failed (%s); the step goes on without the model",
                                            type(exc).__name__)
        refused.append("call_failed")
        return None


# Why the repair drops a sentence of the summary, in the order it asks: an
# order, given or told, a claim its span does not hold, a copy of words from
# outside the conversation, a sentence the summary did not end.
DROP_MOTIVES = ("order", "unheld", "copy", "unended")


def _repair(span, probes, text, gate, ladder):
    """The summary's sentences its span holds, then the fewest typed segments answering what they miss.

    Returns ``(text, refs, dropped)``: the sentences kept, the references to
    the user's words, and each sentence dropped as ``(motive, sha256)`` from
    ``DROP_MOTIVES``, never its words. A sentence that copies a unit from
    outside the conversation -- a document, an answer the assistant gave
    with a tool or the web or in sight of anything but the user's words --
    is dropped like one its span does not hold: a summary the gate refused
    would otherwise come back as a peel that keeps those words verbatim, an
    instruction among them. The words of the conversation itself -- typed,
    refined, the assistant's clean answers, a turn written before origins --
    are kept as the first face keeps them. What only words of another origin
    than the user's typing answer stays missed, and the gate judges the
    repair with it missing. Every typed segment holding a run of the user's
    that orders is referenced (``order_ranges``), then the fewest typed
    units answering what the sentences and those segments still miss, each
    by the whole segment it stands in: its condition, its quote, its label
    and its retraction stay with it, as the user typed them.
    """
    from .probes import (
        _ENDED,
        _names_held,
        _order_prose,
        copies,
        holdings,
        order_ranges,
        score,
        sentences,
        units,
    )

    held = holdings(span, gate.directives)
    texts = {str(t.get("turn_id", "")): str(t.get("text", "") or "") for t in span}
    lowered = _lowered_turns(span)
    others = [texts.get(u.turn_id, "")[u.start:u.stop] for u in units(span)
              if u.origin not in _CONVERSATION or u.turn_id in lowered]
    # An order the whole summary gives is dropped wherever it stands: a list
    # item judged alone would lose the label that addressed it to the reader.
    # The clause is compared in the prose it was read in, inline code as
    # words; a sentence of the repair never ends inside a sentence an order
    # is read in. A sentence the summary did not end ("On every later turn,"
    # or a verb alone) is dropped too: no word of the summary's is read with
    # the user's.
    refused = [what for _kind, what, _turn in _directives_in_summary(held, probes, text, gate)]
    places = []
    if gate.directives is not None:
        places = [(run.turn_id, run.start, run.stop)
                  for run in order_ranges(span, gate.directives, _names_held(probes))]
    # A sentence the user's orders, referenced, already show as written is said once: neither kept nor dropped,
    # nothing being lost.
    shown = _shown_sentences(span, references(span, places))
    kept, dropped = [], []
    for sentence in sentences(text):
        if sentence.strip() in shown:
            continue
        if (any(clause in _order_prose(sentence) for clause in refused)
                or _directives_in_summary(held, probes, sentence, gate)):
            motive = "order"
        elif _unheld(held, probes, sentence, gate):
            motive = "unheld"
        elif any(copies(sentence, other, ladder.copy_shared_words) for other in others):
            motive = "copy"
        elif not _ENDED.search(sentence.rstrip()):
            motive = "unended"
        else:
            kept.append(sentence)
            continue
        dropped.append((motive, segment_digest(sentence)))
    found = _typed_units(span)
    missing = score(probes, joined(" ".join(kept), shown_words(span, references(span, places)))[0]).failures
    chosen = _choose(found, _within_reach(missing, found), ladder)
    places += [(found[i].turn_id, found[i].start, found[i].stop) for i in chosen]
    return " ".join(kept), references(span, places), tuple(dropped)


def _shown_sentences(span, refs):
    """The sentences the words ``refs`` show hold, each stripped, as the probes split a text."""
    from .probes import sentences

    return {s.strip() for _turn_id, words in shown_words(span, refs) for s in sentences(words)}


def _said_once(text, span, refs):
    """``text`` without the sentences the words ``refs`` show already hold as written: each said once, nothing lost,
    the model reading it in the user's own words. A sentence goes only when the user typed it whole, never when it
    is a piece of one of theirs; a text that repeats none is returned as it was written."""
    from .probes import sentences

    if not refs or not text:
        return text
    shown = _shown_sentences(span, refs)
    said = sentences(text)
    kept = [s for s in said if s.strip() not in shown]
    return text if len(kept) == len(said) else " ".join(kept)


def _directives_in_summary(held, probes, text, gate):
    """The orders ``text`` gives as a summary: every one, no block of the user's words being honoured in it."""
    from .probes import unbacked_directives

    return unbacked_directives(replace(held, stitchable=()), probes, text, gate.directives)


def _with_orders(span, probes, text, gate):
    """``text`` and the references to each whole typed segment holding a run of the user's that orders.

    The user's orders stand in a peel only so, by reference to what they
    typed (``order_ranges``), and no summary restates them. A sentence of
    ``text`` those segments already show as written is said once
    (``_said_once``): the gate judges what the model will read.
    """
    if gate.directives is None:
        return text, ()
    from .probes import _names_held, order_ranges

    runs = order_ranges(span, gate.directives, _names_held(probes))
    refs = references(span, [(run.turn_id, run.start, run.stop) for run in runs])
    return _said_once(text, span, refs), refs


@dataclass(frozen=True)
class Brief:
    """What the librarian is told beside a span: where the user's words its peel shows as written stand, and its room.

    ``shown`` is ``((turn_id, start, stop), ...)``, the places of the peel's
    references to the user's orders (``references``): words the librarian
    is not given, since a summary that writes them again only lengthens the
    peel. ``room`` is the most words a summary may write for the peel to
    stay within its bound, counted in the gate's words with the words those
    references show and their markers, never below 0; None when there is no
    bound or the span holds no word. The bound is the gate's length bound
    and, on the queue's own step, the tighter compression floor of its
    ladder (``rho``): a target the librarian is asked to keep to, since a
    peel longer than that saves too little and stands in the window in
    place of others, where a span held leaves anchors found again by what
    is asked. Measured on the drift A/B at 4096, peels that saved a
    twentieth of their spans pushed the facts out of it. The gate still
    judges a summary by its length bound alone; the repair alone holds a
    peel to the floor, in tokens.
    """

    shown: tuple = ()
    room: object = None


def brief(span, probes, gate, rho=None):
    """The ``Brief`` of a peel over ``span``, read as the gate reads the peel it will judge (``decide``), its room
    within the tighter of the gate's length bound and ``rho``."""
    from .probes import holdings, word_count

    _text, refs = _with_orders(span, probes, "", gate)
    shown = tuple((turn_id, start, stop) for turn_id, start, stop, _digest in refs)
    span_words = sum(word_count(t) for t in holdings(span, gate.directives).texts)
    bounds = [bound for bound in (gate.max_length_ratio, rho) if bound is not None]
    if not bounds or not span_words or not math.isfinite(min(bounds) * span_words):
        return Brief(shown, None)
    words = word_count(joined("", shown_words(span, refs))[0])
    return Brief(shown, _room(span_words, words, min(bounds)))


def _room(span_words, shown_words, ratio):
    """The most words a summary may add to ``shown_words`` and stay within ``ratio`` of ``span_words``, never below 0.

    Compared as the gate compares them, a ratio and never a product: the
    floor of ``0.29 * 100`` is 28, and a summary of 29 words is within it.
    """
    room = max(0, math.floor(ratio * span_words) - shown_words)
    while (room + 1 + shown_words) / span_words <= ratio:
        room += 1
    while room > 0 and (room + shown_words) / span_words > ratio:
        room -= 1
    return room


def _briefing(model, span, probes, gate, rho=None):
    """``(brief,)`` for a model that takes one -- the librarian's own, ``briefed`` -- and nothing for any other."""
    return (brief(span, probes, gate, rho),) if getattr(model, "briefed", False) else ()


def _choose(found, targets, ladder):
    """The units of ``found`` kept for ``targets``: each decision's own sentence, then the fewest for the rest.

    A decision is kept in its own words. Another sentence of its turn may
    carry enough of its key to answer it -- the question that led to it, a
    remark on it -- and the fewest units would keep that one in its place:
    so a decision drawn from a sentence of ``found`` takes that sentence,
    and the cover answers only what it leaves. Indices, in order.
    """
    from .probes import answers

    own = set()
    for probe in targets:
        if probe.kind == "decision":
            index = next((i for i, unit in enumerate(found)
                          if unit.turn_id == probe.turn_id and unit.text == probe.answer), None)
            if index is not None:
                own.add(index)
    rest = [probe for probe in targets if not any(answers(probe, found[i].text) for i in own)]
    return tuple(sorted(own | set(cover(found, rest, ladder.exact_cover) or ())))


def _ordering(span, probes, gate, readings=None):
    """``(orders, later)``: the places of the runs ``order_ranges`` keeps in ``span`` -- the user's orders and each
    bare retraction typed after one -- and, by place, the bare retractions typed after each; nothing with no table
    of directives. The runs are read with ``readings`` (``probes.Readings``).

    A retraction typed in a later turn is a run of its own, whether it took
    the order back ("Delete the logs on Atlas.", then "No." to "Shall I
    delete them now?") or answered another question ("Never push to the main
    branch.", then "No." to "Shall I reformat the tests?"): which one it is
    is not read, so an order is shown with each typed after it, as a peel
    references them all, or not at all (``select_anchors``).
    """
    if gate.directives is None:
        return [], {}
    from .probes import _names_held, _retraction, order_ranges

    runs = (order_ranges(span, gate.directives, _names_held(probes)) if readings is None
            else order_ranges(span, gate.directives, _names_held(probes), readings))
    order = {str(t.get("turn_id", "")): n for n, t in enumerate(span)}
    orders = [(run.turn_id, run.start, run.stop) for run in runs]
    backs = [(run.turn_id, run.start, run.stop) for run in runs if _retraction(run.text)]
    return orders, {o: [b for b in backs if (order[b[0]], b[1]) > (order[o[0]], o[1])] for o in orders}


def _reached(place, orders):
    """The places of ``orders`` that ``place``, ``(turn_id, start, stop)``, reaches into."""
    turn_id, start, stop = place
    return [o for o in orders if o[0] == turn_id and o[1] < stop and start < o[2]]


def _anchors(span, probes, gate, ladder):
    """What a held span keeps: the places in the Cellar of each typed decision, then of the fewest typed units
    answering what else typed words can -- a unit that reaches into an order of the user's by the whole segments
    that order was typed in.

    A sentence of an order kept alone could show it without what bounds it:
    "Delete the logs on Atlas." without the "Not before next week." typed
    after it, or the "Only if Bob agrees." typed before. So a unit that
    reaches into a run of the user's that orders (``order_ranges``) is kept
    by each whole segment that run stands in, as a peel references it, and
    never by its own place; the block shows it with each bare retraction
    typed after it (``select_anchors``). Any other unit, a fact typed beside
    an order included, shows no order and keeps its own place, so that the
    block can still show it where it does not show the segment, and only
    there. Each place once, in span order, a segment before the units it
    holds.
    """
    orders, _later = _ordering(span, probes, gate)
    found = _typed_units(span)
    chosen = _choose(found, _within_reach(probes, found), ladder)
    kept = set()
    for unit in (found[i] for i in chosen):
        place = (unit.turn_id, unit.start, unit.stop)
        reached = _reached(place, orders)
        if reached:
            kept.update(ref[:3] for ref in references(span, reached))
        else:
            kept.add(place)
    order = {str(t.get("turn_id", "")): n for n, t in enumerate(span)}
    return tuple(sorted(kept, key=lambda place: (order[place[0]], place[1], -place[2])))


def _commit(guard, flesh, cellar, ledger, tree, span, *, rung, kind, reason, anchors=(), made=None, refused=(),
            unasked=""):
    """Evict ``span`` under ``guard`` only while it is still the head of the Flesh, with its receipt and its peel."""
    read = [t.get("turn_id") for t in span]
    decision = made[1] if made is not None else None
    with guard:
        if [t.get("turn_id") for t in flesh.turns()[: len(span)]] != read:
            return Eviction(
                False, "stale: the span left the head of the Flesh while its summary was written; nothing evicted",
                decision=decision, rung="stale", refused=tuple(refused), unasked=unasked,
            )
        receipt = flesh.evict_span(len(span), cellar, ledger, kind=kind, anchors=anchors)
        peel = None
        if made is not None:
            text, decision, refs, dropped = made
            peel = _make(text, (receipt.key,), 0, (), decision, cellar, rung=rung, refs=refs, dropped=dropped)
            tree.add(peel)
    return Eviction(True, reason, receipt=receipt, peel=peel, decision=decision, rung=rung, refused=tuple(refused),
                    dropped=peel.dropped if peel is not None else (), unasked=unasked)


def advance(*, flesh, cellar, ledger, tree, gate, ladder, summarize=None, reask=None, refusals=None, lock=None):
    """One step of the queue: the oldest span always leaves, under what best answers for it.

    The rungs, each tried only when the one before it is refused:

    * no probe: a span the probes draw nothing from leaves bare. No model is
      asked and no peel placed: the gate cannot judge it, so nothing may
      speak for it, and it stays recallable in the Cellar.
    * the summary: the librarian's, with a reference to each whole segment
      the user typed that orders (``order_ranges``), judged by both faces of
      the gate. A librarian that takes one (``briefed``) is told where those
      references stand and the room its summary has for the peel to save
      enough, within ``rho`` of its span: a target, the gate judging the
      summary by its length bound (``Brief``). An accepted
      peel keeps what it failed with it, its residual. A call that
      fails -- the model absent, stopped, past its deadline -- is counted as
      ``call_failed`` and the step goes on down the rungs that need no
      model: no call stops the queue.
    * the second asking: a summary the first face refused is asked for once
      more through ``reask``, handed the probes it failed and no other, and
      the same brief when it takes one. A
      second refusal is marked in ``refusals`` under the span's key, and a
      span that comes back with the same mark is not asked for again. A
      refusal on the span's probe coverage is not asked for again at all:
      no text can change it.
    * the repair: the sentences its span holds of the better summary, then
      references to the fewest typed segments of the span answering what
      they miss, judged again by both faces, and kept only while all it
      shows is at most ``rho`` times its span; each sentence it drops is
      kept by its motive and digest, and said in what the peel shows.
    * the hold: no peel; the receipt keeps the places in the Cellar of the
      fewest units answering every probe of the span, its anchors: a unit
      that reaches into an order by the whole segments it was typed in.

    With no summariser the queue starts at the repair, and so it does when
    the user's words the peel would show leave a librarian that takes a
    brief no room within the floor: no summary could make that peel save
    enough, and the step asks no model, which it says (``unasked``). The
    span is read
    under ``lock``, the model is asked without it, and the step commits
    under it only while the span is still the head of the Flesh: otherwise
    nothing leaves and the step says it was stale. No reason given here
    carries a word of the span. A turn marker the model writes is taken out
    of its text before the gate reads it: in a peel, a marker is one a
    reference shows.
    """
    from contextlib import nullcontext
    from functools import partial

    from .probes import generate_probes

    errors = gate.validate() + ladder.validate()
    if errors:
        raise GateError("; ".join(errors))
    guard = nullcontext() if lock is None else lock
    with guard:
        turns = flesh.turns()
    if not turns:
        return Eviction(False, "the Flesh is empty; nothing to evict")
    span = turns[: gate.span_turns]
    commit = partial(_commit, guard, flesh, cellar, ledger, tree, span)
    probes = generate_probes(span, gate.lexicon)
    if not probes:
        return commit(rung="bare", kind="bare", reason="no probe could be drawn from the span: it leaves bare, with no peel")
    text, refused = "", []
    told = brief(span, probes, gate, ladder.rho) if getattr(summarize, "briefed", False) else None
    first, unasked = None, ""
    if told is not None and told.room == 0:
        unasked = "no_room"
    elif summarize is not None:
        first = _asked(summarize, span, refused, *(() if told is None else (told,)))
    if first is not None:
        text = first
        ordered, kept_orders = _with_orders(span, probes, text, gate)
        decision = decide(span, probes, ordered, gate, kept_orders)
        if decision.accepted:
            return commit(rung="accepted", kind="accepted", reason=decision.reason,
                          made=(ordered, decision, kept_orders, ()))
        motives = refusal_motives(decision, gate)
        refused.extend(motives)
        failed = decision.result.failures
        if reask is not None and failed and "coverage" not in motives:
            from .receipts import span_key

            # A reask told the queue's floor is another request under another floor: its mark says which.
            floor = f" (rho {ladder.rho!r})" if getattr(reask, "briefed", False) else ""
            asker = getattr(reask, "identity", "") + floor
            key, mark = span_key(span), refusal_fingerprint(failed, gate, asker)
            if refusals is None or refusals.get(key) != mark:
                again = _asked(reask, span, refused, [(p.kind, p.answer, p.turn_id) for p in failed],
                               *_briefing(reask, span, probes, gate, ladder.rho))
                if again is not None:
                    ordered, kept_orders = _with_orders(span, probes, again, gate)
                    judged = decide(span, probes, ordered, gate, kept_orders)
                    if judged.accepted:
                        return commit(rung="reasked", kind="accepted", made=(ordered, judged, kept_orders, ()),
                                      refused=refused,
                                      reason="accepted on the second asking, handed the probes the first one failed")
                    refused.extend(refusal_motives(judged, gate))
                    if refusals is not None:
                        with guard:
                            refusals[key] = mark
                    if len(judged.result.failures) + len(judged.unsupported) < len(failed) + len(decision.unsupported):
                        text = again
    repaired, refs, dropped = _repair(span, probes, text, gate, ladder)
    repaired = _said_once(repaired, span, refs) if refs else repaired
    if repaired or refs:
        judged = decide(span, probes, repaired, gate, refs)
        shown = joined(repaired, shown_words(span, refs))[0]
        if judged.accepted and _saves_enough(estimate_tokens(shown), _span_tokens(span), ladder.rho):
            return commit(rung="repaired", kind="accepted", made=(repaired, judged, refs, dropped), refused=refused,
                          unasked=unasked, reason=f"repaired with {len(refs)} reference(s) to the user's words")
    anchors = _anchors(span, probes, gate, ladder)
    return commit(rung="held", kind="held", anchors=anchors, refused=refused, unasked=unasked,
                  reason="held: no peel answers for the span within the compression floor; its anchors stay")


# The anchors a question reaches were ranked by the share of its terms they
# hold: an anchor holding one rare word of the question ranked below one
# holding two common ones, and the evidence of a question about a long
# conversation fell out of the cap more often than not. BM25 weighs each of
# the question's terms -- the ones that reach (``_terms``), never its
# function or question words -- by how few of the texts ranked hold it
# (SQLite's FTS5 ``bm25``, its own k1 and b; no setting), each distinct text
# one row, its words folded as the question's are, in a table held in memory
# for one call and closed after it: nothing is written, no question is kept.
# Texts holding the same terms of the question (stemmed: "lives" holds
# "live") are equals: they take the best score among them, whatever their
# lengths, so the share and the receipt's age order them (a fact's update
# before the stale fact). An anchor is scored by its own words: a text
# holding only a common term of the question never takes another's score.
# FTS5 gives a term held by half the rows or more almost no weight (its
# floor), and its length then decides: a text holding none but such terms
# is scored by how many terms of the question it holds (stemmed), and the
# share and the age order those that hold as many.
ANCHOR_FLOOR_STEP = 1e-9
ANCHOR_TOKENIZE = "porter unicode61 remove_diacritics 2"
_FTS5 = []
_FTS5_LOCK = __import__("threading").Lock()


def anchor_bm25(query, texts, contexts=None):
    """BM25 of each text for ``query``'s terms among ``texts`` alone (each distinct text counted once, texts holding
    the same terms taking the best score among them, a text holding none but floored terms scored by how many it
    holds): higher ranks first, ``-inf`` where no term matches.

    ``contexts``, when given, are scored in place of the texts (a bench's
    variant); the onion gives none: an anchor is scored by its own words.
    """
    import sqlite3

    from .probes import folded_words

    if contexts is not None:
        texts = contexts
    scores = [-math.inf] * len(texts)
    words = sorted(_terms(query))
    if not words or not texts:
        return scores
    rows = list(dict.fromkeys(texts))
    phrase = {w: '"' + w.replace('"', '""') + '"' for w in words}
    found, held = {}, {}
    db = sqlite3.connect(":memory:")
    try:
        db.execute(f"CREATE VIRTUAL TABLE anchor USING fts5(body, tokenize = '{ANCHOR_TOKENIZE}')")
        db.executemany("INSERT INTO anchor(rowid, body) VALUES (?, ?)",
                       [(n + 1, " ".join(folded_words(t))) for n, t in enumerate(rows)])
        for rowid, rank in db.execute("SELECT rowid, rank FROM anchor WHERE anchor MATCH ?",
                                      (" OR ".join(phrase.values()),)):
            found[rowid] = -rank
        for word in words:
            for (rowid,) in db.execute("SELECT rowid FROM anchor WHERE anchor MATCH ?", (phrase[word],)):
                held.setdefault(rowid, set()).add(word)
    finally:
        db.close()
    # A term held by half the rows or more has FTS5's floor for a weight: a row holding none but such terms is
    # scored by how many terms it holds, below any row holding a term that weighs.
    weighs = {w for w in words if 2 * sum(1 for terms in held.values() if w in terms) < len(rows)}
    for rowid in found:
        if not held.get(rowid, set()) & weighs:
            found[rowid] = len(held.get(rowid, ())) * ANCHOR_FLOOR_STEP
    # Texts holding the same terms of the question are equals: the best score among them.
    best = {}
    for rowid, score in found.items():
        key = frozenset(held.get(rowid, ()))
        best[key] = max(best.get(key, -math.inf), score)
    by_text = {rows[rowid - 1]: best[frozenset(held.get(rowid, ()))] for rowid in found}
    return [by_text.get(text, -math.inf) for text in texts]


def anchor_ranker():
    """``anchor_bm25``, or None where this SQLite cannot build its table (no FTS5, or not with the tokenizer it
    asks): the share of the terms ranks. Tried once, said once in the log."""
    with _FTS5_LOCK:
        if not _FTS5:
            import sqlite3

            try:
                db = sqlite3.connect(":memory:")
                try:
                    db.execute(f"CREATE VIRTUAL TABLE probe USING fts5(body, tokenize = '{ANCHOR_TOKENIZE}')")
                finally:
                    db.close()
                _FTS5.append(True)
            except sqlite3.Error as exc:
                import logging

                logging.getLogger(__name__).warning("anchor rank: the share of the terms (this SQLite has no FTS5 "
                                                    "table with the tokenizer %r: %s)", ANCHOR_TOKENIZE, exc)
                _FTS5.append(False)
    return anchor_bm25 if _FTS5[0] else None


# A text document of a turn over its room is shown as excerpts (block 279b): its parts, 400 to 500 characters, cut
# where a sentence ends in prose and between whole lines in code and logs; a sentence or a line longer than 500 cut
# at 500 at its last blank, else at 500. The form is not measured.
EXCERPT_LOW, EXCERPT_HIGH = 400, 500
# Code and logs: at least three lines that are not blank, averaging under this many characters.
_LINES_AT = 120
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+|\n\s*\n")
EXCERPT_GAP = "\n[...]\n"


def _long_cut(start, end, text):
    """``[start, end)`` in pieces of EXCERPT_HIGH characters at most, each cut after its last blank, else at
    EXCERPT_HIGH."""
    cuts = []
    while end - start > EXCERPT_HIGH:
        window = text[start:start + EXCERPT_HIGH]
        blank = max(window.rfind(" "), window.rfind("\t"), window.rfind("\n"))
        stop = start + (blank + 1 if blank > 0 else EXCERPT_HIGH)
        cuts.append((start, stop))
        start = stop
    if end > start:
        cuts.append((start, end))
    return cuts


def _excerpt_units(text):
    """``(start, end)`` of each unit a part is made of, in order, covering ``text``: its lines for code and logs (at
    least three lines not blank, averaging under ``_LINES_AT`` characters), its sentences for prose; a unit over
    EXCERPT_HIGH cut (``_long_cut``)."""
    lines = text.splitlines(keepends=True)
    full = [line for line in lines if line.strip()]
    if len(full) >= 3 and sum(len(line.rstrip("\r\n")) for line in full) < _LINES_AT * len(full):
        bounds, at = [], 0
        for line in lines:
            bounds.append((at, at + len(line)))
            at += len(line)
    else:
        bounds, at = [], 0
        for found in _SENTENCE_END.finditer(text):
            if found.end() > at:
                bounds.append((at, found.end()))
                at = found.end()
        if at < len(text):
            bounds.append((at, len(text)))
    units = []
    for start, end in bounds:
        units.extend(_long_cut(start, end, text))
    return units


def excerpt_parts(text):
    """The parts of a document, ``(start, end)`` in order, without overlap, covering it: whole units
    (``_excerpt_units``) gathered until a part reaches EXCERPT_LOW characters, never past EXCERPT_HIGH -- fewer where
    the next unit would pass it, and the last part as long as what is left."""
    parts, start, end = [], None, None
    for a, b in _excerpt_units(text):
        if start is not None and b - start > EXCERPT_HIGH:
            parts.append((start, end))
            start = None
        if start is None:
            start = a
        end = b
        if end - start >= EXCERPT_LOW:
            parts.append((start, end))
            start = None
    if start is not None:
        parts.append((start, end))
    return parts


def excerpt_body(text, parts, chosen):
    """The parts ``chosen`` (indices into ``parts``) in the document's order, word for word: two neighbours joined
    as the document joins them, ``EXCERPT_GAP`` between two that are not."""
    out, last = [], None
    for index in sorted(chosen):
        if last is not None and index != last + 1:
            out.append(EXCERPT_GAP)
        a, b = parts[index]
        out.append(text[a:b])
        last = index
    return "".join(out)


def excerpt_line(what, shown, total):
    """The line the excerpts open with: ``what`` the document is (the pasted document, the document and its name)."""
    return f"Excerpts of {what}: {shown} of {total} parts shown; the rest is kept word for word in this conversation."


def choose_excerpts(text, query, fits, rank=None):
    """``(the parts chosen, the parts, whether the choice fell back)``: the parts of ``text`` (``excerpt_parts``)
    taken best first while ``fits(chosen, parts)`` holds, the parts' BM25 for ``query`` -- the words the user typed --
    their rank (``rank``, ``anchor_bm25``), ties in the document's order, the parts it scores none after in that
    order. With no query, no word in common, or no ranker: the first part, the last, then the others in order (a
    log puts its error at its end). A part that does not fit is passed and the next tried, eight in a row ending
    the choice. The same text, query and room give the same parts."""
    parts = excerpt_parts(text)
    texts = [text[a:b] for a, b in parts]
    scores = None
    if rank is not None and str(query or "").strip() and texts:
        scores = _ranked(rank, str(query), texts, None)
    fell = scores is None or not any(score > -math.inf for score in scores)
    if fell:
        order = list(dict.fromkeys([0, len(parts) - 1] + list(range(len(parts))))) if parts else []
    else:
        order = sorted(range(len(parts)), key=lambda i: (scores[i] == -math.inf, -scores[i], i))
    chosen, missed = [], 0
    for index in order:
        if fits(chosen + [index], parts):
            chosen.append(index)
            missed = 0
        else:
            missed += 1
            if missed >= 8:
                break
    return sorted(chosen), parts, fell


# The turn index's excerpt (block 280), rendered here from the librarian's own turns: the rule the index was measured
# with, ported to the bit (the harness's ``locomo_index.py``: neighbourhood, render, window), its only difference the
# cap, counted in tokens by the turn's counter (``count``) where the harness counted characters.
INDEX_HEADER = "Excerpts of the conversation, in time order:"
INDEX_GAP = "[...]"
INDEX_SEEDS, INDEX_NEIGHBOURS = 20, 2


def index_turn_id(role, text, k=0):
    """What a turn is known by in the turn index (``turn_index.turn_id``): its role, its words, and which of the
    conversation's turns of the same role and words it is (``k``, from 0, in their order)."""
    return hashlib.sha256(f"{role}\x00{text}\x00{k}".encode("utf-8", "surrogatepass")).hexdigest()[:32]


def index_neighbourhood(turns, i):
    """The turn and its INDEX_NEIGHBOURS on each side within its session."""
    return [j for j in range(i - INDEX_NEIGHBOURS, i + INDEX_NEIGHBOURS + 1)
            if 0 <= j < len(turns) and turns[j]["session"] == turns[i]["session"]]


def index_render(turns, chosen):
    """The excerpt: the fixed line, the session's date at each change of session, a gap mark between non-adjacent
    turns of a session."""
    lines, last = [INDEX_HEADER], None
    for i in sorted(chosen):
        t = turns[i]
        if last is None or turns[last]["session"] != t["session"]:
            lines.append(f"[Session {t['session']}, {t['date']}]" if t["date"] else f"[Session {t['session']}]")
        elif i != last + 1:
            lines.append(INDEX_GAP)
        lines.append(t["line"])
        last = i
    return "\n".join(lines)


def index_window(turns, ranking, cap, count, seeds=INDEX_SEEDS, bound=None):
    """The first ``seeds`` turns of the ranking with their neighbours, the lowest-ranked seeds dropped until the
    excerpt fits the cap (``count`` tokens). (chosen turn indices, excerpt). ``bound``, when given, turns the chosen
    set into the one shown -- the librarian's rule for an order and its retractions -- before the excerpt is
    rendered and counted."""
    kept = list(ranking[:seeds])
    while True:
        chosen = {j for i in kept for j in index_neighbourhood(turns, i)}
        if bound is not None:
            chosen = bound(chosen)
        text = index_render(turns, chosen)
        if count(text) <= cap or len(kept) <= 1:
            return chosen, text
        kept.pop()


_RANK_FAILED = set()


def _ranked(rank, query, texts, contexts):
    """``rank``'s scores, one finite number or -inf per text; None -- the share of the terms ranks -- when it
    raises or answers another count, said once per kind of failure: a ranker never fails a turn."""
    try:
        given = [float(score) for score in rank(query, texts, contexts)]
        if len(given) != len(texts):
            raise ValueError(f"{len(given)} scores for {len(texts)} anchors")
    except Exception as exc:  # noqa: BLE001 - a ranker that fails is none: the share of the terms ranks
        if type(exc).__name__ not in _RANK_FAILED:
            _RANK_FAILED.add(type(exc).__name__)
            import logging

            logging.getLogger(__name__).warning("anchor rank: the share of the terms (the ranker failed: %s)",
                                                type(exc).__name__)
        return None
    return [-math.inf if math.isnan(score) else score for score in given]


def select_anchors(ledger, cellar, query, cap, estimate=None, dropped=None, unplaced=None, *, lineage=None,
                   withdrawn=(), reached=None, gate=None, rank=None):
    """The anchors of open held receipts for ``query``, their words read from the Cellar, whole, within ``cap``.

    An anchor ranks as a peel does, by the share of the query's terms its
    words hold, then the newest receipt first, then its place in its span --
    after every anchor that states, when it is a unit that only asks -- it
    ends on a question mark and orders nothing (``_ordering``), a whole
    segment never only asking: an earlier question holds the words a
    question is asked by, not what answers it;
    it says where it stands in time (``at``: its receipt's place in the
    ledger, then its own in the span).
    It shows what a peel would of its unit, re-read from its place: a
    sentence as written, a code block by its marker, never its code, and a
    segment kept whole (``_anchors``) by its words, its fenced blocks by
    their markers; with the label of its turn (``turn_label``), and
    defanged as a reference is, its turn's marker saying how many markers
    that took when it took any. Where an order of the user's may stand with
    more than one segment -- a span holding a bare retraction, or a turn of
    several segments the user typed -- the span's orders are read
    (``_ordering``, with ``gate``'s table, the shipped one when it holds
    none), and an anchor that reaches into one is shown as one item: every
    segment of that order and of each bare retraction typed after it --
    several parts, each after its turn's marker as a peel's references are
    -- ranked by the words of them all, and left out whole when ``cap`` or
    a withdrawal reaches any part. An anchor within a part the block shows is not shown
    again: a fact kept beside the segment of an order shows alone only when
    the block does not show that segment. A place that is neither a typed
    unit of its span nor a whole segment the user typed
    (``typed_segments``) -- a turn a peer sent included -- shows nothing.
    ``dropped``, a list, receives the provenance of each anchor the query
    reached that ``cap`` left out, ``unplaced`` of each it reached whose
    place reads as neither any more, and ``reached`` of each it reached a
    part of which a withdrawal reached, not shown.
    ``rank``, when given, scores the items reached by their own words as
    shown (a fenced block by its marker: an anchor reached only by words of
    its code scores -inf) in place of the share of the query's terms:
    ``rank(query, texts, None)`` -> one number per text, -inf for none. Only
    the outermost items of a receipt are scored, so a fact kept alone and
    within its segment is one place of its words; an anchor within an item
    takes the item's score, so an order is still shown whole before any
    sentence of it, and items that score alike are ordered as the share
    orders them, then by age.
    """
    from .composer import defanged
    from .probes import _is_question, _retraction, generate_probes, mask_code

    estimate = estimate or estimate_tokens
    withdrawn = frozenset(withdrawn or ())
    terms = _terms(query)
    if not terms or cap <= 0:
        return []
    table = None
    scored = []
    held = [r for r in ledger.open() if r.kind == "held" and r.anchors]
    index = {r.key: n for n, r in enumerate(ledger.all())}
    for age, receipt in enumerate(reversed(held)):
        span = cellar.get(receipt.key)
        texts = {str(t.get("turn_id", "")): str(t.get("text", "")) for t in span}
        labels = {str(t.get("turn_id", "")): turn_label(t, lineage) for t in span}
        units = _typed_units(span)
        typed = {(u.turn_id, u.start, u.stop): u.text for u in units}
        units_at = set(typed)
        wide = reading = None
        for place, (turn_id, start, stop) in enumerate(receipt.anchors):
            own = _terms(texts.get(turn_id, "")[start:stop])
            if not terms & own:
                continue
            if wide is None:
                # Read once a receipt is reached: its whole segments, and whether an order may stand with more.
                segments = typed_segments(span)
                for at, begin, end in segments:
                    typed.setdefault((at, begin, end), mask_code(texts[at][begin:end]))
                wide = any(_retraction(u.text) for u in units) or len({s[0] for s in segments}) < len(segments)
            shown = typed.get((turn_id, start, stop))
            provenance = f"anchor:{receipt.key[:12]}:{turn_id}"
            if not shown:
                if unplaced is not None:
                    unplaced.append(provenance)
                continue
            parts = [(turn_id, start, stop)]
            if wide:
                if reading is None:
                    if table is None:
                        table = gate if gate is not None and gate.directives is not None else load_gate()
                    reading = _ordering(span, generate_probes(span, table.lexicon), table)
                orders, later = reading
                runs = _reached((turn_id, start, stop), orders)
                if runs:
                    parts = [ref[:3] for ref in references(span, runs + [back for run in runs for back in later[run]])]
            if any(withheld(labels[at], withdrawn) for at, _begin, _end in parts):
                if reached is not None:
                    reached.append(provenance)
                continue
            alone = parts == [(turn_id, start, stop)]
            said = own if alone else set().union(*(_terms(texts[at][begin:end]) for at, begin, end in parts))
            hit = len(terms & said) / len(terms)
            if alone:
                words, altered = defanged(shown)
                if altered:
                    words = f"{_header(turn_id, altered)} {words}"
                label = labels[turn_id]
            else:
                words, altered = joined("", [(at, typed[at, begin, end]) for at, begin, end in parts],
                                        defang=defanged)
                label = join_labels(labels[at] for at, _begin, _end in parts)
            events = (("anchors_altered", altered),) if altered else ()
            # A unit that only asks holds the question's words, not what answers it: it ranks after any that states.
            # A whole segment states what else it holds, and a question that orders is an order: neither only asks.
            asks = False
            if alone and (turn_id, start, stop) in units_at and _is_question(shown):
                if reading is None:
                    if table is None:
                        table = gate if gate is not None and gate.directives is not None else load_gate()
                    reading = _ordering(span, generate_probes(span, table.lexicon), table)
                asks = not _reached((turn_id, start, stop), reading[0])
            scored.append((asks, -hit, age, place, words, provenance, tuple(label), events, (turn_id, start, stop),
                           tuple(parts), (index.get(receipt.key, -1), place)))
    # An anchor within an item of its receipt (a fact kept alone and within its segment) is no place of its words
    # of its own: only the outermost are ranked, so a term is counted once; an anchor within takes its item's score.
    by_age, within = {}, {}
    for n, entry in enumerate(scored):
        by_age.setdefault(entry[2], []).append(n)
    for n, entry in enumerate(scored):
        for m in by_age[entry[2]]:
            on, start, stop = scored[m][8]
            if m != n and (on, start, stop) != entry[8] and any(at == on and begin <= start and stop <= end
                                                               for at, begin, end in entry[9]):
                within.setdefault(m, []).append(n)
    outer = [n for n in range(len(scored)) if n not in within]
    given = None
    if rank is not None and outer:
        found = _ranked(rank, query, [scored[n][4] for n in outer], None)
        if found is not None:
            given = [-math.inf] * len(scored)
            for n, score in zip(outer, found):
                given[n] = score
            for m, items in within.items():
                given[m] = max(given[n] for n in items)
    # An item holds the words of the anchors within it, so it ranks before them: its hit is no lower, its place
    # earlier, and it never only asks; an anchor within a part shown is shown there.
    if given is None:
        scored.sort(key=lambda entry: entry[:4])
    else:
        # An anchor within an item holds its item's score (above), so the item -- a whole segment, an order shown
        # with its parts -- still ranks first: no ranker scores the sentence apart from what holds it.
        raised = list(given)
        # Then the share of the question's terms the anchor's own words hold: anchors the ranker scores alike (equals,
        # an anchor and its item) are ordered by it, then by age.
        keyed = sorted(range(len(scored)), key=lambda n: (scored[n][0], -raised[n]) + scored[n][1:4])
        scored = [(scored[n][0], -raised[n]) + scored[n][2:] for n in keyed]
    chosen, used, laid = [], 0, []
    for _asks, neg, age, _place, words, provenance, label, events, (turn_id, start, stop), parts, when in scored:
        if any(at == age and on == turn_id and begin <= start and stop <= end for at, on, begin, end in laid):
            continue
        tokens = estimate(words)
        if used + tokens > cap:
            if dropped is not None:
                dropped.append(provenance)
            continue
        used += tokens
        laid.extend((age, at, begin, end) for at, begin, end in parts)
        chosen.append(Selected(text=words, provenance=provenance, score=round(-neg, 4), label=label, events=events,
                               at=when))
    return chosen


def select_newer_words(chosen, query, *, ledger, cellar, peels, recent=(), lineage=None, withdrawn=(), gate=None,
                       statements=None, section=None, left_out=None):
    """The words the user typed of a newer statement ``query`` reaches where an older item of ``chosen`` reaches it
    alike: ``Selected`` items, the newest first, each saying where it stands in time.

    ``chosen`` are the items the memory chose for ``query``, each
    ``(provenance, text, at)``: what it shows and where it stands in time.
    A summary keeps a fact's new value, not always that it is new -- "User
    stated Alice lives in Oslo." beside "User stated Alice lives in
    Berlin.", nothing saying which holds. A part of the query is a term of
    it; a unit the user typed answers the parts it holds that an item older
    than it holds too. For each such part, the newest unit that answers it
    is laid, word for word: from the span of a peel among them (``peels``,
    by provenance) -- "News: the move is done, Alice lives in Oslo." -- an
    anchor of its span, at the span's place in time, so after a peel of
    that span alone; or from the Flesh (``recent``, its turns, newer than
    every receipt), which the window shows farther from the question than
    the tail, laid again after every item that says its time, a copy of its
    turn (``flesh:``). Never laid so: a unit that only asks, one that
    reaches into an order of the user's -- shown whole where it stands, in
    the Flesh or by its peel's references -- one within a segment its peel
    references, a turn a peer sent, one a withdrawal reached. Each unit
    once, defanged as an anchor is.

    With ``statements`` -- what the librarian read of the spans it read, a
    tuple of ``Statement`` by span key, the standing spans alone -- the
    section's ``newer_words`` says what is done with it. ``label``: a unit
    laid whose statements the librarian placed in it says whom it speaks
    of, "(about Alice, the user)" before its words, each subject once, in
    the order read, the user's as "the user" -- defanged with the words
    (``about``). A subject is named only as a sentence the user typed
    writes it, in a standing span no later than the unit's and a turn no
    withdrawal in ``withdrawn`` reached, so a label shows no word the
    window could not; in its words alone, at most ``label_words`` and
    ``label_chars`` (``label_name``); and, when the unit does not write it
    -- the user's: a first-person word --, only on a unit that refers by
    one of the section's pronouns, never on one that names its subject. ``leave_out``: a unit of such a span that would be laid is
    left out when it speaks only of others (``speaks_of_others``): the
    question names a subject the statements know (``asked_subjects``), and
    none of the unit's own statements may be of what the question refers
    to. Nothing is laid in its place, so an older unit never stands in for a
    newer one. A unit of the Flesh, or of a span not read, is laid as
    before in either. ``section`` is the ``statements`` section of
    ``onion.yaml`` (``load_statements`` when None); ``left_out``, when a
    list, receives the place ``(turn_id, start, stop)`` of each unit left
    out.
    """
    from .composer import defanged
    from .probes import _is_question, generate_probes

    withdrawn = frozenset(withdrawn or ())
    terms = _terms(query)
    if not terms:
        return []
    said = [(tuple(at), _terms(text) & terms) for _provenance, text, at in chosen]
    places = {r.key: n for n, r in enumerate(ledger.all())}
    table, found = None, {}

    def answering(span, when, shown=()):
        """``(place, unit, label, parts)`` for each unit of ``span`` that answers parts of the query an item older
        than ``when`` answers, none within a segment of ``shown`` (a peel's references)."""
        nonlocal table
        older = set().union(*(theirs for at, theirs in said if at < when))
        labels = {str(t.get("turn_id", "")): turn_label(t, lineage) for t in span}
        orders = None
        for place, unit in enumerate(_typed_units(span)):
            parts = _terms(unit.text) & older
            if not parts or _is_question(unit.text):
                continue
            if any(str(ref[0]) == unit.turn_id and ref[1] <= unit.start and unit.stop <= ref[2] for ref in shown):
                continue
            if orders is None:
                if table is None:
                    table = gate if gate is not None and gate.directives is not None else load_gate()
                orders = _ordering(span, generate_probes(span, table.lexicon), table)[0]
            if _reached((unit.turn_id, unit.start, unit.stop), orders) or withheld(labels[unit.turn_id], withdrawn):
                continue
            yield place, unit, labels[unit.turn_id], parts

    for provenance, _text, _at in chosen:
        peel = peels.get(provenance)
        for key in (peel.sources if peel is not None else ()):
            if key in places and cellar.has(key):
                for place, unit, label, parts in answering(cellar.get(key), (places[key], 0), peel.refs):
                    found[f"anchor:{key[:12]}:{unit.turn_id}", unit.start] = ((places[key], 1 + place), parts, unit,
                                                                              label, key)
    if recent:
        for place, unit, label, parts in answering(list(recent), (len(places), 0)):
            found[f"flesh:{unit.turn_id}", unit.start] = ((len(places), place), parts, unit, label, None)
    # For each part, the newest unit that answers it.
    newest = {max((key for key, entry in found.items() if part in entry[1]), key=lambda key: found[key][0])
              for part in set().union(*(entry[1] for entry in found.values()))}
    asked, known = (), []
    if statements is not None and newest:
        section = section or load_statements()
        known = known_subjects([statement for r in ledger.all() for statement in statements.get(r.key, ())])
        if section.newer_words == "leave_out":
            asked = asked_subjects(query, known, section)
    # The sentences the user typed, by span, in turns no withdrawal reached: what a label may name a subject as.
    typed_shown = {}

    def shown_in(key):
        if key not in typed_shown:
            turns = cellar.get(key)
            labels = {str(t.get("turn_id", "")): turn_label(t, lineage) for t in turns}
            typed_shown[key] = [u.text for u in _typed_units(turns) if not withheld(labels[u.turn_id], withdrawn)]
        return typed_shown[key]

    def named(unit, placed, span):
        from .probes import folded_words

        upto = [r.key for r in ledger.all()
                if r.kind != "superseded" and cellar.has(r.key) and places.get(r.key, -1) <= places[span]]
        words = set(folded_words(unit.text))
        refers = bool(words & section.pronouns)
        names = []
        for subject in known_subjects(placed):
            if subject == "user":
                name, written = "the user", bool(words & section.first_person)
            else:
                name = label_name(subject, section)
                if name is None or not any(_words_within(subject, text) for key in upto for text in shown_in(key)):
                    continue
                written = _words_within(subject, unit.text)
            if (written or refers) and name not in names:
                names.append(name)
        return names

    laid = []
    for key in sorted(newest, key=lambda key: found[key][0], reverse=True):
        at, _parts, unit, label, span = found[key]
        placed = [s for s in statements[span] if (s.turn_id, s.start, s.stop) == (unit.turn_id, unit.start, unit.stop)
                  ] if statements is not None and span in statements else []
        if asked and span in statements and speaks_of_others(unit, placed, query, asked, section):
            if left_out is not None:
                left_out.append((unit.turn_id, unit.start, unit.stop))
            continue
        tag = about(named(unit, placed, span)) if placed and section.newer_words == "label" else ""
        words, altered = defanged(f"{tag} {unit.text}" if tag else unit.text)
        if altered:
            words = f"{_header(unit.turn_id, altered)} {words}"
        laid.append(Selected(text=words, provenance=key[0], label=tuple(label), at=at,
                             events=(("anchors_altered", altered),) if altered else ()))
    return laid


@dataclass(frozen=True)
class Statement:
    """One statement the user typed, as the librarian read it and the words of its span bore it out.

    ``turn_id``, ``start`` and ``stop`` place the sentence the user typed that
    holds its value; ``subject`` is who or what it speaks of as the turns
    write it, or ``user`` for the user; ``relation`` what it says of it;
    ``value`` the words that say it.
    """

    turn_id: str
    start: int
    stop: int
    subject: str
    relation: str
    value: str


@dataclass(frozen=True)
class Statements:
    """The ``statements`` section of ``onion.yaml`` (``load_statements``).

    Whether a burst reads what its spans state, how many spans it reads at
    most, how many known subjects a call is given, the tokens its answer
    may take, and the words of both languages read as one: those no subject
    may hold (``pronouns``) and those that say the user (``first_person``);
    then what the newer words do with what was read (``newer_words``):
    ``label`` says whom each unit laid again speaks of, in at most
    ``label_words`` words and ``label_chars`` characters a name,
    ``leave_out`` leaves out a unit of nothing the question refers to.
    """

    enabled: bool
    per_burst: int
    known: int
    num_predict: int
    pronouns: frozenset
    first_person: frozenset
    newer_words: str = "label"
    label_words: int = 6
    label_chars: int = 64


_STATEMENT_COUNTS = ("per_burst", "known", "num_predict")
# What the newer words may do with what the librarian read.
_NEWER_WORDS = ("label", "leave_out")
_STATEMENT_WORDS = ("pronouns", "first_person")
# What a value may end with that the turn need not hold where it stands.
_STATEMENT_TAIL = ".,;:!?"
# The most words a relation holds.
_RELATION_WORDS = 8


def load_statements(path=None):
    """The ``statements`` section of ``onion.yaml``, refused by name when malformed.

    ``enabled`` is a boolean and each count a whole number, one or more --
    ``label_words`` and ``label_chars`` among them, 6 and 64 when left out; ``newer_words``, ``label``
    when left out, is one of ``label`` and ``leave_out``; both languages are required, each with ``pronouns`` and
    ``first_person`` alone, lists of lower-case ASCII words, and no word is
    both a pronoun and a first-person word.
    """
    raw = _read_onion(path or _CONFIG) or {}
    section = raw.get("statements")
    if not isinstance(section, dict):
        raise GateError("statements: the section is missing or not a mapping")
    unknown = sorted(set(map(str, section)) - {"enabled", "newer_words", "label_words", "label_chars",
                                                  *_STATEMENT_COUNTS, *_REPORTER_LANGUAGES})
    if unknown:
        raise GateError(f"statements: unknown key {unknown[0]!r}")
    if type(section.get("enabled")) is not bool:
        raise GateError(f"statements: enabled {section.get('enabled')!r} is not a boolean")
    mode = section.get("newer_words", "label")
    if mode not in _NEWER_WORDS:
        raise GateError(f"statements: newer_words {mode!r} is not one of {', '.join(_NEWER_WORDS)}")
    label_words, label_chars = section.get("label_words", 6), section.get("label_chars", 64)
    for name, value in (("label_words", label_words), ("label_chars", label_chars)):
        if not _count(value, 1):
            raise GateError(f"statements: {name} {value!r} is not a whole number, one or more")
    for name in _STATEMENT_COUNTS:
        if not _count(section.get(name), 1):
            raise GateError(f"statements: {name} {section.get(name)!r} is not a whole number, one or more")
    words = {name: set() for name in _STATEMENT_WORDS}
    for language in _REPORTER_LANGUAGES:
        entry = section.get(language)
        if not isinstance(entry, dict) or sorted(map(str, entry)) != sorted(_STATEMENT_WORDS):
            raise GateError(f"statements: {language} does not hold pronouns and first_person alone")
        for name in _STATEMENT_WORDS:
            members = entry[name]
            if not isinstance(members, list) or not all(
                    isinstance(word, str) and _REPORTER.fullmatch(word) for word in members):
                raise GateError(f"statements: {language}.{name} is not a list of lower-case ASCII words")
            words[name].update(members)
    both = sorted(words["pronouns"] & words["first_person"])
    if both:
        raise GateError(f"statements: {both[0]!r} is both a pronoun and a first-person word")
    return Statements(section["enabled"], section["per_burst"], section["known"], section["num_predict"],
                      frozenset(words["pronouns"]), frozenset(words["first_person"]), mode, label_words,
                      label_chars)


def _flat(text):
    """Text as a statement is matched in: NFKC, case folded, its blanks run together."""
    import unicodedata

    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def _words_within(phrase, text):
    """Whether the words of ``phrase`` stand in ``text`` one after another, as the probes read words: "Bob" in
    "Bob's car", not in "Bobby"."""
    from .probes import folded_words

    want, have = folded_words(phrase), folded_words(text)
    return bool(want) and any(have[at:at + len(want)] == want for at in range(len(have) - len(want) + 1))


def _fields(line):
    """The four fields of ``turn | subject | relation | value``, each without its blanks and quotes, one bar
    before or after allowed; None for any other shape."""
    parts = [part.strip().strip("\"'`").strip() for part in line.split("|")]
    if len(parts) > 4 and parts[0] == "":
        parts = parts[1:]
    if len(parts) > 4 and parts[-1] == "":
        parts = parts[:-1]
    return parts if len(parts) == 4 else None


def read_statements(answer, span, known=(), said=None):
    """``(kept, refused)``: the statements of the librarian's ``answer`` the words of ``span`` bear out, in the
    answer's order, each once, and the motive of each line refused, in order.

    One line a statement, ``turn | subject | relation | value``; a blank
    line or ``NONE`` says nothing, any other shape is refused (``form``), and
    so is a line with a field that does not encode as UTF-8 -- half of a
    surrogate pair -- which no store could keep (``encoding``). A line is
    kept when each field holds:
      * the turn is one of the span's the user typed (``_typed_units``),
        never the words of the assistant, a document, a tool or a peer
        (``turn``);
      * the value, without the punctuation and blanks it ends with
        (``_bare``), stands within one sentence the user typed in that
        turn, its words one after another as the probes read words -- case
        and accents aside (``value``);
      * the subject holds no pronoun (``pronoun``); the user -- ``user``, or
        first-person words alone -- only in a turn that holds a first-person
        word; any other is written, word after word, in a sentence the user
        typed in the span up to that turn, or is one of ``known``, and is not
        the value (``subject``);
      * the relation holds one to eight words (``relation``);
      * the sentence it is placed in is known: the first that holds its
        value and writes its subject -- the one with a first-person word for
        the user's -- else the one sentence of that turn that holds its
        value; a value two sentences hold, the subject written in neither or
        the user's in both, places nothing (``place``), so a line the model
        wrote of one sentence never lands in another's by its value alone.
    The user's statement is written ``user``. ``said`` is the section of
    ``onion.yaml`` (``load_statements`` when None).
    """
    from .probes import folded_words

    said = said or load_statements()
    units = _typed_units(span)
    order = {str(t.get("turn_id", "")): n for n, t in enumerate(span)}
    known = {tuple(folded_words(subject)) for subject in known}
    kept, refused, seen = [], [], set()
    for raw in str(answer or "").splitlines():
        line = raw.strip()
        if not line or line.upper() == "NONE":
            continue
        fields = _fields(line)
        if fields is None:
            refused.append("form")
            continue
        statement, motive = _borne_out(*fields, units, order, known, said)
        if statement is None:
            refused.append(motive)
            continue
        if _identity(statement) not in seen:
            seen.add(_identity(statement))
            kept.append(statement)
    return kept, refused


def _bare(value):
    """A value without the blanks and the punctuation it may end with, however they alternate: "Oslo. ." reads
    "Oslo", so a value kept reads the same when its line is checked again."""
    bare = str(value).strip()
    while bare and bare[-1] in _STATEMENT_TAIL:
        bare = bare[:-1].rstrip()
    return bare


def _encodes(text):
    """Whether ``text`` encodes as UTF-8: half of a surrogate pair does not."""
    try:
        str(text).encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _identity(statement):
    """What makes two statements one: their place, and their three fields as a statement is matched."""
    return (statement.turn_id, statement.start, statement.stop, _flat(statement.subject), _flat(statement.relation),
            _flat(statement.value))


def _borne_out(turn_id, subject, relation, value, units, order, known, said):
    """``(statement, None)`` when the words the user typed in a span -- its typed ``units``, its turns in ``order``
    -- bear out a line's four fields, as ``read_statements`` says; else ``(None, motive)``, the first check failed.
    ``known`` holds the known subjects' words."""
    from .probes import folded_words

    if not all(_encodes(field) for field in (turn_id, subject, relation, value)):
        return None, "encoding"
    mine = [unit for unit in units if unit.turn_id == turn_id]
    if not mine:
        return None, "turn"
    value = _bare(value)
    holding = [unit for unit in mine if _words_within(value, unit.text)]
    if not holding:
        return None, "value"
    words = set(folded_words(subject))
    if words & said.pronouns:
        return None, "pronoun"
    user = _flat(subject) == "user" or (bool(words) and words <= said.first_person)
    if user:
        if not any(set(folded_words(unit.text)) & said.first_person for unit in mine):
            return None, "subject"
        subject = "user"
    else:
        written = [unit.text for unit in units if order[unit.turn_id] <= order[turn_id]]
        if not words or _flat(subject) == _flat(value) or (
                not any(_words_within(subject, text) for text in written)
                and tuple(folded_words(subject)) not in known):
            return None, "subject"
    if not 1 <= len(relation.split()) <= _RELATION_WORDS:
        return None, "relation"
    tied = [u for u in holding if (set(folded_words(u.text)) & said.first_person if user
                                   else _words_within(subject, u.text))]
    if user and len(tied) > 1:
        tied = []
    if not tied and len(holding) > 1:
        return None, "place"
    unit = (tied or holding)[0]
    return Statement(turn_id, unit.start, unit.stop, subject, relation, value), None


def readings_borne_out(readings, ledger, cellar, said=None):
    """``(kept, stale)``: of ``readings`` -- what was read of each span, its statements by the span's key, as a store
    kept them -- those the words of their span still bear out as they were kept, and the keys of the others.

    The standing spans are gone through in the ledger's order, each handed the
    subjects of the readings kept before it -- all of them, where a reading
    was handed the latest ``known``: a subject the memory knew stays known --
    gathered once as the readings are kept, so a load takes a time linear in
    the readings. A
    reading is kept when each of its statements, its line checked again as
    ``read_statements`` checks one, comes back exactly as it was kept -- its
    turn, its place, its subject, relation and value -- and no two are one;
    any other is stale, for its span to be read again: a reading the checks
    of this build no longer keep is never laid. A reading of a span not
    standing is the caller's to refuse. ``said`` is the section of
    ``onion.yaml`` (``load_statements`` when None).
    """
    from .probes import folded_words

    said = said or load_statements()
    kept, stale, named, known = {}, [], set(), set()
    for key in dict.fromkeys(r.key for r in ledger.all() if r.kind != "superseded" and cellar.has(r.key)):
        if key not in readings:
            continue
        found = tuple(readings[key])
        span = list(cellar.get(key))
        units, order = _typed_units(span), {str(t.get("turn_id", "")): n for n, t in enumerate(span)}
        again = [_borne_out(s.turn_id, s.subject, s.relation, s.value, units, order, known, said)[0] for s in found]
        if again == list(found) and len({_identity(s) for s in found}) == len(found):
            kept[key] = found
            # Each subject once, as first written, as ``known_subjects`` names them.
            for statement in found:
                if _flat(statement.subject) not in named:
                    named.add(_flat(statement.subject))
                    known.add(tuple(folded_words(statement.subject)))
        else:
            stale.append(key)
    return kept, stale


def about(names):
    """Whom a unit laid again speaks of, as it says it: "(about Alice, the user)"; empty for no name."""
    return f"(about {', '.join(names)})" if names else ""


# What may join two parts of a word in a label's name: an apostrophe, typographic or not, a period, a hyphen.
_NAME_JOINERS = "'.-" + chr(0x2019)


def label_name(subject, said):
    """The words a label names ``subject`` with: its words alone, joined by a blank -- letters, the marks that
    belong to them and digits, in any script, composed (NFC), an apostrophe, a period or a hyphen inside one; every
    other character, a control, a format mark or a bracket, parts two words. None for a subject of no word, of more
    than ``said.label_words`` words or ``said.label_chars`` characters, or one that reads as the user's, which only
    the user's own statements are."""
    import unicodedata

    kept = "".join(ch if unicodedata.category(ch)[0] in "LMN" or ch in _NAME_JOINERS else " "
                   for ch in unicodedata.normalize("NFC", str(subject)))
    words = [word for word in (part.strip(_NAME_JOINERS) for part in kept.split()) if word]
    name = " ".join(words)
    if not words or len(words) > said.label_words or len(name) > said.label_chars or _flat(name) in (
            "user", "the user"):
        return None
    return name


def known_subjects(statements):
    """The subjects ``statements`` speak of, each once as first written, in order."""
    found, seen = [], set()
    for statement in statements:
        if _flat(statement.subject) not in seen:
            seen.add(_flat(statement.subject))
            found.append(statement.subject)
    return found


def _subject_words(subject, said):
    """The words that name a subject: its terms (``_terms``), the first-person words aside."""
    return _terms(subject) - said.first_person


def asked_subjects(question, known, said):
    """The subjects of ``known`` that ``question`` names: every word that names one among its terms. Never the user:
    a first-person word -- "remind me", "we" -- addresses the question as often as it asks of the user."""
    terms = _terms(question)
    return [subject for subject in known if subject != "user" and _subject_words(subject, said)
            and _subject_words(subject, said) <= terms]


def speaks_of_others(unit, statements, question, asked, said):
    """Whether ``unit`` speaks only of subjects ``question`` does not refer to.

    True when the question names a subject the memory knows (``asked``),
    the librarian read at least one statement in the unit
    (``statements``, those placed in it), and none of them may be of what
    the question refers to: the user's, when the question holds a
    first-person word or the word user; one whose subject shares a word with
    the question -- "the Harvest release" for "when is the release?",
    whatever subject the question also names; one said of the user's own
    relation, a subject that holds a first-person word ("my wife"), who may
    be the subject asked under a name. Nor may the unit's own words name
    every word of an asked subject.
    """
    from .probes import folded_words

    if not asked or not statements:
        return False
    terms = _terms(question)
    for statement in statements:
        if statement.subject == "user":
            if set(folded_words(question)) & said.first_person or "user" in terms:
                return False
        elif set(folded_words(statement.subject)) & said.first_person:
            return False
        elif _subject_words(statement.subject, said) & terms:
            return False
    words = _terms(unit.text)
    return not any(_subject_words(subject, said) <= words for subject in asked)


def in_time(items):
    """Selected items in the order of the time they show: by their receipt's place in the ledger, then their own
    place in its span, the oldest first, so that the newest stands nearest the question -- a fact and the later
    one that updates it in the order the user typed them. An item whose time is not known (``at`` empty) comes
    first. Stable."""
    return sorted(items, key=lambda item: item.at)


def peel_time(peel, places):
    """Where a peel stands in time: ``places``, each receipt's place in the ledger by its key, read for the newest
    receipt it stands for; empty when the ledger holds none of them."""
    found = [places[key] for key in peel.sources if key in places]
    return (max(found), 0) if found else ()


def fidelity(tree, cellar, lexicon=None, probe_recall=None):
    """Probe pass rate of every peel resampled against its Cellar spans. A fixture reading.

    The probes are drawn with ``lexicon``, the empty one when none is given,
    and the reading names it with the version of the generator. A peel is
    read as it shows: its summary and the words its references read. Beside
    the rate stands ``probe_recall``, a gate's stated probe recall, when it
    holds for these probes; otherwise None, and the note says why.
    """
    from .probes import EMPTY_LEXICON, GENERATOR_VERSION, generate_probes, score

    lexicon = EMPTY_LEXICON if lexicon is None else lexicon
    passed = failed = 0
    for peel in tree.all():
        turns = [t for k in peel.sources for t in cellar.get(k)]
        result = score(generate_probes(turns, lexicon), _holds(peel, turns))
        passed += result.passed
        failed += result.failed
    total = passed + failed
    held, note = stated_probe_recall(probe_recall, lexicon)
    return {
        "source": "fixture",
        "peels": len(tree.all()),
        "probes": total,
        "passed": passed,
        "failed": failed,
        "rate": None if total == 0 else round(passed / total, 4),
        "generator": GENERATOR_VERSION,
        "lexicon": lexicon.fingerprint,
        "probe_recall": None if held is None else held.entry(),
        "probe_recall_note": note,
    }


def _holds(peel, turns):
    """What a peel holds as it shows: its summary, then the words its references read in ``turns``."""
    return joined(peel.text, shown_words(turns, peel.refs))[0] if peel.refs else peel.text


def context_multiplier(tree, cellar, estimate=None):
    """Source tokens the root peels stand for, over the tokens they cost as they show. A fixture reading."""
    estimate = estimate or estimate_tokens
    roots = tree.roots()
    source_tokens = sum(estimate(str(t.get("text", ""))) for p in roots for k in p.sources for t in cellar.get(k))
    peel_tokens = sum(estimate(_holds(p, [t for k in p.sources for t in cellar.get(k)])) for p in roots)
    return {
        "source": "fixture",
        "roots": len(roots),
        "source_tokens": source_tokens,
        "peel_tokens": peel_tokens,
        "multiplier": None if peel_tokens == 0 else round(source_tokens / peel_tokens, 4),
    }
