"""The deep search: the answer model chooses, among a search's first files in the value head's order, the five most
likely to answer it, and those come first (block 278).

The recipe measured on LocBench (C: the head alone Acc@5 81.79, with the 27B 86.43; 7.9 s a call), ported as it was
asked: one user message, no system message --

    Here is a software issue, then files of the repository, each with some of its functions.
    (a blank line) Issue: / the question, cut to ISSUE_CHARS / (a blank line) Files: / the blocks / (a blank line)
    Which files most likely need to be modified to resolve the issue? Answer with the numbers of the 5 most likely
    files, most likely first, as a JSON list of 5 integers, and nothing else.

-- each block ``[n] path`` and up to three lines ``    signature``, for the first SHOWN files of the head's order;
the answer constrained by SCHEMA (Ollama's ``format``), temperature 0, seed 0, NUM_PREDICT tokens, no thinking; read
as its numbers (``\\d+``), each counted once if it names a file shown, in the answer's order; the files it chose
first, then the rest of the head's order. What the product does otherwise than the measure (said, not measured):
a signature is the first line of the part's own source that is neither blank nor a decorator -- a decorator's lines
passed until its brackets close --, stripped, cut to SIG_CHARS (the archive's was its second text line); fewer than
two files shown leave nothing to choose among, and nothing is asked; the three parts shown are the file's closest to
the question by J3 v4's cosine (stable); the head is the shipped one, learned on the product's rows, and without it
nothing is asked (the fused order never fed the model); the context and the batch are the resident model's own; the
word "issue" is kept (a question is no ticket: it pulls toward the files a fix touches, a test or a document asked
for may go down).

The model: ``mycelium.yaml`` ``deep.model``, ``answer`` by default -- the answer model of the conversation's turn, only
while it is loaded. Its caller hands it (``answer_model``): an agent's run binds the model its loop is driven by to
its tool, a chat turn scopes its routed model around the context it composes (the governor's ``answer_scope``); no
server-wide "last routed" stands in, and a search with no turn's model asks nothing, said. It is asked only when the
governor's view of Ollama's /api/ps holds it loaded -- nothing is loaded, evicted or waited for, else off, said --
and only when Ollama lists it under the identifier of the model measured (MEASURED), else off, said; a model named
instead is asked as named, unmeasured, and only while it is loaded too, said in the same words (on an 8 GB card, a
deep search never loads 13 GB nor evicts the answer model). A model served elsewhere -- a
backend that forwards its requests -- is never asked: the question and the code are the owner's. A model away,
refused, past ``deep.timeout_s``, a stop already set, or an answer that names no file shown: the head's order,
``silent["deep"]`` says why. The signatures shown are data, shown to the model: they can move a file, nothing else --
the answer is read as numbers of the files shown, and the order is always a permutation of the candidates.
"""
import re
from dataclasses import dataclass

from . import vectors

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

SHOWN, PICKS, PARTS, SIG_CHARS, ISSUE_CHARS, NUM_PREDICT = 30, 5, 3, 120, 8000, 48
ANSWER = "answer"
# The identifier Ollama lists for the model the recipe was measured with (its manifest digest's first 12 digits).
MEASURED = "332c024d45da"
MAX_TIMEOUT_S = 600.0
OPENING = "Here is a software issue, then files of the repository, each with some of its functions."
INSTRUCTION = ("Which files most likely need to be modified to resolve the issue? Answer with the numbers of the "
               f"{PICKS} most likely files, most likely first, as a JSON list of {PICKS} integers, and nothing else.")
SCHEMA = {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": SHOWN},
          "minItems": PICKS, "maxItems": PICKS}
CALLER = "chat"
KEPT = "the files keep the value head's order"
NO_TURN = f"no answer model for this turn: {KEPT}"
NOT_LOADED = "the answer model is not loaded: no deep search, nothing loaded"
OPENS, CLOSES = "([{", ")]}"


@dataclass(frozen=True)
class DeepSettings:
    model: str
    timeout_s: float
    agent: bool


def load_settings(path=None):
    """The deep search's settings from ``mycelium.yaml`` (``deep``), refused by name (ValueError) when malformed: a
    model that is no name, a timeout that is no positive number of seconds (at most MAX_TIMEOUT_S), a flag that is
    not one, a key no code reads."""
    section = vectors.Section("deep", path, error=ValueError)
    section.only("model", "timeout_s", "agent", where="deep")
    raw, typed = section.raw, section.typed
    model = typed(raw.get("model", ANSWER), (str,), "deep.model")
    if not model.strip():
        raise ValueError("mycelium.yaml: deep.model names no model")
    return DeepSettings(model.strip(), float(section.positive(raw.get("timeout_s", 60), (int, float), "deep.timeout_s",
                                                              MAX_TIMEOUT_S)),
                        typed(raw.get("agent", True), (bool,), "deep.agent"))


def _depth(text, depth):
    """``depth`` once ``text`` is read: the brackets it opens less those it closes, outside its quoted strings and
    its comment (``#``), never below 0."""
    quote, escaped = None, False
    for ch in text:
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "#":
            break
        elif ch in OPENS:
            depth += 1
        elif ch in CLOSES:
            depth = max(depth - 1, 0)
    return depth


def signature(lines):
    """A part's signature: the first line of its source that is neither blank nor a decorator, stripped, cut to
    SIG_CHARS; "" when there is none. A decorator is a line that starts with ``@`` and the lines that follow it until
    the brackets it opened close (one spread over several lines, nested brackets and brackets quoted included)."""
    depth = 0
    for line in lines or ():
        text = line.strip()
        if depth:
            depth = _depth(text, depth)
        elif text.startswith("@"):
            depth = _depth(text, 0)
        elif text:
            return text[:SIG_CHARS]
    return ""


def candidate_lines(n, path, signatures):
    """One file shown: ``[n] path``, then up to PARTS signatures, each indented by four spaces, an empty one left
    out and not replaced, a repeated one kept."""
    return [f"[{n}] {path}"] + [f"    {s}" for s in list(signatures)[:PARTS] if s]


def build_prompt(question, candidates):
    """``candidates``: [(path, signatures)] in the head's order, SHOWN at most."""
    lines = [OPENING, "", "Issue:", question[:ISSUE_CHARS], "", "Files:"]
    for n, (path, signatures) in enumerate(candidates[:SHOWN], 1):
        lines.extend(candidate_lines(n, path, signatures))
    lines += ["", INSTRUCTION]
    return "\n".join(lines)


def parse(reply, shown):
    """The files the answer chose (0-based), each once, in the answer's order: its numbers 1 .. ``shown``."""
    picks = []
    for found in re.findall(r"\d+", reply or ""):
        n = int(found)
        if 1 <= n <= shown and n - 1 not in picks:
            picks.append(n - 1)
    return picks


def final_order(order, picks):
    """The files chosen first (``picks``: indices into ``order``), then the rest of ``order`` in its order."""
    head = [order[i] for i in picks]
    return head + [f for f in order if f not in head]


def _residence():
    """The residence the answer calls send (``model_warmup``'s, where the executor takes it), or None."""
    try:
        from opti_oignon.model_warmup import model_warmup

        value = model_warmup.keep_alive
    except Exception:  # noqa: BLE001 - none known: the admission's, or the backend's own
        return None
    return value if isinstance(value, str) and value.strip() else None


def turn_answer_model():
    """The answer model of the turn the calling thread composes its context for (the governor's ``answer_scope``, the
    executor's around it), or None: no such turn, no governor, or one that cannot say."""
    try:
        from opti_oignon import resource_governor

        model = resource_governor.scoped_answer_model()
    except Exception:  # noqa: BLE001 - not known: no model for the turn
        return None
    return model if isinstance(model, str) and model.strip() else None


class Deep:
    """The deep search of one searcher: ``choose`` asks the model once and gives the files it chose, or None, why
    said in ``silent["deep"]``. ``explicit``, a model named for this search (a project's), asked as named while it
    is loaded;
    ``answer_model``, the answer model of the conversation's turn, handed by the caller (``answer`` asks it, and
    nothing else: None, nothing is asked); ``wrap``, applied to the asker built for a call (a chat turn's, that stops
    at its deadline); ``asker``, one given instead (a stand-in)."""

    def __init__(self, settings, explicit=None, wrap=None, asker=None, answer_model=None):
        self.settings, self.explicit, self.wrap, self.asker = settings, explicit, wrap, asker
        self.answer_model = answer_model.strip() if isinstance(answer_model, str) and answer_model.strip() else None

    def for_turn(self, answer_model):
        """This deep search for a turn whose answer model is ``answer_model``: a new one, the rest kept."""
        return Deep(self.settings, explicit=self.explicit, wrap=self.wrap, asker=self.asker, answer_model=answer_model)

    def _model(self, silent):
        """(the model to ask, whether it was named) or (None, None), why said."""
        name = self.explicit or self.settings.model
        if name != ANSWER:
            return name, True
        if not self.answer_model:
            silent["deep"] = NO_TURN
            return None, None
        return self.answer_model, False

    def _resident(self, model, silent):
        """Whether ``model`` is loaded as the governor last saw Ollama's /api/ps (the view its admissions read, never
        waited for); said otherwise: nothing is loaded, evicted or waited for. A view that cannot be read is no view:
        said apart."""
        governor = vectors._governor()
        try:
            snapshot = governor.get_snapshot_fast() if governor is not None else None
        except Exception as exc:  # noqa: BLE001 - what is loaded cannot be seen: nothing asked
            snapshot, why = None, f"it cannot be read ({type(exc).__name__})"
        else:
            why = "no governor sees it"
        if snapshot is None:
            silent["deep"] = f"what the engine holds loaded is not known, {why}: no deep search, nothing loaded"
            return False
        loaded = getattr(snapshot, "loaded", None) or ()
        if not any(getattr(v, "name", None) == model and getattr(v, "resident", False) for v in loaded):
            silent["deep"] = NOT_LOADED
            return False
        return True

    def _measured(self, model, silent):
        """Whether ``model``, served on this machine, is the one measured (its listed identifier); said otherwise."""
        try:
            backend = vectors._registry().resolve_backend(model)
        except Exception as exc:  # noqa: BLE001 - no backend: nothing asked
            silent["deep"] = f"no backend serves {model} ({type(exc).__name__}): {KEPT}"
            return False
        if backend is None:
            silent["deep"] = f"no backend serves {model}: {KEPT}"
            return False
        if not vectors.on_this_machine(backend):
            silent["deep"] = f"{model} is served elsewhere, and the question and the code never leave: {KEPT}"
            return False
        try:
            listed = backend.listed_digests()
        except Exception:  # noqa: BLE001 - an engine that does not list: not the one measured
            listed = {}
        digest = listed.get(model) or listed.get(f"{model}:latest") or ""
        if not str(digest).startswith(MEASURED):
            silent["deep"] = (f"the answer model {model} is not the one the deep search was measured with "
                              f"({MEASURED}): off, unless mycelium.yaml or the project names a model; {KEPT}")
            return False
        return True

    def choose(self, question, candidates, silent, stop=None):
        """The files the model chose among ``candidates`` ([(path, signatures)] in the head's order, SHOWN at most):
        their indices, in its order; None, why said."""
        from .bridge import Asker, AskError

        shown = candidates[:SHOWN]
        if len(shown) < 2:
            silent["deep"] = f"fewer than two files to choose among ({len(shown)} shown): nothing asked; {KEPT}"
            return None
        model, named = self._model(silent)
        if model is None:
            return None
        if not named and not self._measured(model, silent):
            return None
        if not self._resident(model, silent):       # named or not: never loaded, evicted or waited for
            return None
        if stop is not None and stop.is_set():
            silent["deep"] = f"the search's deadline passed: the model was not asked; {KEPT}"
            return None
        asker = self.asker or Asker(model, self.settings.timeout_s, caller=CALLER)
        if self.wrap is not None:
            asker = self.wrap(asker)
        try:
            reply = asker.ask(build_prompt(question, shown), NUM_PREDICT, schema=SCHEMA, keep_alive=_residence())
        except AskError as exc:
            silent["deep"] = f"{exc}: {KEPT}"
            return None
        picks = parse(reply, len(shown))
        if not picks:
            silent["deep"] = f"{model}'s answer names no file shown: {KEPT}"
            return None
        return picks
