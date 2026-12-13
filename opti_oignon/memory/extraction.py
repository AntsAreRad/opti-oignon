"""Background fact extraction for Opti-Oignon personal memory.

After a finished conversation a background task extracts at most a couple of
durable facts and writes each through the coordinated ``MemoryStore`` so the
double deduplication (Jaccard 0.6 then cosine 0.92) decides insert, merge or replace.
Two invariants govern this module:

1. Conservative budget. At most ``MAX_FACTS`` facts per conversation, each under
   ``MAX_WORDS`` words, categorised into the six canonical categories. A regex
   fallback catches a few obvious facts (a stated name, location, preference, or
   intent) when no model answered: none available, or the call failed. Whatever
   a model answered is its answer, an empty array included.

2. Never raise. A missing model, a malformed reply, a timeout, or a failing
   store write is logged and swallowed; the conversation path is never broken.

The model client is a guarded import (``ollama``, the same client the rest of
the inference path uses) and a chat callable is injectable, so the runtime tests
drive extraction deterministically without ollama installed. Extraction never
writes the canonical store or the vector layer directly -- only through
``MemoryStore.add`` -- so dedup and the cross-layer consistency apply uniformly.
The module imports no backend module that pulls fastapi, so it loads
and tests in isolation via ``spec_from_file_location``.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Module sentinels (project convention).
checkpoint_before_apply = True
FEATURE_AVAILABLE = True

# The model is asked through the inference registry, never through a client
# of this module's own; the sandbox injects a chat_fn instead.


def _resolve_backend(model: str | None = None) -> Any:
    """The registry's backend for ``model`` (the active one without), or None."""
    try:
        from ..inference_backend import get_backend_registry
    except Exception as exc:  # noqa: BLE001 - absence is an answer here
        logger.debug("extraction: inference registry unavailable (%s)", exc)
        return None
    try:
        registry = get_backend_registry()
        return registry.resolve_backend(model) if model else registry.active
    except Exception as exc:  # noqa: BLE001 - a broken registry is absence
        logger.debug("extraction: registry could not resolve %s (%s)", model, exc)
        return None


def _registry_chat(
    model: str, messages: list[dict[str, Any]], options: dict[str, Any] | None = None, *, keep_alive: str | None = None
) -> dict[str, Any]:
    """The registry's chat head in the shape a chat_fn answers: ``{"message": {"content": text}}``. The model is
    asked not to think: a model that thinks by default would spend the extraction's tokens on it and give no JSON
    (block 284b); ``keep_alive``, when given, is the residence it is asked with."""
    backend = _resolve_backend(model)
    if backend is None:
        raise RuntimeError(
            f"no inference backend is registered for {model!r}; refusing to call a client of this module's own"
        )
    resident = {} if keep_alive is None else {"keep_alive": keep_alive}
    response = backend.generate(model=model, messages=list(messages), options=dict(options or {}), think=False,
                                **resident)
    return {"message": {"content": str(getattr(response, "content", "") or "")}}


# The choice of a background pass's chat model (block 284b): the same function, word for word, in extraction.py,
# curation.py and context_summary.py -- each loads alone -- and what it said, said once a process each.
_PICK_SAID: set = set()


def _say_pick(key, message, *args):
    if key not in _PICK_SAID:
        _PICK_SAID.add(key)
        logger.warning(message, *args)


def _pick_chat_model(installed, fallbacks, *, named=None, capabilities=None, who="a pass"):
    """``(name, how)``: the chat model a background pass of the memory asks, or ``(None, None)``.

    ``named`` -- the chat model the machine names for itself in ``local.yaml`` (its onion librarian's), never a name
    of the code -- first, then ``fallbacks`` in
    their order: each found by its whole name or as the whole first part of an installed name (``qwen2.5:3b`` finds
    ``qwen2.5:3b-instruct-q4_K_M``), the installed names read sorted, so the same listing gives the same name in every
    process; never an installed name no candidate names. A candidate whose ``capabilities(name)`` are read without
    ``completion`` (an embedding model) is left out, said once; capabilities that cannot be read (None, or a reader
    that raises) keep it, said once. ``how``: ``named`` or ``listed``. A listing that could not be read
    (``installed`` None): the machine's own name, unverified, said once; else the first fallback, as a backend that
    cannot list has always been answered (``how`` ``unverified`` either way). No
    candidate installed: none, said once a process, and nothing kept: a model installed later is found."""
    def tagged(name):
        # An untagged name is the name tagged ``latest``, as Ollama resolves it; a registry's port is no tag.
        return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"

    candidates = [(str(named), "named")] if named else []
    candidates += [(str(name), "listed") for name in fallbacks or () if name]
    if installed is None:
        if named:
            _say_pick(("unverified", who, str(named)), "%s: the installed models could not be listed; %s, named by "
                      "this machine, asked unverified", who, named)
            return str(named), "unverified"
        first = next((name for name, how in candidates if how == "listed"), None)
        return (first, "unverified") if first else (None, None)
    names = sorted(str(name) for name in installed)
    for candidate, how in candidates:
        # The name as written (a llama.cpp file, a llama-server alias), else as Ollama reads it, whole or as the
        # first part of an installed name -- never another model of the same family.
        whole = tagged(candidate)
        match = (candidate if candidate in names else whole if whole in names
                 else next((name for name in names if name.startswith(whole)), None))
        if match is None:
            continue
        try:
            known = capabilities(match) if callable(capabilities) else None
        except Exception:  # noqa: BLE001 - unreadable capabilities are unknown
            known = None
        if known is None:
            _say_pick(("unread", who, match), "%s: the capabilities of %s could not be read; kept", who, match)
        elif "completion" not in known:
            _say_pick(("no-chat", who, match), "%s: %s cannot chat (%s); left out", who, match, ", ".join(known))
            continue
        return match, how
    _say_pick(("none", who), "%s: no chat model installed among %s; none asked", who,
              ", ".join(name for name, _how in candidates) or "no candidate")
    return None, None


def _machine_model():
    """``inference_backend.machine_chat_model()``: the chat model this machine names for its librarian, with its
    librarian's context and residence, as the surface that loads the onion handed it in; None without one. Imported
    here, guarded: this module loads alone, and never imports the onion."""
    try:
        from ..inference_backend import machine_chat_model
    except Exception as exc:  # noqa: BLE001 - no registry, no machine model
        logger.debug("extraction: no machine model (%s)", exc)
        return None
    return machine_chat_model()

# The six canonical categories, sourced from the canonical store so the two
# never drift. Guarded with a local fallback for pure isolation (the runtime
# tests preload canonical_store, exercising the real import).
try:
    from .canonical_store import CATEGORIES, DEFAULT_CATEGORY
except Exception:  # pragma: no cover - pure-isolation fallback
    CATEGORIES = frozenset(
        {"identity", "preference", "fact", "contact", "project", "goal"}
    )
    DEFAULT_CATEGORY = "fact"

# Conservative budget.
MAX_FACTS = 2
MAX_WORDS = 15
MIN_FACT_CHARS = 4

# Model selection and call parameters (mirrors context_summary / legacy memory).
FALLBACK_MODELS = [
    "qwen2.5:3b",
    "llama3.2:3b",
    "qwen2.5:7b",
    "llama3.1:8b",
    "mistral:7b",
]
EXTRACTION_TEMPERATURE = 0.2
MAX_EXTRACTION_TOKENS = 400
EXTRACTION_TIMEOUT = 20.0
MAX_INPUT_MESSAGES = 30
_MODEL_CACHE_TTL = 300.0

EXTRACTION_SYSTEM_PROMPT = """You extract durable facts about the user from a conversation.

Rules:
1. Extract only facts worth remembering for future conversations.
2. Output AT MOST 2 facts. Fewer is better; output an empty array if nothing is durable.
3. Each fact is a short standalone sentence, fewer than 15 words, in the third person ("The user ...").
4. Ignore ephemeral questions, pleasantries, and one-off requests.
5. Categorise each fact as one of: identity, preference, fact, contact, project, goal.
6. Output ONLY a JSON array, no preamble and no explanation. If nothing is durable, output [].

Categories:
- identity: name, age, location, occupation, who the user is.
- preference: likes, dislikes, style, language, workflow choices.
- contact: an email, phone number, or handle the user shares.
- project: a project, repository, or research topic the user works on.
- goal: an objective or intent the user states.
- fact: any other durable fact that fits no other category.

Output format (strict JSON):
[
  {"fact": "The user works in bioinformatics and ecology", "category": "project"},
  {"fact": "The user prefers French replies", "category": "preference"}
]
"""

# The models whose reply came out of the form asked, said once each in a process.
_OUT_OF_FORM_SAID: set = set()

# Linear on an opening left open: one with no closing after it takes the rest at once -- no opening after it can
# close -- and is kept, as only a block that reached its closing sets ``real``.
_THINK_RE = re.compile(r"<think>(?:.*?</think>(?P<real>)|.*)", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def _drop_closed(match: re.Match) -> str:
    return "" if match.group("real") is not None else match.group(0)


@dataclass
class ExtractedFact:
    """A single extracted fact and its provenance.

    origin is "llm" when the model produced it and "regex" when the fallback
    did. Only the text, the category and the source reach the store: the
    origin is not kept past the write.
    """

    text: str
    category: str
    origin: str = "llm"


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip())


def _word_count(text: str) -> int:
    return len(text.split())


def _valid_fact_text(text: str) -> bool:
    if len(text) < MIN_FACT_CHARS:
        return False
    n = _word_count(text)
    return 0 < n < MAX_WORDS


def _coerce_category(category: str) -> str:
    cat = (category or "").strip().lower()
    return cat if cat in CATEGORIES else DEFAULT_CATEGORY


def _dedupe_and_cap(facts: list[ExtractedFact]) -> list[ExtractedFact]:
    """Drop case-insensitive duplicates within the batch and cap at MAX_FACTS."""
    seen: set[str] = set()
    out: list[ExtractedFact] = []
    for fact in facts:
        key = fact.text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(fact)
        if len(out) >= MAX_FACTS:
            break
    return out


def parse_extraction_response(raw: str) -> list[ExtractedFact]:
    """Parse the model reply into validated facts. Returns [] on any problem."""
    return _parse_reply(raw)[0]


def _parse_reply(raw: str) -> tuple[list[ExtractedFact], bool]:
    """``(facts, in_form)``: the reply's validated facts, and whether it was in the form asked -- a readable array,
    empty or holding at least one item with a ``fact`` text. A reply with no readable array (prose, broken JSON, a
    thinking block left open), or whose items carry no ``fact`` text at all, is out of form: still the model's
    answer (``FactExtractor._extract``), said once a model."""
    if not raw:
        return [], False
    cleaned = _THINK_RE.sub(_drop_closed, raw)
    cleaned = _FENCE_RE.sub("", cleaned)

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        # Its length, never its words: a reply is drawn from the user's turns, and the log is plain text.
        logger.debug("extraction: no JSON array in a reply of %d characters", len(raw))
        return [], False
    try:
        data = json.loads(cleaned[start : end + 1])
    except (ValueError, RecursionError) as exc:  # malformed, or nested past the parser's depth
        logger.debug("extraction: malformed JSON (%s)", exc)
        return [], False

    if isinstance(data, dict):
        data = data.get("facts", [])
    if not isinstance(data, list):
        return [], False
    in_form = not data or any(isinstance(item, dict) and isinstance(item.get("fact"), str) for item in data)

    facts: list[ExtractedFact] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        value = item.get("fact")
        if not isinstance(value, str):
            continue  # a fact that is no text is none: never written as its spelling ("None", "20260")
        text = _normalize_text(value)
        if not _valid_fact_text(text):
            continue
        facts.append(ExtractedFact(text, _coerce_category(str(item.get("category", ""))), "llm"))
    return _dedupe_and_cap(facts), in_form


# Regex fallback. Conservative patterns over the user's own turns only; each
# capture is rebuilt as a short third-person fact and then validated. Names and
# places require a leading capital so an adjective or nationality is not mistaken
# for a name.

# The lead-in matches both sentence-initial and mid-sentence casing ([Mm], [Ii]);
# the capture stays strictly capitalised (no IGNORECASE) so a lowercase
# adjective or nationality is not mistaken for a name or place.
_NAME_RE = re.compile(r"\b[Mm]y name is ([A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+)?)")
_CALLME_RE = re.compile(r"\b[Cc]all me ([A-Z][a-zA-Z'\-]+)")
_LIVE_RE = re.compile(r"\b[Ii] live in ([A-Z][a-zA-Z'\- ]{1,30}?)(?:[.,!?;\n]|$)")
_FROM_RE = re.compile(r"\b[Ii](?:'m| am) (?:from|based in) ([A-Z][a-zA-Z'\- ]{1,30}?)(?:[.,!?;\n]|$)")
_PREFER_RE = re.compile(r"\bI (?:really )?prefer ([^.,;:!?\n]{2,40})", re.IGNORECASE)
_LIKE_RE = re.compile(r"\bI (?:really )?(?:like|love|enjoy) ([^.,;:!?\n]{2,40})", re.IGNORECASE)
_GOAL_RE = re.compile(r"\bmy goal is to ([^.,;:!?\n]{2,50})", re.IGNORECASE)
_WANT_RE = re.compile(r"\bI want to ([^.,;:!?\n]{2,50})", re.IGNORECASE)


def _clean_capture(value: str) -> str:
    return _normalize_text(value).rstrip(" .,:;!?")


def regex_fallback(messages: list[dict[str, Any]]) -> list[ExtractedFact]:
    """Extract a few obvious facts from the user's turns without a model."""
    candidates: list[ExtractedFact] = []
    for msg in messages:
        if (msg.get("role") or "").lower() != "user":
            continue
        text = str(msg.get("content") or "")

        for match in _NAME_RE.finditer(text):
            candidates.append(ExtractedFact(f"The user's name is {_clean_capture(match.group(1))}", "identity", "regex"))
        for match in _CALLME_RE.finditer(text):
            candidates.append(ExtractedFact(f"The user's name is {_clean_capture(match.group(1))}", "identity", "regex"))
        for match in _LIVE_RE.finditer(text):
            candidates.append(ExtractedFact(f"The user lives in {_clean_capture(match.group(1))}", "identity", "regex"))
        for match in _FROM_RE.finditer(text):
            candidates.append(ExtractedFact(f"The user is from {_clean_capture(match.group(1))}", "identity", "regex"))
        for match in _PREFER_RE.finditer(text):
            candidates.append(ExtractedFact(f"The user prefers {_clean_capture(match.group(1))}", "preference", "regex"))
        for match in _LIKE_RE.finditer(text):
            candidates.append(ExtractedFact(f"The user likes {_clean_capture(match.group(1))}", "preference", "regex"))
        for match in _GOAL_RE.finditer(text):
            candidates.append(ExtractedFact(f"The user's goal is to {_clean_capture(match.group(1))}", "goal", "regex"))
        for match in _WANT_RE.finditer(text):
            candidates.append(ExtractedFact(f"The user wants to {_clean_capture(match.group(1))}", "goal", "regex"))

    valid = [f for f in candidates if _valid_fact_text(f.text)]
    return _dedupe_and_cap(valid)


# The forms the patterns write: each fact's text, its capture's class as the pattern held it and ``_clean_capture``
# left it, and the category it is written under, named. The store keeps no mark of the patterns, so a fact of exactly
# one of these forms is all that tells their leftovers (block 284f); the model can write the same form, and the user
# can have corrected one, so a fact of a form is never set aside unless the user names it.
_NAME_FORM = r"[A-Z][a-zA-Z'\-]+(?: [A-Z][a-zA-Z'\-]+)?"
_PLACE_FORM = r"[A-Z][a-zA-Z'\- ]{0,30}"
_PATTERN_FORMS = (
    ("name", re.compile("The user's name is " + _NAME_FORM), "identity"),
    ("lives", re.compile("The user lives in " + _PLACE_FORM), "identity"),
    ("from", re.compile("The user is from " + _PLACE_FORM), "identity"),
    ("prefers", re.compile(r"The user prefers [^.,;:!?\n]{1,40}"), "preference"),
    ("likes", re.compile(r"The user likes [^.,;:!?\n]{1,40}"), "preference"),
    ("goal", re.compile(r"The user's goal is to [^.,;:!?\n]{1,50}"), "goal"),
    ("wants", re.compile(r"The user wants to [^.,;:!?\n]{1,50}"), "goal"),
)
# A capture of blanks alone, cleaned to nothing: the form's words and the space after them, written as they stand.
_EMPTY_FORMS = {"The user prefers ": ("prefers", "preference"), "The user likes ": ("likes", "preference"),
                "The user's goal is to ": ("goal", "goal"), "The user wants to ": ("wants", "goal")}


def pattern_form(text: Any, category: Any) -> str | None:
    """The name of the form the patterns write that a fact is exactly of, under the category they write it with (its
    spaces as ``_normalize_text`` leaves them, no closing mark, its capture within the pattern's class); None when
    it is of none."""
    if not isinstance(text, str) or not isinstance(category, str):
        return None
    empty = _EMPTY_FORMS.get(text)
    if empty is not None:
        return empty[0] if category == empty[1] else None
    if text != _clean_capture(text):
        return None
    for name, form, written in _PATTERN_FORMS:
        if category == written and form.fullmatch(text) is not None:
            return name
    return None


def shown(items: Any) -> list:
    """The most recent ``MAX_INPUT_MESSAGES`` of ``items``: the turns the model reads, and the same slice of their
    moments (a turn before them never proves a statement)."""
    return list(items)[-MAX_INPUT_MESSAGES:]


def format_conversation(messages: list[dict[str, Any]]) -> str:
    """Render the most recent turns as a plain transcript for the prompt."""
    recent = shown(messages)
    lines: list[str] = []
    for msg in recent:
        role = (msg.get("role") or "user").strip().lower()
        content = _normalize_text(str(msg.get("content") or ""))
        if not content:
            continue
        speaker = "User" if role == "user" else "Assistant"
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines)


class FactExtractor:
    """Background extractor that writes through the coordinated MemoryStore."""

    def __init__(
        self,
        store: Any | None = None,
        *,
        chat_fn: Callable[..., Any] | None = None,
        model: str | None = None,
        fallback_models: list[str] | None = None,
    ) -> None:
        self._store = store
        self._chat_fn = chat_fn
        self._model = model
        self._fallback_models = list(fallback_models) if fallback_models is not None else list(FALLBACK_MODELS)
        # The model chosen, the context and residence it is asked with when it is the machine's (block 284b), and
        # when it was chosen: one value, read and written whole.
        self._choice: tuple | None = None

    # Store resolution (lazy so the module imports in isolation).

    def _get_store(self) -> Any:
        if self._store is None:
            from .dedup import get_memory_store

            self._store = get_memory_store()
        return self._store

    def _get_chat_fn(self) -> Callable[..., Any] | None:
        if self._chat_fn is not None:
            return self._chat_fn
        if _resolve_backend() is None:
            logger.debug("extraction: no inference backend registered; skipping the model pass")
            return None
        return _registry_chat

    def _resolve(self) -> tuple[str | None, tuple | None]:
        """``(model, resident)``: the model the extraction asks -- the one it was given; else the chat model this
        machine names for its librarian, then the first of its list installed, by ``_pick_chat_model``, never an
        installed name no candidate names, never a model that cannot chat (block 284b) -- and ``(num_ctx,
        keep_alive)`` when it is the machine's model, asked as its librarian asks it, else None. With no backend,
        the first of its list, as before. A choice is kept a while as one pair, so two threads never mix halves;
        none, or a name asked unverified, is never kept."""
        if self._model:
            return self._model, None
        now = time.time()
        kept = self._choice
        if kept is not None and (now - kept[2]) < _MODEL_CACHE_TTL:
            return kept[0], kept[1]
        backend = _resolve_backend()
        if backend is None:
            return (self._fallback_models[0] if self._fallback_models else None), None
        machine = _machine_model()
        try:
            listed = backend.list_models()
        except Exception as exc:  # pragma: no cover - runtime listing failures
            logger.debug("extraction: model listing failed (%s)", exc)
            listed = None
        installed = None if listed is None else {
            str(getattr(m, "name", None) or (m.get("name") if isinstance(m, dict) else "") or "")
            for m in listed} - {""}
        chosen, how = _pick_chat_model(installed, self._fallback_models, named=machine[0] if machine else None,
                                       capabilities=getattr(backend, "capabilities", None),
                                       who="the memory's extraction")
        if chosen is None:
            return None, None
        # The machine's model is asked with the context and the residence its librarian asks it with: one load.
        resident = (machine[1], machine[2]) if machine and how in ("named", "unverified") else None
        if how != "unverified":
            self._choice = (chosen, resident, now)
        return chosen, resident

    def _resolve_model(self) -> str | None:
        """The model the extraction asks (``_resolve``)."""
        return self._resolve()[0]

    # Extraction (LLM path, then fallback). Both never raise.

    def extract(
        self, messages: list[dict[str, Any]], *, model: str | None = None, min_messages: int = 2
    ) -> list[ExtractedFact]:
        """Run the model extraction. Returns [] on any failure (never raises).

        ``min_messages`` is the fewest turns worth a model pass: two for a
        conversation, one for the user's typed words alone, where a single
        turn can hold a fact.
        """
        return self._extract(messages, model=model, min_messages=min_messages)[0]

    def _extract(
        self, messages: list[dict[str, Any]], *, model: str | None = None, min_messages: int = 2
    ) -> tuple[list[ExtractedFact], bool]:
        """``(facts, answered)``: ``extract``'s facts, and whether a model answered -- its call returned, whatever
        it said: an empty array, facts the validation drops, or a reply out of the form asked (said once a model,
        its shape and length, never its words). No backend, no model, a call that failed, or too few turns: no
        answer. Never raises."""
        answered = False
        try:
            if not messages or len(messages) < max(1, min_messages):
                return [], False
            chat_fn = self._get_chat_fn()
            if chat_fn is None:
                return [], False
            transcript = format_conversation(messages)
            if not transcript.strip():
                return [], False
            chosen, resident = (model, None) if model else self._resolve()
            if not chosen:
                return [], False
            options = {"temperature": EXTRACTION_TEMPERATURE, "num_predict": MAX_EXTRACTION_TOKENS}
            if resident is not None and chat_fn is _registry_chat:
                # The machine's model, asked as its librarian asks it: the same context, the same residence.
                options["num_ctx"] = resident[0]
                chat_fn = functools.partial(_registry_chat, keep_alive=resident[1])
            started = time.time()
            response = chat_fn(
                model=chosen,
                messages=[
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": "Extract durable facts from this conversation:\n\n" + transcript},
                ],
                options=options,
            )
            answered = True  # the call returned: whatever comes of its reply is the model's answer
            elapsed = time.time() - started
            if elapsed > EXTRACTION_TIMEOUT:
                logger.warning("extraction slow: %.1fs", elapsed)
            raw = _reply_text(response)
            facts, in_form = _parse_reply(raw)
            if not in_form and chosen not in _OUT_OF_FORM_SAID:
                # Said, never written over by the patterns: a model that cannot give the array shows here. Its
                # length alone: the reply is drawn from the user's words, and the log is plain text.
                _OUT_OF_FORM_SAID.add(chosen)
                logger.warning("the memory's extraction: %s answered out of the form asked (%d characters); "
                               "nothing written", chosen, len(raw or ""))
            return facts, True
        except Exception as exc:
            logger.warning("extraction failed, swallowed: %s", exc)
            return [], answered

    def extract_with_fallback(
        self, messages: list[dict[str, Any]], *, model: str | None = None, min_messages: int = 2
    ) -> list[ExtractedFact]:
        """Model extraction first; the regex fallback only when no model answered: none available, the call
        failed, or too few turns. A model that answered -- an empty array, facts the validation dropped, a reply out
        of the form asked -- is its answer: the patterns read the user's turns, not the reply, and cut their
        captures at a fixed width; they never write over a model's judgement."""
        facts, answered = self._extract(messages, model=model, min_messages=min_messages)
        if facts or answered:
            return facts
        try:
            return regex_fallback(messages)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("regex fallback failed, swallowed: %s", exc)
            return []

    # Extraction + storage. Each candidate goes through MemoryStore.add so dedup
    # decides insert, merge or replace. Never raises; one failing add does not abort.

    def extract_and_store(
        self,
        messages: list[dict[str, Any]],
        *,
        source: str = "",
        user_id: str | None = None,
        model: str | None = None,
        min_messages: int = 2,
        endorsed: bool = False,
        said: Any = None,
    ) -> list[tuple[Any, Any]]:
        """Extract and persist; return the (record, decision) pairs that succeeded.

        ``said``: when each of ``messages`` was written (``(at, text)`` pairs, one for one): the store dates each
        fact by the turn the model read that proves it, and a statement the model draws replaces a fact the model
        drew only when said after it (block 284e). Without it, a fact is dated by its write and lands as a merge.

        ``endorsed`` says ``messages`` are the user's typed words alone, so the
        facts drawn from them are the user's own: the fact each lands as is
        adopted by the digest of the text written, when its text is those
        very bytes (a merge into a fact of other text adopts nothing).
        """
        results: list[tuple[Any, Any]] = []
        try:
            facts = self.extract_with_fallback(messages, model=model, min_messages=min_messages)
            if not facts:
                return results
            store = self._get_store()
            provenance = source or "extraction"
            # The moments of the very turns the model read.
            window = {"said": shown(said)} if said is not None else {}
            for fact in facts:
                try:
                    record, decision = store.add(
                        fact.text, fact.category, source=provenance, user_id=user_id, **window
                    )
                    adopt = getattr(store, "adopt", None)
                    if endorsed and callable(adopt) and getattr(record, "text", None) == fact.text:
                        adopt(record.id, hashlib.sha256(str(fact.text).encode("utf-8")).hexdigest(),
                              user_id=user_id)
                    results.append((record, decision))
                except Exception as exc:
                    logger.warning("extraction store.add failed, skipped: %s", exc)
        except Exception as exc:
            logger.warning("extract_and_store failed, swallowed: %s", exc)
        return results

    async def aextract_and_store(
        self,
        messages: list[dict[str, Any]],
        *,
        source: str = "",
        user_id: str | None = None,
        model: str | None = None,
        min_messages: int = 2,
    ) -> list[tuple[Any, Any]]:
        """Awaitable wrapper so the conversation path can create_task this."""
        return self.extract_and_store(messages, source=source, user_id=user_id, model=model,
                                      min_messages=min_messages)


def _reply_text(response: Any) -> str:
    """Pull the assistant text out of an ollama-style chat response."""
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        message = response.get("message") or {}
        if isinstance(message, dict):
            return str(message.get("content") or "")
        return str(response.get("content") or "")
    message = getattr(response, "message", None)
    if message is not None:
        return str(getattr(message, "content", "") or "")
    return ""


# Module-level singleton with a reset for test isolation. The store is resolved
# lazily inside the extractor so this module stays importable in isolation.
_extractor: FactExtractor | None = None


def get_extractor() -> FactExtractor:
    global _extractor
    if _extractor is None:
        _extractor = FactExtractor()
    return _extractor


def reset_extractor() -> None:
    global _extractor
    _extractor = None


def extract_and_store(
    messages: list[dict[str, Any]],
    *,
    source: str = "",
    user_id: str | None = None,
    model: str | None = None,
    min_messages: int = 2,
    endorsed: bool = False,
    said: Any = None,
) -> list[tuple[Any, Any]]:
    """Module-level convenience over the singleton extractor (never raises)."""
    return get_extractor().extract_and_store(
        messages, source=source, user_id=user_id, model=model, min_messages=min_messages, endorsed=endorsed,
        said=said,
    )


def schedule_extraction(
    messages: list[dict[str, Any]],
    *,
    source: str = "",
    user_id: str | None = None,
    model: str | None = None,
) -> Any | None:
    """Fire-and-forget background extraction via asyncio.create_task.

    Returns the task when a running event loop exists; otherwise logs and
    returns None. Never raises, so the conversation path is never broken.
    """
    try:
        import asyncio

        loop = asyncio.get_running_loop()
    except Exception:
        logger.debug("schedule_extraction: no running loop; skipped")
        return None
    try:
        return loop.create_task(
            get_extractor().aextract_and_store(
                messages, source=source, user_id=user_id, model=model
            )
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("schedule_extraction failed, swallowed: %s", exc)
        return None
