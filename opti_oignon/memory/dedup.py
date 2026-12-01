"""Deduplication and coordinated CRUD for Opti-Oignon memory.

Two responsibilities:

1. Double deduplication. On every add, two stages run in order: a Jaccard text
   similarity check at threshold 0.6, then a vector near-duplicate check via the
   vector layer's ``find_similar`` at cosine 0.92. A candidate that trips either
   check lands on the existing fact rather than duplicating it: one the model
   drew from a conversation takes the words of the user's own act that lands
   on it (its text, source and vector), the import of the old store excepted;
   a write the model draws, and any write landing on a fact that is the
   user's, only reinforces it; the same text, spaces collapsed, is only
   reinforced. The text stage runs first because it is cheap and needs no
   embedding.

2. Coordinated CRUD. ``MemoryStore`` wraps the canonical store and the vector
   layer and keeps them consistent: an insert writes to both, a merge reinforces
   the existing fact, an update propagates text and metadata to both, and a
   delete is mirrored (soft delete also drops the vector entry so it stops being
   surfaced, while the canonical row is retained for restore).

The module imports no sibling at module scope (the stores are injected), so it
loads and tests in isolation without ollama or fastapi.
"""

from __future__ import annotations

import inspect
import logging
import re
import threading
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

# Module sentinels (project convention).
checkpoint_before_apply = True
FEATURE_AVAILABLE = True

JACCARD_THRESHOLD = 0.6
COSINE_THRESHOLD = 0.92

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# The sources a fact the model drew from a conversation is written under: the extraction the user asks of one, and
# the capture that runs as one grows. Each names its conversation after the colon, whole, and the conversation's
# deletion erases the fact. Any other source -- written by hand, asked of the agent, a proposal accepted, the old
# store's, whose origin is not known -- is the user's, and stays.
DRAWN_SOURCES = ("extract:", "auto-capture:")


def drawn_from(source: str) -> str | None:
    """The conversation a fact's source says the model drew it from; None for a fact that is the user's."""
    for prefix in DRAWN_SOURCES:
        if source.startswith(prefix) and len(source) > len(prefix):
            return source[len(prefix):]
    return None


# The sources of the user's own acts: a fact written by hand, asked of the agent, or moved from the old store (whose
# origin is not known), and a proposal accepted (``accepted:<id>``). Such an act landing on a fact the model drew
# makes the fact the user's: it takes the act's source, and stays when its conversation goes.
_USERS_OWN = ("manual", "agent", "legacy-import")


def users_own(source: str) -> bool:
    """Whether ``source`` is one of the user's own acts."""
    return source in _USERS_OWN or (source.startswith("accepted:") and len(source) > len("accepted:"))


def forgotten(conversation_id: str) -> bool:
    """Whether this process forgot the conversation: a fact drawn from it is refused, a peer's included."""
    return str(conversation_id) in _FORGOTTEN


class ConversationForgotten(ValueError):
    """A fact drawn from a conversation this process forgot: refused, as its deletion erased the others."""


# The conversations this process forgot: a fact drawn from one is refused, so a capture in flight lands nowhere,
# until a refused deletion hands it back (``unforget_conversation``).
_FORGOTTEN: set[str] = set()
# Held from a write's mark check through its canonical and vector writes, and while a forgetting marks, reads and
# erases: a fact that took it first is erased with the others, one that takes it after is refused.
_WRITE_LOCK = threading.RLock()


def write_lock() -> Any:
    """The facts' write lock: a peer's fact lands under it too (``apply_synced_memory_canonical``), so a forgetting
    that comes erases it, or a check made after the forgetting refuses it."""
    return _WRITE_LOCK


# The writer of the user's own acts whose statement never replaces a fact: the import of the old store, whose last
# written is not the last said.
_NEVER_REPLACES = ("legacy-import",)
_SPACES_RE = re.compile(r"\s+")


# The words a statement's proof reads: letters and digits, the accents kept (never [a-z0-9]+, which splits
# "pr\u00e9f\u00e8re"); the closed list of words that say nothing of a fact, one word of the splitting each. The
# negations stay out of it ("is not vegetarian" brings a word); the French elisions and "utilisateur" are in it.
_WORDS_RE = re.compile(r"[^\W_]+")
STOP_WORDS = frozenset("""a an the and or but of to in on at by for with from as is are was were be been being has have
had do does did this that these those it its i me my you your he she they them their we our user s so if than then
there here who whom which what when where how all any some more most other such very can will just also into about over
after before up down out off again further once only own same too both each few de la le les un une des du et en est
pour que qui dans sur par au aux ce cette ces son sa ses il elle ils elles on se l d j m n t c qu utilisateur
utilisatrice""".split())


def split_words(text: str) -> list[str]:
    """A text's words as a statement's proof reads them, lowered, composed first (a letter typed as a base and its
    accent reads as one letter)."""
    return _WORDS_RE.findall(unicodedata.normalize("NFC", str(text or "")).lower())


def content_words(text: str) -> set[str]:
    """The words of a text that can say something of a fact: its words outside ``STOP_WORDS``."""
    return {word for word in split_words(text) if word not in STOP_WORDS}


def _moment(text: Any) -> datetime | None:
    """An ISO-8601 moment read in UTC -- a naive one read as this machine's local time --, or None (the canonical
    store's ``moment``, word for word: this module imports no sibling at module scope)."""
    if not isinstance(text, str) or not text:
        return None
    try:
        at = datetime.fromisoformat(text)
        return (at if at.tzinfo is not None else at.astimezone()).astimezone(timezone.utc)
    except (ValueError, OverflowError, OSError):  # out of the clock's range reads as none
        return None


def proved_at(statement_words: set[str], window: Any) -> str | None:
    """The moment of the latest typed turn of ``window`` (``(moment, text)`` pairs: the turns the extraction showed),
    by its moment, never by its spelling, that holds every number of a statement and two of its other words ("back
    in 30 minutes" proves no "30 videos"; "4 dogs now" proves no "2 cats and 4 dogs"). None when no turn does."""
    numbers = {word for word in statement_words if word.isdigit()}
    others = statement_words - numbers
    best: tuple | None = None
    for at, text in window or ():
        when = _moment(at)
        if when is None:
            continue
        words = content_words(text)
        if numbers <= words and len(words & others) >= 2 and (best is None or when > best[0]):
            best = (when, at)
    return best[1] if best is not None else None


def window_end(window: Any) -> str | None:
    """The moment of the last typed turn of ``window``, by its moment: an upper bound on when anything the model drew
    from it was said. None when no turn's moment reads."""
    best: tuple | None = None
    for at, _text in window or ():
        when = _moment(at)
        if when is not None and (best is None or when > best[0]):
            best = (when, at)
    return best[1] if best is not None else None


def _bound(target: Any) -> datetime | None:
    """A fact's moment as the dating reads it: when it was said, else its last write (one from before the moment was
    kept); None when neither reads."""
    return _moment(getattr(target, "said_at", None)) or _moment(getattr(target, "updated_at", None))


def said_later(target: Any, text: str, source: str, said: Any) -> str | None:
    """The moment a statement the model drew replaces a fact the model drew (block 284e), or None. Only when it brings
    a number the fact lacks, and a turn of the window the extraction showed, later than the fact's moment, holds every
    number of the statement and two of its other words; the replacement then takes the window's end. Every moment the
    model's statements set is an upper bound, so an error loses an update, never writes an older value over a newer
    one. A change in words alone is never proved: a word a statement brings can be any of its details, met again in
    any later turn. None as well for no window, the user's act or the import of the old store (their own rules), the
    same text."""
    if not said or users_own(source) or source in _NEVER_REPLACES:
        return None
    if drawn_from(str(getattr(target, "source", "") or "")) is None:
        return None
    held_text = str(getattr(target, "text", "") or "")
    if same_text(held_text, text):
        return None
    bound = _bound(target)
    if bound is None:
        return None
    words = content_words(text)
    if not any(word.isdigit() for word in words - content_words(held_text)):
        return None
    proof = _moment(proved_at(words, said))
    return window_end(said) if proof is not None and proof > bound else None


def _said_at(source: str, said: Any) -> str:
    """When a statement was said, as the store keeps it: the user's act, or a writer that hands no window, now; a
    statement the model drew, the last typed turn of the window it was read from -- an upper bound, never the turn
    that seems to say it, which can be an earlier one (a later turn said it tersely) and would let an older value said
    in between replace it."""
    now = datetime.now(timezone.utc).isoformat()
    if users_own(source) or not said:
        return now
    return window_end(said) or now


def _takes(method: Any, keyword: str) -> bool:
    """Whether ``method`` takes ``keyword`` (a store handed in may predate it)."""
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return keyword in parameters or any(p.kind is p.VAR_KEYWORD for p in parameters.values())


def same_text(a: str, b: str) -> bool:
    """Whether two statements are the same text: their bytes, spaces collapsed -- never their set of words, which
    drops the order ("Alice is older than Bob") and every accented letter."""
    return _SPACES_RE.sub(" ", (a or "").strip()) == _SPACES_RE.sub(" ", (b or "").strip())


def replaces(target: Any, text: str, source: str) -> bool:
    """Whether a statement landing on ``target`` replaces it: the target was drawn by the model from a conversation,
    the statement is another text, and its writer is one of the user's own acts -- by hand, through the agent, a
    proposal accepted -- never the import of the old store. A write the model draws merges, as the last written is
    not the last said (a capture re-reads the last turns of its conversation: an older value would come back); a fact
    that is the user's is never rewritten by a write that lands on it."""
    return (drawn_from(str(getattr(target, "source", "") or "")) is not None and users_own(source)
            and source not in _NEVER_REPLACES and not same_text(str(getattr(target, "text", "") or ""), text))


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def jaccard_similarity(a: str, b: str) -> float:
    """Token-set Jaccard similarity in [0, 1]."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    intersection = len(ta & tb)
    union = len(ta | tb)
    return intersection / union if union else 0.0


@dataclass
class DedupDecision:
    """The outcome of a duplicate check.

    action is "insert", "merge" (the existing fact reinforced, its text kept) or
    "replace" (a fact the model drew took the user's words); on a merge or a
    replacement, target_id names the existing fact, reason is "jaccard" or
    "cosine", and score is the similarity that tripped it.
    """

    action: str
    target_id: str | None = None
    reason: str = ""
    score: float = 0.0
    # The existing fact's text as the search read it: a replacement takes place only while the fact still reads so.
    seen: str | None = None


class MemoryDeduplicator:
    """The two-stage duplicate finder over the canonical and vector layers."""

    def __init__(
        self,
        canonical: Any,
        vector: Any,
        *,
        jaccard_threshold: float = JACCARD_THRESHOLD,
        cosine_threshold: float = COSINE_THRESHOLD,
        top_k: int = 5,
    ) -> None:
        self._canonical = canonical
        self._vector = vector
        self._jaccard_threshold = jaccard_threshold
        self._cosine_threshold = cosine_threshold
        self._top_k = top_k

    def find_duplicate(
        self,
        text: str,
        *,
        embedding: list[float] | None = None,
        user_id: str | None = None,
    ) -> DedupDecision:
        # Stage 1: Jaccard over the user's active facts (cheap, no embedding).
        best_id: str | None = None
        best_score = 0.0
        best_text: str | None = None
        for record in self._canonical.list(active_only=True, user_id=user_id):
            score = jaccard_similarity(text, record.text)
            if score >= self._jaccard_threshold and score > best_score:
                best_id, best_score, best_text = record.id, score, record.text
        if best_id is not None:
            return DedupDecision("merge", best_id, "jaccard", best_score, best_text)

        # Stage 2: cosine near-duplicate via the vector layer.
        if embedding is not None:
            neighbours = self._vector.find_similar(
                embedding,
                user_id=user_id,
                top_k=self._top_k,
                threshold=self._cosine_threshold,
            )
            if neighbours:
                top = neighbours[0]
                try:
                    seen = getattr(self._canonical.get(top.id, user_id=user_id), "text", None)
                except Exception:  # noqa: BLE001 - unread: decided again under the lock
                    seen = None
                return DedupDecision("merge", top.id, "cosine", top.similarity, seen)

        return DedupDecision("insert")


class MemoryStore:
    """Coordinated facade keeping the canonical store and vector layer in sync."""

    def __init__(
        self,
        canonical: Any,
        vector: Any,
        *,
        deduplicator: MemoryDeduplicator | None = None,
    ) -> None:
        self._canonical = canonical
        self._vector = vector
        self._dedup = (
            deduplicator
            if deduplicator is not None
            else MemoryDeduplicator(canonical, vector)
        )

    def _uid(self, user_id: str | None) -> str:
        return self._canonical.resolve_user(user_id)

    def resolve_user(self, user_id: str | None = None) -> str:
        """Resolve the effective user id through the canonical store.

        Exposed so a coordinating layer (e.g. curation) can key its own state by
        the same resolved id the store uses, without touching the canonical
        store directly.
        """
        return self._uid(user_id)

    def _embed(self, text: str, embedding: list[float] | None) -> list[float] | None:
        if embedding is not None:
            return list(embedding)
        return self._vector.embed(text)

    # Create (with dedup)

    def add(
        self,
        text: str,
        category: str = "fact",
        *,
        source: str = "",
        user_id: str | None = None,
        embedding: list[float] | None = None,
        claim: bool = True,
        said: Any = None,
    ) -> tuple[Any, DedupDecision]:
        """Add a fact unless it duplicates an existing one, in which case merge.

        Returns the resulting record and the dedup decision. A fact the model
        drew takes the words of the user's own act that lands on it
        (``replaces``): its text, its source and its vector, reinforced, the
        decision ``replace``; its endorsement named the old text and falls with
        it, and the writer adopts the new one. Otherwise a merge
        keeps the existing fact's text, and so its endorsement or the lack of
        one: a writer that adopts what it wrote adopts the bytes it wrote, never
        the existing fact's. A fact drawn from a conversation this process
        forgot raises ``ConversationForgotten``, nothing written. One of the
        user's own acts merged into a fact the model drew makes it theirs
        (``claim``), unless ``claim`` is False; a fact erased or put in the
        trash meanwhile takes no merge, and the fact is written anew.
        """
        uid = self._uid(user_id)
        emb = self._embed(text, embedding)
        decision = self._dedup.find_duplicate(text, embedding=emb, user_id=uid)
        # The text the decision was made on: a fact rewritten before the lock below is decided on again. A finder
        # that does not say it (one handed in) is taken at its word, as before.
        seen = getattr(decision, "seen", None)

        with _WRITE_LOCK:
            drawn = drawn_from(source)
            if drawn is not None and drawn in _FORGOTTEN:
                raise ConversationForgotten(f"conversation {drawn} was deleted; a fact drawn from it is not kept")
            if decision.action == "merge" and decision.target_id is not None:
                target = self._canonical.get(decision.target_id, user_id=uid)
                if target is not None and seen is not None and not same_text(str(getattr(target, "text", "") or ""),
                                                                             seen):
                    # Another writer changed it since: no longer the duplicate found. Decided again on what the
                    # store reads now (reads alone, the embedding already in hand).
                    decision = self._dedup.find_duplicate(text, embedding=emb, user_id=uid)
                    target = (self._canonical.get(decision.target_id, user_id=uid)
                              if decision.action == "merge" and decision.target_id is not None else None)
                if target is not None and getattr(target, "active", True):
                    # The user's act replaces at its moment; a statement the model drew, at its window's end, when a
                    # new number of it was said after the fact (``said_later``).
                    stated = (datetime.now(timezone.utc).isoformat() if replaces(target, text, source)
                              else said_later(target, text, source, said))
                    if stated is not None:
                        record = self._replace(target, text, category, source, emb, uid, stated)
                        if record is not None:
                            return record, DedupDecision("replace", target.id, decision.reason, decision.score)
                        # Out of service or changed between the read and the write: as it reads now, a merge or
                        # a write anew below.
                        target = self._canonical.get(target.id, user_id=uid)
                if target is not None and getattr(target, "active", True):
                    # Conservative merge: reinforce the existing fact, keep its text.
                    self._canonical.touch(target.id, user_id=uid)
                    self._said_again(target, source, said, uid)
                    if claim:
                        self.claim(target.id, source, user_id=uid)
                    return self._canonical.get(target.id, user_id=uid), decision
                decision = DedupDecision("insert")
            dated = {"said_at": _said_at(source, said)} if _takes(self._canonical.add, "said_at") else {}
            record = self._canonical.add(text, category, source=source, user_id=uid, **dated)
            if emb is not None:
                self._vector.add(
                    record.id,
                    text,
                    embedding=emb,
                    user_id=record.user_id,
                    category=record.category,
                    source=source,
                )
        return record, decision

    def _said_again(self, target: Any, source: str, said: Any, uid: str) -> None:
        """A statement the model drew that lands on a fact the model drew without replacing it moves the fact's moment
        forward to its own, never back, and never from a moment that does not read: what the fact says was said again
        by then, so an older value read after is not said after it. On this device alone (``said_again``: never
        published), and only on the fact as it was judged and in service (another writer meanwhile: left as it is). A
        store handed in that cannot do it is left as it is."""
        if users_own(source) or drawn_from(str(getattr(target, "source", "") or "")) is None:
            return
        advance = getattr(self._canonical, "said_again", None)
        if not callable(advance):
            return
        bound, stated = _bound(target), _said_at(source, said)
        at = _moment(stated)
        if bound is None or at is None or at <= bound:
            return
        advance(target.id, stated, user_id=uid,
                held=(str(target.text), str(target.source), getattr(target, "said_at", None)))

    def _replace(self, target: Any, text: str, category: str, source: str, emb: list[float] | None,
                 uid: str, said_at: str | None = None) -> Any | None:
        """A newer statement written over a fact the model drew, under the writes' lock: the user's act (which makes
        the fact theirs) or a statement the model drew said after the fact (which takes it to its conversation, whose
        deletion then erases it). Its text, its source, its moment (``said_at``), its category kept, only while the
        fact is in service and reads as it was judged (another process may have changed it); then its vector -- the
        statement's own embedding, the one the duplicate search used; with none, or a layer that fails, this device's
        vector of the old text is dropped and the add stays owed (``settle_vectors``): never the vector of another
        text. The add is owed before the text changes and settled once the vector is the new text's, so no failure in
        between leaves the old vector unowed. Reinforced last. None when the fact left service or changed meanwhile."""
        owe = getattr(self._canonical, "owe_vector", None)
        settle = getattr(self._canonical, "settle_vector", None)
        if callable(owe):
            owe(target.id, "add")
        dated = {"said_at": said_at} if said_at is not None else {}
        record = self._canonical.update(target.id, user_id=uid, active_only=True,
                                        unchanged=(str(target.text), str(target.source)), text=text, source=source,
                                        **dated)
        if record is None:
            if callable(settle):
                settle(target.id)  # the fact left service: nothing written, nothing owed by this write
            return None
        held = False
        if emb is not None:
            try:
                self._write_vector(target.id, text, emb, user_id=record.user_id, category=record.category,
                                   source=source)
                held = True
            except Exception as exc:  # noqa: BLE001 - owed below, never another text's vector kept
                logger.warning("fact %s: its new vector could not be written (%s); owed", target.id,
                               type(exc).__name__)
        if held:
            if callable(settle):
                settle(target.id)
        else:
            try:
                self._vector.delete(target.id, user_id=uid)
            except Exception as exc:  # noqa: BLE001 - the owed add replaces it at the next pass
                logger.warning("fact %s: the old text's vector could not be dropped (%s); its add is owed",
                               target.id, type(exc).__name__)
        try:
            self._canonical.touch(target.id, user_id=uid)
        except Exception as exc:  # noqa: BLE001 - a reinforcement lost, the statement written
            logger.warning("fact %s: replaced, not reinforced (%s)", target.id, type(exc).__name__)
        return self._canonical.get(target.id, user_id=uid)

    def _write_vector(self, fact_id: str, text: str, embedding: list[float], *, user_id: Any, category: str,
                      source: str) -> None:
        """``fact_id``'s vector made ``text``'s, ``embedding`` its vector: the one held replaced (an add of an id
        held is skipped by the layer), else added."""
        reader = getattr(self._vector, "get", None)
        held = reader(fact_id) if callable(reader) else None
        if held is not None:
            self._vector.update(fact_id, text=text, embedding=embedding, user_id=user_id, category=category,
                                source=source)
        else:
            self._vector.add(fact_id, text, embedding=embedding, user_id=user_id, category=category, source=source)

    # Read (canonical is the source of truth)

    def get(self, fact_id: str, *, user_id: str | None = None) -> Any | None:
        return self._canonical.get(fact_id, user_id=self._uid(user_id))

    def list(
        self,
        *,
        category: str | None = None,
        active_only: bool = True,
        user_id: str | None = None,
        order_by: str = "created_at",
        descending: bool = True,
        limit: int | None = None,
    ) -> list[Any]:
        return self._canonical.list(
            category=category,
            active_only=active_only,
            user_id=self._uid(user_id),
            order_by=order_by,
            descending=descending,
            limit=limit,
        )

    def count(self, *, active_only: bool = True, user_id: str | None = None) -> int:
        return self._canonical.count(active_only=active_only, user_id=self._uid(user_id))

    # Update (mirrored)

    def update(
        self,
        fact_id: str,
        *,
        text: str | None = None,
        category: str | None = None,
        source: str | None = None,
        user_id: str | None = None,
        embedding: list[float] | None = None,
    ) -> Any | None:
        uid = self._uid(user_id)
        fields: dict[str, Any] = {}
        if text is not None:
            fields["text"] = text
        if category is not None:
            fields["category"] = category
        if source is not None:
            fields["source"] = source

        vector_embedding = embedding
        if text is not None and vector_embedding is None:
            vector_embedding = self._vector.embed(text)
        owe = getattr(self._canonical, "owe_vector", None) if text is not None else None
        settle = getattr(self._canonical, "settle_vector", None)
        with _WRITE_LOCK:
            # A fact in the trash is not edited: an edit would restart the days it waits there. (A fact not there
            # is the canonical update's to say.)
            reader = getattr(self._canonical, "get", None)
            current = reader(fact_id, user_id=uid) if callable(reader) else None
            if current is not None and not getattr(current, "active", True):
                return None
            if callable(owe):
                # A text that changes owes its vector first: no failure below leaves the old text's vector unowed.
                owe(fact_id, "add")
            record = self._canonical.update(fact_id, user_id=uid, **fields)
            if record is None:
                if callable(owe) and callable(settle):
                    settle(fact_id)
                return None
        # After the lock: an update re-creates no vector a forgetting erased meanwhile, and the embedder, asked
        # again when it gave nothing before, is never called under the lock. A new text with no embedding, or a
        # layer that fails, drops the old text's vector, its add left owed: never the vector of another text.
        drop = getattr(self._vector, "delete", None)
        if text is not None and vector_embedding is None:
            if callable(drop):
                drop(fact_id, user_id=uid)
            return record
        try:
            written = self._vector.update(
                fact_id,
                text=text,
                embedding=vector_embedding,
                category=category,
                source=source,
                user_id=uid,
            )
        except Exception:
            if text is not None and callable(drop):
                try:
                    drop(fact_id, user_id=uid)
                except Exception as exc:  # noqa: BLE001 - the owed add replaces it at the next pass
                    logger.warning("fact %s: the old text's vector could not be dropped (%s); its add is owed",
                                   fact_id, type(exc).__name__)
            raise
        if written and callable(owe) and callable(settle):
            settle(fact_id)
        return record

    def claim(self, fact_id: str, source: str, *, user_id: str | None = None) -> bool:
        """One of the user's own acts (``source``) lands on a fact: one the model drew becomes theirs, written under
        the act's source, and stays when its conversation goes; whether it was claimed."""
        if not users_own(source):
            return False
        uid = self._uid(user_id)
        with _WRITE_LOCK:
            reader = getattr(self._canonical, "get", None)
            record = reader(fact_id, user_id=uid) if callable(reader) else None
            # A fact in the trash is left as it is: restored, it can be made theirs.
            if record is None or not getattr(record, "active", True) or drawn_from(record.source) is None:
                return False
            return self.update(fact_id, source=source, user_id=uid) is not None

    def settle_vectors(self) -> int:
        """Settle what the vector layer owes the facts a peer changed (``owed_vectors``): drop the vector of a fact
        out of service or erased, give back the vector of a fact back in service; how many settled. A layer that
        fails keeps them owed, for the next pass."""
        settled = 0
        for fact_id, act in self._canonical.owed_vectors():
            try:
                fact = self._canonical.by_id(fact_id)
                embedding = None
                if act == "add" and fact is not None and fact.active:
                    embedding = self._vector.embed(fact.text)
                with _WRITE_LOCK:
                    # Judged on the fact as it reads now, under the lock: a write made while the embedder was asked
                    # is never undone, and a debt it left is kept.
                    current = self._canonical.by_id(fact_id)
                    if current is None or not current.active:
                        if act == "drop":
                            self._vector.delete(fact_id)
                        self._canonical.settle_vector(fact_id)
                        settled += 1
                        continue
                    reader = getattr(self._vector, "get", None)
                    held = reader(fact_id) if callable(reader) else None
                    other = held is not None and (held.get("document") if isinstance(held, dict) else None) != \
                        current.text
                    if other:
                        # A vector of another text: never kept, whatever is owed.
                        self._vector.delete(fact_id)
                    if act == "drop":
                        if other:
                            self._canonical.owe_vector(fact_id, "add")  # in service: its own text's vector owed
                            continue
                    elif fact is None or current.text != fact.text or embedding is None:
                        continue  # changed meanwhile, or no vector for the text now: the add stays owed
                    else:
                        # Over a vector held of another text (a replacement, a peer's edit): replaced, never kept.
                        self._write_vector(current.id, current.text, embedding, user_id=current.user_id,
                                           category=current.category, source=current.source)
                    self._canonical.settle_vector(fact_id)
                settled += 1
            except Exception as exc:  # noqa: BLE001 - owed still, for the next pass
                logger.warning("fact %s: the vector it is owed could not be settled (%s: %s); the next pass tries "
                               "again", fact_id, type(exc).__name__, exc)
        return settled

    def touch(self, fact_id: str, *, user_id: str | None = None) -> bool:
        return self._canonical.touch(fact_id, user_id=self._uid(user_id))

    def adopt(self, fact_id: str, digest: str, *, user_id: str | None = None) -> bool:
        """The user's endorsement of a fact's text, named by its digest (see the canonical store)."""
        return self._canonical.adopt(fact_id, digest, user_id=self._uid(user_id))

    def unendorsed(self, *, user_id: str | None = None) -> list:
        """The active facts the user has not endorsed as they read now."""
        return self._canonical.unendorsed(user_id=self._uid(user_id))

    # Delete (mirrored); soft delete drops the vector entry, keeps the row

    def soft_delete(self, fact_id: str, *, user_id: str | None = None) -> bool:
        uid = self._uid(user_id)
        ok = self._canonical.soft_delete(fact_id, user_id=uid)
        if ok:
            self._vector.delete(fact_id, user_id=uid)
        return ok

    def restore(self, fact_id: str, *, user_id: str | None = None) -> bool:
        uid = self._uid(user_id)
        held = self._canonical.get(fact_id, user_id=uid)
        embedding = self._vector.embed(held.text) if held is not None else None
        # Under the writes' lock: a forgetting that comes erases the row and the vector this gives back together.
        with _WRITE_LOCK:
            ok = self._canonical.restore(fact_id, user_id=uid)
            if ok and embedding is not None:
                record = self._canonical.get(fact_id, user_id=uid)
                # A vector only for the text it was made from.
                if record is not None and record.text == held.text:
                    # Over a vector held of another text (a peer's change while it was in the trash): replaced.
                    self._write_vector(record.id, record.text, embedding, user_id=record.user_id,
                                       category=record.category, source=record.source)
        return ok

    def hard_delete(self, fact_id: str, *, user_id: str | None = None) -> bool:
        uid = self._uid(user_id)
        ok = self._canonical.hard_delete(fact_id, user_id=uid)
        self._vector.delete(fact_id, user_id=uid)
        return ok

    def erase(self, fact_id: str) -> bool:
        """Erase a fact still in the trash, by its id whoever owns it -- its row, then its vector, the peers told;
        whether its row went. The row goes only while the fact is in the trash: one restored meanwhile stays, with
        the vector its restore gave it."""
        gone = self._canonical.erase(fact_id, trashed_only=True)
        if gone:
            self._vector.delete(fact_id)
        return gone

    def trashed_before(self, cutoff: str) -> list[tuple[str, str]]:
        """The id and the owner of every fact in the trash since ``cutoff`` or before (the canonical store's)."""
        return self._canonical.trashed_before(cutoff)

    def empty_log(self, what: str) -> None:
        """Empty the facts' write-ahead log after an erasure, never waiting (the canonical store's)."""
        self._canonical.empty_log(what)

    # Forget a deleted conversation

    def forget_conversation(self, conversation_id: str) -> int:
        """Erase every fact the model drew from a deleted conversation -- in service or in the trash, every user's
        -- with its vector, the peers told; how many. What is erased is overwritten and the log emptied; a failure
        raises. From the start, no fact drawn from the conversation is taken in this process (``_FORGOTTEN``),
        unless the forgetting fails."""
        cid = str(conversation_id)
        try:
            with _WRITE_LOCK:
                # Marked under the writes' lock: a fact that took it first is erased below, one that takes it after
                # is refused.
                _FORGOTTEN.add(cid)
                return self._erase_drawn(cid)
        except BaseException:
            _FORGOTTEN.discard(cid)
            raise

    def _erase_drawn(self, conversation_id: str) -> int:
        return _erase_drawn(self._canonical, self._vector, conversation_id)


# Module-level singleton with a reset for test isolation. The sibling stores are
# imported lazily here so this module stays importable in isolation.
_memory_store: MemoryStore | None = None


def get_memory_store() -> MemoryStore:
    global _memory_store
    if _memory_store is None:
        from .canonical_store import get_canonical_store
        from .vector_store import get_vector_store

        _memory_store = MemoryStore(get_canonical_store(), get_vector_store())
    return _memory_store


def reset_memory_store() -> None:
    global _memory_store
    _memory_store = None


def _erase_drawn(canonical: Any, vector: Any, conversation_id: str) -> int:
    """Erase every fact the model drew from the conversation, its vector first; with no vector layer open (``vector``
    None), its vector is owed before its row goes, so an end between the two leaves it owed. Then the log emptied."""
    held = canonical.held_under(prefix + conversation_id for prefix in DRAWN_SOURCES)
    for fact_id, _owner in held:
        if vector is not None:
            vector.delete(fact_id)
        else:
            canonical.owe_vector(fact_id, "drop")
        canonical.erase(fact_id)
    # Always, even with nothing held: the user's words that replaced one of its facts took the fact out of it, and its
    # older words still lie in the log and in the answers the caches keep (each erasure above emptied those already).
    canonical.empty_log(f"the facts drawn from conversation {conversation_id} erased", answers=not held)
    return len(held)


def forget_conversation(conversation_id: str) -> int:
    """Erase the facts the model drew from a deleted conversation; how many (``MemoryStore.forget_conversation``).

    A process that never opened the facts whole erases their rows through the canonical store alone, their vectors
    dropped if the layer is open here and owed to the trash's next pass if not; one that finds no file of them has
    nothing to erase, and creates none. Either way it refuses, from now on, a fact drawn from the conversation.
    """
    cid = str(conversation_id)
    with _WRITE_LOCK:
        if _memory_store is None:
            from .canonical_store import _default_db_path, get_canonical_store, open_vector_layer

            _FORGOTTEN.add(cid)
            if not _default_db_path().exists():
                return 0
            try:
                return _erase_drawn(get_canonical_store(), open_vector_layer(), cid)
            except BaseException:
                _FORGOTTEN.discard(cid)
                raise
        return get_memory_store().forget_conversation(cid)


def unforget_conversation(conversation_id: str) -> None:
    """Take facts drawn from the conversation again: its deletion was refused, and it stays."""
    _FORGOTTEN.discard(str(conversation_id))
