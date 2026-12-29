#!/usr/bin/env python3
"""
CONVERSATION - OPTI-OIGNON 1.3.0
=================================

Multi-turn conversation management with SQLite storage.

Replaces the single-turn JSON history with proper conversation
tracking, supporting multi-turn exchanges, search, and migration
from the legacy history format.

Features:
    - SQLite-backed conversation and message storage
    - CRUD operations for conversations
    - Token estimation per message (via context_manager)
    - Full-text search across conversations
    - Migration from legacy JSON history
    - Thread-safe database access
    - Ollama-ready message format output

Author: Leon
"""

import functools
import hashlib
import json
import logging
import sqlite3
import sys
import threading
import uuid
from dataclasses import asdict, dataclass, field
from dataclasses import replace as _replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from opti_oignon.db_utils import safe_connect

from .config import DATA_DIR

# Real app version for export metadata (was hardcoded "1.6.3")
try:
    from .__version__ import __version__ as _APP_VERSION
except ImportError:  # pragma: no cover - standalone module loading
    _APP_VERSION = "0.0.0"

logger = logging.getLogger(__name__)

# ============================================================================
# Data-at-rest encryption
# ============================================================================

try:
    from .encryption import decrypt_field as _decrypt
    from .encryption import encrypt_field as _encrypt
    _HAS_ENCRYPTION = True
except ImportError:
    _HAS_ENCRYPTION = False
    def _encrypt(v: str) -> str: return v  # type: ignore[misc]
    def _decrypt(v: str) -> str: return v  # type: ignore[misc]

try:
    from .encryption import _ENCRYPTED_PREFIX_V1, _ENCRYPTED_PREFIX_V2
    _ENCRYPTED_PREFIXES = (_ENCRYPTED_PREFIX_V2, _ENCRYPTED_PREFIX_V1)
except ImportError:
    # Loaded alone, or beside a stand-in encryption module: the prefixes the field
    # encryption writes (a contract holds them equal to encryption.py's).
    _ENCRYPTED_PREFIXES = ("ENC2:", "ENC:")


def _refuse_while_encryption_refuses() -> None:
    """Raise the field encryption's refusal (``encryption.field_refusal``) while
    it refuses, before a write that may hold a field; nothing where this store
    was loaded beside no encryption module that says one."""
    try:
        from .encryption import EncryptionUnavailable, field_refusal
    except ImportError:
        return
    try:
        reason = field_refusal()
    except Exception as exc:
        raise EncryptionUnavailable(
            f"the field encryption cannot be built ({type(exc).__name__}): nothing is written in clear") from exc
    if reason:
        raise EncryptionUnavailable(reason)


# What a message's metadata holds in the store encrypted, as its words are:
# the addresses of the pages a web search gave say what was looked for, and
# the plugins' text is the answer's own words, changed; a pipeline's record
# holds what each of its steps wrote; the quotations are sentences of the
# person's files.
_SEALED_METADATA = ("web_sources", "plugin_text", "pipeline_run", "quotations")


def _sealed_metadata(metadata: dict[str, Any] | None) -> str:
    """A message's metadata as the store writes it, its sealed part encrypted."""
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    for key in _SEALED_METADATA:
        if metadata.get(key):
            metadata[key] = _encrypt(json.dumps(metadata[key]))
    return json.dumps(metadata)


def _opened_metadata(metadata: Any) -> dict[str, Any]:
    """A row's metadata with its sealed part read back; a part that cannot be
    read is left out, and the message reads without it."""
    if not isinstance(metadata, dict) or not any(key in metadata for key in _SEALED_METADATA):
        return metadata
    metadata = dict(metadata)
    for key in _SEALED_METADATA:
        if key not in metadata:
            continue
        sealed = metadata.pop(key)
        try:
            metadata[key] = json.loads(_decrypt(sealed))
        except Exception as exc:
            logger.warning("a message's %s cannot be read (%s)", key.replace("_", " "), type(exc).__name__)
    return metadata


def _encryption_refusal(exc: BaseException) -> str | None:
    """The reason when ``exc`` is the field encryption's refusal to write in clear
    (``encryption.EncryptionUnavailable``), else None: asked by its class's name,
    as ``encryption._wiped`` asks."""
    if type(exc).__name__ == "EncryptionUnavailable" and type(exc).__module__ == "opti_oignon.encryption":
        return str(exc)
    return None

# ============================================================================
# Automatic titles
# ============================================================================

try:
    from . import conversation_titles as _titles
except ImportError:
    # Loaded alone where a suite does not seed it: no automatic title, the store
    # as it was before titles.
    _titles = None

# The placeholder a conversation is born with (a contract holds it equal to
# conversation_titles.PLACEHOLDER), and the configuration of the titles.
_PLACEHOLDER = "New conversation"
_TITLES_PATH = Path(__file__).resolve().parent / "config" / "titles.yaml"
_titles_read: dict[str, Any] = {"done": False, "config": None}
_titles_lock = threading.Lock()

# The three columns that carry where a title came from, the digest of the
# typed words that made it and the id of their turn, as an older file gains
# them. The default is the closed position: a writer that forgets the source
# writes a title nothing replaces.
_CONVERSATION_TITLE_COLUMNS = (
    ("title_source", "TEXT NOT NULL DEFAULT 'legacy'"),
    ("title_basis", "TEXT NOT NULL DEFAULT ''"),
    ("title_turn", "TEXT NOT NULL DEFAULT ''"),
)


def _titles_config():
    """The titles configuration, read once from config/titles.yaml.

    None -- no automatic title -- when the titles module is absent, or the file
    cannot be read or holds what the loader refuses; said once, by name, never
    with the file's content.
    """
    if _titles is None:
        return None
    # Read once, under a lock: a second first caller waits for the reading
    # rather than taking titles off while it runs.
    with _titles_lock:
        if not _titles_read["done"]:
            try:
                import yaml

                with open(_TITLES_PATH, encoding="utf-8") as handle:
                    shipped = _titles.read_config(yaml.safe_load(handle))
                _titles_read["config"] = _with_local_refine(shipped)
            except _titles.TitlesConfigError as exc:
                logger.warning("Automatic titles off: %s refused (%s)", _TITLES_PATH.name, exc)
            except Exception as exc:
                logger.warning("Automatic titles off: %s cannot be read (%s)", _TITLES_PATH.name,
                               type(exc).__name__)
            _titles_read["done"] = True
    return _titles_read["config"]


def _with_local_refine(cfg: Any) -> Any:
    """``cfg`` with what the machine sets for the refinement in local.yaml beside titles.yaml, never committed: its
    switch and its model (``titles: {refine: {enabled: <bool>, model: <name>}}``).

    A missing file sets nothing. One that cannot be read or does not parse, a top level that is no mapping, and a
    value the reader refuses set nothing for what they touch, each said by name, never with the file's content; what
    titles.yaml says stands. Read with titles.yaml, once.
    """
    local = _TITLES_PATH.with_name("local.yaml")
    stands = "the refinement stands as titles.yaml says"
    try:
        text = local.read_text(encoding="utf-8")
    except FileNotFoundError:
        return cfg
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("%s cannot be read (%s): %s", local.name, type(exc).__name__, stands)
        return cfg
    try:
        import yaml

        data = yaml.safe_load(text)
    except Exception as exc:
        logger.warning("%s does not parse (%s): %s", local.name, type(exc).__name__, stands)
        return cfg
    if data is None:
        return cfg
    if not isinstance(data, dict):
        logger.warning("%s holds no mapping: %s", local.name, stands)
        return cfg
    refine, reasons = _titles.local_refine(data.get("titles"), cfg.refine)
    for reason in reasons:
        logger.warning("%s %s: %s", local.name, reason, stands)
    return _replace(cfg, refine=refine)


def _title_read(stored: str | None) -> str:
    """A stored title as it is served: decrypted; one still encrypted -- no key, another key, a value that does not
    decrypt -- is served empty, never as ciphertext, and never fails the read it is part of."""
    try:
        title = _decrypt(stored) if isinstance(stored, str) else ""
    except Exception:
        return ""
    return "" if not isinstance(title, str) or title.startswith(_ENCRYPTED_PREFIXES) else title


def _key_loaded() -> bool:
    """Whether the field key is loaded; True when it cannot be told (every title is then tried)."""
    try:
        from .encryption import get_encryption_manager

        return bool(get_encryption_manager().has_key)
    except Exception:
        return True


def _title_reader():
    """``_title_read`` for one listing: when a title does not decrypt and the field key is not loaded, the other
    encrypted titles of the listing are served empty without being tried -- a keyless listing logs one failure, not
    one per title. With the key loaded, a title that does not decrypt is that title's alone: every other is read."""
    keyless = [False]

    def read(stored):
        sealed = isinstance(stored, str) and stored.startswith(_ENCRYPTED_PREFIXES)
        if sealed and keyless[0]:
            return ""
        title = _title_read(stored)
        if sealed and not title and not _key_loaded():
            keyless[0] = True
        return title

    return read


def _turn_read(stored: Any) -> Any:
    """A stored user turn's content as the title rule reads it: decrypted, or ``SEALED`` when it could not be -- its
    decryption failed, or left it as stored with its encryption prefix. A turn typed beginning as a ciphertext does
    is stored as typed by the field encryption and cannot be told from one: it is sealed too."""
    if not isinstance(stored, str):
        return stored
    try:
        plain = _decrypt(stored)
    except Exception:
        return _titles.SEALED
    if not isinstance(plain, str) or (stored.startswith(_ENCRYPTED_PREFIXES) and plain == stored):
        return _titles.SEALED
    return plain


def _holds_basis(sealed: Any, messages: Any) -> bool | None:
    """Whether one of a sync payload's user turns holds the typed words a local title came from -- the digest the
    title keeps, decrypted, against each turn's typed words and its whole content, a withdrawn turn aside: True,
    False, or None when it cannot be told (the digest does not decrypt here, or a turn arrived still sealed: its
    sender could not read it)."""
    if _titles is None:
        return None
    basis = _title_read(sealed)
    if not basis:
        return None
    # The apply stores no turn from a payload whose messages are not a list.
    unknown = False
    for message in messages if isinstance(messages, list) else []:
        if not isinstance(message, dict) or message.get("role") != "user" \
                or not isinstance(message.get("content"), str):
            continue
        context = message.get("context")
        if isinstance(context, list) and "withdrawn" in context:
            continue
        content = message["content"]
        if content.startswith(_ENCRYPTED_PREFIXES):
            unknown = True
            continue
        segments = message.get("segments") if isinstance(message.get("segments"), list) else []
        origin = message.get("origin") if isinstance(message.get("origin"), str) else "typed"
        typed = _titles.typed_text(content, origin, segments)
        if basis in {_titles.basis_of(typed), _titles.basis_of(content.strip())}:
            return True
    return None if unknown else False


_RULE_PRINT: list[str] = []


def _rule_print() -> str:
    """The digest of the titles module's code as this process loaded it; "" when it cannot be read."""
    if not _RULE_PRINT:
        try:
            with open(_titles.__file__, "rb") as handle:
                _RULE_PRINT.append(hashlib.sha256(handle.read()).hexdigest())
        except Exception:
            _RULE_PRINT.append("")
    return _RULE_PRINT[0]


def _titles_print(cfg: Any) -> str:
    """What a title is drawn under: the settings and the rule's code, digested -- either changed, and every title
    the rule drew, every placeholder it settled, is read again."""
    return hashlib.sha256((_titles.settings_digest(cfg.derive) + _rule_print()).encode("ascii")).hexdigest()[:16]


def _settled_mark(cfg: Any) -> str:
    """What a placeholder's title_turn says once every turn the rule reads was read and none titles."""
    return "-" + _titles_print(cfg)


def _turn_mark(turn: Any, cfg: Any) -> str:
    """What an automatic title's title_turn says: the id of the turn it came from, and what it was drawn under."""
    return f"{turn}:{_titles_print(cfg)}"


def _received_title(title: Any) -> str | None:
    """A title another device sent, as this one keeps it: one line, cut at the manual bound; None when there is none
    to keep -- absent, empty (its sender could not read it), nothing of it draws, or it begins as a ciphertext."""
    if not isinstance(title, str):
        return None
    if _titles is None:
        return " ".join(title.split()) or None
    cfg = _titles_config()
    return _titles.fold_manual(title, cfg.manual_max_chars if cfg is not None else None, _ENCRYPTED_PREFIXES,
                               cut=True)


def _manual_title(title: Any) -> str | None:
    """A title the user or a caller gives, as the store keeps it: one line, white space collapsed; None when nothing
    of it draws (the route bounds and refuses; the store folds what it is handed)."""
    if not isinstance(title, str):
        return None
    if _titles is None:
        return " ".join(title.split()) or None
    return _titles.fold_manual(title, None)

# ============================================================================
# Estimation de tokens - import avec fallback
# ============================================================================

# Tente d'importer depuis context_manager, sinon approximation simple
try:
    from .context_manager import estimate_tokens as _cm_estimate_tokens
    _HAS_CONTEXT_MANAGER = True
except ImportError:
    _HAS_CONTEXT_MANAGER = False
    logger.warning("context_manager non disponible, estimation tokens par approximation")


def _estimate_tokens(text: str, model: str | None = None) -> int:
    """Estime le nombre de tokens of a texte.

    Utilise context_manager si disponible, sinon len(text) / 4.
    """
    if not text:
        return 0
    if _HAS_CONTEXT_MANAGER:
        try:
            return _cm_estimate_tokens(text, model)
        except Exception:
            pass
    # Fallback: approximation grossiere
    return int(len(text) / 4)


# Allowed column names for dynamic UPDATE queries
_CONV_UPDATE_COLS = frozenset({
    "title", "model", "task_type", "preset", "metadata", "updated_at", "title_source", "title_basis",
})


# ============================================================================
# The origin of a turn
# ============================================================================

# Who wrote a turn's words: the user typing, the user's question as the model
# rewrote it, a document the user attached, the model answering, or a time
# before origins were kept. Flags say what else reached an answer: results
# from the web or from tools. Only typed text may later make a decision
# probe, so an origin is a trust label, and the default is the least trusted
# one. The model never sees it: the chat context is role and content alone.
# Segments are [start, end, base] bounds on the content, in code points,
# sorted and disjoint; a character no segment covers belongs to no one.
#
# The grammar stands as one text in conversation.py, conversation_branches.py
# and memory/probes.py: each is loaded alone where it is tested, and a
# contract holds the three to one text.
_ORIGIN_BASES = ("typed", "refined", "document", "assistant", "legacy")
_ORIGIN_FLAGS = ("tool", "web")
_ORIGIN_ROLES = {
    "user": ("typed", "refined", "document", "legacy"),
    "assistant": ("assistant", "legacy"),
}


def _origin_defect(role, origin, segments, length):
    """Why a turn's origin lies outside the grammar, or None when it lies inside."""
    if not isinstance(origin, str) or not origin:
        return "an origin is a non-empty string"
    base, *flags = origin.split("+")
    if base not in _ORIGIN_BASES:
        return f"origin base {base[:24]!r} is not in the grammar"
    for flag in flags:
        if flag not in _ORIGIN_FLAGS:
            return f"origin flag {flag[:24]!r} is not in the grammar"
    if flags != sorted(set(flags)):
        return "origin flags are written once each, in order"
    if flags and base != "assistant":
        return f"a {base} origin carries no flag"
    allowed = _ORIGIN_ROLES.get(role, ("legacy",)) if isinstance(role, str) else ("legacy",)
    if base not in allowed:
        return f"role {str(role)[:24]!r} cannot carry {base}"
    if not isinstance(segments, (list, tuple)):
        return "segments are a list"
    if segments and base == "legacy":
        return "a legacy turn has no segments"
    end = 0
    for segment in segments:
        if not isinstance(segment, (list, tuple)) or len(segment) != 3:
            return "a segment is [start, end, base]"
        start, stop, label = segment
        if type(start) is not int or type(stop) is not int:
            return "segment bounds are integers"
        if not end <= start < stop <= length:
            return f"segment [{start}, {stop}] overlaps, is empty or leaves the content"
        if label == "legacy" or label not in allowed:
            return f"role {str(role)[:24]!r} carries no {str(label)[:24]} segment"
        end = stop
    return None


# What else a turn was written in sight of. Its context names the kinds of
# source the request that wrote it held beyond the user's own words -- a
# document, a file, a web page, a tool's output, a memory the user never
# endorsed, a peer's copy, a source the user withdrew, or words no one can
# vouch for -- and the empty context is the clean one. Its lineage names
# those sources as kind:identifier, a digest or an id, never a text or an
# address, so that withdrawing one finds every turn it reached. A kind is
# added by what a turn saw and taken away by the user alone. A user turn's
# context is its own parts; an answer's is handed by the request that wrote
# it, and an answer no request vouches for is legacy. Like the origin, the
# context stands as one text in the four modules that carry the grammar.
_CONTEXT_KINDS = (
    "document", "external", "file", "legacy", "memory", "received", "retrieved", "tool", "web", "withdrawn",
)
_LINEAGE_KINDS = ("document", "external", "file", "lineage", "memory", "peer", "retrieved", "skill", "tool", "web")
_LINEAGE_LIMIT = 512


def _context_defect(role, origin, context, lineage):
    """Why a turn's context or lineage lies outside the grammar, or None when both lie inside."""
    if not isinstance(context, (list, tuple)) or not isinstance(lineage, (list, tuple)):
        return "context and lineage are lists"
    if any(not isinstance(kind, str) or kind not in _CONTEXT_KINDS for kind in context):
        return "a context kind is one the grammar names"
    if list(context) != sorted(set(context)):
        return "context kinds are written once each, in order"
    if len(lineage) > _LINEAGE_LIMIT:
        return f"a lineage holds at most {_LINEAGE_LIMIT} entries"
    for entry in lineage:
        kind, _colon, ident = entry.partition(":") if isinstance(entry, str) else ("", "", "")
        if kind not in _LINEAGE_KINDS or not 0 < len(ident) <= 128:
            return "a lineage entry is a kind and an identifier"
        if not all(char.isascii() and (char.isalnum() or char in "._-") for char in ident):
            return "a lineage identifier is a digest or an id, never a text or an address"
    if list(lineage) != sorted(set(lineage)):
        return "lineage entries are written once each, in order"
    if role == "assistant" and isinstance(origin, str):
        for flag in origin.split("+")[1:]:
            if flag not in context:
                return f"an answer flagged {flag[:24]} carries {flag[:24]} in its context"
    return None


def _user_context(origin, segments):
    """The kinds a user turn's own parts give its context: a document part, or words no one vouched for."""
    bases = {segment[2] for segment in segments}
    bases.add(origin)
    return [kind for kind in ("document", "legacy") if kind in bases]


def _user_lineage(content, segments):
    """The documents among a user turn's parts, each named by the digest of its text."""
    entries = set()
    for start, stop, base in segments:
        if base == "document":
            entries.add("document:" + hashlib.sha256(content[start:stop].encode("utf-8")).hexdigest())
    return sorted(entries)


def _turn_context(role, origin, segments, content, context, lineage):
    """A turn's context and lineage as they will be written, and why they cannot be, or None.

    A user turn's are its own parts, and no caller hands them; an answer's
    are handed by the request that wrote it, and when they are left out the
    answer is legacy with the kinds its flags name.
    """
    if role == "user":
        if context is not None or lineage is not None:
            return [], [], "a user turn's context is its own parts, and no caller hands it one"
        return _user_context(origin, segments), _user_lineage(content, segments), None
    if context is None:
        flags = origin.split("+")[1:] if role == "assistant" and isinstance(origin, str) else []
        context = sorted({"legacy", *flags})
    if lineage is None:
        lineage = []
    return list(context), list(lineage), _context_defect(role, origin, context, lineage)


def _stored_context(role, origin, context, lineage):
    """A stored turn's context and lineage, decoded; what lies outside the grammar reads legacy."""
    try:
        context = json.loads(context) if isinstance(context, str) else context
        lineage = json.loads(lineage) if isinstance(lineage, str) else lineage
    except ValueError:
        return ["legacy"], []
    if _context_defect(role, origin, context, lineage) is not None:
        return ["legacy"], []
    return list(context), list(lineage)


def _label_for(content, context, lineage):
    """A message's label: its context and lineage, bound to the digest of the content they describe."""
    return {
        "context": list(context),
        "lineage": list(lineage),
        "sha256": hashlib.sha256(str(content).encode("utf-8")).hexdigest(),
    }


# The two columns that carry a turn's origin, as an older file gains them.
_MESSAGE_ORIGIN_COLUMNS = (
    ("origin", "TEXT NOT NULL DEFAULT 'legacy'"),
    ("segments", "TEXT NOT NULL DEFAULT '[]'"),
)

# The two columns that carry a turn's context, as an older file gains them.
_MESSAGE_CONTEXT_COLUMNS = (
    ("context", "TEXT NOT NULL DEFAULT '[\"legacy\"]'"),
    ("lineage", "TEXT NOT NULL DEFAULT '[]'"),
)


def _received_context(message):
    """The context and lineage a turn received from a peer is written with.

    Legacy and received whatever the payload claims, with any kind of the
    grammar it names besides: a peer can only lower a turn. A kind the
    grammar does not name, and a lineage entry outside it, are left out; a
    lineage past its limit says it was cut.
    """
    kinds = {"legacy", "received"}
    claimed = message.get("context")
    if isinstance(claimed, list):
        kinds.update(kind for kind in claimed if isinstance(kind, str) and kind in _CONTEXT_KINDS)
    entries = []
    named = message.get("lineage")
    if isinstance(named, list):
        entries = sorted({
            entry for entry in named
            if isinstance(entry, str) and _context_defect("assistant", "assistant", [], [entry]) is None
        })
    if len(entries) > _LINEAGE_LIMIT:
        entries = sorted(entries[: _LINEAGE_LIMIT - 1] + ["lineage:truncated"])
    return sorted(kinds), entries


def _migrate_contexts(conn, table):
    """Write the context of each row an older file holds: a user turn's own parts, any other legacy.

    An answer keeps the kinds its flags name. A user row whose origin or
    segments no longer decode is legacy, the closed position.
    """
    updates = []
    for row_id, role, origin, segments in conn.execute(f"SELECT id, role, origin, segments FROM {table}").fetchall():
        context = None
        if role == "user" and origin in _ORIGIN_ROLES["user"]:
            try:
                context = _user_context(origin, json.loads(segments or "[]"))
            except (TypeError, ValueError, IndexError, KeyError):
                context = None
        if context is None:
            flags = origin.split("+")[1:] if role == "assistant" and isinstance(origin, str) else []
            context = sorted({"legacy", *(flag for flag in flags if flag in _ORIGIN_FLAGS)})
        updates.append((json.dumps(context), row_id))
    conn.executemany(f"UPDATE {table} SET context = ? WHERE id = ?", updates)


def _migrate_title_sources(conn):
    """Write the source of each title an older file holds: the placeholder is the default, any other was written
    before the store's rule, and is never replaced (legacy). It labels titles; it writes none."""
    conn.execute(
        "UPDATE conversations SET title_source = CASE WHEN title = ? THEN 'default' ELSE 'legacy' END",
        (_PLACEHOLDER,),
    )


def _withdrawn_in(conn, lineage):
    """Whether ``lineage`` holds a source the user withdrew, or was cut while any source is withdrawn."""
    if not lineage:
        return False
    if "lineage:truncated" in lineage:
        return conn.execute("SELECT 1 FROM withdrawn_sources LIMIT 1").fetchone() is not None
    marks = ", ".join("?" for _entry in lineage)
    return conn.execute(
        f"SELECT 1 FROM withdrawn_sources WHERE source IN ({marks}) LIMIT 1", list(lineage)
    ).fetchone() is not None


class OriginError(ValueError):
    """A turn's origin or segments lie outside the grammar: refused by name, nothing written."""


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class Message:
    """Un message dans une conversation.

    Attributes:
        id: Identifiant auto-incremente (SQLite)
        conversation_id: Parent conversation UUID
        role: 'system', 'user', ou 'assistant'
        content: Contenu du message
        timestamp: Horodatage ISO
        token_estimate: Estimation du nombre de tokens
        model: Model utilise (pour les messages assistant)
        metadata: Data supplementaires en JSON
    """
    id: int
    conversation_id: str
    role: str
    content: str
    timestamp: str
    token_estimate: int = 0
    model: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def to_ollama_format(self) -> dict[str, str]:
        """Return the format expected by ollama.chat (role + content)."""
        return {"role": self.role, "content": self.content}


@dataclass
class Conversation:
    """Une conversation multi-tour.

    Attributes:
        id: UUID unique
        title: Conversation title
        created_at: Date de creation ISO
        updated_at: Derniere mise a jour ISO
        model: Dernier model utilise
        task_type: Dernier type de tache detecte
        preset: Preset utilise
        metadata: Data supplementaires en JSON
        messages: List of messages (loaded on demand)
    """
    id: str
    title: str
    created_at: str
    updated_at: str
    model: str | None = None
    task_type: str | None = None
    preset: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    messages: list[Message] = field(default_factory=list)
    # Where the title came from: default (the placeholder), auto (the store's
    # rule), refined, manual (the user's), legacy (older than the rule).
    title_source: str = "default"

    @property
    def message_count(self) -> int:
        """Nombre de messages loaded."""
        return len(self.messages)

    @property
    def total_tokens(self) -> int:
        """Somme des tokens estimes pour tous les messages loaded."""
        return sum(m.token_estimate for m in self.messages)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary (without messages for list views)."""
        return {
            "id": self.id,
            "title": self.title,
            "title_source": self.title_source,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "model": self.model,
            "task_type": self.task_type,
            "preset": self.preset,
            "metadata": self.metadata,
            "message_count": self.message_count,
            "total_tokens": self.total_tokens,
        }


# ============================================================================
# Veilid sync publish hook
# ============================================================================


def _sync_owner_id() -> str:
    """The owning user for a sync payload (the ``effective_user_id`` pattern).

    Conversations are install-scoped today (no ``user_id`` column), so this
    resolves to the single-user default. Scoping rides in the PAYLOAD, never
    the key: the conversation uuid stays the stable per-kind key on every
    device, and this payload field is the migration seam the memory and skills
    lots will carry the same way.
    """
    try:
        from opti_oignon.user_isolation import effective_user_id

        return effective_user_id(None)
    except Exception:  # pragma: no cover - isolation module is optional here
        return "local"


def _sync_publish_conversation(
    conv_id: str,
    payload_fn: Callable[[], dict[str, Any] | None] | None = None,
    *,
    deleted: bool = False,
    updated_at: str = "",
) -> None:
    """Journal a conversation change for Veilid sync, best-effort (SYN-01).

    Called by the conversation save paths AFTER the domain commit, while the
    manager lock is still held. ``payload_fn`` is a zero-arg callable building
    the full-state snapshot; it runs INSIDE this hook's protection, and only
    after the availability probe passes, so when sync is absent the save pays
    nothing at all (no snapshot reads, no journal append). The contract
    (ROADMAP_SYNC_CYCLE):

    - A snapshot or journalling failure must never break the save: any error
      is logged and swallowed (at-least-once on the next save).
    - No-op when the optional veilid framework is absent
      (``guard.veilid_available`` is the cheap probe; the heavy framework is
      never imported on this path -- the sync modules below are pure Python).
    - Mode-free: producing and journalling are local-disk operations permitted
      in ANY mode (the documented ``producers.py`` posture). There is
      deliberately no mode gate here; only the wire is Daily-gated, downstream
      at the engine/guard.
    - A conversation's tombstone is not the producers' empty one
      (``veilid/producers.py``): its payload names the conversation,
      ``{"conversation": {"id": ...}}``, since the receiving apply reads the
      id from the payload alone.

    Clock discipline: the next clock for a local edit is the highest clock this
    device has journalled for the key, plus one (an unseen key yields 0, so the
    first clock is 1). Running under the manager lock serialises mint + append
    per process, keeping same-key clocks strictly monotonic. Lock order is
    conversation lock -> feed lock, and the feed never calls back into domain
    code, so the order is acyclic.
    """
    try:
        from opti_oignon.veilid.guard import veilid_available

        if not veilid_available():
            return
        payload: dict[str, Any] | None = None
        if deleted:
            # The sink gets the payload alone: a tombstone names its
            # conversation, as the receiving apply reads it. The id is the
            # record's own key already, so nothing new leaves.
            payload = {"conversation": {"id": conv_id}}
        else:
            payload = payload_fn() if payload_fn is not None else None
            if payload is None:
                # The snapshot could not be built (row gone mid-save).
                # Publishing an empty non-tombstone payload would wipe the
                # conversation on peers under LWW -- skip instead.
                logger.debug(
                    "sync publish skipped for %s: no snapshot available", conv_id
                )
                return
        from opti_oignon.veilid.records import RecordKind
        from opti_oignon.veilid.sync_engine import get_sync_engine

        engine = get_sync_engine()
        clock = engine.current_clock(RecordKind.CONVERSATION, conv_id) + 1
        engine.publish_conversation(
            conv_id,
            payload,
            clock=clock,
            deleted=deleted,
            updated_at=updated_at,
        )
    except Exception:
        logger.warning(
            "veilid sync publish failed for conversation %s (save unaffected)",
            conv_id,
            exc_info=True,
        )


class ConversationNotForgotten(RuntimeError):
    """A deletion refused, the conversation kept: a copy of its words could not be forgotten, the onion's or another
    store's (``_FORGETTERS``).

    ``reason`` is the name of what refused, never a path or a word of the conversation: what an answer to a client
    may carry; the message, for the log, says the rest.
    """

    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason


def _forget_onion(conv_id: str) -> None:
    """Forget what the onion drew from a deleted conversation, before anything else of it is let go.

    The librarian is imported at the deletion, never with this module. Its
    store may hold the conversation's words, so unlike the run journal's, a
    copy it cannot forget refuses the deletion: raised by name
    (``ConversationNotForgotten``), and the caller rolls the deletion back.
    A tree with no memory package cannot be asked at all: the deletion goes
    on and that is said. A package that is there and does not load may hold
    a store it cannot be asked about, and refuses the deletion too.
    Lock order is conversation lock -> librarian lock -> store lock, and the
    librarian never calls back into this module.
    """
    try:
        from opti_oignon.memory import librarian
    except ImportError as exc:
        # The package, or its librarian, is not here (a tree without it, or a window that seeds none): nothing of
        # the onion can have run from this tree. Anything else it lacks means a package that is there and breaks.
        if exc.name not in ("opti_oignon.memory", "opti_oignon.memory.librarian"):
            # The package is there and something it needs is not: it may hold a store it cannot be asked about.
            raise ConversationNotForgotten(
                f"the onion could not be asked to forget conversation {conv_id}: its package does not load "
                f"({type(exc).__name__}: {exc}); nothing was deleted", type(exc).__name__) from exc
        logger.warning("the onion could not be asked to forget conversation %s: its package is not here",
                       conv_id, exc_info=True)
        return
    except Exception as exc:  # noqa: BLE001 - a package that is there and breaks may hold a store
        raise ConversationNotForgotten(
            f"the onion could not be asked to forget conversation {conv_id}: its package does not load "
            f"({type(exc).__name__}: {exc}); nothing was deleted", type(exc).__name__) from exc
    try:
        librarian.forget_conversation(conv_id)
    except Exception as exc:  # noqa: BLE001 - a copy that cannot be forgotten refuses the deletion
        raise ConversationNotForgotten(
            f"the onion's copy of conversation {conv_id} could not be forgotten ({type(exc).__name__}: {exc}); "
            "nothing was deleted", type(exc).__name__) from exc


def _empty_log(conn: sqlite3.Connection, conversation_id: str) -> None:
    """Empty the write-ahead log after a deletion: while another connection keeps the log, its older frames still
    hold the deleted messages' words. Never waits: a read in progress keeps the log, said, until the next deletion
    or the last connection's close removes it."""
    try:
        conn.execute("PRAGMA busy_timeout = 0")
        busy = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
    except Exception as exc:  # noqa: BLE001 - whatever emptying the log raised, this only says
        logger.warning("conversation %s deleted; the write-ahead log could not be emptied (%s: %s)", conversation_id,
                       type(exc).__name__, exc)
        return
    if busy:
        logger.warning("conversation %s deleted; a read in progress keeps the write-ahead log, whose older frames hold "
                       "its words until the next deletion or the last connection closes", conversation_id)


def _holds(conn: sqlite3.Connection, conv_id: str) -> bool:
    """Whether the store holds the conversation now."""
    return conn.execute("SELECT 1 FROM conversations WHERE id = ?", (conv_id,)).fetchone() is not None


def _forget_branches(conv_id: str) -> int:
    from opti_oignon.conversation_branches import forget_conversation

    return forget_conversation(conv_id)


def _forget_proposals(conv_id: str) -> int:
    from opti_oignon.pending_writes import forget_conversation

    return forget_conversation(conv_id)


def _forget_feedback(conv_id: str) -> int:
    from opti_oignon.feedback import forget_conversation

    return forget_conversation(conv_id)


def _forget_semantic_cache(conv_id: str) -> int:
    from opti_oignon.semantic_cache import forget_conversation

    return forget_conversation(conv_id)


def _forget_response_cache(conv_id: str) -> int:
    from opti_oignon.response_cache import forget_conversation

    return forget_conversation(conv_id)


def _forget_turn_index(conv_id: str) -> int:
    """The turn index's parts and vectors of the conversation (block 280): none where the index never ran."""
    from opti_oignon.turn_index import forget_conversation
    return forget_conversation(conv_id)


def _forget_facts(conv_id: str) -> int:
    from opti_oignon.memory.dedup import forget_conversation

    return forget_conversation(conv_id)


def _forget_project_links(conv_id: str) -> int:
    from opti_oignon.projects import forget_conversation

    return forget_conversation(conv_id)


def _in_memory(module: str) -> Any:
    """``module`` if this process loaded it: one it never loaded holds nothing in its memory, and is never loaded
    only to be asked."""
    return sys.modules.get(module)


def _forget_artifacts(conv_id: str) -> int:
    held = _in_memory("opti_oignon.artifacts")
    return held.forget_conversation(conv_id) if held is not None else 0


def _forget_tool_history(conv_id: str) -> int:
    held = _in_memory("opti_oignon.agentic_executor")
    return held.forget_conversation(conv_id) if held is not None else 0


def _forget_coding_session(conv_id: str) -> int:
    held = _in_memory("opti_oignon.chat_coding_agent")
    return held.forget_conversation(conv_id) if held is not None else 0


def _forget_sync_feed(conv_id: str, *, below: int | None = None) -> int:
    from opti_oignon.veilid.change_feed import forget_conversation

    return forget_conversation(conv_id, below=below)


def _forget_sandbox_audit(conv_id: str) -> int:
    # Asked of the process that runs the sandbox, which writes its audit: loading the manager to ask would reap
    # every workspace it does not track, another process's included.
    held = _in_memory("opti_oignon.sandbox_manager")
    return held.forget_conversation(conv_id) if held is not None else 0


def _forget_saved_workspaces(conv_id: str) -> int:
    # Encrypted folders on the disk, kept beyond this process: asked whether this process runs the sandbox or not.
    from opti_oignon.sandbox_vaults import forget_conversation

    return forget_conversation(conv_id)


def _forget_code_outputs(conv_id: str) -> int:
    # Files on disk, kept beyond this process: the module is loaded to ask, whether this process ran code or not.
    from opti_oignon.code_executor import forget_outputs

    return forget_outputs(conv_id)


def _forget_agent_handover(conv_id: str) -> int:
    held = _in_memory("opti_oignon.api.routes_agent")
    return held.forget_conversation(conv_id) if held is not None else 0


def _forget_code_sandbox(conv_id: str) -> int:
    held = _in_memory("opti_oignon.code_executor")
    return held.forget_conversation(conv_id) if held is not None else 0


def _forget_workspace_binding(conv_id: str) -> int:
    held = _in_memory("opti_oignon.sandbox_workspace")
    return held.forget_conversation(conv_id) if held is not None else 0


def _forget_capture_mark(conv_id: str) -> int:
    held = _in_memory("opti_oignon.memory.auto_capture")
    return held.forget_conversation(conv_id) if held is not None else 0


# What else keeps something drawn from a conversation, forgotten when it is deleted, in this order: the store's name,
# its module, the function that asks it (the module imported at the deletion, never with this one; a store of this
# process's memory asked only if the process loaded it), and whether it keeps the conversation's words beyond this
# process. The stores of words are asked before the commit, and one that cannot forget refuses the deletion; the
# stores of ids, or of this process's memory and scratch space, are asked once it is committed, and one that cannot
# forget is said.
_FORGETTERS = (
    ("branches", "opti_oignon.conversation_branches", _forget_branches, True),
    ("proposed facts", "opti_oignon.pending_writes", _forget_proposals, True),
    ("feedback", "opti_oignon.feedback", _forget_feedback, True),
    ("semantic cache", "opti_oignon.semantic_cache", _forget_semantic_cache, True),
    ("response cache", "opti_oignon.response_cache", _forget_response_cache, True),
    ("facts", "opti_oignon.memory.dedup", _forget_facts, True),
    ("turn index", "opti_oignon.turn_index", _forget_turn_index, True),
    ("sandbox audit", "opti_oignon.sandbox_manager", _forget_sandbox_audit, True),
    ("code outputs", "opti_oignon.code_executor", _forget_code_outputs, True),
    ("sync change feed", "opti_oignon.veilid.change_feed", _forget_sync_feed, True),
    # The last that can refuse: files deleted for a deletion that is then refused would be lost for nothing.
    ("saved workspaces", "opti_oignon.sandbox_vaults", _forget_saved_workspaces, True),
    ("project links", "opti_oignon.projects", _forget_project_links, False),
    ("artifact cache", "opti_oignon.artifacts", _forget_artifacts, False),
    ("tool history", "opti_oignon.agentic_executor", _forget_tool_history, False),
    ("coding session", "opti_oignon.chat_coding_agent", _forget_coding_session, False),
    ("agent handover", "opti_oignon.api.routes_agent", _forget_agent_handover, False),
    ("code sandbox", "opti_oignon.code_executor", _forget_code_sandbox, False),
    ("workspace binding", "opti_oignon.sandbox_workspace", _forget_workspace_binding, False),
    ("capture mark", "opti_oignon.memory.auto_capture", _forget_capture_mark, False),
)
# A store whose module this tree does not have: it holds nothing of the conversation.
_ABSENT = "absent"


def _ask(conv_id: str, store: str, module: str, forget: Callable[[str], int]) -> Any:
    """Ask one store to forget the conversation: None when it did, ``_ABSENT`` when this tree lacks its module (said),
    else the failure."""
    try:
        forget(conv_id)
    except ImportError as exc:
        # Only a module that is not there is absence -- it, or the package it would be in; one that is there and
        # lacks its forgetting is broken.
        if isinstance(exc, ModuleNotFoundError) and exc.name and (exc.name == module
                                                                 or module.startswith(exc.name + ".")):
            logger.warning("conversation %s: no %s in this tree, nothing of it there to forget", conv_id, store)
            return _ABSENT
        return exc
    except Exception as exc:  # noqa: BLE001 - a store that cannot forget is named, never passed over in silence
        return exc
    return None


def _forget_derived(conv_id: str, *, below: int | None = None) -> list[str]:
    """Forget what every store keeping the conversation's words holds of it, after the onion and before the
    conversation store's own write; the modules of the stores that forgot.

    A peer's deletion names its tombstone's clock (``below``): the sync journal erases the conversation's versions
    and keeps their floor under that clock, so the tombstone the round journals next passes it -- one that won at the
    clock of the version it beat included -- and a version older than it, served again, still loses.

    Each store forgets in its own transaction, in the order of ``_FORGETTERS``, and from then on refuses, in this
    process, anything new about the conversation: a write already on its way is refused at the write, under the
    store's own lock. One that cannot forget -- its module there and breaking, its store not opened, its forgetting
    raising -- refuses the deletion by name (``ConversationNotForgotten``, the store in its reason): the stores before
    it have forgotten already and take the conversation's writes again (``_remember_again``), and a deletion asked
    again finds nothing left there. A store whose module this tree does not have holds nothing of it, and that is
    said.
    """
    forgotten: list[str] = []
    modules: list[str] = []
    for store, module, forget, words in _FORGETTERS:
        if not words:
            continue
        if below is not None and forget is _forget_sync_feed:
            forget = functools.partial(_forget_sync_feed, below=below)
        failure = _ask(conv_id, store, module, forget)
        if failure is None:
            forgotten.append(store)
            modules.append(module)
            continue
        if failure is _ABSENT:
            continue
        _remember_again(conv_id, modules)
        already = ", ".join(forgotten) if forgotten else "nothing else"
        raise ConversationNotForgotten(
            f"the {store} of conversation {conv_id} could not be forgotten ({type(failure).__name__}: "
            f"{failure}); the conversation was not deleted; already forgotten: the onion, {already}",
            f"{store}: {type(failure).__name__}") from failure
    return modules


def _let_go(conv_id: str) -> None:
    """Once the deletion is committed: forget what keeps only ids, or this process's memory and scratch space, of the
    conversation. One that cannot forget is said, and refuses nothing. Never raises."""
    for store, module, forget, words in _FORGETTERS:
        if words:
            continue
        failure = _ask(conv_id, store, module, forget)
        if failure is None or failure is _ABSENT:
            continue
        logger.warning("conversation %s: its %s could not be forgotten (%s: %s); the deletion stands", conv_id,
                       store, type(failure).__name__, failure)


def _remember_again(conv_id: str, modules: list[str]) -> None:
    """The stores of ``modules`` take the conversation's writes again: its deletion did not go through, and it
    stays, or it came back under its id. Never raises."""
    for module in modules:
        held = sys.modules.get(module)
        again = getattr(held, "unforget_conversation", None) if held is not None else None
        if again is None:
            continue
        try:
            again(conv_id)
        except Exception as exc:  # noqa: BLE001 - a store that cannot be told keeps refusing, and that is said
            logger.warning("conversation %s kept, but %s may refuse its writes until a restart (%s)", conv_id,
                           module, type(exc).__name__)


def _taken_back(conv_id: str) -> None:
    """A conversation that came back under its id -- a peer's later record winning over its deletion: every store
    takes its writes again."""
    _remember_again(conv_id, [module for _store, module, _forget, _words in _FORGETTERS])


def _forget_runs(conv_id: str) -> None:
    """Remove a deleted conversation's agent runs from the run journal, here or from a paired device.

    The journal is imported at the deletion, never with this module, and
    answers for its own failures (``run_journal.status``); a deletion never
    fails on it. Lock order is conversation lock -> journal lock, and the
    journal never calls back into this module.
    """
    try:
        from opti_oignon import run_journal

        run_journal.forget_conversation(conv_id)
    except Exception:
        logger.warning(
            "the run journal could not forget conversation %s (deletion unaffected)",
            conv_id,
            exc_info=True,
        )


# ============================================================================
# CONVERSATION MANAGER
# ============================================================================

def _utc_moment(stamp: Any) -> str | None:
    """A message's moment in UTC: written naive in this machine's local time (``datetime.now().isoformat()``), read so
    and converted; one written with its offset kept as it is. None when it does not read."""
    if not isinstance(stamp, str) or not stamp:
        return None
    try:
        at = datetime.fromisoformat(stamp)
        return (at if at.tzinfo is not None else at.astimezone()).astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError, OSError):  # out of the clock's range reads as none
        return None

class ConversationManager:
    """
    Manager de conversations multi-tour avec stockage SQLite.

    Provides CRUD operations, search, and migration
    depuis l'ancien format JSON. Thread-safe via un verrou global.

    Usage:
        manager = ConversationManager()
        conv = manager.create_conversation(title="Test")
        manager.add_message(conv.id, "user", "Bonjour")
        manager.add_message(conv.id, "assistant", "Salut!", model="qwen3-coder:30b")
        messages = manager.get_context_messages(conv.id)
    """

    def __init__(self, db_path: Path | None = None, *, publish_to_sync: bool = True):
        """Initialize the manager.

        Args:
            db_path: Chemin vers la base SQLite (default: DATA_DIR/conversations.db)
            publish_to_sync: whether saves are journalled for sync. A store
                that is not the user's -- a throwaway measurement store --
                passes False: the sync engine is the process's, so its
                records would otherwise enter the device's change feed.
        """
        self._db_path = db_path or (DATA_DIR / "conversations.db")
        self._publish_to_sync = publish_to_sync
        self._lock = threading.Lock()
        # The last exchange of a conversation while it is asked again: its rows stay stored, and no read of the
        # conversation's messages shows them.
        self._aside: dict[str, frozenset[int]] = {}
        # The schema is built at the first connection, not here. This manager
        # is constructed at module scope and the package imports this module,
        # so building it here opened a database on every import of the
        # package -- with encryption not enforced, at a moment where a
        # refusal could not be handled by any caller.
        self._schema_ready = False
        logger.info(f"ConversationManager ready: {self._db_path}")

    def _publish(
        self,
        conv_id: str,
        payload_fn: Callable[[], dict[str, Any] | None] | None = None,
        **kwargs: Any,
    ) -> None:
        """Journal a change for sync, unless this store was built not to."""
        if self._publish_to_sync:
            _sync_publish_conversation(conv_id, payload_fn, **kwargs)

    # -----------------------------------------------------------------------
    # Connexion et schema
    # -----------------------------------------------------------------------

    def _get_connection(self) -> sqlite3.Connection:
        """Create a configured SQLite connection.

        Audit fix: routes through get_encrypted_connection() for
        SQLCipher support when available. Each call creates a new
        connection for multi-thread compatibility.
        """
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = safe_connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        # A deleted message's words are overwritten, never left in the file's free pages.
        conn.execute("PRAGMA secure_delete=ON")
        if not self._schema_ready:
            # Built on the connection just opened, without taking the lock:
            # a caller already holding it would otherwise deadlock here.
            self._schema_ready = True
            try:
                self._create_schema(conn)
            except Exception:
                # A schema that could not be built is built again on the
                # next connection, never taken as ready.
                self._schema_ready = False
                conn.close()
                raise
        return conn

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        """Build the schema on a connection the caller already holds.

        Deliberately takes no lock. Fifteen methods in this class hold the
        instance lock and then ask for a connection; if building the schema
        reacquired that lock, the first of them to run before the schema
        existed would deadlock. It cannot, because it is handed the
        connection rather than opening one, and CREATE TABLE IF NOT EXISTS
        is idempotent if two callers ever race here.
        """
        try:
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS conversations (
                        id TEXT PRIMARY KEY,
                        title TEXT DEFAULT 'New conversation',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        model TEXT,
                        task_type TEXT,
                        preset TEXT,
                        metadata TEXT DEFAULT '{}',
                        title_source TEXT NOT NULL DEFAULT 'legacy',
                        title_basis TEXT NOT NULL DEFAULT '',
                        title_turn TEXT NOT NULL DEFAULT ''
                    );

                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        token_estimate INTEGER DEFAULT 0,
                        model TEXT,
                        metadata TEXT DEFAULT '{}',
                        origin TEXT NOT NULL DEFAULT 'legacy',
                        segments TEXT NOT NULL DEFAULT '[]',
                        context TEXT NOT NULL DEFAULT '["legacy"]',
                        lineage TEXT NOT NULL DEFAULT '[]',
                        FOREIGN KEY (conversation_id)
                            REFERENCES conversations(id) ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_messages_conv
                        ON messages(conversation_id);
                    CREATE INDEX IF NOT EXISTS idx_conversations_updated
                        ON conversations(updated_at DESC);

                    CREATE TABLE IF NOT EXISTS withdrawn_sources (
                        source TEXT PRIMARY KEY,
                        withdrawn_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS pins (
                        conversation_id TEXT PRIMARY KEY,
                        pinned_at TEXT NOT NULL,
                        FOREIGN KEY (conversation_id)
                            REFERENCES conversations(id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS drafts (
                        conversation_id TEXT PRIMARY KEY,
                        body TEXT NOT NULL,
                        FOREIGN KEY (conversation_id)
                            REFERENCES conversations(id) ON DELETE CASCADE
                    );
                """)
                # Origins, then contexts, arrived after the table: an older
                # file gains the columns here in one transaction, which a
                # failure leaves undone. Every row it already holds reads
                # legacy, but a user turn's context is its own parts.
                present = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
                missing = [
                    (column, definition)
                    for column, definition in _MESSAGE_ORIGIN_COLUMNS + _MESSAGE_CONTEXT_COLUMNS
                    if column not in present
                ]
                if missing:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        for column, definition in missing:
                            conn.execute(f"ALTER TABLE messages ADD COLUMN {column} {definition}")
                        if "context" not in present:
                            _migrate_contexts(conn, "messages")
                        conn.commit()
                    except Exception:
                        conn.rollback()
                        raise
                # Titles' sources arrived after the table too: an older file
                # gains the columns in one transaction. A placeholder title is
                # the default, which the store's rule titles when the backend
                # starts (tend_titles); any other was written before the
                # rule, and is never replaced.
                titled = {row[1] for row in conn.execute("PRAGMA table_info(conversations)")}
                adding = [(column, definition) for column, definition in _CONVERSATION_TITLE_COLUMNS
                          if column not in titled]
                if adding:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        for column, definition in adding:
                            conn.execute(f"ALTER TABLE conversations ADD COLUMN {column} {definition}")
                        if "title_source" not in titled:
                            _migrate_title_sources(conn)
                        conn.commit()
                    except Exception:
                        conn.rollback()
                        raise
        except Exception as e:
            logger.error(f"Error initializing DB: {e}")
            raise

    def _init_db(self) -> None:
        """Create tables if they do not exist, on a connection of its own."""
        self._schema_ready = True
        with self._lock:
            conn = self._get_connection()
            try:
                self._create_schema(conn)
            finally:
                conn.close()

    def _row_to_conversation(self, row: sqlite3.Row, read_title: Callable[[Any], str] = _title_read) -> Conversation:
        """Convert a SQLite row to a Conversation object (without messages)."""
        metadata = {}
        try:
            metadata = json.loads(row["metadata"]) if row["metadata"] else {}
        except (json.JSONDecodeError, TypeError):
            pass

        keys = row.keys()
        return Conversation(
            id=row["id"],
            title=read_title(row["title"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            model=row["model"],
            task_type=row["task_type"],
            preset=row["preset"],
            metadata=metadata,
            messages=[],
            title_source=row["title_source"] if "title_source" in keys else "legacy",
        )

    def _retitle(self, conn: sqlite3.Connection, conv_id: str, *, removed: Any = None, added: bool = False) -> bool:
        """Write the title rule (a) gives, inside the caller's transaction; whether it wrote.

        From the typed words of the first user turns (conversation_titles), unless
        the title is the user's (manual) or older than the rule (legacy): those
        are never touched, by the SQL condition itself. When no turn gives a
        title any more -- the turn deleted, its document withdrawn -- the
        conversation returns to the placeholder. Unchanged words leave the row
        as it is. Never writes updated_at, and never publishes: the caller's
        mutation publishes once, after its commit. A turn ``added`` comes after
        every turn before it: it touches no title already drawn, nor one whose
        reading it lies past. A mutation that ``removed`` turns or lowered them
        -- their ids -- touches the title only when the title's own turn is
        among them. A title that cannot be derived -- a turn
        before the one that would title does not decrypt -- leaves the title as
        it was, unless its own turn went: then the placeholder comes back, to be
        titled again as the backend starts with the key (tend_titles). The
        mutation it rides is never refused for it.
        """
        cfg = _titles_config()
        if cfg is None or not cfg.enabled:
            return False
        try:
            return self._retitle_with(conn, conv_id, cfg, removed, added)
        except sqlite3.Error:
            raise
        except Exception as exc:
            logger.warning("Title of conversation %s not derived (%s)", conv_id, type(exc).__name__)
            return False

    def _retitle_with(self, conn: sqlite3.Connection, conv_id: str, cfg: Any, removed: Any, added: bool) -> bool:
        # A manual or legacy title is kept by the SQL condition of each write
        # alone: one place says it, and a rename in another process between
        # the read and the write cannot slip past it.
        row = conn.execute(
            "SELECT title_source, title_basis, title_turn FROM conversations WHERE id = ?", (conv_id,)
        ).fetchone()
        if row is None or row["title_source"] not in _titles.AUTOMATIC:
            return False
        if added and row["title_source"] != "default" and row["title_turn"].endswith(":" + _titles_print(cfg)):
            # A turn added comes after the one the title came from, drawn under these settings and this rule.
            return False
        if added and conn.execute(
            "SELECT COUNT(*) FROM messages WHERE conversation_id = ? AND role = 'user'", (conv_id,)
        ).fetchone()[0] > cfg.derive.max_user_turns:
            # The turn added lies past the turns the rule reads: nothing it reads changed.
            return False
        if removed is not None and row["title_source"] in ("auto", "refined") and row["title_turn"] \
                and row["title_turn"].split(":")[0] not in {str(turn) for turn in removed}:
            # The turn the title came from is still there, as it was: the
            # title stands, whatever else went.
            return False
        users, turns = self._user_turns(conn, conv_id, cfg)
        found = _titles.first_typed_source(turns, cfg, defect=_origin_defect)
        unreadable = found is _titles.UNREADABLE
        # A placeholder no turn can title, every turn read under these settings, is settled: the backend's start
        # leaves it be until the settings change (tend_titles).
        settled = _settled_mark(cfg)
        if unreadable:
            # A turn that may title, before any that does, is still encrypted
            # (no key, or another key): which title is right cannot be told.
            # The title stays as it is -- a placeholder no longer settled --
            # unless its own turn went away: then the placeholder.
            if removed is None:
                if row["title_source"] == "default" and row["title_turn"]:
                    conn.execute(
                        "UPDATE conversations SET title_turn = '' WHERE id = ? AND title_source = 'default'",
                        (conv_id,),
                    )
                return False
            found = None
        automatic = ", ".join(f"'{source}'" for source in _titles.AUTOMATIC)
        if found is None:
            mark = "" if unreadable else settled
            if row["title_source"] == "default":
                if row["title_turn"] != mark:
                    conn.execute(
                        "UPDATE conversations SET title_turn = ? WHERE id = ? AND title_source = 'default'",
                        (mark, conv_id),
                    )
                return False
            cursor = conn.execute(
                f"UPDATE conversations SET title = ?, title_source = 'default', title_basis = '', title_turn = ? "
                f"WHERE id = ? AND title_source IN ({automatic})",
                (_PLACEHOLDER, mark, conv_id),
            )
            return cursor.rowcount > 0
        title, basis, index = found
        turn = _turn_mark(users[index]["id"], cfg)
        if row["title_basis"] and _decrypt(row["title_basis"]) == basis and row["title_turn"] == turn:
            return False
        cursor = conn.execute(
            f"UPDATE conversations SET title = ?, title_source = 'auto', title_basis = ?, title_turn = ? "
            f"WHERE id = ? AND title_source IN ({automatic})",
            (_encrypt(title), _encrypt(basis), turn, conv_id),
        )
        return cursor.rowcount > 0

    def _user_turns(self, conn: sqlite3.Connection, conv_id: str, cfg: Any) -> tuple[list, list]:
        """The conversation's first user turns as the rule reads them, in the order they were saved: their rows, and
        each as ``(content, origin, segments, context)``, the content decrypted or ``SEALED``."""
        users = conn.execute(
            """SELECT id, content, origin, segments, context, lineage FROM messages
               WHERE conversation_id = ? AND role = 'user'
               ORDER BY id ASC LIMIT ?""",
            (conv_id, cfg.derive.max_user_turns),
        ).fetchall()
        turns = []
        for user in users:
            try:
                segments = json.loads(user["segments"])
            except (TypeError, ValueError):
                segments = None
            context, _lineage = _stored_context("user", user["origin"], user["context"], user["lineage"])
            turns.append((_turn_read(user["content"]), user["origin"], segments, context))
        return users, turns

    def _row_to_message(self, row: sqlite3.Row) -> Message:
        """Convert a SQLite row to a Message object."""
        metadata = {}
        try:
            metadata = json.loads(row["metadata"]) if row["metadata"] else {}
        except (json.JSONDecodeError, TypeError):
            pass

        return Message(
            id=row["id"],
            conversation_id=row["conversation_id"],
            role=row["role"],
            content=_decrypt(row["content"]),  # transparent decryption
            timestamp=row["timestamp"],
            token_estimate=row["token_estimate"],
            model=row["model"],
            metadata=_opened_metadata(metadata),
        )

    def _sync_snapshot(
        self, conn: sqlite3.Connection, conv_id: str
    ) -> dict[str, Any] | None:
        """Build the full-state sync payload for a conversation.

        The change feed is state-based LWW: ``since`` collapses to the latest
        record per key and CHF-02 compaction will delete superseded rows, so
        every journalled record must be a self-sufficient full state -- an
        event-delta payload would be destroyed by the collapse and a
        late-joining peer would never converge. The reads reuse the caller's
        ALREADY-OPEN connection (no second connection, no network); message
        content is decrypted to plaintext for cross-device portability (the
        field key is per-install) -- at rest the change feed itself is
        SQLCipher via ``safe_connect``, in flight the Veilid route is E2E.
        Local SQLite message ids are device-local identities and are excluded;
        messages are ordered by timestamp then id. Cost: two SELECTs on the
        open connection, O(n) in conversation length -- recorded for the
        shakedown perf watch (MEM-02 class). Returns None when the conversation
        row is gone; the publish hook then skips rather than wiping peers.
        """
        row = conn.execute(
            "SELECT * FROM conversations WHERE id = ?", (conv_id,)
        ).fetchone()
        if not row:
            return None
        conv = self._row_to_conversation(row)
        msg_rows = conn.execute(
            """SELECT * FROM messages
               WHERE conversation_id = ?
               ORDER BY timestamp ASC, id ASC""",
            (conv_id,),
        ).fetchall()
        messages = []
        for r in msg_rows:
            m = self._row_to_message(r)
            # Who wrote each turn and what it was written in sight of travel
            # with it; the receiver vouches for none of it (see the apply).
            try:
                segments = json.loads(r["segments"])
            except (TypeError, ValueError):
                segments = []
            context, lineage = _stored_context(m.role, r["origin"], r["context"], r["lineage"])
            messages.append(
                {
                    "role": m.role,
                    "content": m.content,
                    "timestamp": m.timestamp,
                    "token_estimate": m.token_estimate,
                    "model": m.model,
                    "metadata": m.metadata,
                    "origin": r["origin"],
                    "segments": segments,
                    "context": context,
                    "lineage": lineage,
                }
            )
        return {
            "user_id": _sync_owner_id(),
            "conversation": {
                "id": conv.id,
                "title": conv.title,
                "title_source": conv.title_source,
                "created_at": conv.created_at,
                "updated_at": conv.updated_at,
                "model": conv.model,
                "task_type": conv.task_type,
                "preset": conv.preset,
                "metadata": conv.metadata,
                "messages": messages,
            },
        }

    # -----------------------------------------------------------------------
    # CRUD - Conversations
    # -----------------------------------------------------------------------

    def create_conversation(
        self,
        title: str | None = None,
        model: str | None = None,
        task_type: str | None = None,
        preset: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Conversation:
        """Create a new conversation.

        Args:
            title: Conversation title (default: 'New conversation')
            model: Initial model name
            task_type: Initial task type
            preset: Preset used
            metadata: Additional metadata

        Returns:
            The created Conversation object
        """
        conv_id = str(uuid.uuid4())
        now = datetime.now().isoformat()
        # A title the caller names is the user's (manual), one line, encrypted
        # like the turns; none, or the placeholder's own words, is the
        # placeholder, which the store's rule replaces.
        title = _manual_title(title) if title else None
        source = "manual" if title and title != _PLACEHOLDER else "default"
        title = title if source == "manual" else _PLACEHOLDER
        stored_title = _encrypt(title) if source == "manual" else title
        meta_json = json.dumps(metadata or {})

        with self._lock:
            conn = self._get_connection()
            try:
                conn.execute(
                    """INSERT INTO conversations
                       (id, title, created_at, updated_at, model, task_type, preset, metadata,
                        title_source, title_basis)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '')""",
                    (conv_id, stored_title, now, now, model, task_type, preset, meta_json, source),
                )
                conn.commit()
                # Domain commit first, then the sync publish
                # (best-effort; a snapshot or journalling failure never breaks
                # the save -- the hook builds the snapshot inside its guard).
                self._publish(
                    conv_id,
                    lambda: self._sync_snapshot(conn, conv_id),
                    updated_at=now,
                )
            except Exception as e:
                logger.error(f"Error creating conversation: {e}")
                raise
            finally:
                conn.close()

        logger.debug("Conversation created: %s (title %s)", conv_id, source)

        return Conversation(
            id=conv_id,
            title=title,
            created_at=now,
            updated_at=now,
            model=model,
            task_type=task_type,
            preset=preset,
            metadata=metadata or {},
            messages=[],
            title_source=source,
        )

    def get_conversation(self, conv_id: str) -> Conversation | None:
        """Get a conversation with all its messages.

        Args:
            conv_id: Conversation UUID

        Returns:
            Conversation with messages, or None if not found
        """
        with self._lock:
            conn = self._get_connection()
            try:
                # Retrieve the conversation
                row = conn.execute(
                    "SELECT * FROM conversations WHERE id = ?", (conv_id,)
                ).fetchone()

                if not row:
                    return None

                conv = self._row_to_conversation(row)

                # Load all messages
                msg_rows = conn.execute(
                    """SELECT * FROM messages
                       WHERE conversation_id = ?
                       ORDER BY timestamp ASC, id ASC""",
                    (conv_id,),
                ).fetchall()

                conv.messages = [self._row_to_message(r) for r in self._shown(conv_id, msg_rows)]
                return conv
            except Exception as e:
                logger.error(f"Error reading conversation {conv_id}: {e}")
                return None
            finally:
                conn.close()

    def list_conversations(
        self,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Conversation]:
        """List conversations sorted by last update (newest first).

        Args:
            limit: Maximum number of results
            offset: Offset for pagination

        Returns:
            List of Conversation objects (without messages loaded)
        """
        with self._lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    """SELECT * FROM conversations
                       ORDER BY updated_at DESC
                       LIMIT ? OFFSET ?""",
                    (limit, offset),
                ).fetchall()

                conversations = []
                read = _title_reader()
                for row in rows:
                    conv = self._row_to_conversation(row, read)
                    # Compte les messages sans les charger
                    count_row = conn.execute(
                        "SELECT COUNT(*) as cnt FROM messages WHERE conversation_id = ?",
                        (conv.id,),
                    ).fetchone()
                    # Stocke le nombre dans metadata pour reference
                    conv.metadata["_message_count"] = count_row["cnt"] if count_row else 0
                    conversations.append(conv)

                return conversations
            except Exception as e:
                logger.error(f"Error listing conversations: {e}")
                return []
            finally:
                conn.close()

    def pin(self, conv_id: str, pinned: bool) -> bool:
        """Keep a conversation before the others, or no longer; False when the store does not hold it.

        It is this machine's own order: the conversation keeps its date, and neither a peer nor an export is told.
        """
        with self._lock:
            conn = self._get_connection()
            try:
                if conn.execute("SELECT 1 FROM conversations WHERE id = ?", (conv_id,)).fetchone() is None:
                    return False
                if pinned:
                    conn.execute("INSERT OR IGNORE INTO pins (conversation_id, pinned_at) VALUES (?, ?)",
                                 (conv_id, datetime.now().isoformat()))
                else:
                    conn.execute("DELETE FROM pins WHERE conversation_id = ?", (conv_id,))
                conn.commit()
                return True
            finally:
                conn.close()

    def pinned(self) -> list[Conversation]:
        """The conversations kept before the others, the last pinned first, without their messages."""
        with self._lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    """SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS held
                       FROM pins p JOIN conversations c ON c.id = p.conversation_id
                       ORDER BY p.pinned_at DESC, c.id"""
                ).fetchall()
            finally:
                conn.close()
        read, out = _title_reader(), []
        for row in rows:
            out.append(self._row_to_conversation(row, read))
            out[-1].metadata["_message_count"] = row["held"]
        return out

    def answers_keeping(self, key: str, limit: int = 50) -> list[dict[str, Any]]:
        """The newest answers whose metadata keeps ``key``, across the conversations: the id of each, its
        conversation's id and title, its time, and what it keeps under ``key``.

        Reads the rows without their words: an answer set aside while it is asked again is not one of them, nor one
        whose ``key`` cannot be read.
        """
        with self._lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    """SELECT m.id, m.conversation_id, m.timestamp, m.metadata, c.title
                       FROM messages m JOIN conversations c ON c.id = m.conversation_id
                       WHERE m.role = 'assistant' AND instr(m.metadata, ?) > 0
                       ORDER BY m.timestamp DESC, m.id DESC
                       LIMIT ?""",
                    (json.dumps(key) + ":", limit),
                ).fetchall()
                read, kept = _title_reader(), []
                for row in rows:
                    if not self._shown(row["conversation_id"], [row]):
                        continue
                    try:
                        value = _opened_metadata(json.loads(row["metadata"])).get(key)
                    except (AttributeError, TypeError, ValueError):
                        continue
                    if value is not None:
                        kept.append({"message_id": row["id"], "conversation_id": row["conversation_id"],
                                     "title": read(row["title"]), "at": row["timestamp"], key: value})
                return kept
            finally:
                conn.close()

    def delete_conversation(self, conv_id: str) -> bool:
        """Delete a conversation and all its messages, and forget what every store drew from it.

        The store's write lock first; then the onion and every store of its
        words (``_forget_derived``); then the row, the runs and the commit;
        then the stores of ids and of this process's memory (``_let_go``).

        Args:
            conv_id: Conversation UUID

        Returns:
            True if deletion succeeded; False when the store does not hold
            it, or its own write fails -- before anything is forgotten when
            another connection holds its lock.

        Raises:
            ConversationNotForgotten: a copy of its words could not be
                forgotten, the onion's or another store's; the deletion is
                rolled back, the conversation kept, and every store takes
                its writes again.
        """
        with self._lock:
            conn = self._get_connection()
            forgotten: list[str] = []
            committed = False
            try:
                # The store's write lock first: one another connection holds
                # refuses the deletion before anything is forgotten. Then
                # every copy of its words, the onion first -- one that cannot
                # be forgotten refuses the deletion with the conversation
                # untouched --, the row, the runs and the commit; then what
                # keeps only ids, or this process's memory, of it.
                conn.commit()
                conn.execute("BEGIN IMMEDIATE")
                if _holds(conn, conv_id):
                    _forget_onion(conv_id)
                    forgotten = _forget_derived(conv_id)
                # ON DELETE CASCADE s'occupe des messages
                cursor = conn.execute(
                    "DELETE FROM conversations WHERE id = ?", (conv_id,)
                )
                # The journal forgets before the commit: a deletion cut short
                # leaves the conversation, never its runs without it.
                _forget_runs(conv_id)
                conn.commit()
                committed = True
                deleted = cursor.rowcount > 0
                if deleted:
                    _let_go(conv_id)
                    _empty_log(conn, conv_id)
                    logger.debug(f"Conversation supprimee: {conv_id}")
                    # A domain delete publishes a tombstone so the deletion
                    # converges on peers (its payload naming the conversation,
                    # deleted=True).
                    self._publish(
                        conv_id,
                        deleted=True,
                        updated_at=datetime.now().isoformat(),
                    )
                return deleted
            except ConversationNotForgotten as exc:
                conn.rollback()
                logger.error("conversation %s not deleted: a copy of it could not be forgotten (%s)", conv_id,
                             exc.reason)
                raise
            except Exception as e:
                if not committed:
                    _remember_again(conv_id, forgotten)
                logger.error(f"Error deleting conversation {conv_id}: {e}")
                return False
            finally:
                conn.close()

    def rename_conversation(self, conv_id: str, new_title: str) -> bool:
        """Rename a conversation.

        Args:
            conv_id: Conversation UUID
            new_title: New title

        Returns:
            True if rename succeeded
        """
        now = datetime.now().isoformat()
        new_title = _manual_title(new_title)
        if new_title is None:
            # Nothing of it draws: no rename, and nothing is written.
            return False
        with self._lock:
            conn = self._get_connection()
            try:
                # The user's title: encrypted like the turns, and never replaced
                # by the store's rule (manual).
                cursor = conn.execute(
                    "UPDATE conversations SET title = ?, title_source = 'manual', title_basis = '', title_turn = '', "
                    "updated_at = ? WHERE id = ?",
                    (_encrypt(new_title), now, conv_id),
                )
                conn.commit()
                renamed = cursor.rowcount > 0
                if renamed:
                    logger.debug("Conversation renamed: %s", conv_id)
                    # A rename is synced state; publish the new state.
                    self._publish(
                        conv_id,
                        lambda: self._sync_snapshot(conn, conv_id),
                        updated_at=now,
                    )
                return renamed
            except Exception as e:
                if _encryption_refusal(e):
                    # Refused, not missing: the route says why.
                    raise
                logger.error(f"Error renaming conversation {conv_id}: {e}")
                return False
            finally:
                conn.close()

    def tend_titles(self) -> int:
        """Tend the stored titles as the backend starts, the field key loaded; how many titles it wrote.

        Each conversation still on the placeholder that holds a user turn --
        older than the store's rule, or saved while titles were off or the key
        was absent -- is titled from its typed words, and each automatic title
        drawn under other settings or another rule is drawn again (a name the
        list has since learned takes the title it let through); and each title or basis
        still in plaintext -- written before titles were encrypted, or by a
        process without the key -- is encrypted, when field encryption is on
        (with it off, encrypting changes nothing and nothing is written).
        Run again, it writes nothing; it publishes nothing -- the next change
        of each conversation carries its title. A title that begins as a
        ciphertext does but does not decrypt is left as it is, served empty.
        """
        written = 0
        cfg = _titles_config()
        settled = _settled_mark(cfg) if cfg is not None else ""
        drawn = "%:" + _titles_print(cfg) if cfg is not None else "%"
        with self._lock:
            conn = self._get_connection()
            try:
                # A placeholder settled, a title drawn, under these settings and this rule is left be.
                pending = conn.execute(
                    "SELECT id FROM conversations WHERE ((title_source = 'default' AND title_turn != ?) "
                    "OR (title_source IN ('auto', 'refined') AND title_turn NOT LIKE ?)) AND EXISTS "
                    "(SELECT 1 FROM messages WHERE messages.conversation_id = conversations.id "
                    "AND messages.role = 'user')",
                    (settled, drawn),
                ).fetchall()
                for row in pending:
                    written += self._retitle(conn, row["id"])
                for row in conn.execute("SELECT id, title, title_basis FROM conversations").fetchall():
                    for column in ("title", "title_basis"):
                        plain = row[column]
                        if not plain or plain == _PLACEHOLDER or plain.startswith(_ENCRYPTED_PREFIXES):
                            continue
                        sealed = _encrypt(plain)
                        if sealed != plain:
                            # Only the value it read: a write in between keeps its own.
                            written += conn.execute(
                                f"UPDATE conversations SET {column} = ? WHERE id = ? AND {column} = ?",
                                (sealed, row["id"], plain),
                            ).rowcount
                conn.commit()
            except Exception as e:
                logger.error("Error tending the conversations' titles: %s", type(e).__name__)
                conn.rollback()
                return 0
            finally:
                conn.close()
        return written

    def fold_manual_title(self, title: Any) -> str | None:
        """A title the user typed as it is kept: NFC, one line, white space collapsed; None when it is empty or
        longer than titles.yaml's manual bound (without the titles' configuration, unbounded)."""
        if _titles is None:
            folded = " ".join(str(title).split()) if isinstance(title, str) else ""
            return folded or None
        cfg = _titles_config()
        return _titles.fold_manual(title, cfg.manual_max_chars if cfg is not None else None, _ENCRYPTED_PREFIXES)

    def use_automatic_title(self, conv_id: str) -> bool:
        """Give a conversation's title back to the store's rule; whether the conversation exists.

        The user's own title (manual) is let go: the title is derived again from
        the typed words of the first turns, or is the placeholder. One
        transaction, one publish. While the field encryption refuses, raises
        its refusal and changes nothing: the title it derives could not be
        sealed.
        """
        _refuse_while_encryption_refuses()
        now = datetime.now().isoformat()
        with self._lock:
            conn = self._get_connection()
            try:
                cursor = conn.execute(
                    "UPDATE conversations SET title = ?, title_source = 'default', title_basis = '', title_turn = '', "
                    "updated_at = ? WHERE id = ?",
                    (_PLACEHOLDER, now, conv_id),
                )
                if cursor.rowcount:
                    self._retitle(conn, conv_id)
                conn.commit()
                found = cursor.rowcount > 0
                if found:
                    self._publish(
                        conv_id,
                        lambda: self._sync_snapshot(conn, conv_id),
                        updated_at=now,
                    )
                return found
            except Exception as e:
                logger.error("Error giving conversation %s its automatic title: %s", conv_id, e)
                return False
            finally:
                conn.close()

    def titles_config(self) -> Any:
        """The configuration this store titles under: config/titles.yaml, with the refinement's switch and model a
        machine sets in local.yaml; None when automatic titles are off."""
        return _titles_config()

    def title_of(self, conv_id: str) -> tuple[str, str] | None:
        """``(title, title_source)`` of a conversation as it is served, its turns unread; None when there is none."""
        with self._lock:
            conn = self._get_connection()
            try:
                row = conn.execute("SELECT title, title_source FROM conversations WHERE id = ?", (conv_id,)).fetchone()
            finally:
                conn.close()
        return None if row is None else (_title_read(row["title"]), row["title_source"])

    def title_state(self, conv_id: str) -> tuple[str, str, str, list[str], str] | None:
        """What rule (b) may refine: ``(title_turn, basis, title, words, model)`` while the conversation's title is
        the rule's own as the rule reads it now; None otherwise. Reads only.

        The rule's own: automatic, drawn under these settings and this rule, from a turn that still gives it -- no
        turn before it sealed, its words unchanged. ``words`` are the words rule (a) keeps of that turn
        (``kept_words``): all the model may be handed. ``basis`` is the digest as stored, for the compare-and-set
        of ``commit_refined_title``; ``title`` the rule's title, decrypted; ``model`` the conversation's, "" when
        it has none. A placeholder, a manual, legacy or refined title, a title drawn under other settings or
        another rule, a turn that does not decrypt, and titles off: None.
        """
        cfg = _titles_config()
        if cfg is None or not cfg.enabled:
            return None
        with self._lock:
            conn = self._get_connection()
            try:
                row = conn.execute(
                    "SELECT title, title_source, title_basis, title_turn, model FROM conversations WHERE id = ?",
                    (conv_id,),
                ).fetchone()
                if row is None or row["title_source"] != "auto":
                    return None
                users, turns = self._user_turns(conn, conv_id, cfg)
            except Exception as e:
                logger.warning("Title of conversation %s not read for refining (%s)", conv_id, type(e).__name__)
                return None
            finally:
                conn.close()
        found = _titles.first_typed_source(turns, cfg, defect=_origin_defect)
        # UNREADABLE is a marker of its own, not a title: a turn before the title's does not decrypt.
        if found is None or found is _titles.UNREADABLE:
            return None
        _title, basis, index = found
        if _turn_mark(users[index]["id"], cfg) != row["title_turn"] or _title_read(row["title_basis"]) != basis:
            return None
        content, origin, segments, _context = turns[index]
        words = _titles.kept_words(_titles.typed_text(content, origin, segments), cfg.derive)
        title = _title_read(row["title"])
        if not words or not title:
            return None
        return row["title_turn"], row["title_basis"], title, words, row["model"] or ""

    def commit_refined_title(self, conv_id: str, title_turn: str, basis: str, title: str) -> bool:
        """Write rule (b)'s title over the rule's own; whether it wrote. One transaction, one publish when it wrote.

        Only while the title is still the one refined, by the SQL condition itself: automatic, from the same turn
        under the same print, its digest as stored when ``title_state`` read it. A rename, a deletion, a change of
        the title's turn or of its words, a print changed, an earlier refinement written: nothing is written. And
        only a title rule (a) would keep whole as it stands -- no digit, no code, no password's name, within the
        bound, never cut --, whatever handed it.
        """
        cfg = _titles_config()
        if cfg is None or not cfg.enabled or not isinstance(title, str) \
                or _titles.derive_title(title, cfg.derive) != title or title.endswith(cfg.derive.ellipsis):
            return False
        now = datetime.now().isoformat()
        with self._lock:
            conn = self._get_connection()
            try:
                cursor = conn.execute(
                    "UPDATE conversations SET title = ?, title_source = 'refined', updated_at = ? "
                    "WHERE id = ? AND title_source = 'auto' AND title_turn = ? AND title_basis = ?",
                    (_encrypt(title), now, conv_id, title_turn, basis),
                )
                conn.commit()
                written = cursor.rowcount > 0
                if written:
                    self._publish(
                        conv_id,
                        lambda: self._sync_snapshot(conn, conv_id),
                        updated_at=now,
                    )
                return written
            except Exception as e:
                logger.warning("Refined title of conversation %s not written (%s)", conv_id, type(e).__name__)
                return False
            finally:
                conn.close()

    def update_conversation_metadata(
        self,
        conv_id: str,
        model: str | None = None,
        task_type: str | None = None,
        preset: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Update conversation metadata fields.

        Only updates fields that are not None.

        Args:
            conv_id: Conversation UUID
            model: Model name to set
            task_type: Task type to set
            preset: Preset to set
            metadata: Extra metadata to merge

        Returns:
            True if update succeeded
        """
        now = datetime.now().isoformat()
        with self._lock:
            conn = self._get_connection()
            try:
                # Build query dynamically
                updates = ["updated_at = ?"]
                params: list = [now]

                if model is not None:
                    updates.append("model = ?")
                    params.append(model)
                if task_type is not None:
                    updates.append("task_type = ?")
                    params.append(task_type)
                if preset is not None:
                    updates.append("preset = ?")
                    params.append(preset)
                if metadata is not None:
                    # Fusionne avec les metadata existantes
                    row = conn.execute(
                        "SELECT metadata FROM conversations WHERE id = ?",
                        (conv_id,),
                    ).fetchone()
                    existing = {}
                    if row and row["metadata"]:
                        try:
                            existing = json.loads(row["metadata"])
                        except (json.JSONDecodeError, TypeError):
                            pass
                    existing.update(metadata)
                    updates.append("metadata = ?")
                    params.append(json.dumps(existing))

                params.append(conv_id)
                # Validate column names against allowlist
                for u in updates:
                    col = u.split("=")[0].strip()
                    assert col in _CONV_UPDATE_COLS, f"Invalid column: {col}"
                query = "UPDATE conversations SET {} WHERE id = ?".format(
                    ", ".join(updates)
                )

                cursor = conn.execute(query, params)
                conn.commit()
                updated = cursor.rowcount > 0
                if updated:
                    # Metadata is synced state; publish the new state.
                    self._publish(
                        conv_id,
                        lambda: self._sync_snapshot(conn, conv_id),
                        updated_at=now,
                    )
                return updated
            except Exception as e:
                logger.error(f"Error updating conversation {conv_id}: {e}")
                return False
            finally:
                conn.close()

    # -----------------------------------------------------------------------
    # Messages
    # -----------------------------------------------------------------------

    def apply_synced_conversation(
        self,
        payload: dict[str, Any],
        *,
        deleted: bool = False,
        updated_at: str = "",
        clock: int | None = None,
    ) -> bool:
        """Materialise a synced conversation record into the local store (SYN-01 apply).

        The RECEIVING half of a sync round: a winning CONVERSATION record,
        already reconciled and signature-verified upstream, is written into the
        domain store so it surfaces in this device's app. Deliberately
        HOOK-FREE -- it never calls ``_sync_publish_conversation`` -- so
        applying a received record cannot re-publish it and start an
        apply -> write -> publish echo (which would inflate the clock and
        ping-pong between devices forever; the same reason the note_update
        landing suppresses its store's publish glue).

        Full-state and idempotent: the conversation row is written over
        and its messages are cleared and re-inserted from the payload, so
        applying the same winner twice converges to the same state. Message
        content arrives as plaintext (the journal is cross-device portable) and
        is RE-ENCRYPTED here under this install's field key, exactly like
        :meth:`add_message`, so at rest it stays ciphertext on every device. A
        ``deleted`` record removes the conversation and its messages
        (a converged deletion).

        Fail-secure: a malformed payload or any write error returns False and
        never raises into the round (the caller drops a False-returning record
        rather than journalling unapplied state). The conversations/messages
        tables are flat (no per-row user column), so the store path itself is
        the scope; ``payload['user_id']`` is informational here.

        A deletion's ``clock`` -- the tombstone's, which the round handed --
        keeps the sync journal's floor under it (``_forget_derived``), so the
        tombstone, journalled right after, passes it.
        """
        try:
            conv = payload.get("conversation") if isinstance(payload, dict) else None
            if not isinstance(conv, dict):
                return False
            conv_id = conv.get("id")
            if not isinstance(conv_id, str) or not conv_id:
                return False
            with self._lock:
                conn = self._get_connection()
                try:
                    if deleted:
                        # As a user's deletion: the store's write lock, every
                        # copy of its words, the onion first, the row, the
                        # runs and the commit, then what keeps only ids or
                        # this process's memory of it.
                        conn.commit()
                        conn.execute("BEGIN IMMEDIATE")
                        forgotten: list[str] = []
                        if _holds(conn, conv_id):
                            try:
                                _forget_onion(conv_id)
                                forgotten = _forget_derived(conv_id, below=clock)
                            except ConversationNotForgotten as exc:
                                # Not applied, the conversation kept: the round
                                # drops a record this returns False for,
                                # unjournalled.
                                conn.rollback()
                                logger.error("a peer's deletion of %s not applied: %s", conv_id, exc.reason)
                                return False
                        try:
                            conn.execute(
                                "DELETE FROM messages WHERE conversation_id = ?",
                                (conv_id,),
                            )
                            gone = conn.execute(
                                "DELETE FROM conversations WHERE id = ?", (conv_id,)
                            ).rowcount
                            _forget_runs(conv_id)
                            conn.commit()
                        except BaseException:
                            _remember_again(conv_id, forgotten)
                            raise
                        if gone:
                            _let_go(conv_id)
                            _empty_log(conn, conv_id)
                        return True

                    meta_json = json.dumps(conv.get("metadata") or {})
                    # The received title, one line within the manual bound,
                    # encrypted at rest like the turns. A peer's automatic or
                    # unknown source is frozen here (legacy): its turns arrive
                    # legacy and hold no typed words, so the rule could only
                    # swap its title for a later local turn's words. A manual
                    # title stays the user's. A title the peer could not send
                    # -- empty, its key absent -- is no title: this device's
                    # stays, frozen too when it was automatic -- while a
                    # received turn still holds the words it came from; past
                    # that, the placeholder.
                    title = _received_title(conv.get("title"))
                    received = conv.get("title_source")
                    local = conn.execute(
                        "SELECT title, title_source, title_basis FROM conversations WHERE id = ?", (conv_id,)
                    ).fetchone()
                    if title is None and local is not None:
                        stored_title, source = local["title"], local["title_source"]
                        if source in ("auto", "refined"):
                            if _holds_basis(local["title_basis"], conv.get("messages")) is False:
                                stored_title, source = _PLACEHOLDER, "default"
                            else:
                                source = "legacy"
                    elif title is None or title == _PLACEHOLDER:
                        stored_title, source = _PLACEHOLDER, "default"
                    else:
                        source = "manual" if received == "manual" else "legacy"
                        stored_title = _encrypt(title)
                    # Written over, never put in its place: a row that is
                    # replaced is deleted first, and takes this machine's
                    # own draft and pin of the conversation with it.
                    conn.execute(
                        """INSERT INTO conversations
                           (id, title, created_at, updated_at, model,
                            task_type, preset, metadata, title_source, title_basis, title_turn)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', '')
                           ON CONFLICT(id) DO UPDATE SET
                            title = excluded.title, created_at = excluded.created_at,
                            updated_at = excluded.updated_at, model = excluded.model,
                            task_type = excluded.task_type, preset = excluded.preset,
                            metadata = excluded.metadata, title_source = excluded.title_source,
                            title_basis = excluded.title_basis, title_turn = excluded.title_turn""",
                        (
                            conv_id,
                            stored_title,
                            conv.get("created_at") or "",
                            conv.get("updated_at") or updated_at or "",
                            conv.get("model"),
                            conv.get("task_type"),
                            conv.get("preset"),
                            meta_json,
                            source,
                        ),
                    )
                    # Full-state: clear and re-insert the messages from the
                    # payload. Local message ids are device-local and excluded
                    # from the wire, so a fresh insert is correct.
                    conn.execute(
                        "DELETE FROM messages WHERE conversation_id = ?",
                        (conv_id,),
                    )
                    messages = conv.get("messages")
                    if isinstance(messages, list):
                        refused = 0
                        for m in messages:
                            if not isinstance(m, dict):
                                continue
                            role = m.get("role")
                            content = m.get("content")
                            if not isinstance(role, str) or not isinstance(content, str):
                                continue
                            # Only the user's turns and the answers are a
                            # conversation's: a row of any other role -- a
                            # system message -- is refused, never stored.
                            if role not in ("user", "assistant"):
                                refused += 1
                                continue
                            token_estimate = m.get("token_estimate")
                            if not isinstance(token_estimate, int) or isinstance(
                                token_estimate, bool
                            ):
                                token_estimate = _estimate_tokens(content, m.get("model"))
                            # A received turn is legacy whatever the payload
                            # claims: no peer vouches for who typed it here,
                            # nor for what it was written in sight of.
                            context, lineage = _received_context(m)
                            conn.execute(
                                """INSERT INTO messages
                                   (conversation_id, role, content, timestamp,
                                    token_estimate, model, metadata, origin, segments,
                                    context, lineage)
                                   VALUES (?, ?, ?, ?, ?, ?, ?, 'legacy', '[]', ?, ?)""",
                                (
                                    conv_id,
                                    role,
                                    _encrypt(content),  # ciphertext at rest
                                    m.get("timestamp") or "",
                                    token_estimate,
                                    m.get("model"),
                                    _sealed_metadata(m.get("metadata")),
                                    json.dumps(context),
                                    json.dumps(lineage),
                                ),
                            )
                        if refused:
                            logger.warning(
                                "veilid sync apply: %d received row(s) of a role other than user or "
                                "assistant refused", refused,
                            )
                    conn.commit()
                    # A conversation deleted here and back under its id (a
                    # peer's later record won): every store takes it again.
                    _taken_back(conv_id)
                    return True
                finally:
                    conn.close()
        except Exception:
            logger.warning(
                "veilid sync apply failed for a conversation (no domain change)",
                exc_info=True,
            )
            return False

    def keep_with_answer(self, conv_id: str, message_id: int, key: str, value: Any) -> bool:
        """Keep ``value`` beside a saved answer, under ``key`` of its metadata; its words, their origin and the
        conversation's date do not move. False when the conversation holds no such answer."""
        with self._lock:
            conn = self._get_connection()
            try:
                row = conn.execute(
                    "SELECT metadata FROM messages WHERE id = ? AND conversation_id = ? AND role = 'assistant'",
                    (message_id, conv_id),
                ).fetchone()
                if row is None:
                    return False
                held = json.loads(row[0] or "{}")
                kept = _sealed_metadata({key: value})
                merged = {**(held if isinstance(held, dict) else {}), **json.loads(kept)}
                conn.execute("UPDATE messages SET metadata = ? WHERE id = ?", (json.dumps(merged), message_id))
                conn.commit()
                return True
            finally:
                conn.close()

    def add_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        origin: str = "legacy",
        segments: list | tuple = (),
        context: list | tuple | None = None,
        lineage: list | tuple | None = None,
    ) -> Message | None:
        """Add a message to a conversation.

        Estimates token count and updates conversation's updated_at.

        Args:
            conv_id: Conversation UUID
            role: Message role ('system', 'user', 'assistant')
            content: Message content
            model: Model used (for assistant messages)
            metadata: Additional metadata
            origin: Who wrote the words, in the turn-origin grammar; a
                writer that cannot vouch for one leaves it legacy
            segments: [start, end, base] bounds of the parts that came
                from elsewhere, empty when the whole has the origin
            context: for an answer, the kinds of source the request that
                wrote it held, in the context grammar; left out, the answer
                is legacy with the kinds its flags name. A user turn's
                context is derived from its own parts and never handed.
            lineage: for an answer, those sources as kind:identifier

        Returns:
            The created Message object, or None on error

        Raises:
            OriginError: the origin, segments, context or lineage lie
                outside the grammar, or a user turn is handed a context;
                nothing is written
        """
        defect = _origin_defect(role, origin, segments, len(content or ""))
        if defect is not None:
            raise OriginError(f"message refused, its origin lies outside the grammar: {defect}")
        context, lineage, defect = _turn_context(role, origin, segments, content or "", context, lineage)
        if defect is not None:
            raise OriginError(f"message refused, its context lies outside the grammar: {defect}")
        segments_json = json.dumps([list(s) for s in segments])
        now = datetime.now().isoformat()
        token_estimate = _estimate_tokens(content, model)
        meta_json = _sealed_metadata(metadata)

        with self._lock:
            conn = self._get_connection()
            try:
                # Check that the conversation exists
                exists = conn.execute(
                    "SELECT id FROM conversations WHERE id = ?", (conv_id,)
                ).fetchone()
                if not exists:
                    logger.error(f"Conversation introuvable: {conv_id}")
                    return None

                # A source the user withdrew stays withdrawn: a turn that
                # carries it again -- a copy, a retry, the same document
                # pasted anew -- is written lowered.
                if "withdrawn" not in context and _withdrawn_in(conn, lineage):
                    context = sorted({*context, "withdrawn"})

                # Insere le message
                # Encrypt content at rest
                stored_content = _encrypt(content)
                cursor = conn.execute(
                    """INSERT INTO messages
                       (conversation_id, role, content, timestamp,
                        token_estimate, model, metadata, origin, segments,
                        context, lineage)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (conv_id, role, stored_content, now, token_estimate, model, meta_json,
                     origin, segments_json, json.dumps(context), json.dumps(lineage)),
                )

                # Update updated_at and the conversation model
                update_fields = ["updated_at = ?"]
                update_params: list = [now]
                if model and role == "assistant":
                    update_fields.append("model = ?")
                    update_params.append(model)
                update_params.append(conv_id)

                # Validate column names against allowlist
                for u in update_fields:
                    col = u.split("=")[0].strip()
                    assert col in _CONV_UPDATE_COLS, f"Invalid column: {col}"
                _q = "UPDATE conversations SET {} WHERE id = ?".format(
                    ", ".join(update_fields)
                )
                conn.execute(_q, update_params)
                if role == "user":
                    # The title is a function of the stored turns: written in
                    # this transaction, published with it.
                    self._retitle(conn, conv_id, added=True)

                conn.commit()

                # Domain commit first, then the sync publish
                # (best-effort; the hook builds the full-state snapshot inside
                # its guard, on this already-open connection, and only when
                # sync is available -- the save never pays otherwise).
                self._publish(
                    conv_id,
                    lambda: self._sync_snapshot(conn, conv_id),
                    updated_at=now,
                )

                msg = Message(
                    id=cursor.lastrowid,
                    conversation_id=conv_id,
                    role=role,
                    content=content,
                    timestamp=now,
                    token_estimate=token_estimate,
                    model=model,
                    metadata=metadata or {},
                )
                logger.debug(
                    f"Message ajoute: conv={conv_id[:8]}... role={role} "
                    f"tokens~{token_estimate}"
                )
                return msg
            except Exception as e:
                logger.error(f"Error adding message: {e}")
                return None
            finally:
                conn.close()

    def get_messages(self, conv_id: str) -> list[Message]:
        """Get all messages for a conversation, ordered chronologically.

        Args:
            conv_id: Conversation UUID

        Returns:
            List of Message objects
        """
        with self._lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    """SELECT * FROM messages
                       WHERE conversation_id = ?
                       ORDER BY timestamp ASC, id ASC""",
                    (conv_id,),
                ).fetchall()
                return [self._row_to_message(r) for r in self._shown(conv_id, rows)]
            except Exception as e:
                logger.error(f"Error reading messages {conv_id}: {e}")
                return []
            finally:
                conn.close()

    def get_context_messages(self, conv_id: str) -> list[dict[str, str]]:
        """Get messages in Ollama-ready format [{role, content}, ...].

        Excludes system messages (those are managed by the executor).

        Args:
            conv_id: Conversation UUID

        Returns:
            List of dicts with 'role' and 'content' keys
        """
        messages = self.get_messages(conv_id)
        return [
            m.to_ollama_format()
            for m in messages
            if m.role in ("user", "assistant")
        ]

    def get_mirror_messages(self, conv_id: str) -> list[dict[str, Any]]:
        """The turns of :meth:`get_context_messages`, with who wrote them.

        Same turns, same order, each as role, content, origin and segments.
        This read feeds the onion's mirror and the automatic capture, which
        keep only what the user typed, and nothing else: the model's context
        is built by the read above, which leaves the origin out on purpose.
        Segments that no longer decode are handed on as None, and the mirror
        and the capture then hold the turn legacy. Each turn also carries its
        context and its lineage, read legacy with no lineage when they lie
        outside the grammar, as a withdrawal reads them: the onion keeps the
        lineage beside the turn, so a withdrawal finds what a peel of it
        shows.

        Args:
            conv_id: Conversation UUID

        Returns:
            List of dicts with 'role', 'content', 'origin', 'segments',
            'context', 'lineage' and 'at' (when the turn was written, in UTC;
            None when it does not read)
        """
        with self._lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    """SELECT id, role, content, origin, segments, context, lineage, timestamp FROM messages
                       WHERE conversation_id = ?
                       ORDER BY timestamp ASC, id ASC""",
                    (conv_id,),
                ).fetchall()
            except Exception as e:
                logger.error(f"Error reading messages {conv_id}: {e}")
                return []
            finally:
                conn.close()
        turns = []
        for row in self._shown(conv_id, rows):
            if row["role"] not in ("user", "assistant"):
                continue
            try:
                segments = json.loads(row["segments"])
            except (TypeError, ValueError):
                segments = None
            context, lineage = _stored_context(row["role"], row["origin"], row["context"], row["lineage"])
            turns.append({
                "role": row["role"],
                "content": _decrypt(row["content"]),
                "origin": row["origin"],
                "segments": segments,
                "context": context,
                "lineage": lineage,
                "at": _utc_moment(row["timestamp"]),
            })
        return turns

    def get_labelled_context_messages(self, conv_id: str) -> list[dict[str, Any]]:
        """The turns of :meth:`get_context_messages`, each with its label.

        Same turns, same order, each as role and content with a ``label``:
        the context and lineage it was written with, bound to the digest of
        its content. A request builder carries the label to the point where
        the request is sent; a label that no longer decodes, or lies outside
        the grammar, reads legacy -- the closed position.

        Args:
            conv_id: Conversation UUID

        Returns:
            List of dicts with 'role', 'content' and 'label'
        """
        with self._lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    """SELECT id, role, content, origin, context, lineage FROM messages
                       WHERE conversation_id = ?
                       ORDER BY timestamp ASC, id ASC""",
                    (conv_id,),
                ).fetchall()
            except Exception as e:
                logger.error(f"Error reading messages {conv_id}: {e}")
                return []
            finally:
                conn.close()
        turns = []
        for row in self._shown(conv_id, rows):
            if row["role"] not in ("user", "assistant"):
                continue
            content = _decrypt(row["content"])
            context, lineage = _stored_context(row["role"], row["origin"], row["context"], row["lineage"])
            turns.append({"role": row["role"], "content": content, "label": _label_for(content, context, lineage)})
        return turns

    def withdraw_source(self, source: str) -> int:
        """Lower every turn whose lineage holds ``source``, and every turn whose lineage was cut.

        The user's act of withdrawing a source -- a document, a page, a
        fact -- named as kind:identifier. Each such turn gains the withdrawn
        kind, in one transaction; no kind is ever taken away, and a turn
        already withdrawn is left as it is. The withdrawal is recorded.

        Returns:
            How many turns it lowered

        Raises:
            OriginError: ``source`` is not a lineage entry of the grammar
        """
        defect = (
            _context_defect("assistant", "assistant", [], [source])
            if isinstance(source, str) else "a source is a lineage entry"
        )
        if defect is not None:
            raise OriginError(f"withdrawal refused, the source lies outside the grammar: {defect}")
        lowered = 0
        with self._lock:
            conn = self._get_connection()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    rows = conn.execute(
                        "SELECT id, conversation_id, role, origin, context, lineage FROM messages "
                        "WHERE lineage LIKE ? OR lineage LIKE ?",
                        (f'%"{source}"%', '%"lineage:truncated"%'),
                    ).fetchall()
                    retitle: dict[str, set] = {}
                    for row in rows:
                        context, lineage = _stored_context(row["role"], row["origin"], row["context"], row["lineage"])
                        if (source not in lineage and "lineage:truncated" not in lineage) or "withdrawn" in context:
                            continue
                        conn.execute(
                            "UPDATE messages SET context = ? WHERE id = ?",
                            (json.dumps(sorted({*context, "withdrawn"})), row["id"]),
                        )
                        lowered += 1
                        if row["role"] == "user":
                            retitle.setdefault(row["conversation_id"], set()).add(row["id"])
                    # A withdrawn turn gives no title: each conversation whose
                    # user turn was lowered is titled again, in this transaction.
                    for conv_id in sorted(retitle):
                        self._retitle(conn, conv_id, removed=retitle[conv_id])
                    conn.execute(
                        "INSERT OR IGNORE INTO withdrawn_sources (source, withdrawn_at) VALUES (?, ?)",
                        (source, datetime.now().isoformat()),
                    )
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
            finally:
                conn.close()
        return lowered

    def _provenance_of(self, conv_id: str) -> list[dict[str, Any]]:
        """Each message's origin, segments, context and lineage, in :meth:`get_messages` order.

        What lies outside the grammar reads legacy: an export never says
        more for a turn than the store can vouch for.
        """
        with self._lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    """SELECT id, role, origin, segments, context, lineage FROM messages
                       WHERE conversation_id = ?
                       ORDER BY timestamp ASC, id ASC""",
                    (conv_id,),
                ).fetchall()
            except Exception as e:
                logger.error(f"Error reading messages {conv_id}: {e}")
                return []
            finally:
                conn.close()
        found = []
        for row in self._shown(conv_id, rows):
            try:
                segments = json.loads(row["segments"])
            except (TypeError, ValueError):
                segments = []
            context, lineage = _stored_context(row["role"], row["origin"], row["context"], row["lineage"])
            found.append({"origin": row["origin"], "segments": segments, "context": context, "lineage": lineage})
        return found

    def keep_draft(self, conv_id: str, text: str, pasted: Iterable[Iterable[int]] = ()) -> bool:
        """Keep what is typed for a conversation and not sent, in place of what was kept; an empty text keeps nothing.

        Encrypted as the messages are, and gone with the conversation. It is no turn: the conversation keeps its date,
        and neither a peer, an export nor a search is told of it. False when the store does not hold the conversation.
        """
        body = _encrypt(json.dumps({"text": text, "pasted": [list(span) for span in pasted]})) if text else None
        with self._lock:
            conn = self._get_connection()
            try:
                if conn.execute("SELECT 1 FROM conversations WHERE id = ?", (conv_id,)).fetchone() is None:
                    return False
                if body is None:
                    conn.execute("DELETE FROM drafts WHERE conversation_id = ?", (conv_id,))
                else:
                    conn.execute("INSERT OR REPLACE INTO drafts (conversation_id, body) VALUES (?, ?)", (conv_id, body))
                conn.commit()
                return True
            finally:
                conn.close()

    def give_back(self, conv_id: str, text: str, pasted: Iterable[Iterable[int]] = ()) -> bool:
        """Put a question that was sent and never answered back where it was typed: its turn stored nothing, and the
        words would be gone with the page. Left alone when it is stored after all, or when other words wait there."""
        if not text.strip() or self.draft_of(conv_id) is not None:
            return False
        if any(one.role == "user" and one.content == text for one in self.get_messages(conv_id)[-2:]):
            return False
        return self.keep_draft(conv_id, text, pasted)

    def draft_of(self, conv_id: str) -> dict[str, Any] | None:
        """What was typed for a conversation and not sent: its ``text`` and the ``pasted`` ranges of it, or None.
        One that cannot be read is none."""
        with self._lock:
            conn = self._get_connection()
            try:
                row = conn.execute("SELECT body FROM drafts WHERE conversation_id = ?", (conv_id,)).fetchone()
            finally:
                conn.close()
        if row is None:
            return None
        try:
            kept = json.loads(_decrypt(row["body"]))
            return {"text": str(kept["text"]), "pasted": [[int(a), int(b)] for a, b in kept["pasted"]]}
        except Exception as exc:  # noqa: BLE001 - a draft is a convenience: the conversation opens without it
            logger.warning("a draft cannot be read (%s)", type(exc).__name__)
            return None

    def withdrawn_sources(self) -> list[str]:
        """The sources the user has withdrawn, oldest first."""
        with self._lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    "SELECT source FROM withdrawn_sources ORDER BY withdrawn_at, source"
                ).fetchall()
            except Exception as e:
                logger.error(f"Error reading withdrawn sources: {e}")
                return []
            finally:
                conn.close()
        return [row["source"] for row in rows]

    def get_token_count(self, conv_id: str) -> int:
        """Get the total estimated token count for a conversation.

        Args:
            conv_id: Conversation UUID

        Returns:
            Sum of token_estimate for all messages
        """
        with self._lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    "SELECT id, token_estimate FROM messages WHERE conversation_id = ?", (conv_id,)
                ).fetchall()
                return sum(row["token_estimate"] or 0 for row in self._shown(conv_id, rows))
            except Exception as e:
                logger.error(f"Error counting tokens {conv_id}: {e}")
                return 0
            finally:
                conn.close()

    # -----------------------------------------------------------------------
    # Search
    # -----------------------------------------------------------------------

    def search_conversations(self, query: str, limit: int = 20) -> list[Conversation]:
        """Search conversations by title and message content.

        Args:
            query: Search text
            limit: Maximum results

        Returns:
            List of matching Conversation objects (without messages)
        """
        if not query or not query.strip():
            return []

        # Prepare le terme de search pour LIKE
        search_term = f"%{query.strip()}%"
        cfg = _titles_config()

        with self._lock:
            conn = self._get_connection()
            try:
                # The contents, by SQL: an encrypted content never matches,
                # as before titles. The titles are encrypted like the turns:
                # the newest scan_limit of them are matched here, decrypted
                # and folded -- every one, without the titles' configuration.
                found = {
                    row["id"]: row for row in conn.execute(
                        """SELECT DISTINCT c.* FROM conversations c
                           JOIN messages m ON c.id = m.conversation_id
                           WHERE m.content LIKE ?
                           ORDER BY c.updated_at DESC
                           LIMIT ?""",
                        (search_term, limit),
                    ).fetchall()
                }
                fold = _titles.fold_search if _titles is not None else (
                    lambda text: " ".join(str(text).split()).casefold())
                wanted = fold(query)
                read = _title_reader()
                scan = cfg.search_scan_limit if cfg is not None else -1
                for row in conn.execute(
                    "SELECT * FROM conversations ORDER BY updated_at DESC LIMIT ?", (scan,),
                ).fetchall():
                    if row["id"] not in found and wanted in fold(read(row["title"])):
                        found[row["id"]] = row
                ordered = sorted(found.values(), key=lambda row: row["updated_at"] or "", reverse=True)
                return [self._row_to_conversation(r, read) for r in ordered[:limit]]
            except Exception as e:
                # The query is the user's words: its length alone is said.
                logger.error("Error searching (a query of %d characters): %s", len(query), e)
                return []
            finally:
                conn.close()

    # -----------------------------------------------------------------------
    # Statistiques
    # -----------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """Get statistics about stored conversations.

        Returns:
            Dictionary with counts, models, task types, etc.
        """
        with self._lock:
            conn = self._get_connection()
            try:
                conv_count = conn.execute(
                    "SELECT COUNT(*) as cnt FROM conversations"
                ).fetchone()["cnt"]

                msg_count = conn.execute(
                    "SELECT COUNT(*) as cnt FROM messages"
                ).fetchone()["cnt"]

                total_tokens = conn.execute(
                    "SELECT COALESCE(SUM(token_estimate), 0) as total FROM messages"
                ).fetchone()["total"]

                # Repartition par model
                model_rows = conn.execute(
                    """SELECT model, COUNT(*) as cnt FROM conversations
                       WHERE model IS NOT NULL
                       GROUP BY model ORDER BY cnt DESC"""
                ).fetchall()
                by_model = {r["model"]: r["cnt"] for r in model_rows}

                # Repartition par type de tache
                task_rows = conn.execute(
                    """SELECT task_type, COUNT(*) as cnt FROM conversations
                       WHERE task_type IS NOT NULL
                       GROUP BY task_type ORDER BY cnt DESC"""
                ).fetchall()
                by_task = {r["task_type"]: r["cnt"] for r in task_rows}

                return {
                    "total_conversations": conv_count,
                    "total_messages": msg_count,
                    "total_tokens_estimated": total_tokens,
                    "by_model": by_model,
                    "by_task_type": by_task,
                }
            except Exception as e:
                logger.error(f"Error computing statistics: {e}")
                return {}
            finally:
                conn.close()

    # -----------------------------------------------------------------------
    # Export Markdown
    # -----------------------------------------------------------------------

    def export_conversation_markdown(self, conv_id: str) -> str | None:
        """Export a conversation as a formatted Markdown string.

        Includes conversation metadata (title, model, dates, stats)
        followed by all messages with role headers and timestamps.

        Args:
            conv_id: Conversation UUID

        Returns:
            Markdown string, or None if conversation not found
        """
        conv = self.get_conversation(conv_id)
        if not conv:
            return None

        lines = []

        # --- En-tete ---
        lines.append(f"# {' '.join(conv.title.split()) or _PLACEHOLDER}")
        lines.append("")

        # Metadata block
        lines.append("---")
        lines.append(f"- **Created:** {conv.created_at}")
        lines.append(f"- **Updated:** {conv.updated_at}")
        if conv.model:
            lines.append(f"- **Model:** {conv.model}")
        if conv.task_type:
            lines.append(f"- **Task type:** {conv.task_type}")
        if conv.preset:
            lines.append(f"- **Preset:** {conv.preset}")
        lines.append(f"- **Messages:** {conv.message_count}")
        lines.append(f"- **Tokens (est.):** ~{conv.total_tokens:,}")
        lines.append("---")
        lines.append("")

        # --- Messages ---
        for msg in conv.messages:
            # Role header
            role_label = {
                "user": "User",
                "assistant": "Assistant",
                "system": "System",
            }.get(msg.role, msg.role.capitalize())

            # Timestamp court
            try:
                dt = datetime.fromisoformat(msg.timestamp)
                ts = dt.strftime("%Y-%m-%d %H:%M")
            except (ValueError, TypeError):
                ts = msg.timestamp or ""

            # Ligne d'en-tete du message
            header_parts = [f"### {role_label}"]
            if msg.model and msg.role == "assistant":
                header_parts.append(f"({msg.model})")
            if ts:
                header_parts.append(f"-- {ts}")
            lines.append(" ".join(header_parts))
            lines.append("")

            # Contenu
            lines.append(msg.content)
            lines.append("")

        # --- Pied de page ---
        lines.append("---")
        lines.append(f"*Exported from Opti-Oignon on {datetime.now().strftime('%Y-%m-%d %H:%M')}*")

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Export JSON
    # -----------------------------------------------------------------------

    def export_conversation_json(self, conv_id: str) -> str | None:
        """Export a conversation as a JSON string.

        Includes full conversation metadata and all messages in a
        structured format suitable for re-import or external processing.

        Args:
            conv_id: Conversation UUID

        Returns:
            JSON string (pretty-printed), or None if conversation not found
        """
        conv = self.get_conversation(conv_id)
        if not conv:
            return None
        # Who wrote each message and what it was written in sight of leave
        # with it; a message the read cannot place carries legacy.
        provenance = self._provenance_of(conv_id)
        if len(provenance) != len(conv.messages):
            provenance = []
        unplaced = {"origin": "legacy", "segments": [], "context": ["legacy"], "lineage": []}

        # Structure d'export complete
        export_data = {
            "opti_oignon_version": _APP_VERSION,
            "export_format": "conversation_v1",
            "exported_at": datetime.now().isoformat(),
            "conversation": {
                "id": conv.id,
                "title": conv.title,
                "created_at": conv.created_at,
                "updated_at": conv.updated_at,
                "model": conv.model,
                "task_type": conv.task_type,
                "preset": conv.preset,
                "metadata": conv.metadata,
                "stats": {
                    "message_count": conv.message_count,
                    "total_tokens": conv.total_tokens,
                },
            },
            "messages": [
                {
                    "role": msg.role,
                    "content": msg.content,
                    "timestamp": msg.timestamp,
                    "token_estimate": msg.token_estimate,
                    "model": msg.model,
                    "metadata": msg.metadata,
                    **(provenance[i] if provenance else unplaced),
                }
                for i, msg in enumerate(conv.messages)
            ],
        }

        return json.dumps(export_data, indent=2, ensure_ascii=False)

    # -----------------------------------------------------------------------
    # Export HTML
    # -----------------------------------------------------------------------

    def export_conversation_html(self, conv_id: str) -> str | None:
        """Export a conversation as a self-contained HTML file.

        Generates a standalone HTML document with embedded CSS for
        a clean, readable conversation view. No external dependencies.

        Args:
            conv_id: Conversation UUID

        Returns:
            HTML string, or None if conversation not found
        """
        conv = self.get_conversation(conv_id)
        if not conv:
            return None

        # Echappement HTML basique
        def _esc(text: str) -> str:
            return (
                text.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace('"', "&quot;")
            )

        # Formater le contenu avec support basique des blocs de code
        def _format_content(content: str) -> str:
            lines = content.split("\n")
            result = []
            in_code = False
            for line in lines:
                if line.startswith("```") and not in_code:
                    lang = _esc(line[3:].strip())
                    result.append(f'<pre class="code-block"><code data-lang="{lang}">')
                    in_code = True
                elif line.startswith("```") and in_code:
                    result.append("</code></pre>")
                    in_code = False
                elif in_code:
                    result.append(_esc(line))
                else:
                    result.append(_esc(line))
            if in_code:
                result.append("</code></pre>")
            # .message-content is white-space: pre-wrap, so
            # plain newlines already render as line breaks; <br> joins
            # doubled the spacing on messages without code blocks.
            return "\n".join(result)

        # Construction du HTML
        title_esc = _esc(conv.title)
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

        # Messages HTML
        messages_html = []
        for msg in conv.messages:
            # Whitelist the class value and escape the
            # timestamp fallback (defense in depth; values are
            # app-controlled today).
            role_class = (
                msg.role
                if msg.role in ("user", "assistant", "system")
                else "other"
            )
            role_label = {"user": "User", "assistant": "Assistant", "system": "System"}.get(
                msg.role, msg.role.capitalize()
            )
            role_label = _esc(role_label)

            # Timestamp
            try:
                dt = datetime.fromisoformat(msg.timestamp)
                ts = dt.strftime("%Y-%m-%d %H:%M")
            except (ValueError, TypeError):
                ts = msg.timestamp or ""
            ts = _esc(ts)

            model_badge = ""
            if msg.model and msg.role == "assistant":
                model_esc = _esc(msg.model)
                model_badge = f' <span class="model-badge">{model_esc}</span>'

            content_html = _format_content(msg.content)

            messages_html.append(
                f'<div class="message {role_class}">'
                f'<div class="message-header">'
                f'<span class="role">{role_label}</span>{model_badge}'
                f'<span class="timestamp">{ts}</span>'
                f'</div>'
                f'<div class="message-content">{content_html}</div>'
                f'</div>'
            )

        messages_block = "\n".join(messages_html)

        # Metadata
        meta_parts = [f"Created: {_esc(conv.created_at)}", f"Updated: {_esc(conv.updated_at)}"]
        if conv.model:
            meta_parts.append(f"Model: {_esc(conv.model)}")
        if conv.task_type:
            meta_parts.append(f"Task: {_esc(conv.task_type)}")
        meta_parts.append(f"Messages: {conv.message_count}")
        meta_parts.append(f"Tokens (est.): ~{conv.total_tokens:,}")
        meta_html = " &middot; ".join(meta_parts)

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_esc} — Opti-Oignon Export</title>
<style>
  :root {{
    --bg: #1a1a2e; --surface: #16213e; --border: #0f3460;
    --text: #e0e0e0; --text-muted: #8899aa;
    --user-bg: #1b2838; --assistant-bg: #0f3460; --system-bg: #2a1a3e;
    --accent: #e94560; --code-bg: #0d1117;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.6;
         max-width: 900px; margin: 0 auto; padding: 20px; }}
  h1 {{ color: var(--accent); margin-bottom: 8px; font-size: 1.6em; }}
  .meta {{ color: var(--text-muted); font-size: 0.85em; margin-bottom: 24px;
           padding-bottom: 16px; border-bottom: 1px solid var(--border); }}
  .message {{ margin-bottom: 16px; padding: 14px 18px; border-radius: 10px;
              border: 1px solid var(--border); }}
  .message.user {{ background: var(--user-bg); }}
  .message.assistant {{ background: var(--assistant-bg); }}
  .message.system {{ background: var(--system-bg); }}
  .message-header {{ display: flex; justify-content: space-between;
                     align-items: center; margin-bottom: 8px; }}
  .role {{ font-weight: 700; font-size: 0.9em; text-transform: uppercase;
           letter-spacing: 0.05em; }}
  .model-badge {{ background: var(--accent); color: #fff; font-size: 0.75em;
                  padding: 2px 8px; border-radius: 4px; margin-left: 8px; }}
  .timestamp {{ color: var(--text-muted); font-size: 0.8em; }}
  .message-content {{ white-space: pre-wrap; word-wrap: break-word; }}
  .code-block {{ background: var(--code-bg); padding: 12px; border-radius: 6px;
                 overflow-x: auto; font-family: 'JetBrains Mono', 'Fira Code', monospace;
                 font-size: 0.88em; margin: 8px 0; }}
  .footer {{ margin-top: 32px; padding-top: 16px; border-top: 1px solid var(--border);
             color: var(--text-muted); font-size: 0.8em; text-align: center; }}
</style>
</head>
<body>
<h1>{title_esc}</h1>
<div class="meta">{meta_html}</div>
{messages_block}
<div class="footer">Exported from Opti-Oignon on {now_str}</div>
</body>
</html>"""

        return html

    # -----------------------------------------------------------------------
    # Ask the last exchange again
    # -----------------------------------------------------------------------

    def _shown(self, conv_id: str, rows: list) -> list:
        """``rows`` without the exchange set aside in this conversation."""
        aside = self._aside.get(conv_id)
        return [row for row in rows if row["id"] not in aside] if aside else rows

    def is_aside(self, conv_id: str) -> bool:
        """Whether an exchange of this conversation is set aside now."""
        return conv_id in self._aside

    def set_aside_last_turn(self, conv_id: str) -> bool:
        """Hide the last exchange while it is asked again: the last answer, when the conversation ends on one, and the
        question before it.

        Nothing is deleted: the reads leave the rows out, so the new answer is written as if they were gone, and
        :meth:`settle_aside` deletes them once a new answer is stored. A model that fails, a Stop or a stopped
        process loses nothing.

        Returns:
            False when an exchange of this conversation is set aside already, or there is none to set aside
        """
        with self._lock:
            if conv_id in self._aside:
                return False
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    """SELECT id, role FROM messages
                       WHERE conversation_id = ?
                       ORDER BY timestamp DESC, id DESC
                       LIMIT 2""",
                    (conv_id,),
                ).fetchall()
            finally:
                conn.close()
            if rows and rows[0]["role"] == "user":
                rows = rows[:1]
            elif [row["role"] for row in rows] != ["assistant", "user"]:
                return False
            self._aside[conv_id] = frozenset(row["id"] for row in rows)
            return True

    def settle_aside(self, conv_id: str, stored: Iterable[int] = ()) -> bool:
        """End what :meth:`set_aside_last_turn` began: the exchange set aside is deleted when the rows the turn
        that asks it again ``stored`` hold a question and an answer, and shown again when they do not: another turn
        answered meanwhile, from another tab, replaces nothing. Harmless when nothing is set aside.

        Returns:
            True when the exchange was replaced
        """
        with self._lock:
            aside = self._aside.pop(conv_id, None)
            new = set(stored) - (aside or frozenset())
            if not aside or not new:
                return False
            conn = self._get_connection()
            try:
                there = conn.execute(
                    f"SELECT role FROM messages WHERE conversation_id = ? AND id IN ({', '.join('?' for _ in new)})",
                    (conv_id, *new),
                ).fetchall()
                if {row["role"] for row in there} != {"user", "assistant"}:
                    return False
                marks = ", ".join("?" for _ in aside)
                gone = conn.execute(
                    f"DELETE FROM messages WHERE conversation_id = ? AND id IN ({marks})", (conv_id, *aside)
                ).rowcount
                self._retitle(conn, conv_id, removed=set(aside))
                conn.commit()
                self._publish(
                    conv_id,
                    lambda: self._sync_snapshot(conn, conv_id),
                    updated_at=datetime.now().isoformat(),
                )
                return gone > 0
            except Exception as e:
                logger.error(f"Error replacing the last exchange of {conv_id}: {e}")
                return False
            finally:
                conn.close()

    # -----------------------------------------------------------------------
    # Delete the last message
    # -----------------------------------------------------------------------

    def delete_last_message(self, conv_id: str, role: str | None = None) -> bool:
        """Delete the last message of a conversation.

        Used for retry: remove the failed assistant message before re-generating.

        Args:
            conv_id: Conversation UUID
            role: If specified, only delete if the last message has this role.
                  Prevents accidental deletion of user messages.

        Returns:
            True if a message was deleted
        """
        with self._lock:
            conn = self._get_connection()
            try:
                # Find the last message
                row = conn.execute(
                    """SELECT id, role FROM messages
                       WHERE conversation_id = ?
                       ORDER BY timestamp DESC, id DESC
                       LIMIT 1""",
                    (conv_id,),
                ).fetchone()

                if not row:
                    return False

                # Check le role si specifie
                if role and row["role"] != role:
                    logger.debug(
                        f"delete_last_message: last msg is '{row['role']}', "
                        f"attendu '{role}' -- pas de suppression"
                    )
                    return False

                conn.execute("DELETE FROM messages WHERE id = ?", (row["id"],))
                if row["role"] == "user":
                    # The deleted turn may be the one the title came from.
                    self._retitle(conn, conv_id, removed={row["id"]})
                conn.commit()
                logger.debug(f"Dernier message supprime: id={row['id']} conv={conv_id[:8]}")
                # A retry-delete is an edit of the conversation,
                # not a deletion of it; publish the reduced full state.
                self._publish(
                    conv_id,
                    lambda: self._sync_snapshot(conn, conv_id),
                    updated_at=datetime.now().isoformat(),
                )
                return True

            except Exception as e:
                logger.error(f"Error deleting last message: {e}")
                return False
            finally:
                conn.close()

    # -----------------------------------------------------------------------
    # Migration from the legacy JSON history
    # -----------------------------------------------------------------------

    def migrate_json_history(self, history_dir: Path | None = None) -> tuple[int, int]:
        """Import legacy JSON history as single-turn conversations.

        Each HistoryEntry becomes a conversation with one user message
        and one assistant message.

        Args:
            history_dir: Path to legacy history directory
                         (default: DATA_DIR/history)

        Returns:
            Tuple (imported_count, error_count)
        """
        history_dir = history_dir or (DATA_DIR / "history")

        if not history_dir.exists():
            logger.info("No history directory found, nothing to migrate")
            return (0, 0)

        imported = 0
        errors = 0

        # Iterate over all JSON history files
        json_files = sorted(history_dir.glob("history_*.json"))
        if not json_files:
            logger.info("No JSON history file found")
            return (0, 0)

        logger.info(f"Migration: {len(json_files)} fichiers trouves")

        for filepath in json_files:
            try:
                with open(filepath, encoding="utf-8") as f:
                    entries = json.load(f)

                if not isinstance(entries, list):
                    continue

                for entry in entries:
                    try:
                        self._migrate_single_entry(entry)
                        imported += 1
                    except Exception as e:
                        logger.warning(f"Error migrating entry: {e}")
                        errors += 1

            except Exception as e:
                logger.warning(f"Error reading file {filepath.name}: {e}")
                errors += 1

        logger.info(f"Migration terminee: {imported} importes, {errors} erreurs")
        return (imported, errors)

    def _migrate_single_entry(self, entry: dict[str, Any]) -> None:
        """Migrate a single HistoryEntry into a conversation.

        Create a conversation with a title derived from the question,
        then add a user message and an assistant message.
        """
        question = entry.get("question", "")
        response = entry.get("response", "")
        if not question and not response:
            return

        timestamp = entry.get("timestamp", datetime.now().isoformat())
        model = entry.get("model")
        task_type = entry.get("task_type")
        preset = entry.get("preset_used")

        # Titre: premiers 80 caracteres de la question
        title = question[:80].strip()
        if len(question) > 80:
            title += "..."
        if not title:
            title = "Imported entry"

        # Metadata de l'ancien format
        meta = {
            "migrated_from": "json_history",
            "original_id": entry.get("id", ""),
            "temperature": entry.get("temperature"),
            "duration_seconds": entry.get("duration_seconds"),
            "rating": entry.get("rating"),
            "tags": entry.get("tags", []),
        }
        # Clean up None values
        meta = {k: v for k, v in meta.items() if v is not None}

        conv_id = str(uuid.uuid4())
        meta_json = json.dumps(meta)

        with self._lock:
            conn = self._get_connection()
            try:
                # Create the conversation with original timestamps
                # An imported title is the old history's, never replaced
                # (legacy); it and the turns are encrypted at rest.
                conn.execute(
                    """INSERT INTO conversations
                       (id, title, created_at, updated_at, model, task_type, preset, metadata,
                        title_source, title_basis)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'legacy', '')""",
                    (conv_id, _encrypt(title), timestamp, timestamp, model, task_type, preset, meta_json),
                )

                # Message user. An imported entry is legacy: the old
                # history never said who wrote its words.
                user_tokens = _estimate_tokens(question, model)
                conn.execute(
                    """INSERT INTO messages
                       (conversation_id, role, content, timestamp, token_estimate, model, metadata,
                        origin, segments)
                       VALUES (?, ?, ?, ?, ?, ?, '{}', 'legacy', '[]')""",
                    (conv_id, "user", _encrypt(question), timestamp, user_tokens, None),
                )

                # Message assistant
                if response:
                    assistant_tokens = _estimate_tokens(response, model)
                    conn.execute(
                        """INSERT INTO messages
                           (conversation_id, role, content, timestamp, token_estimate, model, metadata,
                            origin, segments)
                           VALUES (?, ?, ?, ?, ?, ?, '{}', 'legacy', '[]')""",
                        (conv_id, "assistant", _encrypt(response), timestamp, assistant_tokens, model),
                    )

                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()


# ============================================================================
# INSTANCE GLOBALE
# ============================================================================

# Instance partagee, initialisee au premier import
conversation_manager = ConversationManager()


# ============================================================================
# FONCTIONS UTILITAIRES (acces rapide)
# ============================================================================

def create_conversation(**kwargs) -> Conversation:
    """Shortcut to create a conversation."""
    return conversation_manager.create_conversation(**kwargs)


def get_conversation(conv_id: str) -> Conversation | None:
    """Shortcut to retrieve a conversation."""
    return conversation_manager.get_conversation(conv_id)


def list_conversations(limit: int = 50, offset: int = 0) -> list[Conversation]:
    """Shortcut to list conversations."""
    return conversation_manager.list_conversations(limit, offset)


def add_message(conv_id: str, role: str, content: str, **kwargs) -> Message | None:
    """Shortcut to add a message."""
    return conversation_manager.add_message(conv_id, role, content, **kwargs)


def search_conversations(query: str) -> list[Conversation]:
    """Shortcut to search conversations."""
    return conversation_manager.search_conversations(query)


def export_conversation_markdown(conv_id: str) -> str | None:
    """Shortcut to export a conversation as Markdown."""
    return conversation_manager.export_conversation_markdown(conv_id)


def export_conversation_json(conv_id: str) -> str | None:
    """Shortcut to export a conversation as JSON."""
    return conversation_manager.export_conversation_json(conv_id)


def export_conversation_html(conv_id: str) -> str | None:
    """Shortcut to export a conversation as HTML."""
    return conversation_manager.export_conversation_html(conv_id)


def delete_last_message(conv_id: str, role: str | None = None) -> bool:
    """Shortcut to delete the last message."""
    return conversation_manager.delete_last_message(conv_id, role)


# ============================================================================
# CLI - TESTS
# ============================================================================

if __name__ == "__main__":
    import tempfile

    print("=" * 60)
    print("  CONVERSATION MANAGER - Tests CLI")
    print("=" * 60)
    print()

    # Utilise une DB temporaire pour les tests
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_conversations.db"
        manager = ConversationManager(db_path=db_path)

        # --- Test 1: Creation de conversation ---
        print("[TEST 1] Creation de conversation")
        conv = manager.create_conversation(
            title="Test: R debugging",
            model="qwen3-coder:30b",
            task_type="code_r",
        )
        assert conv is not None
        assert conv.title == "Test: R debugging"
        assert conv.id is not None
        print(f"  OK - id={conv.id[:12]}... title='{conv.title}'")

        # --- Test 2: Ajout de messages ---
        print("\n[TEST 2] Ajout de messages")
        msg1 = manager.add_message(conv.id, "user", "Comment calculer une ANOVA en R?")
        assert msg1 is not None
        assert msg1.role == "user"
        assert msg1.token_estimate > 0
        print(f"  OK - user msg id={msg1.id} tokens~{msg1.token_estimate}")

        msg2 = manager.add_message(
            conv.id, "assistant",
            "Pour une ANOVA a un facteur en R:\n\n"
            "```r\nresult <- aov(response ~ factor, data = df)\n"
            "summary(result)\n```\n\n"
            "Utilisez TukeyHSD(result) pour les comparaisons post-hoc.",
            model="qwen3-coder:30b",
        )
        assert msg2 is not None
        print(f"  OK - assistant msg id={msg2.id} tokens~{msg2.token_estimate}")

        msg3 = manager.add_message(conv.id, "user", "Et pour une ANOVA a deux facteurs?")
        msg4 = manager.add_message(
            conv.id, "assistant",
            "```r\nresult <- aov(response ~ factor1 * factor2, data = df)\n```",
            model="qwen3-coder:30b",
        )
        print("  OK - 4 messages au total")

        # --- Test 3: Lecture de conversation ---
        print("\n[TEST 3] Lecture de conversation avec messages")
        loaded = manager.get_conversation(conv.id)
        assert loaded is not None
        assert loaded.message_count == 4
        assert loaded.total_tokens > 0
        print(f"  OK - {loaded.message_count} messages, ~{loaded.total_tokens} tokens")

        # --- Test 4: Format Ollama ---
        print("\n[TEST 4] Format context messages (Ollama)")
        ctx = manager.get_context_messages(conv.id)
        assert len(ctx) == 4  # Pas de system message
        assert all("role" in m and "content" in m for m in ctx)
        print(f"  OK - {len(ctx)} messages prets pour Ollama")
        for m in ctx:
            preview = m["content"][:50].replace("\n", " ")
            print(f"       {m['role']:>9}: {preview}...")

        # --- Test 5: Token count ---
        print("\n[TEST 5] Comptage tokens")
        total = manager.get_token_count(conv.id)
        assert total > 0
        print(f"  OK - Total: ~{total} tokens")

        # --- Test 6: Liste des conversations ---
        print("\n[TEST 6] Listage conversations")
        # Create some additional conversations
        conv2 = manager.create_conversation(title="Python debugging", model="qwen3-coder:30b")
        manager.add_message(conv2.id, "user", "How to use pandas merge?")
        conv3 = manager.create_conversation(title="Scientific writing", model="nemotron-3-nano:30b")
        manager.add_message(conv3.id, "user", "Review my abstract about BCI biodiversity")

        conversations = manager.list_conversations()
        assert len(conversations) == 3
        print(f"  OK - {len(conversations)} conversations")
        for c in conversations:
            print(f"       [{c.updated_at[:10]}] {c.title}")

        # --- Test 7: Renommage ---
        print("\n[TEST 7] Renommage")
        ok = manager.rename_conversation(conv.id, "ANOVA en R - Session complete")
        assert ok
        renamed = manager.get_conversation(conv.id)
        assert renamed.title == "ANOVA en R - Session complete"
        print(f"  OK - Nouveau titre: '{renamed.title}'")

        # --- Test 8: Search ---
        print("\n[TEST 8] Search")
        results = manager.search_conversations("ANOVA")
        assert len(results) >= 1
        print(f"  OK - 'ANOVA' -> {len(results)} resultats")

        results2 = manager.search_conversations("pandas")
        assert len(results2) >= 1
        print(f"  OK - 'pandas' -> {len(results2)} resultats")

        results3 = manager.search_conversations("biodiversity")
        assert len(results3) >= 1
        print(f"  OK - 'biodiversity' -> {len(results3)} resultats")

        results4 = manager.search_conversations("xyznonexistent")
        assert len(results4) == 0
        print(f"  OK - 'xyznonexistent' -> {len(results4)} resultats")

        # --- Test 9: Update metadata ---
        print("\n[TEST 9] Update metadata")
        ok = manager.update_conversation_metadata(
            conv.id, task_type="code_r", metadata={"source": "test"}
        )
        assert ok
        updated = manager.get_conversation(conv.id)
        assert updated.task_type == "code_r"
        assert updated.metadata.get("source") == "test"
        print(f"  OK - task_type={updated.task_type}, meta={updated.metadata}")

        # --- Test 10: Statistiques ---
        print("\n[TEST 10] Statistiques")
        stats = manager.get_stats()
        assert stats["total_conversations"] == 3
        assert stats["total_messages"] >= 6
        print(f"  OK - {stats['total_conversations']} convs, "
              f"{stats['total_messages']} msgs, "
              f"~{stats['total_tokens_estimated']} tokens")
        print(f"       Models: {stats['by_model']}")
        print(f"       Taches: {stats['by_task_type']}")

        # --- Test 11: Suppression ---
        print("\n[TEST 11] Suppression")
        ok = manager.delete_conversation(conv2.id)
        assert ok
        assert manager.get_conversation(conv2.id) is None
        remaining = manager.list_conversations()
        assert len(remaining) == 2
        print(f"  OK - Conversation supprimee, {len(remaining)} restantes")

        # --- Test 12: Migration JSON ---
        print("\n[TEST 12] Migration JSON")
        # Create dummy history JSON files
        fake_history_dir = Path(tmpdir) / "history"
        fake_history_dir.mkdir()

        fake_entries = [
            {
                "id": "abc123",
                "timestamp": "2026-02-20T10:30:00",
                "question": "Comment installer vegan en R?",
                "refined_question": "Comment installer le package vegan en R?",
                "response": "install.packages('vegan')",
                "task_type": "code_r",
                "model": "qwen3-coder:30b",
                "temperature": 0.3,
                "duration_seconds": 1.5,
                "tags": ["r", "ecology"],
            },
            {
                "id": "def456",
                "timestamp": "2026-02-20T14:00:00",
                "question": "Explain Shannon diversity index",
                "refined_question": "Explain Shannon diversity index H'",
                "response": "The Shannon diversity index H' = -sum(pi * ln(pi))...",
                "task_type": "science",
                "model": "nemotron-3-nano:30b",
                "temperature": 0.5,
            },
        ]

        with open(fake_history_dir / "history_2026-02-20.json", "w") as f:
            json.dump(fake_entries, f)

        imported, errs = manager.migrate_json_history(fake_history_dir)
        assert imported == 2
        assert errs == 0
        print(f"  OK - {imported} entrees importees, {errs} erreurs")

        # Check that migrated conversations appear
        all_convs = manager.list_conversations(limit=100)
        migrated = [c for c in all_convs if "migrated_from" in c.metadata]
        print(f"  OK - {len(migrated)} conversations migrees trouvees")

        # --- Test 13: Conversation inexistante ---
        print("\n[TEST 13] Cas limites")
        assert manager.get_conversation("nonexistent-id") is None
        assert manager.delete_conversation("nonexistent-id") is False
        assert manager.rename_conversation("nonexistent-id", "test") is False
        assert manager.add_message("nonexistent-id", "user", "test") is None
        assert manager.get_messages("nonexistent-id") == []
        assert manager.get_token_count("nonexistent-id") == 0
        assert manager.search_conversations("") == []
        print("  OK - Tous les cas limites geres sans erreur")

        # --- Resume ---
        print()
        print("=" * 60)
        print("  TOUS LES TESTS PASSES")
        print("=" * 60)

        final_stats = manager.get_stats()
        print(f"\n  Base finale: {final_stats['total_conversations']} conversations, "
              f"{final_stats['total_messages']} messages")
