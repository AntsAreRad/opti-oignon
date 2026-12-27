#!/usr/bin/env python3
"""
User data management for Opti-Oignon.

Provides GDPR-ready user data export and cascade deletion:
- Export all user data (conversations, memories, RAG docs, plugin configs,
  preferences) as JSON
- Cascade delete all user artifacts with audit trail
- Per-user RAG collection namespacing helpers
- Per-user plugin configuration scoping

This module orchestrates cross-module data operations without
tightly coupling to individual storage implementations.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy imports for cross-module access
# ---------------------------------------------------------------------------


def _get_conversation_manager() -> Any:
    try:
        from opti_oignon.conversation import conversation_manager
        return conversation_manager
    except ImportError:
        return None


def _get_memory_manager() -> Any:
    try:
        from opti_oignon.memory import memory_manager
        return memory_manager
    except ImportError:
        return None


def _get_canonical_memory_store() -> Any:
    """Two-tier canonical memory store (user-scoped list/clear). UD-03. A store that cannot be opened raises: its
    caller names it."""
    try:
        from opti_oignon.memory import get_canonical_store
    except ImportError:
        return None
    return get_canonical_store()


def _get_vector_memory_store() -> Any:
    """Two-tier vector memory store (user-scoped clear). UD-03. A store that cannot be opened raises: its caller
    names it."""
    try:
        from opti_oignon.memory import get_vector_store
    except ImportError:
        return None
    return get_vector_store()


def _get_rag_store() -> Any:
    """The knowledge base's store when there is one -- built by this process, or its file on disk -- never built to be
    asked: building it makes its folder, its files and its vector client."""
    try:
        from opti_oignon.rag_store import existing_rag_store
        return existing_rag_store()
    except ImportError:
        return None


def _cleared_audit() -> list[str]:
    """The knowledge base's injection audit cleared whole, overwritten, its log emptied, when its file is there; a
    log a read or a write in progress kept, named."""
    from opti_oignon.rag_sanitizer import existing_audit_log

    audit = existing_audit_log()
    if audit is None or not audit.clear_all()[1]:
        return []
    return [f"{WIPE_WHEN_NAMED['knowledge'][1]} (a read or a write in progress keeps what was erased in the "
            "database's file until it ends)"]


def _removed_jobs(data_dir: Any) -> list[str]:
    """Every knowledge-base ingest job and file record removed, overwritten, the log emptied, when their file is
    there (in the knowledge base's folder, else the default one); a log a read or a write in progress kept,
    named."""
    from opti_oignon.rag.batch_ingest import existing_jobs

    if data_dir is None:
        from opti_oignon.config import DATA_DIR

        data_dir = Path(DATA_DIR) / "rag"
    jobs = existing_jobs(data_dir)
    if jobs is None or not jobs.forget_all()[1]:
        return []
    return [f"{WIPE_WHEN_NAMED['knowledge'][2]} (a read or a write in progress keeps what was erased in the "
            "database's file until it ends)"]


def _get_pending_store() -> Any:
    """The review queue of pending writes: the agent's memory and notes writes waiting for the user. A queue that
    cannot be opened raises: its caller names it."""
    try:
        from opti_oignon.pending_writes import get_pending_store
    except ImportError:
        return None
    return get_pending_store()


def _get_user_settings_store() -> Any:
    try:
        from opti_oignon.user_isolation import user_settings_store
        return user_settings_store
    except ImportError:
        return None


def _get_plugin_config_store() -> Any:
    try:
        from opti_oignon.plugin_user_config import get_plugin_user_config_store
        return get_plugin_user_config_store()
    except ImportError:
        return None


def _get_plugin_review_store() -> Any:
    """Plugin review store."""
    try:
        from opti_oignon.plugin_reviews import plugin_review_store
        return plugin_review_store
    except ImportError:
        return None


def _get_user_key_manager() -> Any:
    try:
        from opti_oignon.user_key_manager import get_user_key_manager
        return get_user_key_manager()
    except ImportError:
        return None


def _get_admin_audit() -> Any:
    try:
        from opti_oignon.admin_audit import log_admin_event
        return log_admin_event
    except ImportError:
        return None


def _get_response_cache() -> Any:
    """The response cache: answers kept for a repeated request."""
    try:
        from opti_oignon.response_cache import response_cache
        return response_cache
    except ImportError:
        return None


def _get_semantic_cache() -> Any:
    """The semantic cache: answers kept for a similar request."""
    try:
        from opti_oignon.semantic_cache import semantic_cache
        return semantic_cache
    except ImportError:
        return None


def _get_offline_queue() -> Any:
    """The offline queue: what an older version queued while the engine was unreachable."""
    try:
        from opti_oignon.sync_queue import sync_queue
        return sync_queue
    except ImportError:
        return None


def _get_decision_preferences() -> Any:
    """The coding agent's decision preferences: each approve, modify or abort, with its context."""
    try:
        from opti_oignon.session_fingerprint import empty_preferences
        return empty_preferences
    except ImportError:
        return None


def _get_humanizer_feedback() -> Any:
    """The humanizer's feedback: the texts it compared, and how the user rated them."""
    try:
        from opti_oignon.humanizer import empty_feedback
        return empty_feedback
    except ImportError:
        return None


def _get_learned_router() -> Any:
    """The learned router: the queries it kept to learn from, and the model learned from them."""
    try:
        from opti_oignon.learned_router import empty
        return empty
    except ImportError:
        return None


def _get_command_line_history() -> Any:
    """The command line's history: each question asked there, and its answer."""
    try:
        from opti_oignon.history import forget_every_entry
        return forget_every_entry
    except ImportError:
        return None


def _get_code_outputs() -> Any:
    """The images code runs copied out of their sandboxes, by conversation and of none."""
    try:
        from opti_oignon.code_executor import empty_outputs
        return empty_outputs
    except ImportError:
        return None


def _get_mycelium_stores() -> Any:
    """The Mycelium's stores: each corpus's first sentences, headings, names, tokens, vectors and file cards."""
    try:
        from opti_oignon.mycelium.place import remove_every_store
        return remove_every_store
    except ImportError:
        return None


def _get_turn_index() -> Any:
    """The turn index: every turn of each conversation and its vector (block 280)."""
    try:
        from opti_oignon.turn_index import clear
        return clear
    except ImportError:
        return None


def _get_feedback() -> Any:
    """The feedback store: each rating and its words, a conversation's or none."""
    try:
        from opti_oignon.feedback import empty
        return empty
    except ImportError:
        return None


def _get_knowledge_base_searches() -> Any:
    """The knowledge base's search log: each query, word for word, and what it cited."""
    try:
        from opti_oignon.rag_store import forget_every_query
        return forget_every_query
    except ImportError:
        return None


def _absent(error: ModuleNotFoundError, module: str) -> bool:
    """Whether an import failed because the module, or a package it would be in, is not in this tree -- then it holds
    nothing; a module that is there and fails to load is broken, and its caller names it."""
    return bool(error.name) and (error.name == module or module.startswith(error.name + "."))


def _get_notes_store() -> Any:
    """The notes store: every note, its attachments' manifest and their derived text, the whole install's (built
    single-user). None when this tree has no notes; one that is there and cannot be loaded or opened raises."""
    try:
        from opti_oignon.notes.notes_store import get_notes_store
    except ModuleNotFoundError as e:
        if _absent(e, "opti_oignon.notes.notes_store"):
            return None
        raise
    return get_notes_store()


def _get_skill_registry() -> Any:
    """The skills' registry: every skill and draft, the whole install's (no user scope). None when this tree has no
    skills; one that is there and cannot be loaded raises. Getting it makes no folder."""
    try:
        from opti_oignon.agent.skills import get_skill_registry
    except ModuleNotFoundError as e:
        if _absent(e, "opti_oignon.agent.skills"):
            return None
        raise
    return get_skill_registry()


def _forgotten_offers() -> list[str]:
    """Every skill a paired device offered and this device has not approved, forgotten from the deferred ledger,
    overwritten, its log emptied, when its file is there; none in a tree without the ledger."""
    try:
        from opti_oignon.veilid.deferred_ledger import forget_offers
    except ModuleNotFoundError as e:
        if _absent(e, "opti_oignon.veilid.deferred_ledger"):
            return []
        raise
    forget_offers("skill")
    return []


def _get_project_store() -> Any:
    """The projects store: every project, its files and outputs, the whole install's (no user scope). None when this
    tree has no projects; one that is there and cannot be loaded raises."""
    try:
        from opti_oignon.projects import project_store
    except ModuleNotFoundError as e:
        if _absent(e, "opti_oignon.projects"):
            return None
        raise
    return project_store


def _single_user() -> bool:
    """Whether the install runs for one user, by the auth manager's own rule -- multi-user when it cannot be read.
    Then every install-wide store is that one user's, and the wipe removes it."""
    try:
        from opti_oignon.auth import auth_manager
    except ImportError:
        return False
    try:
        return auth_manager is not None and auth_manager.single_user_mode is True
    except Exception:  # noqa: BLE001 - unsure is multi-user, which removes nothing install-wide
        return False


def _the_one_user(user_id: str) -> bool:
    """Whether ``user_id`` names a single-user install's one user: the local user, or its one account. A wipe asked
    for any other name removes nothing install-wide: the install's stores are not that name's."""
    if user_id == "local":
        return True
    try:
        from opti_oignon.auth import auth_manager
    except ImportError:
        return False
    try:
        return (auth_manager is not None and auth_manager.count_users() == 1
                and auth_manager.get_user(user_id) is not None)
    except Exception:  # noqa: BLE001 - unsure is not the one user, which removes nothing install-wide
        return False


def _failed(failed: list[str] | None, label: str, error: BaseException, done: str = "deleted") -> None:
    """Name a store the wipe removes for the user that could not be removed (or its log, emptied): added to
    ``failed``, which the answer's ``not_covered`` carries."""
    if failed is not None:
        failed.append(f"{label} (not {done}: {type(error).__name__})")


def _guarded(failed: list[str], label: str, step: Any, default: Any) -> Any:
    """One step of the wipe: what it answers, or, when it raises -- a store that cannot be opened, say -- its default,
    the step named in ``failed``: no step stops the ones after it."""
    try:
        return step()
    except Exception as e:  # noqa: BLE001 - what stays is said
        logger.warning("The wipe's step for the %s failed: %s", label, e)
        _failed(failed, label, e)
        return default


def _get_run_journal() -> Any:
    """The run journal: the opt-in record of the user's agent runs."""
    try:
        from opti_oignon import run_journal
        return run_journal
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# RAG collection namespacing
# ---------------------------------------------------------------------------

_RAG_USER_PREFIX = "user_"

# Every store the package keeps is classified in ``store_inventory`` (what it holds, what the wipe does with it),
# which a census keeps complete against the code: the lists below are its derivation, in its order, and contracts
# hold them equal to it. They are written out here so that loading the wipe loads nothing else.
#
# Stores a wipe does not remove for the user it is asked for: named in the answer, so it never implies more than it
# did. In single-user mode, for the install's one user, those of the next list leave it.
WIPE_NOT_COVERED = (
    "conversations (store not user-scoped)",
    "artifacts (stored in conversation metadata)",
    "conversation branches store (single-user)",
    "the onion's store (keyed by conversation)",
    "the turn index (every turn of a conversation and its vector; filled only while the onion is on; "
    "memory.yaml's turn_index turns it off)",
    "response/semantic caches (conversation-scoped)",
    "offline queue (single-user)",
    "sandbox audit's words (single-user; the record of what ran is retained)",
    "feedback store (unscoped, FBK-01)",
    "old memory store (single-user, emptied at boot once migrated)",
    "the coding agent's decision preferences (not user-scoped)",
    "humanizer feedback store",
    "learned routing store (the queries, word for word, and the model learned from them)",
    "the command line's history (questions and answers, not user-scoped)",
    "the knowledge base's search log (the queries, not user-scoped)",
    "notes and their updates",
    "note attachments (voice, images)",
    "projects store (single-user)",
    "project files and saved outputs",
    "the knowledge base: documents, their chunks and vectors (not user-scoped)",
    "the knowledge base's index cache (the documents' paths and hashes)",
    "project indexes (chunks of the project files)",
    "the knowledge base's injection audit (the flagged chunks' text)",
    "knowledge-base ingest jobs",
    "legacy vector folders (the documents' chunks in plain text until `db_encryption migrate`)",
    "coding history store",
    "code execution outputs (the images and PDFs a run's code wrote, by conversation, not user-scoped)",
    "the Mycelium's indexes (each corpus's first sentences, headings, names, tokens, vectors and file cards; "
    "not user-scoped)",
    "sandbox exports (the files copied out of a sandbox)",
    "skills (written by the user or accepted from the agent)",
    "skills a paired device offered (waiting for this device's approval)",
    "the garden (allium; no wipe of its own yet)",
    "plugin-owned data stores (plugin-local DBs)",
    "plugin logs (not checked for words)",
    "settings files the user writes (presets, custom pipelines, benchmark profiles, their backups)",
    "sync: paired devices, and every record's latest version in the change feed",
    "the onion's counters (counts only)",
    "context ledger (what each window held, counted)",
    "performance metrics store",
    "telemetry/analytics stores",
    "benchmark stores (history, results)",
    "fine-tune variants registry",
    "agent evaluation stores",
    "the account itself and its second factor (deleting it is its own act)",
)

# The stores above the wipe removes in single-user mode, for the install's one user, where every install-wide store
# is theirs: every conversation deleted through its deletion -- which forgets its branches, artifacts, the onion's
# copy, its cached answers, its sandbox audit's words, its versions in the change feed -- and the stores that only
# keep copies of the user's words emptied. Named as not covered otherwise.
WIPE_SINGLE_USER = (
    "conversations (store not user-scoped)",
    "artifacts (stored in conversation metadata)",
    "conversation branches store (single-user)",
    "the onion's store (keyed by conversation)",
    "the turn index (every turn of a conversation and its vector; filled only while the onion is on; "
    "memory.yaml's turn_index turns it off)",
    "response/semantic caches (conversation-scoped)",
    "offline queue (single-user)",
    "sandbox audit's words (single-user; the record of what ran is retained)",
    "feedback store (unscoped, FBK-01)",
    "old memory store (single-user, emptied at boot once migrated)",
    "the coding agent's decision preferences (not user-scoped)",
    "humanizer feedback store",
    "learned routing store (the queries, word for word, and the model learned from them)",
    "the command line's history (questions and answers, not user-scoped)",
    "the knowledge base's search log (the queries, not user-scoped)",
    "code execution outputs (the images and PDFs a run's code wrote, by conversation, not user-scoped)",
    "the Mycelium's indexes (each corpus's first sentences, headings, names, tokens, vectors and file cards; "
    "not user-scoped)",
)

# Stores the wipe removes only when the request names them, by the word it uses: in single-user mode, for the
# install's one user, after the preview's phrase is repeated (``wipe_preview``). Named as not covered otherwise.
WIPE_WHEN_NAMED = {
    "notes": (
        "notes and their updates",
        "note attachments (voice, images)",
    ),
    "projects": (
        "projects store (single-user)",
        "project files and saved outputs",
        "project indexes (chunks of the project files)",
    ),
    "knowledge": (
        "the knowledge base: documents, their chunks and vectors (not user-scoped)",
        "the knowledge base's injection audit (the flagged chunks' text)",
        "knowledge-base ingest jobs",
    ),
    "skills": (
        "skills (written by the user or accepted from the agent)",
        "skills a paired device offered (waiting for this device's approval)",
    ),
}

# Stores every wipe removes for the user it is asked for, in any mode: what the preview says goes.
WIPE_REMOVED = (
    "run journal (opt-in record of agent runs)",
    "facts and their vectors (the vector store's namespace of the facts)",
    "pending writes (proposals waiting for the user)",
    "settings and encryption key salts",
    "plugin settings",
    "plugin reviews",
)

# Stores the export leaves out though the wipe covers them. The run journal
# keeps the user's typed words sealed under the retention they consented to:
# an export would be a copy outside both. The wipe removes it whole.
EXPORT_NOT_COVERED = (
    "run journal (opt-in record of agent runs; wiped with the user's data, never exported)",
    "note attachments' bytes (each attachment's kind, size, hash and derived text are exported; its bytes are "
    "downloaded from its note)",
    "project files' and outputs' bytes (each one's name, size and what was drawn from it are exported; its bytes "
    "are downloaded from its project)",
)

# Stores deliberately RETAINED on a per-user wipe. Audit trails are accountability records; erasing them on request
# would defeat their purpose. Surfaced alongside not_covered so the wipe result is honest about what survives by
# design (a known GDPR tension).
WIPE_RETAINED_BY_DESIGN = (
    "sandbox audit: the record of what ran, without its words",
    "admin audit log (accountability trail)",
    "audit chain (tamper-evident security trail)",
)


# ---------------------------------------------------------------------------
# The wipe's request: what it removes only when named
# ---------------------------------------------------------------------------

# What the preview says to the user about the paired devices, word for word in the panel.
NOTES_NOTICE = ("Each note's deletion is published to your paired devices, which forget it too when they next sync; "
                "one the sync journal cannot take now is named, and published at the next deletion. "
                "Export your data first to keep a copy.")
# What the preview says to the user when the projects are named.
PROJECTS_NOTICE = ("The export carries each project, its instructions, its long documents and what was drawn from its files, "
                   "not the files themselves: download the files and outputs you want to keep from their project first.")
# What the preview says to the user when the knowledge base is named.
KNOWLEDGE_NOTICE = ("The export carries each collection of the knowledge base, its documents and their chunks' text; "
                    "the files they were read from are not kept by the app: keep your own copies.")
# What the preview says to the user when the skills are named.
SKILLS_NOTICE = ("Each skill's deletion is published to your paired devices, which forget it too when they next sync; "
                 "one the sync journal cannot take now is named, and published at the next deletion. The skills a "
                 "paired device offered and you have not approved go too. The export carries each skill and the "
                 "versions its history keeps.")
# Said beside it when the notes hidden here cannot be counted.
NOTES_UNREAD_NOTICE = ("The sync journal cannot be read: the notes hidden here that a paired device still shows are "
                       "not counted, and a wipe now would leave them.")


class WipeRefused(Exception):
    """A wipe, or its preview, refused before anything is removed: ``status`` is what the route answers (409: not for
    this install or this name, or the preview's counts have moved; 422: a word the wipe does not know, or the phrase
    missing; 503: what the request names cannot be read), ``reason`` says why."""

    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


def _named(remove: Any) -> tuple[str, ...]:
    """The words a request names, each once, sorted; a word the wipe does not remove on request refuses (422)."""
    words = tuple(sorted({str(word).strip() for word in (remove or ()) if str(word).strip()}))
    unknown = [word for word in words if word not in WIPE_WHEN_NAMED]
    if unknown:
        raise WipeRefused(422, f"the wipe removes nothing on request called {', '.join(unknown)}; it knows "
                               f"{', '.join(sorted(WIPE_WHEN_NAMED))}")
    return words


def _for_the_one_user(user_id: str, words: tuple[str, ...]) -> bool:
    """Whether the wipe is for a single-user install's one user; a request that names content refuses (409)
    otherwise: that content is the install's, never one name's among others."""
    single = _single_user() and _the_one_user(user_id)
    if words and not single:
        raise WipeRefused(409, f"{', '.join(words)}: the install's, removed only for a single-user install's one "
                               "user")
    return single


def _counted(words: tuple[str, ...]) -> dict[str, dict[str, int]]:
    """What each named word holds now, as the preview counts it; one that cannot be read refuses (503)."""
    counts: dict[str, dict[str, int]] = {}
    if "notes" in words:
        try:
            store = _get_notes_store()
            counts["notes"] = ({**store.counts(), "code": store.fingerprint()} if store is not None
                               else {"notes": 0, "attachments": 0, "disputed": 0, "deleted_notes": 0, "code": ""})
        except Exception as e:  # noqa: BLE001 - said, and nothing is removed
            raise WipeRefused(503, f"the notes cannot be read: {type(e).__name__}; nothing removed") from e
    if "projects" in words:
        try:
            store = _get_project_store()
            counts["projects"] = ({**store.counts(), "documents": store.document_count(),
                                   "code": store.fingerprint()} if store is not None
                                  else {"projects": 0, "files": 0, "outputs": 0, "documents": 0, "code": ""})
        except Exception as e:  # noqa: BLE001 - said, and nothing is removed
            raise WipeRefused(503, f"the projects cannot be read: {type(e).__name__}; nothing removed") from e
    if "knowledge" in words:
        try:
            store = _get_rag_store()
            counts["knowledge"] = ({**store.counts(), "code": store.fingerprint()} if store is not None
                                   else {"collections": 0, "documents": 0, "chunks": 0, "code": ""})
        except Exception as e:  # noqa: BLE001 - said, and nothing is removed
            raise WipeRefused(503, f"the knowledge base cannot be read: {type(e).__name__}; nothing removed") from e
    if "skills" in words:
        try:
            registry = _get_skill_registry()
            counts["skills"] = ({**registry.counts(), "code": registry.fingerprint()} if registry is not None
                                else {"skills": 0, "published": 0, "drafts": 0, "versions": 0, "code": ""})
        except Exception as e:  # noqa: BLE001 - said, and nothing is removed
            raise WipeRefused(503, f"the skills cannot be read: {type(e).__name__}; nothing removed") from e
    return counts


def _phrase(counts: dict[str, dict[str, Any]]) -> str:
    """The phrase the user repeats to confirm, binding what the preview counted: ``remove 12 notes a3f9`` -- the
    count the user reads, and four characters drawn from the notes and attachments counted, so a note that came
    while another went, the count unchanged, refuses too."""
    parts = []
    if "notes" in counts:
        # The notes the wipe deletes: those shown here, and those hidden here that a paired device still shows.
        n = counts["notes"]["notes"] + (counts["notes"].get("disputed") or 0)
        parts.append(f"{n} note" + ("" if n == 1 else "s") + (f" {counts['notes']['code']}"
                                                             if counts["notes"].get("code") else ""))
    if "projects" in counts:
        n = counts["projects"]["projects"]
        parts.append(f"{n} project" + ("" if n == 1 else "s") + (f" {counts['projects']['code']}"
                                                                if counts["projects"].get("code") else ""))
    if "knowledge" in counts:
        n = counts["knowledge"]["documents"]
        parts.append(f"{n} knowledge-base document" + ("" if n == 1 else "s")
                     + (f" {counts['knowledge']['code']}" if counts["knowledge"].get("code") else ""))
    if "skills" in counts:
        n = counts["skills"]["skills"]
        parts.append(f"{n} skill" + ("" if n == 1 else "s")
                     + (f" {counts['skills']['code']}" if counts["skills"].get("code") else ""))
    return "remove " + " and ".join(parts)


def wipe_preview(user_id: str, remove: Any = ()) -> dict[str, Any]:
    """What a wipe of ``user_id`` would remove and leave, with ``remove`` naming the content it removes only on
    request: the labels of each, the counts of what is named, the phrase the wipe asks back, and what the paired
    devices are told. Reads only. Refuses (``WipeRefused``) as the wipe itself would."""
    words = _named(remove)
    single = _for_the_one_user(user_id, words)
    removed = [*WIPE_REMOVED, *(WIPE_SINGLE_USER if single else ()),
               *(label for word in words for label in WIPE_WHEN_NAMED[word])]
    preview: dict[str, Any] = {
        "user_id": user_id,
        "single_user": single,
        "remove": list(words),
        "removed": removed,
        "left": [label for label in WIPE_NOT_COVERED if label not in removed],
        "retained_by_design": list(WIPE_RETAINED_BY_DESIGN),
        "on_request": {word: list(labels) for word, labels in WIPE_WHEN_NAMED.items()} if single else {},
    }
    if words:
        counts = _counted(words)
        preview["counts"] = counts
        preview["phrase"] = _phrase(counts)
        notices = []
        if "notes" in words:
            notices.append(NOTES_NOTICE)
            if counts["notes"].get("disputed") is None:
                notices.append(NOTES_UNREAD_NOTICE)
        if "projects" in words:
            notices.append(PROJECTS_NOTICE)
        if "knowledge" in words:
            notices.append(KNOWLEDGE_NOTICE)
        if "skills" in words:
            notices.append(SKILLS_NOTICE)
        preview["notice"] = " ".join(notices)
    return preview


def user_collection_name(user_id: str, collection_name: str) -> str:
    """Generate a user-scoped RAG collection name.

    Format: user_{user_id}_{collection_name}

    Args:
        user_id: User identifier.
        collection_name: Base collection name.

    Returns:
        Namespaced collection name.
    """
    return f"{_RAG_USER_PREFIX}{user_id}_{collection_name}"


def is_user_collection(user_id: str, collection_name: str) -> bool:
    """Check if a collection belongs to a user.

    The prefix includes the trailing separator (``user_{id}_``) to match the
    form produced by ``user_collection_name`` and used by
    ``get_user_collections``/``strip_user_prefix``. Without it, user_id "1"
    would match "10"/"11"/"1abc" collections, leaking across users in
    export and cascade-delete. (A user_id containing "_" can still collide;
    that deeper case is tracked as a hardening item.)
    """
    prefix = f"{_RAG_USER_PREFIX}{user_id}_"
    return collection_name.startswith(prefix)


def get_user_collections(user_id: str, all_collections: list[str]) -> list[str]:
    """Filter collections belonging to a specific user."""
    prefix = f"{_RAG_USER_PREFIX}{user_id}_"
    return [c for c in all_collections if c.startswith(prefix)]


def strip_user_prefix(user_id: str, collection_name: str) -> str:
    """Remove the user prefix from a collection name for display."""
    prefix = f"{_RAG_USER_PREFIX}{user_id}_"
    if collection_name.startswith(prefix):
        return collection_name[len(prefix):]
    return collection_name


# ---------------------------------------------------------------------------
# User data export (GDPR)
# ---------------------------------------------------------------------------


class UserDataExporter:
    """Exports all data for a specific user as a JSON-serializable dict.

    Collects data from all user-scoped storage modules:
    - Conversations (with messages)
    - Memories
    - RAG collections and documents
    - Plugin configurations
    - User settings/preferences
    """

    def export(self, user_id: str) -> dict[str, Any]:
        """Export all data for a user.

        For a single-user install's one user, the export carries what the wipe removes of the install's stores --
        every conversation with its messages, every note with its updates and its attachments' manifest, every
        project with its files' and outputs' manifest -- so the copy offered before a wipe holds what it deletes.
        ``failed`` names each part that could not be read; its list in the export is then empty, never taken for an
        empty store.

        Args:
            user_id: The user whose data to export.

        Returns:
            Dict containing all user data, suitable for JSON serialization.
        """
        export_time = time.time()
        single = _single_user() and _the_one_user(user_id)
        failed: list[str] = []
        # The projects' index is drawn from their files, which are carried: it is not.
        carried = ["conversations (store not user-scoped)", "artifacts (stored in conversation metadata)",
                   *WIPE_WHEN_NAMED["notes"], *WIPE_WHEN_NAMED["projects"][:2],
                   WIPE_WHEN_NAMED["knowledge"][0], WIPE_WHEN_NAMED["skills"][0]] if single else []
        left = [label for label in [*WIPE_NOT_COVERED, *EXPORT_NOT_COVERED] if label not in carried]
        if not single:
            left = [label for label in left if label not in EXPORT_NOT_COVERED[1:]]
        data: dict[str, Any] = {
            "export_metadata": {
                "user_id": user_id,
                "exported_at": export_time,
                # 1.1: adds plugin_reviews and retained_by_design.
                # 1.2: adds pending_writes.
                # 1.3: adds notes, the one user's conversations, and failed.
                # 1.4: adds projects, the knowledge base and the skills (keys added, none changed).
                "format_version": "1.4",
                "not_covered": left,
                # Audit trails survive a wipe by design.
                "retained_by_design": list(WIPE_RETAINED_BY_DESIGN),
                "failed": failed,
            },
            "conversations": (self._export_every_conversation(failed) if single
                              else self._export_conversations(user_id)),
            "notes": self._export_notes(failed) if single else [],
            "projects": self._export_projects(failed) if single else [],
            "knowledge": self._export_knowledge(failed) if single else [],
            "skills": self._export_skills(failed) if single else [],
            "memories": self._export_memories(user_id),
            "rag_collections": self._export_rag(user_id),
            "plugin_configs": self._export_plugin_configs(user_id),
            "plugin_reviews": self._export_plugin_reviews(user_id),
            "settings": self._export_settings(user_id),
            "pending_writes": self._export_pending_writes(user_id),
        }
        logger.info(
            "Exported data for user %s: %d conversations, %d memories",
            user_id,
            len(data["conversations"]),
            len(data["memories"]),
        )
        return data

    def _export_pending_writes(self, user_id: str) -> list[dict[str, Any]]:
        """Export the user's pending writes, whatever their decision: their words are the user's data."""
        try:
            store = _get_pending_store()
            if store is None:
                return []
            return [record.to_dict() for record in store.list(status=None, user_id=user_id, limit=None)]
        except Exception as e:
            logger.warning("Pending writes export failed for %s: %s", user_id, e)
            return []

    def _export_conversations(self, user_id: str) -> list[dict[str, Any]]:
        """Export user conversations.

        The conversation store is single-user today (no
        user_id column); probing it with a user_id kwarg raised a
        swallowed TypeError that masqueraded as "no data". The kwarg is
        now checked explicitly and the unscoped case is an explicit,
        logged skip (forward-compatible: works the day the store grows
        a user_id parameter).
        """
        mgr = _get_conversation_manager()
        if mgr is None:
            return []
        try:
            if hasattr(mgr, "list_conversations"):
                import inspect
                params = inspect.signature(mgr.list_conversations).parameters
                if "user_id" not in params:
                    logger.debug(
                        "Conversation store is not user-scoped; "
                        "conversations excluded from export (see not_covered)"
                    )
                    return []
                convs = mgr.list_conversations(user_id=user_id)
                if isinstance(convs, list):
                    return [
                        c.to_dict() if hasattr(c, "to_dict") else c
                        for c in convs
                    ]
            return []
        except Exception as e:
            logger.warning("Failed to export conversations for %s: %s", user_id, e)
            return []

    @staticmethod
    def _export_every_conversation(failed: list[str]) -> list[dict[str, Any]]:
        """Single-user mode, the one user: every conversation, each with its messages, as the app reads them
        (decrypted). One that cannot be read is named in ``failed``, the others kept."""
        mgr = _get_conversation_manager()
        if mgr is None:
            return []
        ids: list[str] = []
        seen: set[str] = set()
        try:
            # Page by page, until a page comes short; an id seen twice (a conversation that moved up meanwhile) once.
            offset, page = 0, 200
            while True:
                listed = mgr.list_conversations(limit=page, offset=offset) or []
                for item in listed:
                    conv_id = item.get("id") if isinstance(item, dict) else getattr(item, "id", None)
                    if conv_id and conv_id not in seen:
                        seen.add(conv_id)
                        ids.append(conv_id)
                if len(listed) < page:
                    break
                offset += page
        except Exception as e:  # noqa: BLE001 - said
            logger.warning("The conversations could not be listed for the export: %s", e)
            failed.append(f"conversations (not exported: {type(e).__name__})")
            return []
        # The store answers an empty page when it cannot read one, and pages move under a conversation updated
        # meanwhile: what it counts and the listing did not reach is named.
        try:
            total = (mgr.get_stats() or {}).get("total_conversations")
        except Exception as e:  # noqa: BLE001 - said
            total = type(e).__name__
        if not isinstance(total, int):
            # The store answers an empty count when it cannot read itself: never taken for none.
            failed.append(f"conversations (not counted{f': {total}' if total else ''}; the listing may be short)")
            total = len(ids)
        if total > len(ids):
            failed.append(f"conversations ({total - len(ids)} of {total} not listed, not exported)")
        out = []
        for conv_id in ids:
            try:
                conv = mgr.get_conversation(conv_id)
                if conv is None:
                    # Gone since the listing, or unreadable: the store answers both with nothing.
                    failed.append(f"conversation {conv_id} (not exported: not read)")
                    continue
                out.append(conv.to_dict() if hasattr(conv, "to_dict") else conv)
            except Exception as e:  # noqa: BLE001 - said
                logger.warning("The conversation %s could not be read for the export: %s", conv_id, e)
                failed.append(f"conversation {conv_id} (not exported: {type(e).__name__})")
        return out

    @staticmethod
    def _export_notes(failed: list[str]) -> list[dict[str, Any]]:
        """Single-user mode, the one user: every live note -- its title, its body as text (and as the stored bytes,
        base64), its tags, pin and times, its updates (base64, in order) and its attachments' manifest with their
        derived text; the attachments' bytes stay in the app (named). One that cannot be read is named in
        ``failed``."""
        try:
            store = _get_notes_store()
            if store is None:
                return []
            ids = store.live_ids()
        except Exception as e:  # noqa: BLE001 - said
            logger.warning("The notes could not be read for the export: %s", e)
            failed.append(f"notes and their updates (not exported: {type(e).__name__})")
            return []
        updates = None
        try:
            from opti_oignon.notes.note_updates_store import get_note_updates_store
            updates = get_note_updates_store()
        except ModuleNotFoundError as e:
            if not _absent(e, "opti_oignon.notes.note_updates_store"):
                failed.append(f"notes and their updates (updates not exported: {type(e).__name__})")
        except Exception as e:  # noqa: BLE001 - said
            failed.append(f"notes and their updates (updates not exported: {type(e).__name__})")
        import base64

        out = []
        for note_id in ids:
            try:
                note = store.get_note(note_id)
                if note is None or note.deleted:
                    continue
                body = bytes(note.body_crdt or b"")
                entry = {
                    "id": note.id,
                    "title": note.title,
                    "body_text": body.decode("utf-8", errors="replace"),
                    "body_b64": base64.b64encode(body).decode("ascii"),
                    "tags": note.tags,
                    "pinned": bool(note.pinned),
                    "created_at": note.created_at,
                    "updated_at": note.updated_at,
                    "attachments": [
                        {"id": a.id, "kind": a.kind, "mime": a.mime, "bytes": int(a.byte_size),
                         "content_hash": a.content_hash, "created_at": a.created_at,
                         "transcript_text": a.transcript_text, "caption_text": a.caption_text,
                         "ocr_text": a.ocr_text}
                        for a in store.list_attachments(note_id)
                    ],
                }
                if updates is not None:
                    entry["updates"] = [
                        {"seq": u.seq, "update_b64": base64.b64encode(bytes(u.update_blob)).decode("ascii"),
                         "author_device": u.author_device, "created_at": u.created_at}
                        for u in updates.list_updates(note_id)
                    ]
                out.append(entry)
            except Exception as e:  # noqa: BLE001 - said
                logger.warning("The note %s could not be read for the export: %s", note_id, e)
                failed.append(f"note {note_id} (not exported: {type(e).__name__})")
        return out

    @staticmethod
    def _export_skills(failed: list[str]) -> list[dict[str, Any]]:
        """Single-user mode, the one user: every skill and draft, its place, status and text, and for a skill the
        versions its history keeps. One that cannot be read is named in ``failed``, never taken for an empty one."""
        try:
            registry = _get_skill_registry()
            if registry is None:
                return []
            exported, missing = registry.export_all()
        except Exception as e:  # noqa: BLE001 - said
            logger.warning("The skills could not be read for the export: %s", type(e).__name__)
            failed.append(f"skills (not exported: {type(e).__name__})")
            return []
        failed.extend(missing)
        return exported

    @staticmethod
    def _export_knowledge(failed: list[str]) -> list[dict[str, Any]]:
        """Single-user mode, the one user: every collection of the knowledge base, its description, and each of its
        documents -- its source, type, times and metadata -- with its chunks' text in order: what the app keeps of
        the files it read. One that cannot be read is named in ``failed``, never taken for an empty one."""
        try:
            store = _get_rag_store()
            if store is None:
                return []
            exported, missing = store.export_all()
        except Exception as e:  # noqa: BLE001 - said
            logger.warning("The knowledge base could not be read for the export: %s", type(e).__name__)
            failed.append(f"knowledge base (not exported: {type(e).__name__})")
            return []
        failed.extend(missing)
        return exported

    @staticmethod
    def _export_projects(failed: list[str]) -> list[dict[str, Any]]:
        """Single-user mode, the one user: every project -- its name, description, instructions, settings and times,
        the conversations linked to it, its files' manifest with what was drawn from each (summary, key terms) and
        its outputs' manifest with their description, its long documents whole; the files' and outputs' bytes stay
        in the app, downloaded from the project (named). One that cannot be read is named in ``failed``."""
        try:
            store = _get_project_store()
            if store is None:
                return []
            ids = store.project_ids()
        except Exception as e:  # noqa: BLE001 - said
            logger.warning("The projects could not be read for the export: %s", e)
            failed.append(f"projects (not exported: {type(e).__name__})")
            return []
        out = []
        for project_id in ids:
            try:
                project = store.get_project(project_id)
                if project is None:
                    # Gone since the listing.
                    continue
                entry = project.to_dict()
                entry["conversations"] = [link["conversation_id"] for link in store.list_conversations(project_id)]
                entry["files"] = [
                    {"id": f.id, "filename": f.filename, "file_type": f.file_type, "bytes": int(f.file_size_bytes),
                     "indexed": bool(f.indexed), "chunk_count": int(f.chunk_count), "summary": f.summary,
                     "key_terms": f.key_terms, "uploaded_at": f.uploaded_at, "updated_at": f.updated_at}
                    for f in store.list_files(project_id)
                ]
                entry["outputs"] = [
                    {"id": o.id, "filename": o.filename, "output_type": o.output_type, "description": o.description,
                     "source_conversation_id": o.source_conversation_id, "created_at": o.created_at}
                    for o in store.list_outputs(project_id)
                ]
                entry["documents"] = [
                    {"id": d["id"], "title": d["title"], "created_at": d["created_at"], "updated_at": d["updated_at"],
                     "document": json.loads(d["body"])}
                    for d in (store.get_document(listed["id"]) for listed in store.list_documents(project_id)) if d
                ]
                out.append(entry)
            except Exception as e:  # noqa: BLE001 - said
                logger.warning("The project %s could not be read for the export: %s", project_id, e)
                failed.append(f"project {project_id} (not exported: {type(e).__name__})")
        return out

    def _export_memories(self, user_id: str) -> list[dict[str, Any]]:
        """Export user memories.

        The two-tier canonical store carries the
        user-scoped data and a `list(user_id=...)` API; the legacy
        facade (whose API never matched the probes below) is kept as a
        fallback only.
        """
        try:
            canonical = _get_canonical_memory_store()
        except Exception as e:
            logger.warning("Canonical memory store could not be opened for %s: %s", user_id, e)
            canonical = None
        if canonical is not None:
            try:
                records = canonical.list(user_id=user_id, active_only=False)
                return [
                    r.to_dict() if hasattr(r, "to_dict") else r
                    for r in records
                ]
            except Exception as e:
                logger.warning(
                    "Canonical memory export failed for %s: %s", user_id, e
                )

        mgr = _get_memory_manager()
        if mgr is None:
            return []
        try:
            if hasattr(mgr, "list_memories"):
                mems = mgr.list_memories(user_id=user_id)
                if isinstance(mems, list):
                    return [
                        m.to_dict() if hasattr(m, "to_dict") else m
                        for m in mems
                    ]
            if hasattr(mgr, "get_all"):
                mems = mgr.get_all(user_id=user_id)
                if isinstance(mems, list):
                    return mems
            return []
        except Exception as e:
            logger.warning("Failed to export memories for %s: %s", user_id, e)
            return []

    def _export_rag(self, user_id: str) -> list[dict[str, Any]]:
        """Export user RAG collections and document metadata."""
        try:
            store = _get_rag_store()
            if store is None:
                return []
            collections = []
            if hasattr(store, "list_collections"):
                all_colls = store.list_collections()
                for coll in all_colls:
                    name = coll.get("name", "") if isinstance(coll, dict) else str(coll)
                    if is_user_collection(user_id, name):
                        collections.append({
                            "name": strip_user_prefix(user_id, name),
                            "internal_name": name,
                        })
            return collections
        except Exception as e:
            logger.warning("Failed to export RAG for %s: %s", user_id, e)
            return []

    def _export_plugin_configs(self, user_id: str) -> list[dict[str, Any]]:
        """Export user plugin configurations."""
        try:
            store = _get_plugin_config_store()
            if store is None:
                return []
            if hasattr(store, "get_all_configs"):
                return store.get_all_configs(user_id=user_id)
            return []
        except Exception as e:
            logger.warning("Failed to export plugin configs for %s: %s", user_id, e)
            return []

    def _export_plugin_reviews(self, user_id: str) -> list[dict[str, Any]]:
        """Export the user's plugin reviews."""
        try:
            store = _get_plugin_review_store()
            if store is None:
                return []
            if hasattr(store, "get_reviews_for_user"):
                return [
                    r.to_dict() for r in store.get_reviews_for_user(user_id)
                ]
            return []
        except Exception as e:
            logger.warning(
                "Failed to export plugin reviews for %s: %s", user_id, e
            )
            return []

    def _export_settings(self, user_id: str) -> dict[str, Any]:
        """Export user settings/preferences."""
        try:
            store = _get_user_settings_store()
            if store is None:
                return {}
            settings = store.get_settings(user_id)
            return settings.to_dict() if hasattr(settings, "to_dict") else {}
        except Exception as e:
            logger.warning("Failed to export settings for %s: %s", user_id, e)
            return {}


# ---------------------------------------------------------------------------
# User data deletion (cascade)
# ---------------------------------------------------------------------------


class UserDataDeleter:
    """Cascade-deletes all data for a specific user.

    Removes data from all user-scoped storage modules and logs
    the deletion in the admin audit trail.
    """

    def delete_all(
        self,
        user_id: str,
        admin_id: str | None = None,
        *,
        remove: Any = (),
        confirm: str | None = None,
    ) -> dict[str, Any]:
        """Delete all data for a user.

        Args:
            user_id: The user whose data to delete.
            admin_id: Optional admin who initiated the deletion.
            remove: The content removed only on request, by its words (``WIPE_WHEN_NAMED``): in single-user mode,
                for the install's one user.
            confirm: The phrase ``wipe_preview`` gave for ``remove``, repeated: it binds what was counted, and a
                count that moved since refuses.

        Returns:
            Dict summarizing what was deleted.

        Raises:
            WipeRefused: before anything is removed, when ``remove`` names a word the wipe does not know (422), is
                not for a single-user install's one user (409), comes without the phrase (422) or with one the
                counts no longer give (409), or names content that cannot be read (503).
        """
        words = _named(remove)
        single = _for_the_one_user(user_id, words)
        if words:
            if not confirm:
                raise WipeRefused(422, f"{', '.join(words)} named without the preview's phrase: nothing removed")
            if str(confirm).strip() != _phrase(_counted(words)):
                raise WipeRefused(409, "the phrase is not the one the counts give now -- what the preview counted "
                                       "has changed: preview again; nothing removed")
        # The stores removed for the user that could not be, each named in the answer with why; each step guarded,
        # so a store that cannot be opened stops none of the others.
        failed: list[str] = []
        journal = self._delete_run_journal()
        conversations, left = _guarded(failed, "conversations",
                                       lambda: self._delete_conversations(user_id, single=single), (0, []))
        results: dict[str, Any] = {
            "user_id": user_id,
            "deleted_at": time.time(),
            "conversations": conversations,
            "memories": _guarded(failed, "facts", lambda: self._delete_memories(user_id, failed=failed), 0),
            "rag_collections": _guarded(failed, "knowledge base collections named for the user",
                                        lambda: self._delete_rag(user_id, failed=failed), 0),
            "plugin_configs": _guarded(failed, "plugin settings",
                                       lambda: self._delete_plugin_configs(user_id, failed=failed), 0),
            "plugin_reviews": _guarded(failed, "plugin reviews",
                                       lambda: self._delete_plugin_reviews(user_id, failed=failed), 0),
            "settings": _guarded(failed, "settings", lambda: self._delete_settings(user_id, failed=failed), False),
            "encryption_keys": _guarded(failed, "encryption key salts",
                                        lambda: self._delete_encryption_keys(user_id, failed=failed), False),
            "pending_writes": _guarded(failed, "pending writes",
                                       lambda: self._delete_pending_writes(user_id, failed=failed), 0),
            "run_journal": journal,
            # The content removed on request, by its word: how many of each.
            "content_removed": {},
            # Stores the per-user wipe cannot cover today.
            "not_covered": list(WIPE_NOT_COVERED),
            # Audit trails survive the wipe by design.
            "retained_by_design": list(WIPE_RETAINED_BY_DESIGN),
        }
        # A journal the wipe could not remove is said where the answer is
        # read: the route's response keeps not_covered, not this key.
        if not journal.get("wiped"):
            results["not_covered"].append(f"run journal (not wiped: {journal.get('reason')})")
        if single:
            # Single-user mode: the install-wide stores are the one user's, and those the wipe removed leave the
            # list; each that could not be is named with why.
            failed_here = [*left, *self._empty_requests(), *self._empty_copies(), *self._forget_sandbox_words()]
            old = _empty_old_store()
            if old is not None:
                failed_here.append(old)
            results["not_covered"] = [label for label in results["not_covered"]
                                      if label not in WIPE_SINGLE_USER] + failed_here
            if "notes" in words:
                notes, left_notes = _guarded(failed, "notes and their updates", self._remove_notes, (0, None))
                if left_notes is not None:
                    results["content_removed"]["notes"] = notes
                    results["not_covered"] = [label for label in results["not_covered"]
                                              if label not in WIPE_WHEN_NAMED["notes"]] + left_notes
            if "projects" in words:
                projects, left_projects = _guarded(failed, "projects", self._remove_projects, (0, None))
                if left_projects is not None:
                    results["content_removed"]["projects"] = projects
                    results["not_covered"] = [label for label in results["not_covered"]
                                              if label not in WIPE_WHEN_NAMED["projects"]] + left_projects
            if "knowledge" in words:
                documents, left_knowledge = _guarded(failed, "knowledge base", self._remove_knowledge, (0, None))
                if left_knowledge is not None:
                    results["content_removed"]["knowledge"] = documents
                    results["not_covered"] = [label for label in results["not_covered"]
                                              if label not in WIPE_WHEN_NAMED["knowledge"]] + left_knowledge
            if "skills" in words:
                skills, left_skills = _guarded(failed, "skills", self._remove_skills, (0, None))
                if left_skills is not None:
                    results["content_removed"]["skills"] = skills
                    results["not_covered"] = [label for label in results["not_covered"]
                                              if label not in WIPE_WHEN_NAMED["skills"]] + left_skills
        results["not_covered"] += failed

        # Log to admin audit
        audit_fn = _get_admin_audit()
        if audit_fn and admin_id:
            audit_fn(
                admin_id=admin_id,
                action="delete_user_data",
                target_type="user",
                target_id=user_id,
                details=json.dumps(results),
            )

        logger.info("Deleted all data for user %s", user_id)
        return results

    @staticmethod
    def _remove_notes() -> tuple[int, list[str]]:
        """Single-user mode, the notes named: every note forgotten through its deletion (``NotesStore.forget_note``:
        no words left here, its tombstone published, so the paired devices forget it too), then what every dead
        note still held (``sweep_dead_notes``), then the blobs no row names; how many notes, and what could not be
        removed, named. A note that lands while the wipe runs goes with the others; one still arriving after three
        passes is named. A note whose deletion fails is tried again at the next pass, and named when it fails at
        the last; a listing or a sweep that fails is named, and what went is still counted. A store that cannot be
        read at first raises: nothing was removed. A tree without notes holds none."""
        store = _get_notes_store()
        if store is None:
            return 0, []
        started = time.time()
        removed, left, failed = 0, [], {}

        def forget(note_id: str) -> tuple[bool, list[str]] | None:
            try:
                return store.forget_note(note_id, sweep=False)
            except Exception as e:  # noqa: BLE001 - named, and the other notes go on
                logger.warning("The wipe could not delete note %s: %s", note_id, type(e).__name__)
                failed[note_id] = f"notes and their updates (note {note_id} not deleted: {type(e).__name__})"
                return None

        ids = store.live_ids()
        for _ in range(3):
            if not ids:
                break
            for note_id in ids:
                outcome = forget(note_id)
                if outcome is None:
                    continue
                failed.pop(note_id, None)
                removed += int(outcome[0])
                left += outcome[1]
            try:
                ids = store.live_ids()
            except Exception as e:  # noqa: BLE001 - named, and what went is still counted
                logger.warning("The wipe could not list the notes again: %s", type(e).__name__)
                left.append(f"notes and their updates (not listed again: {type(e).__name__}; any note left is not "
                            "counted)")
                ids = None
                break
        if ids:
            arrived = [note_id for note_id in ids if note_id not in failed]
            if arrived:
                left.append(f"notes and their updates ({len(arrived)} arrived while the wipe ran, left)")
        # A note that failed and has gone since is not named; one the listing could not see again is.
        left += [failed[note_id] for note_id in (failed if ids is None else ids) if note_id in failed]
        # A note dead here that the journal holds alive (a peer's tombstone that lost) is the user's too, counted.
        try:
            hidden = store.disputed_ids()
        except Exception as e:  # noqa: BLE001 - named
            logger.warning("The wipe could not read the notes hidden here: %s", type(e).__name__)
            hidden = None
        if hidden is None:
            left.append("notes and their updates (those hidden here that a paired device still shows, not removed: "
                        "the sync journal could not be read)")
        for note_id in hidden or []:
            outcome = forget(note_id)
            if outcome is None:
                left.append(failed[note_id])
                continue
            removed += 1
            left += outcome[1]
        for sweep, label, what in (
                (store.sweep_dead_notes, WIPE_WHEN_NAMED["notes"][0], "what dead notes still held"),
                (lambda: store.forget_orphan_blobs(before=started), WIPE_WHEN_NAMED["notes"][1],
                 "the attachments no note names")):
            try:
                left += sweep()
            except Exception as e:  # noqa: BLE001 - named, and what went is still counted
                logger.warning("The wipe could not sweep %s: %s", what, type(e).__name__)
                left.append(f"{label} ({what}, not swept: {type(e).__name__})")
        return removed, list(dict.fromkeys(left))

    @staticmethod
    def _remove_knowledge() -> tuple[int, list[str]]:
        """Single-user mode, the knowledge base named: every collection forgotten through its removal
        (``RAGVectorStore.forget_collection``: its chunks first, the audit's entries and the ingest records of its
        documents, its rows, overwritten), in up to three passes, then the whole injection audit and every ingest
        job, then what earlier removals left (``sweep_orphans``), then the logs emptied once (``empty_logs``); how
        many documents, and what could not be removed, named. A collection whose removal fails is tried again at
        the next pass, and named when it fails at the last; a listing or a sweep that fails is named, and what went
        is still counted. A knowledge base that cannot be read at first raises: nothing was removed. An install
        whose knowledge base holds no document file has none to remove, and its audit and ingest jobs, when they
        are there, are cleared all the same."""
        store = _get_rag_store()
        labels = WIPE_WHEN_NAMED["knowledge"]
        removed, left, failed = 0, [], {}
        names = store.db.collection_names() if store is not None else []
        for _ in range(3):
            if not names:
                break
            for name in names:
                try:
                    count = len(store.db.get_doc_ids_for_collection(name))
                    store.forget_collection(name, sweep=False, empty=False)
                except Exception as e:  # noqa: BLE001 - named, and the other collections go on
                    logger.warning("The wipe could not remove a knowledge-base collection: %s", type(e).__name__)
                    what = ("its chunks removed, its rows not" if type(e).__name__ == "RowsLeft"
                            else "not removed")
                    failed[name] = f"{labels[0]} (a collection {what}: {type(e).__name__})"
                    continue
                failed.pop(name, None)
                removed += count
            try:
                names = store.db.collection_names()
            except Exception as e:  # noqa: BLE001 - named, and what went is still counted
                logger.warning("The wipe could not list the knowledge base again: %s", type(e).__name__)
                left.append(f"{labels[0]} (not listed again: {type(e).__name__}; any collection left is not counted)")
                names = None
                break
        if names:
            arrived = [name for name in names if name not in failed]
            if arrived:
                left.append(f"{labels[0]} ({len(arrived)} collection(s) made while the wipe ran, left)")
        # A collection that failed and has gone since is not named; one the listing could not see again is.
        left += [failed[name] for name in (failed if names is None else names) if name in failed]
        steps = [
            (labels[1], "cleared", lambda: _cleared_audit()),
            (labels[2], "removed", lambda: _removed_jobs(store.data_dir if store is not None else None)),
        ]
        if store is not None:
            steps += [(labels[0], "what earlier removals left, swept", store.sweep_orphans),
                      (labels[0], "the logs emptied", store.empty_logs)]
        for label, what, step in steps:
            try:
                left += step()
            except Exception as e:  # noqa: BLE001 - named, and what went is still counted
                logger.warning("The wipe's step of the knowledge base (%s) failed: %s", what, type(e).__name__)
                left.append(f"{label} (not {what}: {type(e).__name__})")
        return removed, list(dict.fromkeys(left))

    @staticmethod
    def _remove_skills() -> tuple[int, list[str]]:
        """Single-user mode, the skills named: every skill and draft forgotten through its deletion
        (``SkillRegistry.forget_skill``: its folder overwritten with its history, its versions in the sync journal
        erased, its decided proposals, its tombstone published, so the paired devices forget it too), in up to three
        passes, then what earlier deletions left and the tombstones the journal owes (``sweep_orphans``), then every
        skill a paired device offered (the deferred ledger's); how many skills, and what could not be removed, named.
        A skill made while the wipe runs goes with the others, one still arriving after the passes is named; one whose
        deletion refuses is tried again at the next pass, and named when it refuses at the last; a listing or a step
        that fails is named, and what went is still counted. A registry that cannot be read at first raises: nothing
        was removed. A tree without skills holds none; a registry whose folder is not there is not made."""
        registry = _get_skill_registry()
        labels = WIPE_WHEN_NAMED["skills"]
        removed, left, failed = 0, [], {}
        keys = registry.skill_keys() if registry is not None else []
        for _ in range(3):
            if not keys:
                break
            for key in keys:
                category, name, draft = key
                try:
                    gone = registry.forget_skill(name, category, draft=draft, sweep=False, left=left)
                except Exception as e:  # noqa: BLE001 - named, and the other skills go on
                    logger.warning("The wipe could not delete a skill: %s", type(e).__name__)
                    what = "draft" if draft else "skill"
                    failed[key] = f"{labels[0]} (the {what} '{category}/{name}' not deleted: {type(e).__name__})"
                    continue
                failed.pop(key, None)
                removed += int(gone)
            try:
                keys = registry.skill_keys()
            except Exception as e:  # noqa: BLE001 - named, and what went is still counted
                logger.warning("The wipe could not list the skills again: %s", type(e).__name__)
                left.append(f"{labels[0]} (not listed again: {type(e).__name__}; any skill left is not counted)")
                keys = None
                break
        if keys:
            arrived = [key for key in keys if key not in failed]
            if arrived:
                left.append(f"{labels[0]} ({len(arrived)} made while the wipe ran, left)")
        # A skill that refused and has gone since is not named; one the listing could not see again is.
        left += [failed[key] for key in (failed if keys is None else keys) if key in failed]
        steps = [(labels[1], "removed", lambda: _forgotten_offers())]
        if registry is not None:
            steps.insert(0, (labels[0], "what earlier deletions left, swept", registry.sweep_orphans))
        for label, what, step in steps:
            try:
                left += step()
            except Exception as e:  # noqa: BLE001 - named, and what went is still counted
                logger.warning("The wipe's step of the skills (%s) failed: %s", what, type(e).__name__)
                left.append(f"{label} (not {what}: {type(e).__name__})")
        return removed, list(dict.fromkeys(left))

    @staticmethod
    def _remove_projects() -> tuple[int, list[str]]:
        """Single-user mode, the projects named: every project forgotten through its deletion
        (``ProjectStore.forget_project``: its index, its files and outputs overwritten, its rows), in up to three
        passes, then what earlier deletions left (``sweep_orphans``), then both logs emptied once (``empty_logs``);
        how many projects, and what could not be removed, named. A project made while the wipe runs goes with the
        others, one still arriving after the passes is named; a project whose deletion fails is tried again at the
        next pass, and named when it fails at the last; a listing or a sweep that fails is named, and what went is
        still counted. A store that cannot be read at first raises: nothing was removed. A tree without projects
        holds none."""
        store = _get_project_store()
        if store is None:
            return 0, []
        removed, left, failed = 0, [], {}
        ids = store.project_ids()
        for _ in range(3):
            if not ids:
                break
            for project_id in ids:
                try:
                    gone, rest = store.forget_project(project_id, sweep=False, empty=False)
                except Exception as e:  # noqa: BLE001 - named, and the other projects go on
                    logger.warning("The wipe could not delete project %s: %s", project_id, type(e).__name__)
                    failed[project_id] = f"projects (project {project_id} not deleted: {type(e).__name__})"
                    continue
                failed.pop(project_id, None)
                removed += int(gone)
                left += rest
            try:
                ids = store.project_ids()
            except Exception as e:  # noqa: BLE001 - named, and what went is still counted
                logger.warning("The wipe could not list the projects again: %s", type(e).__name__)
                left.append(f"projects (not listed again: {type(e).__name__}; any project left is not counted)")
                ids = None
                break
        if ids:
            arrived = [project_id for project_id in ids if project_id not in failed]
            if arrived:
                left.append(f"projects ({len(arrived)} made while the wipe ran, left)")
        left += [failed[project_id] for project_id in (ids or failed) if project_id in failed]
        try:
            swept = store.sweep_orphans()
        except Exception as e:  # noqa: BLE001 - named, and what went is still counted
            logger.warning("The wipe could not sweep what earlier deletions left: %s", type(e).__name__)
            swept = [f"projects (what earlier deletions left, not swept: {type(e).__name__})"]
        # What a deletion could not remove and the final sweep then removed is no longer said: a part the sweep
        # reached without a failure holds nothing of the projects any more.
        for label in WIPE_WHEN_NAMED["projects"][1:]:
            if not any(line.startswith(label) for line in swept):
                left = [line for line in left if not (line.startswith(f"{label} (project ")
                                                      and ("not removed:" in line or "not all removed:" in line))]
        # The logs emptied once, at the end: what that emptying could not do is what is said of them.
        try:
            emptied = store.empty_logs()
        except Exception as e:  # noqa: BLE001 - named
            emptied = [f"projects (the logs not emptied: {type(e).__name__})"]
        return removed, list(dict.fromkeys(left + swept + emptied))

    def _delete_pending_writes(self, user_id: str, *, failed: list[str] | None = None) -> int:
        """Delete the user's pending writes, so a proposal left waiting cannot bring wiped words back; a failure is
        added to ``failed``."""
        try:
            store = _get_pending_store()
            if store is None:
                return 0
            return store.delete_user(user_id)
        except Exception as e:
            logger.warning("Pending writes delete failed for %s: %s", user_id, e)
            _failed(failed, "pending writes", e)
            return 0

    def _delete_run_journal(self) -> dict[str, Any]:
        """Wipe the run journal whole: it is single-user, so every user's wipe removes it."""
        journal = _get_run_journal()
        if journal is None:
            return {"wiped": False, "reason": "unavailable"}
        try:
            return journal.wipe()
        except Exception as e:
            logger.warning("Run journal wipe failed: %s", e)
            return {"wiped": False, "reason": type(e).__name__}

    def _delete_conversations(self, user_id: str, *, single: bool = False) -> tuple[int, list[str]]:
        """Delete user conversations: how many, and what stayed, said.

        The conversation store is single-user today. In single-user mode its
        conversations are the one user's: every one is deleted through its
        deletion, which forgets what every store drew from it; a refusal stops
        and says how many are left. Otherwise the unscoped case is an
        explicit, logged skip instead of a swallowed TypeError
        (forward-compatible with a future user_id parameter).
        """
        mgr = _get_conversation_manager()
        if mgr is None:
            return 0, (["conversations (the conversation store is not available)"] if single else [])
        if single:
            try:
                from opti_oignon.conversation_wipe import purge_every_conversation

                purged, left, refused = purge_every_conversation(mgr)
            except Exception as e:  # noqa: BLE001 - what stays is said
                logger.warning("Failed to delete conversations for %s: %s", user_id, e)
                return 0, [f"conversations (not deleted: {type(e).__name__})"]
            return len(purged), ([f"conversations ({left} left: a deletion was refused, {refused})"]
                                 if refused is not None else [])
        return self._delete_scoped_conversations(user_id), []

    def _delete_scoped_conversations(self, user_id: str) -> int:
        """Delete the conversations of a user-scoped store; 0 when the store is not user-scoped."""
        mgr = _get_conversation_manager()
        if mgr is None:
            return 0
        try:
            if hasattr(mgr, "delete_user_conversations"):
                return mgr.delete_user_conversations(user_id=user_id)
            # Fallback: list and delete one by one
            if hasattr(mgr, "list_conversations") and hasattr(mgr, "delete_conversation"):
                import inspect
                params = inspect.signature(mgr.list_conversations).parameters
                if "user_id" not in params:
                    logger.debug(
                        "Conversation store is not user-scoped; "
                        "conversations excluded from wipe (see not_covered)"
                    )
                    return 0
                convs = mgr.list_conversations(user_id=user_id)
                count = 0
                for c in (convs or []):
                    cid = c.get("id") if isinstance(c, dict) else getattr(c, "id", None)
                    if cid and mgr.delete_conversation(cid):
                        count += 1
                return count
            return 0
        except Exception as e:
            logger.warning("Failed to delete conversations for %s: %s", user_id, e)
            return 0

    def _delete_memories(self, user_id: str, *, failed: list[str] | None = None) -> int:
        """Delete user memories.

        Clears the two-tier stores (canonical SQLite +
        vector layer), both user-scoped, the facts' log emptied after. The
        legacy facade probes (whose API never matched) remain as a fallback
        only. A failure is added to ``failed``.
        """
        try:
            canonical = _get_canonical_memory_store()
        except Exception as e:
            # A store there that cannot be opened is named, its vectors cleared all the same; the legacy facade is
            # for a tree without one.
            logger.warning("Canonical memory store could not be opened for %s: %s", user_id, e)
            _failed(failed, "facts", e)
            self._clear_vectors(user_id, failed)
            return 0
        if canonical is not None:
            # Three steps, each named when it fails: the facts, their log, their vectors.
            count = 0
            try:
                count = canonical.clear(user_id=user_id)
            except Exception as e:
                logger.warning("Canonical memory clear failed for %s: %s", user_id, e)
                _failed(failed, "facts", e)
            else:
                empty_log = getattr(canonical, "empty_log", None)
                if callable(empty_log):
                    try:
                        empty_log("the user's facts wiped")
                    except Exception as e:
                        logger.warning("The facts' log could not be emptied for %s: %s", user_id, e)
                        _failed(failed, "facts' log", e, "emptied")
            self._clear_vectors(user_id, failed)
            return count

        mgr = _get_memory_manager()
        if mgr is None:
            return 0
        try:
            if hasattr(mgr, "delete_user_memories"):
                return mgr.delete_user_memories(user_id=user_id)
            if hasattr(mgr, "clear"):
                mgr.clear(user_id=user_id)
                return 1  # Can't know exact count
            return 0
        except Exception as e:
            logger.warning("Failed to delete memories for %s: %s", user_id, e)
            _failed(failed, "facts", e)
            return 0

    @staticmethod
    def _clear_vectors(user_id: str, failed: list[str] | None) -> None:
        """The facts' vectors cleared for the user; a failure is added to ``failed``."""
        try:
            vec = _get_vector_memory_store()
            if vec is not None:
                vec.clear(user_id=user_id)
        except Exception as e:
            logger.warning("Vector memory clear failed for %s: %s", user_id, e)
            _failed(failed, "facts' vectors", e)

    def _delete_rag(self, user_id: str, *, failed: list[str] | None = None) -> int:
        """Delete user RAG collections -- those named for the user, which nothing creates; the knowledge base itself is
        named in ``not_covered`` -- from a store there is, never built to be asked; a failure is added to ``failed``."""
        try:
            store = _get_rag_store()
        except Exception as e:
            logger.warning("Failed to open the knowledge base for %s: %s", user_id, e)
            _failed(failed, "knowledge base collections named for the user", e)
            return 0
        if store is None:
            return 0
        try:
            count = 0
            if hasattr(store, "list_collections") and hasattr(store, "delete_collection"):
                all_colls = store.list_collections()
                for coll in all_colls:
                    name = coll.get("name", "") if isinstance(coll, dict) else str(coll)
                    if is_user_collection(user_id, name):
                        store.delete_collection(name)
                        count += 1
            return count
        except Exception as e:
            logger.warning("Failed to delete RAG for %s: %s", user_id, e)
            _failed(failed, "knowledge base collections named for the user", e)
            return 0

    @staticmethod
    def _empty_requests() -> list[str]:
        """Single-user mode: the stores of the user's requests emptied whole, overwritten -- the response cache, the
        semantic cache, the offline queue; each that could not be, named. A store whose file is not there holds none,
        and is not created."""
        failed = []
        for label, held in (("response cache", _get_response_cache), ("semantic cache", _get_semantic_cache),
                            ("offline queue", _get_offline_queue)):
            try:
                cache = held()
                if cache is not None:
                    # Each raises when its file is there and cannot be emptied: never taken for an empty one.
                    cache.empty()
            except Exception as e:  # noqa: BLE001 - what stays is said
                logger.warning("The %s could not be emptied: %s", label, e)
                failed.append(f"{label} (not emptied: {type(e).__name__})")
        return failed

    @staticmethod
    def _empty_copies() -> list[str]:
        """Single-user mode: the stores that only keep copies of the user's words emptied whole, overwritten -- the
        coding agent's decision preferences, the humanizer's feedback, the learned router's queries and its
        model, the command line's history, the feedback store, the knowledge base's search log, the code
        execution outputs, the Mycelium's stores, the turn index; each that could not be, named. A store whose
        file is not there holds none, and is not created; one whose module does not load is not asked."""
        failed = []
        for label, held in (("decision preferences", _get_decision_preferences),
                            ("humanizer feedback", _get_humanizer_feedback),
                            ("learned routing store", _get_learned_router),
                            ("command line history", _get_command_line_history),
                            ("feedback store", _get_feedback),
                            ("knowledge base search log", _get_knowledge_base_searches),
                            ("code execution outputs", _get_code_outputs),
                            ("the Mycelium's indexes", _get_mycelium_stores),
                            ("the turn index", _get_turn_index)):
            try:
                empty = held()
                if empty is not None:
                    # Each raises when its file is there and cannot be emptied: never taken for an empty one.
                    empty()
            except Exception as e:  # noqa: BLE001 - what stays is said
                logger.warning("The %s could not be emptied: %s", label, e)
                failed.append(f"{label} (not emptied: {type(e).__name__})")
        return failed

    @staticmethod
    def _forget_sandbox_words() -> list[str]:
        """Single-user mode: the words of every row of the sandbox audit forgotten, the record of what ran kept, by
        a process that loaded the sandbox manager (its log, or the one its settings name with the sandbox off). A
        process that did not is never made to load it: its construction reaps every workspace it does not track."""
        held = sys.modules.get("opti_oignon.sandbox_manager")
        if held is None:
            return ["sandbox audit's words (this process did not load the sandbox)"]
        try:
            held.forget_every_word()
        except Exception as e:  # noqa: BLE001 - what stays is said
            logger.warning("The sandbox audit's words could not be forgotten: %s", e)
            return [f"sandbox audit's words (not forgotten: {type(e).__name__})"]
        return []

    def _delete_plugin_configs(self, user_id: str, *, failed: list[str] | None = None) -> int:
        """Delete user plugin configurations; a failure is added to ``failed``."""
        try:
            store = _get_plugin_config_store()
            if store is None:
                return 0
            if hasattr(store, "delete_all_configs"):
                return store.delete_all_configs(user_id=user_id)
            return 0
        except Exception as e:
            logger.warning("Failed to delete plugin configs for %s: %s", user_id, e)
            _failed(failed, "plugin settings", e)
            return 0

    def _delete_plugin_reviews(self, user_id: str, *, failed: list[str] | None = None) -> int:
        """Delete the user's plugin reviews; a failure is added to ``failed``.

        Legacy rows with a NULL user_id are unattributable and stay
        untouched by construction (the store's equality predicate).
        """
        try:
            store = _get_plugin_review_store()
            if store is None:
                return 0
            if hasattr(store, "delete_reviews_for_user"):
                return store.delete_reviews_for_user(user_id)
            return 0
        except Exception as e:
            logger.warning(
                "Failed to delete plugin reviews for %s: %s", user_id, e
            )
            _failed(failed, "plugin reviews", e)
            return 0

    def _delete_settings(self, user_id: str, *, failed: list[str] | None = None) -> bool:
        """Delete user settings; a failure is added to ``failed``."""
        try:
            store = _get_user_settings_store()
            if store is None:
                return False
            return store.delete_settings(user_id)
        except Exception as e:
            logger.warning("Failed to delete settings for %s: %s", user_id, e)
            _failed(failed, "settings", e)
            return False

    def _delete_encryption_keys(self, user_id: str, *, failed: list[str] | None = None) -> bool:
        """Delete user encryption keys and salts; a failure is added to ``failed``."""
        try:
            mgr = _get_user_key_manager()
            if mgr is None:
                return False
            return mgr.delete_user_keys(user_id)
        except Exception as e:
            logger.warning("Failed to delete encryption keys for %s: %s", user_id, e)
            _failed(failed, "encryption key salts", e)
            return False


def _empty_old_store() -> str | None:
    """Single-user mode: the old memory store emptied whole, overwritten, its log emptied -- its memories were moved
    into the facts, and what an older version left there is the one user's. None when it is empty, else why not. A
    tree without it holds none."""
    try:
        from opti_oignon.memory.legacy import memory_manager
    except ImportError:
        return None
    path = getattr(memory_manager, "db_path", None)
    if memory_manager is None or path is None or not Path(path).exists():
        return None
    try:
        if memory_manager.held():
            memory_manager.clear_all()
            left = len(memory_manager.held())
            if left:
                return f"old memory store ({left} row(s) not deleted)"
        memory_manager.empty_log()
    except Exception as e:  # noqa: BLE001 - what stays is said
        logger.warning("The old memory store could not be emptied: %s", e)
        return f"old memory store (not emptied: {type(e).__name__})"
    return None


# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------

_exporter: UserDataExporter | None = None
_deleter: UserDataDeleter | None = None


def get_user_data_exporter() -> UserDataExporter:
    """Get or create the singleton UserDataExporter."""
    global _exporter
    if _exporter is None:
        _exporter = UserDataExporter()
    return _exporter


def get_user_data_deleter() -> UserDataDeleter:
    """Get or create the singleton UserDataDeleter."""
    global _deleter
    if _deleter is None:
        _deleter = UserDataDeleter()
    return _deleter


USER_DATA_MANAGER_AVAILABLE = True
