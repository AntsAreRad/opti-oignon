#!/usr/bin/env python3
"""
API routes for persistent memory management.

Endpoints to list, add and delete memory facts, and to extract
facts from a conversation automatically.
"""

import hashlib
import logging

from fastapi import APIRouter, Depends, HTTPException

from .deps import MEMORY_AVAILABLE, memory_manager
from .schemas import (
    MemoryAddRequest,
    MemoryAdoptRequest,
    MemoryAdoptResponse,
    MemoryEditRequest,
    MemoryExtractResponse,
    MemoryFactSchema,
    MemoryRecordSchema,
    MemoryTrashedSchema,
    MemoryTrashResponse,
    MemoryUnendorsedSchema,
    OnionCodeResponse,
    OnionPinRequest,
    OnionPinResponse,
    OnionProposalDecisionResponse,
    OnionProposalsResponse,
    OnionRecallResponse,
    OnionResolveResponse,
    OnionStateResponse,
    OnionStatusResponse,
    OnionSupersedeRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/memory", tags=["memory"])

# ---------------------------------------------------------------------------
# M3: the legacy /api/memory surface (list/add/delete/clear/extract) is now
# backed by the coordinated MemoryStore -- a single source of truth -- mapped
# onto the existing MemoryFactSchema so the frontend (memory.ts, MemoryPanel)
# is unchanged. The old store (memory_manager) is only moved into it, then
# emptied. Single-user mode resolves user_id=None to the local user.
# ---------------------------------------------------------------------------
try:
    from ..conversation import conversation_manager as _conv_manager
    from ..memory.dedup import get_memory_store as _get_store
    from ..memory.extraction import extract_and_store as _extract_and_store
    from ..memory.migration import migrate_legacy_to_store as _migrate_legacy

    _STORE_OK = True
except Exception:  # pragma: no cover - store optional
    _STORE_OK = False
    _get_store = _extract_and_store = _migrate_legacy = _conv_manager = None

# The trash of the facts: a deleted fact waits there, then is erased for good.
try:
    from ..memory import trash as _trash
except Exception:  # pragma: no cover - store optional
    _trash = None

try:
    from ..memory.canonical_store import CATEGORIES as _CANON_CATEGORIES

    _MEM_CATEGORIES = frozenset(_CANON_CATEGORIES)
except Exception:  # pragma: no cover
    _MEM_CATEGORIES = frozenset(
        {"identity", "preference", "fact", "contact", "project", "goal"}
    )


def _require_store():
    if not _STORE_OK or _get_store is None:
        raise HTTPException(status_code=503, detail="Memory store not available")
    return _get_store()


def _map_cat(category: str | None) -> str:
    cat = (category or "").strip().lower()
    return cat if cat in _MEM_CATEGORIES else "fact"


def _store_to_fact_schema(record) -> MemoryFactSchema:
    """Map a MemoryStore record onto the legacy MemoryFactSchema (frontend contract)."""
    return MemoryFactSchema(
        id=record.id,
        fact=record.text,
        category=record.category,
        source_conversation_id="",
        created_at=record.created_at or "",
        updated_at=record.updated_at or "",
        confidence=1.0,
        active=record.active,
    )


def _check_available():
    """Check that the memory module is available."""
    if not MEMORY_AVAILABLE or memory_manager is None:
        raise HTTPException(
            status_code=503,
            detail="Memory module not available",
        )


@router.get("", response_model=list[MemoryFactSchema])
def list_facts(
    active_only: bool = True,
    category: str = "",
) -> list:
    """List facts from the unified memory store."""
    store = _require_store()
    records = store.list(
        category=category or None, active_only=active_only, user_id=None
    )
    return [_store_to_fact_schema(r) for r in records]


@router.post("", response_model=MemoryFactSchema)
def add_fact(request: MemoryAddRequest) -> dict:
    """Add a fact to the unified memory store (deduplicated)."""
    if not request.fact.strip():
        raise HTTPException(status_code=422, detail="Fact cannot be empty")

    store = _require_store()
    record, _decision = store.add(
        request.fact, _map_cat(request.category), source="manual", user_id=None
    )
    if record is None:
        raise HTTPException(status_code=500, detail="Failed to add fact")
    # Written by hand: the user's own words, adopted by the digest of the text.
    _endorse_written(store, record, request.fact)
    return _store_to_fact_schema(record)


def _require_trash():
    if _trash is None:
        raise HTTPException(status_code=503, detail="Memory trash not available")
    return _trash


# The trash's routes come before ``/{fact_id}``: a path is matched in the
# order the routes are declared, and "trash" is no fact's id.
@router.get("/trash", response_model=MemoryTrashResponse)
def list_trash() -> MemoryTrashResponse:
    """The facts in the trash, each with when it is erased for good, and the trash's days."""
    store = _require_store()
    days, held = _require_trash().listing(store=store, user_id=None)
    return MemoryTrashResponse(
        days=days,
        facts=[MemoryTrashedSchema(**_store_to_fact_schema(record).model_dump(), erase_at=at or "")
               for record, at in held],
    )


@router.delete("/trash")
def empty_trash() -> dict:
    """Erase every fact in the trash at once: overwritten, and the paired devices told."""
    store = _require_store()
    return {"erased": _require_trash().empty(store=store, user_id=None)}


@router.delete("/trash/{fact_id}")
def erase_fact(fact_id: str) -> dict:
    """Erase one fact in the trash at once; a fact in service is never erased here."""
    store = _require_store()
    if not _require_trash().erase(fact_id, store=store, user_id=None):
        raise HTTPException(status_code=404, detail="Fact not in the trash")
    return {"erased": True, "id": fact_id}


@router.delete("/{fact_id}")
def delete_fact(fact_id: str) -> dict:
    """Move a fact to the trash: out of the window, restorable, erased for good after the trash's days."""
    store = _require_store()
    deleted = store.soft_delete(fact_id, user_id=None)
    if not deleted:
        raise HTTPException(status_code=404, detail="Fact not found")
    return {"deleted": True, "id": fact_id}


@router.delete("")
def clear_all_facts() -> dict:
    """Move every fact in service to the trash (restorable, erased for good after the trash's days)."""
    store = _require_store()
    records = store.list(active_only=True, user_id=None)
    count = 0
    for r in records:
        try:
            if store.soft_delete(r.id, user_id=None):
                count += 1
        except Exception as e:
            logger.warning(f"clear: soft-delete failed for {r.id}: {e}")
    return {"cleared": True, "count": count}


@router.post("/extract/{conv_id}", response_model=MemoryExtractResponse)
def extract_facts(conv_id: str) -> dict:
    """Extract facts from a conversation into the unified store.

    Necessite un modele Ollama disponible pour l'extraction LLM.

    The facts drawn from the words the user typed are written. The facts
    drawn from anything else -- an attached document, the assistant's
    replies, a turn of unknown origin -- are proposed for the user's review
    and written only once accepted.
    """
    _require_store()
    if _extract_and_store is None or _conv_manager is None:
        raise HTTPException(status_code=503, detail="Extraction not available")

    try:
        # Imported here: the module-scope imports above stay the ones every
        # other memory route needs.
        from .. import pending_writes
        from ..memory.auto_capture import typed_turns, typed_window
        from ..memory.extraction import get_extractor

        mirror = _conv_manager.get_mirror_messages(conv_id)
        typed = typed_turns(mirror)
        # The user's typed words alone: one turn of them is enough to ask the model.
        results = (
            _extract_and_store(typed, source=f"extract:{conv_id}", min_messages=1, endorsed=True,
                               said=typed_window(mirror)) if typed else []
        )
        added = sum(
            # A merge reinforced a fact, a replacement rewrote one the model drew: neither is a fact added.
            1 for _r, d in results if getattr(d, "action", "add") not in ("merge", "replace")
        )
        rest = pending_writes.rest_turns(mirror)
        try:
            proposed = pending_writes.propose_facts(
                get_extractor().extract_with_fallback(rest, min_messages=1) if rest else [],
                conversation_id=conv_id,
                known=[getattr(r, "text", "") for r, _d in results],
            )
        except Exception as e:
            # The typed facts are written; the rest is never written instead.
            logger.warning(f"Extraction proposals not recorded for {conv_id}: {e}")
            proposed = 0
        return MemoryExtractResponse(conversation_id=conv_id, facts_added=added, facts_proposed=proposed)
    except Exception as e:
        logger.error(f"Extraction error for {conv_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Extraction failed: {str(e)}",
        )


# ---------------------------------------------------------------------------
# The onion's user surface: the Core and the receipts of one conversation.
# The librarian is imported inside each handler, so the route module stays
# importable where the onion is not, and the onion stays out of the module
# scope of everything but the executor's guarded import.
# ---------------------------------------------------------------------------

def _onion():
    """The librarian when the onion is switched on; 503 by name otherwise."""
    try:
        from ..memory import librarian
    except Exception as exc:  # noqa: BLE001 - absence is an answer
        raise HTTPException(status_code=503, detail=f"Onion memory not available: {exc}")
    if not librarian.onion_enabled():
        raise HTTPException(status_code=503, detail="Onion memory is switched off (onion.yaml: enabled)")
    return librarian


def _refused(exc):
    """A refusal of the librarian or its stores, returned by name."""
    if isinstance(exc, PermissionError):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc).strip("'\""))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=500, detail=f"Onion memory refused: {exc}")


def _entry_schema(entry):
    return {"id": entry.id, "text": entry.text, "status": entry.status, "superseded_by": entry.superseded_by}


# Declared before the conversation's routes, so that "status" is never read
# as a conversation id.
@router.get("/onion/status", response_model=OnionStatusResponse)
def onion_status() -> dict:
    """What the onion's queue counted, by event and motive, kept across sessions, and whether the onion is on.

    Answered with the onion off as well; no word of a conversation, no id.
    """
    try:
        from ..memory import librarian
    except Exception as exc:  # noqa: BLE001 - absence is an answer
        raise HTTPException(status_code=503, detail=f"Onion memory not available: {exc}")
    try:
        totals = librarian.counter_totals()
        return OnionStatusResponse(enabled=librarian.onion_enabled(), counts=totals["counts"], since=totals["since"],
                                   persisted=totals["persisted"], refused=totals["refused"]).model_dump()
    except Exception as exc:  # noqa: BLE001 - a refusing store is an answer, by name
        raise _refused(exc)


@router.get("/onion/{conv_id}", response_model=OnionStateResponse)
def onion_state(conv_id: str) -> dict:
    """The conversation's Core entries and open receipts."""
    librarian = _onion()
    try:
        core = [_entry_schema(e) for e in librarian.core_entries(conv_id)]
        receipts = [{"key": r.key, "stub": r.stub, "turn_ids": list(r.turn_ids)} for r in librarian.open_receipts(conv_id)]
    except Exception as exc:  # noqa: BLE001 - a refusing store is an answer, by name
        raise _refused(exc)
    return OnionStateResponse(conversation_id=conv_id, core=core, receipts=receipts).model_dump()


@router.post("/onion/{conv_id}/pin", response_model=OnionPinResponse)
def onion_pin(conv_id: str, request: OnionPinRequest) -> dict:
    """Pin a statement to the conversation's Core, as the user."""
    librarian = _onion()
    try:
        entry_id = librarian.pin(conv_id, request.text, actor="user")
    except Exception as exc:  # noqa: BLE001 - every refusal travels by name
        raise _refused(exc)
    return OnionPinResponse(conversation_id=conv_id, id=entry_id).model_dump()


@router.post("/onion/{conv_id}/supersede", response_model=OnionPinResponse)
def onion_supersede(conv_id: str, request: OnionSupersedeRequest) -> dict:
    """Pin a statement as the successor of an existing Core entry, as the user."""
    librarian = _onion()
    try:
        entry_id = librarian.supersede(conv_id, request.old_id, request.text, actor="user")
    except Exception as exc:  # noqa: BLE001 - every refusal travels by name
        raise _refused(exc)
    return OnionPinResponse(conversation_id=conv_id, id=entry_id).model_dump()


@router.post("/onion/{conv_id}/recall/{key}", response_model=OnionRecallResponse)
def onion_recall(conv_id: str, key: str) -> dict:
    """The verbatim span behind a receipt; the receipt stays open until the user closes it."""
    librarian = _onion()
    try:
        span = librarian.recall(conv_id, key)
    except Exception as exc:  # noqa: BLE001 - every refusal travels by name
        raise _refused(exc)
    return OnionRecallResponse(conversation_id=conv_id, key=key, span=[dict(t) for t in span]).model_dump()


@router.post("/onion/{conv_id}/code/{digest}", response_model=OnionCodeResponse)
def onion_code(conv_id: str, digest: str) -> dict:
    """The code block behind a [code:KEY] marker, read from the archive; nothing changes."""
    librarian = _onion()
    try:
        block = librarian.recall_code(conv_id, f"code:{digest}")
    except Exception as exc:  # noqa: BLE001 - every refusal travels by name
        raise _refused(exc)
    return OnionCodeResponse(conversation_id=conv_id, **block).model_dump()


@router.post("/onion/{conv_id}/resolve/{key}", response_model=OnionResolveResponse)
def onion_resolve(conv_id: str, key: str) -> dict:
    """Close a receipt, as the user: it leaves the digest and stays in the ledger."""
    librarian = _onion()
    try:
        resolved = librarian.resolve_receipt(conv_id, key, actor="user")
    except Exception as exc:  # noqa: BLE001 - every refusal travels by name
        raise _refused(exc)
    return OnionResolveResponse(conversation_id=conv_id, key=key, resolved=bool(resolved)).model_dump()


@router.get("/onion/{conv_id}/proposals", response_model=OnionProposalsResponse)
def onion_proposals(conv_id: str) -> dict:
    """The decisions the user typed that the queue offers the Core, word for word, oldest first."""
    librarian = _onion()
    try:
        offered = librarian.proposals(conv_id)
    except Exception as exc:  # noqa: BLE001 - every refusal travels by name
        raise _refused(exc)
    return OnionProposalsResponse(conversation_id=conv_id, proposals=offered).model_dump()


@router.post("/onion/{conv_id}/proposals/{proposal_id}/accept", response_model=OnionProposalDecisionResponse)
def onion_accept_proposal(conv_id: str, proposal_id: str) -> dict:
    """Pin one proposal's exact words to the Core, as the user; one proposal per call."""
    librarian = _onion()
    try:
        entry_id = librarian.accept_proposal(conv_id, proposal_id, actor="user")
    except Exception as exc:  # noqa: BLE001 - every refusal travels by name
        raise _refused(exc)
    return OnionProposalDecisionResponse(conversation_id=conv_id, id=proposal_id, decision="accepted",
                                         entry_id=entry_id).model_dump()


@router.post("/onion/{conv_id}/proposals/{proposal_id}/decline", response_model=OnionProposalDecisionResponse)
def onion_decline_proposal(conv_id: str, proposal_id: str) -> dict:
    """Set one proposal aside, as the user: the Core does not change."""
    librarian = _onion()
    try:
        librarian.decline_proposal(conv_id, proposal_id, actor="user")
    except Exception as exc:  # noqa: BLE001 - every refusal travels by name
        raise _refused(exc)
    return OnionProposalDecisionResponse(conversation_id=conv_id, id=proposal_id, decision="declined").model_dump()


# After ``/extract/{conv_id}``: "extract" is no fact's id.
@router.post("/{fact_id}/restore", response_model=MemoryFactSchema)
def restore_fact(fact_id: str) -> MemoryFactSchema:
    """Take a fact out of the trash, back into service; 404 when it is not in the trash."""
    store = _require_store()
    if not store.restore(fact_id, user_id=None):
        raise HTTPException(status_code=404, detail="Fact not in the trash")
    record = store.get(fact_id, user_id=None)
    if record is None:  # pragma: no cover - erased meanwhile
        raise HTTPException(status_code=404, detail="Fact not found")
    return _store_to_fact_schema(record)


@router.post("/migrate")
def migrate_memory() -> dict:
    """Run the move of the old memory store again: one never migrated moves, one migrated before is emptied and
    nothing is added (a fact the user deleted since never comes back)."""
    if _migrate_legacy is None:
        raise HTTPException(status_code=503, detail="Migration not available")
    return _migrate_legacy(force=True)


@router.get("/health")
def memory_health() -> dict:
    """Memory store health.

    The canonical tier (keyword/recency over SQLite) is always available; the
    archive tier (semantic recall over the vector layer) is "degraded" when the
    embedder is down. ``degraded`` is the single overall flag the UI can surface.
    """
    result = {
        "canonical": "ok",
        "archive": "ok",
        "embedder": {"status": "unknown"},
        "degraded": False,
    }
    try:
        from ..memory.vector_store import get_vector_store

        emb = get_vector_store().health()
        result["embedder"] = emb
        if emb.get("status") != "ok":
            result["archive"] = "degraded"
            result["degraded"] = True
    except Exception as e:
        logger.debug(f"memory health probe failed: {e}")
        result["embedder"] = {"status": "unknown", "detail": str(e)}
        result["archive"] = "degraded"
        result["degraded"] = True
    return result


# ---------------------------------------------------------------------------
# MemoryStore-backed surface (the two-tier memory store).
#
# Mounted under a distinct prefix /api/memories so the legacy /api/memory
# surface above stays intact. Exposes list, soft delete, restore, and edit over
# the coordinated MemoryStore (canonical SQLite WAL + oo_memories vector layer),
# per user (the auth subject; "local" in single-user mode), encrypted at rest
# through the store. All mutations route through the coordinated store, so the
# double dedup and cross-layer consistency apply uniformly.
# ---------------------------------------------------------------------------

try:
    from opti_oignon.memory.dedup import get_memory_store

    MEMORY_STORE_AVAILABLE = True
except Exception:  # pragma: no cover - constrained environments
    MEMORY_STORE_AVAILABLE = False
    get_memory_store = None  # type: ignore[assignment]

try:
    from opti_oignon.memory import CATEGORIES as _MEMORY_CATEGORIES
except Exception:  # pragma: no cover
    _MEMORY_CATEGORIES = frozenset(
        {"identity", "preference", "fact", "contact", "project", "goal"}
    )

try:
    from .routes_auth import _get_current_user

    _memories_auth_dep = [Depends(_get_current_user)]
except ImportError:
    # No route here is served without the authentication it asks: refused (503), as in routes_security.
    async def _get_current_user() -> dict:  # type: ignore[no-redef]
        raise HTTPException(status_code=503, detail="Authentication unavailable: these endpoints are disabled.")

    _memories_auth_dep = [Depends(_get_current_user)]


memories_router = APIRouter(
    prefix="/api/memories", tags=["memories"], dependencies=_memories_auth_dep
)


def _check_store() -> None:
    if not MEMORY_STORE_AVAILABLE or get_memory_store is None:
        raise HTTPException(status_code=503, detail="Memory store not available")


def _record_to_schema(record) -> MemoryRecordSchema:
    return MemoryRecordSchema(
        id=record.id,
        text=record.text,
        category=record.category,
        source=record.source,
        created_at=record.created_at,
        updated_at=record.updated_at,
        active=record.active,
        use_count=record.use_count,
    )


@memories_router.get("", response_model=list[MemoryRecordSchema])
def list_memories(
    active_only: bool = True,
    category: str = "",
    current_user: dict = Depends(_get_current_user),
) -> list:
    """List memories in the store, optionally filtered by category, per user."""
    _check_store()
    store = get_memory_store()
    user_id = current_user.get("sub")
    records = store.list(
        category=category or None, active_only=active_only, user_id=user_id
    )
    return [_record_to_schema(r) for r in records]


@memories_router.patch("/{fact_id}", response_model=MemoryRecordSchema)
def edit_memory(
    fact_id: str,
    request: MemoryEditRequest,
    current_user: dict = Depends(_get_current_user),
) -> dict:
    """Edit a stored memory's text and/or category (mirrored to both layers)."""
    _check_store()
    if request.text is not None and not request.text.strip():
        raise HTTPException(status_code=422, detail="Fact text cannot be empty")
    if request.category is not None and request.category not in _MEMORY_CATEGORIES:
        raise HTTPException(status_code=422, detail="Invalid category")
    store = get_memory_store()
    user_id = current_user.get("sub")
    # Words the user wrote: a fact the model drew becomes theirs first, and
    # stays when its conversation goes.
    claim = getattr(store, "claim", None)
    if request.text is not None and callable(claim):
        claim(fact_id, "manual", user_id=user_id)
    # A fact in the trash is not edited (the store refuses it: an edit would
    # restart the days it waits there); it is restored first.
    record = store.update(
        fact_id, text=request.text, category=request.category, user_id=user_id
    )
    if record is None:
        raise HTTPException(status_code=404, detail="Memory not found, or in the trash")
    # The user's own edit: the text as it then reads is theirs.
    if request.text is not None:
        _endorse_written(store, record, request.text, user_id=user_id)
    return _record_to_schema(record)


@memories_router.delete("/{fact_id}")
def soft_delete_memory(
    fact_id: str, current_user: dict = Depends(_get_current_user)
) -> dict:
    """Soft-delete a memory: clear its active flag and drop the vector entry; the
    canonical row is retained so it can be restored."""
    _check_store()
    store = get_memory_store()
    user_id = current_user.get("sub")
    ok = store.soft_delete(fact_id, user_id=user_id)
    if not ok:
        raise HTTPException(
            status_code=404, detail="Memory not found or already inactive"
        )
    return {"soft_deleted": True, "id": fact_id}


def _endorse_written(store, record, text, *, user_id=None) -> None:
    """Adopt, as the user's act, the fact a write of theirs landed as -- by the digest of the very text written.

    A store that offers no adoption, or a record whose text is not those bytes
    (a merge into a fact of other text), endorses nothing: the fact stays
    unendorsed. A merge into a fact of the very text written adopts it.
    """
    adopt = getattr(store, "adopt", None)
    fact_id = getattr(record, "id", None)
    if callable(adopt) and fact_id and getattr(record, "text", None) == text:
        adopt(fact_id, hashlib.sha256(str(text).encode("utf-8")).hexdigest(), user_id=user_id)


@memories_router.get("/unendorsed", response_model=list[MemoryUnendorsedSchema])
def list_unendorsed_memories(current_user: dict = Depends(_get_current_user)) -> list:
    """The active facts the user has not endorsed as they read now, each whole with the digest of its text.

    A fact the user did not write by hand, type, or accept from a proposal --
    a fact kept from before endorsements, or received from a peer -- lowers
    every turn it is placed in until the user adopts it by that digest.
    """
    _check_store()
    store = get_memory_store()
    records = store.unendorsed(user_id=current_user.get("sub"))
    # The digest an endorsement binds a fact's text by (canonical_store.fact_digest).
    return [
        MemoryUnendorsedSchema(id=r.id, text=r.text, category=r.category,
                               digest=hashlib.sha256(str(r.text).encode("utf-8")).hexdigest())
        for r in records
    ]


@memories_router.post("/adopt", response_model=MemoryAdoptResponse)
def adopt_memories(request: MemoryAdoptRequest, current_user: dict = Depends(_get_current_user)) -> dict:
    """Adopt facts by the digest of the text the user was shown; a fact whose text changed since is refused."""
    _check_store()
    store = get_memory_store()
    user_id = current_user.get("sub")
    adopted, refused = [], []
    try:
        from ..memory.dedup import write_lock
    except Exception:  # noqa: BLE001 - a store handed in without the memory package: no writes' lock to take
        import contextlib

        def write_lock():
            return contextlib.nullcontext()

    for item in request.items:
        # Confirmed as theirs, in one act under the writes' lock: a fact the model drew stays when its conversation
        # goes, and a later statement never replaces it. A claim that fails leaves the adoption written, said.
        with write_lock():
            took = store.adopt(item.id, item.digest, user_id=user_id)
            claim = getattr(store, "claim", None)
            if took and callable(claim):
                try:
                    claim(item.id, "manual", user_id=user_id)
                except Exception as exc:  # noqa: BLE001 - adopted; the fact stays drawn until claimed again
                    logger.warning("fact %s: adopted, not made the user's (%s)", item.id, type(exc).__name__)
        if took:
            adopted.append(item.id)
        else:
            refused.append(item.id)
    return {"adopted": adopted, "refused": refused}


@memories_router.post("/{fact_id}/restore", response_model=MemoryRecordSchema)
def restore_memory(
    fact_id: str, current_user: dict = Depends(_get_current_user)
) -> dict:
    """Restore a soft-deleted memory: set active and re-add the vector entry."""
    _check_store()
    store = get_memory_store()
    user_id = current_user.get("sub")
    ok = store.restore(fact_id, user_id=user_id)
    if not ok:
        raise HTTPException(
            status_code=404, detail="Memory not found or already active"
        )
    record = store.get(fact_id, user_id=user_id)
    if record is None:  # pragma: no cover - race
        raise HTTPException(status_code=404, detail="Memory not found")
    return _record_to_schema(record)
