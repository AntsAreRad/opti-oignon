#!/usr/bin/env python3
"""
Routes API pour les conversations.

Expose les operations CRUD sur les conversations via FastAPI,
en delegant au ConversationManager existant.
"""

import logging
import sys

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field

from .deps import CONVERSATION_AVAILABLE, conversation_manager
from .schemas import (
    ConversationCreate,
    ConversationDetail,
    ConversationRename,
    ConversationSummary,
    ConversationTitle,
    MessageItem,
    SourceWithdrawRequest,
    SourceWithdrawResponse,
)

logger = logging.getLogger(__name__)


class ConversationDraft(BaseModel):
    """What is typed for a conversation and not sent, and which ranges of it were pasted rather than typed."""
    text: str = Field(default="", max_length=400_000)
    pasted: list[tuple[int, int]] = Field(default_factory=list, max_length=10_000)


class ConversationPin(BaseModel):
    """Whether a conversation is kept before the others."""
    pinned: bool


class ConversationPlaces(BaseModel):
    """Where conversations stand in their list: the pinned ones, and the name of the project each linked one is in."""
    pinned: list[ConversationSummary] = Field(default_factory=list)
    projects: dict[str, str] = Field(default_factory=dict)


# Audit fix: require authentication for all endpoints
try:
    from .routes_auth import _get_current_user
    _auth_dep = [Depends(_get_current_user)]
except ImportError:
    # No route here is served without the authentication it asks: refused (503), as in routes_security.
    async def _get_current_user() -> dict:  # type: ignore[no-redef]
        raise HTTPException(status_code=503, detail="Authentication unavailable: these endpoints are disabled.")

    _auth_dep = [Depends(_get_current_user)]

router = APIRouter(prefix="/api/conversations", tags=["conversations"], dependencies=_auth_dep)


def _check_available():
    """Check that the conversation module is available."""
    if not CONVERSATION_AVAILABLE or conversation_manager is None:
        raise HTTPException(
            status_code=503,
            detail="Conversation module unavailable",
        )


def _refused(exc: BaseException) -> HTTPException | None:
    """503 with the reason when ``exc`` is the field encryption's refusal to write in clear
    (``encryption.EncryptionUnavailable``, asked by its class's name), else None."""
    if type(exc).__name__ == "EncryptionUnavailable" and type(exc).__module__ == "opti_oignon.encryption":
        return HTTPException(status_code=503, detail=f"Not saved: {exc}")
    return None


def _refinement():
    """The title refinement's module, or None where it cannot be loaded: asked at the call."""
    try:
        from opti_oignon import title_refiner
    except Exception:  # noqa: BLE001 - absence is an answer: nothing pending, nothing to cancel
        return None
    return title_refiner


def _title_pending(conv_id: str) -> bool:
    """Whether the local model is refining the conversation's title now; False when that cannot be told."""
    refiner = _refinement()
    try:
        return bool(refiner.pending(conv_id)) if refiner is not None else False
    except Exception:  # noqa: BLE001 - a summary never fails for it
        return False


def _cancel_refinement(conv_id: str) -> None:
    """Cancel the refinement of the conversation's title, if one is queued or running; never raises."""
    refiner = _refinement()
    if refiner is not None:
        refiner.cancel(conv_id)


def _stop_live_turns(conv_id: str) -> None:
    """Stop the conversation's live replies, if the chat routes are loaded: a turn that went on would write what its
    deletion forgets. Never raises."""
    chat = sys.modules.get("opti_oignon.api.routes_chat")
    turns = getattr(chat, "live_chat_turns", None) if chat is not None else None
    if turns is None:
        return
    try:
        turns.stop(conv_id)
    except Exception:  # noqa: BLE001 - a deletion never fails for it
        logger.debug("the live turns of %s were not stopped", conv_id, exc_info=True)


def _conv_to_summary(conv) -> dict:
    """Convert a Conversation object to ConversationSummary dict."""
    # Le message_count vient soit de la propriete (si messages charges),
    # soit du champ _message_count stocke dans metadata par list_conversations()
    msg_count = conv.metadata.get("_message_count", conv.message_count)
    return ConversationSummary(
        id=conv.id,
        title=conv.title,
        title_source=getattr(conv, "title_source", "default"),
        title_pending=_title_pending(conv.id),
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        message_count=msg_count,
        model=conv.model,
        task_type=conv.task_type,
        preset=conv.preset,
    ).model_dump()


@router.get("", response_model=list[ConversationSummary])
def list_conversations(
    q: str | None = Query(None, description="Terme de search"),
    limit: int = Query(50, ge=1, le=500, description="Nombre max de resultats"),
    offset: int = Query(0, ge=0, description="Offset pour pagination"),
) -> list:
    """Liste les conversations, avec search optionnelle."""
    _check_available()

    try:
        if q and q.strip():
            # Search dans titres et contenus
            convs = conversation_manager.search_conversations(q.strip(), limit=limit)
        else:
            convs = conversation_manager.list_conversations(limit=limit, offset=offset)

        return [_conv_to_summary(c) for c in convs]
    except Exception as e:
        logger.error(f"Erreur listing conversations: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/places", response_model=ConversationPlaces)
def conversation_places() -> dict:
    """The pinned conversations, the last pinned first, and the project's name of each conversation that is in one."""
    _check_available()
    try:
        from .deps import project_store

        projects = project_store.names_by_conversation() if project_store is not None else {}
    except Exception as e:  # noqa: BLE001 - the chats are listed without their projects
        logger.warning("the projects of the conversations could not be read (%s)", type(e).__name__)
        projects = {}
    return {"pinned": [_conv_to_summary(one) for one in conversation_manager.pinned()], "projects": projects}


@router.put("/{conv_id}/pin", response_model=ConversationPin)
def pin_conversation(conv_id: str, body: ConversationPin) -> dict:
    """Keep the conversation before the others, or no longer."""
    _check_available()
    if not conversation_manager.pin(conv_id, body.pinned):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"pinned": body.pinned}


@router.post("/withdraw", response_model=SourceWithdrawResponse)
def withdraw_source(request: SourceWithdrawRequest) -> dict:
    """The user's withdrawal of a source: every turn and branch message it reached is lowered.

    The source is a lineage entry (kind:identifier), or a kind and the value
    it is named by -- a page's address, a document's text, a fact's id. A
    fact of memory withdrawn is also set aside, restorable. A withdrawal only
    ever lowers; an entry outside the grammar is refused before anything is
    written.
    """
    if not CONVERSATION_AVAILABLE or conversation_manager is None:
        raise HTTPException(status_code=503, detail="Conversation store not available")
    from ..source_withdrawal import source_for, withdraw

    try:
        if request.kind and request.value is not None:
            source = source_for(request.kind, request.value)
        elif request.source:
            source = request.source
        else:
            raise ValueError("a source, or a kind and a value, is required")
        return withdraw(source, conversations=conversation_manager)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"withdrawal refused: {exc}") from None


@router.post("", response_model=ConversationSummary, status_code=201)
def create_conversation(body: ConversationCreate) -> dict:
    """Create a new conversation: the user's title when the body names one, else the store titles it."""
    _check_available()

    title = None
    if body.title is not None and body.title.strip():
        # A title the body names is the user's: one line within the bound,
        # or refused, and nothing is written.
        title = conversation_manager.fold_manual_title(body.title)
        if title is None:
            raise HTTPException(status_code=422, detail="A title is one line of text, not empty, within the bound")
    try:
        conv = conversation_manager.create_conversation(
            title=title,
            model=body.model,
            preset=body.preset,
        )
        return _conv_to_summary(conv)
    except Exception as e:
        logger.error(f"Erreur creation conversation: {e}")
        raise _refused(e) or HTTPException(status_code=500, detail=str(e))


@router.get("/{conv_id}", response_model=ConversationDetail)
def get_conversation(conv_id: str) -> dict:
    """Retrieve a conversation with all its messages."""
    _check_available()

    conv = conversation_manager.get_conversation(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return ConversationDetail(
        id=conv.id,
        title=conv.title,
        title_source=getattr(conv, "title_source", "default"),
        title_pending=_title_pending(conv.id),
        messages=[m.to_dict() for m in conv.messages],
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        model=conv.model,
        task_type=conv.task_type,
        preset=conv.preset,
        message_count=conv.message_count,
        total_tokens=conv.total_tokens,
    ).model_dump()


@router.delete("/{conv_id}", status_code=204)
def delete_conversation(conv_id: str) -> Response:
    """Delete a conversation and all its messages, and what every store drew from it.

    Its live replies are stopped first, whatever the outcome. A copy of its
    words that cannot be forgotten refuses the deletion: 409, with the
    reason, and the conversation is kept.
    """
    _check_available()
    # Its live replies stop first: a turn that went on would write what the deletion forgets.
    _stop_live_turns(conv_id)

    try:
        deleted = conversation_manager.delete_conversation(conv_id)
    except Exception as exc:
        # Known by its name: the manager is the deps seam's, whatever module it
        # comes from, and this is the one refusal it raises.
        if type(exc).__name__ != "ConversationNotForgotten":
            raise
        # The reason's name only: the message, which may name a path on this machine, stays in the log.
        reason = getattr(exc, "reason", "unknown")
        raise HTTPException(
            status_code=409,
            detail=f"a copy of this conversation could not be forgotten ({reason}); the conversation was not deleted",
        ) from exc
    # A refinement of its title writes nothing now.
    _cancel_refinement(conv_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return Response(status_code=204)


@router.patch("/{conv_id}", response_model=ConversationSummary)
def rename_conversation(conv_id: str, body: ConversationRename) -> dict:
    """Rename a conversation: the user's title, kept as typed on one line, never replaced by the store's rule."""
    _check_available()

    # One line, white space collapsed; empty or past titles.yaml's bound is
    # refused, and nothing is written.
    title = conversation_manager.fold_manual_title(body.title)
    if title is None:
        raise HTTPException(status_code=422, detail="A title is one line of text, not empty, within the bound")
    # The user's title: a refinement of the automatic one writes nothing now.
    _cancel_refinement(conv_id)
    try:
        renamed = conversation_manager.rename_conversation(conv_id, title)
    except Exception as e:
        refused = _refused(e)
        if refused is None:
            raise
        raise refused from e
    if not renamed:
        raise HTTPException(status_code=404, detail="Conversation not found")

    # Reload conversation to return updated data
    conv = conversation_manager.get_conversation(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found after rename")

    return _conv_to_summary(conv)


@router.post("/{conv_id}/title/auto", response_model=ConversationSummary)
def use_automatic_title(conv_id: str) -> dict:
    """Give the conversation's title back to the store's rule: derived from the typed words of its first turns."""
    _check_available()

    try:
        found = conversation_manager.use_automatic_title(conv_id)
    except Exception as e:
        refused = _refused(e)
        if refused is None:
            raise
        raise refused from e
    if not found:
        raise HTTPException(status_code=404, detail="Conversation not found")
    conv = conversation_manager.get_conversation(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return _conv_to_summary(conv)


@router.get("/{conv_id}/title", response_model=ConversationTitle)
def get_conversation_title(conv_id: str) -> dict:
    """The conversation's title as it stands, and whether the local model is refining it: while it is, when to ask again."""
    _check_available()

    found = conversation_manager.title_of(conv_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    title, source = found
    pending = _title_pending(conv_id)
    retry_after_ms = None
    if pending:
        cfg = conversation_manager.titles_config()
        retry_after_ms = cfg.refine.poll_after_ms if cfg is not None else None
        pending = retry_after_ms is not None
    return ConversationTitle(
        title=title, title_source=source, title_pending=pending, retry_after_ms=retry_after_ms
    ).model_dump()


@router.get("/{conv_id}/draft", response_model=ConversationDraft)
def get_draft(conv_id: str) -> dict:
    """What was typed for the conversation and not sent; an empty text when there is nothing."""
    _check_available()
    kept = None if _nothing_kept() else conversation_manager.draft_of(conv_id)
    return ConversationDraft(**(kept or {})).model_dump()


def _nothing_kept() -> bool:
    """Whether what is typed and not sent must not be written down: in Bulbe, or where the mode cannot be read."""
    try:
        from opti_oignon.security_mode import is_bulbe
        return is_bulbe()
    except Exception:  # noqa: BLE001 - an unknown mode writes nothing down
        return True


@router.put("/{conv_id}/draft")
def keep_draft(conv_id: str, body: ConversationDraft) -> dict:
    """Keep what is typed for the conversation, encrypted as its messages are, and say whether it is ``kept``.

    An empty text lets go of what was kept. In Bulbe nothing is kept, and what an earlier day left is let go of.
    """
    _check_available()
    text = "" if _nothing_kept() else body.text
    try:
        held = conversation_manager.keep_draft(conv_id, text, body.pasted)
    except Exception as e:
        logger.error("a draft was not kept (%s)", type(e).__name__)
        raise _refused(e) or HTTPException(status_code=500, detail="The draft was not kept") from e
    if not held:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"kept": bool(text)}


@router.get("/{conv_id}/messages", response_model=list[MessageItem])
def get_messages(conv_id: str) -> list:
    """Retrieve the messages of a conversation."""
    _check_available()

    # Check that the conversation exists
    conv = conversation_manager.get_conversation(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    messages = conversation_manager.get_messages(conv_id)
    return [
        MessageItem(
            id=m.id,
            role=m.role,
            content=m.content,
            timestamp=m.timestamp,
            model=m.model,
            token_estimate=m.token_estimate,
            project_context=_project_context_of(m),
            web_sources=_web_sources_of(m),
            quotations=_quotations_of(m),
            plugin_text=_plugin_text_of(m),
            pipeline_run=_pipeline_run_of(m),
        ).model_dump()
        for m in messages
    ]


def _project_context_of(message) -> dict | None:
    """What an answer kept of its project's context, read back in its closed
    shape only; nothing else of a message's metadata leaves here."""
    metadata = getattr(message, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    from opti_oignon import project_facts

    return project_facts.clean(metadata.get("project_context"))


def _web_sources_of(message) -> list[dict] | None:
    """The pages an answer kept of its web search, in their closed shape only."""
    metadata = getattr(message, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    from opti_oignon import web_sources

    return web_sources.clean(metadata.get(web_sources.KEY))


def _quotations_of(message) -> list[dict] | None:
    """What an answer quotes of its project's files, in its closed shape only."""
    metadata = getattr(message, "metadata", None)
    if not isinstance(metadata, dict) or not metadata.get("quotations"):
        return None
    from opti_oignon import quotations

    return quotations.clean(metadata.get(quotations.KEY))


def _plugin_text_of(message) -> dict | None:
    """The answer as the plugins changed it, in its closed shape only."""
    metadata = getattr(message, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    try:
        from opti_oignon import plugin_answers
    except ImportError:
        return None
    return plugin_answers.clean(metadata.get(plugin_answers.KEY))


def _pipeline_run_of(message) -> dict | None:
    """The pipeline that wrote the answer and what its steps wrote, in their closed shape only."""
    metadata = getattr(message, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    try:
        from opti_oignon import pipeline_record
    except ImportError:
        return None
    return pipeline_record.clean(metadata.get(pipeline_record.KEY))


# =============================================================================
# TOOL HISTORY
# =============================================================================

# Conditional import of agentic executor for tool history
try:
    from opti_oignon.agentic_executor import agentic_executor as _agentic_executor
    _AGENTIC_AVAILABLE = True
except ImportError:
    _AGENTIC_AVAILABLE = False
    _agentic_executor = None


@router.get("/{conv_id}/tool-history")
def get_tool_history(conv_id: str) -> dict:
    """Get tool call history for a conversation.

    Returns all prior tool call results stored in memory
    for this conversation, enabling multi-turn tool reference.
    """
    if not _AGENTIC_AVAILABLE or _agentic_executor is None:
        return {"conversation_id": conv_id, "tool_calls": [], "count": 0}

    history = _agentic_executor.get_tool_history(conv_id)
    tool_calls = []
    for tc in history:
        tool_calls.append({
            "tool_name": getattr(tc, "tool_name", ""),
            "arguments": getattr(tc, "arguments", {}),
            "result": getattr(tc, "result", ""),
            "success": getattr(tc, "success", False),
            "execution_time": getattr(tc, "execution_time", 0.0),
            "reasoning": getattr(tc, "reasoning", ""),
        })

    return {
        "conversation_id": conv_id,
        "tool_calls": tool_calls,
        "count": len(tool_calls),
    }


@router.delete("/{conv_id}/tool-history")
def clear_tool_history(conv_id: str) -> dict:
    """Clear tool call history for a conversation."""
    if not _AGENTIC_AVAILABLE or _agentic_executor is None:
        return {"conversation_id": conv_id, "cleared": 0}

    cleared = _agentic_executor.clear_tool_history(conv_id)
    return {"conversation_id": conv_id, "cleared": cleared}
