#!/usr/bin/env python3
"""
API routes for streaming chat over WebSocket.

Provides real-time generation, cancellation, and retry
endpoints for the SvelteKit frontend.
"""

import asyncio
import inspect
import json
import logging
import os
import threading
import time
from pathlib import Path

import yaml
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .deps import (
    ANALYZER_AVAILABLE,
    CONVERSATION_AVAILABLE,
    EXECUTOR_AVAILABLE,
    PRESET_AVAILABLE,
    ROUTER_AVAILABLE,
    analyzer,
    conversation_manager,
    executor,
    preset_manager,
)
from .deps import (
    router as model_router,
)
from .schemas import (
    ChatCancelRequest,
    ChatRequest,
    ChatRetryRequest,
    ConsensusConfigResponse,
    ConsensusRequest,
)

# The executor's own composer of a user turn and its claim: the route
# composes a turn exactly as the executor saves it.
try:
    from opti_oignon.executor import UserTurn
    from opti_oignon.executor import compose_user_turn as _compose_user_turn
    from opti_oignon.executor import user_turn as _user_turn
except ImportError:
    UserTurn = None
    _compose_user_turn = None
    _user_turn = None

# A stored turn is judged by the store's own grammar: the turn a retry
# re-creates must be one the store accepts.
try:
    from opti_oignon.conversation import _origin_defect
except ImportError:
    _origin_defect = None

# Import conditionnel du tool executor
try:
    from opti_oignon.tool_executor import tool_executor as _tool_executor
    TOOL_EXECUTOR_AVAILABLE = True
except ImportError:
    TOOL_EXECUTOR_AVAILABLE = False
    _tool_executor = None

# Emergency-stop admission guard (a stopped system refuses honestly)
try:
    from opti_oignon import emergency_stop as _emergency_stop
except Exception:
    _emergency_stop = None

# The refinement of a conversation's automatic title by the local model
# (rule b, off as shipped): dispatched before each done, never awaited.
try:
    from opti_oignon import title_refiner as _title_refiner
except Exception:
    _title_refiner = None


def _refine_title(conversation_id: str | None) -> None:
    """Hand the conversation's automatic title to the local model's refinement before the answer's done: the list the
    client reads right after done already says it is pending. The store says what may be refined; with the
    refinement off this reads nothing. Never raises, never waits on a model."""
    if not conversation_id or _title_refiner is None or not CONVERSATION_AVAILABLE or conversation_manager is None:
        return
    try:
        _title_refiner.maybe_refine(conversation_manager, conversation_id)
    except Exception:  # noqa: BLE001 - an answer is never refused for its title
        logger.debug("title refinement not dispatched")

# The step frames of a reply: one recorder per turn, its frames queued here
try:
    from opti_oignon import pipeline_step as _pipeline_step
except Exception:
    _pipeline_step = None

# PIP-06: conditional import of the execution-pipeline system.
# The PipelineRunner rides the agentic executor; CRUD lives in
# routes_exec_pipelines; this is the execution seam (finished here).
try:
    from opti_oignon.pipelines import (
        get_pipeline_runner,
        get_pipeline_store,
    )
    EXEC_PIPELINES_AVAILABLE = True
except ImportError:
    EXEC_PIPELINES_AVAILABLE = False
    get_pipeline_runner = None
    get_pipeline_store = None

# Import conditionnel de l'executeur agentique
try:
    from opti_oignon.agentic_executor import (
        PIPELINE_CONSENSUS,  # noqa: F401
        PIPELINE_DIRECT,  # noqa: F401
        PIPELINE_REASONING,  # noqa: F401
        PIPELINE_SELF_CORRECT,  # noqa: F401
        PIPELINE_THINK_TOOLS,  # noqa: F401
        PIPELINE_TOOLS,  # noqa: F401
    )
    from opti_oignon.agentic_executor import (
        agentic_executor as _agentic_executor,
    )
    AGENTIC_EXECUTOR_AVAILABLE = True
except ImportError:
    AGENTIC_EXECUTOR_AVAILABLE = False
    _agentic_executor = None

# Import conditionnel du consensus engine
try:
    from opti_oignon.consensus import (
        ConsensusEngine,
        ConsensusResult,  # noqa: F401
    )
    from opti_oignon.consensus import (
        ModelResponse as ConsensusModelResponse,  # noqa: F401
    )
    from opti_oignon.consensus import (
        consensus_engine as _consensus_engine,
    )
    CONSENSUS_ENGINE_AVAILABLE = True
except ImportError:
    CONSENSUS_ENGINE_AVAILABLE = False
    _consensus_engine = None

# Import conditionnel du plugin hook system
try:
    from opti_oignon.plugin_hooks import hook_manager as _hook_manager
    PLUGIN_HOOKS_AVAILABLE = True
except ImportError:
    PLUGIN_HOOKS_AVAILABLE = False
    _hook_manager = None

try:
    from opti_oignon import plugin_answers as _plugin_answers
except ImportError:
    _plugin_answers = None

# A conversation's project may name the model that answers in it.
try:
    from opti_oignon.projects import project_store as _project_store
except Exception:  # noqa: BLE001 - optional: without projects a turn is routed as any other
    _project_store = None

# Import conditionnel du quick sandbox
try:
    from opti_oignon.quick_sandbox import (
        QUICK_SANDBOX_AVAILABLE,
    )
    from opti_oignon.quick_sandbox import (
        quick_sandbox_manager as _quick_sandbox_manager,
    )
    from opti_oignon.tool_registry import tool_registry as _tool_registry
except ImportError:
    QUICK_SANDBOX_AVAILABLE = False
    _quick_sandbox_manager = None
    _tool_registry = None

# The conversation <-> workspace binding store; guarded so the chat route
# still loads if the module is absent. Resolution failures fall back to
# the pre-bridge behavior (a fresh per-conversation sandbox).
try:
    from opti_oignon.sandbox_workspace import (
        get_workspace_bindings as _get_workspace_bindings,
    )
except ImportError:
    _get_workspace_bindings = None

# Import conditionnel du tool call approval (Bulbe mode)
try:
    from opti_oignon.tool_call_approval import ApprovalStatus as _ApprovalStatus
    from opti_oignon.tool_call_approval import tool_call_approval as _tool_call_approval
    TOOL_CALL_APPROVAL_AVAILABLE = True
except ImportError:
    TOOL_CALL_APPROVAL_AVAILABLE = False
    _tool_call_approval = None
    _ApprovalStatus = None

# Import security mode for policy check
try:
    from opti_oignon.security_mode import get_policy as _get_security_policy
    SECURITY_POLICY_AVAILABLE = True
except ImportError:
    SECURITY_POLICY_AVAILABLE = False
    _get_security_policy = None

# Frames as a strict parser reads them (``api.frames``); guarded so the
# route still loads without the module, each frame then sent as it is.
try:
    from opti_oignon.api.frames import strict_frame as _strict_frame
except ImportError:
    def _strict_frame(payload):
        return payload

# Import backpressure buffer for slow client detection
try:
    from opti_oignon.sse_backpressure import BackpressureBuffer
    BACKPRESSURE_AVAILABLE = True
except ImportError:
    BACKPRESSURE_AVAILABLE = False
    BackpressureBuffer = None  # type: ignore[assignment,misc]

# Configurable backpressure defaults
_BP_MAX_SIZE = 100
_BP_SLOW_THRESHOLD = 0.8
# Idle disconnect: stop a stream the client has stopped consuming. Raised from
# the original 60s and made overridable (OPTI_IDLE_TIMEOUT_S) so slow local
# models -- e.g. a MoE that spills to RAM and streams in bursts -- are not cut
# off mid-thought. This measures the gap since the last consumed event, not the
# total duration, so it still catches a genuinely dead client.
_BP_IDLE_TIMEOUT = float(os.environ.get("OPTI_IDLE_TIMEOUT_S", "600"))
# Critical event types that must never be dropped by backpressure
_BP_CRITICAL_EVENTS = frozenset({
    "error", "cancel", "tool_call_pending", "tool_call_resolved",
    "pipeline_step",
})


def _trim_backlog(chunks: list, sent_index: int, max_size: int = _BP_MAX_SIZE) -> int:
    """Drop the oldest non-critical pending events beyond ``max_size``.

    The pending window starts at ``sent_index``; critical events and the
    most recent ones are kept. The generation thread appends while this
    runs, so only the slice that was read is reassigned, in one statement:
    an event appended meanwhile lands after it and is kept. Returns how
    many events were dropped.
    """
    end = len(chunks)
    pending = end - sent_index
    if pending <= max_size:
        return 0
    drop_target = pending - max_size
    dropped = 0
    kept = []
    for event in chunks[sent_index:end]:
        # A draft's first words are kept: without them the next ones would follow the draft before.
        begins = event[0] == "draft" and event[1][1]
        if dropped < drop_target and event[0] not in _BP_CRITICAL_EVENTS and not begins:
            dropped += 1
        else:
            kept.append(event)
    chunks[sent_index:end] = kept
    return dropped

# RFC 6455 WebSocket close codes for graceful server-side shutdown.
# 1011 = internal error (server hit an unexpected condition); 1003 = the
# client sent data the server cannot accept (malformed / invalid request).
WS_CLOSE_INTERNAL_ERROR = 1011
WS_CLOSE_INVALID_DATA = 1003

# Import conditionnel du chat coding agent
try:
    from opti_oignon.chat_coding_agent import (
        CHAT_CODING_AVAILABLE,
        ChatCodingSession,
        CodingEvent,
        LLMCallContext,
        LLMCallResult,
    )
    from opti_oignon.chat_coding_agent import (
        chat_coding_manager as _chat_coding_manager,
    )
    from opti_oignon.chat_coding_agent import (
        parse_directives as _parse_coding_directives,
    )
except ImportError:
    CHAT_CODING_AVAILABLE = False
    _chat_coding_manager = None
    ChatCodingSession = None
    CodingEvent = None
    LLMCallResult = None
    LLMCallContext = None
    _parse_coding_directives = None

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])

# How often a stream function looks again at a thread it waits for, and how
# often a thread-side wait looks at its turn's stop. The granularity at which
# a stop is seen, not a behaviour to tune.
_ROUTE_POLL_S = 0.05
_THREAD_POLL_S = 0.1


class ChatTurn:
    """One chat turn's stop, results and step recorder. Made per turn,
    never reused. ``steps`` is set when the turn streams. ``user_turn`` is
    the turn as the route composed it -- the words sent, who wrote them,
    the files after them -- and every path that saves the user's words
    reads it from the turn; a retry sets it first, to the stored turn it
    regenerates. ``again`` says the turn is a retry, whose exchange is set
    aside in the store until its new answer is there. ``draft`` shows the
    words of an answer that comes whole, while it is written. ``rows`` is where a pipeline keeps its steps' rows
    until its one exchange is saved. ``demand`` is the turn's way to ask the user about one tool
    call, the same hook in every mode; None when it could not be set up."""

    __slots__ = ("conversation_id", "stop", "results", "steps", "user_turn", "demand", "again", "draft", "rows")

    def __init__(self, conversation_id: str) -> None:
        self.conversation_id = conversation_id
        self.stop = threading.Event()
        self.results: dict = {}
        self.steps = None
        self.user_turn = None
        self.demand = None
        self.again = False
        self.draft = None
        self.rows = None


def _stored_rows(turn: ChatTurn) -> list[int]:
    """The rows this turn's save wrote, or none."""
    return [row for row in turn.results.get("stored_rows") or () if type(row) is int]


def _pipeline_behind(message) -> dict | None:
    """The record of the pipeline that wrote this answer, or None: a question, and an answer of one call, have none."""
    metadata = getattr(message, "metadata", None)
    if getattr(message, "role", None) != "assistant" or not isinstance(metadata, dict):
        return None
    record = metadata.get("pipeline_run")
    if record is None:
        return None
    from opti_oignon import pipeline_record

    kept = pipeline_record.clean(record)
    return kept if kept is not None and kept["id"] else None


async def _settle_retry(turn: ChatTurn, done: dict) -> None:
    """A retry over, before its ``done`` is sent: a client that reads the conversation on it finds the exchange
    replaced, and ``done`` says so, or back when no answer was stored."""
    if turn.again and await asyncio.to_thread(
        conversation_manager.settle_aside, turn.conversation_id, _stored_rows(turn)
    ):
        done["replaced"] = True


# What a chat turn may carry beside the typed words.
_CHAT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "chat.yaml"
_ATTACHMENT_BOUNDS = ("max_documents", "max_document_bytes", "max_filename_chars")


def _attachment_bounds() -> dict | None:
    """The attachment bounds config/chat.yaml sets, or None when it sets none a request can be held to."""
    try:
        section = yaml.safe_load(_CHAT_CONFIG.read_text(encoding="utf-8"))["attachments"]
        bounds = {key: section[key] for key in _ATTACHMENT_BOUNDS}
    except Exception as exc:
        logger.warning("attachment bounds unreadable in %s: %s", _CHAT_CONFIG.name, exc)
        return None
    if not all(type(value) is int and value > 0 for value in bounds.values()):
        logger.warning("attachment bounds in %s are not positive integers", _CHAT_CONFIG.name)
        return None
    return bounds


def _attachment_refusal(documents: list[tuple[str, str]]) -> str | None:
    """Why a turn's attached documents are refused, naming the file and the rule; None when they are not.

    The bounds are read from config/chat.yaml at each request that carries a
    document, and every document is refused when that file cannot be read.
    """
    if not documents:
        return None
    bounds = _attachment_bounds()
    if bounds is None:
        return "attached documents are refused: config/chat.yaml does not set their bounds"
    if len(documents) > bounds["max_documents"]:
        return (f"{len(documents)} documents attached, over the limit of "
                f"{bounds['max_documents']} set in config/chat.yaml")
    for index, (name, text) in enumerate(documents, start=1):
        if not name:
            return f"document {index} has no name"
        if len(name) > bounds["max_filename_chars"]:
            return (f"document {index}'s name is {len(name):,} characters, over the limit of "
                    f"{bounds['max_filename_chars']} set in config/chat.yaml: {ascii(name[:40])}")
        if not name.isprintable():
            return f"document {index}'s name holds a character that is not printable: {ascii(name[:40])}"
        try:
            size = len(text.encode("utf-8"))
        except UnicodeEncodeError:
            return f"document {name!r} is not valid UTF-8 text"
        if size > bounds["max_document_bytes"]:
            return (f"document {name!r} is {size:,} bytes, over the limit of "
                    f"{bounds['max_document_bytes']:,} set in config/chat.yaml")
    return None


def _pasted_of(request) -> list:
    """The pasted ranges a request carries, as lists; none when it carries none."""
    return [list(item) for item in (getattr(request, "pasted", None) or ())]


def _pasted_bound() -> int | None:
    """How many pasted ranges config/chat.yaml lets one message carry, or None when it sets no such bound."""
    try:
        bound = yaml.safe_load(_CHAT_CONFIG.read_text(encoding="utf-8"))["pasted"]["max_ranges"]
    except Exception as exc:
        logger.warning("the pasted ranges' bound is unreadable in %s: %s", _CHAT_CONFIG.name, exc)
        return None
    if type(bound) is not int or bound <= 0:
        logger.warning("the pasted ranges' bound in %s is not a positive integer", _CHAT_CONFIG.name)
        return None
    return bound


def _pasted_refusal(message: str, pasted) -> str | None:
    """Why a message's pasted ranges are refused, naming the field and the rule; None when they are not.

    Each range is [start, end], two whole numbers in code points of the
    message as sent, non-empty and inside it; the ranges come sorted, none
    starting before the previous one ends (touching ones are merged); there
    are no more of them than config/chat.yaml allows, and every range is
    refused when that file sets no bound. A range out of shape is never
    guessed at.
    """
    if not pasted:
        return None
    if not isinstance(pasted, (list, tuple)):
        return "pasted is not a list of ranges"
    bound = _pasted_bound()
    if bound is None:
        return "pasted ranges are refused: config/chat.yaml does not set their bound (pasted: max_ranges)"
    if len(pasted) > bound:
        return f"pasted holds {len(pasted)} ranges, over the limit of {bound} set in config/chat.yaml"
    end = 0
    for index, item in enumerate(pasted, start=1):
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not all(type(v) is int for v in item):
            return f"pasted range {index} is not two whole numbers"
        start, stop = item
        if not 0 <= start < stop <= len(message):
            return f"pasted range {index} [{start}, {stop}] is empty, reversed or outside the message"
        if start < end:
            return f"pasted range {index} starts before the previous one ends: ranges come sorted and apart"
        end = stop
    return None


def _rewritten_documents(documents: list[tuple[str, str]], rewritten) -> list[tuple[str, str]]:
    """The attached files once the hooks have read them.

    A hook may rewrite the text of each file it was shown -- to redact it,
    say -- and nothing else: the same files, by the same names, in the same
    order, within the bounds config/chat.yaml sets. Anything else it hands
    back is set aside, said, and the files go on as they were sent.
    """
    if not documents or rewritten is None:
        return documents
    try:
        names = [item["filename"] for item in rewritten]
        texts = [item["content"] for item in rewritten]
    except (TypeError, KeyError):
        names, texts = None, None
    if names != [name for name, _text in documents] or not all(type(text) is str for text in texts):
        logger.warning("a pre_inference hook handed back the attached files out of shape: kept as sent")
        return documents
    refusal = _attachment_refusal(list(zip(names, texts)))
    if refusal:
        logger.warning("a pre_inference hook's rewrite of the attached files is refused, kept as sent: %s", refusal)
        return documents
    return list(zip(names, texts))


def _close_turn_steps(turn: ChatTurn, cause: str, reason: str | None = None) -> bool:
    """Close every step the turn's runs left open; True when one was.

    On a stop the reason is the emergency stop's when it is engaged at
    closure time, since Stop all also sets every turn's stop.
    """
    steps = turn.steps
    if steps is None or _pipeline_step is None:
        return False
    summary = _pipeline_step.emit(steps, "summary") or []
    if all(step["state"] in _pipeline_step.TERMINAL for step in summary):
        return False
    if cause == "stop":
        try:
            if _emergency_stop is not None and _emergency_stop.is_stopped():
                reason = "Stop all engaged"
        except Exception as exc:
            logger.debug("emergency stop state unreadable: %s", exc)
    _pipeline_step.emit(steps, "close", cause, reason)
    return True


# The live turns, by conversation. A turn with no conversation id is kept
# apart, so no Stop request can name it.
_live_turns: dict[str, set[ChatTurn]] = {}
_anonymous_turns: set[ChatTurn] = set()
_turns_lock = threading.Lock()


def _begin_cached_turn(turn: ChatTurn) -> None:
    """Mark the turn in the answer caches as it opens, before anything of it draws on a store
    (``cached_answers.mark_cached_turn``, which reads the caches' counts without their locks, so the event loop
    never waits on a put): every call of the turn -- the coding agent's phases, a pipeline's steps, the agentic
    executor's passes, the executor's call -- begins from these marks, so an answer one of them puts is judged by
    the turn's beginning. Nothing in a tree without the caches' forgetting."""
    try:
        from opti_oignon.cached_answers import mark_cached_turn
    except ImportError:
        return
    mark_cached_turn(turn)


def _open_turn(conversation_id: str) -> ChatTurn:
    """Create and register a live turn, marked in the answer caches."""
    turn = ChatTurn(conversation_id)
    _begin_cached_turn(turn)
    with _turns_lock:
        if conversation_id:
            _live_turns.setdefault(conversation_id, set()).add(turn)
        else:
            _anonymous_turns.add(turn)
    return turn


def _close_turn(turn: ChatTurn) -> None:
    """Remove exactly this turn from the registry."""
    with _turns_lock:
        _anonymous_turns.discard(turn)
        turns = _live_turns.get(turn.conversation_id)
        if turns is not None:
            turns.discard(turn)
            if not turns:
                del _live_turns[turn.conversation_id]


def _stop_conversation_turns(conversation_id: str) -> int:
    """Set the stop of every live turn of one conversation; how many there were."""
    with _turns_lock:
        turns = list(_live_turns.get(conversation_id, ()))
    for turn in turns:
        turn.stop.set()
    return len(turns)


class LiveChatTurns:
    """Every live chat turn, for the emergency stop and a conversation's deletion."""

    def cancel(self) -> int:
        """Set the stop of every live chat turn, anonymous ones included."""
        with _turns_lock:
            turns = [t for group in _live_turns.values() for t in group]
            turns.extend(_anonymous_turns)
        for turn in turns:
            turn.stop.set()
        return len(turns)

    def stop(self, conversation_id: str) -> int:
        """Set the stop of every live turn of one conversation; how many there were."""
        return _stop_conversation_turns(conversation_id)

    def running(self) -> list[tuple[str, bool]]:
        """The conversations a reply is being written in, each once, and whether its stop was asked."""
        with _turns_lock:
            return [(one, all(turn.stop.is_set() for turn in group)) for one, group in _live_turns.items()]


live_chat_turns = LiveChatTurns()


async def _await_until(predicate, timeout: float) -> bool:
    """Wait for ``predicate()`` without holding the event loop.

    Returns whether it became true before the deadline.
    """
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(_ROUTE_POLL_S)
    return True


def _await_approval(done: threading.Event, stop: threading.Event, timeout: float) -> bool:
    """Wait on the generation thread for a decision, the turn's stop, or the deadline.

    Returns whether the decision arrived.
    """
    deadline = time.monotonic() + timeout
    while not done.is_set() and not stop.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        done.wait(min(_THREAD_POLL_S, remaining))
    return done.is_set()


def _submit_takes_labels(manager) -> bool:
    """Whether the approval queue's ``submit`` takes the labels and the class by keyword."""
    try:
        parameters = list(inspect.signature(manager.submit).parameters.values())
    except (AttributeError, TypeError, ValueError):
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
        return True
    return {"labels", "effect"} <= {p.name for p in parameters}


def _labels_as_shown(pending, arguments: dict, labels: dict, takes_labels: bool) -> dict:
    """``labels`` keyed as the queue keys the values it shows, so each label sits beside its own value.

    A queue that took the labels keyed them itself; for one that did not,
    each raw name is written by the approval queue's rule for names, and the
    labels are sent only when the queue shows its values under exactly those
    names -- never by position, which a queue that keeps another order would
    turn into a label beside another value, nor by a rule the queue does not
    follow. A request the queue no longer holds is sent with no labels, as
    with no values.
    """
    if pending is None:
        return {}
    if takes_labels and getattr(pending, "labels", None):
        return dict(pending.labels)
    try:
        from opti_oignon.tool_call_approval import _name as shown_name
    except Exception:
        return {}
    if set(getattr(pending, "arguments", {}) or {}) != {shown_name(name) for name in arguments}:
        return {}
    return {shown_name(name): label for name, label in labels.items() if name in arguments}


def _make_approval_hook(manager, turn: ChatTurn, conversation_id: str, emit, timeout: float):
    """The approval gate of one turn, bound to that turn's stop: every call that acts outside the run in Bulbe, and
    in Daily a network call the network policy asks about.

    ``manager`` is the approval queue, ``emit`` receives the pending and
    resolved events for the socket, and ``timeout`` bounds the wait. The
    hook blocks the generation thread until a person decides, the turn is
    stopped, or the deadline passes (an auto-deny). A stopped turn's pending
    request is withdrawn on its behalf, so it leaves the queue and no person
    is named, and a decision that lands after the stop never runs the tool:
    an approval the stop overtakes is withdrawn after it, so the audit never
    says approved for a call that did not run.
    The request and its socket event carry the label of each argument and
    the call's class when the gate gives them.
    The hook keeps, in ``refused``, the tools it was not allowed to run in
    this turn: the chat's own web search, which asks for nothing when it
    sends the typed words alone, reads there that a search was refused.
    """
    takes_labels = _submit_takes_labels(manager)
    refused: set[str] = set()

    def _approval_hook(tool_name: str, arguments: dict, labels: dict | None = None,
                       effect: str | None = None) -> bool:
        """Block until a person decides, the turn stops, or the deadline."""
        shown = {str(k): str(v) for k, v in (labels or {}).items()}
        aid, event = manager.submit(
            conversation_id=conversation_id,
            tool_name=tool_name,
            arguments=arguments,
            **({"labels": shown, "effect": str(effect or "")} if takes_labels else {}),
        )
        pending = manager._pending.get(aid, None)
        emit(("tool_call_pending", {
            "approval_id": aid,
            "tool_name": tool_name,
            "arguments_summary": pending and pending.arguments_summary or "",
            "risk_level": pending and pending.risk_level or "low",
            # The values themselves, as the queue shows them: whole up to its
            # bound, every hidden character made visible, keyed by the names
            # as it shows them, with each value's own length and lines.
            "arguments": dict(pending.arguments) if pending is not None else {},
            "labels": _labels_as_shown(pending, arguments, shown, takes_labels),
            "effect": str(effect or ""),
            "sizes": dict(getattr(pending, "sizes", None) or {}) if pending is not None else {},
        }))
        _await_approval(event, turn.stop, timeout)
        status = manager.get_status(aid)
        # The stop is read once: the decision and the audit follow the same read.
        stopped = turn.stop.is_set()
        if stopped and status in (_ApprovalStatus.PENDING, _ApprovalStatus.APPROVED):
            withdraw = getattr(manager, "withdraw", None)
            if callable(withdraw):
                withdraw(aid, "turn_stopped")
            status = manager.get_status(aid)
        approved = (
            status is not None
            and status == _ApprovalStatus.APPROVED
            and not stopped
        )
        if not approved:
            refused.add(tool_name)
        emit(("tool_call_resolved", {
            "approval_id": aid,
            "tool_name": tool_name,
            "approved": approved,
        }))
        return approved

    _approval_hook.refused = refused
    return _approval_hook


async def _watch_disconnect(websocket, turn: ChatTurn) -> None:
    """Stop the turn as soon as its client disconnects.

    The client sends nothing after its request, so this reader consumes no
    client message: the only thing it can receive is the disconnect. It
    never sends, and it catches every exception, so cancelling it leaves
    nothing to retrieve.
    """
    try:
        while not turn.stop.is_set():
            message = await websocket.receive()
            if not isinstance(message, dict):
                return
            if message.get("type") == "websocket.disconnect":
                turn.stop.set()
                return
    except (Exception, asyncio.CancelledError):
        return


def _resolve_model_and_route(message: str, request: ChatRequest):
    """Resolve the model and perform routing.

    Priorite: force_model > preset > auto-routing.
    Passe les images pour detection de vision auto-routing.

    Returns:
        Tuple of (routing_result, error_message). error_message is None on success.
    """
    # 1. Model force dans la request
    force_model = request.model

    # 2. Resolution via preset
    if not force_model and request.preset and PRESET_AVAILABLE and preset_manager:
        try:
            p = preset_manager.get(request.preset)
            if p and p.model:
                force_model = p.model
        except Exception as e:
            logger.debug(f"Erreur resolution preset {request.preset}: {e}")

    # 3. Auto-detection par mots-cles du preset
    if (
        not force_model
        and request.use_presets
        and PRESET_AVAILABLE
        and preset_manager
    ):
        try:
            detected = preset_manager.find_by_keywords(message)
            if detected and detected.model:
                force_model = detected.model
        except Exception:
            pass

    # 4. Routage via analyzer + router
    if not ANALYZER_AVAILABLE or not ROUTER_AVAILABLE:
        return None, "Analyzer or Router not available"

    try:
        analysis = analyzer.analyze(message)
        # Pass the images and the message through for vision detection
        routing = model_router.route(
            analysis,
            force_model=force_model if force_model else None,
            images=request.images,
            message=message,
        )
        # Appliquer temperature forcee si specifiee
        if request.temperature is not None:
            routing.temperature = request.temperature
        # Make sure the images are part of the routing input
        if request.images and not routing.images:
            routing.images = request.images
        return routing, None
    except Exception as e:
        return None, f"Routing error: {e}"


def _in_its_project(request: ChatRequest, conversation_id: str) -> ChatRequest:
    """``request`` as its project's settings complete it: a turn that names neither a model nor a preset asks for the
    model its project names, when that model is installed. Unchanged otherwise, and whenever the projects cannot say."""
    if request.model or request.preset or _project_store is None:
        return request
    try:
        project_id = _project_store.get_project_for_conversation(conversation_id)
        project = _project_store.get_project(project_id) if project_id else None
        wished = str((project.settings or {}).get("default_model") or "").strip() if project else ""
        if not wished:
            return request
        if not model_router.is_model_available(wished):
            logger.warning("The model a project names is not installed; the turn is routed as any other")
            return request
        return request.model_copy(update={"model": wished})
    except Exception as exc:  # noqa: BLE001 - a turn never fails on its project's settings
        logger.warning("The project's model was not read (%s); the turn is routed as any other", type(exc).__name__)
        return request


def _turn_refusal() -> str | None:
    """Why a turn is refused before it runs because the store could not save it, or None.

    The conversation store is there and its field encryption refuses to
    write in clear (``encryption.field_refusal``: no key, no AES library, a
    key file gone or holding another key, a cipher that fails, a
    security.yaml that cannot say), or cannot be asked: the turn's rows would
    be refused after its answer, where nobody hears it. With no encryption
    module there is no refusal to say. Asked on a worker thread: building
    the manager may derive a key.
    """
    if not CONVERSATION_AVAILABLE or conversation_manager is None:
        return None
    try:
        from opti_oignon.encryption import field_refusal
    except ImportError:
        return None
    try:
        reason = field_refusal()
    except Exception as exc:  # noqa: BLE001 - a manager that cannot be built cannot seal the turn either
        return f"Not saved, so not run: the field encryption cannot be asked ({type(exc).__name__})"
    return f"Not saved, so not run: {reason}" if reason else None


async def _send_token(ws: WebSocket, token_type: str, content: str = "",
                      metadata: dict | None = None) -> bool:
    """Send a ChatToken via WebSocket. Returns False if connection is closed."""
    try:
        data = {"type": token_type, "content": content}
        if metadata:
            data["metadata"] = metadata
        await ws.send_json(_strict_frame(data))
        return True
    except Exception:
        return False


def _nothing_kept() -> bool:
    """The rule the drafts' own route keeps: in Bulbe, or where the mode cannot be read, nothing typed is written down."""
    try:
        from opti_oignon.security_mode import is_bulbe
        return is_bulbe()
    except Exception:  # noqa: BLE001 - an unknown mode writes nothing down
        return True


def _give_back(turn: ChatTurn, message: str, pasted) -> None:
    """The question of a turn that ended with nothing stored, back in its chat's message field: the page was closed or
    read again before the first word, or no model could answer. Never in Bulbe, where nothing typed is written down."""
    if turn.again or _stored_rows(turn) or not turn.conversation_id or conversation_manager is None:
        return
    try:
        if not _nothing_kept():
            conversation_manager.give_back(turn.conversation_id, message, pasted or ())
    except Exception as exc:  # noqa: BLE001 - a turn's end never fails on it
        logger.warning("a question left unanswered was not kept (%s)", type(exc).__name__)


async def _stream_response(
    websocket: WebSocket,
    conversation_id: str,
    message: str,
    request: ChatRequest,
    prior=None,
    again: bool = False,
) -> None:
    """Stream one chat turn: open it, run it, and always close it.

    The turn owns its stop and its results. Closing it sets its stop, so a
    generation still running after an abnormal exit is never left without
    one. When the socket can be read, a watcher stops the turn as soon as
    the client disconnects. A retry hands ``prior``, the stored turn it
    regenerates: the turn carries it, and the user turn is re-created with
    its origin and segments. It is never read from the request: a client
    does not declare who wrote a turn.
    """
    turn = _open_turn(conversation_id)
    turn.user_turn = prior
    turn.again = again
    watcher = None
    if callable(getattr(websocket, "receive", None)):
        watcher = asyncio.ensure_future(_watch_disconnect(websocket, turn))
    try:
        await _stream_turn(websocket, conversation_id, message, request, turn)
    finally:
        turn.stop.set()
        if watcher is not None:
            watcher.cancel()
        if again:
            # Harmless once settled: a turn that failed, or whose client left before ``done``, is settled here.
            await _settle_retry(turn, {})
        await asyncio.to_thread(_give_back, turn, message, getattr(request, "pasted", None))
        _close_turn(turn)


async def _stream_turn(
    websocket: WebSocket,
    conversation_id: str,
    message: str,
    request: ChatRequest,
    turn: ChatTurn,
) -> None:
    """Generate and stream the LLM response via WebSocket.

    Orchestre le routage, l'appel a l'executor, et l'envoi
    des tokens au client. Gere les modes think et web_search.
    """
    start_time = time.time()
    _last_send_time = start_time  # Track last WS send for keepalive

    # Check les prerequis
    if not EXECUTOR_AVAILABLE or executor is None:
        await _send_token(websocket, "error", "Executor module not available")
        return

    # The words as the user typed them, the files sent beside them, and the
    # stored turn a retry regenerates, when this turn is one.
    typed = message
    documents = [(d.filename, d.content) for d in getattr(request, "documents", None) or ()]
    prior = turn.user_turn
    if documents and _compose_user_turn is None:
        await _send_token(websocket, "error", "Attached files need the executor module")
        return

    # Routage: the files say what the turn is about as much as the words do.
    routing, routing_error = _resolve_model_and_route(
        _compose_user_turn(message, documents)[0] if documents else message,
        _in_its_project(request, conversation_id),
    )
    if routing_error or routing is None:
        await _send_token(websocket, "error", routing_error or "Routing failed")
        return

    # Activate quick sandbox mode if requested
    _qs_session = None
    _qs_active = False
    _qs_refusal = None
    if (
        QUICK_SANDBOX_AVAILABLE
        and _quick_sandbox_manager is not None
        and _tool_registry is not None
    ):
        # Determine if quick sandbox should be active for this request
        qs_requested = getattr(request, 'quick_sandbox', None)
        qs_enabled = (
            qs_requested is True
            or (qs_requested is None and _quick_sandbox_manager.enabled)
        )
        if qs_enabled and _quick_sandbox_manager.available:
            try:
                _bound_workspace_id = None
                if _get_workspace_bindings is not None and conversation_id:
                    try:
                        _bound_workspace_id = (
                            _get_workspace_bindings().get_sandbox_for(
                                conversation_id
                            )
                        )
                    except Exception:
                        _bound_workspace_id = None
                # Off the loop: making room may walk and remove a workspace.
                _qs_session = await asyncio.to_thread(
                    _quick_sandbox_manager.get_or_create_session,
                    request_id=conversation_id or None,
                    bound_sandbox_id=_bound_workspace_id,
                )
                _qs_active = True
                logger.info(
                    "Quick sandbox activated for conversation %s",
                    conversation_id,
                )
            except Exception as exc:
                logger.warning("Quick sandbox activation failed: %s", exc)
                _qs_session = None
                _qs_refusal = str(exc)

    # Detect chat coding agent activation
    _cc_active = False
    _cc_message = message  # possibly stripped of /code prefix
    if (
        CHAT_CODING_AVAILABLE
        and _chat_coding_manager is not None
    ):
        cc_requested = getattr(request, 'chat_coding', None)
        # Detect /code slash command, typed: a /code the user pasted is the
        # pasted text's, and starts nothing.
        _msg_stripped = message.strip()
        _code_prefix = False
        if _typed_command(message, _pasted_of(request), prior):
            _code_prefix = True
            _cc_message = _msg_stripped[5:].strip() or _msg_stripped

        cc_enabled = (
            cc_requested is True
            or _code_prefix
            or (cc_requested is None and _chat_coding_manager.enabled)
        )
        # The coding agent keeps one session, with its sandbox and history,
        # per conversation. A reply with no conversation has no session of
        # its own (every such reply would share one), so it runs as a plain
        # chat reply, as it does when the agent is unavailable.
        if cc_enabled and _chat_coding_manager.available and conversation_id:
            _cc_active = True
            # When Code Agent is ON, Quick Sandbox is implicitly disabled
            # (the coding session owns its own sandbox)
            _qs_active = False

    # Send the routing metadata
    await _send_token(websocket, "metadata", metadata={
        "conversation_id": conversation_id,
        "model": routing.model,
        "task_type": routing.task_type,
        "temperature": routing.temperature,
        "prompt_variant": routing.prompt_variant,
        "think": request.think or False,
        "web_search": request.web_search or False,
        # Raison de routage transparente
        "routing_reason": routing.routing_reason,
        # Vision routing
        "vision_routed": getattr(routing, "vision_routed", False),
        "has_images": bool(getattr(routing, "images", None)),
        # Quick sandbox status
        "quick_sandbox": _qs_active,
        # Why the sandbox asked for is not there: the tools that need one
        # refuse, and the page says so.
        **({"sandbox_refused": _qs_refusal} if _qs_refusal and not _cc_active else {}),
        # Chat coding agent status
        "chat_coding": _cc_active,
    })

    # Chat Coding Agent execution path
    # When active, replaces the normal generation flow entirely.
    # The coding agent runs plan -> implement -> test -> fix in the sandbox,
    # streaming CodingEvents via WebSocket, with full pipeline capabilities
    # (vision, tools, plugins, web search) at each LLM call.
    if _cc_active:
        await _stream_chat_coding(
            websocket=websocket,
            conversation_id=conversation_id,
            message=_cc_message,
            request=request,
            routing=routing,
            start_time=start_time,
            turn=turn,
            documents=documents,
            prior=prior,
        )
        return

    # Executer la generation dans un thread (l'executor est synchrone)
    full_response = ""
    thinking_content = ""
    error_occurred = False
    generation_done = threading.Event()
    chunks = []
    # The turn's step recorder queues its frames with the other events.
    if _pipeline_step is not None:
        turn.steps = _pipeline_step.StepRecorder(
            lambda md: chunks.append(("pipeline_step", md))
        )
    # Backpressure tracking for slow client detection
    _bp_dropped = 0
    _bp_slow_logged = 0
    _bp_last_consumer_time = time.time()

    # Determiner si on utilise l'AgenticExecutor
    use_agentic = (
        AGENTIC_EXECUTOR_AVAILABLE
        and _agentic_executor is not None
        and _agentic_executor.available
    )

    # PIP-06: resolve the requested execution pipeline up front so an
    # unknown id or a missing prerequisite refuses honestly instead of
    # silently falling through to the plain chat path. The chat-coding branch
    # above takes precedence by construction (it returns before this point).
    _exec_pipeline_obj = None
    if getattr(request, "exec_pipeline", None):
        if not EXEC_PIPELINES_AVAILABLE or get_pipeline_store is None:
            await _send_token(
                websocket, "error",
                "Execution pipelines module not available",
            )
            return
        if not use_agentic:
            await _send_token(
                websocket, "error",
                "Execution pipelines require the agentic executor",
            )
            return
        _exec_pipeline_obj = get_pipeline_store().get(request.exec_pipeline)
        if _exec_pipeline_obj is None:
            await _send_token(
                websocket, "error",
                f"Unknown execution pipeline: {request.exec_pipeline}",
            )
            return

    def _on_tool_call_callback(tool_call_result):
        """Callback emitting tool calls in real time."""
        chunks.append(("tool_call", tool_call_result))
        # Fire tool_call hooks so plugins can react
        # redact_sensitive=True applies per-plugin data redaction
        if PLUGIN_HOOKS_AVAILABLE and _hook_manager and _hook_manager.has_hooks("tool_call"):
            try:
                _hook_manager.execute(
                    "tool_call",
                    conversation_id=conversation_id,
                    model=routing.model if routing else None,
                    data={
                        "tool_name": getattr(tool_call_result, "tool_name", ""),
                        "arguments": getattr(tool_call_result, "arguments", {}),
                        "result": getattr(tool_call_result, "result", ""),
                        "success": getattr(tool_call_result, "success", True),
                    },
                    redact_sensitive=True,
                )
            except Exception as exc:
                logger.debug("tool_call hook dispatch failed: %s", exc)

    def _on_reasoning_step_callback(reasoning_step):
        """Callback emitting the reasoning steps."""
        chunks.append(("reasoning_step", reasoning_step))

    def _on_consensus_model_callback(model_response):
        """Callback to emit individual consensus responses."""
        chunks.append(("consensus_model_done", model_response))

    # EX-02: per-request tool-approval gate. Bound to this request and
    # passed into the executor call rather than mutated onto a shared singleton,
    # so overlapping Bulbe sessions cannot clobber or drop each other's gate.
    # Assigned in the Bulbe branch below; None in Daily, where the provenance
    # gate asks through the turn's own hook (turn.demand) when the network
    # policy says so.
    _approval_fn = None

    def _generate():
        """Generation thread: calls executor.execute() and collects chunks."""
        nonlocal full_response, error_occurred
        # A live turn pins the quick sandbox for the whole generation: the
        # workspace must survive long inferences between tool calls (the
        # inactivity timeout is a between-turns notion). The finally below
        # guarantees the release on every exit path.
        if _qs_active and _qs_session is not None:
            _qs_session.begin_turn()
        try:
            # Given in this thread, and seen from it alone.
            if _qs_active and _tool_registry is not None:
                _tool_registry.set_quick_sandbox_mode(True, session=_qs_session)
            # Retrieve the images from routing
            _images = getattr(routing, "images", None) or (request.images if request else None)

            # Status callback to capture vision delegation events
            # Also emit general status messages for intermediate feedback
            def _on_status(msg):
                # Always emit as generic status for StreamingIndicator
                chunks.append(("status", {"message": msg}))
                # Additionally tag vision-specific statuses
                # Only a status that starts an image analysis: one that
                # merely names vision (no model found, admission refused)
                # starts none.
                if isinstance(msg, str) and msg.startswith("Analyzing image"):
                    chunks.append(("vision_delegation", {
                        "status": "analyzing",
                        "message": msg,
                    }))

            if _exec_pipeline_obj is not None:
                # PIP-06: execution-pipeline run via the executor-backed
                # PipelineRunner (the seam, finished). The runner resets
                # and drives the agentic executor per step; the approval gate
                # (EX-02) is forwarded so Bulbe semantics hold per step.
                # The turn travels with the run: its stop is checked
                # between steps and reaches the step in progress.
                gen = get_pipeline_runner().execute(
                    pipeline=_exec_pipeline_obj,
                    message=_turn_message,
                    routing=routing,
                    conversation_id=conversation_id if conversation_id else None,
                    on_status=_on_status,
                    on_tool_call=_on_tool_call_callback,
                    on_reasoning_step=_on_reasoning_step_callback,
                    on_consensus_model=_on_consensus_model_callback,
                    approval_fn=_approval_fn,
                    run=turn,
                    # A model the user picked answers every step that names none.
                    keep_model=bool(getattr(request, "model", None)),
                )
            elif use_agentic:
                # Execution via AgenticExecutor, under this turn
                gen = _agentic_executor.execute(
                    message=_turn_message,
                    routing=routing,
                    conversation_id=conversation_id if conversation_id else None,
                    think=request.think if request.think is not None else None,
                    web_search=request.web_search if request.web_search is not None else None,
                    # Consensus multi-model
                    consensus=request.consensus if request.consensus is not None else None,
                    consensus_models=request.consensus_models,
                    consensus_strategy=request.consensus_strategy,
                    # Auto-correction
                    self_correct=request.self_correct if hasattr(request, 'self_correct') and request.self_correct is not None else None,
                    # Lot 5: opt-in tool-model optimization
                    optimize=getattr(request, 'optimize', None),
                    on_tool_call=_on_tool_call_callback,
                    on_reasoning_step=_on_reasoning_step_callback,
                    on_consensus_model=_on_consensus_model_callback,
                    # Pipe status for intermediate feedback
                    on_status=_on_status,
                    # EX-02: per-request tool-approval gate
                    approval_fn=_approval_fn,
                    run=turn,
                )
            else:
                # Execution classique via Executor: the words and the files
                # travel apart, the executor joins them as the claim says.
                # The context check stays as it was for an attached file.
                gen = executor.execute(
                    question=message,
                    routing=routing,
                    document=None,
                    refine=False,
                    on_status=_on_status,
                    conversation_id=conversation_id if conversation_id else None,
                    think=request.think if request.think else False,
                    web_search=request.web_search if request.web_search else False,
                    images=_images,
                    run=turn,
                    **({"documents": documents, "validate_context": False} if documents else {}),
                )
            _stopped_seen = False
            for chunk in gen:
                # Stopped while the sentences of a whole answer were asked for
                # (``answer_whole``), the turn ends as it would have.
                if turn.stop.is_set() and not turn.results.get("answer_whole"):
                    # The executors hold this turn's stop themselves. The
                    # runner is left at this chunk, so its open steps are
                    # closed here, before the cancellation.
                    _stopped_seen = True
                    _close_turn_steps(turn, "stop")
                    chunks.append(("cancel", None))
                    break
                if chunk:
                    # PIP-06: pipeline step-boundary tuples from the
                    # PipelineRunner. The steps travel as pipeline_step
                    # frames; the tuples are never relayed nor concatenated
                    # into the response text.
                    if isinstance(chunk, tuple) and len(chunk) == 3:
                        continue
                    # Distinguish thinking chunks from regular chunks
                    if isinstance(chunk, tuple) and len(chunk) == 2:
                        chunk_type, chunk_content = chunk
                        if chunk_type == "thinking":
                            chunks.append(("thinking", chunk_content))
                        elif chunk_type == "reasoning_step":
                            # A replay after the run: the live hook already
                            # queued this step, so it is dropped.
                            pass
                        elif chunk_type == "reasoning_done":
                            # Fin du raisonnement
                            chunks.append(("reasoning_done", chunk_content))
                        elif chunk_type == "consensus_model_done":
                            # A replay after the run: the live hook already
                            # queued this model, so it is dropped.
                            pass
                        elif chunk_type == "consensus_done":
                            # Fin du consensus
                            chunks.append(("consensus_done", chunk_content))
                        elif chunk_type == "correction_step":
                            # Etape d'auto-correction
                            chunks.append(("correction_step", chunk_content))
                        elif chunk_type == "correction_done":
                            # Fin de l'auto-correction
                            chunks.append(("correction_done", chunk_content))
                        else:
                            # An unknown kind is not reply text.
                            logger.warning(
                                "Dropped a stream tuple of unknown kind %r",
                                chunk_type,
                            )
                    else:
                        full_response += chunk
                        chunks.append(("chunk", chunk))

            # A stage that yields nothing returns on a stop: say so.
            if turn.stop.is_set() and not _stopped_seen and not turn.results.get("answer_whole"):
                _close_turn_steps(turn, "stop")
                chunks.append(("cancel", None))

            # Emit vision delegation completion if it occurred
            _vm = turn.results.get("vision_meta") or {}
            if _vm.get("delegated"):
                chunks.append(("vision_delegation", {
                    "status": "done",
                    "vision_model": _vm.get("vision_model", ""),
                    "description_length": _vm.get("description_length", 0),
                    "duration_ms": _vm.get("duration_ms", 0),
                }))

        except Exception as e:
            logger.error(f"Generation error: {e}")
            # The consumer returns at the error frame: close first.
            _close_turn_steps(turn, "error", str(e))
            chunks.append(("error", str(e)))
            error_occurred = True
        finally:
            if _qs_active and _tool_registry is not None:
                _tool_registry.set_quick_sandbox_mode(False)
            if _qs_active and _qs_session is not None:
                _qs_session.end_turn()
            # No done leaves while a step is open.
            if _close_turn_steps(turn, "error", "No end was reported"):
                logger.warning("A step of this reply reported no end; closed as failed")
            generation_done.set()

    # Fire pre_inference hooks before starting generation
    # redact_sensitive=True applies per-plugin data redaction
    if PLUGIN_HOOKS_AVAILABLE and _hook_manager and _hook_manager.has_hooks("pre_inference"):
        try:
            # The hooks are shown the files attached beside the words, as they
            # were shown them inside the message before the files travelled apart.
            _hook_data = {"message": message, "model": routing.model}
            if documents:
                _hook_data["documents"] = [{"filename": name, "content": text} for name, text in documents]
            pre_report = _hook_manager.execute(
                "pre_inference",
                conversation_id=conversation_id,
                model=routing.model,
                data=_hook_data,
                redact_sensitive=True,
            )
            # Allow hooks to modify the message (e.g. chain-of-thought-enforcer)
            if pre_report.final_data.get("message") and pre_report.final_data["message"] != message:
                message = pre_report.final_data["message"]
                logger.debug("pre_inference hooks modified message (conv=%s)", conversation_id[:8] if conversation_id else "?")
            # ... and the text of the files they were shown, each still a document.
            documents = _rewritten_documents(documents, pre_report.final_data.get("documents"))
        except Exception as exc:
            logger.warning("pre_inference hook dispatch failed: %s", exc)

    # The turn as the route composed it -- the words sent, typed or refined
    # by a hook, and the files after them -- rides the turn to every path
    # that saves it; a retry's stored turn is kept, or demoted if a hook
    # rewrote it. The paths that take one message are handed its text.
    if _user_turn is not None:
        turn.user_turn = (prior.rewritten(message) if prior is not None
                          else _user_turn(typed, message, documents, _pasted_of(request)))
    _turn_message = turn.user_turn.content if turn.user_turn is not None else message

    gen_thread = threading.Thread(target=_generate, daemon=True)

    # Every turn gets its way to ask the user about one tool call: the
    # approval hook, bound to this turn's stop, emitting its events through
    # the chunks. The provenance gate asks through it when the machine's
    # mode or the network policy says so. In Bulbe the same hook is also the
    # per-call gate (EX-02: bound to this request and passed into the
    # executor call above, never mutated onto the shared ToolExecutor
    # singleton, so overlapping Bulbe sessions cannot clobber or drop each
    # other's gate). A hook that cannot be set up leaves the turn with no way
    # to ask, and the gate then refuses every call that needs one.
    _turn_hook = None
    if TOOL_CALL_APPROVAL_AVAILABLE and _tool_call_approval is not None:
        try:
            from opti_oignon.tool_call_approval import DEFAULT_TIMEOUT_SECONDS

            _turn_hook = _make_approval_hook(
                _tool_call_approval, turn, conversation_id or "",
                chunks.append, DEFAULT_TIMEOUT_SECONDS + 2,
            )
        except Exception as exc:
            logger.warning("Failed to set up the turn's tool approval hook: %s", exc)
    turn.demand = _turn_hook
    turn.draft = lambda text, first: chunks.append(("draft", (text, first)))
    if SECURITY_POLICY_AVAILABLE and _get_security_policy is not None:
        try:
            approval_required = bool(getattr(_get_security_policy(), "tool_call_approval_required", False))
        except Exception as exc:
            # The gate reads the machine's mode itself, failing secure, and
            # asks through the turn's hook when the mode wants it.
            logger.warning("Security policy unreadable for this turn: %s", exc)
            approval_required = False
        if approval_required:
            _approval_fn = _turn_hook
            if _turn_hook is None:
                chunks.append(("status", {"message": (
                    "Tool approval is unavailable: every tool call of this turn is refused."
                )}))
                logger.warning("No tool approval hook in Bulbe: every tool call of this turn is refused")
            else:
                logger.info("Tool call approval gate armed (Bulbe mode)")

    gen_thread.start()

    # Streaming loop: sends chunks progressively
    sent_index = 0
    while not generation_done.is_set() or sent_index < len(chunks):
        # Backpressure -- detect slow client and drop oldest
        # non-critical events when the pending queue exceeds the limit.
        if len(chunks) - sent_index > _BP_MAX_SIZE:
            dropped_now = _trim_backlog(chunks, sent_index)
            _bp_dropped += dropped_now
            if dropped_now > 0:
                _bp_slow_logged += 1
                if _bp_slow_logged <= 5 or _bp_slow_logged % 20 == 0:
                    logger.warning(
                        "Backpressure: dropped %d non-critical events "
                        "(total dropped: %d, pending: %d/%d)",
                        dropped_now, _bp_dropped,
                        len(chunks) - sent_index, _BP_MAX_SIZE,
                    )

        # Idle timeout -- disconnect if consumer has not
        # progressed for longer than the configured timeout.
        if (
            not generation_done.is_set()
            and (time.time() - _bp_last_consumer_time) > _BP_IDLE_TIMEOUT
            and sent_index > 0  # only after at least one event consumed
        ):
            logger.warning(
                "Client idle timeout (%.0fs) -- disconnecting "
                "(conv=%s, dropped=%d)",
                _BP_IDLE_TIMEOUT,
                conversation_id[:8] if conversation_id else "?",
                _bp_dropped,
            )
            turn.stop.set()
            await _await_until(generation_done.is_set, 5.0)
            return

        # Send les chunks en attente
        while sent_index < len(chunks):
            event_type, content = chunks[sent_index]
            sent_index += 1
            _bp_last_consumer_time = time.time()

            if event_type == "chunk":
                alive = await _send_token(websocket, "token", content)
                _last_send_time = time.time()
                if not alive:
                    turn.stop.set()
                    await _await_until(generation_done.is_set, 5.0)
                    return
            elif event_type == "thinking":
                # Send the thinking content over the WebSocket
                thinking_content += content
                alive = await _send_token(websocket, "thinking", content)
                if not alive:
                    turn.stop.set()
                    await _await_until(generation_done.is_set, 5.0)
                    return
            elif event_type == "draft":
                # Words of an answer that comes whole once it is written: shown until then, and part of nothing.
                await _send_token(websocket, "draft", content[0], metadata={"start": content[1]})
            elif event_type == "cancel":
                await _send_token(websocket, "token", "\n\n[Generation cancelled]")
                break
            elif event_type == "tool_call":
                # Emettre les appels d'outils en temps reel
                tc = content  # content est un ToolCallResult ici
                if tc is not None:
                    await _send_token(websocket, "tool_call", "", metadata={
                        "tool_name": tc.tool_name,
                        "arguments": tc.arguments if hasattr(tc, 'arguments') else {},
                        "status": "complete" if tc.success else "error",
                        "result_preview": tc.result[:500] if hasattr(tc, 'result') and tc.result else "",
                        "execution_time": tc.execution_time if hasattr(tc, 'execution_time') else 0,
                        "success": tc.success if hasattr(tc, 'success') else True,
                        "reasoning": tc.reasoning if hasattr(tc, 'reasoning') else "",
                    })
            elif event_type == "reasoning_step":
                # Emettre les etapes de raisonnement
                step = content
                if step is not None:
                    await _send_token(websocket, "reasoning_step", "", metadata={
                        "step_number": step.step_number if hasattr(step, 'step_number') else 0,
                        "title": step.title if hasattr(step, 'title') else "",
                        "content": step.content[:1000] if hasattr(step, 'content') and step.content else "",
                        "duration_ms": step.duration_ms if hasattr(step, 'duration_ms') else 0,
                    })
            elif event_type == "reasoning_done":
                # Emit the end of the reasoning
                reasoning_result = content
                if reasoning_result is not None:
                    await _send_token(websocket, "reasoning_done", "", metadata={
                        "strategy": reasoning_result.strategy if hasattr(reasoning_result, 'strategy') else "",
                        "steps_count": len(reasoning_result.steps) if hasattr(reasoning_result, 'steps') else 0,
                        "confidence": reasoning_result.confidence if hasattr(reasoning_result, 'confidence') else 0,
                        "total_duration_ms": reasoning_result.total_duration_ms if hasattr(reasoning_result, 'total_duration_ms') else 0,
                    })
            elif event_type == "consensus_model_done":
                # Emit an individual model response
                model_resp = content
                if model_resp is not None:
                    await _send_token(websocket, "consensus_model_done", "", metadata={
                        "model": model_resp.model if hasattr(model_resp, 'model') else "",
                        "content": model_resp.content[:2000] if hasattr(model_resp, 'content') and model_resp.content else "",
                        "duration_ms": model_resp.duration_ms if hasattr(model_resp, 'duration_ms') else 0,
                        "success": model_resp.success if hasattr(model_resp, 'success') else False,
                        "error": model_resp.error if hasattr(model_resp, 'error') else "",
                        "quality_tier": model_resp.quality_tier if hasattr(model_resp, 'quality_tier') else "medium",
                    })
            elif event_type == "consensus_done":
                # Emit the final consensus result
                consensus_result = content
                if consensus_result is not None:
                    await _send_token(websocket, "consensus_done", "", metadata={
                        "strategy": consensus_result.strategy if hasattr(consensus_result, 'strategy') else "",
                        "selected_model": consensus_result.selected_model if hasattr(consensus_result, 'selected_model') else "",
                        "confidence": consensus_result.confidence if hasattr(consensus_result, 'confidence') else 0,
                        "total_duration_ms": consensus_result.total_duration_ms if hasattr(consensus_result, 'total_duration_ms') else 0,
                        "average_agreement": consensus_result.comparison.average_agreement if hasattr(consensus_result, 'comparison') and consensus_result.comparison else 0,
                        "models_count": len(consensus_result.individual_responses) if hasattr(consensus_result, 'individual_responses') else 0,
                    })
            elif event_type == "correction_step":
                # Emettre une etape d'auto-correction
                step_info = content
                if step_info is not None:
                    await _send_token(websocket, "correction_step", "", metadata=step_info)
            elif event_type == "correction_done":
                # Emettre le result final d'auto-correction
                correction_result = content
                if correction_result is not None:
                    await _send_token(websocket, "correction_done", "", metadata={
                        "was_corrected": correction_result.was_corrected if hasattr(correction_result, 'was_corrected') else False,
                        "iterations_performed": correction_result.iterations_performed if hasattr(correction_result, 'iterations_performed') else 0,
                        "compliance_before": correction_result.compliance_before if hasattr(correction_result, 'compliance_before') else 1.0,
                        "compliance_after": correction_result.compliance_after if hasattr(correction_result, 'compliance_after') else 1.0,
                        "quality_before": correction_result.quality_before if hasattr(correction_result, 'quality_before') else 1.0,
                        "quality_after": correction_result.quality_after if hasattr(correction_result, 'quality_after') else 1.0,
                        "total_duration_ms": correction_result.total_duration_ms if hasattr(correction_result, 'total_duration_ms') else 0,
                    })
            elif event_type == "status":
                # Emit intermediate status for StreamingIndicator
                if isinstance(content, dict):
                    await _send_token(websocket, "status", "", metadata=content)
            elif event_type == "vision_delegation":
                # Emit vision delegation status (analyzing / done)
                if isinstance(content, dict):
                    await _send_token(websocket, "vision_delegation", "", metadata=content)
            elif event_type == "tool_call_pending":
                # Tool call awaiting human approval (Bulbe mode)
                if isinstance(content, dict):
                    await _send_token(websocket, "tool_call_pending", "", metadata=content)
            elif event_type == "tool_call_resolved":
                # Tool call approval resolved (approved/denied/timeout)
                if isinstance(content, dict):
                    await _send_token(websocket, "tool_call_resolved", "", metadata=content)
            elif event_type == "pipeline_step":
                # One step's state, from the turn's recorder
                if isinstance(content, dict):
                    await _send_token(websocket, "pipeline_step", "", metadata=content)
            elif event_type == "error":
                await _send_token(websocket, "error", content)
                return

        # Wait briefly before rechecking.
        # SSE-05: poll without blocking the asyncio event loop. The
        # generation runs on a daemon thread and signals via generation_done;
        # awaiting asyncio.sleep yields to the loop instead of blocking it on a
        # threading.Event (the sibling _stream_chat_coding loop already does this).
        if not generation_done.is_set():
            await asyncio.sleep(0.05)

            # Keepalive: send ping every 10s during long inferences
            # to prevent WebSocket timeout (1006). This happens when
            # search + think + opti are combined and take 30+ seconds.
            elapsed_since_last = time.time() - _last_send_time
            if elapsed_since_last > 10.0:
                try:
                    await websocket.send_json(_strict_frame({"type": "ping", "timestamp": time.time()}))
                    _last_send_time = time.time()
                    # SSE-04: a successful keepalive ping proves the client
                    # socket is still draining, so refresh the consumer timer too.
                    # Without this, the idle-timeout below would mistake a slow
                    # producer (long tool/search/think phase, no events) for a
                    # slow client and cancel a legitimate long generation.
                    _bp_last_consumer_time = time.time()
                except Exception:
                    turn.stop.set()
                    return

    # Wait for the generation thread to end, without holding the loop
    await _await_until(lambda: not gen_thread.is_alive(), 10.0)

    # Calculer la duration
    duration_ms = int((time.time() - start_time) * 1000)

    # Emit code verification results: this turn's own
    _verification_results = turn.results.get("verification_results") or []

    for vr in _verification_results:
        await _send_token(websocket, "verification", "", metadata={
            "status": vr.status,
            "iterations": vr.iterations,
            "language": vr.language,
            "errors": vr.errors_encountered[:3],
            "fixes": vr.fixes_applied[:3],
            "execution_output": vr.execution_output[:500] if vr.execution_output else "",
        })

    # Fire post_inference hooks -- plugins can annotate/modify the response
    # redact_sensitive=True applies per-plugin data redaction. A stopped
    # partial reply is neither annotated nor extended.
    plugin_annotations: list[dict] = []
    plugin_text: dict | None = None
    if (
        PLUGIN_HOOKS_AVAILABLE
        and _hook_manager
        and not turn.stop.is_set()
        and _hook_manager.has_hooks("post_inference")
    ):
        try:
            post_report = await asyncio.to_thread(
                _hook_manager.execute,
                "post_inference",
                conversation_id=conversation_id,
                model=routing.model,
                data={
                    "response": full_response,
                    "message": message,
                    "model": routing.model,
                    "duration_ms": duration_ms,
                },
                redact_sensitive=True,
            )
            # The answer as the plugins changed it, kept beside the model's words.
            plugin_text = _plugin_answers.text_of(post_report, full_response) if _plugin_answers is not None else None
            # Collect plugin annotations (e.g. auto-tldr)
            for result in post_report.results:
                if result.success and result.modified_data:
                    ann = result.modified_data.get("annotation")
                    if ann:
                        plugin_annotations.append({
                            "plugin": result.plugin_name,
                            "data": ann,
                        })
                    # Allow plugins to append text to response
                    suffix = result.modified_data.get("response_suffix")
                    if suffix and isinstance(suffix, str):
                        full_response += suffix
            if post_report.failed > 0:
                logger.warning(
                    "post_inference: %d/%d hooks failed",
                    post_report.failed, post_report.total_hooks,
                )
        except Exception as exc:
            logger.warning("post_inference hook dispatch failed: %s", exc)

    # Send le message "done"
    done_metadata = {
        "conversation_id": conversation_id,
        "model": routing.model,
        "duration_ms": duration_ms,
        "cancelled": turn.stop.is_set(),
        # Routing reason in the done payload as well
        "routing_reason": routing.routing_reason,
    }
    # Include backpressure stats if any events were dropped
    if _bp_dropped > 0:
        done_metadata["backpressure"] = {
            "events_dropped": _bp_dropped,
            "slow_warnings": _bp_slow_logged,
        }
    # Include vision delegation info in done metadata
    _final_vision_meta = turn.results.get("vision_meta") or {}
    if _final_vision_meta.get("delegated"):
        done_metadata["vision_delegation"] = {
            "vision_model": _final_vision_meta.get("vision_model", ""),
            "description_length": _final_vision_meta.get("description_length", 0),
            "duration_ms": _final_vision_meta.get("duration_ms", 0),
        }
    if thinking_content:
        done_metadata["thinking"] = thinking_content
    # PIP-06: record which execution pipeline ran, if any
    if _exec_pipeline_obj is not None:
        done_metadata["exec_pipeline"] = _exec_pipeline_obj.id
        # Its steps as they ended, with what each wrote: a step can be read
        # under the answer.
        if turn.results.get("pipeline_run"):
            done_metadata["pipeline_run"] = turn.results["pipeline_run"]
    # The last state of every step the reply emitted, when it emitted one
    if _pipeline_step is not None:
        _steps_summary = _pipeline_step.emit(turn.steps, "summary")
        if _steps_summary:
            done_metadata["steps"] = _steps_summary
    # What the turn kept of its project's context (closed forms, never a
    # name), said again under the answer: on every path that had a project.
    if turn.results.get("project_context"):
        done_metadata["project_context"] = turn.results["project_context"]
    # The pages of the turn's web search, by the numbers the answer cites.
    _pages = turn.results.get("web_sources") or turn.results.get("run_web_sources")
    if _pages:
        done_metadata["web_sources"] = _pages
    # What it quotes of its project's files, found again in its passages.
    if turn.results.get("quotations"):
        done_metadata["quotations"] = turn.results["quotations"]
    # Add the agentic information: this turn's own results
    if use_agentic and _agentic_executor is not None:
        done_metadata["pipeline"] = turn.results.get("pipeline") or PIPELINE_DIRECT
        done_metadata["tool_calls_count"] = len(turn.results.get("tool_calls") or [])
        done_metadata["verifications_count"] = len(turn.results.get("verification_results") or [])
        # Add the reasoning information
        rr = turn.results.get("reasoning_result")
        if rr is not None:
            done_metadata["reasoning"] = {
                "strategy": rr.strategy,
                "steps_count": len(rr.steps),
                "confidence": rr.confidence,
                "total_duration_ms": rr.total_duration_ms,
            }
        # Add the self-correction information
        cr = turn.results.get("correction_result")
        if cr is not None:
            done_metadata["correction"] = {
                "was_corrected": cr.was_corrected,
                "iterations_performed": cr.iterations_performed,
                "compliance_before": cr.compliance_before,
                "compliance_after": cr.compliance_after,
                "quality_before": cr.quality_before,
                "quality_after": cr.quality_after,
                "total_duration_ms": cr.total_duration_ms,
            }
    # Include plugin annotations if any
    if plugin_annotations:
        done_metadata["plugin_annotations"] = plugin_annotations
    if plugin_text:
        done_metadata[_plugin_answers.KEY] = plugin_text
        rows = _stored_rows(turn)
        if rows and conversation_manager is not None:
            try:
                await asyncio.to_thread(conversation_manager.keep_with_answer, conversation_id, rows[-1],
                                        _plugin_answers.KEY, plugin_text)
            except Exception as exc:  # noqa: BLE001 - the answer is saved; the plugins' text is shown this once
                logger.warning("the plugins' text could not be kept with its answer: %s", type(exc).__name__)
    # Include quick sandbox metadata if sandbox was used
    if _qs_active and _qs_session is not None:
        sandbox_files = _qs_session.get_sandbox_files()
        done_metadata["sandbox_active"] = True
        # The servable id: the adopted workspace id when bound, the
        # session's own id otherwise. The files/preview/approve routes
        # are keyed by this id, not by the conversation-keyed one.
        done_metadata["sandbox_session_id"] = _qs_session.effective_sandbox_id
        done_metadata["sandbox_files"] = sandbox_files
        done_metadata["sandbox_files_created"] = _qs_session.files_created
    await _settle_retry(turn, done_metadata)
    _refine_title(conversation_id)
    await _send_token(websocket, "done", full_response, metadata=done_metadata)

    # Nettoyage
    # EX-02: the approval gate was request-scoped (passed into the
    # executor call), so there is no shared singleton attribute to reset here.


# ---------------------------------------------------------------------------
# Chat Coding Agent -- rich LLM callback + streaming
# ---------------------------------------------------------------------------

def _build_rich_llm_callback(
    routing,
    conversation_id: str,
    turn: ChatTurn | None = None,
):
    """Build a rich LLM callback that wraps the full chat pipeline.

    With a turn, each executor call carries that turn as its run and the
    read stops as soon as the turn is stopped; without one, the callback
    belongs to no turn (the session keeps it as its default).

    The returned callback gives the coding agent access to:
    - Vision delegation: images analyzed by vision-capable model
    - Web search: search and inject documentation
    - Tool calls: all registered tools via agentic executor
    - Plugin hooks: pre/post inference
    - Full conversation context (already in the messages array)

    Signature: (messages, model, LLMCallContext) -> LLMCallResult
    """
    def _rich_callback(
        messages: list[dict[str, str]],
        model: str,
        context: "LLMCallContext",
    ) -> "LLMCallResult":
        """Rich LLM callback wrapping the full pipeline."""
        if LLMCallResult is None:
            return None  # type: ignore

        result = LLMCallResult()
        _images = context.images if context else None

        # 1. Vision delegation: process images before LLM call
        user_msg = messages[-1]["content"] if messages else ""
        try:
            from opti_oignon.vision_pipeline import (
                vision_pipeline as _vp,
            )
            if _vp is not None and _images:
                user_msg_new, _images, vmeta = _vp.process(
                    message=user_msg,
                    images=_images,
                    current_model=model,
                    on_status=lambda s: logger.debug("Vision: %s", s),
                )
                if user_msg_new != user_msg:
                    messages = list(messages)
                    messages[-1] = {"role": "user", "content": user_msg_new}
                    user_msg = user_msg_new
                result.vision_meta = vmeta
        except ImportError:
            pass
        except Exception as exc:
            logger.debug("Vision in coding agent: %s", exc)

        # SR-02: the coding-agent path had a dead web-search block here
        # that imported and called a search-augmentation helper defined nowhere
        # in the codebase (and a flag that is not exported), so the import always
        # raised ImportError and the block never ran. Removed. The live
        # web_search path is in executor.py (web_search_engine), used by the
        # standard chat pipeline.

        # 3. Plugin pre_inference hooks
        plugin_annotations: list[dict] = []
        if PLUGIN_HOOKS_AVAILABLE and _hook_manager:
            try:
                if _hook_manager.has_hooks("pre_inference"):
                    # The phase prompt holds the turn's words and files: a
                    # plugin without the permission is shown neither.
                    _hook_manager.execute(
                        "pre_inference",
                        conversation_id=conversation_id,
                        model=model,
                        data={"message": user_msg, "model": model},
                        redact_sensitive=True,
                    )
            except Exception as exc:
                logger.debug("pre_inference in coding: %s", exc)

        # 4. LLM call via executor with coding system prompt as suffix.
        # We use the standard executor (not agentic) because:
        # - The coding agent handles its own tool calls to the sandbox
        # - Agentic tool routing would conflict with sandbox routing
        # - executor.execute() natively handles vision delegation + images
        # The coding phase instructions (system prompt) are passed as suffix.
        full_text = ""
        tool_calls_meta: list[dict] = []

        # Extract coding system prompt from messages[0] (injected by
        # ChatCodingSession._build_conversation_messages)
        coding_system = ""
        if messages and messages[0].get("role") == "system":
            coding_system = messages[0]["content"]

        try:
            gen = executor.execute(
                question=user_msg,
                routing=routing,
                conversation_id=conversation_id,
                think=context.think if context else False,
                web_search=False,  # already handled above
                images=_images,
                system_prompt_suffix=coding_system,
                **({"run": turn} if turn is not None else {}),
            )
            for chunk in gen:
                if turn is not None and turn.stop.is_set():
                    # A stopped call is never drained.
                    break
                if isinstance(chunk, tuple):
                    if chunk[0] == "thinking":
                        result.thinking += chunk[1]
                elif isinstance(chunk, str):
                    full_text += chunk
        except Exception as exc:
            logger.warning("LLM call in coding agent: %s", exc)
            result.error = str(exc)

        result.text = full_text
        result.tool_calls = tool_calls_meta
        # The request the executor composed and sent, as it reported it to
        # the run: the coding agent's answer carries it, the agent's own
        # messages being only what this call was handed.
        reported = turn.results.get("context_label") if turn is not None else None
        if reported is not None:
            result.context_label = reported

        # 5. Plugin post_inference hooks
        # redact_sensitive=True applies per-plugin data redaction
        if PLUGIN_HOOKS_AVAILABLE and _hook_manager:
            try:
                if _hook_manager.has_hooks("post_inference"):
                    post_report = _hook_manager.execute(
                        "post_inference",
                        conversation_id=conversation_id,
                        model=model,
                        data={
                            "response": full_text,
                            "message": user_msg,
                            "model": model,
                        },
                        redact_sensitive=True,
                    )
                    for pr in post_report.results:
                        if pr.success and pr.modified_data:
                            ann = pr.modified_data.get("annotation")
                            if ann:
                                plugin_annotations.append({
                                    "plugin": pr.plugin_name,
                                    "data": ann,
                                })
                            suffix = pr.modified_data.get("response_suffix")
                            if suffix and isinstance(suffix, str):
                                result.text += suffix
            except Exception as exc:
                logger.debug("post_inference in coding: %s", exc)

        result.plugin_annotations = plugin_annotations
        return result

    return _rich_callback


async def _stream_chat_coding(
    websocket: WebSocket,
    conversation_id: str,
    message: str,
    request: "ChatRequest",
    routing,
    start_time: float,
    turn: ChatTurn,
    documents: list[tuple[str, str]] = (),
    prior=None,
) -> None:
    """Execute the chat coding agent and stream CodingEvents via WebSocket.

    Replaces the normal generation flow when chat_coding is active.
    The coding agent runs plan -> implement -> test -> fix in its sandbox,
    with full pipeline capabilities at each LLM call. The turn's stop
    reaches the agent between phases and before each model call.
    """
    import asyncio

    if _chat_coding_manager is None:
        await _send_token(websocket, "error", "Chat coding agent not available")
        return

    # The session keeps a callback that belongs to no turn; this turn's
    # calls go through its own callback, which carries the turn.
    default_callback = _build_rich_llm_callback(
        routing=routing,
        conversation_id=conversation_id,
    )
    rich_callback = _build_rich_llm_callback(
        routing=routing,
        conversation_id=conversation_id,
        turn=turn,
    )

    # Get or create a coding session for this conversation
    try:
        session = _chat_coding_manager.get_or_create_session(
            conversation_id=conversation_id,
            llm_call=default_callback,
        )
    except RuntimeError as exc:
        await _send_token(websocket, "error", str(exc))
        return

    logger.info(
        "Chat coding active for conv %s (session=%s, turn=%d)",
        conversation_id[:8], session.session_id, session.turn_count + 1,
    )

    # Parse directives from the words typed, never from a file. A retry sends
    # the stored turn again as it was, and reads its directives from the
    # words the user typed in it.
    # A directive is an order: a turn with pasted text in its words gives
    # none, its words read whole. The session is handed directives that set
    # nothing, never None: handed None, it reads them itself from the whole
    # task, pasted words and files included.
    if _parse_coding_directives and prior is None and _pasted_of(request):
        directives = _parse_coding_directives("")
        directives.raw_message = message
    else:
        directives = (
            _parse_coding_directives(message if prior is None else _typed_words(prior))
            if _parse_coding_directives else None
        )
    if prior is not None:
        turn.user_turn = prior
        task = prior.content
    else:
        words = directives.cleaned_message if directives else message
        # The turn as the route composed it: the words, cleared of
        # directives, and the files after them. The session saves the turn
        # by it, and the agent's model calls carry it on the turn.
        if _user_turn is not None:
            # A /code prefix or directives cleared from the words move what
            # they leave: pasted ranges, measured on the message as sent, no
            # longer point at it, and the words are then held pasted, whole.
            pasted = _pasted_of(request)
            if pasted and words != getattr(request, "message", words):
                pasted = [[0, len(words)]] if words else []
            turn.user_turn = _user_turn(words, words, documents, pasted)
        task = turn.user_turn.content if turn.user_turn is not None else words
    # Every phase that reads the directives' message reads the whole turn,
    # files included.
    if directives is not None:
        directives.raw_message = task

    # Run the coding pipeline in a thread (LLM calls are synchronous)
    events: list = []
    execution_done = threading.Event()
    final_result: dict = {}

    def _whole(gen):
        # What the session returns names the rows its save wrote.
        ended = yield from gen
        if isinstance(ended, dict) and ended.get("stored_rows"):
            turn.results["stored_rows"] = ended["stored_rows"]

    def _run_coding():
        nonlocal final_result
        try:
            gen = session.execute_task(
                message=task,
                model=routing.model,
                directives=directives,
                images=request.images if request else None,
                web_search=bool(request.web_search) if request else False,
                think=bool(request.think) if request else False,
                should_stop=turn.stop.is_set,
                llm_call=rich_callback,
                user_turn=turn.user_turn,
            )
            for event in _whole(gen):
                events.append(event)
                # Capture final result from coding_done event
                if event.event_type == "coding_done":
                    final_result = event.data or {}
        except Exception as exc:
            if CodingEvent is not None:
                events.append(CodingEvent(
                    event_type="coding_error",
                    content=str(exc),
                ))
            logger.error("Chat coding error: %s", exc)
        finally:
            execution_done.set()

    coding_thread = threading.Thread(target=_run_coding, daemon=True)
    coding_thread.start()

    # Stream events to WebSocket as they arrive
    sent_index = 0
    _last_send_time = time.time()
    full_response_text = ""

    while not execution_done.is_set() or sent_index < len(events):
        while sent_index < len(events):
            event = events[sent_index]
            sent_index += 1

            event_type = event.event_type
            metadata = dict(event.data) if event.data else {}
            metadata["event_content"] = event.content

            if event_type == "coding_done":
                full_response_text = event.content
            elif event_type == "coding_error":
                await _send_token(websocket, "error", event.content)
                turn.stop.set()
                await _await_until(execution_done.is_set, 5.0)
                return

            alive = await _send_token(
                websocket, event_type, event.content, metadata=metadata
            )
            _last_send_time = time.time()
            if not alive:
                turn.stop.set()
                await _await_until(execution_done.is_set, 5.0)
                return

        if not execution_done.is_set():
            await asyncio.sleep(_ROUTE_POLL_S)
            if time.time() - _last_send_time > 10.0:
                try:
                    await websocket.send_json(_strict_frame({
                        "type": "ping", "timestamp": time.time()
                    }))
                    _last_send_time = time.time()
                except Exception:
                    turn.stop.set()
                    await _await_until(execution_done.is_set, 5.0)
                    return

    await _await_until(lambda: not coding_thread.is_alive(), 10.0)

    # Send "done" with sandbox metadata
    duration_ms = int((time.time() - start_time) * 1000)
    sandbox_files = session.get_sandbox_files_for_ui()

    done_metadata = {
        "conversation_id": conversation_id,
        "model": routing.model,
        "duration_ms": duration_ms,
        "cancelled": turn.stop.is_set(),
        "routing_reason": routing.routing_reason,
        "chat_coding": True,
        "coding_result": final_result,
        "sandbox_active": True,
        "sandbox_session_id": session.session_id,
        "sandbox_files": sandbox_files,
        "sandbox_files_created": list(session.sandbox_state.files),
        # This turn's own figures, from its coding_done: a later turn of the
        # conversation may already be running on the session.
        "turn_count": final_result.get("turn"),
    }

    if final_result.get("vision_meta"):
        done_metadata["vision_delegation"] = final_result["vision_meta"]
    if final_result.get("plugin_annotations"):
        done_metadata["plugin_annotations"] = final_result["plugin_annotations"]

    await _settle_retry(turn, done_metadata)
    _refine_title(conversation_id)
    await _send_token(
        websocket, "done", full_response_text, metadata=done_metadata
    )


# ---------------------------------------------------------------------------
# WebSocket: /api/chat/stream
# ---------------------------------------------------------------------------

@router.websocket("/stream")
async def chat_stream(websocket: WebSocket) -> None:
    """WebSocket endpoint for chat streaming.

    Authenticates before processing.
    """
    await websocket.accept()

    # Audit fix: authenticate WebSocket connection
    try:
        from .routes_auth import authenticate_websocket
        user = await authenticate_websocket(websocket)
        if user is None:
            await _send_token(websocket, "error", "Authentication required")
            await websocket.close(code=4001)
            return
    except Exception:
        await _send_token(websocket, "error", "Authentication failed")
        await websocket.close(code=4001)
        return

    # Emergency-stop admission guard -- refused, not hung
    if _emergency_stop is not None and _emergency_stop.is_stopped():
        await _send_token(
            websocket, "error", _emergency_stop.refusal_payload()["message"]
        )
        await websocket.close()
        return

    # The store's field encryption refusing to write in clear: said, not answered unsaved
    refused = await asyncio.to_thread(_turn_refusal)
    if refused:
        await _send_token(websocket, "error", refused)
        await websocket.close()
        return

    try:
        # Receive request from client
        raw_data = await websocket.receive_json()

        # Validate request
        try:
            request = ChatRequest(**raw_data)
        except (ValidationError, TypeError) as e:
            await _send_token(websocket, "error", f"Invalid request: {e}")
            await websocket.close()
            return

        # Attached files are held to config/chat.yaml before anything runs
        # or is written; files with no typed words still make a turn.
        documents = [(d.filename, d.content) for d in request.documents or ()]
        refusal = _attachment_refusal(documents) or _pasted_refusal(request.message, request.pasted)
        if refusal:
            await _send_token(websocket, "error", f"Invalid request: {refusal}")
            await websocket.close()
            return

        if not request.message.strip() and not any(text for _name, text in documents):
            await _send_token(websocket, "error", "Empty message")
            await websocket.close()
            return

        # Creer ou valider la conversation
        conversation_id = request.conversation_id or ""

        if not conversation_id and CONVERSATION_AVAILABLE and conversation_manager:
            try:
                # No title: the store titles it from the typed words of its first turn.
                conv = conversation_manager.create_conversation()
                conversation_id = conv.id
            except Exception as e:
                logger.error(f"Erreur creation conversation: {e}")
                conversation_id = ""
        elif conversation_id and CONVERSATION_AVAILABLE and conversation_manager:
            # Check que la conversation existe
            conv = conversation_manager.get_conversation(conversation_id)
            if conv is None:
                await _send_token(
                    websocket, "error",
                    f"Conversation not found: {conversation_id}"
                )
                await websocket.close()
                return

        # Lancer le streaming
        await _stream_response(websocket, conversation_id, request.message, request)

    except WebSocketDisconnect:
        logger.debug("Client WebSocket disconnected")
    except json.JSONDecodeError:
        try:
            await _send_token(websocket, "error", "Invalid JSON")
            await websocket.close(code=WS_CLOSE_INVALID_DATA)
        except Exception:
            pass
    except Exception as e:
        logger.error(f"Erreur WebSocket stream: {e}")
        try:
            await _send_token(websocket, "error", str(e))
            await websocket.close(code=WS_CLOSE_INTERNAL_ERROR)
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


def _stored_user_turn(conversation_id: str, content: str):
    """The last user turn as it was saved, its origin and segments with it.

    Read through the store's origin read, and judged by the store's own
    grammar. A turn whose labels lie outside it, or whose text is not
    ``content``, comes back as legacy: a retry never makes a turn more
    trusted than it was, and never re-creates one the store would refuse.
    """
    try:
        turns = conversation_manager.get_mirror_messages(conversation_id)
    except Exception as exc:
        logger.warning("the stored turn's origin is unreadable: %s", exc)
        turns = []
    stored = next((t for t in reversed(turns) if t.get("role") == "user"), None)
    if stored is None or stored.get("content") != content or _origin_defect is None:
        return UserTurn(content, "legacy")
    origin, segments = stored.get("origin"), stored.get("segments")
    if _origin_defect("user", origin, segments, len(content)) is not None:
        return UserTurn(content, "legacy")
    return UserTurn(content, origin, tuple(tuple(s) for s in segments))


def _typed_words(claim) -> str:
    """The words of a stored turn that its user typed: its first part, when that part is typed.

    A stored turn with pasted text among its words -- a document part in the
    run of parts that starts it -- has no words of the user's alone: none.
    Nor has a hook's rewrite (refined): a fresh turn reads its directives
    before the hooks run.
    """
    if not claim.segments:
        return claim.content if claim.origin == "typed" else ""
    end = 0
    for start, stop, label in claim.segments:
        if start != end:
            break
        if label == "document":
            return ""
        end = stop
    start, stop, label = claim.segments[0]
    return claim.content[start:stop] if start == 0 and label == "typed" else ""


def _typed_command(message: str, pasted, prior=None, command: str = "/code") -> bool:
    """Whether ``message`` starts with ``command`` as the user typed it.

    Stripped, the message is the command alone or the command and a space,
    and no pasted range covers a character of it; on a retry, which sends no
    ranges, every character of it lies in a part the stored turn (``prior``)
    says its user typed. A command pasted is the pasted text's, and starts
    nothing; nor does one a hook wrote, since a fresh turn reads the command
    before the hooks run.
    """
    stripped = message.strip()
    if stripped != command and not stripped.startswith(command + " "):
        return False
    lead = len(message) - len(message.lstrip())
    end = lead + len(command)
    if prior is not None:
        return _typed_at(prior, lead, end)
    return not any(start < end and stop > lead for start, stop in pasted)


def _typed_at(claim, start: int, stop: int) -> bool:
    """Whether every character of a stored turn from ``start`` to ``stop`` lies in a part its user typed.

    A turn saved without parts is its origin's: a legacy one is no one's, and
    a hook's rewrite (refined) is not the user's typing.
    """
    if not claim.segments:
        return claim.origin == "typed"
    return all(any(begin <= at < end and label == "typed" for begin, end, label in claim.segments)
               for at in range(start, stop))


# ---------------------------------------------------------------------------
# WebSocket: /api/chat/retry
# ---------------------------------------------------------------------------

# How long a retry waits for the one before it to end.
_RETRY_WAITS = 40
_RETRY_WAIT_S = 0.25

@router.websocket("/retry")
async def chat_retry(websocket: WebSocket) -> None:
    """WebSocket endpoint to regenerate the last response.

    Authenticates before processing.
    """
    await websocket.accept()

    # Audit fix: authenticate WebSocket connection
    try:
        from .routes_auth import authenticate_websocket
        user = await authenticate_websocket(websocket)
        if user is None:
            await _send_token(websocket, "error", "Authentication required")
            await websocket.close(code=4001)
            return
    except Exception:
        await _send_token(websocket, "error", "Authentication failed")
        await websocket.close(code=4001)
        return

    # Emergency-stop admission guard -- refused, not hung
    if _emergency_stop is not None and _emergency_stop.is_stopped():
        await _send_token(
            websocket, "error", _emergency_stop.refusal_payload()["message"]
        )
        await websocket.close()
        return

    # The store's field encryption refusing to write in clear: said, not answered unsaved
    refused = await asyncio.to_thread(_turn_refusal)
    if refused:
        await _send_token(websocket, "error", refused)
        await websocket.close()
        return

    try:
        raw_data = await websocket.receive_json()

        # Validate request
        try:
            retry_req = ChatRetryRequest(**raw_data)
        except (ValidationError, TypeError) as e:
            await _send_token(websocket, "error", f"Invalid request: {e}")
            await websocket.close()
            return

        conv_id = retry_req.conversation_id

        if not CONVERSATION_AVAILABLE or conversation_manager is None:
            await _send_token(websocket, "error", "Conversation module not available")
            await websocket.close()
            return

        # Check que la conversation existe
        conv = conversation_manager.get_conversation(conv_id)
        if conv is None:
            await _send_token(websocket, "error", f"Conversation not found: {conv_id}")
            await websocket.close()
            return

        # A retry of this conversation still ending -- the client lost its
        # connection and asks once more -- is waited for: the exchange it set
        # aside is the one asked again, not the one before it.
        for _ in range(_RETRY_WAITS):
            if not conversation_manager.is_aside(conv_id):
                break
            await asyncio.sleep(_RETRY_WAIT_S)
        else:
            await _send_token(websocket, "error", "This answer is already being written again")
            await websocket.close()
            return

        # Retrieve the messages to find the last user message
        messages = conversation_manager.get_messages(conv_id)
        if not messages:
            await _send_token(websocket, "error", "No messages in conversation")
            await websocket.close()
            return

        # An answer a pipeline wrote is asked of that pipeline again, whole.
        kept_run = _pipeline_behind(messages[-1])
        if kept_run is not None and (get_pipeline_store is None or get_pipeline_store().get(kept_run["id"]) is None):
            await _send_token(
                websocket, "error",
                f"The pipeline that wrote this answer, {kept_run['name'] or kept_run['id']}, is not there any more: "
                "nothing was asked again",
            )
            await websocket.close()
            return

        # Recover the model of the turn being retried before the history is
        # rewound: an explicit request override wins, then the conversation's
        # last used model, then the newest assistant message that recorded
        # one. None (no model anywhere) keeps the default routing behavior.
        retry_model = retry_req.model or conv.model
        if not retry_model:
            for msg in reversed(messages):
                if msg.role == "assistant" and getattr(msg, "model", None):
                    retry_model = msg.model
                    break

        last_user_message = None
        for msg in reversed(messages):
            if msg.role == "user":
                last_user_message = msg.content
                break

        if not last_user_message:
            await _send_token(websocket, "error", "No user message found for retry")
            await websocket.close()
            return

        # The stored turn's origin and segments, read before it is set aside:
        # the turn the executor re-creates carries them.
        prior = _stored_user_turn(conv_id, last_user_message) if UserTurn is not None else None

        # The exchange stays stored, out of every read, until the new answer
        # is: a model that fails, a Stop or a closed app loses nothing.
        if not await asyncio.to_thread(conversation_manager.set_aside_last_turn, conv_id):
            await _send_token(websocket, "error", "There is no last answer to ask again")
            await websocket.close()
            return

        # Construire une ChatRequest pour le re-envoi
        chat_request = ChatRequest(
            conversation_id=conv_id,
            message=last_user_message,
            # A pipeline chooses the model of each step, unless the user picks one.
            model=retry_req.model if kept_run is not None else retry_model,
            exec_pipeline=kept_run["id"] if kept_run is not None else None,
        )

        # Stream la new reponse
        await _stream_response(
            websocket, conv_id, last_user_message, chat_request, again=True,
            **({"prior": prior} if prior is not None else {}),
        )

    except WebSocketDisconnect:
        logger.debug("Client WebSocket disconnected (retry)")
    except json.JSONDecodeError:
        try:
            await _send_token(websocket, "error", "Invalid JSON")
            await websocket.close(code=WS_CLOSE_INVALID_DATA)
        except Exception:
            pass
    except Exception as e:
        logger.error(f"Erreur WebSocket retry: {e}")
        try:
            await _send_token(websocket, "error", str(e))
            await websocket.close(code=WS_CLOSE_INTERNAL_ERROR)
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# POST: /api/chat/cancel
# ---------------------------------------------------------------------------

@router.post("/cancel")
async def cancel_generation(body: ChatCancelRequest) -> dict:
    """Stop every live reply of one conversation, and nothing else.

    Sets the stop of each turn of this conversation that is still running;
    turns of other conversations, and calls that belong to no turn, are not
    touched. Answers 404 when the conversation has no live turn. A reply is
    stopped between model calls in the reasoning, consensus, self-correction
    and tool stages, and between phases of the coding agent.
    """
    conv_id = body.conversation_id
    stopped = _stop_conversation_turns(conv_id)

    if stopped == 0:
        return JSONResponse(
            status_code=404,
            content={"detail": "No active generation for this conversation"},
        )

    logger.info(
        "Stop requested for conversation %s: %d live turn(s)",
        conv_id[:8], stopped,
    )
    return {"status": "cancelled", "conversation_id": conv_id}


# ---------------------------------------------------------------------------
# POST: /api/chat/consensus
# ---------------------------------------------------------------------------

@router.post("/consensus")
async def run_consensus(body: ConsensusRequest) -> dict:
    """Run a multi-model consensus (synchronous mode).

    Queries N models in parallel, compares the responses, and
    returns the consensus result with all individual responses
    and the comparison.
    """
    if not CONSENSUS_ENGINE_AVAILABLE or _consensus_engine is None:
        return JSONResponse(
            status_code=503,
            content={"detail": "Consensus engine not available"},
        )

    try:
        result = _consensus_engine.run_consensus(
            query=body.message,
            models=body.models,
            strategy=body.strategy,
            system_prompt=body.system_prompt,
            temperature=body.temperature,
        )

        return ConsensusEngine.result_to_dict(result)

    except Exception as e:
        logger.error(f"Consensus error: {e}")
        return JSONResponse(
            status_code=500,
            content={"detail": f"Consensus execution failed: {str(e)}"},
        )


# ---------------------------------------------------------------------------
# GET: /api/chat/consensus/config
# ---------------------------------------------------------------------------

@router.get("/consensus/config")
async def get_consensus_config() -> dict:
    """Return the current consensus configuration."""
    if not CONSENSUS_ENGINE_AVAILABLE or _consensus_engine is None:
        return ConsensusConfigResponse(available=False).model_dump()

    config = _consensus_engine.config
    return ConsensusConfigResponse(
        default_models=config.default_models,
        strategy=config.strategy,
        max_models=config.max_models,
        timeout_per_model=config.timeout_per_model,
        min_agreement_threshold=config.min_agreement_threshold,
        available=_consensus_engine.available,
    ).model_dump()

# ---------------------------------------------------------------------------
# Chat Coding Agent endpoints
# ---------------------------------------------------------------------------

@router.get("/coding/status")
async def get_chat_coding_status() -> dict:
    """Get chat coding agent system status."""
    if not CHAT_CODING_AVAILABLE or _chat_coding_manager is None:
        return {
            "enabled": False,
            "available": False,
            "session_timeout_minutes": 60,
            "max_concurrent_sessions": 3,
            "active_sessions": 0,
            "auto_test": True,
            "max_fix_retries": 3,
        }
    return _chat_coding_manager.get_status()


@router.post("/coding/toggle")
async def toggle_chat_coding(request: dict) -> dict:
    """Enable or disable the chat coding agent."""
    if not CHAT_CODING_AVAILABLE or _chat_coding_manager is None:
        return JSONResponse(
            status_code=503,
            content={"detail": "Chat coding agent not available"},
        )
    enabled = request.get("enabled", False)
    _chat_coding_manager.enabled = bool(enabled)
    return _chat_coding_manager.get_status()


@router.get("/coding/sessions")
async def list_chat_coding_sessions() -> dict:
    """List active chat coding sessions."""
    if not CHAT_CODING_AVAILABLE or _chat_coding_manager is None:
        return {"sessions": []}
    return {"sessions": _chat_coding_manager.list_sessions()}


@router.delete("/coding/{conversation_id}")
async def destroy_chat_coding_session(conversation_id: str) -> dict:
    """Destroy a chat coding session for a conversation."""
    if not CHAT_CODING_AVAILABLE or _chat_coding_manager is None:
        return JSONResponse(
            status_code=503,
            content={"detail": "Chat coding agent not available"},
        )
    destroyed = _chat_coding_manager.destroy_session(conversation_id)
    if not destroyed:
        return JSONResponse(
            status_code=404,
            content={
                "detail": f"No active coding session for {conversation_id}"
            },
        )
    return {"status": "destroyed", "conversation_id": conversation_id}


@router.get("/coding/{conversation_id}/status")
async def get_chat_coding_session_status(conversation_id: str) -> dict:
    """Get status of a specific chat coding session."""
    if not CHAT_CODING_AVAILABLE or _chat_coding_manager is None:
        return JSONResponse(
            status_code=503,
            content={"detail": "Chat coding agent not available"},
        )
    session = _chat_coding_manager.get_session(conversation_id)
    if session is None:
        return JSONResponse(
            status_code=404,
            content={
                "detail": f"No active coding session for {conversation_id}"
            },
        )
    return session.get_status()


@router.post("/coding/cleanup")
async def cleanup_chat_coding_sessions() -> dict:
    """Clean up expired chat coding sessions."""
    if not CHAT_CODING_AVAILABLE or _chat_coding_manager is None:
        return {"cleaned": 0}
    count = _chat_coding_manager.cleanup_expired()
    return {"cleaned": count}
