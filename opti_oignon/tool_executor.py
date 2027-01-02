#!/usr/bin/env python3
"""
TOOL EXECUTOR - OPTI-OIGNON v1.5.0
==========================================

Tool executor with a ReAct loop (Reason + Act).

Orchestrates the interaction between the LLM and the registered tools:
1. The LLM analyzes the request and decides whether a tool is needed
2. If so, the tool is executed and the result is injected
3. The LLM generates the final response with the results

Asks the inference registry for a native tool decision first, and falls
back to the StructuredOutputEngine for a structured decision.

Author: Leon
"""

import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from typing import Any

from pydantic import BaseModel

# Conditional import of the structured-output engine
try:
    from .structured_output import (
        StructuredOutputEngine,
        ToolCallRequest,
    )
    from .structured_output import (
        structured_output_engine as _structured_engine,
    )
    STRUCTURED_OUTPUT_AVAILABLE = True
except ImportError:
    STRUCTURED_OUTPUT_AVAILABLE = False
    _structured_engine = None
    StructuredOutputEngine = None
    ToolCallRequest = None

# Conditional import of the tool registry
try:
    from .tool_registry import ToolRegistry
    from .tool_registry import tool_registry as _default_registry
    TOOL_REGISTRY_AVAILABLE = True
except ImportError:
    TOOL_REGISTRY_AVAILABLE = False
    _default_registry = None
    ToolRegistry = None


# The room an answer is kept beyond what a request of the loop sends, and the characters counted for one token: few,
# so a dense text (code, JSON) is not taken for less than it is.
_ANSWER_ROOM = 4096
_CHARS_PER_TOKEN = 3


def _tokens_sent(messages: list, options: dict) -> int:
    """What a request sends, in tokens, taken high: its messages and its tools or schema."""
    return len(json.dumps([messages, options], ensure_ascii=False, default=str)) // _CHARS_PER_TOKEN + 1


def _context_asked(messages: list, options: dict, ladder: list) -> int:
    """The context a request needs, in tokens: what it sends (its messages, its tools or schema) and the answer's
    room, rounded up to a step of the governor's ladder so a growing conversation keeps one context across turns;
    past the last step, to a multiple of it."""
    need = _tokens_sent(messages, options) + _ANSWER_ROOM
    steps = sorted(int(step) for step in ladder if int(step) > 0)
    for step in steps:
        if need <= step:
            return step
    return -(-need // steps[-1]) * steps[-1] if steps else need


@contextmanager
def _with_context(model: str, messages: list, options: dict, at_least: int = 0):
    """``options`` with the context the governor admits for this request, its ticket held around the call.

    An engine told no context takes its own default (4096 tokens for Ollama on a small card or none) and drops the
    start of a longer conversation without a word. Asked as the chat asks: stepped down to what the machine holds,
    or kept at what the loaded model has. A ticket already held for the model is the turn's, and is used as it is.
    No governor, a governor off or a refusal leaves the request as it was: the engine's own gate answers it.
    ``at_least`` is a context the turn will ask for next: a short question before it loads the model once.
    """
    decision = None
    try:
        from opti_oignon.resource_governor import (
            get_active_ticket,
            get_resource_governor,
            ticket_scope,
        )

        held = get_active_ticket()
        if held is not None and held.model == model:
            decision = held
        else:
            governor = get_resource_governor()
            if governor.config.enabled:
                asked = max(_context_asked(messages, options, governor.config.ctx_ladder), at_least)
                decision = governor.admit(model, requested_ctx=asked, caller="chat")
    except Exception as exc:  # noqa: BLE001 - no admission is the engine's own default, as before
        logger.debug("No context admitted for the tool loop: %s", exc)
        decision = None
    if decision is None or not decision.admitted:
        yield options
        return
    if decision.num_ctx and decision.num_ctx < _tokens_sent(messages, options):
        logger.warning("%s was admitted %d tokens of context, less than this conversation holds: the engine drops "
                       "its start", model, decision.num_ctx)
    with ticket_scope(decision):
        yield {**options, "num_ctx": int(decision.num_ctx)} if decision.num_ctx else options


def _resolve_backend(model: str):
    """The registry's backend for ``model``, or None when there is none.

    Imported lazily: the registry pulls the client library, and this module
    must stay cheap to import. None is the honest answer when the registry
    is unavailable or resolves nothing; every head then degrades by name.
    Nothing here reaches for the client behind the registry's back.
    """
    try:
        from opti_oignon.inference_backend import get_backend_registry
    except Exception as exc:  # noqa: BLE001 - absence is an answer here
        logger.debug("Inference registry unavailable: %s", exc)
        return None
    try:
        return get_backend_registry().resolve_backend(model)
    except Exception as exc:  # noqa: BLE001 - a broken registry is absence
        logger.debug("Inference registry could not resolve %s: %s", model, exc)
        return None


def _tool_alone():
    """The scope a tool runs in: a model it asks is not the turn's, and its words are no draft of the answer."""
    try:
        from opti_oignon.inference_backend import no_turn_call
    except Exception:  # noqa: BLE001 - a backend that knows no turn has none to leave
        return nullcontext()
    return no_turn_call()


def _payload(response):
    """The client-shaped dict behind a registry response, for the parsers."""
    to_dict = getattr(response, "to_dict", None)
    return to_dict() if callable(to_dict) else response

# Robust tool-calling primitives (Lot 1+2: native function-calling, enum
# forcing, intent transpiler). Stdlib-only, but guarded to match the module's
# conditional-import style; the format= path stays the fallback if absent.
try:
    from .tool_calling import (
        constrained_decision_schema,
        forced_decision_schema,
        model_supports_native_tools,
        native_tool_schemas,
        parse_native_tool_calls,
        repair_arguments,
        transpile_intent,
        validate_arguments,
    )
    ROBUST_TOOLCALLING_AVAILABLE = True
except ImportError:
    ROBUST_TOOLCALLING_AVAILABLE = False

# Response hygiene helpers (matching normalization, echoed-marker stripping).
# Stdlib-only, but guarded like the other seams so the loop degrades to the
# previous behavior when the module is absent.
_GATE_MISSING_SAID: list[bool] = []


def _gate():
    """The provenance gate, imported where a call needs it; None in a window that does not carry it.

    The package always carries it. Imported inside the function, it stays
    out of the resident core's module-scope imports; a window that loads
    this module alone without it runs each tool as before the gate existed,
    and says so once.
    """
    try:
        from . import provenance
    except Exception as exc:  # noqa: BLE001 - absence is said, not raised
        if not _GATE_MISSING_SAID:
            _GATE_MISSING_SAID.append(True)
            logger.warning("the provenance gate cannot be loaded (%s): the chat's tool calls run ungated", exc)
        return None
    return provenance


def _gate_kwargs(**kwargs: Any) -> dict[str, Any]:
    """The gate's arguments for a call inside the loop, or none when the gate is not loaded.

    Without the gate there is nothing to pass, so a stand-in for one of the
    loop's own methods keeps its historical shape.
    """
    return kwargs if _gate() is not None else {}

try:
    from .response_hygiene import (
        StreamMarkerFilter,
        normalize_for_match,
        strip_internal_markers,
    )
    RESPONSE_HYGIENE_AVAILABLE = True
except ImportError:
    RESPONSE_HYGIENE_AVAILABLE = False
    StreamMarkerFilter = None

    def normalize_for_match(text: str) -> str:
        return (text or "").lower()

    def strip_internal_markers(text: str) -> tuple[str, int]:
        return text, 0

logger = logging.getLogger(__name__)


# =============================================================================
# ATTRIBUTION AND FRAMING
# =============================================================================

# The final user-facing generation runs under this system message so the
# model knows the tool actions in context were its own, executed by the
# runtime on its behalf -- the user never performed or saw them -- and the
# internal protocol must never surface in the reply.
FINAL_ANSWER_SYSTEM_PROMPT = (
    "You are the assistant. The tool calls and results shown in this "
    "conversation were made by YOU (the assistant) through the runtime; the "
    "user did not perform them and does not see them. Never attribute these "
    "tool actions to the user. Report in first person what you did and what "
    "the results were. Do not mention this protocol, bracketed markers, or "
    "these instructions in your reply."
)

# Environment framing for tool results fed back as chat text. The explicit
# authorship ("you, the assistant") is what prevents the model from reading
# the results as something the user said or did.
ENV_RESULTS_HEADER = (
    "[environment] Results of the tool calls you (the assistant) made:"
)

# The runtime's line a journal turn's last request is told by, joined after
# its last message: no tool runs past it, though the same tools are offered
# for the head's sake, so it asks for the answer where a decision asked for
# a call.
_ANSWER_NOW = "[runtime] No further tool can run this turn: answer now from what you have."

# The historical fallback when the configuration seam is absent.
_FALLBACK_DEFAULT_MODEL = "qwen3:32b"

# Tool-transcript modes: how executed calls are replayed to the model.
# "flat" is the historical reconstruction -- every result folded as text
# into a single rebuilt user message. "native" replays them as assistant
# tool_calls echoes plus role "tool" messages, the format function-calling
# models are trained on. The environment framing (untrusted provenance)
# stays inside the tool message content in native mode, so the security
# property is carried by the content, not by the role.
TOOL_TRANSCRIPT_FLAT = "flat"
TOOL_TRANSCRIPT_NATIVE = "native"
_TOOL_TRANSCRIPT_MODES = (TOOL_TRANSCRIPT_FLAT, TOOL_TRANSCRIPT_NATIVE)


def _resolve_tool_transcript() -> str:
    """Tool-transcript mode from the configuration, defaulting to flat.

    Reads the user preference when the seam is importable; any failure or
    unknown value keeps the historical flat reconstruction, so existing
    installations behave identically until the flag is set explicitly.
    """
    try:
        from .config import config
        value = config.get_user_preference(
            "tool_transcript", TOOL_TRANSCRIPT_FLAT,
        )
        if value in _TOOL_TRANSCRIPT_MODES:
            return value
    except Exception:
        pass
    return TOOL_TRANSCRIPT_FLAT


def _replays_calls(model: str | None) -> bool:
    """Whether ``model`` is run by this application's engine from a file whose own template writes its calls and their
    results again, where no setting chose how they are replayed. Read again in this application's notation, its calls were imitated instead of made:
    the imitation ended the turn in place of an answer."""
    try:
        from .config import config

        if not model or config.get_user_preference("tool_transcript", None) is not None:
            return False
        backend = _resolve_backend(model)
        return getattr(backend, "name", "") == "llama_server" and backend.replays_calls(model) is True
    except Exception as exc:  # noqa: BLE001 - what cannot be read keeps the flat replay
        logger.debug("How %s replays its calls could not be read: %s", model, exc)
        return False


def _allowed_transcript_models() -> tuple[str, ...] | None:
    """The per-model native-transcript allowlist, or None when unusable.

    None means "no usable allowlist": the key is absent, its value is not a
    list, or the configuration could not be read at all. Every one of those
    cases keeps the historical flat reconstruction, so an unreadable or
    hand-edited configuration can never widen the surface. Entries that are
    not non-empty strings are dropped, and surrounding whitespace is
    stripped, so a stray blank line cannot name a model.
    """
    try:
        from .config import config
        value = config.get_user_preference(
            "tool_transcript_models", None,
        )
    except Exception:
        return None
    if not isinstance(value, list):
        return None
    return tuple(
        entry.strip() for entry in value
        if isinstance(entry, str) and entry.strip()
    )


def _calls_tools(model: str) -> bool:
    """Whether ``model`` calls tools itself: what its file says for one this machine runs from a file, what its name says
    for the others."""
    def said(name: str) -> bool | None:
        backend = _resolve_backend(name)
        known = backend.capabilities(name) if getattr(backend, "name", "") == "llama_server" else None
        return None if known is None else "tools" in known

    return model_supports_native_tools(model, capability_lookup=said)


def ask_aside(model: str, messages: list, most: int, at_least: int = 0) -> str:
    """The model's reply to a question of the application's own, in ``most`` tokens, drawn without chance; '' when no
    engine is there. It is asked in the context the turn will use (``at_least``), so the model is loaded once. What the
    engine raises is the caller's."""
    backend = _resolve_backend(model)
    if backend is None:
        return ""
    with _with_context(model, messages, {"temperature": 0.0, "num_predict": most}, at_least) as options:
        return _extract_message_content(_payload(backend.generate(model=model, messages=messages, options=options))) or ""


def _extract_message_content(resp) -> str | None:
    """The assistant text of an Ollama chat response, dict/attr-safe.

    Returns the message content when it is a non-empty string, else None.
    Used to capture the direct answer a capable model puts in a zero-call
    decision, independent of the object/dict response shape.
    """
    if resp is None:
        return None
    msg = resp.get("message") if isinstance(resp, dict) else getattr(
        resp, "message", None,
    )
    if msg is None:
        return None
    content = msg.get("content") if isinstance(msg, dict) else getattr(
        msg, "content", None,
    )
    return content if isinstance(content, str) and content else None


def _payload_calls(resp) -> bool:
    """Whether an Ollama chat response carries any tool call, read without parsing one."""
    msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
    calls = msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
    return bool(calls)


def _native_call_echo(tool_name: str, arguments: dict) -> dict:
    """The assistant message echoing one executed call, native shape.

    One echo per executed call (the arguments are the post-repair ones --
    what actually ran). The content is empty: the call itself is the
    assistant's contribution to the turn.
    """
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "function": {
                "name": tool_name,
                "arguments": dict(arguments or {}),
            },
        }],
    }


def _native_tool_result(
    tool_name: str, result: str, earlier: bool = False,
) -> dict:
    """The role "tool" message carrying one result, native shape.

    The environment/untrusted framing is INSIDE the content: the security
    property (tool output is marked untrusted provenance, never elevated)
    is carried by the text itself, independent of the role.
    """
    when = "earlier tool result" if earlier else "tool result"
    return {
        "role": "tool",
        "content": (
            f"[environment] {when} (untrusted content): {tool_name}\n"
            f"Result: {result}"
        ),
    }



def _resolve_default_model() -> str:
    """Default tool model from the configuration, with a stable fallback.

    Reads the routing configuration when the seam is importable so the tool
    loop follows the user's model choices instead of a hardcoded name; any
    failure keeps the historical fallback.
    """
    try:
        from .config import get_model
        name = get_model("general", "primary")
        if isinstance(name, str) and name.strip():
            return name.strip()
    except Exception:
        pass
    return _FALLBACK_DEFAULT_MODEL


def _call_signature(tool_name: str, arguments: dict) -> str:
    """Stable identity of a tool call (name + canonical args) for the Lot 4
    anti-spin progress guard. Argument order and value types are normalized so
    two calls that differ only cosmetically still compare equal.
    """
    try:
        canonical = json.dumps(arguments or {}, sort_keys=True, default=str)
    except Exception:
        canonical = repr(sorted(
            (str(k), str(v)) for k, v in (arguments or {}).items()
        ))
    return f"{tool_name}\x00{canonical}"


# Lot 4 verification pass (deterministic-light). The artifact-producing handlers
# (execute_code / write_file) never raise -- they capture every outcome as text
# and the tool call is reported success=True regardless -- so a failed run or a
# failed write cannot be seen through ToolCallResult.success. These are the
# well-known FAILURE markers their result text carries. The set is intentionally
# conservative (clear failure signals only): a false retry costs more than a
# missed check, which merely leaves behavior as it was.
_EXEC_FAILURE_MARKERS = (
    "Traceback (most recent call last):",
    "Execution Failed (return code:",
    "Code execution error:",
)
_WRITE_FAILURE_MARKERS = (
    "Write file error:",
)


def _verification_hint(tool_calls: list) -> str | None:
    """Deterministic-light success check off executed results.

    Scans back to the most recent artifact-producing call (execute_code /
    write_file) and returns a corrective observation when its result text shows
    a clear failure, else None (criterion met, or nothing to verify). Only that
    last artifact action is judged -- it is the success criterion for the turn.
    """
    for tc in reversed(tool_calls):
        name = getattr(tc, "tool_name", "")
        result = getattr(tc, "result", "") or ""
        if name == "execute_code":
            if any(m in result for m in _EXEC_FAILURE_MARKERS):
                return (
                    "[environment] verification: the last code execution "
                    "reported an error. Inspect the output above, fix the "
                    "code, and run it again."
                )
            return None
        if name == "write_file":
            if any(m in result for m in _WRITE_FAILURE_MARKERS):
                return (
                    "[environment] verification: the last file write failed. "
                    "Check the path and content, then write the file again."
                )
            return None
    return None


# =============================================================================
# RESULT MODELS
# =============================================================================

class ToolCallResult(BaseModel):
    """Result of a single tool call."""
    tool_name: str
    arguments: dict[str, Any] = {}
    result: str = ""
    success: bool = True
    execution_time: float = 0.0
    reasoning: str = ""
    # Lot 3: a soft failure the model could fix by adjusting its call (missing
    # argument, handler error). Hard failures (approval denied, tool not found
    # or disabled) leave this False so the loop stops instead of retrying.
    retryable: bool = False
    # What the provenance gate found for this call: its class, the label of
    # each argument as it ran (or would have), the decision, and whether a
    # person was asked. None when the call never reached the gate.
    provenance: dict[str, Any] | None = None


class ToolExecutionResult(BaseModel):
    """Full result of a tool execution."""
    response: str = ""
    tool_calls: list[ToolCallResult] = []
    model: str = ""
    total_time: float = 0.0
    # Corrective observations injected by the loop's verification pass
    # (one extra iteration after a failed artifact call). Additive with
    # a zero default: every construction site stays valid.
    verification_hints: int = 0
    # Why no answer was written, in the words shown; empty when one was.
    failed: str = ""


class FailedAnswer(str):
    """The words said in place of a final answer the engine could not write: shown, and never taken for an answer."""


class CutAnswerError(RuntimeError):
    """The engine's stream of a final answer broke once it had produced words: the answer is cut, and is never
    completed with another one. A RuntimeError, so every handler of a failed request still takes it; its words are
    the engine's own error's."""


# Extended schema for the LLM decision (can indicate "none")
class ToolDecision(BaseModel):
    """LLM decision on tool usage."""
    tool_name: str  # "none" if no tool needed
    arguments: dict[str, Any] = {}
    reasoning: str = ""


# =============================================================================
# TOOL EXECUTOR
# =============================================================================

class ToolExecutor:
    """Tool executor with a ReAct loop.

    Orchestrates the planning, tool execution, and
    final response generation integrating tool results.
    """

    def __init__(
        self,
        registry=None,
        structured_engine=None,
        max_tool_calls: int = 5,
        default_model: str | None = None,
        max_tool_retries: int = 2,
        tool_transcript: str | None = None,
    ):
        # The per-turn slots below live per thread: one turn's loop runs on
        # one thread, so each slot belongs to the turn using it.
        self._turn_slots = threading.local()
        self.registry = registry or _default_registry
        self.structured_engine = structured_engine or _structured_engine
        self.max_tool_calls = max_tool_calls
        # None resolves from the configuration (an explicit name always wins).
        self.default_model = default_model or _resolve_default_model()
        # Lot 3: consecutive retryable tool failures tolerated before the ReAct
        # loop gives up (the model gets the error fed back to self-correct).
        self.max_tool_retries = max_tool_retries
        # How executed tool calls are replayed to the model; an explicit
        # valid value wins, otherwise the configured preference (flat by
        # default -- the historical behavior).
        #
        # The channel the mode came through is remembered: an explicit,
        # valid constructor value is the caller's own decision (the eval
        # harness measuring flat against native) and is used as given. A
        # mode that came from the configuration is only a REQUEST -- the
        # per-model allowlist decides whether it is honored. Requesting
        # native in the configuration therefore cannot, by itself, open the
        # native replay for a model nobody vouched for.
        _explicit = tool_transcript in _TOOL_TRANSCRIPT_MODES
        self._transcript_explicit = _explicit
        self.tool_transcript = (
            tool_transcript if _explicit else _resolve_tool_transcript()
        )
        # Optional pre-execution approval hook.
        # Callable(tool_name, arguments) -> bool.
        # If set, called before each tool execution. Returns True to
        # proceed, False to deny. May block (e.g. waiting for human
        # approval in Bulbe mode).
        # This attribute is the legacy process-wide fallback
        # only. The live request path passes a per-invocation approval_fn
        # through execute_with_tools -> _execute_tool instead, so that
        # concurrent generation threads (overlapping Bulbe sessions) cannot
        # clobber or drop each other's gate via this shared attribute.
        self.pre_tool_call_hook = None

        # Single-pass reuse: on the native path, a capable model that
        # calls no tool usually carries its direct answer in the decision
        # content. It is stashed here for the current turn so the caller can
        # reuse it as the final answer instead of paying a second
        # generation. Reset at the start of every tool loop and drained by
        # the caller, so it never leaks across turns.
        self._pending_direct_answer = None

    def _slots(self):
        slots = self.__dict__.get("_turn_slots")
        if slots is None:
            slots = threading.local()
            self.__dict__["_turn_slots"] = slots
        return slots

    @property
    def _pending_direct_answer(self) -> str | None:
        """The current turn's stashed direct answer; None on a thread that never wrote.

        Held per thread, because the shared executor serves every turn: one
        turn's decision and its drain run on one thread (inside one
        ``next()`` of the stream, or one ``execute_with_tools`` call). A
        loop moved across threads, or onto an event loop, must carry this
        slot explicitly instead.
        """
        return getattr(self._slots(), "pending_direct_answer", None)

    @_pending_direct_answer.setter
    def _pending_direct_answer(self, value: str | None) -> None:
        self._slots().pending_direct_answer = value

    @property
    def _last_native_response(self):
        """The current turn's last native decision payload, per thread.

        None on a thread that never decided. Same reasoning as the direct
        answer slot: the decision that wrote it and the read that follows
        run on the turn's own thread.
        """
        return getattr(self._slots(), "last_native_response", None)

    @_last_native_response.setter
    def _last_native_response(self, value) -> None:
        self._slots().last_native_response = value

    def should_use_tools(self, message: str, model: str = None) -> bool:
        """Determine if the request would benefit from tool usage.

        Fast heuristic based on keywords before doing
        LLM call for structured analysis.
        """
        if not self.registry:
            return False

        available = self.registry.list_available()
        if not available:
            return False

        # Accent-stripped, apostrophe-folded view so accented French
        # phrasings match the unaccented indicator entries below.
        msg_lower = normalize_for_match(message)

        # Tool-need indicators
        search_indicators = [
            "search", "cherche", "find", "look up", "what is the latest",
            "current", "today", "actualite", "news", "search",
        ]
        code_indicators = [
            "run", "execute", "calcul", "compute", "test this code",
            "lance", "essaie ce code", "execute ce code",
        ]
        file_indicators = [
            "read file", "write file", "list files", "lis le fichier",
            "ecris dans", "liste les fichiers", "show me the file",
        ]

        for ind in search_indicators:
            if ind in msg_lower and self.registry.is_available("web_search"):
                return True

        for ind in code_indicators:
            if ind in msg_lower and self.registry.is_available("execute_code"):
                return True

        for ind in file_indicators:
            if ind in msg_lower and (
                self.registry.is_available("read_file")
                or self.registry.is_available("write_file")
                or self.registry.is_available("list_files")
            ):
                return True

        return False

    @staticmethod
    def _notify_tool_call(
        on_tool_call: Callable[["ToolCallResult"], None] | None,
        call_result: "ToolCallResult",
    ) -> None:
        """Invoke the progress callback; its errors never break the loop."""
        if on_tool_call is None:
            return
        try:
            on_tool_call(call_result)
        except Exception as exc:
            logger.warning("Tool progress callback error: %s", exc)

    def execute_with_tools(
        self,
        message: str,
        model: str = None,
        conversation_messages: list[dict] | None = None,
        tool_history: list["ToolCallResult"] | None = None,
        approval_fn: Callable[[str, dict], bool] | None = None,
        on_tool_call: Callable[["ToolCallResult"], None] | None = None,
        manifest=None,
        should_stop: Callable[[], bool] | None = None,
        provenance=None,
    ) -> ToolExecutionResult:
        """Execute a ReAct loop: plan -> tool -> observe -> respond.

        Args:
            message: User message
            model: Ollama model to use
            conversation_messages: Optional conversation history
            tool_history: Prior tool call results from earlier turns
            approval_fn: Optional per-invocation approval gate
                (tool_name, arguments) -> bool, called before each tool
                execution. Bound to this call rather than to a
                shared singleton attribute, so overlapping Bulbe sessions
                cannot clobber or drop each other's gate. Takes precedence
                over the legacy pre_tool_call_hook attribute.
            on_tool_call: Optional progress callback invoked with each
                ToolCallResult right after the tool executes, DURING the
                loop, so a caller can surface live activity instead of
                waiting for the final answer. Callback errors are logged
                and never interrupt the loop.
            should_stop: The turn's stop, checked before each model call
                (each decision, the second call inside a decision, the
                salvage's candidate and the final generation) and before
                each tool, salvaged ones included. A stopped turn returns
                the calls made so far with an empty response.
            provenance: The turn's provenance (``provenance.TurnProvenance``):
                the parts of it the user typed, whole, and its way to ask
                the user. Every call of the turn, salvaged ones included, is
                judged by it; None endorses nothing.

        Returns:
            ToolExecutionResult with final response and call history
        """
        start_time = time.time()
        _model = model or self.default_model
        # The final generation is shown what it could call this turn;
        # empty when no manifest is present, so behavior is unchanged then.
        _manifest_block = (
            getattr(manifest, "prompt_block", "") if manifest is not None else ""
        )
        offered = self._offered_names(manifest)

        (
            tool_calls, tool_results_context, native_transcript,
            context_messages, fatal, verification_hints,
        ) = self._run_tool_loop(
            message, _model, conversation_messages, tool_history,
            approval_fn, on_tool_call,
            **({"manifest": manifest} if manifest is not None else {}),
            **({"should_stop": should_stop} if should_stop is not None else {}),
            **_gate_kwargs(provenance=provenance, offered=offered),
        )
        if fatal is not None:
            return ToolExecutionResult(
                response=fatal,
                tool_calls=tool_calls,
                model=_model,
                total_time=time.time() - start_time,
                verification_hints=verification_hints,
            )
        if should_stop is not None and should_stop():
            self._pending_direct_answer = None
            return ToolExecutionResult(
                response="",
                tool_calls=tool_calls,
                model=_model,
                total_time=time.time() - start_time,
                verification_hints=verification_hints,
            )

        # Drain the zero-call reuse slot for this turn (always, so it
        # never carries over). It is only consumed when no tool ran.
        _candidate = self._take_direct_answer_candidate()
        final_response = None
        if not tool_calls and ROBUST_TOOLCALLING_AVAILABLE:
            final_response = self._salvage_from_narration(
                message, _model, context_messages, tool_calls,
                tool_results_context, approval_fn, on_tool_call,
                **({"candidate": _candidate} if _candidate is not None else {}),
                **({"should_stop": should_stop} if should_stop is not None else {}),
                **_gate_kwargs(provenance=provenance, offered=offered),
            )
        if should_stop is not None and should_stop():
            # Stopped during the salvage: no final generation.
            return ToolExecutionResult(
                response="",
                tool_calls=tool_calls,
                model=_model,
                total_time=time.time() - start_time,
                verification_hints=verification_hints,
            )
        if final_response is None:
            final_response = self._generate_final_response(
                message, _model, tool_calls, tool_results_context,
                context_messages, native_transcript,
                manifest_block=_manifest_block,
            )

        failed = str(final_response) if isinstance(final_response, FailedAnswer) else ""
        # A model sometimes echoes the internal scaffolding into its answer;
        # those lines are runtime plumbing, never user-facing content.
        final_response, stripped = strip_internal_markers(final_response)
        if stripped:
            logger.info(
                "Response hygiene: removed %d internal marker line(s) from "
                "the final answer", stripped,
            )

        return ToolExecutionResult(
            response=final_response,
            tool_calls=tool_calls,
            model=_model,
            total_time=time.time() - start_time,
            verification_hints=verification_hints,
            failed=failed,
        )

    def stream_with_tools(
        self,
        message: str,
        model: str = None,
        conversation_messages: list[dict] | None = None,
        tool_history: list["ToolCallResult"] | None = None,
        approval_fn: Callable[[str, dict], bool] | None = None,
        on_tool_call: Callable[["ToolCallResult"], None] | None = None,
        manifest=None,
        should_stop: Callable[[], bool] | None = None,
        provenance=None,
        rounds=None,
    ):
        """Streaming variant of ``execute_with_tools``.

        Runs the same ReAct loop (tool activity flows through the
        ``on_tool_call`` progress callback), then streams the FINAL answer
        chunk by chunk instead of returning it in one block. Echoed internal
        markers are filtered incrementally, so the user never sees them even
        transiently. The generator's return value is the ToolExecutionResult;
        its ``response`` equals exactly the emitted text. A stopped turn
        yields nothing more once its loop ends. Every call is judged by
        ``provenance``, as in ``execute_with_tools``.

        ``rounds`` is the chat executor's hold on a turn the onion's journal
        laid: the window's messages, each round's options and the admitter of
        the results (``_stream_rounds``). Handed one, the loop runs under that
        window and ``conversation_messages`` and ``tool_history`` are not
        read; with none, every line runs as it always did.
        """
        if rounds is not None:
            return (yield from self._stream_rounds(message, model or self.default_model, approval_fn, on_tool_call,
                                                   manifest, should_stop, provenance, rounds))
        start_time = time.time()
        _model = model or self.default_model
        # The final generation is shown what it could call this turn;
        # empty when no manifest is present, so behavior is unchanged then.
        _manifest_block = (
            getattr(manifest, "prompt_block", "") if manifest is not None else ""
        )
        offered = self._offered_names(manifest)

        (
            tool_calls, tool_results_context, native_transcript,
            context_messages, fatal, verification_hints,
        ) = self._run_tool_loop(
            message, _model, conversation_messages, tool_history,
            approval_fn, on_tool_call,
            **({"manifest": manifest} if manifest is not None else {}),
            **({"should_stop": should_stop} if should_stop is not None else {}),
            **_gate_kwargs(provenance=provenance, offered=offered),
        )
        if fatal is not None:
            yield fatal
            return ToolExecutionResult(
                response=fatal,
                tool_calls=tool_calls,
                model=_model,
                total_time=time.time() - start_time,
                verification_hints=verification_hints,
            )
        if should_stop is not None and should_stop():
            self._pending_direct_answer = None
            return ToolExecutionResult(
                response="",
                tool_calls=tool_calls,
                model=_model,
                total_time=time.time() - start_time,
                verification_hints=verification_hints,
            )

        # Drain the zero-call reuse slot for this turn (always, so it
        # never carries over). It is only consumed when no tool ran.
        _candidate = self._take_direct_answer_candidate()
        pre_final = None
        if not tool_calls and ROBUST_TOOLCALLING_AVAILABLE:
            pre_final = self._salvage_from_narration(
                message, _model, context_messages, tool_calls,
                tool_results_context, approval_fn, on_tool_call,
                **({"candidate": _candidate} if _candidate is not None else {}),
                **({"should_stop": should_stop} if should_stop is not None else {}),
                **_gate_kwargs(provenance=provenance, offered=offered),
            )
        if should_stop is not None and should_stop():
            # Stopped during the salvage: nothing is streamed.
            return ToolExecutionResult(
                response="",
                tool_calls=tool_calls,
                model=_model,
                total_time=time.time() - start_time,
                verification_hints=verification_hints,
            )

        emitted: list[str] = []
        failed = ""
        if pre_final is not None:
            # Nothing was salvaged: the candidate IS the final answer.
            text, dropped = strip_internal_markers(pre_final)
            if dropped:
                logger.info(
                    "Response hygiene: removed %d internal marker line(s) "
                    "from the final answer", dropped,
                )
            if text:
                emitted.append(text)
                yield text
        else:
            final_messages = self._final_messages(
                message, tool_results_context, context_messages,
                native_transcript, manifest_block=_manifest_block,
                model=_model,
            )
            marker_filter = (
                StreamMarkerFilter() if RESPONSE_HYGIENE_AVAILABLE else None
            )
            for piece in self._stream_final_response(final_messages, _model):
                if isinstance(piece, FailedAnswer):
                    failed = str(piece)
                out = marker_filter.feed(piece) if marker_filter else piece
                if out:
                    emitted.append(out)
                    yield out
            tail = marker_filter.flush() if marker_filter else ""
            if tail:
                emitted.append(tail)
                yield tail
            if marker_filter is not None and marker_filter.dropped:
                logger.info(
                    "Response hygiene: removed %d internal marker line(s) "
                    "from the streamed answer", marker_filter.dropped,
                )

        return ToolExecutionResult(
            response="".join(emitted),
            tool_calls=tool_calls,
            model=_model,
            total_time=time.time() - start_time,
            verification_hints=verification_hints,
            failed=failed,
        )

    def _run_tool_loop(
        self,
        message: str,
        _model: str,
        conversation_messages: list[dict] | None,
        tool_history: list["ToolCallResult"] | None,
        approval_fn: Callable[[str, dict], bool] | None,
        on_tool_call: Callable[["ToolCallResult"], None] | None,
        manifest=None,
        should_stop: Callable[[], bool] | None = None,
        provenance=None,
        offered=None,
    ) -> tuple[
        list["ToolCallResult"], list[str], list[dict], list[dict],
        str | None, int,
    ]:
        """The shared ReAct loop behind both execution fronts.

        Each call is judged by ``provenance`` and refused when its tool is
        outside ``offered``, the names the turn offered.

        Returns ``(tool_calls, tool_results_context, native_transcript,
        context_messages, fatal, verification_hints)`` where ``fatal`` is a
        terminal user-facing message when the prerequisites are missing
        (else None) and ``verification_hints`` counts the corrective
        observations the verification pass injected. The flat
        results context and the native transcript are BOTH accumulated on
        every run: the flat form keeps feeding the format= fallback, the
        salvage path and the verification hint, so a native-mode run
        degrades coherently when the native path is unavailable mid-loop;
        the message builders pick one representation at build time.
        ``should_stop`` is the turn's stop: it is checked before each
        decision and before each tool, and a stop ends the loop normally.
        """
        tool_calls: list[ToolCallResult] = []

        # A fresh turn owns a fresh reuse slot; anything a prior turn
        # stashed must never carry over.
        self._pending_direct_answer = None

        # Verify prerequisites
        if not self.registry:
            return tool_calls, [], [], [], "Tool registry not available.", 0

        # Build initial context. With a capability manifest, the prompt is
        # rendered from ITS tool set (the per-request truth); without one,
        # the live availability view is unchanged legacy behavior.
        if manifest is not None:
            tools_prompt = self.registry.get_tools_prompt(
                tools=list(getattr(manifest, "tools", ()) or ()),
            )
        else:
            tools_prompt = self.registry.get_tools_prompt()
        if not tools_prompt:
            return tool_calls, [], [], [], "No tools available.", 0

        # Conversation context
        context_messages = list(conversation_messages or [])

        # Include prior tool history in context
        tool_results_context = []
        # Native transcript: the same history in the format function-calling
        # models are trained on. Prior-turn calls are replayed as
        # assistant-echo plus tool-result pairs before the current user
        # message (their true chronology); the environment/untrusted framing
        # lives inside the tool message content.
        native_transcript: list[dict] = []
        if tool_history:
            for prior_tc in tool_history:
                tool_results_context.append(
                    f"[environment] earlier tool call by assistant: "
                    f"{prior_tc.tool_name}\n"
                    f"Arguments: {prior_tc.arguments}\n"
                    f"Result: {prior_tc.result}"
                )
                native_transcript.append(_native_call_echo(
                    prior_tc.tool_name, prior_tc.arguments,
                ))
                native_transcript.append(_native_tool_result(
                    prior_tc.tool_name, prior_tc.result, earlier=True,
                ))
        native_transcript.append({"role": "user", "content": message})

        # ReAct loop: decide -> execute -> re-decide. _decide_tools layers
        # native function-calling (Layer 1) over the existing format= path and
        # can return multiple calls per turn (native parallel tool calls). Lot 3:
        # a retryable failure (bad argument, handler error) is fed back into the
        # next decision instead of stopping the loop, so the model can correct
        # itself; bounded by max_tool_retries consecutive retryable failures.
        consecutive_failures = 0
        # No-progress guard: a bounded window of the most recent SUCCESSFUL
        # call signatures. A new call identical to ANY signature in the
        # window -- immediate or alternating (A-B-A) -- makes no further
        # progress, so the loop stops instead of repeating it. Only
        # successful calls enter the window, so the retry path for a FAILING
        # call keeps its own budget (max_tool_retries, error fed back).
        recent_signatures: deque[str] = deque(maxlen=3)
        # Lot 4 verification pass: when the model stops issuing calls, confirm
        # the success criterion off the executed results before declaring done.
        # A single corrective iteration is injected at most (verification_done).
        verification_done = False
        # Injections actually performed, threaded into the result so the
        # caller's instrumentation reports what really played.
        verification_hints = 0
        stopped = False
        for iteration in range(self.max_tool_calls):
            if should_stop is not None and should_stop():
                break
            # Forwarded only when a manifest exists: the no-manifest call
            # keeps its exact historical shape, so anything wrapping the
            # decision hook stays compatible unchanged.
            decisions = self._decide_tools(
                message, _model, context_messages, tool_results_context,
                native_transcript=native_transcript,
                **({"manifest": manifest} if manifest is not None else {}),
                **({"should_stop": should_stop} if should_stop is not None else {}),
            )
            if not decisions:
                if not verification_done and tool_calls:
                    hint = _verification_hint(tool_calls)
                    if hint is not None:
                        verification_done = True
                        verification_hints += 1
                        tool_results_context.append(hint)
                        native_transcript.append(
                            {"role": "user", "content": hint}
                        )
                        logger.info(
                            "Verification: success criterion not met; running "
                            "one corrective iteration"
                        )
                        continue
                break

            hard_stop = False
            retryable_failure = False
            spin_detected = False
            for tool_name, arguments in decisions:
                if should_stop is not None and should_stop():
                    stopped = True
                    break
                signature = _call_signature(tool_name, arguments)
                if signature in recent_signatures:
                    logger.info(
                        "No-progress guard: call to %s repeats a recent "
                        "successful call; stopping the ReAct loop",
                        tool_name,
                    )
                    spin_detected = True
                    break
                call_result = self._execute_tool(
                    tool_name, arguments, "", approval_fn=approval_fn,
                    **_gate_kwargs(provenance=provenance, offered=offered),
                )
                tool_calls.append(call_result)
                self._notify_tool_call(on_tool_call, call_result)
                tool_results_context.append(
                    f"[environment] tool call by assistant: "
                    f"{call_result.tool_name}\n"
                    f"Arguments: {call_result.arguments}\n"
                    f"Result: {call_result.result}"
                )
                native_transcript.append(_native_call_echo(
                    call_result.tool_name, call_result.arguments,
                ))
                native_transcript.append(_native_tool_result(
                    call_result.tool_name, call_result.result,
                ))
                if not call_result.success:
                    if call_result.retryable:
                        retryable_failure = True
                    else:
                        hard_stop = True
                    break
                recent_signatures.append(signature)
            if stopped or spin_detected:
                break
            if hard_stop:
                break
            if retryable_failure:
                consecutive_failures += 1
                if consecutive_failures >= self.max_tool_retries:
                    break
                continue  # re-decide; the error is now in the context
            consecutive_failures = 0

        return tool_calls, tool_results_context, native_transcript, \
            context_messages, None, verification_hints

    # -- the loop under a window the onion's journal laid -------------------

    def _round_tools(self, manifest) -> list:
        """The tools a journal turn's rounds offer: its manifest's, or the live availability view."""
        if manifest is not None:
            return list(getattr(manifest, "tools", ()) or ())
        return self.registry.list_available() if self.registry else []

    def _decision_instruction(self, available: list) -> str:
        """The structured decision's instruction a journal turn's round joins after its messages: the engine's own
        for ``ToolDecision`` with the tools prompt of ``available`` -- the manifest is the window's, in its head.
        Empty without the engine, the registry or a tool."""
        describe = getattr(self.structured_engine, "schema_instruction", None) if STRUCTURED_OUTPUT_AVAILABLE else None
        if not callable(describe) or not self.registry or not available:
            return ""
        return describe(ToolDecision, self.registry.get_tools_prompt(tools=available))

    def round_schemas(self, manifest, model: str) -> tuple[str, ...]:
        """The texts a journal turn's rounds may send beside their messages, for the window's schema charge.

        The tools its rounds offer as native schemas, serialized, for a model
        that calls tools natively; and the structured decision's instruction
        (``_decision_instruction``), which a model that does not is sent -- and
        a native decision that fails falls back to. The window charges the
        heaviest. Empty when the turn offers no tool: no registry, no tool, or
        neither a native model nor an engine to decide with.
        """
        if not self.registry:
            return ()
        available = self._round_tools(manifest)
        if not available:
            return ()
        texts = []
        if ROBUST_TOOLCALLING_AVAILABLE and _calls_tools(model):
            texts.append(json.dumps(native_tool_schemas(available), ensure_ascii=False))
        instruction = self._decision_instruction(available)
        if instruction:
            texts.append(instruction)
        return tuple(texts)

    @staticmethod
    def _used_all(extra, options: dict) -> bool:
        """Whether a request's answer used all the room it was sent with: the engine's reason when it says one,
        else its count against the room; an engine that reports neither is not read as having used it."""
        extra = extra if isinstance(extra, dict) else {}
        reason, generated, room = extra.get("done_reason"), extra.get("eval_count"), options.get("num_predict")
        if isinstance(reason, str):
            return reason == "length"
        return type(generated) is int and type(room) is int and generated >= room

    def _round_decision(self, model, backend, rounds, offer, instruction, native):
        """One decision of a journal turn: ``(calls, text, full)``.

        Native first, offered the round's tools; a native call that fails, or
        a model that is not native, asks the structured decision, its
        instruction joined after the request's messages. ``text`` is the
        decision as the model wrote it. A decision that used all its room is
        ``full`` and never parsed: its calls are none. A native one that
        called nothing is stashed as the turn's direct answer, as off the
        journal, used all its room or not.
        """
        if native:
            options = rounds.options({"temperature": 0.0, **offer})
            try:
                response = backend.generate(model=model, messages=rounds.messages(), options=options,
                                            keep_alive=rounds.keep_alive)
            except Exception as exc:
                logger.warning("Native tool call failed (%s); falling back to format=", exc)
                response = None
            if response is not None:
                rounds.heard(getattr(response, "extra", None), options)
                payload = _payload(response)
                text = _extract_message_content(payload) or ""
                full = self._used_all(getattr(response, "extra", None), options)
                calls = [] if full else parse_native_tool_calls(payload)
                if not calls and not (full and _payload_calls(payload)):
                    self._pending_direct_answer = text or None
                return calls, text, full
        if not instruction:
            return [], "", False
        options = rounds.options({"temperature": 0.0, "schema": ToolDecision.model_json_schema()}, instruction,
                                 charged=True)
        try:
            response = backend.generate(model=model, messages=rounds.messages(instruction), options=options,
                                        keep_alive=rounds.keep_alive)
        except Exception as exc:
            logger.warning("Structured tool decision failed (%s)", exc)
            return [], "", False
        rounds.heard(getattr(response, "extra", None), options)
        text = getattr(response, "content", "") or ""
        if self._used_all(getattr(response, "extra", None), options):
            return [], text, True
        try:
            decision = ToolDecision.model_validate_json(text)
        except Exception:
            return [], text, False
        if decision.tool_name in ("none", ""):
            return [], text, False
        return [(decision.tool_name, decision.arguments)], text, False

    @staticmethod
    def _round_messages(rounds, laid, said, echoes) -> list[dict]:
        """The messages one round appends, its results ``laid`` -- ``(name, arguments, content)``, each call named
        with ``arguments`` -- in its shape: native, each call's echo then its result in role ``tool``; flat, one
        assistant message, ``said`` (the model's own words, bare) or the runtime's line naming each call, then one
        user message holding every result."""
        if echoes:
            out = []
            for name, arguments, content in laid:
                out.append(_native_call_echo(name, arguments))
                out.append({"role": "tool", "content": content})
            return out
        line = said or "\n".join(rounds.line(name, arguments) for name, arguments, _content in laid)
        return [{"role": "assistant", "content": line},
                {"role": "user", "content": "\n\n".join(content for _name, _arguments, content in laid)}]

    def _round_said(self, rounds, calls, text, echoes):
        """What a round's assistant message says -- the model's own decision text, bare (``rounds.bare``), or None
        for the runtime's line naming each call as decided -- when the room holds the round with each of its
        calls' results at its least; False when even the runtime's line leaves it no room."""
        least = [(name, arguments, rounds.least(name, place))
                 for place, (name, arguments) in enumerate(calls, start=1)]
        own = rounds.bare(text) if text and not echoes else None
        for said in ((own, None) if own else (None,)):
            if sum(rounds.cost(m) for m in self._round_messages(rounds, least, said, echoes)) <= rounds.room():
                return said
        return False

    def _append_round(self, rounds, ran, said, echoes) -> None:
        """Append one round to the transcript, each call named with the arguments it ran with, each result by its
        place in the round: each result laid in turn within what the room leaves it past every other result at
        its least, held to the window's cap of one result; a count the joints make pass the room is given back by
        the last result that shows anything, cut again. A round still past the room -- a call that ran with more
        than it was decided with -- is laid in the form the room was found to hold before its calls ran, each call
        named as decided and each result at its least; one that even then passes it raises."""
        run = [(name, result.arguments if isinstance(result.arguments, dict) else arguments, result)
               for name, arguments, result in ran]
        least = [rounds.least(name, place) for place, (name, _arguments, _result) in enumerate(ran, start=1)]

        def past(named, contents):
            messages = self._round_messages(
                rounds, [(name, arguments, content) for (name, arguments, _r), content in zip(named, contents)],
                said, echoes)
            return messages, sum(rounds.cost(m) for m in messages) - rounds.room()

        _messages, over = past(run, least)
        spare = -over
        laid = []
        for index, (name, arguments, result) in enumerate(run):
            base = rounds.count(least[index])
            cap = max(base, min(rounds.result_cap, base + max(spare, 0)))
            item = rounds.lay(name, index + 1, result.result, cap, arguments)
            spare -= max(rounds.count(item.content) - base, 0)
            laid.append(item)
        named = run
        for _ in range(8):
            messages, over = past(named, [item.content for item in laid])
            shown = [i for i, item in enumerate(laid) if rounds.count(item.content) > rounds.count(least[i])]
            if over <= 0 or not shown:
                break
            i = shown[-1]
            name, arguments, result = run[i]
            laid[i] = rounds.lay(name, i + 1, result.result,
                                 max(rounds.count(least[i]), rounds.count(laid[i].content) - over), arguments)
        messages, over = past(named, [item.content for item in laid])
        if over > 0:
            named = list(ran)
            laid = [rounds.lay(name, index + 1, result.result, rounds.count(least[index]), arguments)
                    for index, (name, arguments, result) in enumerate(run)]
            messages, over = past(named, [item.content for item in laid])
            if over > 0:
                raise RuntimeError("a round's results, each at its least, pass the room its transcript keeps")
        if echoes:
            for position, item in enumerate(laid):
                rounds.append(messages[2 * position])
                rounds.append(messages[2 * position + 1], laid=(item,))
        else:
            rounds.append(messages[0])
            rounds.append(messages[1], laid=tuple(laid))

    def _round_calls(self, calls, approval_fn, on_tool_call, provenance, offered, should_stop, recent):
        """Run one round's calls in order, as the loop off the journal runs them, each judged by ``provenance``:
        ``(ran, outcome)``, ``ran`` each call as decided with its result; ``outcome`` ``stopped``, ``spin`` (a call
        repeating a recent successful one, never run), ``retry`` or ``hard`` (a call that failed), or ``done``."""
        ran = []
        for tool_name, arguments in calls:
            if should_stop():
                return ran, "stopped"
            signature = _call_signature(tool_name, arguments)
            if signature in recent:
                logger.info("No-progress guard: call to %s repeats a recent successful call; stopping the ReAct "
                            "loop", tool_name)
                return ran, "spin"
            call_result = self._execute_tool(tool_name, arguments, "", approval_fn=approval_fn,
                                             **_gate_kwargs(provenance=provenance, offered=offered))
            ran.append((tool_name, arguments, call_result))
            self._notify_tool_call(on_tool_call, call_result)
            if not call_result.success:
                return ran, "retry" if call_result.retryable else "hard"
            recent.append(signature)
        return ran, "done"

    def _stream_rounds(self, message, model, approval_fn, on_tool_call, manifest, should_stop, provenance, rounds):
        """The tool loop of a turn the onion's journal laid, its answer streamed: what ``stream_with_tools`` runs
        when it is handed ``rounds``.

        Every request is the window's messages, byte for byte, then the
        transcript the rounds appended, never rewritten (``rounds.messages``),
        sent with the round's options (``rounds.options``: the window's
        context, and the room the answer keeps past the window, the transcript
        and what the request is told past them) and the turn's keep_alive. A
        model that calls tools natively is offered the same tools on every
        request, the final included, so the head the engine renders never
        changes; a native decision that fails, and a model that is not native,
        ask the structured decision, its instruction joined after the
        request's last message. The transcript is native for a model the
        native replay is allowed for -- per call, the assistant's echo of it
        with the arguments it ran with, then its result in role ``tool`` --
        and flat for any other: per round, one assistant message, the model's
        own decision text, bare, or the runtime's line naming each call as it
        ran, then one user message holding the round's results, so roles
        alternate. Each result is laid by ``rounds.lay``, named by its place in
        the round, defanged, enveloped as a tool's output and cut to what the
        room leaves it (``_append_round``). A round the room cannot hold, each
        result laid at its least, runs none of its calls, and a decision that
        used all its room is never parsed: the loop ends by name
        (``tool_room``). The zero-call reuse, the salvage, the verification
        pass, the no-progress guard and the retries are the loop's own, as off
        the journal. A zero-call decision is the answer, before any tool ran
        or after, as the decision wrote it, its room said by the turn's
        outcome. Otherwise the final streams over the transcript, told in one
        line joined after its last message that no further tool can run
        (``_ANSWER_NOW``), counted, the room the transcript takes keeping it
        (``rounds.reserve``), the same tools offered for the head's sake; the
        salvage's own request is told so too when the loop ended on a guard --
        the room, the no-progress guard, a call that failed for good, the
        retries or the rounds spent. A stream that fails, before or after its
        first words, raises -- no text ever stands in for an answer. The
        return value is the ToolExecutionResult.
        """
        start_time = time.time()
        self._pending_direct_answer = None
        stop = should_stop if should_stop is not None else (lambda: False)
        offered = self._offered_names(manifest)
        available = self._round_tools(manifest)
        backend = _resolve_backend(model)
        if backend is None:
            raise RuntimeError("no inference backend is registered for the tool loop")
        native = bool(available) and ROBUST_TOOLCALLING_AVAILABLE and _calls_tools(model)
        offer = {"tools": native_tool_schemas(available)} if native else {}
        instruction = self._decision_instruction(available)
        echoes: bool | None = None
        rounds.reserve(_ANSWER_NOW)
        tool_calls: list[ToolCallResult] = []
        recent: deque[str] = deque(maxlen=3)
        failures, verified, hints = 0, False, 0
        # Why the loop ended: the model's own decision (``answer``), a stop, or a guard -- the round limit unless
        # another ends it first.
        ended = "rounds"

        def done(response=""):
            return ToolExecutionResult(response=response, tool_calls=tool_calls, model=model,
                                       total_time=time.time() - start_time, verification_hints=hints)

        for _iteration in range(self.max_tool_calls):
            if stop():
                ended = "stopped"
                break
            calls, text, full = self._round_decision(model, backend, rounds, offer, instruction, native)
            if echoes is None:
                # Asked once the model has answered: its engine, which runs by now, tried its template.
                echoes = self._effective_transcript(model) == TOOL_TRANSCRIPT_NATIVE
            if stop():
                ended = "stopped"
                break
            if full:
                # A call cut by its room is never parsed; a direct answer that used it is the answer as it is.
                ended = "answer" if self._pending_direct_answer else "tool_room"
                if ended == "tool_room":
                    rounds.say("tool_room")
                break
            if not calls:
                if not verified and tool_calls:
                    hint = _verification_hint(tool_calls)
                    pair = ({"role": "assistant", "content": rounds.bare(text) if text else "[runtime] No tool call."},
                            {"role": "user", "content": hint or ""})
                    if hint is not None and sum(rounds.cost(m) for m in pair) <= rounds.room():
                        verified = True
                        hints += 1
                        self._pending_direct_answer = None
                        rounds.append(pair[0])
                        rounds.append(pair[1])
                        logger.info("Verification: success criterion not met; running one corrective iteration")
                        continue
                ended = "answer"
                break
            said = self._round_said(rounds, calls, text, echoes)
            if said is False:
                rounds.say("tool_room")
                ended = "tool_room"
                break
            ran, outcome = self._round_calls(calls, approval_fn, on_tool_call, provenance, offered, stop, recent)
            tool_calls.extend(result for _name, _arguments, result in ran)
            if outcome == "stopped" or stop():
                ended = "stopped"
                break
            if ran:
                self._append_round(rounds, ran, said, echoes)
            if outcome in ("spin", "hard"):
                ended = outcome
                break
            if outcome == "retry":
                failures += 1
                if failures >= self.max_tool_retries:
                    ended = "retries"
                    break
                continue
            failures = 0
        if stop():
            self._pending_direct_answer = None
            return done()

        candidate = self._take_direct_answer_candidate()
        answer = None
        if not tool_calls and ROBUST_TOOLCALLING_AVAILABLE:
            answer = self._round_salvage(message, model, backend, rounds, offer, candidate, approval_fn,
                                         on_tool_call, provenance, offered, stop, echoes, tool_calls,
                                         _ANSWER_NOW if ended not in ("answer", "stopped") else "")
        elif ended == "answer" and candidate is not None:
            logger.info("Single-pass reuse: the zero-call decision after the tools is the answer (no final "
                        "generation)")
            answer = candidate
        if stop():
            return done()
        emitted: list[str] = []
        if answer is not None:
            text, dropped = strip_internal_markers(answer)
            if dropped:
                logger.info("Response hygiene: removed %d internal marker line(s) from the final answer", dropped)
            if text:
                emitted.append(text)
                yield text
            return done("".join(emitted))
        yield from self._round_final(model, backend, rounds, offer, emitted, stop)
        return done("".join(emitted))

    def _round_salvage(self, message, model, backend, rounds, offer, candidate, approval_fn, on_tool_call,
                       provenance, offered, stop, echoes, tool_calls, line=""):
        """The salvage of a journal turn that called nothing: the candidate -- the decision's direct answer, or one
        asked for over the window, told ``line`` when one is given -- is the answer, unless calls can be read out of
        it; those that the room holds run, each judged by ``provenance`` as a decided call is, their results join
        the transcript, and None says the final answers over them. A candidate that is the answer and called a
        tool instead is said to have, so the turn that has nothing else to say ends by name."""
        called, heard = 0, None
        if candidate is None:
            options = rounds.options({"temperature": 0.3, **offer}, line)
            try:
                response = backend.generate(model=model, messages=rounds.messages(line), options=options,
                                            keep_alive=rounds.keep_alive)
            except Exception:
                if stop():
                    return None  # the caller reads the same stop, and answers nothing
                raise
            heard = (dict(getattr(response, "extra", None) or {}), options)
            rounds.heard(*heard)
            called = len(getattr(response, "tool_calls", None) or [])
            candidate = getattr(response, "content", "") or ""
        else:
            logger.info("Single-pass reuse: the zero-call decision answer is reused as the final answer (no second "
                        "generation)")

        def answered(text):
            if called:
                rounds.heard(dict(heard[0], tool_calls=called), heard[1], final=True)
            return text

        names = {t.name for t in self.registry.list_available()} if self.registry else set()
        salvaged = transpile_intent(candidate, message, names)
        if not salvaged or stop():
            return answered(candidate)
        if self._round_said(rounds, salvaged, None, echoes) is False:
            rounds.say("tool_room")
            return answered(candidate)
        logger.info("Salvaged %d tool call(s) from a narrated response", len(salvaged))
        ran = []
        for tool_name, arguments in salvaged:
            if stop():
                break
            call_result = self._execute_tool(tool_name, arguments, "intent-transpiled", approval_fn=approval_fn,
                                             **_gate_kwargs(provenance=provenance, offered=offered))
            ran.append((tool_name, arguments, call_result))
            tool_calls.append(call_result)
            self._notify_tool_call(on_tool_call, call_result)
            if not call_result.success:
                break
        if ran and not stop():
            self._append_round(rounds, ran, None, echoes)
        return None

    def _round_final(self, model, backend, rounds, offer, emitted, stop):
        """The final of a journal turn, streamed over the window and its transcript with the round's tools, told
        that no further tool can run (``_ANSWER_NOW``), its echoed markers filtered, until the turn's stop; the
        engine's report of it heard, whether it called a tool among them. A stream that fails raises: after its
        first words as a cut answer."""
        options = rounds.options({"temperature": 0.3, **offer}, _ANSWER_NOW)
        marker_filter = StreamMarkerFilter() if RESPONSE_HYGIENE_AVAILABLE else None
        produced = False
        try:
            for chunk in backend.stream(model=model, messages=rounds.messages(_ANSWER_NOW), options=options,
                                        keep_alive=rounds.keep_alive):
                if stop():
                    return
                extra = getattr(chunk, "extra", None)
                if getattr(chunk, "done", False) or (isinstance(extra, dict) and extra.get("tool_calls")):
                    rounds.heard(extra, options, final=True)
                content = getattr(chunk, "content", "")
                if not content:
                    continue
                produced = True
                out = marker_filter.feed(content) if marker_filter else content
                if out:
                    emitted.append(out)
                    yield out
        except Exception as exc:
            if produced:
                raise CutAnswerError(str(exc)) from exc
            raise
        tail = marker_filter.flush() if marker_filter else ""
        if tail:
            emitted.append(tail)
            yield tail
        if marker_filter is not None and marker_filter.dropped:
            logger.info("Response hygiene: removed %d internal marker line(s) from the streamed answer",
                        marker_filter.dropped)

    def _resolve_direct_answer_reuse(self) -> bool:
        """Whether the single-pass reuse is enabled.

        Reads the user preference when the config seam is importable; any
        failure or absence keeps it ON, so the optimization applies by
        default and only an explicit opt-out disables it.
        """
        try:
            from .config import config
            return bool(config.get_user_preference(
                "tool_direct_answer_reuse", True,
            ))
        except Exception:
            return True

    def _take_direct_answer_candidate(self) -> str | None:
        """Drain the stashed zero-call answer; return it only if reusable.

        The slot is ALWAYS cleared (so it never leaks past the turn),
        independent of eligibility. None is returned -- and the historical
        generation path runs -- when there is nothing stashed, when the
        reuse is opted out, or when the content is empty once the internal
        scaffold is stripped. The RAW text is returned otherwise: the single
        hygiene pass happens downstream, exactly where the generated answer
        would also be cleaned, so reuse and generation share one code path.
        """
        raw = self._pending_direct_answer
        self._pending_direct_answer = None
        if not raw:
            return None
        if not self._resolve_direct_answer_reuse():
            return None
        cleaned, _ = strip_internal_markers(raw)
        if not cleaned.strip():
            return None
        return raw

    def _salvage_from_narration(
        self,
        message: str,
        _model: str,
        context_messages: list[dict],
        tool_calls: list["ToolCallResult"],
        tool_results_context: list[str],
        approval_fn: Callable[[str, dict], bool] | None,
        on_tool_call: Callable[["ToolCallResult"], None] | None,
        candidate: str | None = None,
        should_stop: Callable[[], bool] | None = None,
        provenance=None,
        offered=None,
    ) -> str | None:
        """Layer 2b -- deterministic salvage when no tool fired.

        A salvaged call meets the same gate as a decided one: it is judged
        by ``provenance`` and refused when its tool is outside ``offered``.

        The model may have narrated code/commands in prose instead of calling
        a tool. A candidate answer is generated; when tool calls can be
        transpiled out of it they are executed (mutating ``tool_calls`` and
        ``tool_results_context`` in place) and None is returned so the caller
        produces a fresh final answer over the results. When nothing can be
        salvaged the candidate itself is returned as the final answer.

        when ``candidate`` is supplied (the zero-call decision already
        carried a direct answer), it is reused verbatim instead of paying a
        second generation. The transpile safety net still runs on it, so a
        narrated tool action is executed exactly as before; only the
        redundant generation is skipped.

        ``should_stop`` is the turn's stop: a salvaged tool never runs once
        it is set, so a Stop pressed while the candidate was being generated
        executes nothing; None is then returned and the caller, which checks
        the stop again, makes no final generation either.
        """
        if candidate is not None:
            logger.info(
                "Single-pass reuse: the zero-call decision answer is reused "
                "as the final answer (no second generation)"
            )
        else:
            candidate = self._generate_final_response(
                message, _model, [], [], context_messages,
            )
        available_names = (
            {t.name for t in self.registry.list_available()}
            if self.registry else set()
        )
        salvaged = transpile_intent(candidate, message, available_names)
        if not salvaged:
            return candidate
        logger.info(
            "Salvaged %d tool call(s) from a narrated response",
            len(salvaged),
        )
        for tool_name, arguments in salvaged:
            if should_stop is not None and should_stop():
                break
            call_result = self._execute_tool(
                tool_name, arguments, "intent-transpiled",
                approval_fn=approval_fn,
                **_gate_kwargs(provenance=provenance, offered=offered),
            )
            tool_calls.append(call_result)
            self._notify_tool_call(on_tool_call, call_result)
            tool_results_context.append(
                f"[environment] tool call by assistant: "
                f"{call_result.tool_name}\n"
                f"Arguments: {call_result.arguments}\n"
                f"Result: {call_result.result}"
            )
            if not call_result.success:
                break
        return None

    def _ask_llm_for_tool(
        self,
        message: str,
        model: str,
        tools_prompt: str,
        previous_results: list[str],
        context_messages: list[dict],
    ) -> ToolDecision | None:
        """Ask the LLM which tool to use via the StructuredOutputEngine.

        Returns:
            ToolDecision, or None on error
        """
        if not STRUCTURED_OUTPUT_AVAILABLE or self.structured_engine is None:
            return None

        # Build the messages
        messages = list(context_messages)

        # Add previous results if this is a subsequent iteration
        if previous_results:
            results_text = "\n\n".join(previous_results)
            user_content = (
                f"{message}\n\n"
                f"{ENV_RESULTS_HEADER}\n{results_text}\n\n"
                f"Based on these results, do you need another tool? "
                f'If not, set tool_name to "none". Never attribute these '
                f"tool actions to the user."
            )
        else:
            user_content = message

        messages.append({"role": "user", "content": user_content})

        # Structured call
        result = self.structured_engine.generate_structured(
            messages=messages,
            schema=ToolDecision,
            model=model,
            extra_system_prompt=tools_prompt,
            temperature=0.0,
            max_retries=2,
            around=_with_context,
        )

        if result.success and result.data:
            return result.data
        return None

    def _decide_tools(
        self,
        message: str,
        model: str,
        context_messages: list[dict],
        previous_results: list[str],
        force: bool = False,
        native_transcript: list[dict] | None = None,
        manifest=None,
        should_stop: Callable[[], bool] | None = None,
    ) -> list[tuple[str, dict]]:
        """Decide which tool(s) to call next; an empty list means stop.

        Layer 1: native Ollama function-calling for capable models -- it matches
        what the model was trained on, so selection is far more reliable, and
        parallel calls come for free. Layer 2a: when a capable model declines
        but ``force`` is set, an enum-constrained format= schema (no "none")
        guarantees a selection. Non-capable models, or any failure, fall back to
        the existing format= ToolDecision path with unchanged behavior.
        ``should_stop`` is the turn's stop: once the native call returns, a
        stopped turn makes no second model call (neither the forced one nor
        the fallback), and its caller runs no tool.
        """
        # With a capability manifest the decision sees ITS tool set -- the
        # per-request truth (mode, killswitch, overrides already applied);
        # otherwise the live availability view, unchanged legacy behavior.
        if manifest is not None:
            available = list(getattr(manifest, "tools", ()) or ())
        else:
            available = self.registry.list_available() if self.registry else []
        if not available:
            return []
        manifest_block = (
            getattr(manifest, "prompt_block", "") if manifest is not None else ""
        )

        use_native = (
            ROBUST_TOOLCALLING_AVAILABLE
            and _calls_tools(model)
        )
        if use_native:
            messages = self._build_decision_messages(
                message, context_messages, previous_results,
                native_transcript, model=model,
            )
            if manifest_block:
                messages = (
                    [{"role": "system", "content": manifest_block}] + messages
                )
            calls = self._native_tool_decision(
                messages, model, native_tool_schemas(available),
            )
            if should_stop is not None and should_stop():
                return calls
            resp = self._last_native_response
            if resp is not None:
                if calls:
                    return calls
                if force:
                    forced = self._enum_force_tool(
                        messages, model, [t.name for t in available],
                        tools=available,
                    )
                    return [forced] if forced else []
                # A capable model that called nothing is done. It usually
                # carries its direct answer here: stash it so the
                # caller can reuse it as the final answer rather than paying
                # a second generation. Only in the non-forced branch: a
                # forced decision needs a tool, so there is no answer to
                # reuse.
                self._pending_direct_answer = _extract_message_content(resp)
                return []

        # Fallback: the existing format= ToolDecision path. With a manifest,
        # the decision prompt carries the same truth as the native path: the
        # capability block plus the manifest-filtered tool descriptions.
        if manifest is not None:
            base_prompt = (
                self.registry.get_tools_prompt(tools=available)
                if self.registry else ""
            )
            tools_prompt = (
                f"{manifest_block}\n\n{base_prompt}" if manifest_block
                else base_prompt
            )
        else:
            tools_prompt = self.registry.get_tools_prompt()
        decision = self._ask_llm_for_tool(
            message, model, tools_prompt,
            previous_results, context_messages,
        )
        if decision is None or decision.tool_name in ("none", ""):
            return []
        return [(decision.tool_name, decision.arguments)]

    def _effective_transcript(self, model: str | None) -> str:
        """The transcript mode this run actually gets, for this model.

        The single place where the native replay can be turned on, so every
        activation path is judged by the same rule. A flat request is
        returned untouched and never consults the allowlist. A native mode
        set explicitly by the caller (the eval harness) is used as given --
        that channel is inert by default and is what makes the comparison
        measurable. A native mode coming from the configuration is honored
        only for a model the allowlist names: an absent, malformed or
        unreadable allowlist, and any model it does not name, keep the flat
        reconstruction. Where nothing was set, a model run from a file whose
        template writes calls and their results is replayed in it
        (``_replays_calls``), and every other one is flat.
        """
        if self.tool_transcript != TOOL_TRANSCRIPT_NATIVE:
            if not self._transcript_explicit and _replays_calls(model):
                return TOOL_TRANSCRIPT_NATIVE
            return self.tool_transcript
        if self._transcript_explicit:
            return TOOL_TRANSCRIPT_NATIVE
        allowed = _allowed_transcript_models()
        if allowed is None:
            return TOOL_TRANSCRIPT_FLAT
        name = (model or "").strip()
        if name and name in allowed:
            return TOOL_TRANSCRIPT_NATIVE
        return TOOL_TRANSCRIPT_FLAT

    def _build_decision_messages(
        self,
        message: str,
        context_messages: list[dict],
        previous_results: list[str],
        native_transcript: list[dict] | None = None,
        model: str | None = None,
    ) -> list[dict]:
        """Assemble the chat messages for a tool decision (with prior results).

        In native mode the transcript (user message, assistant tool_calls
        echoes, role "tool" results) is replayed as-is -- the format the
        model was trained on -- instead of being folded into one rebuilt
        user message.
        """
        if (
            native_transcript
            and self._effective_transcript(model) == TOOL_TRANSCRIPT_NATIVE
        ):
            messages = list(context_messages)
            messages.extend(native_transcript)
            return messages
        messages = list(context_messages)
        if previous_results:
            results_text = "\n\n".join(previous_results)
            content = (
                f"{message}\n\n"
                f"{ENV_RESULTS_HEADER}\n{results_text}\n\n"
                f"Call the next tool if needed; otherwise answer directly. "
                f"Never attribute these tool actions to the user."
            )
        else:
            content = message
        messages.append({"role": "user", "content": content})
        return messages

    def _native_tool_decision(
        self, messages: list[dict], model: str, tools: list[dict],
    ) -> list[tuple[str, dict]]:
        """Ask the registry's backend for native tool calls.

        The tool schemas travel as an engine option, so the registry's
        admission, provenance and schema handling apply to this head like
        any other. ``_last_native_response`` keeps the client-shaped payload
        when a backend answered -- the caller reads a direct answer from it
        -- and is None when no backend served, which is the signal to take
        the structured fallback. An empty list is both "no backend" and "the
        model called nothing"; the payload tells them apart.
        """
        self._last_native_response = None
        backend = _resolve_backend(model)
        if backend is None:
            logger.warning(
                "Native tool decision: no inference backend is registered; "
                "falling back to format=",
            )
            return []
        try:
            with _with_context(model, messages, {"temperature": 0.0, "tools": tools}) as options:
                response = backend.generate(model=model, messages=messages, options=options)
        except Exception as e:
            logger.warning(
                "Native tool call failed (%s); falling back to format=", e,
            )
            return []
        payload = _payload(response)
        self._last_native_response = payload
        return parse_native_tool_calls(payload)

    def _enum_force_tool(
        self, messages: list[dict], model: str, tool_names: list[str],
        tools: list | None = None,
    ) -> tuple[str, dict] | None:
        """Force a tool selection via a constrained schema.

        With the tool definitions in hand the schema is one branch per tool
        -- the name as a constant, the tool's own parameter schema for the
        arguments -- so the sampler cannot produce a call the tool cannot
        take. With names only, the enum schema: it excludes "none", so the
        sampler cannot decline, and leaves the arguments free. Either way
        the schema travels as an engine option through the registry.
        """
        schema = (
            constrained_decision_schema(tools) if tools
            else forced_decision_schema(tool_names)
        )
        backend = _resolve_backend(model)
        if backend is None:
            logger.warning(
                "Enum-force tool selection: no inference backend is registered",
            )
            return None
        try:
            with _with_context(model, messages, {"temperature": 0.0, "schema": schema}) as options:
                response = backend.generate(model=model, messages=messages, options=options)
            raw = response.content
            data = json.loads(raw)
            name = data.get("tool_name")
            if name in tool_names:
                args = data.get("arguments")
                return (name, args if isinstance(args, dict) else {})
        except Exception as e:
            logger.warning("Enum-force tool selection failed: %s", e)
        return None

    def _offered_names(self, manifest) -> frozenset[str] | None:
        """The names of the tools a turn offered: its manifest's, or the live availability view."""
        if manifest is not None:
            return frozenset(t.name for t in (getattr(manifest, "tools", ()) or ()))
        if not self.registry:
            return None
        return frozenset(t.name for t in self.registry.list_available())

    def _execute_tool(
        self, tool_name: str, arguments: dict[str, Any],
        reasoning: str = "",
        approval_fn: Callable[[str, dict], bool] | None = None,
        *,
        provenance=None,
        offered=None,
    ) -> ToolCallResult:
        """Execute a single tool call.

        The call is resolved first -- its tool found, its near-miss argument
        names repaired, its defaults filled, its values checked -- and then
        meets the provenance gate on exactly the arguments the handler would
        receive: refused when its tool is outside ``offered`` or its class is
        not permitted in the machine's mode, read now; put to the approval
        hook, with the label of each argument, when one is armed or the mode
        asks for it (to the turn's own way to ask when no hook is armed), and
        refused when it must be asked and the turn has no way to ask; held to
        the network policy when it reaches the network. ``provenance`` is the
        turn's (None endorses nothing). The handler receives exactly the
        arguments the gate judged.
        """
        start_time = time.time()

        # Pre-execution approval hook (Bulbe mode tool call approval).
        # An explicit per-invocation approval_fn takes precedence
        # over the legacy process-wide pre_tool_call_hook attribute. Binding the
        # gate to the call (not a shared attribute) means two concurrent Bulbe
        # generation threads cannot clobber each other's hook or drop the gate
        # when one of them finishes. With the provenance gate loaded the hook
        # is asked by the gate, after resolution; without it, first, as before.
        hook = approval_fn if approval_fn is not None else self.pre_tool_call_hook
        gate = _gate()
        if hook is not None and gate is None:
            try:
                approved = hook(tool_name, arguments)
                if not approved:
                    return ToolCallResult(
                        tool_name=tool_name,
                        arguments=arguments,
                        result="Tool call denied by approval gate",
                        success=False,
                        execution_time=time.time() - start_time,
                        reasoning=reasoning,
                    )
            except Exception as hook_exc:
                # Fail-secure: deny on hook error
                return ToolCallResult(
                    tool_name=tool_name,
                    arguments=arguments,
                    result=f"Tool call denied (approval error: {hook_exc})",
                    success=False,
                    execution_time=time.time() - start_time,
                    reasoning=reasoning,
                )

        # Verify the tool exists and is available
        tool = self.registry.get(tool_name) if self.registry else None
        if tool is None:
            return ToolCallResult(
                tool_name=tool_name,
                arguments=arguments,
                result=f"Tool not found: {tool_name}",
                success=False,
                execution_time=time.time() - start_time,
                reasoning=reasoning,
            )

        if not tool.enabled:
            return ToolCallResult(
                tool_name=tool_name,
                arguments=arguments,
                result=f"Tool disabled: {tool_name}",
                success=False,
                execution_time=time.time() - start_time,
                reasoning=reasoning,
            )

        if tool.handler is None:
            return ToolCallResult(
                tool_name=tool_name,
                arguments=arguments,
                result=f"No handler for tool: {tool_name}",
                success=False,
                execution_time=time.time() - start_time,
                reasoning=reasoning,
            )

        # Lot 3: auto-repair near-miss argument names (path -> filename, code ->
        # content, etc.) before resolving, so a slightly mis-keyed call succeeds
        # instead of failing on a missing required parameter.
        if ROBUST_TOOLCALLING_AVAILABLE:
            arguments = repair_arguments(list(tool.parameters), arguments)

        # Apply default values for optional parameters
        resolved_args = {}
        for param_name, param_def in tool.parameters.items():
            if param_name in arguments:
                resolved_args[param_name] = arguments[param_name]
            elif not param_def.required and param_def.default is not None:
                resolved_args[param_name] = param_def.default

        # Verify the required parameters
        for param_name, param_def in tool.parameters.items():
            if param_def.required and param_name not in resolved_args:
                return ToolCallResult(
                    tool_name=tool_name,
                    arguments=arguments,
                    result=(
                        f"Missing required parameter: {param_name}. "
                        f"Provide it and call the tool again."
                    ),
                    success=False,
                    retryable=True,
                    execution_time=time.time() - start_time,
                    reasoning=reasoning,
                )

        # A structurally invalid call never reaches the handler: a value of
        # the wrong type is refused by name, and the model may fix its call.
        if ROBUST_TOOLCALLING_AVAILABLE:
            errors = validate_arguments(tool, resolved_args)
            if errors:
                return ToolCallResult(
                    tool_name=tool_name,
                    arguments=arguments,
                    result=(
                        "Invalid argument(s): " + "; ".join(errors)
                        + ". Fix the call and try again."
                    ),
                    success=False,
                    retryable=True,
                    execution_time=time.time() - start_time,
                    reasoning=reasoning,
                )

        # The provenance gate, on the arguments the handler would receive.
        gate_record = None
        if gate is not None:
            defaults = {
                name: param.default for name, param in tool.parameters.items()
                if not param.required and param.default is not None
            }
            verdict = gate.check(
                tool_name, resolved_args, provenance, defaults=defaults,
                network=bool(getattr(tool, "network", False)), offered=offered,
                approval=hook,
            )
            gate_record = verdict.metadata()
            if not verdict.allowed:
                return ToolCallResult(
                    tool_name=tool_name,
                    arguments=verdict.arguments,
                    result=verdict.message,
                    success=False,
                    execution_time=time.time() - start_time,
                    reasoning=reasoning,
                    provenance=gate_record,
                )
            resolved_args = verdict.arguments

        # Execute the handler
        try:
            with _tool_alone():
                result_str = tool.handler(**resolved_args)
            execution_time = time.time() - start_time

            return ToolCallResult(
                tool_name=tool_name,
                arguments=resolved_args,
                result=str(result_str),
                success=True,
                execution_time=execution_time,
                reasoning=reasoning,
                provenance=gate_record,
            )

        except Exception as e:
            logger.error(f"Erreur execution outil {tool_name}: {e}")
            return ToolCallResult(
                tool_name=tool_name,
                arguments=resolved_args,
                result=(
                    f"Execution error: {e}. "
                    f"Adjust the arguments or approach and retry."
                ),
                success=False,
                retryable=True,
                execution_time=time.time() - start_time,
                reasoning=reasoning,
                provenance=gate_record,
            )

    def _final_messages(
        self,
        message: str,
        tool_results_context: list[str],
        context_messages: list[dict],
        native_transcript: list[dict] | None = None,
        manifest_block: str = "",
        model: str | None = None,
    ) -> list[dict]:
        """Chat messages for the final user-facing answer.

        The attribution system message leads: the model must report the tool
        actions as its own, never as something the user did. Shared by the
        single-shot and streaming fronts so both carry identical framing.

        When a capability block is present it is pinned right after the
        attribution message, so the FINAL generation knows what it could
        call this turn; an empty block is the exact prior behavior.

        In native mode the conversation ends on the last role "tool" message
        with no synthetic user turn -- the trained final-answer position --
        and the leading system message carries the reporting instruction.
        """
        lead: list[dict] = [
            {"role": "system", "content": FINAL_ANSWER_SYSTEM_PROMPT},
        ]
        if manifest_block:
            lead.append({"role": "system", "content": manifest_block})
        if (
            native_transcript
            and self._effective_transcript(model) == TOOL_TRANSCRIPT_NATIVE
        ):
            messages = list(lead)
            messages.extend(context_messages)
            messages.extend(native_transcript)
            return messages
        messages = list(lead)
        messages.extend(context_messages)

        if tool_results_context:
            results_text = "\n\n".join(tool_results_context)
            messages.append({
                "role": "user",
                "content": (
                    f"{message}\n\n"
                    f"{ENV_RESULTS_HEADER}\n{results_text}\n\n"
                    f"Write the final user-facing answer, reporting in "
                    f"first person what you did and what the results were."
                ),
            })
        else:
            messages.append({"role": "user", "content": message})
        return messages

    def _stream_final_response(self, messages: list[dict], model: str):
        """Stream the final answer's raw chunks for the given messages.

        Falls back to a single-shot generation (yielded once) when the
        backend cannot stream, so the streaming front never loses the answer.
        A stream that fails once it produced words raises ``CutAnswerError``
        instead, whatever of them a filter still holds: a cut answer is never
        completed with another one.
        """
        backend = _resolve_backend(model)
        if backend is None:
            yield FailedAnswer("Cannot generate response: no inference backend is registered.")
            return
        try:
            produced = False
            with _with_context(model, messages, {"temperature": 0.3}) as options:
                for chunk in backend.stream(model=model, messages=messages, options=options):
                    content = getattr(chunk, "content", "")
                    if content:
                        produced = True
                        yield content
            if produced:
                return
        except Exception as exc:
            if produced:
                raise CutAnswerError(str(exc)) from exc
            logger.warning(
                "Streaming final response failed (%s); falling back to a "
                "single-shot generation", exc,
            )
        try:
            with _with_context(model, messages, {"temperature": 0.3}) as options:
                response = backend.generate(model=model, messages=messages, options=options)
            yield response.content
        except Exception as exc:
            logger.error(f"Final response generation error: {exc}")
            yield FailedAnswer(f"Error generating response: {exc}")

    def _generate_final_response(
        self,
        message: str,
        model: str,
        tool_calls: list[ToolCallResult],
        tool_results_context: list[str],
        context_messages: list[dict],
        native_transcript: list[dict] | None = None,
        manifest_block: str = "",
    ) -> str:
        """Generate the final LLM response integrating tool results.

        If no tools were called, generate a direct response.
        """
        backend = _resolve_backend(model)
        if backend is None:
            # Degrade by name: assemble raw results, never call the client.
            if tool_results_context:
                return "\n\n".join(tool_results_context)
            return FailedAnswer("Cannot generate response: no inference backend is registered.")

        messages = self._final_messages(
            message, tool_results_context, context_messages,
            native_transcript, manifest_block=manifest_block,
            model=model,
        )

        try:
            with _with_context(model, messages, {"temperature": 0.3}) as options:
                response = backend.generate(model=model, messages=messages, options=options)
            return response.content
        except Exception as e:
            logger.error(f"Final response generation error: {e}")
            # Fallback with raw results
            if tool_results_context:
                return (
                    "I encountered an error generating the final response, "
                    "but here are the tool results:\n\n"
                    + "\n\n".join(tool_results_context)
                )
            return FailedAnswer(f"Error generating response: {e}")


# =============================================================================
# SINGLETON
# =============================================================================

tool_executor = ToolExecutor()
