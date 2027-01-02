#!/usr/bin/env python3
"""
AGENTIC EXECUTOR - OPTI-OIGNON
==============================

Unified agentic executor -- the single entry point that orchestrates
every available capability: tool calling, code verification,
thinking mode, and web search.

Analyzes the user request via the StructuredOutputEngine to
automatically determine the optimal pipeline, then delegates
execution to the specialized components.

Architecture:
    User message
        |
        v
    Task analysis (TaskAnalysis via StructuredOutputEngine)
        |
        +--> Simple question       --> Direct Executor
        |
        +--> Tools needed          --> ToolExecutor (ReAct loop)
        |
        +--> Code question         --> Executor + Verification
        |
        +--> Complex question      --> Think mode + optional tools
        |
        +--> Web search            --> Web search + LLM synthesis

Comments, docstrings, and log literals are English by project rule;
the French detection keywords below are functional data and stay. The
per-invocation approval_fn is threaded through the tools and
think+tools dispatch.

Author: Leon
"""

import copy
import logging
import os
import threading
import time
import weakref
from collections.abc import Callable, Generator, Iterable
from contextlib import nullcontext
from typing import Any

# Conditional import of the existing Executor
try:
    from .executor import Executor
    from .executor import executor as _default_executor
    from .router import RoutingResult
    EXECUTOR_AVAILABLE = True
except ImportError:
    EXECUTOR_AVAILABLE = False
    _default_executor = None
    Executor = None
    RoutingResult = None

# The onion's switch as the chat executor reads it, and the loop a turn of the
# tools pipeline it lays is handed. Imported on their own: an executor without
# them lays no tool turn, and the tools pipeline builds its own context.
try:
    from .inference_backend import turn_call as _turn_call
except Exception:  # a backend that knows no turn: each call goes as it is asked
    _turn_call = None
try:
    from .response_hygiene import StreamMarkerFilter as _StreamMarkerFilter
except Exception:
    _StreamMarkerFilter = None
try:
    from .executor import ToolLoop as _ToolLoop
    from .executor import journal_on as _journal_on
except ImportError:
    _ToolLoop = None
    _journal_on = None
# What follows the save a pipeline makes of a turn it answered itself: on the
# journal path, the turn offered to the memory's write side. Imported on its
# own: an executor without it offers nothing after a pipeline's save.
try:
    from .executor import offer_saved_turn as _offer_saved_turn
except ImportError:
    _offer_saved_turn = None
try:
    from .executor import note_stored as _note_stored
except ImportError:
    _note_stored = None
# What a pipeline that saves an answer itself keeps of its quotations, read in
# every passage its calls were given.
try:
    from .executor import keep_quotations as _keep_quotations
    from .executor import passages_read as _passages_read
except ImportError:
    _keep_quotations = _passages_read = None

# A question that is computed is worked out by a program (``worked_answers``)
try:
    from . import worked_answers as _worked
    from .code_executor import code_executor as _code_executor
    from .tool_executor import ToolCallResult as _WorkedCall
    from .tool_executor import ask_aside as _ask_aside
except ImportError:
    _worked = None
try:
    from .executor import standing_context as _standing_context
except ImportError:
    _standing_context = None

# Conditional import of the ToolExecutor
try:
    from .tool_executor import (
        CutAnswerError as _CutAnswerError,
    )
    from .tool_executor import (
        ToolCallResult,
        ToolExecutionResult,
        ToolExecutor,
    )
    from .tool_executor import (
        tool_executor as _default_tool_executor,
    )
    TOOL_EXECUTOR_AVAILABLE = True
except ImportError:
    TOOL_EXECUTOR_AVAILABLE = False
    _default_tool_executor = None
    ToolExecutor = None
    ToolExecutionResult = None
    ToolCallResult = None

    class _CutAnswerError(RuntimeError):
        """Stands in for the tool executor's cut answer while it is absent: nothing raises it then."""

# Capability gate for the think=True/400 guard (option A). Stdlib-only primitive;
# guarded like the rest so a non-thinking active model is never sent think=True.
# If absent, thinking_available defaults True at the call site (no behavior change
# relative to the pre-guard baseline).
try:
    from .tool_calling import model_supports_thinking
    THINKING_GATE_AVAILABLE = True
except ImportError:
    THINKING_GATE_AVAILABLE = False

# Matching normalization (accent-stripped, apostrophe-folded, lowercased) so
# the keyword heuristics match accented French phrasings against their
# unaccented entries. Stdlib-only, guarded like the other seams; absence
# degrades to plain lowercasing (the previous behavior).
try:
    from .response_hygiene import normalize_for_match as _normalize_for_match
except ImportError:
    def _normalize_for_match(text: str) -> str:
        return (text or "").lower()

# The provenance gate's turn record. The package always carries it; loaded
# alone without it, the tool loop is handed no provenance and runs as before.
try:
    from . import provenance as _provenance
except Exception:
    _provenance = None

# Conditional import of the StructuredOutputEngine
try:
    from .structured_output import (
        StructuredOutputEngine,
        TaskAnalysis,
    )
    from .structured_output import (
        structured_output_engine as _default_structured_engine,
    )
    STRUCTURED_OUTPUT_AVAILABLE = True
except ImportError:
    STRUCTURED_OUTPUT_AVAILABLE = False
    _default_structured_engine = None
    StructuredOutputEngine = None
    TaskAnalysis = None

# Conditional import of the VerificationEngine
try:
    from .verification import (
        VerificationResult,
    )
    from .verification import (
        verification_engine as _default_verification_engine,
    )
    VERIFICATION_AVAILABLE = True
except ImportError:
    VERIFICATION_AVAILABLE = False
    _default_verification_engine = None
    VerificationResult = None

# Conditional import of the ReasoningEngine
try:
    from .reasoning import (
        ReasoningConfig,
        ReasoningEngine,
        ReasoningResult,
        ReasoningStep,
    )
    from .reasoning import (
        reasoning_engine as _default_reasoning_engine,
    )
    REASONING_AVAILABLE = True
except ImportError:
    REASONING_AVAILABLE = False
    _default_reasoning_engine = None
    ReasoningEngine = None
    ReasoningResult = None
    ReasoningStep = None
    ReasoningConfig = None

# Conditional import of the ConsensusEngine
try:
    from .consensus import (
        ConsensusConfig,
        ConsensusEngine,
        ConsensusResult,
    )
    from .consensus import (
        ModelResponse as ConsensusModelResponse,
    )
    from .consensus import (
        consensus_engine as _default_consensus_engine,
    )
    CONSENSUS_AVAILABLE = True
except ImportError:
    CONSENSUS_AVAILABLE = False
    _default_consensus_engine = None
    ConsensusEngine = None
    ConsensusResult = None
    ConsensusConfig = None
    ConsensusModelResponse = None

# Conditional import of the SelfCorrectionEngine
try:
    from .self_correction import (
        SelfCorrectionConfig,
        SelfCorrectionEngine,
        SelfCorrectionResult,
    )
    from .self_correction import (
        self_correction_engine as _default_self_correction_engine,
    )
    SELF_CORRECTION_AVAILABLE = True
except ImportError:
    SELF_CORRECTION_AVAILABLE = False
    _default_self_correction_engine = None
    SelfCorrectionEngine = None
    SelfCorrectionResult = None
    SelfCorrectionConfig = None

# Conditional import of the CascadingInference
try:
    from .cascading import (
        CascadeResult,
        CascadingInference,
    )
    from .cascading import (
        cascading_inference as _default_cascading_inference,
    )
    CASCADING_INFERENCE_AVAILABLE = True
except ImportError:
    CASCADING_INFERENCE_AVAILABLE = False
    _default_cascading_inference = None
    CascadingInference = None
    CascadeResult = None

# Conditional import of the SpeculativeGenerator
try:
    from .speculative import (
        SpeculativeGenerator,
        SpeculativeResult,
    )
    from .speculative import (
        speculative_generator as _default_speculative_generator,
    )
    SPECULATIVE_GENERATION_AVAILABLE = True
except ImportError:
    SPECULATIVE_GENERATION_AVAILABLE = False
    _default_speculative_generator = None
    SpeculativeGenerator = None
    SpeculativeResult = None

# Conditional import of the ToolRegistry (security)
try:
    from .tool_registry import tool_registry as _default_tool_registry
    TOOL_REGISTRY_AVAILABLE = True
except ImportError:
    TOOL_REGISTRY_AVAILABLE = False
    _default_tool_registry = None

# The label of what a turn was written in sight of (see
# ``untrusted_context.labelled``). With no label helpers every answer a
# pipeline saves is legacy: the closed position, never a clean one.
try:
    from .agent.untrusted_context import join_labels as _join_labels
    from .agent.untrusted_context import message_label as _message_label
    from .agent.untrusted_context import user_turn_label as _user_turn_label
except ImportError:
    def _join_labels(labels):
        context, lineage = set(), set()
        for part_context, part_lineage in labels:
            context.update(part_context)
            lineage.update(part_lineage)
        return sorted(context), sorted(lineage)

    def _message_label(message):
        return ["legacy"], []

    def _user_turn_label(content, origin, segments):
        return ["legacy"], []

# Conditional import of the capability manifest (per-request tool truth)
try:
    from .capability_manifest import build_manifest
    CAPABILITY_MANIFEST_AVAILABLE = True
except ImportError:
    CAPABILITY_MANIFEST_AVAILABLE = False
    build_manifest = None

logger = logging.getLogger(__name__)


def _answer_metadata(model, turn) -> dict:
    """What an answer a pipeline saves itself keeps beside its text: its
    model, and, when the executor's call on its run wrote them, the facts of
    its project's context (closed forms, never a name), the pages of its
    web search and what it quotes of its project's files -- as the executor's own saves keep them."""
    results = getattr(turn, "results", None)
    kept = results if isinstance(results, dict) else {}
    return {"model": model, **{key: kept[key] for key in ("project_context", "web_sources", "quotations")
                              if kept.get(key)}}


# =============================================================================
# PIPELINE CONSTANTS
# =============================================================================

PIPELINE_DIRECT = "direct"
# The context a question asked before the answer is asked in, so the model is not loaded twice: the onion's own rung.
_WORKED_CONTEXT = 16384
PIPELINE_TOOLS = "tools"
PIPELINE_CODE_VERIFY = "code_verify"
PIPELINE_THINK = "think"
PIPELINE_WEB_SEARCH = "web_search"
PIPELINE_THINK_TOOLS = "think_tools"
PIPELINE_REASONING = "reasoning"
PIPELINE_CONSENSUS = "consensus"
PIPELINE_SELF_CORRECT = "self_correct"
PIPELINE_CASCADING = "cascading"
PIPELINE_SPECULATIVE = "speculative"


# =============================================================================
# COMPLEXITY ANALYSIS -- FAST HEURISTICS
# =============================================================================

# The keyword lists below are DETECTION DATA: the French entries match
# French user phrasings and are deliberately kept.

# Tool-need detection keywords
_TOOL_KEYWORDS = [
    "search", "cherche", "find", "look up", "what is the latest",
    "current", "today", "actualite", "news", "search",
    "run", "execute", "calcul", "compute", "test this code",
    "lance", "essaie ce code", "execute ce code",
    "read file", "write file", "list files", "lis le fichier",
    "ecris dans", "liste les fichiers", "show me the file",
]

# Web-search keywords
_WEB_SEARCH_KEYWORDS = [
    "search", "cherche sur", "google", "find online", "latest news",
    "actualite", "what happened", "recent", "aujourd'hui", "today",
    "current price", "weather", "meteo",
]

# Code keywords
_CODE_KEYWORDS = [
    "code", "python", "script", "function", "classe", "class",
    "def ", "import ", "library", "package", "bug", "error",
    "debug", "fix", "compile", "syntax", "r script", "ggplot",
    "tidyverse", "dataframe", "pandas", "numpy", "matplotlib",
]

# Complexity keywords (favour the think mode)
_COMPLEXITY_KEYWORDS = [
    "explain", "compare", "analyze", "architecture", "design",
    "optimize", "refactor", "why", "how does", "pros and cons",
    "tradeoff", "strategy", "plan", "step by step",
    "explique", "compare", "analyse", "pourquoi", "comment",
    "avantages", "inconvenients", "strategie", "etape par etape",
]

# Advanced-reasoning keywords (CoT, decomposition)
_REASONING_KEYWORDS = [
    "step by step", "etape par etape",
    "break down", "decompose", "decomposer",
    "analyze in detail", "analyse en detail",
    "think through", "reflechis a",
    "systematic", "systematique",
    "comprehensive analysis", "analyse complete",
    "evaluate different approaches", "evalue differentes approches",
    "compare and contrast", "compare et contraste",
    "multi-step", "multi-etape",
    "consider all options", "considere toutes les options",
]

# Normalized views of the keyword lists above, so accented French phrasings
# ("actualite" written with its accent, a typographic apostrophe) match the
# unaccented entries. The raw lists stay the source of truth.
_TOOL_KEYWORDS_NORM = tuple(_normalize_for_match(k) for k in _TOOL_KEYWORDS)
_WEB_SEARCH_KEYWORDS_NORM = tuple(
    _normalize_for_match(k) for k in _WEB_SEARCH_KEYWORDS
)
_CODE_KEYWORDS_NORM = tuple(_normalize_for_match(k) for k in _CODE_KEYWORDS)
_COMPLEXITY_KEYWORDS_NORM = tuple(
    _normalize_for_match(k) for k in _COMPLEXITY_KEYWORDS
)
_REASONING_KEYWORDS_NORM = tuple(
    _normalize_for_match(k) for k in _REASONING_KEYWORDS
)


def _quick_classify(message: str) -> dict:
    """Fast heuristic classification of the request.

    Return a dict with pipeline indicators.
    Never calls the LLM -- used as the fallback when the
    StructuredOutputEngine is not available.
    """
    msg_lower = _normalize_for_match(message)

    needs_tools = any(kw in msg_lower for kw in _TOOL_KEYWORDS_NORM)
    needs_web = any(kw in msg_lower for kw in _WEB_SEARCH_KEYWORDS_NORM)
    is_code = any(kw in msg_lower for kw in _CODE_KEYWORDS_NORM)
    is_complex = any(kw in msg_lower for kw in _COMPLEXITY_KEYWORDS_NORM)
    # Advanced-reasoning need detection
    needs_reasoning = any(kw in msg_lower for kw in _REASONING_KEYWORDS_NORM)

    # Length heuristic: long messages are often complex
    word_count = len(message.split())
    if word_count > 80:
        is_complex = True
    # Very long messages with several questions suggest reasoning
    if word_count > 100 and message.count("?") >= 2:
        needs_reasoning = True

    # Inline code blocks present
    if "```" in message:
        is_code = True

    return {
        "needs_tools": needs_tools,
        "needs_web": needs_web,
        "is_code": is_code,
        "is_complex": is_complex,
        "needs_reasoning": needs_reasoning,
    }


def _build_request_manifest(model: str, web_search_override: bool | None):
    """Build the per-request capability manifest; None means legacy path.

    None is returned when the manifest module is absent, when building it
    fails, or when it carries no tools (e.g. an explicit negative
    tool-calling verdict for the model): every one of those degrades to
    the exact pre-manifest behavior, so nothing regresses.
    """
    if not CAPABILITY_MANIFEST_AVAILABLE or build_manifest is None:
        return None
    try:
        manifest = build_manifest(
            model=model, web_search_override=web_search_override,
        )
    except Exception as exc:
        logger.warning("Capability manifest unavailable: %s", exc)
        return None
    if manifest is None or not getattr(manifest, "has_tools", False):
        return None
    return manifest


def _manifest_prompt_block(manifest) -> str | None:
    """The pinned capability block of a manifest, or None.

    None means "no block to pin", the exact pre-manifest behavior: the
    direct-family pipelines then thread nothing to the optimizer.
    """
    if manifest is None:
        return None
    block = getattr(manifest, "prompt_block", "") or ""
    return block or None


def _phase2_tools_armed(
    tool_executor_available: bool,
    keyword_verdict: bool,
    manifest,
) -> bool:
    """Whether the tools phase of the think+tools pipeline runs.

    A populated manifest arms the phase regardless of keywords (the model
    decides against the full reachable set); without a manifest the
    legacy keyword verdict is preserved unchanged. An unavailable tool
    executor can never be armed.
    """
    if not tool_executor_available:
        return False
    if manifest is not None and getattr(manifest, "has_tools", False):
        return True
    return bool(keyword_verdict)


def _select_pipeline(
    classification: dict,
    think_override: bool | None,
    web_search_override: bool | None,
    tool_executor_available: bool,
    verification_available: bool,
    reasoning_available: bool = False,
    sandbox_active: bool = False,
    thinking_available: bool = True,
    capabilities_armed: bool = False,
) -> str:
    """Select the optimal pipeline according to classification.

    Args:
        classification: Result of _quick_classify or a converted TaskAnalysis
        think_override: True/False forces, None = auto
        web_search_override: True/False forces, None = auto
        tool_executor_available: Whether the ToolExecutor is available
        verification_available: Whether the VerificationEngine is available
        reasoning_available: Whether the ReasoningEngine is available
        capabilities_armed: Whether the per-request capability manifest
            announced a non-empty tool set; arms the tools pipelines the
            same way an explicit tool keyword or an active sandbox does,
            so the model decides instead of a keyword gate
        thinking_available: Whether the active model accepts the Ollama native
            think switch (the think=True/400 guard, option A). When False, no
            think-emitting pipeline (THINK, THINK_TOOLS, REASONING) is selected,
            so think=True is never sent to a runner that would answer HTTP 400;
            the request degrades to the plain tools or direct pipeline instead.

    Returns:
        Pipeline name to use (PIPELINE_*)
    """
    # When the disposable sandbox is active, the file/exec tools are always
    # available and the MODEL decides whether to call them. This drops the
    # classifier as a gate on tool ACCESS, so create/read/edit/modify/run
    # works in any language with no keyword misses; the classifier still
    # shapes the rest (think vs direct, web, reasoning).
    tools_armed = tool_executor_available and (
        bool(classification.get("needs_tools"))
        or sandbox_active
        or capabilities_armed
    )

    # Explicit overrides take priority
    if web_search_override is True:
        return PIPELINE_WEB_SEARCH

    if think_override is True:
        # Think + tools when available. The think=True/400 guard (option A): a
        # model that cannot accept the native think switch degrades to the tools
        # (or direct) pipeline rather than emitting think=True and taking an
        # Ollama 400 that would drop the turn.
        if tools_armed:
            return PIPELINE_THINK_TOOLS if thinking_available else PIPELINE_TOOLS
        return PIPELINE_THINK if thinking_available else PIPELINE_DIRECT

    if think_override is False and web_search_override is False:
        # Forced off -- but tools stay available (CODE_VERIFY is unsafe in
        # sandbox mode, so armed tools take precedence over it).
        if tools_armed:
            return PIPELINE_TOOLS
        if classification.get("is_code") and verification_available:
            return PIPELINE_CODE_VERIFY
        return PIPELINE_DIRECT

    # Auto-detection
    if classification.get("needs_web"):
        return PIPELINE_WEB_SEARCH

    # Advanced reasoning when detected and available. Gated by the think
    # guard too -- the reasoning pipeline emits think=True internally.
    if (
        classification.get("needs_reasoning")
        and reasoning_available
        and thinking_available
    ):
        return PIPELINE_REASONING

    if tools_armed:
        if classification.get("is_complex") and thinking_available:
            return PIPELINE_THINK_TOOLS
        return PIPELINE_TOOLS

    if classification.get("is_complex") and thinking_available:
        return PIPELINE_THINK

    if classification.get("is_code") and verification_available:
        return PIPELINE_CODE_VERIFY

    return PIPELINE_DIRECT


def _thinking_capability_lookup(model: str):
    """Profile-backed verdict for the ``thinking`` capability (option A).

    Returns True when the model profile lists the ``thinking`` capability, else
    None -- for an unregistered model, OR a profile that does not list it -- in
    which case the name heuristic in :func:`model_supports_thinking` decides.
    Fully defensive: any failure yields None (fall through to the heuristic), so
    a profile-system hiccup can never break pipeline selection.
    """
    try:
        from .model_profiles import get_profile

        profile = get_profile(model)
        if profile is None:
            return None
        # The capability list is additive: a profile that lists `thinking`
        # turns the switch ON for a model the name heuristic would miss. Its
        # ABSENCE is deliberately "no opinion" (None -> heuristic decides), not
        # an explicit OFF, so a profiled but not-yet-tagged thinking-capable
        # model (e.g. qwen3:32b, deepseek-r1) keeps thinking instead of silently
        # losing it. To force a family OFF, narrow _THINKING_FAMILIES.
        return True if profile.has_capability("thinking") else None
    except Exception:
        return None


def _select_tool_model(selected_model, optimize, fast_tool_model):
    """Capability-aware tool-model selection (Lot 5), strictly OPT-IN.

    Tool-bound work routes to ``fast_tool_model`` ONLY when the user enabled
    ``optimize`` AND a fast tool-capable model is configured. Otherwise the
    selected model is preserved, so the strong models stay the default for
    agentic work -- a big model is never silently downgraded.
    """
    if optimize and fast_tool_model:
        return fast_tool_model
    return selected_model


def _ensure_tool_capable_model(model, routing):
    """Guarantee a tool-bound turn runs on a tool-calling-capable model.

    Called only for tool-bound turns whose tools are actually reachable.
    When the already-selected model can call tools it is returned
    unchanged, so a correctly routed turn is never perturbed. Otherwise the
    router re-selects a tool-capable model for the task with the
    tool-calling requirement engaged, which excludes non-capable models and
    fails secure -- an explicit refusal (ToolCapableModelUnavailable)
    propagates to the caller when no tool-capable model exists. The
    capability verdict is the manifest's own predicate (the single source
    of truth), never a local reimplementation; if that predicate cannot be
    imported the guard leaves the model as routed, matching the router's
    own decline-to-refuse posture on an absent capability subsystem.
    """
    try:
        from .capability_manifest import model_tool_capable
        already_capable = bool(model_tool_capable(model))
    except Exception:
        already_capable = True
    if already_capable:
        return model
    from .router import router as _model_router
    return _model_router.select_tool_capable_model(
        model_type=getattr(routing, "model_type", "general"),
        task_type=getattr(routing, "task_type", "general"),
    )


def _step_recorder(steps) -> Callable | None:
    """The turn's step recorder behind its one guard; None without one.

    The recorder's module is imported only on the path that emits, and a
    recorder error is a logged warning, never a broken reply.
    """
    if steps is None:
        return None
    try:
        from . import pipeline_step
    except Exception as e:
        logger.warning(f"pipeline_step unavailable: {e}")
        return None

    def emit(event, *args, **kwargs):
        return pipeline_step.emit(steps, event, *args, **kwargs)

    return emit


def _reasoning_progress(steps) -> Callable | None:
    """The reasoning engine's progress events as the turn's step frames.

    ``run`` names the run; the first ``plan`` starts it with its total and
    every plan announces its labels as the next pending steps, setting the
    total when it arrives later; ``begin`` and ``end`` are a step's running
    and terminal frames. None without a recorder: the engine then reports
    to no one.
    """
    emit = _step_recorder(steps)
    if emit is None:
        return None
    state = {"name": None, "run": None, "next": 0}

    def on_progress(event, **fields):
        run = state["run"]
        if event == "run":
            state["name"] = fields["name"]
        elif event == "plan":
            if run is None:
                run = state["run"] = emit("start_run", "reasoning", state["name"],
                                          total=fields["total"])
                if run is None:
                    return
            elif fields["total"] is not None:
                emit("set_total", run, fields["total"])
            for label in fields["labels"]:
                emit("pending", run, state["next"], label)
                state["next"] += 1
        elif run is not None and event == "begin":
            emit("running", run, fields["index"])
        elif run is not None and event == "end":
            emit("end", run, fields["index"], fields["state"], reason=fields.get("reason"))

    return on_progress


def _consensus_progress(steps) -> Callable | None:
    """The consensus engine's progress events as the turn's two steps.

    ``query`` starts the run, announces both steps and runs the query with
    its progress at 0 of the resolved model count; each ``model_end``, a
    model that answered or failed, adds one; ``compare`` ends the query and
    runs the comparison, ``compared`` ends it. A step left open by a stop
    is closed by the relay. None without a recorder.
    """
    emit = _step_recorder(steps)
    if emit is None:
        return None
    state = {"run": None, "total": 0, "done": 0}

    def on_progress(event, **fields):
        run = state["run"]
        if event == "query":
            run = state["run"] = emit("start_run", "consensus", "consensus", total=2)
            if run is None:
                return
            emit("pending", run, 0, "Query the models")
            emit("pending", run, 1, "Compare the answers")
            emit("running", run, 0)
            state["total"] = fields["total"]
            emit("progress", run, 0, 0, state["total"], "model")
        elif run is None:
            return
        elif event == "model_end":
            state["done"] += 1
            emit("progress", run, 0, state["done"], state["total"], "model")
        elif event == "compare":
            emit("end", run, 0, "done")
            emit("running", run, 1)
        elif event == "compared":
            emit("end", run, 1, "done")

    return on_progress


# =============================================================================
# AGENTIC EXECUTOR
# =============================================================================

# What is said while a card's driver builds what it runs of a model it never ran.
_BUILDING = "[>] First use of this model on this graphics card: it is made ready, which can take a minute, once"


class _Turn:
    """One execute() call: its stop, its results, its steps and its hooks.

    Built from the caller's run when it brings one (its ``stop`` when that
    is a ``threading.Event``, its ``results`` when that is a dict, its
    ``steps`` recorder when it has one, its ``user_turn`` when it carries
    the turn's claim, its ``demand`` when it has a way to ask the user),
    fresh otherwise. It satisfies the executor's run protocol, so the
    executor's stop is the turn's, its per-call results land in the turn's
    dict, the user turn it saves is judged by the same claim, and its tool
    calls by the words that claim says the user typed. Nothing of a turn is
    ever stored on the shared instance.
    """

    __slots__ = ("stop", "results", "steps", "user_turn", "demand", "draft", "on_tool_call", "on_reasoning_step",
                 "on_consensus_model", "on_correction_step", "on_status", "_marks", "rows", "passages", "laid", "worked")

    def __init__(
        self,
        run=None,
        *,
        on_tool_call: Callable | None = None,
        on_reasoning_step: Callable | None = None,
        on_consensus_model: Callable | None = None,
        on_correction_step: Callable | None = None,
        on_status: Callable | None = None,
    ) -> None:
        stop = getattr(run, "stop", None)
        results = getattr(run, "results", None)
        self.stop = stop if isinstance(stop, threading.Event) else threading.Event()
        self.results = results if isinstance(results, dict) else {}
        self.steps = getattr(run, "steps", None)
        claim = getattr(run, "user_turn", None)
        self.user_turn = claim if callable(getattr(claim, "parts_for", None)) else None
        demand = getattr(run, "demand", None)
        self.demand = demand if callable(demand) else None
        draft = getattr(run, "draft", None)
        self.draft = draft if callable(draft) else None
        # Where the turn's rows go when its caller keeps them (a pipeline's
        # steps make one exchange); None saves them in the conversation.
        self.rows = getattr(run, "rows", None)
        # The project's passages its calls were given, each call adding its own.
        self.passages: list = []
        # The model and the messages of the last call that was given some, for the answer this pipeline saves itself:
        # what it lacks of its sentences is asked over them.
        self.laid: tuple | None = None
        # The program that worked the answer out, and what it printed (``worked_answers.Worked``).
        self.worked: Any = None
        self._marks = None
        self.on_tool_call = on_tool_call
        self.on_reasoning_step = on_reasoning_step
        self.on_consensus_model = on_consensus_model
        self.on_correction_step = on_correction_step
        self.on_status = on_status

    def stopped(self) -> bool:
        """Whether this turn has been stopped."""
        return self.stop.is_set()

    def emit_tool_call(self, tool_call_result) -> None:
        """Signal a tool call to this turn's hook; its errors never propagate."""
        if self.on_tool_call is not None:
            try:
                self.on_tool_call(tool_call_result)
            except Exception as e:
                logger.warning(f"tool_call callback error: {e}")

    def emit_draft(self, text: str, first: bool) -> None:
        """Show words of an answer as they are written, the internal markers left out; ``first`` starts it anew."""
        if self.draft is None:
            return
        try:
            if first:
                self._marks = _StreamMarkerFilter() if _StreamMarkerFilter is not None else None
            self.draft(self._marks.feed(text) if self._marks is not None else text, first)
        except Exception as e:
            logger.debug(f"draft callback failed: {e}")

    def calling(self, draft: bool = True):
        """The model calls a tool phase makes, under this turn: thinking left off, closed at its stop, their words
        shown as they are written unless ``draft`` is False -- where the engine hears it (``turn_call``)."""
        if _turn_call is None:
            return nullcontext()
        return _turn_call(think=False, stopped=self.stopped, draft=self.emit_draft if draft and self.draft else None,
                          heard=self.hears)

    def hears(self, what: str, _data: dict) -> None:
        """What the engine tells of its work that a person waits for: shown among the turn's statuses."""
        if what == "building" and self.on_status is not None:
            self.on_status(_BUILDING)

    def within(self, produced: Iterable) -> Generator:
        """What an engine produces, the model calls it makes for it closed at this turn's stop (``turn_call``)."""
        items = iter(produced)
        try:
            while True:
                with _turn_call(stopped=self.stopped, heard=self.hears) if _turn_call is not None else nullcontext():
                    try:
                        item = next(items)
                    except StopIteration:
                        return
                yield item
        finally:
            close = getattr(items, "close", None)
            if callable(close):
                close()

    def emit_reasoning_step(self, step) -> None:
        """Signal a reasoning step to this turn's hook."""
        if self.on_reasoning_step is not None:
            try:
                self.on_reasoning_step(step)
            except Exception as e:
                logger.debug(f"reasoning_step callback failed: {e}")

    def emit_consensus_model(self, model_resp) -> None:
        """Signal one consensus model's response to this turn's hook."""
        if self.on_consensus_model is not None:
            try:
                self.on_consensus_model(model_resp)
            except Exception as e:
                logger.debug(f"consensus_model callback failed: {e}")

    def emit_correction_step(self, step_info) -> None:
        """Signal a self-correction step to this turn's hook."""
        if self.on_correction_step is not None:
            try:
                self.on_correction_step(step_info)
            except Exception as e:
                logger.debug(f"correction_step callback failed: {e}")


def _tool_provenance(turn: _Turn):
    """The provenance the tool loop judges this turn's calls by.

    The parts of the turn's claim its user typed, whole, and the turn's way
    to ask the user; a turn with no claim, or one whose parts cannot be
    read, endorses nothing. None when the gate is not loaded.
    """
    if _provenance is None:
        return None
    try:
        return _provenance.TurnProvenance.of_user_turn(turn.user_turn, demand=turn.demand)
    except Exception as exc:
        logger.warning(f"the turn's typed parts cannot be read ({exc}); none of its arguments is endorsed")
        return _provenance.TurnProvenance(demand=turn.demand)


def _begin_cached_turn(run) -> None:
    """Mark the turn ``run`` in both caches before any of its calls draws on a store
    (``cached_answers.mark_cached_turn``): each later call of the turn begins from its marks, so an answer one of
    them puts is judged by the turn's beginning. Nothing without a run, nor in a tree without the caches' forgetting."""
    if run is None:
        return
    try:
        from .cached_answers import mark_cached_turn
    except ImportError:
        return
    mark_cached_turn(run)


# What a pipeline that builds its own context says of it when the onion's
# journal lays the conversation: the window is not its own.
_OUTSIDE_WINDOW = {
    "reasoning": "[!] The reasoning engine builds its own context (the onion's window is not used)",
    "consensus": "[!] The consensus engine builds its own context (the onion's window is not used)",
    "self_correct": "[!] The self-correction pass builds its own context (the onion's window is not used)",
}
# What self-correct says of a first answer whose stream failed: fixed words,
# never the engine's.
_DRAFT_FAILED = "[ERR] The first answer failed before it was whole"


def _no_answer(results: dict, journal: bool) -> str | None:
    """Why a chat-executor call a pipeline drafts through gave it no answer to build on, or None: ``failed``, its
    stream failed, before or after its first words, on either path; on the journal path, ``refused``, its window
    refused by name, ``admission``, its admission refused, or ``offline``, the turn queued, its words the queue's
    notice."""
    if results.get("stream_failed"):
        return "failed"
    if journal and results.get("step_error"):
        return "refused"
    if journal and results.get("admission_refused"):
        return "admission"
    if journal and results.get("offline_queued"):
        return "offline"
    return None


class AgenticExecutor:
    """Unified agentic executor.

    The single entry point that orchestrates every capability:
    tool calling, code verification, thinking, web search.
    Automatically determines the optimal pipeline or honours the
    explicit user overrides.
    """

    def __init__(
        self,
        executor=None,
        tool_executor=None,
        structured_engine=None,
        verification_engine=None,
        reasoning_engine=None,
        consensus_engine=None,
        self_correction_engine=None,
        cascading_inference=None,
        speculative_generator=None,
        default_model: str | None = None,
        fast_tool_model: str | None = None,
    ):
        """Initialize the agentic executor.

        Args:
            executor: Executor instance (or None for the singleton)
            tool_executor: ToolExecutor instance (or None for the singleton)
            structured_engine: StructuredOutputEngine instance (or None)
            verification_engine: VerificationEngine instance (or None)
            reasoning_engine: ReasoningEngine instance (or None)
            consensus_engine: ConsensusEngine instance (or None)
            self_correction_engine: SelfCorrectionEngine instance (or None)
            cascading_inference: CascadingInference instance (or None)
            speculative_generator: SpeculativeGenerator instance (or None)
            default_model: Default model for task analysis
            fast_tool_model: Optional fast tool-capable model; tool-bound work
                routes to it only when execute() is called with optimize=True
                (opt-in). None keeps the selected model for all work.
        """
        self._executor = executor or _default_executor
        self._tool_executor = tool_executor or _default_tool_executor
        self._structured_engine = structured_engine or _default_structured_engine
        self._verification_engine = verification_engine or _default_verification_engine
        self._reasoning_engine = reasoning_engine or _default_reasoning_engine
        self._consensus_engine = consensus_engine or _default_consensus_engine
        self._self_correction_engine = self_correction_engine or _default_self_correction_engine
        self._cascading_inference = cascading_inference or _default_cascading_inference
        self._speculative_generator = speculative_generator or _default_speculative_generator
        # None resolves from the tool executor (itself configuration-backed),
        # else from the configuration seam directly; an explicit name wins.
        self._default_model = default_model or self._resolve_default_model()
        # Lot 5: optional fast tool-capable model. Tool-bound work routes to it
        # only when the caller passes optimize=True to execute(); None keeps the
        # selected model for everything (the strong models stay the default).
        self._fast_tool_model = fast_tool_model

        # Results of the last execution
        self._last_tool_calls: list = []
        self._last_verification_results: list = []
        # Corrective hint injections of the last ReAct run (the tool
        # loop's verification pass) -- distinct from the code-verification
        # engine results above.
        self._last_verification_hints: int = 0
        self._last_pipeline: str = PIPELINE_DIRECT
        self._last_task_analysis: Any | None = None
        # Last reasoning result
        self._last_reasoning_result: Any | None = None
        # Last consensus result
        self._last_consensus_result: Any | None = None
        # Last self-correction result
        self._last_correction_result: Any | None = None
        # Last cascading result
        self._last_cascade_result: Any | None = None
        # Last speculative result
        self._last_speculative_result: Any | None = None

        # Per-conversation tool call history for multi-turn tool use
        self._tool_call_history: dict[str, list] = {}
        self._max_history_per_conversation: int = 20

        # Default hooks, used only by an internal pipeline called without a
        # turn (tests call them directly). execute() never stores a hook
        # here: each call's hooks travel on its own turn.
        self._on_tool_call: Callable | None = None
        self._on_reasoning_step: Callable | None = None
        self._on_consensus_model: Callable | None = None
        self._on_correction_step: Callable | None = None

        # The stop of every live call, so cancel() reaches them all. Only
        # the Events are held, weakly: a turn keeps its own reachable.
        self._live_stops: weakref.WeakSet = weakref.WeakSet()
        self._live_lock = threading.Lock()

    # -----------------------------------------------------------------
    # Public properties
    # -----------------------------------------------------------------

    def _resolve_default_model(self) -> str:
        """Default analysis model, without a hardcoded name.

        Prefers the tool executor's configuration-backed default, then the
        configuration seam directly; the historical fallback holds only when
        both are unavailable.
        """
        te_default = getattr(self._tool_executor, "default_model", None)
        if isinstance(te_default, str) and te_default.strip():
            return te_default.strip()
        try:
            from .config import get_model
            name = get_model("general", "primary")
            if isinstance(name, str) and name.strip():
                return name.strip()
        except Exception:
            pass
        return "qwen3:32b"

    @property
    def last_tool_calls(self) -> list:
        """Tool calls made during the last execution."""
        return self._last_tool_calls

    @property
    def last_verification_results(self) -> list:
        """Verification results of the last execution."""
        return self._last_verification_results

    @property
    def last_verification_hints(self) -> int:
        """Corrective hint injections of the last ReAct run."""
        return self._last_verification_hints

    @property
    def last_pipeline(self) -> str:
        """Pipeline used during the last execution."""
        return self._last_pipeline

    @property
    def last_task_analysis(self) -> Any | None:
        """TaskAnalysis of the last execution (or None)."""
        return self._last_task_analysis

    @property
    def last_prompt_budget(self):
        """Last calculated PromptTokenBudget from the executor, or None."""
        if self._executor is not None and hasattr(self._executor, "last_prompt_budget"):
            return self._executor.last_prompt_budget
        return None

    @property
    def last_compression_result(self):
        """Last CompressedContext from the executor, or None."""
        if self._executor is not None and hasattr(self._executor, "last_compression_result"):
            return self._executor.last_compression_result
        return None

    @property
    def semcache_hit(self) -> bool:
        """Whether the last call was served from the semantic cache."""
        if self._executor is not None and hasattr(self._executor, "semcache_hit"):
            return self._executor.semcache_hit
        return False

    @property
    def semcache_key(self) -> str:
        """The cache key used for the last cache lookup."""
        if self._executor is not None and hasattr(self._executor, "semcache_key"):
            return self._executor.semcache_key
        return ""

    @property
    def last_cascade_result(self):
        """Last CascadeResult from cascading inference, or None."""
        return self._last_cascade_result

    @property
    def cascading_available(self) -> bool:
        """Whether cascading inference is available and enabled."""
        return (
            CASCADING_INFERENCE_AVAILABLE
            and self._cascading_inference is not None
            and self._cascading_inference.enabled
        )

    @property
    def last_speculative_result(self):
        """Last SpeculativeResult from speculative generation, or None."""
        return self._last_speculative_result

    @property
    def speculative_available(self) -> bool:
        """Whether speculative generation is available and enabled."""
        return (
            SPECULATIVE_GENERATION_AVAILABLE
            and self._speculative_generator is not None
            and self._speculative_generator.enabled
        )

    @property
    def available(self) -> bool:
        """Whether the agentic executor is operational.

        Requires at least the base Executor.
        """
        return self._executor is not None

    @property
    def tool_executor_available(self) -> bool:
        """Whether the ToolExecutor is available."""
        return (
            TOOL_EXECUTOR_AVAILABLE
            and self._tool_executor is not None
        )

    @property
    def verification_available(self) -> bool:
        """Whether the VerificationEngine is available.

        SECURITY: Returns False when the tool_registry is in
        sandbox mode. This prevents the code_verify pipeline from
        auto-executing LLM-generated code on the host, bypassing
        the sandbox. In sandbox mode, code execution must go through
        sandbox_bash instead.
        """
        # Block verification when sandbox mode is active
        if self._is_sandbox_mode_active():
            return False

        return (
            VERIFICATION_AVAILABLE
            and self._verification_engine is not None
            and hasattr(self._verification_engine, 'available')
            and self._verification_engine.available
        )

    @property
    def structured_available(self) -> bool:
        """Whether the StructuredOutputEngine is available."""
        return (
            STRUCTURED_OUTPUT_AVAILABLE
            and self._structured_engine is not None
        )

    @property
    def reasoning_available(self) -> bool:
        """Whether the ReasoningEngine is available."""
        return (
            REASONING_AVAILABLE
            and self._reasoning_engine is not None
            and self._reasoning_engine.available
        )

    def _is_sandbox_mode_active(self) -> bool:
        """Check if the tool_registry is in sandbox mode.

        When sandbox mode is active, code verification and other
        unsandboxed execution paths must be blocked to prevent
        the LLM from bypassing the sandbox.

        Returns:
            True if sandbox mode is active.
        """
        try:
            registry = _default_tool_registry
            if registry is not None and hasattr(registry, 'sandbox_mode'):
                return registry.sandbox_mode
        except Exception:
            pass
        return False

    def _is_quick_sandbox_active(self) -> bool:
        """Check if the tool_registry is in QUICK sandbox mode.

        Quick sandbox redirects the file/exec tools to a disposable
        sandbox. When it is on, those tools are always available and the
        model decides whether to call them, so the tools pipeline must be
        armed for every turn -- independently of the hard sandbox flag.
        """
        try:
            registry = _default_tool_registry
            if registry is not None and hasattr(
                registry, 'quick_sandbox_mode'
            ):
                return registry.quick_sandbox_mode
        except Exception:
            pass
        return False

    @property
    def last_reasoning_result(self) -> Any | None:
        """Last reasoning result."""
        return self._last_reasoning_result

    @property
    def consensus_available(self) -> bool:
        """Whether the ConsensusEngine is available."""
        return (
            CONSENSUS_AVAILABLE
            and self._consensus_engine is not None
            and self._consensus_engine.available
        )

    @property
    def last_consensus_result(self) -> Any | None:
        """Last consensus result."""
        return self._last_consensus_result

    @property
    def self_correction_available(self) -> bool:
        """Whether the SelfCorrectionEngine is available."""
        return (
            SELF_CORRECTION_AVAILABLE
            and self._self_correction_engine is not None
            and self._self_correction_engine.available
        )

    @property
    def last_correction_result(self) -> Any | None:
        """Last self-correction result."""
        return self._last_correction_result

    # -----------------------------------------------------------------
    # Multi-turn tool call history
    # -----------------------------------------------------------------

    def get_tool_history(self, conversation_id: str) -> list:
        """Get prior tool call results for a conversation.

        Args:
            conversation_id: Conversation identifier

        Returns:
            List of ToolCallResult objects from prior turns
        """
        if not conversation_id:
            return []
        return list(self._tool_call_history.get(conversation_id, []))

    def clear_tool_history(self, conversation_id: str) -> int:
        """Clear tool call history for a conversation.

        Args:
            conversation_id: Conversation identifier

        Returns:
            Number of entries cleared
        """
        if conversation_id in self._tool_call_history:
            count = len(self._tool_call_history[conversation_id])
            del self._tool_call_history[conversation_id]
            return count
        return 0

    def clear_all_tool_history(self) -> int:
        """Clear all tool call history across all conversations.

        Returns:
            Number of conversations cleared
        """
        count = len(self._tool_call_history)
        self._tool_call_history.clear()
        return count

    def _record_tool_calls(
        self, conversation_id: str | None, tool_calls: list,
    ) -> None:
        """Record tool calls in the per-conversation history.

        Args:
            conversation_id: Conversation identifier
            tool_calls: List of ToolCallResult from current turn
        """
        if not conversation_id or not tool_calls:
            return
        # A conversation this process forgot keeps no tool call: a turn that outlived its deletion records nothing.
        if conversation_id in _FORGOTTEN:
            return

        if conversation_id not in self._tool_call_history:
            self._tool_call_history[conversation_id] = []

        self._tool_call_history[conversation_id].extend(tool_calls)

        # Trim to max history size
        history = self._tool_call_history[conversation_id]
        if len(history) > self._max_history_per_conversation:
            self._tool_call_history[conversation_id] = history[
                -self._max_history_per_conversation:
            ]

    # -----------------------------------------------------------------
    # Task analysis
    # -----------------------------------------------------------------

    def analyze_task(self, message: str, model: str | None = None) -> Any | None:
        """Analyze the request to determine the optimal pipeline.

        Uses the StructuredOutputEngine when available, otherwise
        returns None (fast heuristics will be used).

        Args:
            message: User message
            model: Model for the analysis (default: self._default_model)

        Returns:
            TaskAnalysis or None when the structured analysis failed
        """
        if not self.structured_available or TaskAnalysis is None:
            return None

        _model = model or self._default_model

        try:
            result = self._structured_engine.generate_structured(
                messages=[{"role": "user", "content": message}],
                schema=TaskAnalysis,
                model=_model,
                extra_system_prompt=(
                    "Analyze this user message and determine:\n"
                    "- task_type: what kind of task this is\n"
                    "- complexity: simple, moderate, or complex\n"
                    "- requires_tools: list of tool names needed "
                    "(web_search, code_execution, read_file, etc.) or empty\n"
                    "- requires_thinking: whether deep reasoning is needed\n"
                    "- language: detected language (en, fr, auto)\n"
                    "- confidence: your confidence 0.0-1.0"
                ),
                temperature=0.0,
                max_retries=2,
            )
            if result.success and result.data:
                return result.data
        except Exception as e:
            logger.warning(f"Task analysis failed: {e}")

        return None

    def _classify_message(
        self,
        message: str,
        model: str | None = None,
        use_llm: bool = True,
    ) -> dict:
        """Classify the request by combining heuristics and the LLM.

        Tries the LLM analysis first, then falls back to the fast
        heuristics when it is unavailable.

        Returns:
            dict with needs_tools, needs_web, is_code, is_complex
        """
        # Fast heuristics (always available)
        quick = _quick_classify(message)

        # Try the LLM analysis when requested and available
        if use_llm and self.structured_available:
            analysis = self.analyze_task(message, model)
            if analysis is not None:
                self._last_task_analysis = analysis

                # Convert the TaskAnalysis into a classification dict
                return {
                    "needs_tools": bool(analysis.requires_tools),
                    "needs_web": "web_search" in analysis.requires_tools,
                    "is_code": analysis.task_type in (
                        "code_python", "code_r", "debug", "code",
                        "code_review", "refactor",
                    ),
                    "is_complex": (
                        analysis.complexity == "complex"
                        or analysis.requires_thinking
                    ),
                    "task_analysis": analysis,
                }

        return quick

    # -----------------------------------------------------------------
    # Main execution
    # -----------------------------------------------------------------

    def execute(
        self,
        message: str,
        routing: Any,
        conversation_id: str | None = None,
        think: bool | None = None,
        web_search: bool | None = None,
        consensus: bool | None = None,
        consensus_models: list[str] | None = None,
        consensus_strategy: str | None = None,
        self_correct: bool | None = None,
        cascading: bool | None = None,
        speculative: bool | None = None,
        on_status: Callable[[str], None] | None = None,
        on_tool_call: Callable | None = None,
        on_reasoning_step: Callable | None = None,
        on_consensus_model: Callable | None = None,
        on_correction_step: Callable | None = None,
        use_llm_analysis: bool = False,
        approval_fn: Callable[[str, dict], bool] | None = None,
        optimize: bool | None = None,
        run=None,
    ) -> Generator:
        """Execute with intelligent pipeline selection.

        Yields streaming chunks:
        - str for normal tokens
        - ("thinking", str) for the thinking content
        - ("reasoning_step", ReasoningStep) for the reasoning steps
        - ("reasoning_done", ReasoningResult) end of reasoning
        - ("consensus_model_done", ModelResponse) individual response
        - ("consensus_done", ConsensusResult) consensus result
        - ("correction_step", dict) self-correction step
        - ("correction_done", SelfCorrectionResult) correction result
        - ("cascade_done", CascadeResult) cascading result
        Tool calls are signalled via the on_tool_call callback.

        Args:
            message: User message
            routing: RoutingResult from the router
            conversation_id: Optional conversation ID
            think: None = auto-decide, True = force, False = disable
            web_search: None = auto-decide, True = force, False = disable
            consensus: None = auto, True = force, False = disable
            consensus_models: Model list for the consensus
            consensus_strategy: Consensus strategy
            self_correct: None = auto, True = force, False = disable
            cascading: None = auto, True = force, False = disable
            on_status: Optional status callback
            on_tool_call: Callback invoked for each tool call
                Signature: on_tool_call(tool_call_result: ToolCallResult)
            on_reasoning_step: Callback for each reasoning step
                Signature: on_reasoning_step(step: ReasoningStep)
            on_consensus_model: Callback for each model response
                Signature: on_consensus_model(model_response: ModelResponse)
            on_correction_step: Callback for each correction step
                Signature: on_correction_step(step_info: dict)
            use_llm_analysis: When True, use the LLM to analyze the task
                (slower but more precise). Defaults to False for speed.
            approval_fn: Optional per-invocation tool-approval gate
                (tool_name, arguments) -> bool, forwarded to the tool executor.
                Bound to this call rather than to a shared
                singleton attribute, so concurrent Bulbe sessions cannot
                clobber or drop each other's gate.
            run: The turn this call belongs to (the chat route's turn, or
                the pipeline runner's): its ``stop`` stops every stage of
                this call and its ``results`` dict receives this call's
                results. With no run the call owns a private one. The
                hooks above belong to this call alone.

        Yields:
            Response chunks (str or tuples)
        """
        start_time = time.time()
        turn = _Turn(
            run,
            on_tool_call=on_tool_call,
            on_reasoning_step=on_reasoning_step,
            on_consensus_model=on_consensus_model,
            on_correction_step=on_correction_step,
            on_status=on_status,
        )
        # The caches mark the turn now, before any of its passes draws on a store: each executor call it makes takes
        # the turn's marks, so the answer of a later pass -- the self-correction's, a second phase -- is judged by the
        # turn's beginning.
        _begin_cached_turn(turn)
        with self._live_lock:
            self._live_stops.add(turn.stop)

        # Reset the results of the last execution
        self._last_tool_calls = []
        self._last_verification_results = []
        self._last_verification_hints = 0
        self._last_task_analysis = None
        # Last reasoning result
        self._last_reasoning_result = None
        # Last consensus result
        self._last_consensus_result = None
        # Last self-correction result
        self._last_correction_result = None
        # Last cascading result
        self._last_cascade_result = None
        # Last speculative result
        self._last_speculative_result = None
        # This call's own results, the ones its caller reads.
        turn.results.update(
            pipeline=PIPELINE_DIRECT,
            tool_calls=[],
            verification_hints=0,
            verification_results=[],
            reasoning_result=None,
            consensus_result=None,
            correction_result=None,
            cascade_result=None,
            speculative_result=None,
        )

        # Check the base executor is available
        if self._executor is None:
            # A fixed server error: the step it ends is failed.
            turn.results["step_error"] = "[ERR] Executor not available"
            yield "[ERR] Executor not available"
            return

        # Speculative override -- if explicitly requested, use
        # speculative pipeline directly (mutually exclusive with cascading)
        if speculative is True and self.speculative_available:
            self._last_pipeline = PIPELINE_SPECULATIVE
            turn.results["pipeline"] = PIPELINE_SPECULATIVE
            logger.info("AgenticExecutor: explicit speculative, pipeline=speculative")
            yield from self._execute_speculative_pipeline(
                message, routing, conversation_id, on_status,
                turn=turn,
            )
            duration = time.time() - start_time
            logger.info(
                f"AgenticExecutor: finished in {duration:.2f}s, "
                f"pipeline={PIPELINE_SPECULATIVE}"
            )
            return

        # Cascading override -- when explicitly requested, use
        # the cascading pipeline directly
        if cascading is True and self.cascading_available:
            self._last_pipeline = PIPELINE_CASCADING
            turn.results["pipeline"] = PIPELINE_CASCADING
            logger.info("AgenticExecutor: explicit cascading, pipeline=cascading")
            yield from self._execute_cascading_pipeline(
                message, routing, conversation_id, on_status,
                turn=turn,
            )
            duration = time.time() - start_time
            logger.info(
                f"AgenticExecutor: finished in {duration:.2f}s, "
                f"pipeline={PIPELINE_CASCADING}"
            )
            return

        # Self-correct override -- when explicitly requested, use
        # the self_correct pipeline directly
        if self_correct is True and self.self_correction_available:
            self._last_pipeline = PIPELINE_SELF_CORRECT
            turn.results["pipeline"] = PIPELINE_SELF_CORRECT
            logger.info("AgenticExecutor: explicit self_correct, pipeline=self_correct")
            yield from self._execute_self_correct_pipeline(
                message, routing, conversation_id, on_status,
                turn=turn,
            )
            duration = time.time() - start_time
            logger.info(
                f"AgenticExecutor: finished in {duration:.2f}s, "
                f"pipeline={PIPELINE_SELF_CORRECT}"
            )
            return

        # Consensus override -- when explicitly requested, use
        # the consensus pipeline directly without classification
        if consensus is True and self.consensus_available:
            self._last_pipeline = PIPELINE_CONSENSUS
            turn.results["pipeline"] = PIPELINE_CONSENSUS
            logger.info("AgenticExecutor: explicit consensus, pipeline=consensus")
            yield from self._execute_consensus_pipeline(
                message, routing, conversation_id, on_status,
                models=consensus_models,
                strategy=consensus_strategy,
                turn=turn,
            )
            duration = time.time() - start_time
            logger.info(
                f"AgenticExecutor: finished in {duration:.2f}s, "
                f"pipeline={PIPELINE_CONSENSUS}"
            )
            return

        # Classify the request
        classification = self._classify_message(
            message,
            model=getattr(routing, 'model', self._default_model),
            use_llm=use_llm_analysis,
        )

        # Lot 5 capability-aware tool routing (opt-in): for tool-bound work,
        # route to the configured fast tool model ONLY when optimize=True, so the
        # selected (possibly strong) model stays the default otherwise. The think
        # guard below is evaluated on the EFFECTIVE model, so swapping to a fast
        # non-thinking model steers selection to the plain tools pipeline rather
        # than emitting think=True and taking an Ollama 400.
        _selected_model = getattr(routing, 'model', self._default_model)
        sandbox_active = (
            self._is_sandbox_mode_active() or self._is_quick_sandbox_active()
        )
        tool_bound = bool(classification.get("needs_tools")) or sandbox_active
        effective_model = (
            _select_tool_model(_selected_model, optimize, self._fast_tool_model)
            if tool_bound else _selected_model
        )
        if effective_model != _selected_model:
            logger.info(
                "AgenticExecutor: optimize on; routing tool-bound work from %s "
                "to the fast tool model %s",
                _selected_model, effective_model,
            )

        # A tool-bound turn must run on a model that can actually call tools,
        # but only when tools are truly reachable this turn: with no tool
        # executor no tool runs regardless of the model, so enforcing here
        # would refuse on an unrelated gap. When tools are reachable a
        # non-capable model is re-selected to a capable one, or the turn
        # refuses explicitly (ToolCapableModelUnavailable propagates to the
        # caller) rather than silently answering tool-less. Non-tool-bound
        # turns are deliberately untouched, so a plain chat keeps access to
        # models with no tool-calling profile. Placed before the think guard
        # so the guard and the manifest below see the final effective model.
        if tool_bound and self.tool_executor_available:
            effective_model = _ensure_tool_capable_model(effective_model, routing)

        # The think=True/400 guard (option A), evaluated on the effective model:
        # a non-thinking model is steered away from every think-emitting pipeline,
        # so it never emits think=True and takes an Ollama 400 that drops the
        # turn. The profile (capability "thinking") is authoritative; the name
        # heuristic decides when no profile is registered. If the gate primitive
        # is unavailable, default True (the pre-guard behavior, no regression).
        if THINKING_GATE_AVAILABLE:
            thinking_available = model_supports_thinking(
                effective_model, _thinking_capability_lookup
            )
        else:
            thinking_available = True
        if think is True and not thinking_available:
            logger.info(
                "AgenticExecutor: think requested but model %s lacks the "
                "thinking capability; routing without think=True (no Ollama 400)",
                effective_model,
            )

        # Per-request capability manifest: the tool truth for this model
        # in this mode (None -> exact legacy behavior).
        request_manifest = _build_request_manifest(effective_model, web_search)

        # Select the pipeline
        pipeline = _select_pipeline(
            classification=classification,
            think_override=think,
            web_search_override=web_search,
            tool_executor_available=self.tool_executor_available,
            verification_available=self.verification_available,
            reasoning_available=self.reasoning_available,
            sandbox_active=sandbox_active,
            thinking_available=thinking_available,
            capabilities_armed=request_manifest is not None,
        )
        self._last_pipeline = pipeline
        turn.results["pipeline"] = pipeline

        logger.info(
            f"AgenticExecutor: pipeline={pipeline}, "
            f"classification={classification}"
        )

        # A question that is computed is worked out first; its answer is then the plain one, given what was found.
        if (think is None and not web_search and consensus is None and not sandbox_active
                and pipeline != PIPELINE_WEB_SEARCH and not getattr(routing, "images", None)
                # A step of a pipeline is given its task, not a question of the user's.
                and turn.rows is None):
            turn.worked = self._worked_out(message, _selected_model, on_status, turn, conversation_id)
            if turn.worked is not None:
                pipeline = self._last_pipeline = turn.results["pipeline"] = PIPELINE_DIRECT

        # Dispatch to the selected pipeline
        if pipeline == PIPELINE_TOOLS:
            yield from self._execute_tools_pipeline(
                message, routing, conversation_id, on_status,
                approval_fn=approval_fn, model_override=effective_model,
                manifest=request_manifest, turn=turn,
            )

        elif pipeline == PIPELINE_THINK_TOOLS:
            yield from self._execute_think_tools_pipeline(
                message, routing, conversation_id, on_status,
                approval_fn=approval_fn, model_override=effective_model,
                manifest=request_manifest, turn=turn,
            )

        elif pipeline == PIPELINE_REASONING:
            yield from self._execute_reasoning_pipeline(
                message, routing, conversation_id, on_status, turn=turn,
            )

        elif pipeline == PIPELINE_THINK:
            yield from self._execute_direct_pipeline(
                message, routing, conversation_id, on_status,
                think=True, web_search=False,
                verify_code=classification.get("is_code", False),
                capability_block=_manifest_prompt_block(request_manifest),
                turn=turn,
            )

        elif pipeline == PIPELINE_WEB_SEARCH:
            yield from self._execute_direct_pipeline(
                message, routing, conversation_id, on_status,
                think=False, web_search=True,
                verify_code=False,
                capability_block=_manifest_prompt_block(request_manifest),
                turn=turn,
            )

        elif pipeline == PIPELINE_CODE_VERIFY:
            yield from self._execute_direct_pipeline(
                message, routing, conversation_id, on_status,
                think=False, web_search=False,
                verify_code=True,
                capability_block=_manifest_prompt_block(request_manifest),
                turn=turn,
            )

        else:
            # PIPELINE_DIRECT
            yield from self._execute_direct_pipeline(
                message, routing, conversation_id, on_status,
                think=False, web_search=False,
                verify_code=False,
                capability_block=_manifest_prompt_block(request_manifest),
                turn=turn,
            )

        duration = time.time() - start_time
        logger.info(
            f"AgenticExecutor: finished in {duration:.2f}s, "
            f"pipeline={pipeline}, "
            f"tool_calls={len(turn.results.get('tool_calls') or [])}, "
            f"verifications={len(turn.results.get('verification_results') or [])}, "
            f"correction_hints={turn.results.get('verification_hints', 0)}"
        )

    def _worked_out(self, message: str, model: str, on_status: Callable | None, turn: _Turn,
                    conversation_id: str | None = None) -> Any:
        """The program that answers this message and what it printed, shown among the turn's tool calls; None when it
        needs none, when the user has it off, or when the sandbox is not the one it may run in. Never raises: the
        message is then answered as it would have been."""
        if _worked is None or not _worked.worth_asking(message) or not _worked.wanted() or not _code_executor.works_out:
            return None
        began = time.monotonic()
        # Asked in the context the turn will use: a conversation that has grown would else load its model twice.
        context = max(_WORKED_CONTEXT, _standing_context(conversation_id) if _standing_context is not None else 0)
        try:
            with turn.calling(draft=False):
                found = _worked.find(
                    message,
                    lambda messages, most: _ask_aside(model, messages, most, at_least=context),
                    lambda code: _code_executor.work_out(code, _worked.WITHIN_S),
                    turn.stopped,
                    lambda: on_status("Working the answer out with a small program") if on_status is not None else None,
                )
        except Exception as e:  # noqa: BLE001 - as said above
            logger.warning("no answer could be worked out: %s", e)
            return None
        if found is None or turn.stopped():
            return None
        call = _WorkedCall(tool_name=_worked.TOOL, arguments={"code": found.code}, result=found.printed,
                           execution_time=time.monotonic() - began)
        turn.results["tool_calls"] = [*(turn.results.get("tool_calls") or []), call]
        self._last_tool_calls = [call]
        turn.emit_tool_call(call)
        return found

    # -----------------------------------------------------------------
    # Execution pipelines
    # -----------------------------------------------------------------

    def _execute_direct_pipeline(
        self,
        message: str,
        routing: Any,
        conversation_id: str | None,
        on_status: Callable | None,
        think: bool = False,
        web_search: bool = False,
        verify_code: bool = False,
        capability_block: str | None = None,
        turn: _Turn | None = None,
    ) -> Generator:
        """Direct pipeline: LLM call via the existing Executor.

        Optionally enables the think mode, the web search, and/or
        the code verification after the generation. When a capability
        block is supplied it is threaded to the Executor so the optimizer
        can pin it above the compressed history.
        """
        turn = turn if turn is not None else self._legacy_turn()
        full_response = ""

        try:
            gen = self._executor.execute(
                question=message,
                routing=routing,
                document=None,
                refine=False,
                conversation_id=conversation_id,
                think=think,
                web_search=web_search,
                on_status=on_status,
                capability_block=capability_block,
                run=turn,
            )
            for chunk in gen:
                if chunk:
                    if isinstance(chunk, tuple):
                        # Thinking chunk or other tuple
                        yield chunk
                        if len(chunk) == 2 and chunk[0] != "thinking":
                            full_response += chunk[1]
                    else:
                        full_response += chunk
                        yield chunk

        except Exception as e:
            logger.error(f"Direct pipeline error: {e}")
            # A pipeline's step fails on it; a chat keeps the words shown.
            if turn.rows is not None:
                turn.results["stream_failed"] = True
            yield f"\n\n[Error: {e}]"
            return

        # The executor wrote this call's verification results into the turn.
        own = turn.results.get("verification_results") or []
        self._last_verification_results = own
        turn.results["verification_results"] = own

        # Additional code verification when requested and not already done
        if (
            verify_code
            and not own
            and self.verification_available
            and full_response
            and not turn.stopped()
        ):
            self._run_code_verification(
                full_response, message,
                getattr(routing, 'model', self._default_model),
                turn=turn,
            )

    def _execute_tools_pipeline(
        self,
        message: str,
        routing: Any,
        conversation_id: str | None,
        on_status: Callable | None,
        approval_fn: Callable[[str, dict], bool] | None = None,
        model_override: str | None = None,
        manifest=None,
        turn: _Turn | None = None,
    ) -> Generator:
        """Tools pipeline: ReAct loop via the ToolExecutor.

        Executes the necessary tools, then yields the final response.
        Tool calls are signalled via callback and stored.
        Prior tool call history is passed for multi-turn context.
        approval_fn is the per-invocation tool-approval gate,
        threaded from execute() and forwarded to
        execute_with_tools; the previous dispatch dropped it and this
        method then raised an unbound-name error into its fallback.
        A stopped turn keeps the record of the tools that ran (the next
        turn must know their effects) and saves nothing, also when its
        caller closes it while the answer is streaming; so does a turn whose
        answer the engine cut after its first words, which ends on its
        error, never completed by another pipeline.

        With the onion on, a turn of a conversation is laid by its journal:
        the switch is read once for the turn, and the turn runs through the
        chat executor (``_execute_tools_journal``); off, nothing of this
        path changes.
        """
        turn = turn if turn is not None else self._legacy_turn()
        if not self.tool_executor_available:
            # Fall back to the direct pipeline
            logger.warning("ToolExecutor unavailable, falling back to direct")
            yield from self._execute_direct_pipeline(
                message, routing, conversation_id, on_status, turn=turn,
            )
            return

        # Lot 5: honor the optimize-selected model when provided.
        model = model_override or getattr(routing, 'model', self._default_model)

        # The onion's switch, read once for this turn now its stop is live.
        if self._journal_switch(conversation_id):
            yield from self._execute_tools_journal(
                message, routing, conversation_id, on_status, approval_fn=approval_fn, model=model,
                manifest=manifest, turn=turn,
            )
            return

        # Fetch the conversation context when available
        conv_messages = self._get_conversation_context(conversation_id)
        conv_messages += self._project_messages(message, conversation_id, on_status, model, turn)
        turn.laid = (model, [*conv_messages, {"role": "user", "content": message}])

        # Retrieve prior tool call history for multi-turn context
        prior_tool_history = self.get_tool_history(conversation_id) if conversation_id else []

        try:
            if hasattr(self._tool_executor, "stream_with_tools"):
                # Streaming path: the final answer reaches the user chunk by
                # chunk as it is generated; tool activity flows live through
                # on_tool_call. The generator's return value carries the
                # result used for history and persistence.
                # The calls that ran are also gathered as they are signalled:
                # a caller that closes this call while the answer streams (a
                # Stop, a closed tab) never reads the stream's result, and the
                # next turn must still know what the tools did.
                ran: list = []

                def _on_call(call) -> None:
                    ran.append(call)
                    turn.emit_tool_call(call)

                stream = self._tool_executor.stream_with_tools(
                    message=message,
                    model=model,
                    conversation_messages=conv_messages,
                    tool_history=prior_tool_history if prior_tool_history else None,
                    approval_fn=approval_fn,
                    on_tool_call=_on_call,
                    manifest=manifest,
                    should_stop=turn.stopped,
                    provenance=_tool_provenance(turn),
                )
                full_response = ""
                result = None
                try:
                    while True:
                        with turn.calling():
                            chunk = next(stream)
                        if chunk:
                            full_response += chunk
                            yield chunk
                except StopIteration as stop:
                    result = stop.value
                except GeneratorExit:
                    # Closed by the caller: the answer is abandoned, the
                    # record of the tools that ran is kept, nothing is saved.
                    try:
                        stream.close()
                    except Exception as exc:
                        logger.debug(f"Closing the tool stream failed: {exc}")
                    calls = list(ran)
                    self._last_tool_calls = calls
                    turn.results["tool_calls"] = calls
                    self._record_tool_calls(conversation_id, calls)
                    raise
                except Exception as exc:
                    if not full_response and not isinstance(exc, _CutAnswerError):
                        raise
                    # An answer cut after its first words -- streamed, or still
                    # held by the marker filter -- is never completed with
                    # another one nor saved: the record of the tools that ran
                    # is kept, and the turn says why it stopped.
                    calls = list(ran)
                    self._last_tool_calls = calls
                    turn.results["tool_calls"] = calls
                    # A stream that failed after its first words, told to the
                    # run: a pipeline step ends failed on it.
                    turn.results["stream_failed"] = True
                    self._record_tool_calls(conversation_id, calls)
                    logger.error(f"Tools pipeline answer cut: {exc}")
                    yield f"\n\n[ERR] Error: {exc}"
                    return

                if result is not None:
                    calls = list(result.tool_calls)
                    hints = getattr(result, "verification_hints", 0)
                    self._last_tool_calls = calls
                    self._last_verification_hints = hints
                    turn.results["tool_calls"] = calls
                    turn.results["verification_hints"] = hints
                    self._record_tool_calls(conversation_id, result.tool_calls)
                    full_response = result.response or full_response

                if turn.stopped():
                    return
                # A pipeline's step fails on it; a chat keeps the words shown.
                if turn.rows is not None and getattr(result, "failed", ""):
                    turn.results["stream_failed"] = True
                    return
                self._save_to_conversation(
                    conversation_id, message, full_response, model, turn=turn, journal=False, on_status=on_status,
                )
                return

            with turn.calling():
                result = self._tool_executor.execute_with_tools(
                    message=message,
                    model=model,
                    conversation_messages=conv_messages,
                    tool_history=prior_tool_history if prior_tool_history else None,
                    approval_fn=approval_fn,
                    # Live progress: each tool call is signalled as it executes,
                    # not batched after the loop finishes.
                    on_tool_call=turn.emit_tool_call,
                    manifest=manifest,
                    should_stop=turn.stopped,
                    provenance=_tool_provenance(turn),
                )

            # Store the tool calls
            calls = list(result.tool_calls)
            hints = getattr(result, "verification_hints", 0)
            self._last_tool_calls = calls
            self._last_verification_hints = hints
            turn.results["tool_calls"] = calls
            turn.results["verification_hints"] = hints

            # Record tool calls in per-conversation history
            self._record_tool_calls(conversation_id, result.tool_calls)
            if turn.stopped():
                return

            # Yield the final response
            if result.response:
                yield result.response
            # No answer was written, and its words say why: a pipeline's step
            # fails on it, and a chat keeps the words shown.
            if turn.rows is not None and getattr(result, "failed", ""):
                turn.results["stream_failed"] = True
                return

            # Save to the conversation when needed
            self._save_to_conversation(
                conversation_id, message, result.response, model, turn=turn, journal=False, on_status=on_status,
            )

        except Exception as e:
            logger.error(f"Tools pipeline error: {e}")
            # Fall back to the direct pipeline
            yield from self._execute_direct_pipeline(
                message, routing, conversation_id, on_status, turn=turn,
            )

    def _journal_switch(self, conversation_id: str | None) -> bool:
        """Whether the onion's journal lays this conversation's turn, as the chat executor reads it; off when the
        executor has no journal to lay one with, or the switch does not read."""
        if _journal_on is None or _ToolLoop is None or not conversation_id:
            return False
        try:
            return bool(_journal_on(conversation_id))
        except Exception as exc:
            logger.debug(f"Onion switch unreadable, read off: {exc}")
            return False

    def journal_lays(self, conversation_id: str | None) -> bool:
        """Whether the onion's journal lays this conversation's turns, as this executor reads the switch for a turn
        of its own (``_journal_switch``): for a caller that runs its turns through it, as the pipeline runner does,
        which then gives its own admission back."""
        return self._journal_switch(conversation_id)

    @staticmethod
    def _routed_to(routing: Any, model: str) -> Any:
        """The routing with ``model`` as its model, the caller's left as it was."""
        if getattr(routing, "model", None) == model:
            return routing
        routed = copy.copy(routing)
        routed.model = model
        return routed

    def _execute_tools_journal(
        self,
        message: str,
        routing: Any,
        conversation_id: str,
        on_status: Callable | None,
        approval_fn: Callable[[str, dict], bool] | None,
        model: str,
        manifest,
        turn: _Turn,
        persist: bool = True,
    ) -> Generator:
        """The tools pipeline on a turn the onion's journal lays: one ``Executor.execute`` call.

        The chat executor plans the window with the model the tools run on,
        admits it once, composes it once and runs the tool executor's rounds
        under it (``tool_loop``), the switch it was read with handed on; the
        conversation's last rows and the native replay of earlier calls are
        never read here. The calls the conversation's earlier turns made are
        handed with the loop (``ToolLoop.prior``): the window's tail lays them
        as data, newest first. The chat executor saves the turn and offers it
        to the capture and the curation; this pipeline saves nothing of its
        own, and handed ``persist`` False -- the tool phase of think and
        tools, whose pipeline saves the turn once -- the chat executor saves
        nothing either. Each call is recorded for the next turn as it runs,
        so a turn stopped, closed or failed keeps the record of the tools
        that ran. A failure is said in fixed words, never completed by
        another pipeline. Returns whether the chat executor's call ended
        without raising.
        """
        ran: list = []
        prior = tuple(self.get_tool_history(conversation_id))

        def _on_call(call) -> None:
            ran.append(call)
            self._record_tool_calls(conversation_id, [call])
            turn.emit_tool_call(call)

        loop = _ToolLoop(executor=self._tool_executor, manifest=manifest, approval_fn=approval_fn,
                         provenance=_tool_provenance(turn), on_tool_call=_on_call, prior=prior,
                         draft=turn.emit_draft if persist and turn.draft else None)
        gen = self._executor.execute(
            question=message,
            routing=self._routed_to(routing, model),
            document=None,
            refine=False,
            conversation_id=conversation_id,
            think=False,
            web_search=False,
            on_status=on_status,
            capability_block=_manifest_prompt_block(manifest),
            run=turn,
            journal=True,
            tool_loop=loop,
            **({} if persist else {"persist": False}),
        )
        try:
            for chunk in gen:
                if chunk:
                    yield chunk
        except GeneratorExit:
            gen.close()
            raise
        except Exception as exc:
            logger.error(f"Tools pipeline error on the journal: {type(exc).__name__}")
            # Told to the run, as a stream that failed is: no answer stands.
            turn.results["stream_failed"] = True
            yield "\n\n[ERR] The tools pipeline failed"
            return False
        finally:
            calls = list(ran)
            self._last_tool_calls = calls
            turn.results["tool_calls"] = calls
            hints = turn.results.get("verification_hints", 0)
            self._last_verification_hints = hints if type(hints) is int else 0
        return True

    def _execute_think_tools_pipeline(
        self,
        message: str,
        routing: Any,
        conversation_id: str | None,
        on_status: Callable | None,
        approval_fn: Callable[[str, dict], bool] | None = None,
        model_override: str | None = None,
        manifest=None,
        turn: _Turn | None = None,
    ) -> Generator:
        """Think+tools pipeline: thinking first, then tools when needed.

        Combines the think mode with tool use for complex requests
        that need both reasoning and execution.
        approval_fn is the per-invocation tool-approval gate,
        threaded from execute() into the tools phase. A turn stopped during
        phase 1 runs no tool phase; a turn stopped during phase 2 keeps the
        record of the tools that ran and saves nothing. A first pass whose
        stream failed, before or after its first words, gave no answer: no
        tool phase runs and nothing is saved, its error said as the chat
        executor said it.

        With the onion on, both phases are laid by its journal: the switch
        is read once for the turn and handed to both chat-executor calls, and
        the tool phase runs as the tools pipeline does on the journal
        (``_execute_tools_journal``), its own window and its rounds inside it,
        the chat executor saving nothing. Its answer is held until its loop
        ends and shown, as off the journal, only when a tool ran. A first
        pass that ends by name -- a window or an admission refused, a stream
        that failed, a turn queued offline -- ends the turn there, said as
        the chat executor said it, and nothing is saved. A tool phase that
        ends so -- or whose chat-executor call raised -- is said apart, after
        a blank line, and joins nothing: the first pass is saved alone,
        flagged ``assistant``, its report left on the run for a runner to end
        the step by. The turn is saved once, by this pipeline, with the label
        the run reports -- the union of the labels of the requests sent on
        it, both phases' among them -- flagged ``assistant+tool`` only when
        the tool phase's answer stands in it, then offered once to the
        capture and once to the curation.
        """
        turn = turn if turn is not None else self._legacy_turn()
        # Phase 1: direct call with think mode for the reasoning pass
        full_response = ""
        # Lot 5: the tool phase (Phase 2 below) honors the optimize-selected
        # model; the reasoning pass (Phase 1, via routing) stays on the selected
        # model to preserve reasoning quality.
        model = model_override or getattr(routing, 'model', self._default_model)
        # The onion's switch, read once for this turn now its stop is live:
        # both phases are handed it.
        journal = self._journal_switch(conversation_id)
        # Whether the first pass's stream failed, or its turn was queued, is
        # its own call's to say: a run a pipeline runner hands on may carry an
        # earlier step's.
        for key in ("stream_failed", "offline_queued"):
            turn.results.pop(key, None)

        try:
            # persist=False: this pipeline owns the final save below, after the
            # Phase 2 tool-output block is appended. Letting the Executor save
            # here would duplicate the user message and persist only the
            # reasoning text, dropping the tool output on reload.
            gen = self._executor.execute(
                question=message,
                routing=routing,
                document=None,
                refine=False,
                conversation_id=conversation_id,
                think=True,
                web_search=False,
                on_status=on_status,
                persist=False,
                capability_block=_manifest_prompt_block(manifest),
                run=turn,
                **({"journal": True} if journal else {}),
            )
            for chunk in gen:
                if chunk:
                    if isinstance(chunk, tuple):
                        yield chunk
                        if len(chunk) == 2 and chunk[0] != "thinking":
                            full_response += chunk[1]
                    else:
                        full_response += chunk
                        yield chunk

        except Exception as e:
            logger.error(f"Think phase error in think+tools pipeline: {e}")
            # A pipeline's step fails on it; a chat keeps the words shown.
            if turn.rows is not None:
                turn.results["stream_failed"] = True
            yield f"\n\n[Error during thinking: {e}]"
            return

        if turn.stopped():
            return
        # A first pass that gave no answer runs no tool phase, and nothing is
        # saved: its error was said as it came.
        if _no_answer(turn.results, journal) is not None:
            return
        # The first pass's code verification, the turn's: the tool phase's own
        # chat-executor call, on the journal, verifies nothing of its own.
        own = turn.results.get("verification_results") or []
        flagged = False

        # Phase 2: run the tools. With a capability manifest the phase is
        # armed by the manifest itself (the model decides against the full
        # reachable set); the keyword verdict remains the legacy gate when
        # no manifest is present.
        _keyword_verdict = (
            self._tool_executor.should_use_tools(
                message, getattr(routing, 'model', self._default_model)
            )
            if self.tool_executor_available else False
        )
        armed = _phase2_tools_armed(
            self.tool_executor_available, _keyword_verdict, manifest,
        )
        if armed and journal:
            held, whole = [], True
            tools = self._execute_tools_journal(
                message, routing, conversation_id, on_status, approval_fn=approval_fn, model=model,
                manifest=manifest, turn=turn, persist=False,
            )
            while True:
                try:
                    chunk = next(tools)
                except StopIteration as done:
                    whole = done.value is not False
                    break
                if isinstance(chunk, str):
                    held.append(chunk)
            answer = "".join(held)
            if turn.stopped():
                return
            if not whole or _no_answer(turn.results, True) is not None:
                # The tool phase ended by name: said apart from the first pass,
                # which is saved alone; what it reported stays on the run.
                if answer.strip():
                    yield "\n\n"
                    yield answer.lstrip("\n")
            elif turn.results.get("tool_calls") and answer:
                yield "\n\n"
                yield answer
                full_response += "\n\n" + answer
                flagged = True
        elif armed:
            conv_messages = self._get_conversation_context(conversation_id)
            read: dict = {}
            conv_messages += self._project_messages(message, conversation_id, None, model, turn, facts=read)
            turn.laid = turn.laid or (model, [*conv_messages, {"role": "user", "content": message}])

            # Prior tool call history for multi-turn context
            prior_tool_history = self.get_tool_history(conversation_id) if conversation_id else []

            try:
                with turn.calling(draft=False):
                    result = self._tool_executor.execute_with_tools(
                        message=message,
                        model=model,
                        conversation_messages=conv_messages,
                        tool_history=prior_tool_history if prior_tool_history else None,
                        approval_fn=approval_fn,
                        # Live progress: each tool call is signalled as it
                        # executes, not batched after the loop finishes.
                        on_tool_call=turn.emit_tool_call,
                        manifest=manifest,
                        should_stop=turn.stopped,
                        provenance=_tool_provenance(turn),
                    )
                calls = list(result.tool_calls)
                hints = getattr(result, "verification_hints", 0)
                self._last_tool_calls = calls
                self._last_verification_hints = hints
                turn.results["tool_calls"] = calls
                turn.results["verification_hints"] = hints

                # Record tool calls in per-conversation history
                self._record_tool_calls(conversation_id, result.tool_calls)

                # When the tools produced results, append them (and fold them
                # into full_response so the final save persists the tool output)
                if not turn.stopped() and result.tool_calls and result.response and not getattr(result, "failed", ""):
                    yield "\n\n"
                    yield result.response
                    full_response += "\n\n" + result.response
                    # The answer keeps what its first pass read, unless only the tools' pass read passages.
                    if not (turn.results.get("project_context") or {}).get("passages"):
                        turn.results.update(read)

            except Exception as e:
                logger.warning(f"Tools phase failed (think+tools): {e}")

        # The executor wrote the first pass's verification results into the turn.
        self._last_verification_results = own
        turn.results["verification_results"] = own

        # Persist the full turn (reasoning + any tool output). The Executor's
        # internal save was suppressed (persist=False) so this single save owns
        # the complete assistant message. _save_to_conversation no-ops on an
        # empty response, so a Phase 1 hard error (which returns early above)
        # persists nothing here. A stopped turn is not saved. On the journal
        # the answer carries the label of every request both phases sent.
        if turn.stopped():
            return
        if journal:
            self._save_to_conversation(conversation_id, message, full_response, model, turn=turn, journal=True,
                                       context_label=turn.results.get("context_label"),
                                       answer_origin="assistant+tool" if flagged else "assistant",
                                       on_status=on_status)
        else:
            self._save_to_conversation(conversation_id, message, full_response, model, turn=turn, journal=False,
                                       on_status=on_status)

    def _execute_reasoning_pipeline(
        self,
        message: str,
        routing: Any,
        conversation_id: str | None,
        on_status: Callable | None,
        turn: _Turn | None = None,
    ) -> Generator:
        """Reasoning pipeline: multi-step decomposition and solving.

        Uses the ReasoningEngine to decompose the request into
        sub-steps, solve them sequentially, then synthesize a final
        response. Steps are emitted via the on_reasoning_step callback.
        The engine checks the turn's stop before every model call. It
        builds its own context, the question alone: with the onion on, it
        says so in a status line once it has returned -- never before the
        fallback, which the journal lays -- and its save, with the wide label,
        is offered to the capture and the curation as any pipeline's is.
        """
        turn = turn if turn is not None else self._legacy_turn()
        if not self.reasoning_available:
            # Fall back to the think pipeline
            logger.warning("ReasoningEngine unavailable, falling back to think")
            yield from self._execute_direct_pipeline(
                message, routing, conversation_id, on_status,
                think=True, web_search=False, verify_code=False, turn=turn,
            )
            return

        model = getattr(routing, 'model', self._default_model)
        # The onion's switch, read once for this turn: the engine's context is its own.
        journal = self._journal_switch(conversation_id)

        try:
            # The result is this call's to give: a run a pipeline runner hands
            # on may carry an earlier step's.
            turn.results.pop("reasoning_result", None)
            progress = _reasoning_progress(turn.steps)
            gen = self._reasoning_engine.execute_reasoning(
                question=message,
                # None lets the engine resolve the strategy
                # from reasoning.yaml (default_strategy) instead of pinning
                # "decompose" and leaving the other strategies unreachable.
                strategy=None,
                model=model,
                on_step=turn.emit_reasoning_step,
                should_stop=turn.stopped,
                # The engine's steps become the turn's frames when it records them.
                **({"on_progress": progress} if progress is not None else {}),
            )

            full_response = ""
            for chunk in turn.within(gen):
                if isinstance(chunk, tuple):
                    chunk_type, chunk_data = chunk
                    if chunk_type == "reasoning_step":
                        yield ("reasoning_step", chunk_data)
                    elif chunk_type == "reasoning_done":
                        self._last_reasoning_result = chunk_data
                        turn.results["reasoning_result"] = chunk_data
                        yield ("reasoning_done", chunk_data)
                else:
                    # Final response text
                    full_response += chunk
                    yield chunk
            # The engine returned: its context was its own, never the window.
            if journal and on_status:
                on_status(_OUTSIDE_WINDOW["reasoning"])

            # Save to the conversation (a stopped turn is not saved)
            if turn.stopped():
                return
            # The engine's model gave no answer, and its words say why: a
            # pipeline's step fails on it, and a chat keeps the words shown.
            if turn.rows is not None and getattr(turn.results.get("reasoning_result"), "failed", ""):
                turn.results["stream_failed"] = True
                return
            self._save_to_conversation(
                conversation_id, message, full_response, model, turn=turn, journal=journal,
            )

        except Exception as e:
            if turn.stopped():
                return
            logger.error(f"Reasoning pipeline error: {e}")
            # Fall back to the direct pipeline with think
            yield from self._execute_direct_pipeline(
                message, routing, conversation_id, on_status,
                think=True, web_search=False, verify_code=False, turn=turn,
            )

    # -----------------------------------------------------------------
    # Consensus pipeline
    # -----------------------------------------------------------------

    def _execute_consensus_pipeline(
        self,
        message: str,
        routing: Any,
        conversation_id: str | None,
        on_status: Callable | None,
        models: list[str] | None = None,
        strategy: str | None = None,
        turn: _Turn | None = None,
    ) -> Generator:
        """Consensus pipeline: query N models and merge.

        Uses the ConsensusEngine to query several models in parallel,
        compare the responses, and select the best one. A stopped turn
        stops waiting for the models, merges nothing and saves nothing. It
        builds its own context, the query alone: with the onion on, it says
        so in a status line once it has returned -- never before the
        fallback, which the journal lays -- and its save, with the wide
        label, is offered to the capture and the curation as any pipeline's
        is.
        """
        turn = turn if turn is not None else self._legacy_turn()
        if not self.consensus_available:
            # Fall back to the direct pipeline
            logger.warning("ConsensusEngine unavailable, falling back to direct")
            yield from self._execute_direct_pipeline(
                message, routing, conversation_id, on_status,
                think=False, web_search=False, verify_code=False, turn=turn,
            )
            return

        model = getattr(routing, 'model', self._default_model)
        # The onion's switch, read once for this turn: the engine's context is its own.
        journal = self._journal_switch(conversation_id)

        try:
            progress = _consensus_progress(turn.steps)
            gen = self._consensus_engine.execute_consensus(
                query=message,
                models=models,
                strategy=strategy,
                on_model_done=turn.emit_consensus_model,
                should_stop=turn.stopped,
                # The query and the comparison become the turn's frames.
                **({"on_progress": progress} if progress is not None else {}),
            )

            full_response = ""
            for chunk in turn.within(gen):
                if isinstance(chunk, tuple):
                    chunk_type, chunk_data = chunk
                    if chunk_type == "consensus_model_done":
                        yield ("consensus_model_done", chunk_data)
                    elif chunk_type == "consensus_done":
                        self._last_consensus_result = chunk_data
                        turn.results["consensus_result"] = chunk_data
                        yield ("consensus_done", chunk_data)
                else:
                    # Selected response text
                    full_response += chunk
                    yield chunk
            # The engine returned: its context was its own, never the window.
            if journal and on_status:
                on_status(_OUTSIDE_WINDOW["consensus"])

            # Save to the conversation (a stopped turn is not saved)
            if turn.stopped():
                return
            self._save_to_conversation(
                conversation_id, message, full_response, model, turn=turn, journal=journal,
            )

        except Exception as e:
            if turn.stopped():
                return
            logger.error(f"Consensus pipeline error: {e}")
            # Fall back to the direct pipeline
            yield from self._execute_direct_pipeline(
                message, routing, conversation_id, on_status,
                think=False, web_search=False, verify_code=False, turn=turn,
            )

    # -----------------------------------------------------------------
    # Self-correction pipeline
    # -----------------------------------------------------------------

    def _execute_self_correct_pipeline(
        self,
        message: str,
        routing: Any,
        conversation_id: str | None,
        on_status: Callable | None,
        turn: _Turn | None = None,
    ) -> Generator:
        """Self-correction pipeline: generate then correct.

        1. Generate the initial response via the direct pipeline
        2. Run the self-correction over the response
        3. Return the best version

        Falls back to direct when the SelfCorrectionEngine is
        unavailable. A turn stopped during phase 1 never reaches the
        engine; the engine checks the stop before each model call; a
        stopped turn gets no fallback reply and skips this pipeline's save.
        A turn stopped during phase 2 keeps its whole first draft saved. A
        first answer that was never whole -- its stream failed, before or
        after its first words, or on the journal its window or its
        admission refused, or its turn queued offline -- is neither corrected
        nor saved, the turn stopped or not: its step ends failed (cancelled
        for an admission or the queue), the correction is not run, and the
        turn says why in fixed words.

        With the onion on, the first draft is laid by its journal, the
        switch read once for the turn and handed on; the correction pass
        builds its own context, the question and the draft, and says so in a
        status line once it has returned. Every save, with the wide label, is
        offered to the capture and the curation as any pipeline's is.
        """
        turn = turn if turn is not None else self._legacy_turn()
        if not self.self_correction_available:
            logger.warning("SelfCorrectionEngine unavailable, falling back to direct")
            yield from self._execute_direct_pipeline(
                message, routing, conversation_id, on_status,
                think=False, web_search=False, verify_code=False, turn=turn,
            )
            return

        model = getattr(routing, 'model', self._default_model)
        # The onion's switch, read once for this turn now its stop is live.
        journal = self._journal_switch(conversation_id)

        # Two steps on the turn's recorder, with no progress: the passes
        # stop early, so the pass number stays in words (correction_step).
        # A step left open by a stop is closed by the relay.
        emit = _step_recorder(turn.steps)
        step_run = None if emit is None else emit(
            "start_run", "self_correct", "self_correct", total=2)

        def step(event, *args, **kwargs):
            if step_run is not None:
                emit(event, step_run, *args, **kwargs)

        step("pending", 0, "Write a first answer")
        step("pending", 1, "Check and correct")

        # Phase 1: generate the initial response (no streaming)
        if on_status:
            on_status("Generating initial response...")
        step("running", 0)

        initial_response = ""
        # Whether the draft's stream failed, or its turn was queued, is its
        # own call's to say: a run a pipeline runner hands on may carry an
        # earlier step's.
        for key in ("stream_failed", "offline_queued"):
            turn.results.pop(key, None)
        try:
            # persist=False: the draft is this pipeline's to save -- once,
            # with the corrected reply, or alone when the turn stops after
            # it (a stopped self-correction has saved its first draft).
            gen = self._executor.execute(
                question=message,
                routing=routing,
                document=None,
                refine=False,
                conversation_id=conversation_id,
                think=False,
                web_search=False,
                on_status=on_status,
                run=turn,
                persist=False,
                **({"journal": True} if journal else {}),
            )
            for chunk in gen:
                if chunk:
                    if isinstance(chunk, tuple):
                        if len(chunk) == 2 and chunk[0] != "thinking":
                            initial_response += chunk[1]
                    else:
                        initial_response += chunk
        except Exception as e:
            logger.error(f"Initial generation error: {e}")
            # A pipeline's step fails on it; a chat keeps the words shown.
            if turn.rows is not None:
                turn.results["stream_failed"] = True
            step("end", 0, "failed", reason=str(e))
            step("end", 1, "not_run", reason="No first answer to check")
            yield f"\n\n[Error: {e}]"
            return

        if turn.stopped():
            # A draft the Stop cut short is no answer, as the executor's own
            # rule has it, nor one that never was whole -- its stream failed,
            # or on the journal its window or its admission refused, its turn
            # queued; a whole draft stopped before its correction is kept.
            if (initial_response and not turn.results.get("cancelled")
                    and _no_answer(turn.results, journal) is None):
                self._save_to_conversation(conversation_id, message, initial_response, model, turn=turn,
                                           journal=journal)
            return

        # A draft that was never whole is no draft to correct: nothing is
        # corrected, nothing saved, and the turn says why in fixed words --
        # the executor's own for a refusal, which never carry an exception's.
        why = _no_answer(turn.results, journal)
        if why is not None:
            said = {"failed": _DRAFT_FAILED, "refused": str(turn.results.get("step_error")),
                    "admission": f"[ERR] {turn.results.get('admission_refused')}",
                    "offline": initial_response.strip() or "[!] Ollama offline -- request not sent"}[why]
            step("end", 0, "cancelled" if why in ("admission", "offline") else "failed", reason=said)
            step("end", 1, "not_run", reason="No first answer to check")
            yield "\n\n" + said if why == "failed" else said
            return

        if not initial_response:
            # A fixed server error: the step it ends is failed.
            turn.results["step_error"] = "[ERR] No initial response generated"
            step("end", 0, "failed", reason="[ERR] No initial response generated")
            step("end", 1, "not_run", reason="No first answer to check")
            yield "[ERR] No initial response generated"
            return
        step("end", 0, "done")

        # Phase 2: self-correction, outside the onion's window, named so once
        # it has returned.
        if on_status:
            on_status("Running self-correction...")
        step("running", 1)

        try:
            gen = self._self_correction_engine.execute_self_correction(
                user_message=message,
                response=initial_response,
                model=model,
                should_stop=turn.stopped,
            )

            full_response = ""
            for chunk in turn.within(gen):
                if isinstance(chunk, tuple):
                    chunk_type, chunk_data = chunk
                    if chunk_type == "correction_step":
                        yield ("correction_step", chunk_data)
                        turn.emit_correction_step(chunk_data)
                    elif chunk_type == "correction_done":
                        self._last_correction_result = chunk_data
                        turn.results["correction_result"] = chunk_data
                        yield ("correction_done", chunk_data)
                else:
                    full_response += chunk
                    yield chunk
            if journal and on_status:
                on_status(_OUTSIDE_WINDOW["self_correct"])

            # Save the corrected reply; a stopped turn keeps its first draft
            if turn.stopped():
                self._save_to_conversation(conversation_id, message, initial_response, model, turn=turn,
                                           journal=journal)
                return
            step("end", 1, "done")
            self._save_to_conversation(
                conversation_id, message, full_response, model, turn=turn, journal=journal,
            )

        except Exception as e:
            logger.error(f"self_correct pipeline error: {e}")
            # A stopped turn gets no fallback reply; it keeps its first draft.
            if turn.stopped():
                self._save_to_conversation(conversation_id, message, initial_response, model, turn=turn,
                                           journal=journal)
                return
            step("end", 1, "failed", reason=str(e))
            # Fallback: stream the initial response
            yield initial_response
            self._save_to_conversation(
                conversation_id, message, initial_response, model, turn=turn, journal=journal,
            )

    # -----------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------

    def _run_code_verification(
        self, response_text: str, question: str, model: str,
        turn: _Turn | None = None,
    ) -> None:
        """Run the code verification over the response.

        Never starts on a stopped turn; its results are the turn's.
        """
        turn = turn if turn is not None else self._legacy_turn()
        if not self.verification_available or turn.stopped():
            return

        try:
            results = self._verification_engine.verify_response_code_blocks(
                response_text=response_text,
                original_question=question,
                model=model,
                timeout=30,
            )
            if results:
                self._last_verification_results = results
                turn.results["verification_results"] = results
                for vr in results:
                    logger.info(
                        f"AgenticExecutor verification ({vr.language}): "
                        f"status={vr.status}, iterations={vr.iterations}"
                    )
        except Exception as e:
            logger.warning(f"Code verification failed: {e}")

    def _legacy_turn(self) -> _Turn:
        """A turn for an internal pipeline called without one.

        Its hooks are the instance's default hooks, which only a test sets;
        execute() always hands its own turn, so no call relays through them.
        """
        return _Turn(
            None,
            on_tool_call=self._on_tool_call,
            on_reasoning_step=self._on_reasoning_step,
            on_consensus_model=self._on_consensus_model,
            on_correction_step=self._on_correction_step,
        )

    def _project_messages(
        self, message: str, conversation_id: str | None, on_status: Callable | None, model: str, turn: _Turn,
        facts: dict | None = None,
    ) -> list[dict]:
        """What the conversation's project brings to a tool turn this executor lays itself: its instructions, as the
        user's own words, and the passages of its files, quoted as data, one message before the question, asked for on
        every turn as the optimizer asks for them;
        none for a conversation of no project. What was read is told to the run, or to ``facts`` when it is handed,
        and the answer's label carries it.
        """
        compose = getattr(self._executor, "_project_part", None)
        if not conversation_id or not callable(compose):
            return []
        asked = getattr(self._executor, "project_instructions", None)
        said = asked(conversation_id).strip() if callable(asked) else ""
        own = [{"role": "user", "content": said}] if said else []
        try:
            part = compose(message, conversation_id, on_status or (lambda _said: None),
                           turn.results if facts is None else facts, answer_model=model, always=True)
        except Exception as exc:
            logger.warning(f"The project's context could not be read for the tools: {exc}")
            return own
        if not isinstance(part, tuple):
            return own
        text, label = part
        held = turn.results.get("context_label")
        turn.results["context_label"] = _join_labels([held, label] if held else [label])
        laid = [{"role": "user", "content": "\n\n".join(one for one in (said, text.strip()) if one)}]
        if _passages_read is not None:
            _passages_read(turn.results if facts is None else facts, laid, turn.passages)
        return laid

    def _get_conversation_context(
        self, conversation_id: str | None,
    ) -> list[dict]:
        """Retrieve conversation context for the ToolExecutor.

        Convert conversation messages to Ollama format.
        """
        if not conversation_id:
            return []

        try:
            from .conversation import conversation_manager
            if conversation_manager is None:
                return []

            messages = conversation_manager.get_messages(conversation_id)
            if not messages:
                return []

            # Convert to Ollama format (role + content). Only the user's
            # turns and the answers enter the context: a row of any other
            # role -- a system message a peer's copy carried -- is no turn
            # of the conversation and never reaches the model.
            ollama_messages = []
            turns = [msg for msg in messages if msg.role in ("user", "assistant")]
            for msg in turns[-10:]:  # Keep the last 10 messages
                ollama_messages.append({
                    "role": msg.role,
                    "content": msg.content,
                })
            return ollama_messages

        except Exception as e:
            logger.debug(f"Could not load the conversation context: {e}")
            return []

    @staticmethod
    def _answer_label(store, conversation_id, user_message, origin, segments, turn) -> tuple[list, list]:
        """The label of an answer a pipeline saves: everything the turn's requests could have held.

        The engines are not followed call by call, so the union is taken of
        what a pipeline may hand them: the question's own parts, the last ten
        turns the context read hands, any request the executor reported to
        the run, and the tool kind the answer's flag already names. A store
        that keeps no labels hands bare turns, read legacy.
        """
        parts = [_user_turn_label(user_message, origin, segments), (["tool"], [])]
        try:
            reader = getattr(store, "get_labelled_context_messages", None)
            if not callable(reader):
                reader = getattr(store, "get_context_messages", None)
            rows = reader(conversation_id) if callable(reader) else None
        except Exception:
            rows = None
        if rows is None:
            # A store that cannot hand its turns back vouches for none.
            parts.append((["legacy"], []))
        else:
            parts.extend(_message_label(row) for row in rows[-10:])
        results = getattr(turn, "results", None)
        reported = results.get("context_label") if isinstance(results, dict) else None
        if reported:
            parts.append(reported)
        return _join_labels(parts)

    def _ask_sentences(self, turn, passages: list, found: list, told: list, answer: str,
                       on_status: Callable | None) -> None:
        """What a whole answer lacks of its sentences, asked of its model once more through the chat executor, over
        the messages its passages came in. A stop meanwhile ends the request alone: the answer is whole
        (``answer_whole``) and saved. It never breaks a turn."""
        ask = getattr(self._executor, "ask_sentences", None)
        if not (found and turn.laid and on_status is not None and callable(ask)) or turn.stopped():
            return
        turn.results["answer_whole"] = True
        try:
            model, messages = turn.laid
            ask(turn.results, passages, found, told, model=model, messages=messages, answer=answer, stop=turn.stop,
                on_status=on_status)
        except Exception as exc:
            logger.warning(f"The sentences an answer lacked could not be asked for: {type(exc).__name__}")
        if not turn.stopped():
            turn.results.pop("answer_whole", None)

    def _save_to_conversation(
        self,
        conversation_id: str | None,
        user_message: str,
        assistant_response: str,
        model: str,
        turn: _Turn | None = None,
        journal: bool | None = None,
        context_label: tuple | None = None,
        answer_origin: str = "assistant+tool",
        on_status: Callable | None = None,
    ) -> None:
        """Save messages in the conversation.

        Used by the pipelines that do not go through the Executor
        (which handles saving internally). The user message is judged by
        the claim the turn carries, when it carries one: the claimed text
        keeps the claim's origin and segments, any other text -- a prompt a
        pipeline composed from the turn -- is saved as legacy. With no
        claim no one vouches for the message, and it is saved as legacy:
        only a claim makes words typed. The answer carries the wide label
        (``_answer_label``) unless the pipeline hands the label its run
        reports (``context_label``: the union of the labels of the requests
        sent on the run, as think and tools hands it on the journal), and is
        flagged ``answer_origin``.

        Once both rows are written the save passes the one door every save
        a pipeline makes itself passes (``offer_saved_turn``): on the
        journal path only -- ``journal``, the switch as the pipeline read it
        once at the start of its turn -- the turn is offered once to the
        capture and once to the curation. Off it, or when a row failed,
        nothing follows the rows. With ``on_status``, an answer that cites
        without its sentences is asked for them once before it is saved.
        """
        if not conversation_id or not assistant_response:
            return
        passages = getattr(turn, "passages", None)
        if passages and _keep_quotations is not None:
            # The answer saved is not always the one a call gave: corrected, or joined to the tools' own.
            told: list = []
            found = _keep_quotations(turn.results, passages, assistant_response, told)
            self._ask_sentences(turn, passages, found, told, assistant_response, on_status)

        try:
            from .conversation import conversation_manager
            if conversation_manager is None:
                return

            claim = getattr(turn, "user_turn", None)
            origin, segments = claim.parts_for(user_message) if claim is not None else ("legacy", [])
            context, lineage = (self._answer_label(conversation_manager, conversation_id, user_message,
                                                   origin, segments, turn)
                                if context_label is None else (list(context_label[0]), list(context_label[1])))
            turn_store = getattr(turn, "rows", None) or conversation_manager
            asked = turn_store.add_message(
                conv_id=conversation_id,
                role="user",
                content=user_message,
                origin=origin,
                segments=segments,
            )
            # Save the response, flagged: a pipeline that may have called
            # tools stands behind it.
            said = turn_store.add_message(
                conv_id=conversation_id,
                role="assistant",
                content=assistant_response,
                model=model,
                metadata=_answer_metadata(model, turn),
                origin=answer_origin,
                context=context,
                lineage=lineage,
            )
            if turn is not None and _note_stored is not None:
                _note_stored(turn.results, asked, said)
            if _offer_saved_turn is not None and journal is not False:
                if turn_store is conversation_manager:
                    _offer_saved_turn(conversation_manager, conversation_id, journal=journal)
                else:
                    turn_store.once_saved(lambda: _offer_saved_turn(conversation_manager, conversation_id, journal=journal))

        except Exception as e:
            # WARNING + traceback, not DEBUG: a swallowed DEBUG here is exactly
            # what hid the v2.0.1 data-loss bug (every agentic turn dropped
            # silently). A persistence failure must be visible in normal logs.
            logger.warning("Conversation save failed: %s", e, exc_info=True)

    def _execute_cascading_pipeline(
        self,
        message: str,
        routing: Any,
        conversation_id: str | None,
        on_status: Callable | None,
        turn: _Turn | None = None,
    ) -> Generator:
        """Cascading pipeline -- route through progressive tiers.

        Uses CascadingInference to try fast -> standard -> power models,
        stopping at the first tier whose response meets the quality threshold.
        """
        if not self.cascading_available:
            yield "[ERR] Cascading inference not available"
            return
        # The onion's switch, read once for this turn: its save is offered by it.
        journal = self._journal_switch(conversation_id)

        if on_status:
            on_status("[>] Running cascading inference...")

        try:
            result = self._cascading_inference.cascade(
                query=message,
                task_type=getattr(routing, "task_type", None),
            )
            self._last_cascade_result = result
            if turn is not None:
                turn.results["cascade_result"] = result

            if result.final_response:
                yield result.final_response
                # Persistence: this pipeline does not run through the Executor,
                # so it must save the turn itself. Without this, cascading
                # conversations were empty on reload (same data-loss class as
                # the v2.0.1 tools-pipeline bug).
                self._save_to_conversation(
                    conversation_id,
                    message,
                    result.final_response,
                    getattr(result, "model", None) or self._default_model,
                    turn=turn,
                    journal=journal,
                )

            # Emit cascade result as structured event
            yield ("cascade_done", result)

            if on_status:
                on_status(
                    f"[OK] Cascade resolved at tier {result.tier_index} "
                    f"({result.tier_name}), score={result.score:.3f}, "
                    f"latency={result.total_latency_ms:.0f}ms"
                )

            # Also store on the base executor for property access
            if self._executor is not None and hasattr(self._executor, "_last_cascade_result"):
                self._executor._last_cascade_result = result

        except Exception as e:
            logger.error("Cascading pipeline error: %s", e)
            yield f"\n\n[ERR] Cascading inference failed: {e}"

    def _execute_speculative_pipeline(
        self,
        message: str,
        routing: Any,
        conversation_id: str | None,
        on_status: Callable | None,
        turn: _Turn | None = None,
    ) -> Generator:
        """Speculative pipeline -- draft-verify pattern.

        Uses SpeculativeGenerator: a fast model drafts, a larger model verifies.
        Mutually exclusive with cascading inference.
        """
        if not self.speculative_available:
            yield "[ERR] Speculative generation not available"
            return
        # The onion's switch, read once for this turn: its save is offered by it.
        journal = self._journal_switch(conversation_id)

        if on_status:
            on_status("[>] Running speculative generation (draft-verify)...")

        try:
            result = self._speculative_generator.generate(
                query=message,
                task_type=getattr(routing, "task_type", None),
            )
            self._last_speculative_result = result
            if turn is not None:
                turn.results["speculative_result"] = result

            if result.final_response:
                yield result.final_response
                # Persistence: this pipeline does not run through the Executor,
                # so it must save the turn itself. Without this, speculative
                # conversations were empty on reload (same data-loss class as
                # the v2.0.1 tools-pipeline bug).
                self._save_to_conversation(
                    conversation_id,
                    message,
                    result.final_response,
                    getattr(result, "model", None) or self._default_model,
                    turn=turn,
                    journal=journal,
                )

            # Emit speculative result as structured event
            yield ("speculative_done", result)

            if on_status:
                accepted = "draft accepted" if result.draft_accepted else "verify used"
                on_status(
                    f"[OK] Speculative: {accepted}, iterations={result.iterations}, "
                    f"convergence={result.convergence_score:.3f}, "
                    f"latency={result.total_latency_ms:.0f}ms"
                )

            # Also store on the base executor for property access
            if self._executor is not None and hasattr(self._executor, "_last_speculative_result"):
                self._executor._last_speculative_result = result

        except Exception as e:
            logger.error("Speculative pipeline error: %s", e)
            yield f"\n\n[ERR] Speculative generation failed: {e}"

    def reset(self) -> None:
        """Reset state between executions."""
        self._last_tool_calls = []
        self._last_verification_results = []
        self._last_verification_hints = 0
        self._last_pipeline = PIPELINE_DIRECT
        self._last_task_analysis = None
        self._last_reasoning_result = None
        self._last_correction_result = None
        self._last_cascade_result = None
        self._last_speculative_result = None
        self._on_tool_call = None
        self._on_reasoning_step = None
        self._on_consensus_model = None
        self._on_correction_step = None

    def cancel(self) -> None:
        """Stop every live call of this executor: the emergency broadcast.

        A turn stops through its own run; this reaches every call at once,
        then asks the base executor to stop every call of its own.
        """
        with self._live_lock:
            stops = list(self._live_stops)
        for stop in stops:
            stop.set()
        if self._executor is not None and hasattr(self._executor, 'cancel'):
            self._executor.cancel()


# =============================================================================
# SINGLETON
# =============================================================================

# Lot 5: the fast tool model is configured out of band (OPTI_FAST_TOOL_MODEL),
# so optimize is inert until it is set -- the selected (strong) model stays the
# default for agentic work otherwise.
agentic_executor = AgenticExecutor(
    fast_tool_model=os.getenv("OPTI_FAST_TOOL_MODEL") or None,
)


# The conversations this process forgot: no tool call of theirs is recorded again, until one comes back under its
# id (``unforget_conversation``).
_FORGOTTEN: set[str] = set()


def forget_conversation(conversation_id: str) -> int:
    """Let go of the tool calls this process remembers of a deleted conversation; how many. None is recorded for it
    from then on."""
    _FORGOTTEN.add(conversation_id)
    return agentic_executor.clear_tool_history(conversation_id)


def unforget_conversation(conversation_id: str) -> None:
    """Record the conversation's tool calls again: it came back under its id."""
    _FORGOTTEN.discard(conversation_id)
