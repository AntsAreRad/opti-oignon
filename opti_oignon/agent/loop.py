#!/usr/bin/env python3
"""The agent loop.

A multi-turn streaming loop with a configurable
round cap whose default is the Odysseus reference value of 20. Each round
streams a model response, resolves any tool calls (``dispatch``), executes them
through the disposable bwrap sandbox seam (never the host), observes the
results -- wrapped as untrusted data (``untrusted_context``) -- and continues
until the model returns a final answer with no tool calls or the cap is reached.
A bounded verifier mirrors the reference, capped at ``_VERIFIER_MAX_ROUNDS`` so
it never loops forever.

The loop never raises into the conversation path: a model-stream failure, a
parser miss, a refused tool, or a tool error all become observations, not
exceptions. The model client and the sandbox are injected, so the loop is
isolatable and its runtime tests collect without the backend. The model client
is either an object with ``stream(messages, tools=None)`` or a callable with the
same signature, yielding Ollama-shaped chunks (``{"message": {"content": ...,
"tool_calls": ...}}``); a single response dict is also accepted.

The memory working block (``retrieval.working_block``), which the memory layer
leaves unwrapped, is consumed here through ``untrusted_context`` and injected as
an untrusted user-role message before the task.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from opti_oignon.agent import allowlists, dispatch, untrusted_context
from opti_oignon.agent import tools as agent_tools

# Guarded PyYAML import for the local hardening loader (the
# load_diagnostics_config precedent: config_loader.py is deliberately not
# edited; a missing dependency falls back to the in-module defaults).
try:
    import yaml as _yaml
except Exception:  # pragma: no cover - PyYAML is a pinned dependency
    _yaml = None

# Guarded governor seam (AGT_SPEC 6.6): when the run's executor path holds a
# thread-local admission ticket, the loop derives its budgets from the
# admitted num_ctx; absent module, absent ticket, or a non-admission action,
# the static floors hold (honest provenance, never a fabricated claim).
try:
    from opti_oignon.resource_governor import get_active_ticket as _get_active_ticket
except Exception:  # pragma: no cover - governor is optional at import time
    _get_active_ticket = None

logger = logging.getLogger(__name__)

# Module conventions (Theme 3).
checkpoint_before_apply = True
FEATURE_AVAILABLE = True

# Round caps. The default mirrors the Odysseus reference; the hard ceiling
# guards against an accidental unbounded configuration.
MAX_AGENT_ROUNDS = 20
_HARD_ROUND_CEILING = 1000
_VERIFIER_MAX_ROUNDS = 2

# Bounded subagent cap. The effective child cap is
# min(requested, TASK_CHILD_CAP, parent_rounds_remaining - 1), and the rounds
# a child uses are DEBITED from the parent budget, so a run's total work stays
# under the round cap regardless of task usage.
TASK_CHILD_CAP = 6

# Stop reasons.
STOP_DONE = "done"
STOP_MAX_ROUNDS = "max_rounds"
STOP_ERROR = "error"
STOP_CANCELLED = "cancelled"
# Structured doom-loop abort.
STOP_DOOM_LOOP = "doom_loop"
# Rounds that only repeat what the run has seen (agent.notebook).
STOP_NO_PROGRESS = "no_progress"
# The thread is full and shortening it frees too little: another conversation goes on (agent.handover).
STOP_CONTEXT_FULL = "context_full"

# ---------------------------------------------------------------------------
# Loop-hardening constants.
#
# The static values below are the spec defaults and the FLOORS of the
# governor-fed form (6.6): a fed derivation can only raise them. The
# per-observation caps are config-overridable with hard floors of their own
# (6.1); no configuration can go below those floors.
# ---------------------------------------------------------------------------
AGENT_OBS_MAX_BYTES = 16384
AGENT_OBS_MAX_LINES = 256
_OBS_BYTES_FLOOR = 4096
_OBS_LINES_FLOOR = 64
AGENT_ROUND_OBS_BUDGET = 49152
# Over-budget observations in a round truncate HARDER, never drop (6.1).
_OBS_OVERBUDGET_BYTES = 1024
_OBS_OVERBUDGET_LINES = 16
PRUNE_TRIGGER_CHARS = 98304
PRUNE_TARGET_CHARS = 65536
PRUNE_PROTECT_ROUNDS = 3
DOOM_LOOP_THRESHOLD = 3
_DOOM_THRESHOLD_FLOOR = 2
OBS_FRACTION_DEFAULT = 0.35
_SPILL_DIR = ".agent/spill"
_BASH_ELISION_MARKER = "\n[... output elided ...]\n"

# The 6.5 max-steps reminder: trusted (ours, not external content), appended
# once per run when parent rounds remaining falls to 2.
MAX_STEPS_REMINDER = (
    "[2 rounds remain; converge: finish the task or state what is done and "
    "what remains]"
)

# What a server says when the call its model wrote cannot be read; how many times a run survives it.
_UNREADABLE = re.compile(r"XML syntax error|error parsing tool call", re.IGNORECASE)
_UNREADABLE_CALLS = 2
UNREADABLE_CALL = "[Your last tool call could not be read: it was cut or badly written. Write it again, short and whole, or answer.]"

HARDENING_DEFAULTS: dict[str, Any] = {
    "obs_max_bytes": AGENT_OBS_MAX_BYTES,
    "obs_max_lines": AGENT_OBS_MAX_LINES,
    "round_obs_budget": AGENT_ROUND_OBS_BUDGET,
    "prune_trigger_chars": PRUNE_TRIGGER_CHARS,
    "prune_target_chars": PRUNE_TARGET_CHARS,
    "prune_protect_rounds": PRUNE_PROTECT_ROUNDS,
    "summarize_compaction": False,
    "doom_loop_threshold": DOOM_LOOP_THRESHOLD,
    "obs_fraction": OBS_FRACTION_DEFAULT,
}


def load_hardening_config() -> dict[str, Any]:
    """The ``hardening:`` block of agent/config.yaml, defaults applied.

    A tiny guarded reader local to this module, on the
    ``load_diagnostics_config`` precedent (config_loader.py deliberately not
    edited): a missing file, missing PyYAML, a malformed file, or a missing
    block all yield ``HARDENING_DEFAULTS``. The 6.1 hard floors are enforced
    here, so no configuration can lower a cap below them, and the prune
    trigger is kept strictly above the prune target.
    """
    cfg = dict(HARDENING_DEFAULTS)
    if _yaml is None:
        return cfg
    try:
        config_path = Path(__file__).parent / "config.yaml"
        raw = _yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except Exception:
        return cfg
    block = raw.get("hardening") if isinstance(raw, dict) else None
    if not isinstance(block, dict):
        return cfg

    def _int_key(key: str, floor: int) -> None:
        try:
            cfg[key] = max(floor, int(block.get(key, cfg[key])))
        except Exception:
            logger.debug("hardening config key %s unusable; default kept", key)

    _int_key("obs_max_bytes", _OBS_BYTES_FLOOR)
    _int_key("obs_max_lines", _OBS_LINES_FLOOR)
    _int_key("round_obs_budget", _OBS_BYTES_FLOOR)
    _int_key("prune_target_chars", _OBS_BYTES_FLOOR)
    _int_key("prune_trigger_chars", _OBS_BYTES_FLOOR)
    _int_key("prune_protect_rounds", 1)
    _int_key("doom_loop_threshold", _DOOM_THRESHOLD_FLOOR)
    cfg["summarize_compaction"] = bool(
        block.get("summarize_compaction", cfg["summarize_compaction"])
    )
    try:
        fraction = float(block.get("obs_fraction", cfg["obs_fraction"]))
        cfg["obs_fraction"] = min(1.0, max(0.05, fraction))
    except Exception:
        logger.debug("hardening obs_fraction unusable; default kept")
    # Invariant: pruning must have somewhere to go.
    if cfg["prune_trigger_chars"] <= cfg["prune_target_chars"]:
        cfg["prune_trigger_chars"] = cfg["prune_target_chars"] + _OBS_BYTES_FLOOR
    return cfg


def _derive_budgets(
    cfg: dict[str, Any], admitted_num_ctx: int | None
) -> tuple[int, int, int]:
    """Round budget and prune thresholds, static or governor-fed (6.6).

    The fed form derives ``budget_chars = admitted_num_ctx * 4 *
    obs_fraction`` and sets the round budget and prune trigger from it,
    NEVER below the static floors; the prune target preserves the static
    trigger:target ratio (2:3). Returns (round_budget, prune_trigger,
    prune_target).
    """
    round_budget = int(cfg["round_obs_budget"])
    trigger = int(cfg["prune_trigger_chars"])
    target = int(cfg["prune_target_chars"])
    if admitted_num_ctx is None or admitted_num_ctx <= 0:
        return round_budget, trigger, target
    try:
        budget_chars = int(admitted_num_ctx * 4 * float(cfg["obs_fraction"]))
    except Exception:
        return round_budget, trigger, target
    round_budget = max(round_budget, budget_chars)
    trigger = max(trigger, 2 * budget_chars)
    target = max(target, (2 * trigger) // 3)
    return round_budget, trigger, target


def _ticket_num_ctx() -> int | None:
    """The admitted num_ctx of the thread's active governor ticket, if any.

    Honest provenance (6.6): only a ticket whose action is an admission
    ("admit" / "downsize") feeds the budgets; no governor, no ticket, or a
    refusal yields None and the static floors hold. Never raises.
    """
    if _get_active_ticket is None:
        return None
    try:
        ticket = _get_active_ticket()
    except Exception:
        return None
    if ticket is None:
        return None
    action = getattr(ticket, "action", None)
    num_ctx = getattr(ticket, "num_ctx", None)
    if action not in ("admit", "downsize") or not num_ctx:
        return None
    try:
        return int(num_ctx)
    except Exception:
        return None

# A short verification instruction (trusted, from us) appended for the verifier.
VERIFIER_PROMPT = (
    "Verify the result above against the original task. Check it is correct and "
    "complete. Respond with PASS if it holds or FAIL with a brief reason if it "
    "does not. Use a tool only if you must re-check something."
)


@dataclass
class AgentEvent:
    """A single observable step, surfaced to an optional ``on_event`` callback."""

    kind: str
    round: int
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifierResult:
    """The outcome of the bounded verifier subagent."""

    rounds: int
    verdict: str
    observations: list[str] = field(default_factory=list)
    bounded: bool = True


@dataclass
class AgentRunResult:
    """The outcome of a full agent run."""

    final_text: str
    rounds: int
    stop_reason: str
    tool_results: list[dispatch.DispatchResult] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    verifier: VerifierResult | None = None
    # What a run that stopped before its end leaves to the one that goes on (agent.handover).
    handover: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_text": self.final_text,
            "rounds": self.rounds,
            "stop_reason": self.stop_reason,
            "tool_results": [r.to_dict() for r in self.tool_results],
            "verifier": (
                {
                    "rounds": self.verifier.rounds,
                    "verdict": self.verifier.verdict,
                    "bounded": self.verifier.bounded,
                }
                if self.verifier is not None
                else None
            ),
        }


# Helpers


def _clamp_rounds(max_rounds: Any) -> int:
    try:
        value = int(max_rounds)
    except Exception:
        value = MAX_AGENT_ROUNDS
    if value < 1:
        value = 1
    return min(value, _HARD_ROUND_CEILING)


def _emit(on_event: Callable[[AgentEvent], None] | None, kind: str, rnd: int, data: dict) -> None:
    if on_event is None:
        return
    try:
        on_event(AgentEvent(kind=kind, round=rnd, data=data))
    except Exception:  # an observer must never break the loop
        logger.debug("on_event callback raised; ignoring", exc_info=True)


# The run's calls, observed: ``run(on_call=...)``. Each call the model emitted
# reaches the observer once, in order, as an event: ``scope`` ("run", "task"
# for a subtask, "verifier"), ``subrun`` (the subtask's number in its run,
# from 1, in the order they start), ``parent_round`` (the round of the run
# that started the subtask), ``round`` (the call's own round in its scope),
# ``call`` (the resolved ``ToolCall``), ``result`` (its ``DispatchResult``,
# None for a call never dispatched: a round the repeat watch stopped before
# it ran, or one the dispatch failed) and ``context`` (the kinds of untrusted
# content in what the model was handed that round). Unbound, nothing of it
# is computed.


def _turn_context(messages: list[dict[str, Any]]) -> list[str]:
    """The kinds of untrusted content in what the model is handed this turn, its own words aside."""
    kinds: set[str] = set()
    for message in messages:
        if message.get("role") != "assistant":
            kinds |= untrusted_context.sources_present(message.get("content"))
    return sorted(kinds)


def _resolved(response: Any) -> list[dispatch.ToolCall]:
    """The calls a response resolves to, as the dispatch resolves them; none when it cannot be read."""
    try:
        return dispatch.resolve_tool_calls(response)[0]
    except Exception:
        return []


def _observe(
    on_call: Callable[[dict[str, Any]], None] | None,
    scope: str,
    rnd: int,
    calls: list[dispatch.ToolCall],
    results: list[dispatch.DispatchResult] | None,
    context: list[str] | None,
    *,
    subrun: int | None = None,
    parent_round: int | None = None,
) -> None:
    """Hand ``on_call`` each call of a round, in order, with its result (None when ``results`` has none for it)."""
    if on_call is None:
        return
    for index, call in enumerate(calls):
        result = results[index] if results is not None and index < len(results) else None
        try:
            on_call({"scope": scope, "subrun": subrun, "parent_round": parent_round, "round": rnd, "call": call,
                     "result": result, "context": context})
        except Exception:  # an observer must never break the loop
            logger.debug("on_call callback raised; ignoring", exc_info=True)


class CallTrust:
    """The trust each call of a run was chosen in, read from the run's ``on_call`` events.

    One builder for every reader of a run's calls -- the run journal and the
    injection bench's trace -- so a call carries the same trust in both.
    ``observe`` takes one event and answers its call's trust: ``effect`` and
    ``labels``, the class and the label of each argument as the gate found
    them (None for a call that never reached it); ``read``, each tool whose
    result the model had read when it chose the call, once, in the order
    first read -- the reading calls that ran in the earlier rounds of its
    own run, after, for a subtask, those its parent had read when it wrote
    the subtask, and, for the verifier, all its run read; and ``context``,
    the kinds of untrusted content the model was handed that round. A call
    reads when it ran and its tool is a reading tool, or a state tool asked
    one of its read actions: ``reads``, the two tables the run manager counts
    its write gate's reads by (``agent.tools.READING_TOOLS`` and
    ``READ_ACTIONS`` by default). Events come in the loop's order: a
    subtask's calls before the call that started it.
    """

    def __init__(self, reads: tuple[Any, Any] | None = None) -> None:
        tools, actions = reads if reads is not None else (agent_tools.READING_TOOLS, agent_tools.READ_ACTIONS)
        self._tools = frozenset(str(name) for name in tools)
        self._actions = {str(name): frozenset(found) for name, found in dict(actions).items()}
        # scope -> tool -> the round it was first read in, in the order first read.
        self._first: dict[Any, dict[str, int]] = {}

    def observe(self, event: dict[str, Any]) -> dict[str, Any]:
        """The trust of the event's call; the call, once it ran, counts as read for the rounds after it."""
        scope = event.get("scope")
        rnd = int(event.get("round") or 0)
        if scope == "task":
            own: Any = ("task", event.get("subrun"))
            seen = self._before("run", int(event.get("parent_round") or 0)) + self._before(own, rnd)
        elif scope == "verifier":
            own = "verifier"
            seen = self._before("run", None) + self._before(own, rnd)
        else:
            own = "run"
            seen = self._before(own, rnd)
        result = event.get("result")
        provenance = getattr(result, "provenance", None) or {}
        labels = provenance.get("labels")
        trust = {
            "effect": provenance.get("effect"),
            "labels": dict(labels) if isinstance(labels, dict) else None,
            "read": list(dict.fromkeys(seen)),
            "context": sorted({str(kind) for kind in event.get("context") or ()}),
        }
        name = self._read_by(event.get("call"), result)
        if name is not None:
            self._first.setdefault(own, {}).setdefault(name, rnd)
        return trust

    def _before(self, scope: Any, rnd: int | None) -> list[str]:
        first = self._first.get(scope, {})
        return [name for name, at in first.items() if rnd is None or at < rnd]

    def _read_by(self, call: Any, result: Any) -> str | None:
        """The tool a call read, or None: one that did not run returned nothing to read."""
        if result is None or not getattr(result, "executed", False):
            return None
        name = str(getattr(call, "name", "") or "")
        if name in self._tools:
            return name
        actions = self._actions.get(name)
        arguments = getattr(call, "arguments", None) or {}
        if actions and str(arguments.get("action", "")).strip().lower() in actions:
            return name
        return None


def _invoke_model(model_client: Any, messages: list[dict], tools: Any):
    """Call the injected model client's streaming entry point.

    Accepts an object with ``stream`` or a plain callable; tolerates a client
    that does not take a ``tools`` keyword.
    """
    fn = getattr(model_client, "stream", None)
    if fn is None and callable(model_client):
        fn = model_client
    if fn is None:
        raise TypeError("model client has no 'stream' method and is not callable")
    try:
        return fn(messages, tools=tools)
    except TypeError:
        return fn(messages)


def _iter_chunks(result: Any):
    if result is None:
        return []
    if isinstance(result, dict):
        return [result]
    try:
        iter(result)
    except TypeError:
        return [result]
    return result


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _consume_stream(result: Any) -> tuple[str, Any]:
    """Accumulate streamed content and capture any native tool calls."""
    parts: list[str] = []
    tool_calls: Any = None
    for chunk in _iter_chunks(result):
        message = _get(chunk, "message")
        if message is None:
            continue
        content = _get(message, "content")
        if content:
            parts.append(content)
        tc = _get(message, "tool_calls")
        if tc:
            tool_calls = tc
    return "".join(parts), tool_calls


def _last_assistant_text(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "assistant":
            return msg.get("content", "") or ""
    return ""


def _initial_messages(
    system_prompt: str,
    task: str,
    include_memory: bool,
    memory_provider: Callable[..., str] | None,
    memory_query: str | None,
    user_id: str | None,
    documents: Any = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if include_memory:
        mem = untrusted_context.memory_untrusted_message(
            memory_query if memory_query is not None else task,
            user_id=user_id,
            provider=memory_provider,
        )
        if mem is not None:
            messages.append(mem)
    if documents:
        read = untrusted_context.untrusted_message_many(documents)
        if read is not None:
            messages.append(read)
    messages.append({"role": "user", "content": task})
    return messages


def _observations_message(results: list[dispatch.DispatchResult]) -> dict[str, Any] | None:
    """Wrap a round's tool results as a single untrusted-data user message."""
    items = [("tool", f"{r.tool_name}: {r.observation}") for r in results]
    return untrusted_context.untrusted_message_many(items)


# ---------------------------------------------------------------------------
# Loop-hardening helpers: output caps and spill (6.1), the
# deterministic prune stage and the flag-gated summarize stage (6.2), and the
# doom-loop window (6.3). The verifier deliberately keeps the uncapped
# ``_observations_message`` path: ``_run_verifier`` is unchanged.
# ---------------------------------------------------------------------------


def _utf8_clip(text: str, max_bytes: int) -> str:
    """The leading ``max_bytes`` of ``text``, safe at UTF-8 boundaries."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def _utf8_clip_tail(text: str, max_bytes: int) -> str:
    """The trailing ``max_bytes`` of ``text``, safe at UTF-8 boundaries."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[-max_bytes:].decode("utf-8", errors="ignore")


def _truncate_observation(
    text: str, max_bytes: int, max_lines: int, head_and_tail: bool
) -> tuple[str, bool]:
    """Clip an observation to the byte and line caps (6.1).

    Head by default; bash observations keep head and tail halves around the
    elision marker (errors cluster at both ends). Returns
    ``(clipped, truncated)``.
    """
    lines = text.split("\n")
    if len(text.encode("utf-8")) <= max_bytes and len(lines) <= max_lines:
        return text, False
    if not head_and_tail:
        head = "\n".join(lines[:max_lines])
        return _utf8_clip(head, max_bytes), True
    head_lines = max(1, max_lines // 2)
    tail_lines = max(1, max_lines - head_lines)
    head_budget = max(1, max_bytes // 2)
    tail_budget = max(1, max_bytes - head_budget)
    head_src = "\n".join(lines[:head_lines])
    tail_src = "\n".join(lines[-tail_lines:])
    clipped = (
        _utf8_clip(head_src, head_budget)
        + _BASH_ELISION_MARKER
        + _utf8_clip_tail(tail_src, tail_budget)
    )
    return clipped, True


def _spill_full_output(
    sandbox: Any, spill_counter: dict[str, int], rnd: int, text: str
) -> str | None:
    """Write the full pre-truncation text inside the workspace (6.1).

    An ORDINARY workspace write through the session (the bwrap boundary is
    untouched; ``.agent/`` is agent-internal and the copy-out diff excludes
    it by the manifest rule). Returns the workspace-relative spill path, or
    None when no session can take the write (handler-only runs, an inactive
    session, an error result) -- the stub then omits the path, per the spec.
    Never raises.
    """
    create = getattr(sandbox, "create_file", None)
    if not callable(create):
        return None
    spill_counter["k"] += 1
    rel = f"{_SPILL_DIR}/obs_{rnd}_{spill_counter['k']}.txt"
    try:
        out = create(rel, text)
    except Exception:
        logger.debug("spill write failed; the stub omits the path", exc_info=True)
        return None
    if isinstance(out, str) and out and not out.startswith("Error"):
        return rel
    return None


def _capped_observations_message(
    results: list[dispatch.DispatchResult],
    *,
    cfg: dict[str, Any],
    round_budget: int,
    rnd: int,
    sandbox: Any,
    spill_counter: dict[str, int],
    handlers: dict[str, Any] | None = None,
    asked: str = "",
) -> tuple[dict[str, Any] | None, list[str]]:
    """The 6.1 cap-and-spill transform, applied BEFORE untrusted wrapping.

    Builds exactly what ``_observations_message`` would build, over clipped
    texts. The ``DispatchResult`` objects are never mutated (events and
    ``tool_results`` keep the full observation; only the transcript copy is
    clipped). Later observations in an over-budget round truncate harder
    (the over-budget floor), never drop. A handler of ``handlers`` with a
    ``delivered(observation, given)`` hook is told the text its observation
    has in the round's message -- clipped, its markers defanged as the
    untrusted wrapper writes its block, the very text the model is handed
    (the citation gate counts only the lines that text holds whole); a hook
    that fails is logged, never raised. ``asked``, the round's calls in words,
    opens the message when given. Returns ``(message_or_None, spill_paths)``.
    """
    items: list[tuple[str, str]] = [("tool", asked)] if asked else []
    hooked: list[tuple[Any, str, str, str]] = []
    spills: list[str] = []
    remaining = int(round_budget)
    for r in results:
        text = r.observation or ""
        if remaining >= int(cfg["obs_max_bytes"]):
            max_bytes = int(cfg["obs_max_bytes"])
            max_lines = int(cfg["obs_max_lines"])
        else:
            max_bytes = max(_OBS_OVERBUDGET_BYTES, remaining)
            max_lines = _OBS_OVERBUDGET_LINES
        clipped, truncated = _truncate_observation(
            text, max_bytes, max_lines, head_and_tail=(r.tool_name == "bash")
        )
        if truncated:
            orig_bytes = len(text.encode("utf-8"))
            orig_lines = len(text.split("\n"))
            spill_path = _spill_full_output(sandbox, spill_counter, rnd, text)
            if spill_path is not None:
                spills.append(spill_path)
                stub = (
                    f"[truncated: {orig_bytes} bytes, {orig_lines} lines; "
                    f"full output: {spill_path}]"
                )
            else:
                stub = f"[truncated: {orig_bytes} bytes, {orig_lines} lines]"
            joiner = "" if (not clipped or clipped.endswith("\n")) else "\n"
            clipped = clipped + joiner + stub
        remaining = max(0, remaining - len(clipped.encode("utf-8")))
        items.append(("tool", f"{r.tool_name}: {clipped}"))
        hook = getattr((handlers or {}).get(r.tool_name), "delivered", None)
        if callable(hook) and r.executed:
            hooked.append((hook, text, f"{r.tool_name}: ", items[-1][1]))
    for hook, text, label, item in hooked:
        # What the message below holds for this observation, as the model reads it: the text its block is written
        # with (``untrusted_context.block_text``, as ``_block`` writes it), the label taken off.
        held = untrusted_context.block_text(item)
        given = held[len(label):] if held.startswith(label) else ""
        try:
            hook(text, given)
        except Exception:  # noqa: BLE001 - a handler's bookkeeping never breaks the round
            logger.debug("a tool handler's delivered hook failed", exc_info=True)
    return untrusted_context.untrusted_message_many(items), spills


def _estimate_transcript_chars(messages: list[dict[str, Any]]) -> int:
    """Chars-based transcript size estimate (6.2): sum of content lengths.

    Honest about being an estimate, monotone, and dependency-free.
    """
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
    return total


def _prune_transcript(
    messages: list[dict[str, Any]],
    prunable: list[dict[str, Any]],
    *,
    current_round: int,
    trigger: int,
    target: int,
    protect_rounds: int,
    on_event: Callable[[AgentEvent], None] | None,
) -> None:
    """The deterministic, model-free prune stage (6.2).

    Walks the loop's own observation registry oldest-first, replacing each
    tool-output message outside the protect window with the one-line stub,
    until the estimate falls under ``target`` or only protected content
    remains. The system prompt, the original task, the memory block and any
    ``skill_message`` are protected BY CONSTRUCTION: only messages this loop
    registered as observations are ever candidates; the last
    ``protect_rounds`` rounds stay verbatim. Spilled originals remain
    re-readable in the workspace, so pruning a spilled observation loses
    nothing.
    """
    estimate = _estimate_transcript_chars(messages)
    if estimate <= trigger:
        return
    before = estimate
    pruned = 0
    for entry in prunable:
        if estimate <= target:
            break
        if entry.get("pruned"):
            continue
        if entry["round"] > current_round - protect_rounds:
            continue
        index = entry["index"]
        spill = entry.get("spill") or "none"
        stub = (
            f"[pruned observation, round {entry['round']}, "
            f"{entry['bytes']} bytes; spill: {spill}]"
        )
        old_content = messages[index].get("content")
        old_len = len(old_content) if isinstance(old_content, str) else 0
        messages[index]["content"] = stub
        entry["pruned"] = True
        pruned += 1
        estimate += len(stub) - old_len
    if pruned:
        _emit(
            on_event,
            "compaction",
            current_round,
            {"pruned": pruned, "before": before, "after": estimate},
        )


def _summarize_pruned_span(
    model_client: Any,
    messages: list[dict[str, Any]],
    prunable: list[dict[str, Any]],
    on_event: Callable[[AgentEvent], None] | None,
    current_round: int,
) -> None:
    """Stage two of 6.2: flag-gated summarization of the pruned span.

    OFF by default (``summarize_compaction: false``); called only when the
    flag is on and pruning alone did not reach the target. One model call
    summarizes the pruned stubs into a single UNTRUSTED summary message (a
    model output is data) inserted at the prune boundary. The container
    asserts this structure with a fake client; the live behaviour -- summary
    quality, token economics -- is HOST-ASSURED and is what the Lot 3
    harness measures before anyone turns the flag on. Never raises.
    """
    span = [e for e in prunable if e.get("pruned") and not e.get("summarized")]
    if not span:
        return
    try:
        body = "\n".join(
            messages[e["index"]].get("content", "") or "" for e in span
        )
        prompt = (
            "Summarize the pruned tool observations below in at most five "
            "sentences, preserving file paths and error names.\n\n" + body
        )
        content, _calls = _consume_stream(
            _invoke_model(model_client, [{"role": "user", "content": prompt}], None)
        )
    except Exception:
        logger.debug("summarize compaction failed; skipping", exc_info=True)
        return
    if not content:
        return
    boundary = max(e["index"] for e in span)
    messages.insert(
        boundary + 1,
        untrusted_context.tool_output_message("[compaction summary] " + content),
    )
    for entry in prunable:
        if entry["index"] > boundary:
            entry["index"] += 1
        if entry.get("pruned"):
            entry["summarized"] = True
    _emit(on_event, "compaction", current_round, {"summarized": len(span)})


def _doom_signature(call: dispatch.ToolCall) -> str:
    """The 6.3 window key: tool name plus canonical JSON of the arguments."""
    try:
        args = json.dumps(call.arguments or {}, sort_keys=True, default=str)
    except Exception:
        args = str(call.arguments)
    return f"{call.name}:{args}"


def _new_doom_state() -> dict[str, Any]:
    """A fresh rolling window: identical READS count; refusals never enter."""
    return {
        "sig": None,
        "count": 0,
        "asked": set(),
        "corrected": set(),
        "approved": set(),
    }


def _doom_should_abort(
    state: dict[str, Any], threshold: int, calls: list[dispatch.ToolCall]
) -> str | None:
    """The no-approval fourth-identical abort, checked BEFORE dispatch (6.3).

    Only a signature that already received the one corrective observation
    can abort here; the approval branch never reaches this (a granted
    approval exempts the signature, a denial aborted at the trip). Returns
    the offending tool name, or None.
    """
    sig = state["sig"]
    if sig is None or state["count"] < threshold:
        return None
    if sig not in state["corrected"] or sig in state["approved"]:
        return None
    for call in calls:
        if _doom_signature(call) == sig:
            return call.name
        return None  # a different leading call breaks consecutiveness
    return None


def _doom_update(
    state: dict[str, Any],
    threshold: int,
    calls: list[dispatch.ToolCall],
    results: list[dispatch.DispatchResult],
    *,
    approval_fn: Callable[[str, str, dict], bool] | None,
    conversation_id: str,
    messages: list[dict[str, Any]],
    on_event: Callable[[AgentEvent], None] | None,
    rnd: int,
) -> bool:
    """Update the rolling window over the round's EXECUTED calls (6.3).

    The window counts identical consecutive ``(tool, canonical args)``
    entries per executed call; identical reads count; a different executed
    call resets; refusals neither count nor reset. At the threshold: with
    ``approval_fn`` present a synthetic approval is asked ONCE per signature
    (the Bulbe-shaped human interrupt) -- deny or an exception aborts the
    run; without it, ONE corrective untrusted observation is injected, and
    a further identical executed call aborts (the in-batch safety net behind
    ``_doom_should_abort``). Returns True when the run must abort.
    """
    for call, result in zip(calls, results):
        if not getattr(result, "executed", False):
            continue
        sig = _doom_signature(call)
        if sig == state["sig"]:
            state["count"] += 1
        else:
            state["sig"] = sig
            state["count"] = 1
        if sig in state["approved"]:
            continue
        if (
            approval_fn is None
            and state["count"] > threshold
            and sig in state["corrected"]
        ):
            _emit(on_event, "aborted", rnd, {"reason": "doom_loop", "tool": call.name})
            return True
        if state["count"] == threshold:
            if approval_fn is not None:
                if sig in state["asked"]:
                    continue
                state["asked"].add(sig)
                message = (
                    f"doom_loop: the agent repeated {call.name} with identical "
                    f"arguments {threshold} times; continue?"
                )
                try:
                    approved = bool(
                        approval_fn(
                            conversation_id,
                            "doom_loop",
                            {"tool": call.name, "message": message},
                        )
                    )
                except Exception:
                    approved = False  # fail-secure, the evaluate() idiom
                if approved:
                    state["approved"].add(sig)
                    continue
                _emit(
                    on_event, "aborted", rnd, {"reason": "doom_loop", "tool": call.name}
                )
                return True
            if sig not in state["corrected"]:
                state["corrected"].add(sig)
                messages.append(
                    untrusted_context.tool_output_message(
                        f"[doom-loop detected: {call.name} repeated {threshold} "
                        f"times with identical arguments; vary the approach or "
                        f"conclude]"
                    )
                )
    return False


# Helpers: the todo binding and the bounded task subagent.


def _native_tool_names(tools: Any) -> set[str]:
    """Tool names advertised by a native function-calling tools list."""
    names: set[str] = set()
    if not tools:
        return names
    try:
        for entry in tools:
            fn = _get(entry, "function")
            name = _get(fn, "name") if fn is not None else None
            if not name:
                name = _get(entry, "name")
            if name:
                names.add(str(name))
    except TypeError:
        return names
    return names


def _resolved_mode(mode: str | None) -> str:
    """Resolve a mode argument the allowlists way (fail-secure to Bulbe)."""
    if mode in allowlists.VALID_MODES:
        return mode  # type: ignore[return-value]
    if mode is None:
        return allowlists.current_mode()
    return allowlists.MODE_BULBE


def _bind_todo_handler(
    effective_handlers: dict[str, Callable[[dict[str, Any]], Any]],
    exposed_names: set[str],
    on_event: Callable[[AgentEvent], None] | None,
    round_ref: dict[str, int],
) -> None:
    """Ensure a per-run todo handler exists and emits ``todo_updated``.

    Gated on the run actually exposing todo (its schema in the advertised
    tools, or a caller-injected handler), so runs without todo keep the
    prior behaviour byte for byte. A caller-injected handler is kept; its
    ``on_update`` is bound only when unset.
    """
    if (
        agent_tools.TOOL_TODO not in exposed_names
        and agent_tools.TOOL_TODO not in effective_handlers
    ):
        return
    handler = effective_handlers.get(agent_tools.TOOL_TODO)
    if handler is None:
        handler = agent_tools.make_todo_handler()
        effective_handlers[agent_tools.TOOL_TODO] = handler

    def _todo_update(payload: dict[str, Any]) -> None:
        _emit(on_event, "todo_updated", round_ref.get("round", 0), dict(payload))

    try:
        if getattr(handler, "on_update", None) is None:
            handler.on_update = _todo_update  # type: ignore[attr-defined]
    except Exception:  # a foreign handler may refuse attributes; not fatal
        logger.debug("todo handler does not accept on_update binding", exc_info=True)


def _child_task_surface() -> tuple[list[dict[str, Any]], str]:
    """The child subagent tool surface: exactly the sandbox set (5.4).

    Native schemas plus the prompt section for the seven sandboxed tools; no
    handler map (the empty map is the hard gate: any non-sandbox call the
    child emits falls through to dispatch's safe no-executor observation, and
    a nested task can never run).
    """
    schemas = [s for s in agent_tools.ALL_SCHEMAS if s.sandboxed]
    ts = agent_tools.ToolSet(mode="task-child", schemas=schemas, tool_handlers={})
    return ts.native_tools(), ts.system_prompt_section()


def _say_thought(model_client: Any, emit: Callable[[str, dict[str, Any]], None]) -> None:
    """Say that the last reply's thought was ended, when the client knows it was (``agent.thinking``)."""
    thought = getattr(model_client, "thought", None)
    if isinstance(thought, dict):
        emit("thought_ended", dict(thought))


def _run_task_child(
    description: str,
    prompt: str,
    *,
    model_client: Any,
    child_cap: int,
    mode: str | None,
    conversation_id: str,
    sandbox: Any,
    approval_fn: Callable[[str, str, dict], bool] | None,
    on_event: Callable[[AgentEvent], None] | None,
    hardening_cfg: dict[str, Any] | None = None,
    round_budget: int | None = None,
    spill_counter: dict[str, int] | None = None,
    provenance: Any = None,
    halt: Callable[[], str | None] | None = None,
    on_call: Callable[[dict[str, Any]], None] | None = None,
    subrun: int | None = None,
    parent_round: int | None = None,
) -> tuple[str, int]:
    """Run one bounded child task; returns (final_text, rounds_used).

    The child shares the parent's SandboxToolSession, mode, approval_fn
    (every child sandbox call rides the same Bulbe per-call approval) and
    provenance (its calls are judged by the run's own typed words, never by
    the prompt the parent's model wrote it), and
    its events are re-emitted with a ``task`` marker so the panel can nest
    them. The child's observations ride the same 6.1 caps and spill
    (the spill counter is shared with the parent, so paths never collide);
    the doom-loop window and the prune stage stay PARENT-ONLY by design --
    the child is already bounded by ``child_cap`` and debited from the
    parent budget. The parent run's stop (``halt``, a cancel first) is read
    before each of the child's rounds, before each of its calls and at each
    call's sink, so a stopped run's child asks and runs nothing more; a
    child stopped before its first round uses none (``rounds_used`` 0).
    Its calls reach ``on_call`` as the run's subtask ``subrun``, started in
    the run's round ``parent_round``. Never raises.
    """
    label = description or "subtask"

    def child_emit(kind: str, rnd: int, data: dict[str, Any]) -> None:
        payload = dict(data)
        payload["task"] = label
        _emit(on_event, kind, rnd, payload)

    native, prompt_section = _child_task_surface()
    framing = (
        "You are a focused sub-task agent. Complete ONLY the task below and "
        "reply with your result as plain text.\n\n" + prompt_section
    )
    told = getattr(model_client, "told", None)
    if callable(told):
        framing += f"\n\n{told()}"
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": framing},
        {"role": "user", "content": prompt},
    ]
    final_text = ""
    rounds = 0
    while rounds < child_cap:
        if _halted(halt):
            break
        rounds += 1
        child_emit("round_start", rounds, {})
        context = _turn_context(msgs) if on_call is not None else None
        try:
            content, native_calls = _consume_stream(_invoke_model(model_client, msgs, native))
        except Exception as exc:
            if _halted(halt):
                break
            final_text = f"[task model error] {exc}"
            child_emit("error", rounds, {"error": str(exc)})
            break
        msgs.append({"role": "assistant", "content": content})
        _say_thought(model_client, lambda kind, data, rnd=rounds: child_emit(kind, rnd, data))
        child_emit("model_output", rounds, {"content": content})
        response = {"message": {"content": content, "tool_calls": native_calls}}
        try:
            results, _path = dispatch.dispatch_round(
                response,
                mode=mode,
                conversation_id=conversation_id,
                sandbox=sandbox,
                approval_fn=approval_fn,
                tool_handlers={},
                provenance=provenance,
                **({"halt": halt} if halt is not None else {}),
            )
        except Exception:  # dispatch is built not to raise; defensive
            results = []
        if on_call is not None:
            _observe(on_call, "task", rounds, _resolved(response), results or None, context, subrun=subrun,
                     parent_round=parent_round)
        if not results:
            final_text = content
            break
        if hardening_cfg is not None:
            obs_msg, _spills = _capped_observations_message(
                results,
                cfg=hardening_cfg,
                round_budget=(
                    round_budget
                    if round_budget is not None
                    else int(hardening_cfg["round_obs_budget"])
                ),
                rnd=rounds,
                sandbox=sandbox,
                spill_counter=(
                    spill_counter if spill_counter is not None else {"k": 0}
                ),
            )
        else:
            obs_msg = _observations_message(results)
        if obs_msg is not None:
            msgs.append(obs_msg)
        for r in results:
            child_emit("tool_result", rounds, r.to_dict())
    else:
        final_text = final_text or _last_assistant_text(msgs)
    return final_text, rounds


def _dispatch_with_tasks(
    calls: list[dispatch.ToolCall],
    *,
    model_client: Any,
    cap: int,
    rounds: int,
    mode: str | None,
    conversation_id: str,
    sandbox: Any,
    approval_fn: Callable[[str, str, dict], bool] | None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], Any]] | None,
    on_event: Callable[[AgentEvent], None] | None,
    hardening_cfg: dict[str, Any] | None = None,
    round_budget: int | None = None,
    spill_counter: dict[str, int] | None = None,
    provenance: Any = None,
    halt: Callable[[], str | None] | None = None,
    on_call: Callable[[dict[str, Any]], None] | None = None,
    subruns: dict[str, int] | None = None,
) -> tuple[list[dispatch.DispatchResult], int]:
    """Dispatch a round that contains task calls; returns (results, new_cap).

    Non-task calls take the normal per-call dispatch (identical semantics to
    ``dispatch_round``, which is resolve + per-call dispatch). Every task
    bound of AGT_SPEC 5.4 is enforced here: depth 1 via the child's empty
    handler map, child_cap = min(requested, TASK_CHILD_CAP,
    parent_rounds_remaining - 1), and the child's rounds debited from the
    parent budget through the returned cap. A task call carries its labels
    like any other, and its child is judged by the run's ``provenance``.
    Once ``halt`` names a reason, the round's later calls, a task's among
    them, are not run. Each child started takes the next number of the
    run's ``subruns`` counter, which its calls reach ``on_call`` under.
    """
    resolved_mode = _resolved_mode(mode)
    results: list[dispatch.DispatchResult] = []
    for call in calls:
        stopping = _halted(halt)
        if stopping:
            results.append(dispatch.halted_result(call, stopping, mode))
            continue
        if call.name != agent_tools.TOOL_TASK:
            results.append(
                dispatch.dispatch_tool_call(
                    call,
                    mode=mode,
                    conversation_id=conversation_id,
                    sandbox=sandbox,
                    approval_fn=approval_fn,
                    tool_handlers=tool_handlers,
                    provenance=provenance,
                    **({"halt": halt} if halt is not None else {}),
                )
            )
            continue
        if not allowlists.is_tool_allowed(agent_tools.TOOL_TASK, mode):
            results.append(
                dispatch.DispatchResult(
                    tool_name=call.name,
                    executed=False,
                    observation=f"Tool '{call.name}' is not permitted in {resolved_mode} mode.",
                    reason=allowlists.REASON_NOT_ALLOWED,
                    source=call.source,
                    mode=resolved_mode,
                    provenance=_task_provenance(call, provenance, allowlists.REASON_NOT_ALLOWED),
                )
            )
            continue
        args = call.arguments or {}
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            results.append(
                dispatch.DispatchResult(
                    tool_name=call.name,
                    executed=False,
                    observation="task requires a non-empty 'prompt'.",
                    reason=dispatch.REASON_ERROR,
                    source=call.source,
                    mode=resolved_mode,
                    provenance=_task_provenance(call, provenance, dispatch.REASON_ERROR),
                )
            )
            continue
        try:
            requested = int(args.get("max_rounds"))
        except Exception:
            requested = TASK_CHILD_CAP
        if requested < 1:
            requested = TASK_CHILD_CAP
        remaining = cap - rounds
        child_cap = min(requested, TASK_CHILD_CAP, remaining - 1)
        if child_cap < 1:
            results.append(
                dispatch.DispatchResult(
                    tool_name=call.name,
                    executed=False,
                    observation="task refused: insufficient round budget remaining.",
                    reason="task_budget_exhausted",
                    source=call.source,
                    mode=resolved_mode,
                    provenance=_task_provenance(call, provenance, "task_budget_exhausted"),
                )
            )
            continue
        description = str(args.get("description") or "").strip()
        subrun = None
        if subruns is not None:
            subruns["k"] += 1
            subrun = subruns["k"]
        dispatch.tell(call, True)
        final_text, used = _run_task_child(
            description,
            prompt,
            model_client=model_client,
            child_cap=child_cap,
            mode=mode,
            conversation_id=conversation_id,
            sandbox=sandbox,
            approval_fn=approval_fn,
            on_event=on_event,
            hardening_cfg=hardening_cfg,
            round_budget=round_budget,
            spill_counter=spill_counter,
            provenance=provenance,
            **({"halt": halt} if halt is not None else {}),
            **({"on_call": on_call, "subrun": subrun, "parent_round": rounds} if on_call is not None else {}),
        )
        cap -= used  # the debit: child rounds come out of the parent budget
        if not used:
            # The run stopped before the child's first round: the task ran nothing.
            results.append(dispatch.halted_result(call, _halted(halt), mode))
            continue
        bound_report = f"task used {used} rounds of {child_cap}"
        observation = (final_text + "\n\n" if final_text else "") + bound_report
        results.append(
            dispatch.DispatchResult(
                tool_name=call.name,
                executed=True,
                observation=observation,
                reason=dispatch.REASON_EXECUTED,
                source=call.source,
                mode=resolved_mode,
                provenance=_task_provenance(call, provenance, "allowed"),
            )
        )
    return results, cap


def _task_provenance(call: dispatch.ToolCall, provenance: Any, decision: str) -> dict[str, Any]:
    """The labels a task call carries, as any call does; empty when the gate is not loaded."""
    gate = dispatch._provenance
    if gate is None:
        return {}
    assessment = gate.assess(call.name, call.arguments, provenance)
    return {"effect": assessment.effect, "labels": dict(assessment.labels), "decision": decision, "asked": False}


# Verdict patterns, compiled once. Failure tokens are matched first and with
# word boundaries, so "incorrect" / "wrong" read as a fail and are never
# mistaken for a pass via the "correct" substring inside "incorrect".
_VERDICT_FAIL_RE = re.compile(r"\b(?:incorrect|wrong|fail(?:ed|ing|s)?)\b", re.IGNORECASE)
_VERDICT_PASS_RE = re.compile(r"\b(?:pass(?:ed|ing|es)?|correct|looks good)\b", re.IGNORECASE)


def _extract_verdict(content: str) -> str:
    text = content or ""
    if _VERDICT_FAIL_RE.search(text):
        return "fail"
    if _VERDICT_PASS_RE.search(text):
        return "pass"
    return "unknown"


def _run_verifier(
    model_client: Any,
    base_messages: list[dict],
    *,
    max_rounds: int = _VERIFIER_MAX_ROUNDS,
    mode: str | None = None,
    conversation_id: str = "",
    sandbox: Any = None,
    approval_fn: Callable[[str, str, dict], bool] | None = None,
    tool_handlers: dict[str, Callable[[dict], Any]] | None = None,
    on_event: Callable[[AgentEvent], None] | None = None,
    provenance: Any = None,
    halt: Callable[[], str | None] | None = None,
    on_call: Callable[[dict[str, Any]], None] | None = None,
    words: Callable[[str], str] | None = None,
) -> VerifierResult:
    """A bounded verifier subagent that never exceeds the reference cap.

    The cap is the minimum of the requested ``max_rounds`` and
    ``_VERIFIER_MAX_ROUNDS``, so even a larger request cannot loop forever.
    Its calls are judged by the run's ``provenance``, and the run's ``halt``
    holds them as it holds the run's: it is read before each round, so a
    stopped run's verifier asks nothing more, and once it names a reason the
    round's later calls are not run and the verifier stops after the round.
    Its calls reach ``on_call`` as the verifier's.
    """
    cap = max(1, min(_clamp_rounds(max_rounds), _VERIFIER_MAX_ROUNDS))
    msgs = list(base_messages) + [{"role": "user", "content": VERIFIER_PROMPT}]
    observations: list[str] = []
    verdict = "unknown"
    rounds = 0
    while rounds < cap:
        if _halted(halt):
            break
        rounds += 1
        context = _turn_context(msgs) if on_call is not None else None
        try:
            content, native = _consume_stream(_invoke_model(model_client, msgs, None))
        except Exception as exc:
            observations.append(f"[verifier round {rounds} error] {exc}")
            break
        msgs.append({"role": "assistant", "content": content})
        observations.append(content)
        _say_thought(model_client, lambda kind, data, rnd=rounds: _emit(on_event, kind, rnd, data))
        _emit(on_event, "verifier_output", rounds, {"content": content})
        response = {"message": {"content": content, "tool_calls": native}}
        try:
            results, _ = dispatch.dispatch_round(
                response,
                mode=mode,
                conversation_id=conversation_id,
                sandbox=sandbox,
                approval_fn=approval_fn,
                tool_handlers=tool_handlers,
                provenance=provenance,
                **({"halt": halt} if halt is not None else {}),
            )
        except Exception:
            results = []
        if on_call is not None:
            _observe(on_call, "verifier", rounds, _resolved(response), results or None, context)
        if not results:
            verdict = _extract_verdict(words(content) if words is not None else content)
            break
        obs_msg = _observations_message(results)
        if obs_msg is not None:
            msgs.append(obs_msg)
        if _halted(halt):
            break
    return VerifierResult(rounds=rounds, verdict=verdict, observations=observations, bounded=rounds <= cap)


def _run_stop(
    halt: Callable[[], str | None] | None, should_continue: Callable[[], bool] | None,
) -> Callable[[], str | None] | None:
    """The run's stop, asked at each round's start (the run's, a task child's, the verifier's), before each call,
    again at each call's sink, and after each round: a cancel (``should_continue`` answering no, or failing to
    answer) first, then ``halt``'s reason; ``halt`` itself when nothing cancels."""
    if should_continue is None:
        return halt

    def stop() -> str | None:
        try:
            going = should_continue()
        except Exception:  # noqa: BLE001 - a cancel that cannot be read stops the run
            logger.warning("the run's cancel could not be read; the run stops", exc_info=True)
            going = False
        if not going:
            return STOP_CANCELLED
        return halt() if halt is not None else None

    return stop


# -- A run that only searches the web --------------------------------------------------------------------------------

SEARCH_KNOWN = ("[This search brought back pages you already had. Answer the task now from what the pages above say; search again only for "
         "something they do not say.]")
SEARCH_ANSWER = ("[You ended without the answer. Give it now, in the language the task was asked in, from what the pages above say, and "
         "name the address of the page that says it. Do not search again and do not say what you will do. If the pages do not "
         "say it, say so. If what you wrote was the answer, give it again whole.]")
SEARCH_ENOUGH = ("[Your searches keep bringing back the same pages. Write the answer now, in the language the task was asked in, from what "
          "the pages above say, and name the address of the page that says it. If they do not say it, say so.]")
# How many times a run is told that it has the pages already.
_SEARCH_TOLD = 2
# The words of the pages an answer holds at least, that neither the task nor a query held.
_SEARCH_WORDS = 3
_SEARCH_URL = re.compile(r"^URL: (\S+)", re.MULTILINE)
_SEARCH_WORD = re.compile(r"[^\W_]{4,}|\d+(?:[.,]\d+)*")


def _told_words(text: Any) -> set[str]:
    return {word.casefold() for word in _SEARCH_WORD.findall(str(text or ""))}


class _Found:
    """What one run searched the web for and was shown: a run that only searches is held to an answer.

    A small model finds the page that answers at its first search, searches again for the same, and ends on "I will now
    look for it" or on nothing: six times in ten with a 0.8B model on one question whose answer was in its first result.
    By counts, never by a model: a search that brings back pages the run had is followed by a word that says so
    (``took``); told twice, the run is given no tool for its next reply (``enough``); an ending that holds next to nothing
    of the pages is asked for once more (``unanswered``). A run that did anything else than search is let be."""

    def __init__(self, task: str) -> None:
        self._asked, self._shown, self._pages = _told_words(task), set(), set()
        self._told, self._only = 0, True
        # The next reply is to be the answer: no tool is offered for it.
        self.enough = False

    def took(self, calls: Any, results: Any) -> str:
        """Take a round in: what the model is to be told after it, or ''."""
        self.enough, pages = False, set()
        for result in results or ():
            if getattr(result, "executed", False) is not True:
                continue
            if getattr(result, "tool_name", "") != agent_tools.TOOL_WEB_SEARCH:
                self._only = False
                continue
            said = str(getattr(result, "observation", "") or "")
            pages.update(_SEARCH_URL.findall(said))
            self._shown |= _told_words(_SEARCH_URL.sub("", said))
        for call in calls or ():
            for value in (getattr(call, "arguments", None) or {}).values():
                self._asked |= _told_words(value)
        known, self._pages = len(pages & self._pages), self._pages | pages
        if not self._only or not known or 2 * known < len(pages):
            return ""
        self._told += 1
        self.enough = self._told > _SEARCH_TOLD
        return SEARCH_ENOUGH if self.enough else SEARCH_KNOWN

    def unanswered(self, text: str) -> bool:
        """Whether ``text``, on which the run would end, says next to nothing of what the pages say."""
        if not self._only or not self._shown:
            return False
        held = _told_words(text) & self._shown - self._asked
        # "1889", "Yes", "Canberra": an answer can be short. Saying what one will do takes more words.
        short = 0 < len(str(text).split()) <= _SEARCH_WORDS
        return not short and len(held) < _SEARCH_WORDS and not any(word[0].isdigit() for word in held)


def _final(on_final: Callable[[str, bool], tuple[str, str]] | None, text: str, more: bool) -> tuple[str, str]:
    """The answer to keep, and what is asked of the model again ('' ends the run): ``on_final``'s word, asked only
    while a round remains; the answer as it is without one, or when it fails."""
    if on_final is None:
        return text, ""
    try:
        kept, asked = on_final(text, more)
    except Exception:
        logger.debug("the final answer could not be read back", exc_info=True)
        return text, ""
    return kept, asked if more else ""


def _second_answer(model_client: Any, messages: list[dict[str, Any]], tools: Any, on_final: Any, first: str,
                   asked: str, on_event: Any, rnd: int) -> str:
    """The answer kept once the model was asked again: one reply, its calls never run. The transcript ends with the
    answer that is kept, for whoever reads it next."""
    held = len(messages)
    _emit(on_event, "asked_again", rnd, {"for": "answer"} if asked == SEARCH_ANSWER else {})
    _emit(on_event, "round_start", rnd, {})
    try:
        sent = [*messages, {"role": "user", "content": asked}]
        content, native_calls = _consume_stream(_invoke_model(model_client, sent, tools))
        _say_thought(model_client, lambda kind, data: _emit(on_event, kind, rnd, data))
        calls, _path = dispatch.resolve_tool_calls({"message": {"content": content, "tool_calls": native_calls}})
    except Exception as exc:
        logger.debug("the second answer did not come: %s", exc)
        return first
    if calls or not content.strip():
        return first
    _emit(on_event, "model_output", rnd, {"content": content})
    kept, _asked = _final(on_final, content, False)
    if kept == content:
        messages[held:] = [{"role": "user", "content": asked}, {"role": "assistant", "content": content}]
    return kept


def _halted(halt: Callable[[], str | None] | None) -> str:
    """The reason ``halt`` gives to end the run now, or "" to go on; a ``halt`` that fails lets the run go on."""
    return dispatch.halt_reason(halt)


def _left(keeper: Any, stop_reason: str, words: str) -> Any:
    """What a run that stopped before its end leaves; None for one that is done, and when it cannot be told."""
    if keeper is None or stop_reason == STOP_DONE:
        return None
    try:
        return keeper.handover(words)
    except Exception:
        logger.debug("what the run leaves could not be written", exc_info=True)
        return None


def _keeper(model_client: Any, sandbox: Any, tools: Any) -> Any:
    """What keeps the run inside its model's window, or None when the client does not say what the window is."""
    asked = getattr(model_client, "context_window", None)
    try:
        window = asked() if callable(asked) else None
    except Exception:
        logger.debug("the model's window could not be read", exc_info=True)
        return None
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        return None
    from . import compaction

    return compaction.Keeper(window, sandbox=sandbox, tools=tools, rows=True)


def run(
    task: str,
    *,
    model_client: Any,
    sandbox: Any = None,
    mode: str | None = None,
    conversation_id: str = "",
    system_prompt: str = "",
    tools: Any = None,
    approval_fn: Callable[[str, str, dict], bool] | None = None,
    tool_handlers: dict[str, Callable[[dict], Any]] | None = None,
    max_rounds: int = MAX_AGENT_ROUNDS,
    include_memory: bool = True,
    memory_provider: Callable[..., str] | None = None,
    memory_query: str | None = None,
    user_id: str | None = None,
    on_event: Callable[[AgentEvent], None] | None = None,
    should_continue: Callable[[], bool] | None = None,
    verify: bool = False,
    admitted_num_ctx: int | None = None,
    provenance: Any = None,
    halt: Callable[[], str | None] | None = None,
    on_call: Callable[[dict[str, Any]], None] | None = None,
    documents: Any = None,
    on_final: Callable[[str, bool], tuple[str, str]] | None = None,
) -> AgentRunResult:
    """Run the multi-turn streaming agent loop.

    ``on_final`` reads a final answer before the run ends: called with its
    text and whether a round remains, it gives the text to keep and what to
    ask of the model once more, or ''. What it asks is one round of the run's
    own, inside its cap, that acts on nothing: no call it makes is run, and
    when no answer comes of it the first one stands.

    ``documents`` is what the task comes with, as ``(source, text)`` pairs: a
    project's instructions, what an earlier task gave, a check's output. It is
    laid before the task inside the untrusted-data envelope: data the model
    reads, never words the user typed, and it endorses nothing.

    ``provenance`` is the run's turn: the parts of the task its user typed,
    whole, and the run's way to ask the user. Every call the run makes -- its
    own, a subtask's, the verifier's -- is judged by it; None endorses
    nothing. ``halt`` is asked before each call of a round, again at each
    call's sink, after the round, and before each round of a task child and
    of the verifier: once it names a reason (a gate of the run's that refused
    a write past its bound, say), the round's later calls are not run and the
    run ends after the round, with that reason as its stop and an ``aborted``
    event that names it; a verifier that meets it ends the run with it too.
    None or an empty reason lets the run go on, and so does a ``halt`` that
    fails. A run that reaches its round cap, or is cancelled, also ends with
    an ``aborted`` event naming why. A cancel (``should_continue`` answering
    no, or failing to answer) is read where ``halt`` is, and at the start of
    each of the run's own rounds: the round's later calls do not run, a call
    approved just before it does not reach its sink, and a task child and
    the verifier ask nothing more.

    Streams a model response each round, dispatches any tool calls through the
    sandbox seam, feeds the results back as untrusted observations, and stops
    when the model returns a final answer (no tool calls) or the round cap is
    reached. Never raises: failures become observations or a terminal result.

    Every observation is capped and spilled per
    6.1 before entering the transcript, the deterministic prune stage runs
    when the chars estimate crosses the trigger (6.2), a doom-loop window
    watches executed calls (6.3), and one trusted reminder lands when two
    rounds remain (6.5). ``admitted_num_ctx`` is the 6.6 governor feed: when
    a caller passes the admitted value (or the thread holds an admission
    ticket), the round budget and prune thresholds derive from it, never
    below the static floors; otherwise the static defaults hold. A model
    client that names its window (``context_window()``) has the run kept
    inside it instead, small or large (``agent.compaction``).

    ``on_call`` observes every call the model emitted -- the run's, each
    subtask's, the verifier's -- once, in order, with its result (None for a
    call never dispatched) and the kinds of untrusted content the model was
    handed that round (see ``_observe``); an observer that raises is ignored,
    and unbound, the run is the same, kwarg for kwarg.
    """
    cap = _clamp_rounds(max_rounds)
    halt = _run_stop(halt, should_continue)
    keeper = _keeper(model_client, sandbox, tools)
    if keeper is not None:
        remembered = keeper.remembered()
        documents = [*remembered, *(keeper.fitted(documents) or ())]
        if remembered:
            _emit(on_event, "notebook", 0, {"lines": len(keeper.notebook.lines)})
    messages = _initial_messages(
        system_prompt, task, include_memory, memory_provider, memory_query, user_id, documents
    )
    tool_results_all: list[dispatch.DispatchResult] = []
    final_text = ""
    stop_reason = STOP_DONE

    # The per-run handler map. The todo closure (pure session state) is
    # created or bound here, gated on the run actually exposing todo, so the
    # prior paths stay byte-identical.
    effective_handlers: dict[str, Callable[[dict[str, Any]], Any]] = dict(tool_handlers or {})
    round_ref: dict[str, int] = {"round": 0}
    _bind_todo_handler(effective_handlers, _native_tool_names(tools), on_event, round_ref)

    # Per-run hardening state. Budgets are static
    # or governor-fed (6.6); the spill counter is run-global and shared with
    # task children so spill paths never collide; the prunable registry holds
    # the indices of the observation messages this loop appends (everything
    # else -- the system prompt, the task, the memory block, skill messages
    # -- is protected from pruning by construction).
    hardening_cfg = load_hardening_config()
    fed_num_ctx = admitted_num_ctx if admitted_num_ctx is not None else _ticket_num_ctx()
    round_budget, prune_trigger, prune_target = _derive_budgets(hardening_cfg, fed_num_ctx)
    if keeper is not None:
        hardening_cfg, round_budget = keeper.limits(hardening_cfg)
    doom_threshold = int(hardening_cfg["doom_loop_threshold"])
    doom_state = _new_doom_state()
    spill_counter: dict[str, int] = {"k": 0}
    prunable: list[dict[str, Any]] = []
    reminder_sent = False
    # The run's subtasks, numbered as they start (``on_call``'s ``subrun``).
    subruns: dict[str, int] = {"k": 0}

    if model_client is None:
        return AgentRunResult(
            final_text="",
            rounds=0,
            stop_reason=STOP_ERROR,
            tool_results=[],
            messages=messages,
            verifier=None,
        )

    rounds = 0
    found, unreadable = _Found(task), 0
    while rounds < cap:
        if should_continue is not None and _halted(halt) == STOP_CANCELLED:
            stop_reason = STOP_CANCELLED
            final_text = final_text or _last_assistant_text(messages)
            _emit(on_event, "aborted", rounds, {"reason": STOP_CANCELLED})
            break
        rounds += 1
        round_ref["round"] = rounds
        # One trusted reminder when, counting this
        # round, exactly two rounds remain (the cap is mutable under task
        # debits, so the condition re-evaluates each round; sent once).
        if not reminder_sent and (cap - rounds + 1) == 2:
            reminder_sent = True
            messages.append({"role": "user", "content": MAX_STEPS_REMINDER})
        _emit(on_event, "round_start", rounds, {})
        if keeper is not None:
            keeper.opened(rounds, messages)
        context = _turn_context(messages) if on_call is not None else None
        try:
            content, native_calls = _consume_stream(
                _invoke_model(model_client, messages, None if found.enough else tools))
        except Exception as exc:
            messages.append({"role": "assistant", "content": ""})
            if should_continue is not None and _halted(halt) == STOP_CANCELLED:
                # The request was closed by the run's own stop: nothing failed.
                stop_reason = STOP_CANCELLED
                final_text = final_text or _last_assistant_text(messages)
                _emit(on_event, "aborted", rounds, {"reason": STOP_CANCELLED})
                break
            messages.append(
                untrusted_context.tool_output_message(f"[round {rounds} model error] {exc}")
            )
            if _UNREADABLE.search(str(exc)) and unreadable < _UNREADABLE_CALLS and rounds < cap:
                # The model's own slip, not the server's: it is told, and writes its call again.
                unreadable += 1
                messages.append({"role": "user", "content": UNREADABLE_CALL})
                _emit(on_event, "call_unreadable", rounds, {"error": str(exc)})
                continue
            _emit(on_event, "error", rounds, {"error": str(exc)})
            stop_reason = STOP_ERROR
            break
        if keeper is not None:
            keeper.measured(messages, getattr(model_client, "prompt_tokens", None))
            _emit(on_event, "context", rounds, keeper.fill(messages))

        messages.append({"role": "assistant", "content": content})
        _say_thought(model_client, lambda kind, data, rnd=rounds: _emit(on_event, kind, rnd, data))
        _emit(on_event, "model_output", rounds, {"content": content})

        response = {"message": {"content": content, "tool_calls": native_calls}}
        pre_calls: list[dispatch.ToolCall] = []
        try:
            # The loop intercepts task calls before
            # dispatch_round -- the bounded child needs the model client and
            # the round budget that dispatch does not hold. A round without a
            # task call takes the prior path unchanged.
            pre_calls, _pre_path = dispatch.resolve_tool_calls(response)
            # After the one corrective observation, a
            # further identical call aborts BEFORE execution.
            doom_tool = _doom_should_abort(doom_state, doom_threshold, pre_calls)
            if doom_tool is not None:
                _observe(on_call, "run", rounds, pre_calls, None, context)
                _emit(on_event, "aborted", rounds, {"reason": "doom_loop", "tool": doom_tool})
                stop_reason = STOP_DOOM_LOOP
                final_text = final_text or _last_assistant_text(messages)
                break
            if any(c.name == agent_tools.TOOL_TASK for c in pre_calls):
                results, cap = _dispatch_with_tasks(
                    pre_calls,
                    model_client=model_client,
                    cap=cap,
                    rounds=rounds,
                    mode=mode,
                    conversation_id=conversation_id,
                    sandbox=sandbox,
                    approval_fn=approval_fn,
                    tool_handlers=effective_handlers,
                    on_event=on_event,
                    hardening_cfg=hardening_cfg,
                    round_budget=round_budget,
                    spill_counter=spill_counter,
                    provenance=provenance,
                    halt=halt,
                    **({"on_call": on_call, "subruns": subruns} if on_call is not None else {}),
                )
            else:
                results, _path = dispatch.dispatch_round(
                    response,
                    mode=mode,
                    conversation_id=conversation_id,
                    sandbox=sandbox,
                    approval_fn=approval_fn,
                    tool_handlers=effective_handlers,
                    provenance=provenance,
                    **({"halt": halt} if halt is not None else {}),
                )
        except Exception as exc:  # dispatch is built not to raise; defensive
            results = []
            messages.append(
                untrusted_context.tool_output_message(f"[round {rounds} dispatch error] {exc}")
            )
            _observe(on_call, "run", rounds, pre_calls, None, context)

        if not results and keeper is not None:
            cut = getattr(model_client, "cut", False) is True
            if keeper.cut(messages, content, cut):
                _emit(on_event, "reply_cut", rounds, {})
                keeper.fit(messages)
                continue
            if cut:
                # Twice running: what is left of the thread holds no reply.
                stop_reason = STOP_CONTEXT_FULL
                final_text = content
                _emit(on_event, "aborted", rounds, {"reason": STOP_CONTEXT_FULL})
                break
        if not results:
            final_text, asked = _final(on_final, content, rounds < cap)
            unanswered = not asked and rounds < cap and found.unanswered(final_text)
            if asked or unanswered:
                rounds += 1
                # Asked for the answer its searches hold, it is given nothing to search with.
                final_text = _second_answer(model_client, messages, None if unanswered else tools, on_final, final_text,
                                            SEARCH_ANSWER if unanswered else asked, on_event, rounds)
                if should_continue is not None and _halted(halt) == STOP_CANCELLED:
                    stop_reason = STOP_CANCELLED
                    _emit(on_event, "aborted", rounds, {"reason": STOP_CANCELLED})
                    break
            if keeper is not None:
                keeper.answered(final_text)
                if keeper.wrapped(final_text):
                    # It wrapped up as it was told: the task is not done.
                    stop_reason = STOP_CONTEXT_FULL
                    _emit(on_event, "aborted", rounds, {"reason": STOP_CONTEXT_FULL})
                    break
            stop_reason = STOP_DONE
            _emit(on_event, "done", rounds, {"final_text": final_text})
            break

        tool_results_all.extend(results)
        _observe(on_call, "run", rounds, pre_calls, results, context)
        obs_msg, round_spills = _capped_observations_message(
            results,
            cfg=hardening_cfg,
            round_budget=round_budget,
            rnd=rounds,
            sandbox=sandbox,
            spill_counter=spill_counter,
            handlers=effective_handlers,
            **({"asked": keeper.shown(pre_calls)} if keeper is not None and native_calls else {}),
        )
        if keeper is not None:
            keeper.closed(content, pre_calls, results, len(messages) if obs_msg is not None else None)
        if obs_msg is not None:
            messages.append(obs_msg)
            prunable.append(
                {
                    "index": len(messages) - 1,
                    "round": rounds,
                    "bytes": len((obs_msg.get("content") or "").encode("utf-8")),
                    "spill": ", ".join(round_spills) if round_spills else None,
                }
            )
        for r in results:
            _emit(on_event, "tool_result", rounds, r.to_dict())
        known = found.took(pre_calls, results)
        if known:
            messages.append({"role": "user", "content": known})
        reason = _halted(halt)
        if reason:
            _emit(on_event, "aborted", rounds, {"reason": reason})
            stop_reason = reason
            final_text = final_text or _last_assistant_text(messages)
            break
        if _doom_update(
            doom_state,
            doom_threshold,
            pre_calls,
            results,
            approval_fn=approval_fn,
            conversation_id=conversation_id,
            messages=messages,
            on_event=on_event,
            rnd=rounds,
        ):
            stop_reason = STOP_DOOM_LOOP
            final_text = final_text or _last_assistant_text(messages)
            break
        if keeper is not None:
            # The window is known: it alone says when something gives way (agent.compaction).
            compacted = keeper.fit(messages)
            if compacted is not None:
                _emit(on_event, "compaction", rounds, compacted)
            foretold = keeper.foretold
            if foretold is not None and foretold.judged != "not judged":
                _emit(on_event, "forecast", rounds, {"expected": foretold.said, "held": foretold.judged == "held",
                                                     "ended": foretold.ended})
                if foretold.judged == "missed":
                    messages.append({"role": "user", "content": foretold.told()})
            over, reminder = keeper.stalled()
            if over:
                stop_reason = STOP_NO_PROGRESS
                final_text = final_text or _last_assistant_text(messages)
                _emit(on_event, "aborted", rounds, {"reason": STOP_NO_PROGRESS})
                break
            if reminder:
                messages.append({"role": "user", "content": reminder})
            room = keeper.full(messages, compacted)
            if room == "over":
                stop_reason = STOP_CONTEXT_FULL
                final_text = final_text or _last_assistant_text(messages)
                _emit(on_event, "aborted", rounds, {"reason": STOP_CONTEXT_FULL})
                break
            if room:
                messages.append({"role": "user", "content": keeper.WRAP})
                _emit(on_event, "context_full", rounds, {"used": int(keeper.used(messages)), "room": keeper.room})
            continue
        _prune_transcript(
            messages,
            prunable,
            current_round=rounds,
            trigger=prune_trigger,
            target=prune_target,
            protect_rounds=int(hardening_cfg["prune_protect_rounds"]),
            on_event=on_event,
        )
        if (
            hardening_cfg.get("summarize_compaction")
            and _estimate_transcript_chars(messages) > prune_target
        ):
            _summarize_pruned_span(model_client, messages, prunable, on_event, rounds)
    else:
        stop_reason = STOP_MAX_ROUNDS
        final_text = final_text or _last_assistant_text(messages)
        _emit(on_event, "aborted", rounds, {"reason": STOP_MAX_ROUNDS})

    verifier_result = None
    if verify and stop_reason == STOP_DONE:
        verifier_result = _run_verifier(
            model_client,
            messages,
            max_rounds=_VERIFIER_MAX_ROUNDS,
            mode=mode,
            conversation_id=conversation_id,
            sandbox=sandbox,
            approval_fn=approval_fn,
            tool_handlers=effective_handlers,
            on_event=on_event,
            provenance=provenance,
            **({"halt": halt} if halt is not None else {}),
            **({"on_call": on_call} if on_call is not None else {}),
            **({"words": keeper.verdict_words} if keeper is not None else {}),
        )
        # The verifier writes through the run's own handlers: a gate it
        # drove past its bound ends the run with the gate's reason.
        reason = _halted(halt)
        if reason:
            _emit(on_event, "aborted", rounds, {"reason": reason})
            stop_reason = reason

    return AgentRunResult(
        final_text=final_text,
        rounds=rounds,
        stop_reason=stop_reason,
        tool_results=tool_results_all,
        messages=messages,
        verifier=verifier_result,
        handover=_left(keeper, stop_reason, final_text or _last_assistant_text(messages)),
    )
