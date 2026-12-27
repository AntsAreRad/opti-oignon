#!/usr/bin/env python3
"""Per-mode tool gating for the agent loop.

Tool availability is gated per security context by Daily and Bulbe through
``frozenset`` allowlists. Two rules:

- The dispatch consults the allowlist for the active mode (from
  ``security_mode``) before any tool runs. A tool that is not in the active
  mode's allowlist is refused.
- In Bulbe every allowed tool call additionally passes through the existing
  ``tool_call_approval`` human gate, fail-secure: anything other than an
  explicit human approval (timeout, denial, no gate available, or any error)
  denies the call. Daily requires no per-call approval: sandbox files are
  reviewed at the copy-out gate, skills at their own human gate, and a
  memory or notes write the user's typed words do not endorse waits for the
  user's review (``opti_oignon.pending_writes``).

Bulbe is structurally tighter than Daily: it is derived from the Daily set by
removing the network tool and the persistent-state mutation tools, so the
subset relation cannot drift. What remains is the sandboxed filesystem /
shell / code tool set, plus the pure session-state tool ``todo`` and
the bounded subagent tool ``task``. In Bulbe the agent may inspect and edit
inside the disposable sandbox under per-call human approval, but may not reach
the network or mutate persistent memory or skills autonomously.

Importlib-isolatable: ``security_mode`` and ``tool_call_approval`` are imported
lazily and guarded, so this module loads with no backend dependency and the
gating primitives are exercised with an injected mode and an injected approval
function in the runtime tests. There is no module-level singleton to reset:
the approvals a call was given are held per thread, only while the dispatch
holds that call.
"""

from __future__ import annotations

import inspect
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Module conventions (Theme 3).
checkpoint_before_apply = True
FEATURE_AVAILABLE = True

# Canonical security-mode values, mirrored locally so this module is
# self-sufficient when ``security_mode`` cannot be imported (the values are a
# stable contract). ``security_mode`` itself fails secure to Bulbe, and so do
# we: an unknown or unresolved mode is treated as Bulbe.
MODE_DAILY = "daily"
MODE_BULBE = "bulbe"
VALID_MODES = (MODE_DAILY, MODE_BULBE)

# The sandboxed filesystem / shell / code tools, the ones that MUST dispatch
# through the disposable bwrap sandbox (consumed by dispatch.py).
# Grep, glob and ls join as read-only workspace
# tools on the view precedent (trusted host-side reads, path-confined,
# active session required); they ride the same dispatch seam and the same
# per-call Bulbe approvals as the original four.
SANDBOX_TOOL_NAMES = frozenset(
    {"bash", "view", "create_file", "str_replace", "grep", "glob", "ls"}
)

# Tools that reach the network (data-exfiltration surface).
NETWORK_TOOLS = frozenset({"web_search"})

# Tools that mutate persistent state the agent must not change autonomously in
# maximum-security mode (memory, skill, and note poisoning surfaces). manage_notes
# (N.4) joins here, so it is auto in Daily and forbidden in Bulbe by the structural
# BULBE_ALLOWLIST derivation below -- no new gating path is introduced.
STATE_MUTATION_TOOLS = frozenset(
    {"manage_memory", "manage_skills", "manage_notes"}
)

# Pure per-run session-state tools. They mutate nothing
# outside the run, touch no filesystem and no network, so they are present in
# BOTH modes and exempt from the per-call Bulbe approval ceremony (the 5.6
# mode-posture table: the ceremony gates actions with consequences).
SESSION_STATE_TOOLS = frozenset({"todo"})

# Reads on this machine of what the owner indexed: the Mycelium's search of the
# run's workspace corpus, its public and private sources. Present in both modes;
# in Bulbe each call rides the per-call approval like the sandboxed tools.
READ_TOOLS = frozenset({"mycelium_search", "mycelium_map"})

# Programs of the person's own machine, while they share them: the shared
# terminal and an open Blender. Daily only, and offered only while the window
# is open. The person answers each request at that window, which decides
# (``agent.links``); a second question here would teach them to say yes.
LINK_TOOLS = frozenset({"use_terminal", "use_blender"})

# The bounded subagent tool: loop-managed, present in
# both modes. The call itself launches nothing ungated -- the child registry
# is the real gate and every child sandbox call inherits the Bulbe per-call
# approval -- so the launch is exempt from the per-call approval like the
# session-state tools.
SUBAGENT_TOOLS = frozenset({"task"})

# Daily: frictionless. The sandboxed tools plus the network and state tools;
# the sandbox and the copy-out review carry the safety of files, the skills
# gate and the pending-write review that of persistent state. The
# session-state and subagent tools join the base set and survive the Bulbe
# derivation by construction.
DAILY_ALLOWLIST = frozenset(
    SANDBOX_TOOL_NAMES
    | NETWORK_TOOLS
    | STATE_MUTATION_TOOLS
    | SESSION_STATE_TOOLS
    | SUBAGENT_TOOLS
    | READ_TOOLS
    | LINK_TOOLS
)

# Bulbe: derived from Daily by removing the network and state-mutation tools,
# so the subset relation is structural. What remains is the sandboxed tool
# set, each call additionally human-approved, plus the session-state and
# subagent tools, whose launches carry no approval of their own (todo
# mutates nothing outside the run; a task launch is bounded by the child
# registry, with every child sandbox call human-approved).
BULBE_ALLOWLIST = frozenset(DAILY_ALLOWLIST - NETWORK_TOOLS - STATE_MUTATION_TOOLS - LINK_TOOLS)

# Default wait for the Bulbe human gate, mirroring the approval manager's own
# fail-secure auto-deny timeout.
APPROVAL_TIMEOUT = 30.0
# How often a wait for a person's answer looks at its run's stop.
_STOP_POLL_S = 0.1

# Reasons surfaced by ``evaluate`` (kept as plain strings for observations).
REASON_ALLOWED = "allowed"
REASON_NOT_ALLOWED = "not_in_allowlist"
REASON_DENIED = "denied_by_human"
REASON_NO_CHANNEL = "no_approval_channel"


@dataclass
class GateDecision:
    """The outcome of gating one tool call for the active mode; ``detail`` says why when a refusal has more to say."""

    allowed: bool
    reason: str
    mode: str
    detail: str = ""


class NoApprovalChannel:
    """The approval function of a run no person can answer: each call it is asked about is refused at once.

    ``reason`` says why there is no one to ask; ``evaluate`` reports it with
    the refusal instead of waiting on an approval queue nobody watches.
    """

    def __init__(self, reason: str) -> None:
        self.reason = str(reason)

    def __call__(self, conversation_id: str, tool_name: str, arguments: dict[str, Any], **_ignored: Any) -> bool:
        logger.info("%s refused with no one to ask: %s", tool_name, self.reason)
        return False


# Mode resolution


def _import_security_mode():
    """Lazily import ``security_mode``; return the module or None.

    Guarded so this module stays importlib-isolatable. Python caches the
    submodule import, so repeated calls are cheap.
    """
    try:
        from opti_oignon import security_mode as sm

        return sm
    except Exception:  # pragma: no cover - defensive guard
        return None


def _resolve_mode(sm: Any) -> str:
    """Pure mode resolution from a (possibly None) security_mode module.

    Fail-secure: a missing module, a failing call, or an unrecognised value
    all resolve to Bulbe.
    """
    if sm is None:
        return MODE_BULBE
    try:
        mode = sm.get_current_mode()
    except Exception:
        return MODE_BULBE
    return mode if mode in VALID_MODES else MODE_BULBE


def current_mode() -> str:
    """The active security mode, fail-secure to Bulbe when unresolved."""
    return _resolve_mode(_import_security_mode())


def _resolve_arg_mode(mode: str | None) -> str:
    """Resolve a mode argument to a valid mode.

    ``None`` means no explicit mode was given, so resolve from the live system
    (``current_mode``, itself fail-secure to Bulbe). An explicit but invalid
    value is a caller error or corruption and is treated as Bulbe, fail-secure.
    """
    if mode is None:
        return current_mode()
    return mode if mode in VALID_MODES else MODE_BULBE


def floor_mode(requested: str | None) -> str:
    """The mode a run gets: the machine's when none is asked, and never a looser one.

    Bulbe on the machine is Bulbe for every run; on a Daily machine a run may
    ask for Bulbe. An unknown request, or a machine mode that cannot be read,
    is Bulbe. Leaving Bulbe takes the degradation ceremony of
    ``security_mode``, never an argument.
    """
    current = current_mode()
    if requested is None or current == MODE_BULBE:
        return current
    return requested if requested in VALID_MODES else MODE_BULBE


# Allowlist gate


def allowlist_for(mode: str | None) -> frozenset[str]:
    """The tool allowlist for a mode. Unknown modes get the tighter Bulbe set."""
    if mode == MODE_DAILY:
        return DAILY_ALLOWLIST
    return BULBE_ALLOWLIST


def is_tool_allowed(tool_name: str, mode: str | None = None) -> bool:
    """Whether ``tool_name`` is in the active mode's allowlist.

    ``mode`` is resolved from ``security_mode`` when not given; an invalid
    explicit mode is treated as Bulbe.
    """
    return tool_name in allowlist_for(_resolve_arg_mode(mode))


def requires_approval(mode: str | None = None) -> bool:
    """Whether per-call human approval is required (Bulbe only)."""
    return _resolve_arg_mode(mode) == MODE_BULBE


def is_sandbox_tool(tool_name: str) -> bool:
    """Whether the tool must dispatch through the sandbox (FS / shell / code)."""
    return tool_name in SANDBOX_TOOL_NAMES


# Human approval seam (Bulbe), fail-secure


def _approval_manager():
    """Lazily fetch the ``tool_call_approval`` singleton, or None."""
    try:
        from opti_oignon.tool_call_approval import tool_call_approval as mgr

        return mgr
    except Exception:  # pragma: no cover - defensive guard
        return None


def _takes_labels(fn: Any) -> bool:
    """Whether a queue's ``submit`` takes the labels and the class by keyword (an older queue does not)."""
    try:
        parameters = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
        return True
    return {"labels", "effect"} <= {p.name for p in parameters}


def _is_approved(status: Any) -> bool:
    """True only for an explicit approved status (enum or string); else False."""
    if status is None:
        return False
    value = getattr(status, "value", status)
    return value == "approved"


def request_approval(
    conversation_id: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    manager: Any = None,
    timeout: float | None = None,
    labels: dict[str, str] | None = None,
    effect: str | None = None,
    stop: Any = None,
) -> bool:
    """Submit a tool call to the human gate and wait, fail-secure.

    Returns True only when the human explicitly approves before the timeout.
    A missing gate, a submit failure, a timeout, a denial, or any error all
    return False, so the absence of a positive signal denies the call.
    ``labels`` and ``effect`` -- where each argument came from, and the
    call's class -- travel with the request when given. ``stop`` is the
    run's stop (an event): a stopped run asks no one; once it is set, the
    request still waiting is withdrawn from the queue (denied on the run's
    behalf when the queue cannot withdraw) and the call is denied, whatever
    answer came or comes, as a stopped chat turn withdraws its own. An
    approval is held for the calling thread's call (``withdraw_approved``),
    so a run that stops before the call reaches its sink withdraws it.
    """
    if stop is not None and stop.is_set():
        logger.info("the run of %s is stopped; nothing is asked", tool_name)
        return False
    mgr = manager if manager is not None else _approval_manager()
    if mgr is None:
        logger.warning("approval gate unavailable; denying %s", tool_name)
        return False
    extra = ({"labels": dict(labels), "effect": str(effect or "")}
             if labels is not None and _takes_labels(getattr(mgr, "submit", None)) else {})
    try:
        approval_id, event = mgr.submit(conversation_id, tool_name, dict(arguments or {}), **extra)
    except Exception:
        logger.warning("Approval submit failed for %s; denying", tool_name)
        return False
    wait_s = APPROVAL_TIMEOUT if timeout is None else float(timeout)
    try:
        if stop is None:
            event.wait(wait_s)
        else:
            deadline = time.monotonic() + wait_s
            while not event.is_set() and not stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                event.wait(min(_STOP_POLL_S, remaining))
        status = mgr.get_status(approval_id)
    except Exception:
        return False
    if stop is not None and stop.is_set():
        _withdraw(mgr, approval_id, "run_cancelled")
        return False
    approved = _is_approved(status)
    if approved:
        _hold(mgr, approval_id)
    return approved


# The approvals the calling thread's call was given while the dispatch holds
# that call: a run that stops before the call reaches its sink withdraws them,
# so the audit never says approved for a call that did not run. Outside a
# dispatch nothing is held, so a thread that asks and never dispatches keeps
# nothing.
_given = threading.local()


def _hold(mgr: Any, approval_id: str) -> None:
    held = getattr(_given, "approvals", None)
    if held is not None:
        held.append((mgr, approval_id))


def forget_approved() -> None:
    """Hold the approvals the calling thread's call is given from now on, forgetting any earlier call's."""
    _given.approvals = []


def release_approved() -> None:
    """Hold no approval on the calling thread any more: its call has returned."""
    _given.approvals = None


def withdraw_approved(reason: str) -> int:
    """Withdraw, on behalf of a run stopped before its call reached the sink, every approval the calling thread's
    call was given; how many there were. Never raises."""
    held = getattr(_given, "approvals", None)
    if not held:
        return 0
    _given.approvals = []
    for mgr, approval_id in held:
        _withdraw(mgr, approval_id, reason)
    return len(held)


def _withdraw(mgr: Any, approval_id: str, reason: str) -> None:
    """Take a question of a stopped run out of the queue: withdrawn on its behalf, or denied when the queue cannot
    withdraw; never raises."""
    for name in ("withdraw", "deny"):
        decide = getattr(mgr, name, None)
        if not callable(decide):
            continue
        try:
            decide(approval_id, reason)
            return
        except Exception:  # noqa: BLE001 - the next way out is tried; the call is denied either way
            logger.debug("%s of a stopped run's question failed", name, exc_info=True)


def _default_approval_fn(
    conversation_id: str, tool_name: str, arguments: dict[str, Any]
) -> bool:
    """The default Bulbe approval callable, wrapping the real manager."""
    return request_approval(conversation_id, tool_name, arguments)


def evaluate(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    mode: str | None = None,
    conversation_id: str = "",
    approval_fn: Callable[[str, str, dict[str, Any]], bool] | None = None,
) -> GateDecision:
    """Full per-mode gate for one tool call: allowlist, then Bulbe approval.

    The allowlist is consulted first. In Bulbe an allowed call must then pass
    the human gate (the injected ``approval_fn``, or the default manager-backed
    one). Any exception in the approval path is treated as a denial. The
    session-state and subagent tools are exempt from the per-call gate
    per the 5.6 mode-posture table: todo mutates nothing outside the run, and
    a task launch is bounded by the child registry, every child sandbox call
    riding its own approval.
    """
    resolved = _resolve_arg_mode(mode)
    args = dict(arguments or {})
    if not is_tool_allowed(tool_name, resolved):
        return GateDecision(False, REASON_NOT_ALLOWED, resolved)
    if requires_approval(resolved) and tool_name not in (
        SESSION_STATE_TOOLS | SUBAGENT_TOOLS
    ):
        fn = approval_fn if approval_fn is not None else _default_approval_fn
        if isinstance(fn, NoApprovalChannel):
            return GateDecision(False, REASON_NO_CHANNEL, resolved, fn.reason)
        try:
            ok = bool(fn(conversation_id, tool_name, args))
        except Exception:
            ok = False  # fail-secure
        if not ok:
            return GateDecision(False, REASON_DENIED, resolved)
    return GateDecision(True, REASON_ALLOWED, resolved)
