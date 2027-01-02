#!/usr/bin/env python3
"""
INFERENCE BACKEND ABSTRACTION -- OPTI-OIGNON
=================================================

Backend-agnostic inference layer allowing Opti-Oignon to run
models through different engines (Ollama, llama.cpp, etc.)
without changing the inference pipeline.

Architecture:
    InferenceBackend (ABC)
      |-- OllamaBackend       (wraps existing ollama-python)
      |-- LlamaCppBackend     (direct llama-cpp-python GGUF loading)
    BackendRegistry (singleton) -- manages available backends

Author: Leon
"""

import fnmatch
import json
import logging
import math
import os
import threading
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature flags
# ---------------------------------------------------------------------------

try:
    import ollama as _ollama_module
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    _ollama_module = None

try:
    from llama_cpp import Llama as _LlamaCpp
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False
    _LlamaCpp = None

# Telemetry integration -- lazy import to avoid circular deps.
_telemetry_collector = None  # type: Any
_TELEMETRY_CHECKED = False


def _get_telemetry() -> Any:
    """Lazy-load the telemetry singleton. Returns None if unavailable."""
    global _telemetry_collector, _TELEMETRY_CHECKED
    if _TELEMETRY_CHECKED:
        return _telemetry_collector
    _TELEMETRY_CHECKED = True
    try:
        from opti_oignon.telemetry import get_telemetry
        _telemetry_collector = get_telemetry()
    except Exception:
        _telemetry_collector = None
    return _telemetry_collector


# Resource Governor mechanical seam (spec Section 4.1) -- lazy and
# fail-open by construction: resolved per call (never cached, so a
# test-seeded or standalone module is reused as-is), absent or unavailable
# means proceed unguarded (the availability-control posture).


def _resolve_resource_governor() -> Any:
    """Lazy governor resolver; None means unguarded."""
    try:
        import sys as _sys

        mod = _sys.modules.get("opti_oignon.resource_governor")
        if mod is None:
            from opti_oignon import resource_governor as mod  # type: ignore
        if mod is None or not getattr(mod, "FEATURE_AVAILABLE", False):
            return None
        return mod
    except Exception:
        return None


def _governor_admission(
    model: str, options: dict | None, unsplittable: str | None = None
) -> Any:
    """The internal hook at the six generate/stream heads and the embedding head.

    Six, not four: the external llama-server backend was the one that talks
    to a process the governor cannot see, and it was also the only one that
    never asked before sending. It asks now. The Ollama embedding head asks
    too: an embedding loads a model like any other request.

    Additive and internal: generate/stream signatures DO NOT change. A
    funnel-held ticket (resource_governor.ticket_scope) stands the gate
    down; a ticketless call gets the fast cached admit-or-refuse backstop.
    Module absent, disabled by config, or any governor error: proceed
    unguarded. Only the governor's own typed GovernorRefusal propagates.

    ``unsplittable`` is how a head that cannot place a model's layers
    between the GPU and system RAM by itself names itself to the gate, which
    then refuses a split admission that carries no layer count by that
    name. Heads that can split pass nothing.

    Returns the decision the gate acted on, so the head loads what it
    admits (its num_ctx and num_gpu); None when nothing decided.
    """
    rg = _resolve_resource_governor()
    if rg is None:
        return None
    try:
        if unsplittable:
            return rg.backend_admission_gate(model, options, unsplittable=unsplittable)
        return rg.backend_admission_gate(model, options)
    except Exception as exc:
        refusal = getattr(rg, "GovernorRefusal", None)
        if refusal is not None and isinstance(exc, refusal):
            raise
        logger.debug("Governor gate failed open: %s", exc)
        return None


def _governor_note_threads(model: str, options: dict | None) -> None:
    """Tell the governor the CPU thread count an Ollama call sends of its
    own (a tuner's trial): Ollama reloads a resident model for any count
    other than the one it holds, so that count is the one pinned from then
    on (``resource_governor.note_own_threads``). Asked only by the heads of
    an engine that applies a count per call. Fail-open: no governor, or any
    error, leaves the pin as it was."""
    if not isinstance(options, dict) or "num_thread" not in options:
        return
    rg = _resolve_resource_governor()
    note = getattr(rg, "note_own_threads", None) if rg is not None else None
    if not callable(note):
        return
    try:
        note(model, options)
    except Exception as exc:
        logger.debug("Governor thread note failed open: %s", exc)


def _admitted_layers(decision: Any) -> int | None:
    """The layer count an admission put on the GPU, or None."""
    layers = getattr(decision, "num_gpu", None)
    if isinstance(layers, bool) or not isinstance(layers, int) or layers < 0:
        return None
    return layers


def _admitted_ctx(decision: Any) -> int | None:
    """The context an admission granted, or None."""
    ctx = getattr(decision, "num_ctx", None)
    if isinstance(ctx, bool) or not isinstance(ctx, int) or ctx <= 0:
        return None
    return ctx


def _close_model(llm: Any) -> None:
    """Free a model's memory now, not whenever it is collected."""
    close = getattr(llm, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            logger.warning("Closing a llama.cpp model failed: %s", exc)


def _with_layers(options: dict | None, decision: Any) -> dict | None:
    """``options`` with the layer count the admission lets Ollama be told,
    as its num_gpu (``AdmissionDecision.ollama_layers``: the count priced
    for the one sequence Ollama keeps, at the context the call tells, unless
    the caller names its own). Otherwise Ollama places the layers itself.
    The caller's dict is never changed.
    """
    tell = getattr(decision, "ollama_layers", None)
    layers = tell(options) if callable(tell) else None
    if layers is None:
        return options
    return {**(options or {}), "num_gpu": layers}


def _placed(decision: Any) -> bool:
    """Whether an admission placed the model itself (277): on the processor
    (num_gpu 0) or every layer on the card for a pass (placement "card")."""
    layers = getattr(decision, "num_gpu", None)
    return (isinstance(layers, int) and not isinstance(layers, bool) and layers == 0) or (
        getattr(decision, "placement", None) == "card"
    )


# What the engine answers when a model cannot be loaded (its memory, its
# runner): the only failure a request without a layer count may follow.
_LOAD_FAILURES = (
    "out of memory", "failed to load", "unable to allocate", "cudamalloc", "runner process has terminated",
    "requires more system memory", "unable to load",
)


def _load_failure(exc: BaseException) -> bool:
    """Whether ``exc`` is the engine's own answer that the model could not be
    loaded (a 500 that says so): never a timeout, a refused request, a busy
    engine or a lost connection."""
    status = getattr(exc, "status_code", None)
    if status != 500:
        return False
    said = f"{getattr(exc, 'error', '')} {exc}".lower()
    return any(word in said for word in _LOAD_FAILURES)


def _with_resident_ctx(options: dict | None, decision: Any) -> dict | None:
    """``options`` with the context of the resident a model a caller let run
    on the processor is (277), on the card or on the processor, when the
    call names none: Ollama would load the model again at its own default.
    The caller's dict is never changed."""
    if not getattr(decision, "resident_ctx", False) or (options and "num_ctx" in options):
        return options
    ctx = _admitted_ctx(decision)
    return options if ctx is None else {**(options or {}), "num_ctx": ctx}


def _environment_verify() -> Any:
    """The TLS context httpx itself builds when it trusts the environment,
    or None when the environment names no certificate (``SSL_CERT_FILE``,
    ``SSL_CERT_DIR``): a client built for this machine reads no proxy of
    the environment, and would otherwise lose these with them, refusing a
    local engine behind TLS the environment trusts. Asked of the httpx
    installed (``create_ssl_context(trust_env=True)``), never copied, so
    its own rules hold: which variable first, a name that is no file.
    """
    if not os.environ.get("SSL_CERT_FILE") and not os.environ.get("SSL_CERT_DIR"):
        return None
    try:
        import httpx
    except ImportError:
        return None
    return httpx.create_ssl_context(trust_env=True)


def ollama_name(model: str) -> str:
    """The name Ollama resolves ``model`` to: one with no tag is its
    ``:latest``; the tag follows the last colon after the last slash, so a
    registry's port is no tag. Ollama shows every model it holds so.
    """
    text = str(model)
    return text if ":" in text.rsplit("/", 1)[-1] else text + ":latest"


def _read_num_batch(raw: Any) -> dict[str, int]:
    """``ollama.num_batch`` of ``backends.yaml``: a table of model to the
    batch Ollama reads a prompt in, keyed by the name Ollama resolves each
    model to. An entry that is not a model's name and a whole number above
    zero is refused by its name, the others kept; a value that is no table
    is refused whole.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        logger.warning("backends.yaml ollama.num_batch is not a table of model to batch: %r is ignored", raw)
        return {}
    table: dict[str, int] = {}
    named: dict[str, str] = {}
    for model, batch in raw.items():
        if not isinstance(model, str) or not model.strip():
            logger.warning("backends.yaml ollama.num_batch names no model in %r: the entry is ignored", model)
            continue
        if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
            logger.warning(
                "backends.yaml ollama.num_batch for %s is %r, not a whole number above zero: the entry is ignored",
                model, batch,
            )
            continue
        name = ollama_name(model.strip())
        if name in named:
            logger.warning(
                "backends.yaml ollama.num_batch names %s again as %s: the second entry is ignored",
                named[name], model,
            )
            continue
        named[name] = model
        table[name] = batch
    return table


def _with_threads(options: dict | None, decision: Any) -> dict | None:
    """``options`` with the CPU thread count the admission lets Ollama be
    told, as its num_thread (``AdmissionDecision.ollama_threads``: the count
    planned for a load that computes on the CPU, or pinned to the resident,
    unless the caller names its own). Ollama reloads a resident model for
    any num_thread other than the one it was loaded with, so every head that
    talks to it tells the same. Otherwise Ollama picks its own. The caller's
    dict is never changed.
    """
    tell = getattr(decision, "ollama_threads", None)
    threads = tell(options) if callable(tell) else None
    if threads is None:
        return options
    return {**(options or {}), "num_thread": threads}


def _admitted_threads(decision: Any) -> tuple[int | None, int | None]:
    """The (threads, threads_batch) an admission planned for a load, or Nones."""
    counts = []
    for name in ("threads", "threads_batch"):
        value = getattr(decision, name, None)
        counts.append(value if isinstance(value, int) and not isinstance(value, bool) and value >= 1 else None)
    return counts[0], counts[1]


def _in_process_threads(counts: tuple[int | None, int | None]) -> tuple[int | None, int | None]:
    """An admission's counts for an engine that computes in the server's own
    process (llama.cpp): the plan is made on the machine's cores for an
    engine in a process of its own, so here the server's own affinity and
    cgroup quota bound it (``resource_governor.server_threads``). Fail-open:
    no governor, or any error, leaves the counts as admitted."""
    rg = _resolve_resource_governor()
    read = getattr(rg, "server_threads", None) if rg is not None else None
    if not callable(read):
        return counts
    try:
        cap = read()
    except Exception as exc:
        logger.debug("Governor server threads failed open: %s", exc)
        return counts
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        return counts
    tokens, prompt = counts
    return (None if tokens is None else min(tokens, cap), None if prompt is None else min(prompt, cap))


# The light sink. Passive by construction: nothing in this module resolves,
# imports, reads or waits for a sink. A head hands the hook what its engine
# reported, and the hook returns on its second statement when no sink is
# registered. The counts are never weighed, summed, capped or converted here:
# what they mean belongs to whoever registers the sink. No head calls the hook
# yet; the change that registers a sink adds the calls.

_LIGHT_SINK = None


class LightCount:
    """What one finished request read and wrote, as far as its engine said.

    ``head`` names the head that answered (``generate``, ``stream``,
    ``embed`` or ``embed_many``) and ``backend`` the backend's name. The
    prompt and completion counts are integers or ``None``, each with its own
    source: ``reported`` when the engine said it, ``unknown`` when it did
    not, ``not_generated`` for an embedding, which writes nothing. No text,
    model name, option, image, duration, caller or user is ever carried.
    """

    __slots__ = ("head", "backend", "prompt", "prompt_source", "completion", "completion_source")

    def __init__(self, head, backend, prompt, prompt_source, completion, completion_source):
        self.head = head
        self.backend = backend
        self.prompt = prompt
        self.prompt_source = prompt_source
        self.completion = completion
        self.completion_source = completion_source


def set_light_sink(sink):
    """Register the sink the heads report to, or withdraw it with ``None``. Returns the sink it replaces."""
    global _LIGHT_SINK
    if sink is not None and not callable(sink):
        raise TypeError(f"a light sink must be callable, got {type(sink).__name__}")
    previous, _LIGHT_SINK = _LIGHT_SINK, sink
    return previous


def _light_count(value):
    """A reported count as it is passed on: a non-negative integer, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _light(head, backend, reported):
    """Hand the registered sink what one finished request read and wrote; nothing when no sink is registered.

    ``reported`` is the mapping of counts the engine returned. A sink that
    raises never breaks the head: its failure is logged by class name only.
    """
    sink = _LIGHT_SINK
    if sink is None:
        return
    try:
        prompt = _light_count(reported.get("prompt_eval_count"))
        if head in ("embed", "embed_many"):
            completion, completion_source = None, "not_generated"
        else:
            completion = _light_count(reported.get("eval_count"))
            completion_source = "unknown" if completion is None else "reported"
        sink(LightCount(head, backend, prompt, "unknown" if prompt is None else "reported",
                        completion, completion_source))
    except Exception as exc:  # noqa: BLE001 - a sink never breaks a head
        logger.debug("Light sink failed: %s", type(exc).__name__)


# Model integrity seam. Deliberately the OPPOSITE posture to the governor gate
# above, and the contrast is the point: an absent resource governor means an
# unguarded but otherwise correct load, so it fails open. An absent integrity
# proof does not mean "load unverified" -- it means no proof exists, so it
# fails secure.


def _provenance_mode() -> str:
    """The live security mode, fail-secure to bulbe when undeterminable."""
    try:
        from opti_oignon.security_mode import get_current_mode

        return str(get_current_mode() or "").strip().lower() or "bulbe"
    except Exception:
        return "bulbe"


def _live_mode() -> str:
    """The live security mode for a request leaving the process; Bulbe when it cannot be read."""
    return _provenance_mode()


def _is_on_this_machine(url: str) -> bool:
    """True when ``url`` addresses this machine: localhost, a loopback or an unspecified address.

    No name is resolved: a host name other than ``localhost`` is treated as
    elsewhere, so the check itself never reaches the network. An
    unspecified address (``0.0.0.0``, ``::``) cannot route off the machine
    as a destination; it is what a server bound to every interface is
    usually reached by from the same host.
    """
    from ipaddress import ip_address
    from urllib.parse import urlparse

    host = (urlparse(url).hostname or "").strip()
    if host == "localhost":
        return True
    try:
        address = ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def is_on_this_machine(url: str) -> bool:
    """The locality check by its public name: whether ``url`` addresses this machine, no name resolved.

    A caller that must never send a request off the machine, whatever the security mode, asks this rather than
    ``local_refusal``, which lets a request leave in Daily.
    """
    return _is_on_this_machine(url)


def _bulbe_refusal_for(label: str, endpoint: str | None, where: str = "") -> str | None:
    """Why a request of ``label`` may not leave the process now, or None.

    Only a mode that reads exactly Daily lets a request go off the machine;
    an unreadable mode reads as Bulbe. An endpoint nobody can read is
    refused too: the module cannot say where the request would go.
    """
    if _live_mode() == "daily":
        return None
    if endpoint is None:
        return f"Bulbe mode: {label} cannot say where its requests would go, so none leaves"
    if endpoint == ENDPOINT_IN_PROCESS or _is_on_this_machine(endpoint):
        return None
    return f"Bulbe mode: {label} requests stay on this machine; refusing {endpoint}{where}"


def local_refusal(label: str, endpoint: str | None, where: str = "") -> str | None:
    """The local rule, by its public name: why a request to ``endpoint`` may not leave now, or None."""
    return _bulbe_refusal_for(label, endpoint, where)


def _connect_only_timeout(seconds: float) -> Any:
    """A transport timeout that bounds the connection and leaves reads unbounded."""
    import httpx

    return httpx.Timeout(None, connect=float(seconds))


def _provenance_guard(gguf_path: Path) -> None:
    """Verify the model's pinned digest before its bytes reach llama.cpp.

    The path guard in _resolve_model_path proved WHERE the file is; it never
    proved WHAT it contains. This gate does, and it raises to refuse.

    An unresolvable provenance module is itself a refusal whenever the mode
    enforces. Swallowing that import would reintroduce, on the one seam that
    hands raw bytes to a native parser, exactly the silent fail-open shape
    this gate exists to remove.

    Raises:
        ProvenanceRefusal: When the model's provenance does not verify.
        RuntimeError: When verification is unavailable and the mode enforces.
    """
    try:
        from opti_oignon import model_provenance as _provenance
    except Exception as exc:
        if _provenance_mode() != "daily":
            raise RuntimeError(
                "Model provenance verification is unavailable and the current "
                "security mode enforces it; refusing to load "
                f"{gguf_path.name}"
            ) from exc
        logger.warning(
            "Model provenance unavailable; load continues unverified: %s", exc
        )
        return

    _provenance.guard_model_load(gguf_path)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

def _client_field(entry, name):
    """A field of a client answer, mapping or object; ``None`` when absent."""
    if entry is None:
        return None
    if isinstance(entry, dict):
        return entry.get(name)
    return getattr(entry, name, None)


class BackendModelInfo:
    """Unified model information across backends."""

    __slots__ = (
        "name", "backend", "size", "family", "parameter_size",
        "quantization_level", "context_length", "modified_at",
        "path", "extra",
    )

    def __init__(
        self,
        name: str,
        backend: str,
        size: str | None = None,
        family: str | None = None,
        parameter_size: str | None = None,
        quantization_level: str | None = None,
        context_length: int | None = None,
        modified_at: str | None = None,
        path: str | None = None,
        extra: dict | None = None,
    ):
        self.name = name
        self.backend = backend
        self.size = size
        self.family = family
        self.parameter_size = parameter_size
        self.quantization_level = quantization_level
        self.context_length = context_length
        self.modified_at = modified_at
        self.path = path
        self.extra = extra or {}

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "name": self.name,
            "backend": self.backend,
            "size": self.size,
            "family": self.family,
            "parameter_size": self.parameter_size,
            "quantization_level": self.quantization_level,
            "context_length": self.context_length,
            "modified_at": self.modified_at,
            "path": self.path,
            "extra": self.extra,
        }


class BackendLoadedModel:
    """One model a backend reports as resident right now.

    The five fields are the ones the warmup used to read from the client's
    ``ps()``; ``None`` in any of them means the backend did not say, never
    zero. ``size_vram`` is bytes. ``size`` is the total the backend reports
    for the model, VRAM and system RAM together, in bytes: a model split
    between the two shows a size above its ``size_vram``.
    """

    __slots__ = ("name", "backend", "size_vram", "expires_at", "context_length", "digest", "size")

    def __init__(
        self,
        name: str,
        backend: str,
        size_vram: int | None = None,
        expires_at: float | None = None,
        context_length: int | None = None,
        digest: str | None = None,
        size: int | None = None,
    ):
        self.name = name
        self.backend = backend
        self.size_vram = size_vram
        self.expires_at = expires_at
        self.context_length = context_length
        self.digest = digest
        self.size = size

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "name": self.name,
            "backend": self.backend,
            "size_vram": self.size_vram,
            "expires_at": self.expires_at,
            "context_length": self.context_length,
            "digest": self.digest,
            "size": self.size,
        }


# What ``endpoint`` answers for a backend whose requests never leave the process.
ENDPOINT_IN_PROCESS = "in-process"


def _ollama_host_parser() -> Any:
    """The client library's own resolution of its host, or None when it cannot be read."""
    try:
        from ollama._client import _parse_host
    except Exception:  # noqa: BLE001 - an unreadable resolution is unknown
        return None
    return _parse_host


def _field(entry: Any, name: str, default: Any = None) -> Any:
    """A field of a client entry in either of its shapes: mapping or object."""
    if isinstance(entry, dict):
        return entry.get(name, default)
    return getattr(entry, name, default)


def _loaded_model_from_ps(entry: Any, backend: str) -> BackendLoadedModel | None:
    """One ``ps()`` entry as a loaded-model record, in either response form.

    A name is taken from ``name`` then ``model``; an entry naming nothing is
    skipped. ``size_vram`` is coerced through ``__int__`` (the client's
    ``ByteSize``), ``expires_at`` from a datetime to a timestamp. ``size``,
    the total, is coerced the same way and is ``None`` unless it is a number.
    """
    name = _field(entry, "name") or _field(entry, "model")
    if not name:
        return None
    size_vram = _field(entry, "size_vram")
    if size_vram is not None and hasattr(size_vram, "__int__"):
        size_vram = int(size_vram)
    size = _field(entry, "size")
    size = int(size) if size is not None and hasattr(size, "__int__") else None
    expires_at = _field(entry, "expires_at")
    if expires_at is not None:
        if hasattr(expires_at, "timestamp"):
            expires_at = expires_at.timestamp()
        elif isinstance(expires_at, (int, float)):
            expires_at = float(expires_at)
        else:
            expires_at = None
    digest = _field(entry, "digest")
    return BackendLoadedModel(
        name=str(name),
        backend=backend,
        size_vram=size_vram,
        expires_at=expires_at,
        context_length=_field(entry, "context_length"),
        digest=str(digest) if digest else None,
        size=size,
    )


class ChatResponse:
    """Unified non-streaming chat response."""

    __slots__ = (
        "content", "thinking", "model", "done", "total_duration", "extra",
        "tool_calls",
    )

    def __init__(
        self,
        content: str,
        thinking: str | None = None,
        model: str = "",
        done: bool = True,
        total_duration: int | None = None,
        extra: dict | None = None,
        tool_calls: list | None = None,
    ):
        self.content = content
        self.thinking = thinking
        self.model = model
        self.done = done
        self.total_duration = total_duration
        self.extra = extra or {}
        # The calls the model made, normalised to name and arguments. Empty
        # when it made none -- an answer that called nothing says so.
        self.tool_calls = list(tool_calls or [])

    def to_dict(self) -> dict:
        """Serialize to dictionary matching ollama response format."""
        result = {
            "message": {"role": "assistant", "content": self.content},
            "model": self.model,
            "done": self.done,
        }
        if self.thinking:
            result["message"]["thinking"] = self.thinking
        if self.tool_calls:
            # The client's own shape, so parse_native_tool_calls keeps
            # working unchanged on a response that came through the registry.
            result["message"]["tool_calls"] = [
                {"function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in self.tool_calls
            ]
        if self.total_duration is not None:
            result["total_duration"] = self.total_duration
        return result


class StreamChunk:
    """Unified streaming chunk.

    ``extra`` carries what the engine reported on this chunk and nothing
    else: the final chunk of an Ollama or a llama-server stream names its
    token counts and durations, and llama-server's why it stopped
    (``done_reason``); an earlier chunk names nothing and carries an empty
    dict. A consumer that counts tokens reads the reported count when there
    is one and knows, from its absence, when it is only counting chunks.
    A stream offered tools on which the model called some names how many
    (``tool_calls``): on the chunk that carried them for Ollama, on the
    last chunk for llama-server.
    """

    __slots__ = ("content", "thinking", "done", "model", "extra")

    def __init__(
        self,
        content: str = "",
        thinking: str = "",
        done: bool = False,
        model: str = "",
        extra: dict | None = None,
    ):
        self.content = content
        self.thinking = thinking
        self.done = done
        self.model = model
        self.extra = extra or {}

    def to_dict(self) -> dict:
        """Serialize to dictionary matching ollama chunk format."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.thinking:
            msg["thinking"] = self.thinking
        out = {
            "message": msg,
            "done": self.done,
            "model": self.model,
        }
        out.update(self.extra)
        return out


# The counts and durations an engine reports beside its answer. Copied onto
# ``extra`` when present, never defaulted: a missing count stays missing.
_REPORTED_FIELDS = (
    "eval_count", "prompt_eval_count", "total_duration", "load_duration",
    "prompt_eval_duration", "eval_duration",
)


class CallStoppedError(RuntimeError):
    """The turn was stopped while the model answered: the request is closed, and what it said is dropped."""


class _TurnCall:
    """What a turn says of the model calls its tools make, which are asked whole and carry no word of it."""

    __slots__ = ("think", "stopped", "draft", "enough", "_heard")

    def __init__(self, think: bool | None, stopped: Callable[[], bool] | None,
                 draft: Callable[[str, bool], None] | None, enough: Callable[[str], bool] | None = None,
                 heard: Callable[[str, dict], None] | None = None) -> None:
        self.think, self.stopped, self.draft, self.enough, self._heard = think, stopped, draft, enough, heard

    def heard(self, what: str, **data: Any) -> None:
        """Tell whoever watches this turn; what they make of it changes nothing of the answer."""
        if self._heard is not None:
            try:
                self._heard(what, data)
            except Exception:  # noqa: BLE001 - a watcher never breaks an answer
                logger.debug("the watcher of a turn failed", exc_info=True)


_TURN_CALL: ContextVar[_TurnCall | None] = ContextVar("oo_turn_call", default=None)


# Whether the calls made here are the small questions of a search.
_ASIDE: ContextVar[bool] = ContextVar("oo_aside", default=False)


@contextmanager
def aside() -> Iterator[None]:
    """The model calls made inside, by this thread, are a search's own small questions: an engine that has a place beside
    the one that writes answers them there, so that the model of a conversation keeps its own."""
    token = _ASIDE.set(True)
    try:
        yield
    finally:
        _ASIDE.reset(token)


@contextmanager
def turn_call(think: bool | None = None, stopped: Callable[[], bool] | None = None,
              draft: Callable[[str, bool], None] | None = None,
              enough: Callable[[str], bool] | None = None,
              heard: Callable[[str, dict], None] | None = None) -> Iterator[None]:
    """The model calls made inside, by this thread, are a turn's. Ollama's backend alone hears it: the others ask
    and answer as they did.

    ``think`` answers a call that says nothing of thinking: without it a model that thinks by default thinks unseen,
    against the reader's choice. ``stopped`` closes the request at the first piece that comes after the turn is
    stopped, so the engine stops writing; while the model loads or reads, no piece comes. ``draft`` is handed each piece of a free answer as it is written, and whether it is the first of its
    request: the answer itself still comes whole, once the caller has read whether the model called a tool.
    ``enough`` is handed each piece of the thinking that comes before any answer; the request is closed once it
    says yes, and what was thought so far is the response's.
    ``heard`` is told, with a name and what goes with it, how an answer comes along: that the card is ``building`` what
    it runs of a model it never ran, the ``engine`` that makes it, how
    far its ``reading`` is and what it ``read``, each ``piece`` it writes, and the counts it ``ended`` with.
    """
    token = _TURN_CALL.set(_TurnCall(think, stopped, draft, enough, heard))
    try:
        yield
    finally:
        _TURN_CALL.reset(token)


@contextmanager
def no_turn_call() -> Iterator[None]:
    """The model calls made inside are a tool's own: asked as they are written there, and shown to nobody."""
    token = _TURN_CALL.set(None)
    try:
        yield
    finally:
        _TURN_CALL.reset(token)


def _said_as_written(pieces: Any, turn: _TurnCall, drafted: bool, within: float | None) -> dict:
    """A whole answer read from its stream: the response ``chat`` would have returned, the stream closed at the
    turn's stop, or once it has taken ``within`` seconds: the transport's own limit bounds each piece alone."""
    until = time.monotonic() + within if within else None
    content: list[str] = []
    thinking: list[str] = []
    calls: list = []
    ended: dict[str, Any] = {}
    try:
        for piece in pieces:
            if turn.stopped is not None and turn.stopped():
                raise CallStoppedError("the turn was stopped")
            if until is not None and time.monotonic() > until:
                raise TimeoutError(f"the answer took more than {within:g} s")
            message = _field(piece, "message") or {}
            text = _field(message, "content") or ""
            if text and drafted and turn.draft is not None:
                turn.draft(text, not content)
            if text:
                content.append(text)
            thought = _field(message, "thinking") or ""
            thinking.append(thought)
            calls.extend(_field(message, "tool_calls") or [])
            if text or thought:
                turn.heard("piece", text=text or thought, thought=not text, sure=_field(message, "sure"))
            if thought and turn.enough is not None and not content and not calls and turn.enough(thought):
                break
            ended.update(_reported(piece))
            if _field(piece, "total_duration") is not None:
                ended["total_duration"] = _field(piece, "total_duration")
    finally:
        close = getattr(pieces, "close", None)
        if callable(close):
            close()
    turn.heard("ended", **ended)
    return {**ended, "message": {"content": "".join(content), "thinking": "".join(thinking), "tool_calls": calls or None}}


def _reported(entry: Any) -> dict:
    """The reported fields present on a client response or chunk."""
    out: dict[str, Any] = {}
    for key in _REPORTED_FIELDS:
        value = _field(entry, key)
        if value is not None:
            out[key] = value
    # Said only when it says something: the reply did not end, the engine ran out of room for it.
    if _field(entry, "done_reason") == "length":
        out["done_reason"] = "length"
    return out


# Constrained decoding travels as an engine option, beside temperature and
# top_p, rather than as a new argument on the abstract interface: the schema
# IS an engine option, every existing caller keeps working, and each backend
# translates the one request into its own dialect instead of each caller
# learning three.
SCHEMA_OPTION = "schema"
# A tool list travels the same way, for the same reasons: native function
# calling is what makes an agent's tool selection reliable, and it existed
# only as a direct client call the registry never saw.
TOOLS_OPTION = "tools"
# A request timeout travels the same way and is bound to the transport, never
# forwarded to the engine: the modules that kept a client of their own did so
# for a per-timeout client, and a hung model call that blocks a pipeline for
# good is the defect that client existed to close.
TIMEOUT_OPTION = "timeout"


def _pop_timeout(engine_options: dict) -> tuple[dict, float | None]:
    """Take the transport timeout out of the engine options.

    Returns ``(options without it, seconds or None)``. A timeout that is not
    a number is refused before anything leaves, like an unusable schema.
    """
    opts = dict(engine_options or {})
    raw = opts.pop(TIMEOUT_OPTION, None)
    if raw is None:
        return opts, None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(
            f"{TIMEOUT_OPTION} must be a number of seconds, got {type(raw).__name__}"
        )
    return opts, float(raw)


def _split_extras(
    options: dict | None,
) -> tuple[dict, dict | None, list | None]:
    """Separate the schema and the tool list from the engine options.

    Returns ``(options without either, the schema or None, the tools or
    None)``. The caller's dict is copied, never mutated: taking either out in
    place would silently disarm every later reuse of the same options.

    A schema that is not an object, or a tool list that is not a list, is
    refused here rather than forwarded. Each engine would ignore an unusable
    value in its own way -- and an unconstrained answer that was supposed to
    be constrained, or a model that was never offered the tools it was
    supposed to choose from, is exactly the kind of silence this repository
    treats as a defect.
    """
    opts = dict(options or {})
    schema = opts.pop(SCHEMA_OPTION, None)
    tools = opts.pop(TOOLS_OPTION, None)
    if schema is not None and not isinstance(schema, dict):
        raise ValueError(
            f"{SCHEMA_OPTION} must be a JSON schema object, got "
            f"{type(schema).__name__}"
        )
    if tools is not None and not isinstance(tools, list):
        raise ValueError(
            f"{TOOLS_OPTION} must be a list of tool schemas, got "
            f"{type(tools).__name__}"
        )
    return opts, schema, tools


def _normalise_tool_calls(raw: Any) -> list[dict]:
    """Every engine's tool-call shape, reduced to name and arguments.

    The client library and the OpenAI-compatible surfaces both nest a
    ``function`` with a ``name`` and ``arguments``; the latter delivers the
    arguments as a JSON string, the former as a dict or an object. Anything
    without a name is dropped, and arguments that do not parse to an object
    become an empty one -- a call the model made is still reported, with the
    arguments it managed to express.
    """
    calls: list[dict] = []
    for call in raw or []:
        fn = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
        name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
        if not name:
            continue
        args = fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", None)
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (ValueError, TypeError):
                args = {}
        if not isinstance(args, dict):
            args = {}
        calls.append({"name": str(name), "arguments": args})
    return calls


def _response_format(schema: dict) -> dict:
    """The OpenAI-compatible spelling both llama.cpp surfaces accept."""
    return {"type": "json_object", "schema": schema}


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class InferenceBackend(ABC):
    """Abstract interface for inference backends.

    Every backend must implement these methods so the executor
    can switch engines transparently.
    """

    # Whether a CPU thread count a call sends (num_thread) is applied to that
    # call. False where the count is fixed when the model loads (llama.cpp in
    # process, llama-server): a sweep of counts through such an engine
    # measures one count, and the tuner keeps none of it.
    threads_per_call: bool = False
    # Whether the backend hands its requests to another process that chooses
    # where they go (the core daemon): its endpoint then says only the first
    # hop. A caller that must keep a request on this machine never calls one.
    forwards_requests: bool = False

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique backend identifier (e.g. 'ollama', 'llama_cpp')."""
        ...

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable name (e.g. 'Ollama', 'llama.cpp')."""
        ...

    def goes_on(self) -> bool:
        """Whether a last message of the assistant's is written on from its last word, and not answered as a closed one."""
        return False

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if the backend is reachable and functional."""
        ...

    @abstractmethod
    def list_models(self) -> list[BackendModelInfo] | None:
        """List all models available through this backend.

        ``None`` when the backend cannot say -- the client is absent, the
        request failed, nothing could be scanned -- and an empty list only
        when it looked and found nothing. The same doctrine as the two
        observation heads below: an empty list here would read as "nothing
        installed" where the truth is "nobody looked".
        """
        ...

    @abstractmethod
    def model_info(self, model_name: str) -> BackendModelInfo | None:
        """Return detailed information about a specific model."""
        ...

    @abstractmethod
    def generate(
        self,
        model: str,
        messages: list[dict],
        options: dict | None = None,
        keep_alive: str = "30m",
        think: bool | None = None,
        images: list | None = None,
    ) -> ChatResponse:
        """Non-streaming inference.

        Args:
            model: Model name or GGUF filename.
            messages: Chat messages in OpenAI format
                      [{"role": "user", "content": "..."}].
            options: Engine options (temperature, top_p, etc.).
            keep_alive: Keep-alive duration (Ollama-specific, ignored by others).
            think: True asks for thinking, False asks for none, and None -- the
                default -- leaves the model to its own way. A backend that
                cannot switch thinking ignores it.
            images: Optional base64-encoded images for vision models.

        Returns:
            ChatResponse with the complete generation.
        """
        ...

    @abstractmethod
    def stream(
        self,
        model: str,
        messages: list[dict],
        options: dict | None = None,
        keep_alive: str = "30m",
        think: bool | None = None,
        images: list | None = None,
    ) -> Generator[StreamChunk, None, None]:
        """Streaming inference.

        Same parameters as generate(), but yields StreamChunk objects.
        """
        ...

    # The two heads below are defaulted, not abstract, and the default is the
    # honest answer: a backend that has not been taught to observe its loaded
    # set, or has no embedding endpoint, says so with ``None``. An empty list
    # here would read as "nothing is loaded" where the truth is "nobody
    # looked"; the governor and the warmup treat ``None`` as unknown.

    def loaded_models(self) -> list[BackendLoadedModel] | None:
        """The models this backend reports as resident right now.

        ``None`` when the backend cannot say; an empty list only when it
        looked and found nothing.
        """
        return None

    def embed(self, model: str, text: str, timeout: float | None = None) -> list[float] | None:
        """One embedding vector for ``text`` from ``model``.

        ``None`` when this backend has no embedding endpoint. A backend that
        has one and fails lets the failure propagate, as generate() does.
        ``timeout`` binds the transport when given.
        """
        return None

    def embed_many(
        self, model: str, texts: list[str], timeout: float | None = None,
    ) -> list[list[float]] | None:
        """One vector per text, in order, from one request.

        ``None`` when this backend has no embedding endpoint. An answer
        whose count does not match the texts is refused by name rather than
        handed on: a caller that zips vectors with texts would pair a text
        with another's vector.
        """
        return None

    def chances(self, model: str, messages: list[dict], among: list[str], options: dict | None = None) -> list[float] | None:
        """How likely ``model`` is to begin its answer to ``messages`` by each of the words ``among``, from one reading
        and nothing written; None when this backend does not say, or when one of them is no single word of the model."""
        return None

    def endpoint(self) -> str | None:
        """The base URL this backend's requests actually go to.

        ``ENDPOINT_IN_PROCESS`` when they never leave the process, ``None``
        when the backend cannot say -- never a configured value the
        requests do not read.
        """
        return None

    def cost_model(self, model: str) -> dict | None:
        """What one request to ``model`` costs, as this backend knows it.

        ``None`` -- every backend today -- leaves the resource governor to
        price a token generator: weights plus a KV cache that grows with the
        context. A backend serving a model of another nature declares it
        instead: ``{"kind": "generator" | "encoder" | "predictor",
        "weights_gb": float or None, "state_gb": float, "kv": bool}``, where
        ``state_gb`` is the memory one request holds while it runs and
        ``kv`` says whether the model keeps a cache that grows with the
        context. A declaration that does not hold together is ignored.
        """
        return None


# ---------------------------------------------------------------------------
# Ollama backend
# ---------------------------------------------------------------------------

class OllamaBackend(InferenceBackend):
    """Backend wrapping the existing ollama-python library.

    This is a transparent wrapper: all current Ollama functionality
    keeps working exactly as before.
    """

    # Ollama applies the num_thread of each call, reloading a resident model
    # for any count other than the one it holds.
    threads_per_call = True

    def goes_on(self) -> bool:
        return True

    def __init__(self, host: str | None = None, connect_timeout: float | None = None):
        # The host every request goes to, from ``backends.yaml`` through
        # init_backends_from_config. ``OLLAMA_HOST`` wins when it is set, as
        # the client library documents; with neither, the library resolves
        # its own default, exactly as before this was read.
        self._host = host
        # ``ollama.timeout`` of the same file: it bounds the connection and
        # never a read, so a long generation is not cut off. A request's own
        # timeout still binds the whole request.
        self._connect_timeout = connect_timeout
        # One client per host and timeout, built on first use and kept: the
        # transport binding the benchmark and reasoning modules used to keep
        # for themselves, now held here for every caller.
        self._clients: dict[tuple, Any] = {}
        self._clients_lock = threading.Lock()
        # Whether each model declares the thinking capability, read once.
        self._thinking: dict[str, bool] = {}
        # Each model's capabilities as Ollama lists them, read once; None where they could not be read.
        self._capabilities: dict[str, tuple | None] = {}
        # ``ollama.num_batch`` of the same file, keyed by the name Ollama
        # resolves each model to: the batch every request to the model sends.
        self._num_batch: dict[str, int] = {}

    def batch_for(self, model: str) -> int | None:
        """The batch Ollama reads ``model``'s prompts in, as this backend
        sends it on every request that may load the model; None leaves
        Ollama's own (512)."""
        return self._num_batch.get(ollama_name(model))

    def _with_batch(self, model: str, options: dict | None) -> dict | None:
        """``options`` with the model's batch, unless they name their own
        (the tuner's sweep). Ollama loads a model again for a batch other
        than the one it holds, as for a context, so every head that sends a
        prompt sends the same. The caller's dict is never changed."""
        batch = self.batch_for(model)
        if batch is None or (options and "num_batch" in options):
            return options
        return {**(options or {}), "num_batch": batch}

    def capabilities(self, model: str) -> tuple | None:
        """What Ollama lists among the model's capabilities (``completion``, ``embedding``, ``thinking``...), read once
        per model and kept; None when they cannot be read, never an empty answer for one that could not be read. An
        answer without the field (an Ollama that does not report them) is kept as unknown; a ``show`` that fails (an
        Ollama restarting) is not kept, and is asked again at the next read."""
        if model in self._capabilities:
            return self._capabilities[model]
        try:
            listed = _client_field(self._transport().show(model), "capabilities")
        except Exception as exc:  # noqa: BLE001 - unreadable capabilities are unknown, never none
            logger.debug("Ollama capabilities of %s unreadable: %s", model, exc)
            return None
        known = tuple(str(c) for c in listed) if isinstance(listed, (list, tuple)) else None
        self._capabilities[model] = known
        return known

    def _declares_thinking(self, model: str) -> bool:
        """Whether Ollama lists ``thinking`` among the model's capabilities.

        Read once per model and kept. A model whose capabilities cannot be
        read counts as not declaring it, which leaves its requests exactly
        as they were.
        """
        known = self._thinking.get(model)
        if known is None:
            # Read through ``capabilities``, the one place they are asked of Ollama (block 284b); kept only once
            # they were read, so a model whose ``show`` failed is asked again rather than sent nothing for good.
            capabilities = self.capabilities(model)
            known = capabilities is not None and "thinking" in capabilities
            if model in self._capabilities:
                self._thinking[model] = known
        return known

    def _think_flag(self, model: str, think: bool | None) -> bool | None:
        """What the request tells Ollama about thinking, or None to say nothing.

        True is sent as asked. False is sent only to a model that declares it
        can think: that is the model that would otherwise think against the
        caller's word, and a model that cannot think never receives the
        switch. None -- the default -- leaves every model to its own way.
        """
        if think:
            return True
        if think is False and self._declares_thinking(model):
            return False
        return None

    def _route_host(self) -> str | None:
        """The host a request is sent to, or None to let the client resolve it."""
        if os.environ.get("OLLAMA_HOST"):
            return None
        return self._host or None

    def _bulbe_refusal(self) -> str | None:
        """Why a request may not leave, or None. Only Daily lets it go off the machine."""
        return _bulbe_refusal_for("Ollama", self.endpoint(), " (set in backends.yaml or OLLAMA_HOST)")

    def _transport(self, timeout: float | None = None) -> Any:
        """The client every head asks: the module-level one when nothing binds it.

        Bulbe mode is asked first: a request whose endpoint is off the
        machine, or unknown, is refused by name before any client is asked
        or built.
        """
        refusal = self._bulbe_refusal()
        if refusal:
            raise RuntimeError(refusal)
        host = self._route_host()
        connect = None
        if timeout is None and self._connect_timeout is not None:
            connect = float(self._connect_timeout)
        if host is None and timeout is None and connect is None:
            return _ollama_module
        # A request to this machine never goes through a proxy of the
        # environment (the HTTP client follows one even to a loopback
        # address) and never follows a redirect elsewhere: what the Bulbe
        # gate and every "on this machine" check judged is where it goes.
        endpoint = self.endpoint()
        local = isinstance(endpoint, str) and _is_on_this_machine(endpoint)
        key = (host, timeout, connect, endpoint if local else None)
        with self._clients_lock:
            client = self._clients.get(key)
            if client is None:
                kwargs: dict[str, Any] = {}
                if host is not None:
                    kwargs["host"] = host
                if timeout is not None:
                    kwargs["timeout"] = timeout
                elif connect is not None:
                    kwargs["timeout"] = _connect_only_timeout(connect)
                if local:
                    kwargs["trust_env"] = False
                    kwargs["follow_redirects"] = False
                    verify = _environment_verify()
                    if verify is not None:
                        kwargs["verify"] = verify
                client = _ollama_module.Client(**kwargs)
                self._clients[key] = client
            return client

    def _client_for(self, timeout: float) -> Any:
        """The cached client bound to ``timeout`` seconds, on the routed host."""
        return self._transport(float(timeout))

    @property
    def name(self) -> str:
        return "ollama"

    @property
    def display_name(self) -> str:
        return "Ollama"

    def health_check(self) -> bool:
        """Check Ollama connectivity."""
        if not OLLAMA_AVAILABLE:
            return False
        try:
            self._transport().list()
            return True
        except Exception:
            return False

    def unload_all(self) -> int:
        """Evict every model currently loaded in Ollama (frees VRAM).

        Ollama exposes no dedicated unload endpoint; the documented
        eviction is a generate call with ``keep_alive=0``, which unloads the
        model immediately. Loaded models are enumerated via ``ps()`` (both
        the dict and the object response forms are handled, the CC-01
        class). Requires no privileges; stopping a systemd-managed Ollama
        service remains a documented host action. Per-model failures are
        logged and skipped so one stuck model never blocks the rest.

        Returns the number of successful eviction requests.
        """
        loaded = self.loaded_models()
        if not loaded:
            return 0
        count = 0
        for m in loaded:
            try:
                self._transport().generate(model=m.name, keep_alive=0)
                count += 1
            except Exception as exc:
                logger.warning("Ollama unload failed for %s: %s", m.name, exc)
        if count:
            logger.info("Requested Ollama eviction for %d model(s)", count)
        return count

    def loaded_models(self) -> list[BackendLoadedModel] | None:
        """The loaded set through ``ps()``, both response forms.

        ``None`` when the client is absent or ``ps()`` fails: an unknown,
        not an empty set. The warmup used to read this from the client
        itself and answer ``[]`` in both cases; the registry says which.
        """
        if not OLLAMA_AVAILABLE:
            return None
        try:
            ps_response = self._transport().ps()
        except Exception as exc:
            logger.debug("Ollama ps failed: %s", exc)
            return None
        raw_models = _field(ps_response, "models") or []
        out: list[BackendLoadedModel] = []
        for entry in raw_models:
            record = _loaded_model_from_ps(entry, self.name)
            if record is not None:
                out.append(record)
        return out

    def endpoint(self) -> str | None:
        """Where the requests go, resolved the way the client library resolves it.

        ``OLLAMA_HOST`` when it is set, else the configured host, else the
        library's own default -- the same order the requests follow.
        """
        if not OLLAMA_AVAILABLE:
            return None
        parse = _ollama_host_parser()
        if parse is None:
            return None
        try:
            return str(parse(os.environ.get("OLLAMA_HOST") or self._host or None))
        except Exception:  # noqa: BLE001 - an unreadable resolution is unknown
            return None

    def _embed_client(self, timeout: float | None) -> Any:
        return self._transport(None if timeout is None else float(timeout))

    def embed(self, model: str, text: str, timeout: float | None = None) -> list[float] | None:
        """One vector through the client's ``embed``, after the governor.

        ``None`` without the client or when the client answers no vector; a
        client failure propagates. Admission is asked first: an embedding
        loads a model like any other request, and is told the CPU threads
        the admission carries (``_with_threads``) and the model's batch
        (``batch_for``); without either it sends no options.
        """
        if not OLLAMA_AVAILABLE:
            return None
        self._provenance_gate(model)
        told = _with_threads(self._with_batch(model, None), _governor_admission(model, None))
        extra = {"options": told} if told else {}
        result = self._embed_client(timeout).embed(model=model, input=text, **extra)
        vectors = _field(result, "embeddings") or []
        if not vectors:
            return None
        return list(vectors[0])

    def embed_many(
        self, model: str, texts: list[str], timeout: float | None = None,
    ) -> list[list[float]] | None:
        """The whole batch through one ``embed`` of the client, after one
        admission, told its CPU threads and the model's batch as ``embed``
        is; for a model the admission placed (277), its layers and its
        residence too: num_gpu 0 on the processor, every layer on the card
        for a pass -- sent again without the count when that load fails."""
        if not OLLAMA_AVAILABLE:
            return None
        texts = list(texts)
        if not texts:
            return []
        self._provenance_gate(model)
        decision = _governor_admission(model, None)
        batch = self._with_batch(model, None)
        placed = _placed(decision)
        told = _with_threads(_with_layers(batch, decision) if placed else batch, decision)
        extra: dict[str, Any] = {"options": told} if told else {}
        residence = getattr(decision, "keep_alive", None)
        if placed and isinstance(residence, str) and residence:
            # The residence the admission names for a model it placed (the
            # foreground's): the engine's own would let it go first.
            extra["keep_alive"] = residence
        attempts = [extra]
        if getattr(decision, "placement", None) == "card" and (told or {}).get("num_gpu"):
            # A load at every layer that fails falls back to the request
            # without a layer count, as before the placement (277).
            bare = {k: v for k, v in told.items() if k != "num_gpu"}
            retry = {k: v for k, v in extra.items() if k != "options"}
            attempts.append({**retry, "options": bare} if bare else retry)
        started = time.monotonic()
        wait = timeout
        for attempt, sent in enumerate(attempts):
            try:
                result = self._embed_client(wait).embed(model=model, input=texts, **sent)
                break
            except Exception as exc:
                if attempt + 1 == len(attempts) or not _load_failure(exc):
                    raise
                if timeout is not None:
                    # The call's own deadline, never a second one.
                    wait = timeout - (time.monotonic() - started)
                    if wait <= 0.0:
                        raise
                logger.warning(
                    "%s: the load with %s layers on the card failed (%s); sent without a layer count",
                    model, told.get("num_gpu"), exc,
                )
        vectors = _field(result, "embeddings") or []
        if len(vectors) != len(texts):
            raise ValueError(
                f"{model} answered {len(vectors)} vector(s) for {len(texts)} text(s): "
                f"refused, so no text is paired with another's vector"
            )
        return [list(v) for v in vectors]

    def unload_model(self, model_name: str) -> bool:
        """Evict ONE model from Ollama (the unload_all idiom
        narrowed to a single name for the governor's targeted eviction).

        Same documented primitive: a generate call with ``keep_alive=0``
        unloads the named model immediately. Returns True when the
        eviction request was accepted; False when ollama is unavailable
        or the request failed (logged, never raised).
        """
        if not OLLAMA_AVAILABLE:
            return False
        try:
            self._transport().generate(model=model_name, keep_alive=0)
            logger.info("Requested Ollama eviction for %s", model_name)
            return True
        except Exception as exc:
            logger.warning("Ollama unload failed for %s: %s", model_name, exc)
            return False

    def list_models(self) -> list[BackendModelInfo] | None:
        """List Ollama models via ollama.list(); ``None`` when nobody could look."""
        if not OLLAMA_AVAILABLE:
            return None
        try:
            response = self._transport().list()
            raw_models = []
            if hasattr(response, "models"):
                raw_models = response.models or []
            elif isinstance(response, dict):
                raw_models = response.get("models", [])
            else:
                raw_models = list(response) if response else []

            results = []
            for m in raw_models:
                results.append(self._parse_ollama_model(m))
            return results
        except Exception as exc:
            logger.debug("Ollama list_models failed, listing unknown: %s", exc)
            return None

    def model_info(self, model_name: str) -> BackendModelInfo | None:
        """Get model details via ollama.show().

        The typed fields stay as they were. What the client reports beyond
        them travels in ``extra`` under its own name -- ``families``,
        ``parameters`` (the modelfile parameter text), ``digest``,
        ``template``, ``modelfile``, ``license`` and the raw ``model_info``
        mapping -- and only when the client reported it: a caller that
        used to read ``show()`` finds the same fields here, and never an
        invented one. Both response forms are read, the mapping and the
        ``ShowResponse`` object, whose mapping attribute is ``modelinfo``.
        """
        if not OLLAMA_AVAILABLE:
            return None
        try:
            info = self._transport().show(model_name)
        except Exception as exc:
            logger.debug("Ollama model_info(%s) failed: %s", model_name, exc)
            return None
        return self._parse_ollama_show(model_name, info, self.name)

    @staticmethod
    def _parse_ollama_show(model_name: str, info, backend_name: str) -> BackendModelInfo:
        """Fold a ``show()`` answer, mapping or object, into BackendModelInfo."""
        mapping = _client_field(info, "model_info")
        if not hasattr(mapping, "items"):
            mapping = _client_field(info, "modelinfo")
        if not hasattr(mapping, "items"):
            mapping = {}
        ctx_length = None
        for key, value in mapping.items():
            if "context_length" in str(key):
                try:
                    ctx_length = int(value)
                except (TypeError, ValueError):
                    ctx_length = None
                break
        details = _client_field(info, "details")
        extra: dict = {}
        families = _client_field(details, "families")
        if isinstance(families, (list, tuple)):
            extra["families"] = [str(f) for f in families]
        for key in ("parameters", "digest", "template", "modelfile", "license"):
            value = _client_field(info, key)
            if value:
                extra[key] = value
        if mapping:
            extra["model_info"] = dict(mapping)
        return BackendModelInfo(
            name=model_name,
            backend=backend_name,
            family=_client_field(details, "family"),
            parameter_size=_client_field(details, "parameter_size"),
            quantization_level=_client_field(details, "quantization_level"),
            context_length=ctx_length,
            extra=extra,
        )

    # The digests the engine listed, by model, and when: a request asks the engine's list at most once every
    # DIGEST_TTL_S seconds (the window a model replaced under its name may still be served for, said in SECURITY.md).
    DIGEST_TTL_S = 5.0

    def listed_digests(self) -> dict[str, str]:
        """``{name:tag: digest}`` as the engine lists its models now (each manifest's sha256); {} when it lists
        none or cannot be asked."""
        from opti_oignon.model_provenance import ollama_name

        listed: dict[str, str] = {}
        try:
            response = self._transport().list()
            raw = getattr(response, "models", None)
            if raw is None and isinstance(response, dict):
                raw = response.get("models")
            for m in raw or []:
                key = (m.get("model") or m.get("name")) if isinstance(m, dict) else (
                    getattr(m, "model", None) or getattr(m, "name", None))
                digest = m.get("digest") if isinstance(m, dict) else getattr(m, "digest", None)
                if key and digest:
                    listed[ollama_name(key)] = str(digest)
        except Exception as exc:  # noqa: BLE001 - an engine that does not list: nothing to compare, said by the gate
            logger.debug("Ollama list for the provenance gate failed: %s", type(exc).__name__)
        return listed

    def _listed_digest(self, model: str) -> str | None:
        """The digest the engine lists now for ``model``, the engine's list kept DIGEST_TTL_S seconds; None when
        it lists none."""
        import time as _time

        from opti_oignon.model_provenance import ollama_name

        name = ollama_name(model)
        held = getattr(self, "_digests", None)
        if held is None:
            held = self._digests = {}
        now = _time.monotonic()
        if name in held and now - held[name][1] < self.DIGEST_TTL_S:
            return held[name][0]
        listed = self.listed_digests()
        for key, digest in listed.items():
            held[key] = (digest, now)
        held[name] = (listed.get(name), now)
        return held[name][0]

    def _provenance_gate(self, model: str) -> None:
        """The model's provenance, checked before a request for it leaves (MP-01): the digest the engine lists for
        it (asked only for a pinned model) against the one pinned in the sealed manifest; refused under enforcement
        (Bulbe always), observed in Daily by default. A provenance module that cannot be imported refuses whenever the mode enforces, as the
        ``llama_cpp`` seam does."""
        # A host off the machine in Bulbe is refused for its host first, the reason said (as the transport says it).
        refusal = self._bulbe_refusal()
        if refusal:
            raise RuntimeError(refusal)
        try:
            from opti_oignon import model_provenance as _provenance
        except Exception as exc:
            if _live_mode() != "daily":
                raise RuntimeError(
                    "Model provenance verification is unavailable and the current security mode enforces it; "
                    f"refusing to send a request for {model}") from exc
            logger.warning("Model provenance unavailable; the request for %s continues unverified: %s", model, exc)
            return
        # The request's mode, read once by this module's reader, as the host rule above reads it: one mode per request.
        _provenance.guard_ollama(model, lambda: self._listed_digest(model), mode=_live_mode())

    def generate(
        self,
        model: str,
        messages: list[dict],
        options: dict | None = None,
        keep_alive: str = "30m",
        think: bool | None = None,
        images: list | None = None,
    ) -> ChatResponse:
        """Non-streaming chat via ollama.chat()."""
        if not OLLAMA_AVAILABLE:
            raise RuntimeError("Ollama is not installed (pip install ollama)")
        # Before the admission: a turn already stopped asks nothing, and nothing is started for it.
        turn = _TURN_CALL.get()
        if turn is not None and turn.stopped is not None and turn.stopped():
            raise CallStoppedError("the turn was stopped")

        # Before the admission hook and before any telemetry: a malformed
        # schema is a refusal, and a refusal must not leave a started request
        # behind it.
        engine_options, schema, tools = _split_extras(options)
        engine_options, timeout = _pop_timeout(engine_options)
        engine_options = self._with_batch(model, engine_options)
        # The model's provenance before anything is started for it (MP-01).
        self._provenance_gate(model)

        # Governor admission hook (after the availability guard so
        # the "not installed" error semantics stay exactly as pinned).
        decision = _governor_admission(model, options)
        _governor_note_threads(model, options)

        # Telemetry start.
        tel = _get_telemetry()
        rid = tel.on_inference_start(model, messages) if tel else ""
        t0 = time.time()

        if images:
            messages = _inject_images(messages, images)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "options": _with_threads(_with_layers(_with_resident_ctx(engine_options, decision), decision), decision),
            "keep_alive": keep_alive,
        }
        flag = self._think_flag(model, turn.think if think is None and turn is not None else think)
        if flag is not None:
            kwargs["think"] = flag
        if schema is not None:
            kwargs["format"] = schema
        if tools is not None:
            kwargs["tools"] = tools

        transport = self._transport(timeout)
        # A turn's answer is read as it is written, any other one whole.
        streamed = turn is not None and (turn.stopped is not None or turn.enough is not None)
        if streamed:
            turn.heard("engine", name=self.name)
        response: Any = transport.chat(**kwargs, **({"stream": True} if streamed else {}))
        if streamed:
            try:
                response = _said_as_written(response, turn, drafted=schema is None, within=timeout)
            except CallStoppedError:
                if tel and rid:
                    tel.on_inference_end(request_id=rid, model=model, latency_ms=(time.time() - t0) * 1000.0)
                raise

        msg = response.get("message", {}) if isinstance(response, dict) else getattr(response, "message", {})
        content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
        raw_calls = msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
        thinking_text = msg.get("thinking", "") if isinstance(msg, dict) else getattr(msg, "thinking", "")
        total_dur = response.get("total_duration") if isinstance(response, dict) else getattr(response, "total_duration", None)

        # Telemetry end.
        if tel and rid:
            tokens_out = len(content.split()) if content else 0
            tokens_in = sum(len(str(m.get("content", "")).split()) for m in messages)
            latency = (time.time() - t0) * 1000.0
            tel.on_inference_end(
                request_id=rid, model=model,
                tokens_in=tokens_in, tokens_out=tokens_out,
                latency_ms=latency,
            )

        calls = _normalise_tool_calls(raw_calls)
        reported = _reported(response)
        # How many tools the answer called, as the stream's last chunk says it.
        if calls:
            reported["tool_calls"] = len(calls)
        return ChatResponse(
            content=content,
            thinking=thinking_text or None,
            model=model,
            total_duration=total_dur,
            extra=reported,
            tool_calls=calls,
        )

    def stream(
        self,
        model: str,
        messages: list[dict],
        options: dict | None = None,
        keep_alive: str = "30m",
        think: bool | None = None,
        images: list | None = None,
    ) -> Generator[StreamChunk, None, None]:
        """Streaming chat via ollama.chat(stream=True)."""
        if not OLLAMA_AVAILABLE:
            raise RuntimeError("Ollama is not installed (pip install ollama)")

        # Before the admission hook and before any telemetry, as generate
        # does: options refused here leave no load accounted, no layer count
        # pinned and no request started behind them.
        engine_options, schema, tools = _split_extras(options)
        engine_options, timeout = _pop_timeout(engine_options)
        engine_options = self._with_batch(model, engine_options)
        # The model's provenance before anything is started for it (MP-01).
        self._provenance_gate(model)

        # Governor admission hook. A generator head runs at first
        # iteration; the funnel's ticket is thread-local, so funnels set it
        # on the consuming thread (see resource_governor.ticket_scope).
        decision = _governor_admission(model, options)
        _governor_note_threads(model, options)

        # Telemetry start.
        tel = _get_telemetry()
        rid = tel.on_inference_start(model, messages) if tel else ""
        t0 = time.time()
        token_count = 0

        if images:
            messages = _inject_images(messages, images)

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "options": _with_threads(_with_layers(_with_resident_ctx(engine_options, decision), decision), decision),
            "stream": True,
            "keep_alive": keep_alive,
        }
        turn = _TURN_CALL.get()
        flag = self._think_flag(model, turn.think if think is None and turn is not None else think)
        if flag is not None:
            kwargs["think"] = flag
        if schema is not None:
            kwargs["format"] = schema
        if tools is not None:
            kwargs["tools"] = tools

        transport = self._transport(timeout)
        stream_iter = transport.chat(**kwargs)

        for chunk in stream_iter:
            msg = chunk.get("message", {}) if isinstance(chunk, dict) else getattr(chunk, "message", {})
            content = ""
            thinking_text = ""

            if isinstance(msg, dict):
                content = msg.get("content", "") or ""
                thinking_text = msg.get("thinking", "") or ""
            else:
                content = getattr(msg, "content", "") or ""
                thinking_text = getattr(msg, "thinking", "") or ""

            done = chunk.get("done", False) if isinstance(chunk, dict) else getattr(chunk, "done", False)

            # Telemetry per-token.
            if content and tel and rid:
                tel.on_token_generated(rid, count=1)
                token_count += 1

            # A chunk on which the model called tools says how many: a
            # request offered tools and asked for an answer can call one.
            reported = _reported(chunk)
            raw_calls = msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
            calls = _normalise_tool_calls(raw_calls) if raw_calls else []
            if calls:
                reported["tool_calls"] = len(calls)

            yield StreamChunk(
                content=content,
                thinking=thinking_text,
                done=bool(done),
                model=model,
                extra=reported,
            )

        # Telemetry end.
        if tel and rid:
            tokens_in = sum(len(str(m.get("content", "")).split()) for m in messages)
            latency = (time.time() - t0) * 1000.0
            tel.on_inference_end(
                request_id=rid, model=model,
                tokens_in=tokens_in, tokens_out=token_count,
                latency_ms=latency,
            )

    # -- internal helpers --

    @staticmethod
    def _parse_ollama_model(model_data) -> BackendModelInfo:
        """Parse an Ollama model object into BackendModelInfo."""
        if isinstance(model_data, dict):
            name = model_data.get("name", model_data.get("model", "unknown"))
            size = model_data.get("size")
            modified = model_data.get("modified_at")
            details = model_data.get("details", {})
            family = details.get("family") if isinstance(details, dict) else None
            param_size = details.get("parameter_size") if isinstance(details, dict) else None
            quant = details.get("quantization_level") if isinstance(details, dict) else None
        else:
            name = getattr(model_data, "model", None) or getattr(model_data, "name", "unknown")
            size = getattr(model_data, "size", None)
            modified = getattr(model_data, "modified_at", None)
            details = getattr(model_data, "details", None)
            family = getattr(details, "family", None) if details else None
            param_size = getattr(details, "parameter_size", None) if details else None
            quant = getattr(details, "quantization_level", None) if details else None

        if modified and not isinstance(modified, str):
            try:
                modified = str(modified)
            except Exception:
                modified = None

        size_str = None
        if size:
            try:
                s = int(size)
                if s >= 1_000_000_000:
                    size_str = f"{s / 1_000_000_000:.1f}GB"
                elif s >= 1_000_000:
                    size_str = f"{s / 1_000_000:.1f}MB"
                else:
                    size_str = f"{s}B"
            except (ValueError, TypeError):
                size_str = str(size)

        # What the client reports beyond the typed fields, under its own
        # name and only when reported: the size in bytes the formatted
        # ``size`` was made from, the digest, the family list.
        extra: dict = {}
        if size:
            try:
                extra["size_bytes"] = int(size)
            except (ValueError, TypeError):
                pass
        digest = _client_field(model_data, "digest")
        if digest:
            extra["digest"] = str(digest)
        families = _client_field(details, "families")
        if isinstance(families, (list, tuple)):
            extra["families"] = [str(f) for f in families]

        return BackendModelInfo(
            name=str(name),
            backend="ollama",
            size=size_str,
            family=family,
            parameter_size=param_size,
            quantization_level=quant,
            modified_at=modified,
            extra=extra,
        )


# ---------------------------------------------------------------------------
# llama.cpp backend
# ---------------------------------------------------------------------------

def _is_within_dir(base: Path, candidate: Path) -> bool:
    """Return True if candidate is contained within base, both resolved.

    Containment is decided with os.path.commonpath on the resolved paths,
    not str.startswith. startswith has a sibling-prefix pitfall (it accepts
    /models/main-evil as "inside" /models/main); commonpath does not, and
    resolving first accounts for '..' and symlinks. This mirrors the coding
    agent apply-boundary guard (_is_within_target).
    """
    try:
        base_r = str(base.resolve())
        cand_r = str(candidate.resolve())
    except OSError:
        return False
    try:
        return os.path.commonpath([base_r, cand_r]) == base_r
    except ValueError:
        # Raised for paths on different drives or a mix of absolute/relative.
        return False


def _resolve_ggml_kv_type(name: str) -> int | None:
    """Resolve a KV-cache type name (e.g. "q8_0") to the installed
    llama-cpp-python's GGML_TYPE_* constant.

    Fail-open by design: an absent library or an unexposed constant
    answers None and the caller skips the knob with a warning -- a perf
    knob must never block a load.
    """
    try:
        import llama_cpp  # type: ignore[import-not-found]
    except ImportError:
        return None
    constant = getattr(llama_cpp, f"GGML_TYPE_{str(name).upper()}", None)
    return int(constant) if isinstance(constant, int) else None


class LlamaCppBackend(InferenceBackend):
    """Backend using llama-cpp-python to load GGUF files directly.

    This allows running models without an Ollama server. Models are
    loaded from local .gguf files specified in the configuration.

    Speculative decoding: this backend runs models in-process via
    llama-cpp-python and does NOT apply llama.cpp speculative decoding -- the
    -md / --draft-* flags target an external llama-server, which this backend
    does not launch. The speculative-decoding config, draft selection, VRAM
    budgeting and acceptance stats live in SpeculativeDecodingManager
    (opti_oignon.speculative_decoding); the prompt-level draft-verify path
    lives in opti_oignon.speculative. The external path is wired here: the argv
    is materialised by speculative_decoding.build_llama_server_command and the
    running server is consumed through LlamaServerBackend below, or started on
    a GGUF file by gguf_server.GgufServerBackend, without a draft model.

    Thread safety (IB-02): a per-model load lock serializes concurrent
    first-use loads of the same model, so each model is constructed
    exactly once (no double GGUF load, no race on the loaded-models
    dict). A per-model inference lock serializes calls to a single Llama
    instance (which is not safe for concurrent use) while allowing
    generation on distinct models to proceed in parallel.
    """

    def __init__(
        self,
        model_dirs: list[str] | None = None,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        n_threads: int | None = None,
        flash_attn: bool = False,
        type_k: str | None = None,
        type_v: str | None = None,
        n_threads_batch: int | None = None,
    ):
        # A configured directory written with ~ is the home directory.
        self._model_dirs = [Path(d).expanduser() for d in (model_dirs or [])]
        self._n_ctx = n_ctx
        self._n_gpu_layers = n_gpu_layers
        # The operator's thread counts, for the tokens and for the prompt;
        # None leaves each to the admission's plan.
        self._n_threads = n_threads
        self._n_threads_batch = n_threads_batch
        # Perf knobs, inert by default: flash attention and KV-cache
        # quantization type names (e.g. "q8_0"), resolved to ggml type
        # constants at load time, fail-open when the installed
        # llama-cpp-python does not expose the requested constant.
        self._flash_attn = bool(flash_attn)
        self._type_k = type_k
        self._type_v = type_v
        self._loaded_models: dict[str, Any] = {}
        # The context each model was loaded with, by this backend, and the
        # (n_ctx, n_gpu_layers, threads, threads_batch) an admission prepared
        # for a model's next load.
        self._held_ctx: dict[str, int] = {}
        self._load_plans: dict[str, tuple[int, int, int | None, int | None]] = {}
        # IB-02: guard for the per-model lock dicts below. Held only while
        # creating-and-registering a missing lock, never during a load or
        # an inference call, so it cannot serialize the hot path.
        self._locks_guard = threading.Lock()
        # Per-model load lock: serializes concurrent first-use loads of the
        # SAME model so it is constructed exactly once.
        self._load_locks: dict[str, threading.Lock] = {}
        # Per-model inference lock: a Llama instance is not safe for
        # concurrent calls, so calls to the same instance are serialized;
        # distinct models can generate in parallel.
        self._inference_locks: dict[str, threading.Lock] = {}

    @property
    def name(self) -> str:
        return "llama_cpp"

    def endpoint(self) -> str | None:
        return ENDPOINT_IN_PROCESS

    @property
    def display_name(self) -> str:
        return "llama.cpp"

    def health_check(self) -> bool:
        """Check if llama-cpp-python is importable."""
        return LLAMA_CPP_AVAILABLE

    def list_models(self) -> list[BackendModelInfo] | None:
        """Scan configured directories for .gguf files.

        ``None`` when no configured directory exists, because nothing was
        scanned; an empty list only after a real scan that found nothing.
        """
        results = []
        seen = set()
        scanned = False
        for d in self._model_dirs:
            if not d.is_dir():
                continue
            scanned = True
            for gguf_path in sorted(d.glob("*.gguf")):
                if gguf_path.name in seen:
                    continue
                seen.add(gguf_path.name)
                info = _parse_gguf_filename(gguf_path)
                info.path = str(gguf_path)
                results.append(info)
        if not scanned:
            logger.debug("llama.cpp list_models: no configured model directory exists, listing unknown")
            return None
        return results

    def model_info(self, model_name: str) -> BackendModelInfo | None:
        """Return info about a specific GGUF model."""
        gguf_path = self._resolve_model_path(model_name)
        if gguf_path is None:
            return None
        info = _parse_gguf_filename(gguf_path)
        info.path = str(gguf_path)
        return info

    def generate(
        self,
        model: str,
        messages: list[dict],
        options: dict | None = None,
        keep_alive: str = "30m",
        think: bool | None = None,
        images: list | None = None,
    ) -> ChatResponse:
        """Non-streaming inference via llama-cpp-python."""
        # Governor admission hook (additive, signature untouched).
        decision = _governor_admission(model, options, self._unsplittable(model))

        # Telemetry start.
        tel = _get_telemetry()
        rid = tel.on_inference_start(model, messages) if tel else ""
        t0 = time.time()

        opts, schema, tools = _split_extras(options)
        temperature = opts.get("temperature", 0.7)

        formatted = _format_messages_for_llama_cpp(messages)

        completion_kwargs: dict[str, Any] = {
            "messages": formatted,
            "temperature": temperature,
            "max_tokens": opts.get("num_predict"),
            "top_p": opts.get("top_p", 0.9),
            "stream": False,
        }
        if schema is not None:
            completion_kwargs["response_format"] = _response_format(schema)
        if tools is not None:
            completion_kwargs["tools"] = tools

        # The model is fetched, loaded or reloaded under its inference lock:
        # no call is running on a model a reload closes.
        with self._lock_for(self._inference_locks, model):
            self._admit_load(model, decision)
            llm = self._get_or_load(model)
            result = llm.create_chat_completion(**completion_kwargs)

        content = ""
        raw_calls = None
        if result and "choices" in result and result["choices"]:
            msg = result["choices"][0].get("message", {})
            content = msg.get("content", "")
            raw_calls = msg.get("tool_calls")

        # Telemetry end.
        if tel and rid:
            tokens_out = len(content.split()) if content else 0
            tokens_in = sum(len(str(m.get("content", "")).split()) for m in messages)
            latency = (time.time() - t0) * 1000.0
            tel.on_inference_end(
                request_id=rid, model=model,
                tokens_in=tokens_in, tokens_out=tokens_out,
                latency_ms=latency,
            )

        return ChatResponse(
            content=content,
            model=model,
            tool_calls=_normalise_tool_calls(raw_calls),
        )

    def stream(
        self,
        model: str,
        messages: list[dict],
        options: dict | None = None,
        keep_alive: str = "30m",
        think: bool | None = None,
        images: list | None = None,
    ) -> Generator[StreamChunk, None, None]:
        """Streaming inference via llama-cpp-python."""
        # Governor admission hook (additive, signature untouched).
        decision = _governor_admission(model, options, self._unsplittable(model))

        # Telemetry start.
        tel = _get_telemetry()
        rid = tel.on_inference_start(model, messages) if tel else ""
        t0 = time.time()
        token_count = 0

        opts, schema, tools = _split_extras(options)
        temperature = opts.get("temperature", 0.7)

        formatted = _format_messages_for_llama_cpp(messages)

        completion_kwargs: dict[str, Any] = {
            "messages": formatted,
            "temperature": temperature,
            "max_tokens": opts.get("num_predict"),
            "top_p": opts.get("top_p", 0.9),
            "stream": True,
        }
        if schema is not None:
            completion_kwargs["response_format"] = _response_format(schema)
        if tools is not None:
            completion_kwargs["tools"] = tools

        with self._lock_for(self._inference_locks, model):
            self._admit_load(model, decision)
            llm = self._get_or_load(model)
            stream_iter = llm.create_chat_completion(**completion_kwargs)

            for chunk in stream_iter:
                delta = {}
                if "choices" in chunk and chunk["choices"]:
                    delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content", "") or ""
                done = False
                if "choices" in chunk and chunk["choices"]:
                    done = chunk["choices"][0].get("finish_reason") is not None

                # Telemetry per-token.
                if content and tel and rid:
                    tel.on_token_generated(rid, count=1)
                    token_count += 1

                yield StreamChunk(
                    content=content,
                    done=done,
                    model=model,
                    extra={"done_reason": chunk["choices"][0]["finish_reason"]} if done else {},
                )

        # Telemetry end.
        if tel and rid:
            tokens_in = sum(len(str(m.get("content", "")).split()) for m in messages)
            latency = (time.time() - t0) * 1000.0
            tel.on_inference_end(
                request_id=rid, model=model,
                tokens_in=tokens_in, tokens_out=token_count,
                latency_ms=latency,
            )

    # -- internal helpers --

    def _unsplittable(self, model_name: str) -> str | None:
        """How this engine names itself to the gate when a split would fail.

        A negative n_gpu_layers puts every layer on the GPU unless the
        admission says how many: a model the governor admits only split
        between the GPU and system RAM, without a layer count, would then
        fail for memory at its load, so the gate refuses it by this name; a
        split that carries a count is loaded with it. A model already held
        loads nothing, and an explicit layer count is the operator's own
        placement; neither is named.
        """
        if self._n_gpu_layers >= 0 or model_name in self._loaded_models:
            return None
        return (
            f"{self.display_name} in process (n_gpu_layers"
            f" {self._n_gpu_layers} puts every layer on the GPU)"
        )

    def _lock_for(
        self, registry: dict[str, threading.Lock], model_name: str
    ) -> threading.Lock:
        """Return the per-model lock from `registry`, creating it once.

        The guard is held only to create-and-register a missing lock
        (microseconds), never during a load or an inference call, so it
        cannot serialize the hot path. Double-checked so a lock is created
        exactly once per model.
        """
        lock = registry.get(model_name)
        if lock is None:
            with self._locks_guard:
                lock = registry.get(model_name)
                if lock is None:
                    lock = threading.Lock()
                    registry[model_name] = lock
        return lock

    def _resolve_model_path(self, model_name: str) -> Path | None:
        """Find a .gguf file by name across configured directories.

        Audit fix: NEVER accepts absolute paths or paths outside
        configured model_dirs.  Previously, an attacker could send
        model='/tmp/evil.gguf' via the API and load arbitrary GGUF files,
        potentially exploiting llama.cpp vulnerabilities or loading
        trojaned models.
        """
        # Reject absolute paths and path traversal
        if os.path.isabs(model_name) or ".." in model_name:
            logger.warning(
                "Rejected model path (absolute or traversal): %s", model_name
            )
            return None

        for d in self._model_dirs:
            candidate = d / model_name
            # Verify resolved path stays within the model directory
            resolved = candidate.resolve()
            dir_resolved = d.resolve()
            if not _is_within_dir(d, candidate):
                logger.warning(
                    "Model path traversal blocked: %s -> %s (outside %s)",
                    model_name, resolved, dir_resolved,
                )
                continue
            if resolved.is_file() and resolved.suffix == ".gguf":
                return resolved
            if not model_name.endswith(".gguf"):
                candidate_gguf = d / f"{model_name}.gguf"
                resolved_gguf = candidate_gguf.resolve()
                if (
                    _is_within_dir(d, candidate_gguf)
                    and resolved_gguf.is_file()
                ):
                    return resolved_gguf
        return None

    def _admit_load(self, model_name: str, decision: Any) -> None:
        """Prepare the load the call's admission grants, before the fetch.

        The next load of the model takes the admission's context (num_ctx)
        and layer count (num_gpu, unless the operator set n_gpu_layers). A
        model held at a shorter context than the admission grants is closed
        and dropped first, so the fetch loads it again at the longer one and
        the two never hold memory together. The callers hold the model's
        inference lock: no call runs on a model this closes. No admission,
        or one the held model already serves, changes nothing.
        """
        if decision is None:
            return
        cached = self._loaded_models.get(model_name)
        if cached is not None:
            if not self._reload_wanted(model_name, decision):
                return
            held = self._held_ctx.pop(model_name, None)
            self._loaded_models.pop(model_name, None)
            logger.info(
                "Reloading %s: held at %s tokens, admitted at %s",
                model_name,
                held,
                _admitted_ctx(decision),
            )
            _close_model(cached)
        self._load_plans[model_name] = (
            _admitted_ctx(decision) or self._n_ctx,
            self._layers_for(decision),
            *_in_process_threads(_admitted_threads(decision)),
        )

    def _get_or_load(self, model_name: str) -> Any:
        """Get a cached model or load it from disk.

        Thread safety (IB-02): the fast path returns an already-loaded
        model without taking any contended lock, so inference on a loaded
        model is never blocked by an unrelated load. A first use acquires
        a per-model load lock and re-checks the cache (double-checked
        locking), so the model is constructed exactly once even under
        concurrent first use -- no double GGUF load, no race on the
        _loaded_models dict. A load takes the context and layer count
        _admit_load prepared for it, else the configured ones.
        """
        if not LLAMA_CPP_AVAILABLE:
            raise RuntimeError(
                "llama-cpp-python is not installed "
                "(pip install llama-cpp-python)"
            )

        # Fast path: dict.get is atomic under the GIL; no lock for a hit.
        cached = self._loaded_models.get(model_name)
        if cached is not None:
            return cached

        # Slow path: serialize loads of THIS model so it loads exactly once.
        with self._lock_for(self._load_locks, model_name):
            cached = self._loaded_models.get(model_name)
            if cached is not None:
                return cached
            n_ctx, n_gpu_layers, threads, threads_batch = self._load_plans.pop(
                model_name, (self._n_ctx, self._n_gpu_layers, None, None)
            )

            gguf_path = self._resolve_model_path(model_name)
            if gguf_path is None:
                raise FileNotFoundError(
                    f"GGUF model not found: {model_name}. "
                    f"Searched directories: {[str(d) for d in self._model_dirs]}"
                )

            # The path is now proven to sit inside a configured model
            # directory. Nothing has yet proven the bytes are the bytes we
            # pinned, and they are about to be parsed by native code, so the
            # integrity gate runs here: after containment, before the load.
            #
            # This is the ONLY backend wired to the gate. model_provenance
            # PROVENANCE_GATED_BACKENDS records that fact, and the escalation
            # preflight keys off it. If the gate is added to another backend,
            # that set must gain its name, or a fortress will escalate into a
            # brick the preflight no longer sees.
            _provenance_guard(gguf_path)

            logger.info("Loading GGUF model: %s", gguf_path)
            start = time.time()

            kwargs: dict[str, Any] = {
                "model_path": str(gguf_path),
                "n_ctx": n_ctx,
                "n_gpu_layers": n_gpu_layers,
                "verbose": False,
            }
            # The operator's counts, else the admission's: the tokens on
            # n_threads, the prompt on n_threads_batch, which follows the
            # operator's n_threads when only that is named (llama.cpp's own
            # rule). Neither named nor planned: the library's defaults.
            n_threads = self._n_threads if self._n_threads is not None else threads
            if self._n_threads_batch is not None:
                n_threads_batch = self._n_threads_batch
            elif self._n_threads is not None:
                n_threads_batch = self._n_threads
            else:
                n_threads_batch = threads_batch
            if n_threads is not None:
                kwargs["n_threads"] = n_threads
            if n_threads_batch is not None:
                kwargs["n_threads_batch"] = n_threads_batch
            # Perf knobs: flash attention is a plain boolean; the
            # KV-cache type names resolve against the installed
            # llama-cpp-python's GGML_TYPE_* constants. Fail-open: an
            # unresolvable name is skipped with a warning, never blocking
            # the load (the unquantized default then applies).
            if self._flash_attn:
                kwargs["flash_attn"] = True
            for knob, value in (("type_k", self._type_k),
                                ("type_v", self._type_v)):
                if not value:
                    continue
                resolved = _resolve_ggml_kv_type(value)
                if resolved is None:
                    logger.warning(
                        "KV cache type %r for %s not exposed by "
                        "llama-cpp-python; using the default",
                        value,
                        knob,
                    )
                else:
                    kwargs[knob] = resolved

            # Optional, off-by-default process-wide rlimits,
            # applied at most once per process BEFORE the first in-process
            # load (resource_governor.yaml, rlimits.enabled). Caveat: the
            # limits cap the ENTIRE process, not this backend alone (why
            # the knob is off by default). Fail-open: an absent module or
            # a raising applier never blocks the load.
            try:
                from opti_oignon.resource_governor import (
                    apply_llamacpp_rlimits,
                )

                apply_llamacpp_rlimits()
            except Exception:
                logger.debug("rlimit hook unavailable; load continues")

            llm = _LlamaCpp(**kwargs)
            elapsed = time.time() - start
            logger.info(
                "GGUF model loaded in %.1fs: %s", elapsed, gguf_path.name
            )

            self._loaded_models[model_name] = llm
            self._held_ctx[model_name] = n_ctx
            return llm

    def _reload_wanted(self, model_name: str, decision: Any) -> bool:
        """The admission grants the held model more context than it was
        loaded with, on the GPU alone.

        A split never reloads a held model: the governor does not see what
        this backend holds (its loaded view reports no size), so a split it
        prices for a held model counts the model's own memory against it and
        would reload it with fewer layers than the card holds once freed. A
        whole admission fits even with that memory counted. A held model
        whose context this backend never saw is served as held.
        """
        wanted = _admitted_ctx(decision)
        held = self._held_ctx.get(model_name)
        if wanted is None or held is None or held >= wanted:
            return False
        return not getattr(decision, "partial_offload", False)

    def _layers_for(self, decision: Any) -> int:
        """The layers a load puts on the GPU: the operator's explicit count,
        which a split's own count can only lower (the split was priced at
        the admitted context, which may be longer than the one the count was
        chosen for), else the admission's, else every layer (-1)."""
        layers = _admitted_layers(decision)
        if self._n_gpu_layers >= 0:
            if layers is not None and getattr(decision, "partial_offload", False):
                return min(self._n_gpu_layers, layers)
            return self._n_gpu_layers
        return layers if layers is not None else self._n_gpu_layers

    def unload_model(self, model_name: str) -> bool:
        """Unload a model from memory.

        pop-based removal -- the previous
        ``in``-then-``del`` was a TOCTOU that could raise ``KeyError``
        under concurrent unload of the same name.
        """
        unloaded = self._loaded_models.pop(model_name, None) is not None
        self._held_ctx.pop(model_name, None)
        if unloaded:
            logger.info("Unloaded GGUF model: %s", model_name)
        return unloaded

    def unload_all(self) -> int:
        """Unload all cached models.

        pop-based drain over a key snapshot, so a
        concurrent unload of one name cannot raise and the count reflects
        what this call actually removed.
        """
        count = 0
        for name in list(self._loaded_models.keys()):
            self._held_ctx.pop(name, None)
            if self._loaded_models.pop(name, None) is not None:
                count += 1
        logger.info("Unloaded %d model(s)", count)
        return count

    def loaded_models(self) -> list[BackendLoadedModel] | None:
        """The in-process set: a known answer, empty when nothing is loaded.

        VRAM size and expiry are not observed by this backend, so they stay
        ``None`` rather than a zero that would read as measured. The context
        is the one each model was loaded with, None when this backend did not
        load it.
        """
        return [
            BackendLoadedModel(
                name=name,
                backend=self.name,
                context_length=self._held_ctx.get(name),
            )
            for name in list(self._loaded_models.keys())
        ]


# ---------------------------------------------------------------------------
# llama-server backend: the external-process seam
# ---------------------------------------------------------------------------

def _server_reported(body: Any) -> dict:
    """What one chunk of a llama-server stream reports of its answer, in the names the Ollama head's last chunk gives
    them: the whole prompt, its cached prefix included as Ollama counts it (``prompt_eval_count``: the timings'
    cached and evaluated tokens together, else the usage's prompt tokens), the tokens it generated (``eval_count``,
    from its timings, else its usage), the time each took in nanoseconds, and why it stopped (``done_reason``, its
    finish reason as it says it). A count that is no whole number, a time that is no finite number and a reason
    that is no plain word are left out, never defaulted; a prompt the timings count only in part is not counted."""
    out: dict[str, Any] = {}
    if not isinstance(body, dict):
        return out
    timings = body.get("timings") if isinstance(body.get("timings"), dict) else {}
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}

    def whole(value: Any) -> bool:
        return type(value) is int and value >= 0

    cached, evaluated = timings.get("cache_n"), timings.get("prompt_n")
    if whole(cached) and whole(evaluated):
        out["prompt_eval_count"] = cached + evaluated
    elif whole(usage.get("prompt_tokens")):
        out["prompt_eval_count"] = usage["prompt_tokens"]
    for value in (timings.get("predicted_n"), usage.get("completion_tokens")):
        if whole(value):
            out["eval_count"] = value
            break
    for key, field in (("prompt_eval_duration", "prompt_ms"), ("eval_duration", "predicted_ms")):
        value = timings.get(field)
        if type(value) in (int, float) and math.isfinite(value) and value >= 0:
            out[key] = int(round(value * 1_000_000))
    choices = body.get("choices")
    first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    reason = first.get("finish_reason")
    if isinstance(reason, str) and reason.isascii() and reason.replace("_", "").isalnum():
        out["done_reason"] = reason
    return out


def _openai_messages(messages: list[dict]) -> list[dict]:
    """``messages`` as an OpenAI-compatible server reads them: a call an assistant made carries an id, its type and its
    arguments as text, and the result that follows names the call. Every other message is handed on as it is."""
    out: list[dict] = []
    waiting: deque[str] = deque()
    made = 0
    for message in messages:
        calls = message.get("tool_calls")
        if message.get("role") == "assistant" and calls:
            waiting.clear()
            said = []
            for call in calls:
                function = call.get("function") or {}
                arguments = function.get("arguments")
                made += 1
                waiting.append(str(call.get("id") or f"call_{made}"))
                said.append({"id": waiting[-1], "type": "function", "function": {
                    "name": function.get("name", ""),
                    "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments or {}, ensure_ascii=False)}})
            out.append({**message, "tool_calls": said})
        elif message.get("role") == "tool" and "tool_call_id" not in message and waiting:
            out.append({**message, "tool_call_id": waiting.popleft()})
        else:
            out.append(message)
    return out


def _server_words(exc: urllib.error.HTTPError) -> str:
    """The server's own words for a request it refuses, else the status it answered."""
    try:
        said = json.loads(exc.read(20_000)).get("error")
        words = said.get("message") if isinstance(said, dict) else said
    except Exception:  # noqa: BLE001 - a refusal without words is its status
        words = None
    return str(words)[:300] if words else f"HTTP {exc.code}"


class LlamaServerBackend(InferenceBackend):
    """Backend speaking to an EXTERNAL llama-server over HTTP.

    This is the process-isolated counterpart to LlamaCppBackend: the
    server runs outside the Opti-Oignon process (an inference OOM can
    never take the API down), carries the llama.cpp performance surface
    this codebase cannot reach in-process (speculative decoding via the
    --draft-* flags, MTP self-drafting models, KV-cache quantization,
    flash attention), and is consumed here through the server's
    OpenAI-compatible endpoints using only the stdlib.

    Launching the server is deliberately NOT this class's job (its
    subclass in gguf_server.py does it, for the GGUF files of this
    machine): the argv
    is built by speculative_decoding.build_llama_server_command and the
    process lifecycle is host-side, the same
    external_advisory posture as the governor's ollama_limits. Every
    method degrades honestly when the server is unreachable: health is
    False, listings are empty, lookups are None, and generation raises
    RuntimeError -- never a silent fallback to another engine.
    """

    def goes_on(self) -> bool:
        return True

    def __init__(
        self,
        host: str = "http://127.0.0.1:8080",
        timeout_s: float = 5.0,
    ):
        self._host = host.rstrip("/")
        self._timeout_s = max(0.05, float(timeout_s))

    @property
    def name(self) -> str:
        return "llama_server"

    def endpoint(self) -> str | None:
        return self._host

    # The file the server says it serves, kept SERVED_TTL_S seconds: a request asks ``/props`` at most that often (the
    # window a file swapped behind the server may still be served for, said in SECURITY.md).
    SERVED_TTL_S = 5.0

    def served_path(self) -> str | None:
        """The model file the server says it serves (``/props`` -> ``model_path``); None when it names none or cannot
        be asked."""
        try:
            data = self._request("/props")
        except Exception as exc:  # noqa: BLE001 - a server that does not answer names no file
            logger.debug("llama-server /props failed, no file named: %s", type(exc).__name__)
            return None
        path = data.get("model_path") if isinstance(data, dict) else None
        return path if isinstance(path, str) and path else None

    def served_adapters(self) -> list | None:
        """The adapters (LoRA) the server applies (``/lora-adapters``): a list, empty when none; None when it cannot
        say (an older server, an error)."""
        try:
            data = self._request("/lora-adapters")
        except Exception as exc:  # noqa: BLE001 - a server that cannot say is taken for one with none
            logger.debug("llama-server /lora-adapters failed: %s", type(exc).__name__)
            return None
        return data if isinstance(data, list) else None

    def _served_path(self) -> str | None:
        """``served_path`` kept SERVED_TTL_S seconds."""
        import time as _time

        now = _time.monotonic()
        held = getattr(self, "_served", None)
        if held is not None and now - held[1] < self.SERVED_TTL_S:
            return held[0]
        path = self.served_path()
        self._served = (path, now)
        return path

    def _served_adapters(self) -> list | None:
        """``served_adapters`` kept SERVED_TTL_S seconds."""
        import time as _time

        now = _time.monotonic()
        held = getattr(self, "_adapters", None)
        if held is not None and now - held[1] < self.SERVED_TTL_S:
            return held[0]
        adapters = self.served_adapters()
        self._adapters = (adapters, now)
        return adapters

    def _provenance_gate(self, model: str) -> None:
        """The served file's provenance, checked before a request leaves (MP-01, 259): the file the server says it
        serves against the GGUF pins of the sealed manifest; refused under enforcement (Bulbe always), observed in
        Daily. The caller applies the host rule first (``_bulbe_gate``); a provenance module that cannot be imported
        refuses whenever the mode enforces."""
        try:
            from opti_oignon import model_provenance as _provenance
        except Exception as exc:
            if _live_mode() != "daily":
                raise RuntimeError(
                    "Model provenance verification is unavailable and the current security mode enforces it; "
                    f"refusing to send a request for {model}") from exc
            logger.warning("Model provenance unavailable; the request for %s continues unverified: %s", model, exc)
            return
        # One mode per request, read by this module's reader, as the host rule reads it. A server off this machine
        # names a file of its own: none is opened here for it (not served, said).
        if not _is_on_this_machine(self._host):
            _provenance.guard_served(None, mode=_live_mode())
            return
        _provenance.guard_served(self._served_path, adapters=self._served_adapters, mode=_live_mode())

    def _bulbe_gate(self) -> None:
        """Refuse by name, before anything is built, a request Bulbe mode keeps on the machine."""
        refusal = _bulbe_refusal_for("llama-server", self.endpoint(), " (set in backends.yaml)")
        if refusal:
            raise RuntimeError(refusal)

    @property
    def display_name(self) -> str:
        return "llama.cpp server"

    # -- transport ---------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        """What every request carries beside its own headers: nothing, unless the server was given a key."""
        return {}

    def _more(self, model: str, options: dict | None, think: bool | None) -> dict:
        """What a request says beyond the keys ``_payload`` forwards: nothing, for a server started elsewhere."""
        return {}

    def _payload(self, model: str, messages: list[dict], options: dict | None, schema: dict | None, tools: list | None,
                 think: bool | None) -> dict[str, Any]:
        """One chat request, the same for a whole answer and for a streamed one."""
        payload: dict[str, Any] = {"model": model, "messages": _openai_messages(messages)}
        if schema is not None:
            payload["response_format"] = _response_format(schema)
        if tools is not None:
            payload["tools"] = tools
        # ``cache_prompt`` is the server's prompt-KV reuse switch and
        # ``id_slot`` names the slot whose cache is reused: both are
        # forwarded verbatim when the caller sets them, never invented.
        # Choosing the slot is a policy the caller owns, not this seam.
        for key in ("temperature", "top_p", "max_tokens", "cache_prompt", "id_slot"):
            if options and key in options:
                payload[key] = options[key]
        payload.update(self._more(model, options, think))
        return payload

    def _request(
        self,
        path: str,
        payload: dict | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """One guarded HTTP round trip; raises RuntimeError when the
        server is unreachable, answers a non-JSON body, or is off the
        machine in Bulbe mode."""
        self._bulbe_gate()
        url = f"{self._host}{path}"
        data = None
        headers = {"Accept": "application/json", **self._headers()}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(
                req, timeout=timeout_s or self._timeout_s
            ) as resp:
                body = resp.read()
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise RuntimeError(
                f"llama-server unreachable at {self._host}: {exc}"
            ) from exc
        try:
            return json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise RuntimeError(
                f"llama-server returned a non-JSON body from {path}"
            ) from exc

    # -- ABC surface --------------------------------------------------------

    def health_check(self) -> bool:
        try:
            self._request("/health")
            return True
        except RuntimeError:
            return False

    def list_models(self) -> list[BackendModelInfo] | None:
        """The server's listing; ``None`` when it could not be read."""
        try:
            data = self._request("/v1/models")
        except RuntimeError as exc:
            logger.debug("llama-server list_models failed, listing unknown: %s", exc)
            return None
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            logger.debug("llama-server list_models: the body carries no listing, listing unknown")
            return None
        out: list[BackendModelInfo] = []
        for item in items:
            if isinstance(item, dict) and item.get("id"):
                out.append(
                    BackendModelInfo(
                        name=str(item["id"]),
                        backend=self.name,
                        path=str(item.get("id")),
                    )
                )
        return out

    def model_info(self, model_name: str) -> BackendModelInfo | None:
        for info in self.list_models() or []:
            if info.name == model_name:
                return info
        return None

    def slots(self) -> list[dict]:
        """The server's slot listing, read-only.

        A plain GET on the slots endpoint parsed as JSON; an unreachable
        server or a non-list body answers an empty list. Observability
        may degrade to silence, never to an exception -- the generation
        paths keep their own contract of raising instead.
        """
        try:
            data = self._request("/slots")
        except RuntimeError:
            return []
        return data if isinstance(data, list) else []

    def loaded_models(self) -> list[BackendLoadedModel] | None:
        """Unknown, by name: the slot listing does not say which model is
        resident and the model listing says what is served, not what is
        loaded. A reachable server still answers ``None`` here, not ``[]``.
        """
        return None

    def generate(
        self,
        model: str,
        messages: list[dict] | None = None,
        options: dict | None = None,
        keep_alive: str = "30m",
        think: bool | None = None,
        images: list | None = None,
        prompt: str | None = None,
    ) -> ChatResponse:
        """Non-streaming chat through /v1/chat/completions.

        ``keep_alive`` and ``images`` ride the unified signature but are
        Ollama-side concepts; the server ignores them. ``prompt`` is a
        convenience wrapper for a single user message.
        """
        msgs = list(messages or [])
        if prompt is not None:
            msgs.append({"role": "user", "content": str(prompt)})
        engine_options, schema, tools = _split_extras(options)
        engine_options, timeout = _pop_timeout(engine_options)
        # A request Bulbe keeps on the machine, or for a file not verified
        # under enforcement, is refused before the governor is asked for
        # room it will never use: the host first, then the served file.
        self._bulbe_gate()
        self._provenance_gate(model)
        # Admission before anything leaves. A refusal that arrives after the
        # request has gone to the server is a log line, not a refusal.
        _governor_admission(model, options)
        options = engine_options
        payload = {**self._payload(model, msgs, options, schema, tools, think), "stream": False}
        start = time.time()
        data = self._request(
            "/v1/chat/completions", payload,
            timeout_s=timeout if timeout is not None else max(self._timeout_s, 30.0),
        )
        choices = data.get("choices") if isinstance(data, dict) else None
        content = ""
        raw_calls = None
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            content = str(message.get("content") or "")
            raw_calls = message.get("tool_calls")
        calls = _normalise_tool_calls(raw_calls)
        # What the server reports of the answer, in the names the Ollama head gives them, as its stream's last
        # chunk says it: an answer that used all its room is seen on either engine.
        reported = {"backend": self.name, **_server_reported(data)}
        if calls:
            reported["tool_calls"] = len(calls)
        return ChatResponse(
            content=content,
            model=str(data.get("model", model)) if isinstance(data, dict) else model,
            done=True,
            total_duration=int((time.time() - start) * 1e9),
            extra=reported,
            tool_calls=calls,
        )

    def stream(
        self,
        model: str,
        messages: list[dict] | None = None,
        options: dict | None = None,
        keep_alive: str = "30m",
        think: bool | None = None,
        images: list | None = None,
    ) -> Generator[StreamChunk, None, None]:
        """Streaming chat through the server's SSE channel.

        The last chunk's ``extra`` is what the server reported of the answer
        (``_server_reported``): the request is the same whatever it reports.
        An error the server reports mid-stream, as an ``error:`` line or as a
        chunk naming one, raises; so does a stream that ends with neither
        its end marker nor a reason it stopped: a cut answer is never told
        as a whole one.
        """
        engine_options, schema, tools = _split_extras(options)
        engine_options, timeout = _pop_timeout(engine_options)
        self._bulbe_gate()
        self._provenance_gate(model)
        # Same gate as the whole-answer head, and for the same reason. A
        # generator body runs at first iteration, so the caller's first
        # ``next`` is where admission is decided.
        _governor_admission(model, options)
        options = engine_options
        payload = {**self._payload(model, list(messages or []), options, schema, tools, think), "stream": True}
        url = f"{self._host}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                **self._headers(),
            },
        )
        try:
            resp = urllib.request.urlopen(
                req, timeout=timeout if timeout is not None else self._timeout_s
            )
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"llama-server refused the request: {_server_words(exc)}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise RuntimeError(
                f"llama-server unreachable at {self._host}: {exc}"
            ) from exc
        # What the server reports of its answer -- its counts, its times, why
        # it stopped -- rides the last chunk, as the Ollama head's does; an
        # earlier chunk carries none.
        reported: dict[str, Any] = {}
        # The tool calls the deltas streamed, by their index: the last chunk
        # says how many the model called.
        called: set = set()
        with resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("error:"):
                    raise RuntimeError("llama-server reported an error mid-stream")
                if not line.startswith("data:"):
                    continue
                chunk_body = line[len("data:"):].strip()
                if chunk_body == "[DONE]":
                    yield StreamChunk(done=True, model=model, extra=dict(reported))
                    return
                try:
                    data = json.loads(chunk_body)
                except ValueError:
                    continue
                if isinstance(data, dict) and data.get("error") is not None:
                    raise RuntimeError("llama-server reported an error mid-stream")
                reported.update(_server_reported(data))
                choices = data.get("choices") or []
                delta = (
                    choices[0].get("delta", {})
                    if choices and isinstance(choices[0], dict)
                    else {}
                )
                streamed = delta.get("tool_calls") if isinstance(delta, dict) else None
                if isinstance(streamed, list):
                    called.update(call["index"] if isinstance(call.get("index"), int) else place
                                  for place, call in enumerate(streamed) if isinstance(call, dict))
                    if called:
                        reported["tool_calls"] = len(called)
                content = str(delta.get("content") or "")
                thinking = str(delta.get("reasoning_content") or "")
                if content or thinking:
                    yield StreamChunk(content=content, thinking=thinking, model=model)
        # No end marker: the answer is whole only when the server said why it
        # stopped.
        if "done_reason" not in reported:
            raise RuntimeError("llama-server's stream ended before its last chunk")
        yield StreamChunk(done=True, model=model, extra=dict(reported))


# ---------------------------------------------------------------------------
# Backend registry (singleton)
# ---------------------------------------------------------------------------

# How long, in seconds, another engine serves a model whose own cannot run it, before that one is asked again.
PASSED_OVER_S = 30.0


class BackendRegistry:
    """Manages available inference backends and active backend selection.

    Singleton pattern: use get_backend_registry() to obtain the instance.
    """

    def __init__(self):
        self._backends: dict[str, InferenceBackend] = {}
        self._active_name: str | None = None
        self._lock = threading.Lock()
        # BR: model -> backend name, for resolve_backend (positive resolutions
        # only; cleared whenever the backend set changes).
        self._route_cache: dict[str, str] = {}
        # Until when the engine a model was given to is left passed over, having failed for it.
        self._passed_over: dict[str, float] = {}
        # Model name or pattern -> backend name (backends.yaml, per_model_overrides).
        self.overrides: dict[str, str] = {}

    def register(self, backend: InferenceBackend) -> None:
        """Register a backend."""
        with self._lock:
            self._backends[backend.name] = backend
            self._route_cache.clear()
            logger.info("Registered inference backend: %s", backend.display_name)

    def unregister(self, name: str) -> bool:
        """Remove a backend from the registry."""
        with self._lock:
            if name in self._backends:
                if self._active_name == name:
                    self._active_name = None
                del self._backends[name]
                self._route_cache.clear()
                return True
            return False

    def get(self, name: str) -> InferenceBackend | None:
        """Get a backend by name."""
        return self._backends.get(name)

    def backends(self) -> list[InferenceBackend]:
        """Snapshot of the registered backend objects.

        Taken under the lock so callers (the emergency-stop unload step)
        iterate a stable list while registration may happen concurrently.
        """
        with self._lock:
            return list(self._backends.values())

    @property
    def active(self) -> InferenceBackend | None:
        """Return the currently active backend."""
        if self._active_name:
            return self._backends.get(self._active_name)
        for b in self._backends.values():
            try:
                if b.health_check():
                    return b
            except Exception:
                continue
        return None

    @property
    def active_name(self) -> str | None:
        """Return the name of the active backend."""
        return self._active_name

    def activate(self, name: str) -> bool:
        """Set the active backend by name."""
        if name not in self._backends:
            logger.warning("Cannot activate unknown backend: %s", name)
            return False
        with self._lock:
            self._active_name = name
            logger.info("Active inference backend: %s", name)
            return True

    def cached_backend(self, model: str) -> InferenceBackend | None:
        """The backend ``resolve_backend`` last chose for ``model``, from its cache alone.

        No health check and no ``model_info`` probe: a reader that must not
        call an engine on its own hot path -- the resource governor's
        admission -- gets the funnels' last resolution, or None before the
        first one.
        """
        with self._lock:
            name = self._route_cache.get(model)
            return self._backends.get(name) if name is not None else None

    def _named_for(self, model: str) -> list[str]:
        """The engines ``per_model_overrides`` names for ``model``: by its name first, one with no tag being Ollama's
        ``:latest``, then by each pattern it answers to, in their order."""
        whole = ollama_name(model)
        found = [engine for key, engine in self.overrides.items() if key == model]
        found += [engine for key, engine in self.overrides.items() if ollama_name(key) == whole]
        found += [engine for key, engine in self.overrides.items()
                  if fnmatch.fnmatchcase(model, key) or fnmatch.fnmatchcase(whole, key)]
        return list(dict.fromkeys(found))

    def named_backend(self, model: str) -> InferenceBackend | None:
        """The first engine ``per_model_overrides`` names for ``model`` that can run it: one that is not there, does not
        answer or does not know the model is passed over. None when none can."""
        names = self._named_for(model)
        for name in names:
            backend = self._backends.get(name)
            try:
                if backend is not None and backend.health_check() and backend.model_info(model) is not None:
                    return backend
            except Exception as exc:  # noqa: BLE001 - an engine that fails is one that does not answer
                logger.debug("%s failed for %s: %s", name, model, exc)
        if names:
            logger.warning("per_model_overrides gives %s to %s, which cannot run it: the choice is left to the others",
                           model, ", ".join(names))
        return None

    def _still_runs(self, backend: InferenceBackend, model: str) -> bool:
        """Whether the engine last chosen for ``model`` still can: it answers, and a model of Ollama's lent to an
        engine that runs files is still one it can run."""
        try:
            return bool(backend.health_check()) and (
                getattr(backend, "RUNS_FILES", False) is not True or not self._named_for(model)
                or backend.model_info(model) is not None)
        except Exception:  # noqa: BLE001 - an engine that fails is one that does not answer
            return False

    def resolve_backend(self, model: str) -> InferenceBackend | None:
        """Select the backend that should serve ``model`` (BR, per-model routing).

        Health-gated probe of each registered backend's ``model_info(model)``: a
        backend that recognises the model is a candidate. The active backend is
        preferred when it is itself a candidate (stability -- no needless
        switch); otherwise the first healthy recogniser is returned. When no
        backend recognises the model the active backend is returned, so a
        single-backend deployment behaves exactly as before (backward
        compatible). Returns None only when there is no usable backend at all,
        matching ``active`` -- and a caller that receives None refuses the
        request by name. Nothing falls through to the client behind the
        registry's back; the executor used to, and the path it took could
        only run in a state where the client was absent too.

        Resolutions are cached (model -> backend name); the whole cache is
        cleared on register/unregister (a topology change), a cache hit is
        re-``health_check``ed so a backend that died since caching is never
        served, and only positive resolutions are cached (an unrecognised model
        is not pinned to the fallback -- a later pull may make a backend
        recognise it). ``model_info`` may hit the network for Ollama or the
        filesystem for llama.cpp, so the cache removes that cost on the hot path.
        In Bulbe an Ollama or llama-server backend whose endpoint is off the
        machine, or unknown, fails ``health_check`` and is never resolved.
        """
        cached_name = self._route_cache.get(model)
        if cached_name is not None and time.monotonic() < self._passed_over.get(model, float("inf")):
            cached = self._backends.get(cached_name)
            if cached is not None and self._still_runs(cached, model):
                return cached
        self._route_cache.pop(model, None)
        self._passed_over.pop(model, None)
        named = self.named_backend(model)
        if named is not None:
            self._route_cache[model] = named.name
            return named
        active = self.active
        candidates: list[InferenceBackend] = []
        for backend in self.backends():
            try:
                if not backend.health_check():
                    continue
                if backend.model_info(model) is not None:
                    candidates.append(backend)
            except Exception:
                continue
        if not candidates:
            return active
        if active is not None and any(active is c for c in candidates):
            chosen = active
        else:
            # A GGUF file both llama.cpp engines know runs in a process of its
            # own: a load that fails there leaves the application up.
            chosen = next((c for c in candidates if getattr(c, "RUNS_FILES", False) is True), candidates[0])
        if self._named_for(model):
            # The engine named for it may answer later: it is asked again after a while.
            self._passed_over[model] = time.monotonic() + PASSED_OVER_S
        self._route_cache[model] = chosen.name
        return chosen

    def list_backends(self) -> list[dict]:
        """Return status of all registered backends."""
        result = []
        for b in self._backends.values():
            healthy = False
            try:
                healthy = b.health_check()
            except Exception:
                pass
            # An unknown listing is an unknown count, never zero: a healthy
            # backend that could not list says so with None on the wire.
            model_count: int | None = 0
            if healthy:
                listed = b.list_models()
                model_count = None if listed is None else len(listed)
            result.append({
                "name": b.name,
                "display_name": b.display_name,
                "healthy": healthy,
                "active": b.name == self._active_name,
                "model_count": model_count,
            })
        return result

    def all_models(self) -> list[BackendModelInfo]:
        """List models from all healthy backends.

        A backend whose listing is unknown contributes nothing and hides
        nothing else; the aggregate is what could be read.
        """
        models = []
        for b in self._backends.values():
            try:
                if b.health_check():
                    listed = b.list_models()
                    if listed is None:
                        logger.debug("Backend %s could not list its models; skipped in the aggregate", b.name)
                        continue
                    models.extend(listed)
            except Exception:
                continue
        return models


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_registry_instance: BackendRegistry | None = None
_registry_lock = threading.Lock()


# How the chat model this machine names for its librarian is read (block 284b): handed in by the surface that loads
# the onion (the executor hands ``memory.librarian.machine_chat_model``), so the memory's other background passes ask
# it without importing the onion; nothing handed in, none.
_MACHINE_CHAT_MODEL: list = [None]


def set_machine_chat_model(reader) -> None:
    """Hand in how the machine's chat model is read: a callable answering ``(model, num_ctx, keep_alive)`` or None."""
    _MACHINE_CHAT_MODEL[0] = reader if callable(reader) else None


def machine_chat_model() -> tuple | None:
    """``(model, num_ctx, keep_alive)``: the chat model this machine names for its librarian, as the reader handed in
    reads it; None when none was handed in, when it names none, or when it fails. Never raises."""
    reader = _MACHINE_CHAT_MODEL[0]
    if reader is None:
        return None
    try:
        found = reader()
    except Exception as exc:  # noqa: BLE001 - a reader that fails names no model
        logger.debug("the machine's chat model could not be read: %s", exc)
        return None
    if isinstance(found, tuple) and len(found) == 3 and isinstance(found[0], str) and found[0]:
        return found
    return None


def get_backend_registry() -> BackendRegistry:
    """Return the global BackendRegistry singleton.

    On first call, registers OllamaBackend and (if available)
    LlamaCppBackend with default settings. Configuration from
    backends.yaml is applied by init_backends_from_config().
    """
    global _registry_instance
    if _registry_instance is not None:
        return _registry_instance

    with _registry_lock:
        if _registry_instance is not None:
            return _registry_instance

        registry = BackendRegistry()

        # Always register Ollama backend
        if OLLAMA_AVAILABLE:
            registry.register(OllamaBackend())
            registry.activate("ollama")

        # Register llama.cpp backend if available
        if LLAMA_CPP_AVAILABLE:
            registry.register(LlamaCppBackend())
            if not OLLAMA_AVAILABLE:
                registry.activate("llama_cpp")

        _registry_instance = registry
        return _registry_instance


def init_backends_from_config(config_path: str | None = None) -> BackendRegistry:
    """Initialize backends from backends.yaml configuration.

    Loads configuration and applies settings to the registry.
    Called during application startup.
    """
    registry = get_backend_registry()

    cfg = _load_backend_config(config_path)
    if not cfg:
        return registry

    # Apply Ollama settings
    ollama_cfg = cfg.get("ollama", {})
    if ollama_cfg and OLLAMA_AVAILABLE:
        ollama_backend = registry.get("ollama")
        if ollama_backend and isinstance(ollama_backend, OllamaBackend):
            # Absent host: the client resolves its own, as it did before the
            # file's host was read at all.
            ollama_backend._host = ollama_cfg.get("host") or None
            timeout = ollama_cfg.get("timeout")
            if timeout is None:
                ollama_backend._connect_timeout = None
            elif isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and timeout > 0:
                ollama_backend._connect_timeout = float(timeout)
            else:
                ollama_backend._connect_timeout = None
                logger.warning(
                    "backends.yaml ollama.timeout %r is not a positive number of seconds: "
                    "the connection is left unbounded", timeout,
                )
            ollama_backend._num_batch = _read_num_batch(ollama_cfg.get("num_batch"))

    # Which engine runs which model, whatever the default one is.
    named = cfg.get("per_model_overrides")
    registry.overrides = {str(k): str(v) for k, v in named.items()} if isinstance(named, dict) else {}

    # Apply llama.cpp settings
    llama_cfg = cfg.get("llama_cpp", {})
    if llama_cfg:
        model_dirs = llama_cfg.get("model_dirs", [])
        n_ctx = llama_cfg.get("n_ctx", 4096)
        n_gpu_layers = llama_cfg.get("n_gpu_layers", -1)
        n_threads = llama_cfg.get("n_threads")
        n_threads_batch = llama_cfg.get("n_threads_batch")
        # Perf knobs (inert when absent).
        flash_attn = bool(llama_cfg.get("flash_attn", False))
        type_k = llama_cfg.get("type_k")
        type_v = llama_cfg.get("type_v")

        if LLAMA_CPP_AVAILABLE:
            llama_backend = LlamaCppBackend(
                model_dirs=model_dirs,
                n_ctx=n_ctx,
                n_gpu_layers=n_gpu_layers,
                n_threads=n_threads,
                flash_attn=flash_attn,
                type_k=type_k,
                type_v=type_v,
                n_threads_batch=n_threads_batch,
            )
            registry.register(llama_backend)
        elif model_dirs:
            logger.info(
                "llama-cpp-python not installed; GGUF model directories "
                "configured but llama.cpp backend unavailable"
            )

    # Register the llama-server seam when configured. Registration is config
    # presence, not reachability -- availability is the backend's
    # health_check, asked at use time. With ``start`` the backend starts the
    # server itself, on the GGUF file a request names (gguf_server.py);
    # without it the process is launched host-side.
    server_cfg = cfg.get("llama_server", {})
    if isinstance(server_cfg, dict) and server_cfg:
        at = {
            "host": str(server_cfg.get("host", "http://127.0.0.1:8080")),
            "timeout_s": float(server_cfg.get("timeout_s", 5.0) or 5.0),
        }
        if server_cfg.get("start") is True:
            from . import model_shelf
            from .gguf_server import GgufServerBackend

            runs, more = GgufServerBackend, {}
            if server_cfg.get("engine") == "oo":
                from .own_engine import OwnEngineBackend, own_libraries, own_program

                if own_program() is not None and own_libraries(server_cfg.get("libraries")) is not None:
                    runs, more = OwnEngineBackend, {name: server_cfg.get(name) for name in ("libraries", "threads", "cards")}
                else:
                    logger.warning("The application's own engine is not there: run scripts/build_oo_engine.sh. "
                                   "GGUF files are run with llama-server until then")
            registry.register(runs(
                **at, **more, model_dirs=(llama_cfg or {}).get("model_dirs") or [], binary=server_cfg.get("binary") or None,
                n_ctx=int(server_cfg.get("n_ctx") or 8192), idle_minutes=float(server_cfg.get("idle_minutes", 30)),
                ahead=server_cfg.get("write_ahead", True) is True,
                lent=[name for name, engine in registry.overrides.items() if engine == "llama_server"
                      and not name.endswith(".gguf")],
                lender=registry.get("ollama"), shelf=model_shelf,
            ))
        else:
            registry.register(LlamaServerBackend(**at))

    # Apply default backend selection
    default_backend = cfg.get("default_backend")
    if default_backend and registry.get(default_backend):
        registry.activate(default_backend)

    # The core daemon, when core.yaml enables it: this process then asks the
    # daemon for every request, through this registry, so the funnel crosses
    # the process boundary. A malformed core configuration is reported, not
    # silently replaced by a local backend.
    try:
        from opti_oignon.core_client import register_from_config as _register_core

        _register_core(registry)
    except Exception as exc:  # noqa: BLE001 - reported, the local backends stand
        logger.warning("core daemon client not registered: %s", exc)

    return registry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _inject_images(messages: list[dict], images: list) -> list[dict]:
    """Inject images into the last user message (ollama >= 0.5 convention).

    Returns a shallow copy of messages to avoid mutating the original.
    """
    messages = [m.copy() for m in messages]
    for msg in reversed(messages):
        if msg.get("role") == "user":
            msg["images"] = images
            break
    return messages


def _format_messages_for_llama_cpp(messages: list[dict]) -> list[dict]:
    """Ensure messages are in the format llama-cpp-python expects.

    llama-cpp-python uses the OpenAI-compatible format:
    [{"role": "...", "content": "..."}]
    """
    formatted = []
    for msg in messages:
        formatted.append({
            "role": msg.get("role", "user"),
            "content": msg.get("content", ""),
        })
    return formatted


def _parse_gguf_filename(path: Path) -> BackendModelInfo:
    """Extract model info from a GGUF filename.

    Common naming convention: ModelName-Size-Quant.gguf
    e.g. llama-3.1-8b-instruct-Q4_K_M.gguf
    """
    stem = path.stem
    size_bytes = None
    try:
        size_bytes = path.stat().st_size
    except OSError:
        pass

    size_str = None
    if size_bytes:
        if size_bytes >= 1_000_000_000:
            size_str = f"{size_bytes / 1_000_000_000:.1f}GB"
        elif size_bytes >= 1_000_000:
            size_str = f"{size_bytes / 1_000_000:.1f}MB"
        else:
            size_str = f"{size_bytes}B"

    # Try to extract quantization from filename
    quant = None
    for token in stem.split("-"):
        token_up = token.upper()
        if token_up.startswith("Q") and any(c.isdigit() for c in token_up):
            quant = token_up
            break
        if token_up in ("F16", "F32", "BF16"):
            quant = token_up
            break

    modified = None
    try:
        mtime = path.stat().st_mtime
        import datetime
        modified = datetime.datetime.fromtimestamp(mtime).isoformat()
    except Exception:
        pass

    return BackendModelInfo(
        name=path.name,
        backend="llama_cpp",
        size=size_str,
        quantization_level=quant,
        modified_at=modified,
        path=str(path),
    )


def _load_backend_config(config_path: str | None = None) -> dict:
    """Load backends.yaml configuration."""
    if config_path:
        p = Path(config_path)
    else:
        p = Path(__file__).parent / "config" / "backends.yaml"

    if not p.is_file():
        logger.debug("No backends.yaml found at %s", p)
        return {}

    try:
        import yaml
        with open(p) as f:
            data = yaml.safe_load(f) or {}
        logger.info("Loaded backend config from %s", p)
        return data
    except Exception as exc:
        logger.warning("Failed to load backends.yaml: %s", exc)
        return {}
