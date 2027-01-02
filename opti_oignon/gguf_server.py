#!/usr/bin/env python3
"""The GGUF files of this machine, each a model like any other, run by a llama-server this process starts.

A ``.gguf`` put in a model directory (``llama_cpp.model_dirs`` of backends.yaml) is listed with the installed models.
The first request for it starts llama-server on it; a request for another file starts it again on that one: one file
is in memory at a time. It stops when no request came for ``idle_minutes``, at the emergency stop, and when this
process ends, however it ends.

A model of Ollama's that ``per_model_overrides`` gives to this engine runs here too: Ollama says which file it is and
with what settings, and the file stays Ollama's.

A llama-server someone else started on the configured address is used as before (``LlamaServerBackend``): it says what
it serves, and nothing here starts, stops or restarts it. The servers started here listen on a free port of their own,
so two processes of the application never take each other's for one started by hand.
"""

import fnmatch
import json
import logging
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import inference_backend as _engine
from . import spare_memory
from .inference_backend import (
    BackendLoadedModel,
    BackendModelInfo,
    ChatResponse,
    LlamaServerBackend,
    StreamChunk,
)

checkpoint_before_apply = True

logger = logging.getLogger(__name__)

# Where a llama-server is looked for when the configuration names none and the PATH holds none: Ollama ships its own.
BESIDE_OLLAMA = ("/usr/local/lib/ollama/llama-server", "/usr/lib/ollama/llama-server", "/opt/ollama/lib/ollama/llama-server")
# Words written ahead and checked by the model itself, several at a time: those it repeats from its context, and those
# a file that carries a head for it guesses (``<architecture>.nextn_predict_layers``). The words kept are the model's own;
# two it finds as good as each other may change places, as with any other grouping of its arithmetic.
AHEAD, AHEAD_BY_HEAD, AHEAD_WORDS = "ngram-map-k", "draft-mtp", "3"
# What a server that knows none of it says as it ends, and what one says that has no room left, or no use, for it:
# the file is served again without.
_UNKNOWN = (re.compile(r"\b(?:invalid|unknown|unrecognized|unsupported)\b", re.I), re.compile(r"--spec-|speculative", re.I))
_FAILED = (re.compile(r"\b(?:fail|error|unable)", re.I), re.compile(r"\b(?:draft|mtp)\b", re.I))
_NO_ROOM = re.compile(r"out of memory|failed to allocate|unable to allocate", re.I)
# What a model's own settings may say of how it is sampled, beside where it stops.
_SETTINGS = ("temperature", "top_p", "top_k", "min_p", "seed", "repeat_penalty", "presence_penalty", "frequency_penalty")
# The memory of a guessing head's own state, in GB (240 MB measured on a 27B).
_HEAD_GB = 0.25
# A name that stands for several.
_PATTERN = re.compile(r"[*?[]")
# How long what Ollama said of a model is kept (made again under its name, it is another file); how long its answer is
# waited for, and how long after none it is asked again; how long it has to let go of a model.
_SAID_FOR_S = 30.0
_ANSWER_WITHIN_S = 5.0
_ASK_AGAIN_S = 10.0
_LET_GO_WITHIN_S = 60.0
# How long a file may take to load, and a prompt to be read before its first word: a large one on the processor.
LOAD_WITHIN_S = 900.0
FIRST_WORD_WITHIN_S = 1800.0
# The server ends with the process that holds its standard input, killed or not: no server outlives the application.
_TIED = (
    'exec 3<&0; "$@" </dev/null 3<&- & served=$!; '
    '{ cat <&3 >/dev/null; kill "$served"; sleep 5; kill -9 "$served"; } 2>/dev/null & '
    'exec 3<&-; wait "$served"'
)
# A model comes in several files, the first of which names the others; a projector serves another file.
# The efforts a template may know, the least first; one that names a middle one knows a low one.
_EFFORTS = (("none", "none"), ("no_think", "no_think"), ("minimal", "minimal"), ("low", "low"), ("medium", "low"))
_LATER_PART = re.compile(r"-(?!00001)\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
_PROJECTOR = re.compile(r"(^|[-_.])mmproj([-_.]|$)", re.IGNORECASE)


def find_server(configured: str | None = None) -> str | None:
    """The llama-server to run: the one the configuration names, else the PATH's, else the one Ollama ships."""
    if configured:
        path = Path(configured).expanduser()
        return str(path) if path.is_file() and os.access(path, os.X_OK) else None
    return shutil.which("llama-server") or next((p for p in BESIDE_OLLAMA if os.access(p, os.X_OK)), None)


def card_library(server: str) -> str | None:
    """The library that lets ``server`` compute on this machine's card, where it lies in a folder beside it, as Ollama
    ships it: the server does not look there, and runs on the processor alone without a word. None when it needs none."""
    from .own_engine import own_cards

    beside = Path(os.path.realpath(server)).parent
    card = own_cards(beside)
    library = beside / (card or "") / f"libggml-{(card or '').partition('_')[0]}.so"
    return str(library) if card and library.is_file() else None


def in_order(messages: list[dict]) -> list[dict]:
    """``messages`` for a template that refuses any other order: one system message, at the head, holding every system
    message in turn as Ollama gathers them, then no two of the user's, nor two plain ones of the assistant's, in a row.
    Words given in parts are joined to words given in parts or whole; nothing is left out."""
    def text(content: Any) -> str:
        if isinstance(content, list):
            return "\n\n".join(str(part.get("text") or "") for part in content if isinstance(part, dict) and part.get("text"))
        return content if isinstance(content, str) else ""

    def joined(one: Any, two: Any) -> Any:
        if isinstance(one, list) or isinstance(two, list):
            return [part for content in (one, two) for part in
                    (content if isinstance(content, list) else [{"type": "text", "text": content}] if content else [])]
        return "\n\n".join(part for part in (text(one), text(two)) if part)

    system = [text(message.get("content")) for message in messages if message.get("role") == "system"]
    out: list[dict] = [{"role": "system", "content": "\n\n".join(part for part in system if part)}] if system else []
    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        last = out[-1] if out else {}
        plain = not message.get("tool_calls") and not last.get("tool_calls")
        if role in ("user", "assistant") and last.get("role") == role and plain:
            out[-1] = {**last, "content": joined(last.get("content"), message.get("content"))}
            pictures = [*(last.get("images") or []), *(message.get("images") or [])]
            if pictures:
                out[-1]["images"] = pictures
        else:
            out.append(message)
    return out


def _instructions(said: str) -> Iterator[tuple[str, str, str]]:
    """The instructions of a Modelfile as Ollama writes it: the word, the name a PARAMETER or a MESSAGE gives, and the
    value. One that opens on a quote, single or triple, runs to the line that ends on it."""
    lines = said.split("\n")
    at = 0
    while at < len(lines):
        word, _, value = lines[at].strip().replace("\t", " ").partition(" ")
        at += 1
        if not word or word.startswith("#"):
            continue
        word, name = word.upper(), ""
        if word in ("PARAMETER", "MESSAGE"):
            name, _, value = value.strip().partition(" ")
        value = value.strip()
        mark = '"""' if value.startswith('"""') else '"' if value.startswith('"') else ""
        if mark:
            held, after = [value], at
            while not (held[-1].rstrip().endswith(mark) and (len(held) > 1 or len(value) >= 2 * len(mark))) and after < len(lines):
                held.append(lines[after])
                after += 1
            text = "\n".join(held).rstrip()
            # One that nothing closes is a line as it stands.
            if text.endswith(mark) and len(text) >= 2 * len(mark):
                value, at = text[len(mark):-len(mark)], after
        yield word, name, value


def read_modelfile(said: str) -> tuple[str, dict] | None:
    """The one GGUF file a model of Ollama's is, and its settings by their names in a request, its ``system`` words
    among them; None for a model that is more than one file (a projector, an adapter) or opens on messages of its own,
    and for one whose file is not in Ollama's own store."""
    files, settings = [], {}
    for word, name, value in _instructions(said):
        if word in ("ADAPTER", "MESSAGE"):
            return None
        if word == "FROM":
            files.append(value)
        elif word == "SYSTEM" and value.strip():
            settings["system"] = value
        elif word == "PARAMETER":
            if name == "stop":
                settings.setdefault("stop", []).append(value)
            elif name in _SETTINGS or name in ("num_ctx", "num_predict"):
                try:
                    settings[name] = int(value) if re.fullmatch(r"-?\d+", value) else float(value)
                except ValueError:
                    continue
    # os.path's question, not Path's: a folder that may not be entered holds no file for us, and raises nothing.
    if len(files) != 1 or re.search(r"/blobs/sha256-[^/]+$", files[0]) is None or not os.path.isfile(files[0]):
        return None
    return files[0], settings


def parts_of(path: Path) -> list[Path]:
    """The files the model at ``path`` is made of: itself, and those that follow a first part."""
    first = re.fullmatch(r"(.+-)00001(-of-\d{5}\.gguf)", path.name, re.IGNORECASE)
    if first is None:
        return [path]
    return sorted(other for other in path.parent.iterdir()
                  if (part := re.fullmatch(r"(.+-)\d{5}(-of-\d{5}\.gguf)", other.name, re.IGNORECASE)) is not None
                  and part.groups() == first.groups()) or [path]


def _weight(path: Path) -> int:
    """The bytes of a model, over its files; 0 when they cannot be read."""
    try:
        return sum(part.stat().st_size for part in parts_of(path))
    except OSError:
        return 0


def _asks_for_pins() -> bool:
    """Whether a file that is not pinned is refused now: a model of Ollama's is pinned by its name there, not by its
    file, and stays with Ollama, which checks it."""
    try:
        from .model_provenance import ENFORCE, enforcement_mode

        return enforcement_mode(mode=_engine._live_mode()) == ENFORCE
    except Exception:  # noqa: BLE001 - what cannot be read is taken for the strict one
        logger.warning("the provenance mode could not be read: Ollama's models stay with Ollama", exc_info=True)
        return True


def _no_room(line: str) -> bool:
    """Whether a line of the server says it has no room for guessing ahead, or failed at it."""
    return bool(_NO_ROOM.search(line)) or all(word.search(line) for word in _FAILED)


def _least_effort(template: str) -> str | None:
    """The least a model can be told to think, by the words of its template where it speaks of effort; None if it says none."""
    said = {word for line in template.splitlines() if "effort" in line for word in re.findall(r"""['"](\w+)['"]""", line)}
    return next((least for word, least in _EFFORTS if word in said), None)


class _EndedError(RuntimeError):
    """The server ended before it answered: not a wait too long, nor a stop."""


class GgufServerBackend(LlamaServerBackend):
    """``LlamaServerBackend`` over a server this process starts on the file a request names."""

    # A file the in-process llama.cpp engine knows too is run here (``BackendRegistry.resolve_backend``).
    RUNS_FILES = True

    def __init__(self, host: str = "http://127.0.0.1:8080", timeout_s: float = 5.0, *, model_dirs: list[str] | None = None,
                 binary: str | None = None, n_ctx: int = 8192, idle_minutes: float = 30.0, ahead: bool = True,
                 lent: list[str] | None = None, lender: Any = None, shelf: Any = None):
        self._up: tuple[subprocess.Popen, Path, int, str] | None = None
        # The name the file served now was last asked by, as the governor will look for it.
        self._as = ""
        super().__init__(host=host, timeout_s=timeout_s)
        self._dirs = [Path(d).expanduser() for d in (model_dirs or [])]
        self._binary = binary
        self._n_ctx = max(512, int(n_ctx))
        self._idle_s = max(0.0, float(idle_minutes) * 60.0)
        self._ahead = ahead
        self._heads = True
        # The names of Ollama's models that run here, or patterns of them; the folder they are kept in, read as Ollama
        # reads it (``model_shelf``); and the engine that says what they are when they are not found there.
        self._lent = [name if _PATTERN.search(name) else _engine.ollama_name(name) for name in lent or []]
        self._lender = lender
        self._shelf = shelf
        self._lent_eyes: dict[Path, Path] = {}
        self._lent_said: dict[str, tuple[float, tuple[Path, dict] | None]] = {}
        self._asking: dict[str, tuple[threading.Thread, list]] = {}
        self._key = secrets.token_hex(16)
        # Held while a file is loaded or changed, and to count the requests on the one served.
        self._turn = threading.Condition()
        self._running = 0
        self._last_used = 0.0
        self._idle: threading.Timer | None = None
        self._said: deque[str] = deque(maxlen=60)
        # Why it was ended for want of memory, if it was; and what each file, with its context, held then.
        self._short = ""
        self._needed: dict[tuple[Path, int], int] = {}
        # Raised by a stop: a request that came before it, waiting or loading, ends there.
        self._stops = 0
        self._let_go: dict[str, int] = {}
        self._read: dict[tuple, dict] = {}

    @property
    def _host(self) -> str:
        """Where a request goes: the server started here (``_up``: the process, the file it serves, the context it was
        given and its address; replaced whole), else the configured address."""
        up = self._process()
        return up[3] if up is not None else self._configured

    @_host.setter
    def _host(self, address: str) -> None:
        self._configured = address

    # -- what is here ------------------------------------------------------

    def files(self) -> dict[str, Path]:
        """The models that run here, by name: those of the model directories, then Ollama's that were given to it."""
        found = self.own_files()
        for name in self._lent_names():
            said = self._said_of(name)
            if said is not None:
                found.setdefault(name, said[0])
        return found

    def _file(self, model: str) -> Path | None:
        """The file ``model`` is. Ollama is asked for a model of its own alone, never for the user's files."""
        said = self._said_of(model)
        return said[0] if said is not None else self.own_files().get(model)

    def _lent_names(self) -> list[str]:
        """Every name of Ollama's given to this engine: those named, and those kept that a pattern names."""
        named = [name for name in self._lent if not _PATTERN.search(name)]
        kept = sorted(self._shelf.kept()) if self._shelf is not None and len(named) < len(self._lent) else []
        return list(dict.fromkeys([*named, *(name for name in kept if any(fnmatch.fnmatchcase(name, one) for one in self._lent))]))

    def _is_lent(self, name: str) -> bool:
        """Whether ``name`` is a model of Ollama's given to this engine; a pattern gives those that are kept alone."""
        return name in self._lent or self._said_of(name) is not None

    def _said_of(self, model: str) -> tuple[Path, dict] | None:
        """The file and the settings of a model of Ollama's given to this engine; None when it cannot run here."""
        name = _engine.ollama_name(model)
        if not any(name == one or fnmatch.fnmatchcase(name, one) for one in self._lent) or _asks_for_pins():
            return None
        until, said = self._lent_said.get(name, (0.0, None))
        if time.monotonic() < until:
            return said
        kept = self._shelf.kept_as(name) if self._shelf is not None else None
        if kept is not None and (self._header(kept.model).get("template") or self._header(kept.model).get("pooled")):
            if kept.eyes is not None:
                self._lent_eyes[kept.model] = kept.eyes
            said = (kept.model, kept.settings)
            self._lent_said[name] = (time.monotonic() + _SAID_FOR_S, said)
            return said
        if name not in self._lent or self._lender is None:
            self._lent_said[name] = (time.monotonic() + _ASK_AGAIN_S, None)
            return None
        _answered, info = self._ask_lender(name, lambda: self._lender.model_info(name))
        if info is None:
            # Ollama does not answer, or no longer has it: what is known holds as long as the file is there, and it is
            # not asked again at once.
            said = said if said is not None and os.path.isfile(said[0]) else None
            self._lent_said[name] = (time.monotonic() + _ASK_AGAIN_S, said)
            return said
        read = read_modelfile(str((info.extra or {}).get("modelfile") or ""))
        said = (Path(read[0]), read[1]) if read is not None and self._header(Path(read[0])).get("template") else None
        if said is None:
            logger.warning("%s cannot run in this engine: it is not one file that says how it is spoken to", name)
        self._lent_said[name] = (time.monotonic() + _SAID_FOR_S, said)
        return said

    def _ask_lender(self, key: str, call: Callable[[], Any]) -> tuple[bool, Any]:
        """Whether Ollama answered ``call`` in time, and its answer. One that hangs is asked once at a time: its
        client bounds the connection, not the answer."""
        asking = self._asking.get(key)
        if asking is None or not asking[0].is_alive():
            heard: list[Any] = []
            asking = (threading.Thread(target=lambda: heard.append(call()), daemon=True, name="ollama-says"), heard)
            self._asking[key] = asking
            asking[0].start()
        asking[0].join(_ANSWER_WITHIN_S)
        return bool(asking[1]), asking[1][0] if asking[1] else None

    def own_files(self) -> dict[str, Path]:
        """The models of the model directories, by file name; the first directory wins a name."""
        found: dict[str, Path] = {}
        for folder in self._dirs:
            try:
                listed = sorted(folder.glob("*.gguf")) if folder.is_dir() else []
            except OSError as exc:
                logger.warning("The model directory %s could not be read: %s", folder, exc)
                continue
            for path in listed:
                if path.name in found or _LATER_PART.search(path.name) or _PROJECTOR.search(path.name):
                    continue
                # A link out of the directory is not one of its files.
                if path.is_file() and _engine._is_within_dir(folder, path):
                    found[path.name] = path
        return found

    def _header(self, path: Path) -> dict:
        """What the file says of itself, read once for each state of the file; {} when it cannot be read."""
        try:
            stat = path.stat()
            key = (str(path), stat.st_mtime_ns, stat.st_size)
        except OSError:
            return {}
        if key not in self._read:
            from .model_manager import parse_gguf_header

            try:
                meta = parse_gguf_header(path)
                arch = meta.architecture or ""
                template = meta.metadata.get("tokenizer.chat_template")
                self._read[key] = {
                    "family": meta.architecture, "quantization": meta.quantization_name, "context": meta.context_length,
                    "pooled": meta.metadata.get(f"{arch}.pooling_type") is not None or "bert" in arch,
                    "template": template if isinstance(template, str) else "",
                    "head": bool(meta.metadata.get(f"{arch}.nextn_predict_layers")),
                }
            except Exception as exc:  # noqa: BLE001 - an unreadable file is listed, and its load says why it fails
                logger.warning("%s could not be read: %s", path.name, exc)
                self._read[key] = {}
        return self._read[key]

    def _process(self) -> tuple[subprocess.Popen, Path, int, str] | None:
        up = self._up
        return up if up is not None and up[0].poll() is None else None

    def _someone_elses(self) -> bool:
        """Whether a server this process did not start answers on the address."""
        return self._process() is None and super().health_check()

    def health_check(self) -> bool:
        if _engine._bulbe_refusal_for("llama-server", self.endpoint()):
            return False
        if self._process() is not None or super().health_check():
            return True
        return self._startable() is None and bool(self._lent or self.own_files())

    def _startable(self) -> str | None:
        """Why no server can be started here, or None."""
        if not _engine._is_on_this_machine(self._configured):
            return f"{self._configured} is not on this machine: the server there is started there"
        if find_server(self._binary) is None:
            return (f"{self._binary} is not a program" if self._binary else
                    "llama-server was not found: install llama.cpp or Ollama, or name it in backends.yaml (llama_server.binary)")
        return None

    def list_models(self) -> list[BackendModelInfo] | None:
        if self._someone_elses():
            return super().list_models()
        # Those of Ollama's are in its own list, when it runs.
        alone = self._shelf is not None and not (self._lender is not None and self._lender.health_check())
        return [self._info(path, name) for name, path in (self.files() if alone else self.own_files()).items()]

    def model_info(self, model_name: str) -> BackendModelInfo | None:
        if self._someone_elses():
            return super().model_info(model_name)
        path = self._file(model_name)
        return None if path is None else self._info(path, model_name)

    def _info(self, path: Path, name: str) -> BackendModelInfo:
        info = _engine._parse_gguf_filename(path)
        info.name = name
        header = self._header(path)
        info.backend = self.name
        info.family = header.get("family")
        info.context_length = header.get("context")
        # The whole model, over its files.
        info.extra = {**(info.extra or {}), "size_bytes": _weight(path)}
        info.quantization_level = header.get("quantization") or info.quantization_level
        return info

    def talks(self, model: str) -> bool:
        """Whether the file says how a conversation is written: one of pictures, of sounds or of vectors does not."""
        path = self._file(model)
        header = self._header(path) if path is not None else {}
        return bool(header.get("template")) and not header.get("pooled")

    def capabilities(self, model: str) -> tuple | None:
        """What the file says the model does, in Ollama's words; None when it cannot be read or is not one here."""
        path = self._file(model)
        header = self._header(path) if path is not None else {}
        if not header:
            return None
        if header["pooled"]:
            return ("embedding",)
        template = header["template"]
        known = ["completion"]
        if "tools" in template:
            known.append("tools")
        if any(says in template for says in ("enable_thinking", "<think>", "reasoning_effort")):
            known.append("thinking")
        return tuple(known)

    def _context(self, path: Path, asked: Any = None, own: Any = None) -> int:
        """The context to load ``path`` with: the one asked, else the model's ``own``, else the configured one, never
        more than it was made for."""
        wanted = asked if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0 else (
            own if isinstance(own, int) and own > 0 else self._n_ctx)
        most = self._header(path).get("context")
        return min(wanted, most) if isinstance(most, int) and most > 0 else wanted

    def _settings(self, model: str) -> dict:
        said = self._said_of(model)
        return said[1] if said is not None else {}

    def context_for(self, model: str) -> int | None:
        """The context a request to ``model`` has: the one it is served with, else the one it will be loaded with; None
        when it is no file of this machine, or when a server started elsewhere answers."""
        path = self._file(model)
        up = self._process()
        if path is None or (up is None and super().health_check()):
            return None
        mine = self._context(path, own=self._settings(model).get("num_ctx"))
        # Served for another name of the same file with less, it is loaded again.
        return max(up[2], mine) if up is not None and up[1] == path else mine

    def context_most(self, model: str) -> int | None:
        """The longest context a request to ``model`` may be served with: all the file was made for; None when it is no
        file of this machine, when a server started elsewhere answers, or when the file does not say. The server is
        started with the context a request is admitted at (``_context``): the one it starts with when nobody asks is no
        bound of a conversation's."""
        path = self._file(model)
        if path is None or (self._process() is None and super().health_check()):
            return None
        most = self._header(path).get("context")
        return most if type(most) is int and most > 0 else None

    def loaded_models(self) -> list[BackendLoadedModel] | None:
        up = self._process()
        if up is None:
            return None if super().health_check() else []
        return [BackendLoadedModel(name=self._as, backend=self.name, size=_weight(up[1]), context_length=up[2])]

    def cost_model(self, model: str) -> dict | None:
        """The memory loading ``model`` adds: all its files, less the file served now, whose place it takes. None for the
        file served, which the governor reads among the loaded ones."""
        path = self._file(model)
        up = self._process()
        if path is None or (up is not None and (up[1], self._as) == (path, model)):
            return None
        more = max(0, _weight(path) - (_weight(up[1]) if up is not None else 0))
        # A head that guesses keeps a state of its own.
        state = _HEAD_GB if self._ahead and self._heads and self._header(path).get("head") else 0.0
        return {"kind": "generator", "weights_gb": more / 1024 ** 3, "state_gb": state, "kv": True}

    def _named(self, model: str) -> str:
        """``model`` as this engine names it: one of Ollama's with its tag."""
        name = _engine.ollama_name(model)
        return name if self._is_lent(name) else model

    # -- the process -------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key}"} if self._process() is not None else {}

    def _guesses(self, path: Path) -> list[str]:
        """The options that let ``path`` write words ahead; none when it is turned off, or for a file that writes none."""
        header = self._header(path)
        if not self._ahead or header.get("pooled"):
            return []
        return ["--spec-type", f"{AHEAD},{AHEAD_BY_HEAD}", "--spec-draft-n-max", AHEAD_WORDS] if self._heads and header.get("head") else [
            "--spec-type", AHEAD]

    def command(self, path: Path, context: int, port: int, layers: int | None = None, name: str = "") -> list[str]:
        """The command that serves ``path`` on this machine alone: its placement plan (placement.yaml), else the
        admission's layer count, else the server's own fit."""
        from .placement import load_placement_plan
        from .speculative_decoding import SpeculativeConfig, build_llama_server_command

        plan = load_placement_plan(path.stem)
        if plan.n_gpu_layers is None:
            plan.n_gpu_layers = layers
        command = build_llama_server_command(str(path), SpeculativeConfig(enabled=False), port=port, n_ctx=context, placement=plan)
        # One conversation at a time holds the whole context; the name asked is the name answered; no page of its own.
        return [find_server(self._binary) or command[0], *command[1:], "--parallel", "1", "--alias", name or path.name, "--no-webui"]

    def _at(self, name: str) -> tuple[str, int, int]:
        """Where the stops stand for a request to ``name``: those of everything, and those of its model."""
        return name, self._stops, self._let_go.get(name, 0)

    def _still_wanted(self, stops: tuple[str, int, int], stopped: Callable[[], bool] | None) -> None:
        """Raise when the request that came at ``stops`` was stopped since: everything, its model, or its own turn."""
        if stops != self._at(stops[0]) or (stopped is not None and stopped()):
            raise _engine.CallStoppedError("the turn was stopped")

    def _start(self, path: Path, context: int, layers: int | None, stops: tuple[str, int, int],
               stopped: Callable[[], bool] | None, name: str = "") -> None:
        """Serve ``path``, and return once it answers: with words written ahead, else, where the server ends for want
        of it, with less of it, then without. The caller holds ``_turn``."""
        guesses = self._guesses(path)
        while True:
            try:
                self._launch(path, context, layers, stops, stopped, guesses, name)
                return
            except _EndedError:
                if self._short:
                    raise
                # The file's own name says nothing of the server.
                said = [line.replace(str(path), "").replace(path.name, "") for line in self._said]
                unknown = any(all(word.search(line) for word in _UNKNOWN) for line in said)
                if not guesses or not (unknown or any(_no_room(line) for line in said)):
                    raise
                if unknown and "--spec-draft-n-max" in guesses:
                    self._heads = False
                elif unknown:
                    self._ahead = False
                guesses = self._guesses(path) if unknown else []
                logger.warning("%s is served with %s: %s", path.name,
                               "fewer words written ahead" if guesses else "no word written ahead", self._reason())

    def _launch(self, path: Path, context: int, layers: int | None, stops: tuple[str, int, int], stopped: Callable[[], bool] | None,
                guesses: list[str], name: str) -> None:
        from .process_secrets import child_env

        self._bulbe_gate()
        why = self._startable()
        if why:
            raise RuntimeError(f"{path.name} cannot be run: {why}")
        for part in parts_of(path):
            _engine._provenance_guard(part)
            self._still_wanted(stops, stopped)
        self._end()
        self._said.clear()
        self._served = self._adapters = None
        self._short = ""
        spare_memory.room_to_start(path.name, self._needed.get((path, context), 0))
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        command = self.command(path, context, port, layers, name) + guesses
        surroundings = child_env({"LLAMA_API_KEY": self._key})
        card = card_library(command[0])
        if card:
            surroundings["GGML_BACKEND_PATH"] = card
        self._still_wanted(stops, stopped)
        logger.info("Starting llama-server on %s (%d tokens)", path.name, context)
        process = subprocess.Popen(
            ["/bin/sh", "-c", spare_memory.FIRST_TO_GO, "sh", "/bin/sh", "-c", _TIED, "llama-server", *command],
            env=surroundings, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, start_new_session=True,
        )
        self._as = name or path.name
        self._up = (process, path, context, f"http://127.0.0.1:{port}")
        threading.Thread(target=self._listen, args=(process,), daemon=True, name="llama-server-says").start()
        spare_memory.watch(process, lambda held: self._ran_short(path, context, held))
        until = time.monotonic() + LOAD_WITHIN_S
        try:
            while True:
                self._still_wanted(stops, stopped)
                if process.poll() is not None:
                    raise _EndedError(f"{path.name} could not be loaded: {self._reason()}")
                if super().health_check():
                    return
                if time.monotonic() > until:
                    raise RuntimeError(f"{path.name} was not loaded within {LOAD_WITHIN_S / 60:g} minutes")
                time.sleep(0.2)
        except BaseException:
            self._end()
            raise

    def _listen(self, process: subprocess.Popen) -> None:
        """Keep the server's last lines, for the reason of a load that fails."""
        with process.stderr as said:
            for line in iter(lambda: said.readline(4096), b""):
                self._said.append(line.decode("utf-8", errors="replace").strip())

    def _ran_short(self, path: Path, context: int, held: int) -> None:
        # The same text of the same file is not begun again until there is more than it had.
        self._needed[path, context] = held
        self._short = spare_memory.RAN_SHORT.removeprefix("error: ")
        # Its first line is the reason that is told.
        self._said.clear()
        self._said.append(spare_memory.RAN_SHORT)

    def _reason(self) -> str:
        """The server's own words for its failure: the first line that names an error."""
        time.sleep(0.1)
        said = list(self._said)
        found = next((line for line in said if re.search(r"\b(error|failed|unable|unknown|invalid)\b", line, re.IGNORECASE)), None)
        line = found or (said[-1] if said else "llama-server ended without a word")
        return re.sub(r"^[\d.]+\s+[A-Z]\s+", "", line)[:300]

    def _end(self, only: tuple | None = None) -> bool:
        """Stop the server this process started (``only`` that one, when it is given), and wait for it to be gone."""
        if only is not None and self._up is not only:
            return False
        up, self._up = self._up, None
        if up is None:
            return False
        process = up[0]
        was = process.poll() is None
        # The whole group, and until none of it is left: its memory and its address are free when this returns.
        for sent in (signal.SIGTERM, signal.SIGKILL):
            until = time.monotonic() + 5
            try:
                os.killpg(process.pid, sent)
                while time.monotonic() < until:
                    process.poll()
                    os.killpg(process.pid, 0)
                    time.sleep(0.05)
            except ProcessLookupError:
                break
        if process.stdin is not None:
            process.stdin.close()
        return was

    @contextmanager
    def _serving(self, model: str, options: dict | None, stopped: Callable[[], bool] | None) -> Iterator[None]:
        """``model`` served for one request: started or changed first when it must be, once no other request runs."""
        self._bulbe_gate()
        path = self._file(model)
        own = self._settings(model)
        name = self._named(model)
        stops = self._at(name)
        if self._process() is None and super().health_check():
            yield
            return
        if path is None:
            raise RuntimeError(f"{model} is in no model directory of this machine" if not self._is_lent(name) else
                               f"{name} cannot run in this engine now: Ollama does not say what it is, it is not one file "
                               "that says how it is spoken to, or the security mode asks for a pinned file")
        taken = self._lender is None or not self._is_lent(name)
        while True:
            # Another file may be loading for minutes: this request hears its own stop meanwhile.
            while not self._turn.acquire(timeout=0.3):
                self._still_wanted(stops, stopped)
            up = self._process()
            if taken or (up is not None and up[1] == path):
                break
            # Ollama may take its time: the other models are served meanwhile.
            self._turn.release()
            self._take_over(name, path, stops, stopped)
            taken = True
        try:
            self._make_room(path)
            decision = _engine._governor_admission(model, options)
            context = self._context(path, _engine._admitted_ctx(decision) or (options or {}).get("num_ctx"), own.get("num_ctx"))
            while self._needs(path, context) and self._running:
                self._still_wanted(stops, stopped)
                self._turn.wait(0.3)
            self._still_wanted(stops, stopped)
            if self._needs(path, context):
                self._start(path, context, _engine._admitted_layers(decision), stops, stopped, model)
            self._as = model
            self._running += 1
        finally:
            self._turn.release()
        try:
            yield
        finally:
            with self._turn:
                self._running -= 1
                self._last_used = time.monotonic()
                self._turn.notify_all()
            self._watch_idle()

    def _make_room(self, path: Path) -> None:
        """Let go of what gives way to ``path``, before its place is counted; nothing here."""

    def _take_over(self, name: str, path: Path, stops: tuple[str, int, int], stopped: Callable[[], bool] | None) -> None:
        """Return once Ollama holds neither ``name`` nor another model of the same file: it is never in memory twice."""
        until = time.monotonic() + _LET_GO_WITHIN_S
        same: dict[str, bool] = {name: True}
        asked: set[str] = set()
        while True:
            answered, held = self._ask_lender("held", self._lender.loaded_models)
            self._still_wanted(stops, stopped)
            if not answered:
                raise RuntimeError(f"Ollama does not answer, and may still hold {name} in memory: try again once it does")
            # None: no Ollama runs here, which holds nothing.
            names = {_engine.ollama_name(one.name) for one in held or []}
            for other in names - set(same):
                _answered, info = self._ask_lender(other, lambda other=other: self._lender.model_info(other))
                read = str((info.extra or {}).get("modelfile") or "") if info is not None else ""
                same[other] = any(word == "FROM" and value == str(path) for word, _name, value in _instructions(read))
            mine = {one for one in names if same[one]}
            if not mine:
                return
            for one in mine - asked:
                self._ask_lender("let go " + one, lambda one=one: self._lender.unload_model(one))
                asked.add(one)
            if time.monotonic() > until:
                raise RuntimeError(f"{min(mine)} is still in Ollama's memory, where it is answering: try again once it is done")
            time.sleep(0.2)

    def _needs(self, path: Path, context: int) -> bool:
        up = self._process()
        return up is None or up[1] != path or up[2] < context

    def _watch_idle(self) -> None:
        """Look again once the server has been idle long enough, and free its memory if it still is."""
        if self._idle_s <= 0:
            return
        timer = threading.Timer(self._idle_s + 0.05, self._end_if_idle)
        timer.daemon = True
        timer.start()
        before, self._idle = self._idle, timer
        if before is not None:
            before.cancel()

    def _end_if_idle(self) -> None:
        with self._turn:
            if self._running == 0 and self._up is not None and time.monotonic() - self._last_used >= self._idle_s:
                logger.info("llama-server was idle: %s leaves the memory", self._up[1].name)
                self._end()

    def unload_model(self, model_name: str) -> bool:
        """Stop the server when it serves ``model_name``, its requests with it; a request for another model goes on."""
        up, name = self._process(), self._named(model_name)
        if up is None or self._named(self._as) != name:
            return False
        self._let_go[name] = self._let_go.get(name, 0) + 1
        return self._end(up)

    def unload_all(self) -> int:
        """Stop the server this process started, a request or a load under way included."""
        self._stops += 1
        return int(self._end())

    def delete(self, model: str) -> dict:
        """Delete the file ``model`` is, out of memory first; the files that follow a first part go with it."""
        path = self.own_files().get(model)
        if path is None:
            return {"success": False, "model": model, "error": f"{model} is in no model directory" if not self._is_lent(self._named(model))
                    else f"{model} is Ollama's: take it out of per_model_overrides, then delete it there"}
        up = self._process()
        if up is not None and up[1] == path:
            if not self._turn.acquire(timeout=1):
                return {"success": False, "model": model, "error": "it is loading: wait for it, or stop it"}
            try:
                if self._running:
                    return {"success": False, "model": model, "error": "it is answering: wait for its answer, or stop it"}
                self._end()
            finally:
                self._turn.release()
        try:
            for part in parts_of(path):
                part.unlink()
        except OSError as exc:
            return {"success": False, "model": model, "error": str(exc)}
        logger.info("Deleted %s", model)
        return {"success": True, "model": model}

    # -- the requests ------------------------------------------------------

    def _more(self, model: str, options: dict | None, think: bool | None) -> dict:
        """What the request says beyond the words both kinds of server read: the sampling, and whether to think."""
        given = options or {}
        more: dict[str, Any] = {name: given[name] for name in (*_SETTINGS, "stop") if name in given and name not in ("temperature", "top_p")}
        room = given.get("num_predict")
        if "max_tokens" not in given and isinstance(room, int) and not isinstance(room, bool) and room > 0:
            more["max_tokens"] = room
        path = self._file(model)
        template = self._header(path).get("template", "") if think is not None and path is not None else ""
        if "enable_thinking" in template:
            more["chat_template_kwargs"] = {"enable_thinking": bool(think)}
        elif template and not think and (least := _least_effort(template)):
            more["chat_template_kwargs"] = {"reasoning_effort": least}
        return more

    def _payload(self, model: str, messages: list[dict], options: dict | None, schema: dict | None, tools: list | None,
                 think: bool | None) -> dict[str, Any]:
        path, settings = self._file(model), self._settings(model)
        if settings.get("system") and not any(message.get("role") == "system" for message in messages):
            messages = [{"role": "system", "content": settings["system"]}, *messages]
        # A template that raises refuses an order of its own choosing: the file says it, so it is never found out by a turn.
        if path is not None and "raise_exception" in self._header(path).get("template", ""):
            messages = in_order(messages)
        # The settings Ollama would have applied; the request's own win.
        own = {name: value for name, value in settings.items() if name not in ("num_ctx", "system")}
        return super()._payload(model, messages, {**own, **(options or {})} if own else options, schema, tools, think)

    def stream(self, model: str, messages: list[dict] | None = None, options: dict | None = None, keep_alive: str = "30m",
               think: bool | None = None, images: list | None = None) -> Generator[StreamChunk, None, None]:
        turn = _engine._TURN_CALL.get()
        given = {_engine.TIMEOUT_OPTION: FIRST_WORD_WITHIN_S, **(options or {})}
        # A call that says nothing of thinking has the turn's choice, as on Ollama's side.
        if think is None and turn is not None:
            think = turn.think
        with self._serving(model, options, turn.stopped if turn is not None else None):
            yield from super().stream(model, messages, given, keep_alive, think, images)

    def generate(self, model: str, messages: list[dict] | None = None, options: dict | None = None, keep_alive: str = "30m",
                 think: bool | None = None, images: list | None = None, prompt: str | None = None) -> ChatResponse:
        """A whole answer, read as it is written: a turn's stop closes the request, and its draft is shown."""
        turn = _engine._TURN_CALL.get()
        stopped = turn.stopped if turn is not None else None
        if stopped is not None and stopped():
            raise _engine.CallStoppedError("the turn was stopped")
        said = list(messages or [])
        if prompt is not None:
            said.append({"role": "user", "content": str(prompt)})
        if think is None and turn is not None:
            think = turn.think
        engine_options, schema, tools = _engine._split_extras(options)
        engine_options, within = _engine._pop_timeout(engine_options)
        turn = turn or _engine._TurnCall(None, None, None)
        with self._serving(model, options, stopped):
            self._provenance_gate(model)
            started = time.time()
            payload = {**self._payload(model, said, engine_options, schema, tools, think), "stream": True}
            ended: dict[str, Any] = {}
            pieces = self._pieces(payload, within or FIRST_WORD_WITHIN_S, ended)
            whole = _engine._said_as_written(
                pieces, turn, drafted=schema is None, within=within)
        turn.heard("ended", **ended)
        calls = _engine._normalise_tool_calls(whole["message"]["tool_calls"])
        reported = {"backend": self.name, **ended}
        if calls:
            reported["tool_calls"] = len(calls)
        return ChatResponse(content=whole["message"]["content"], thinking=whole["message"]["thinking"] or None, model=model,
                            done=True, total_duration=int((time.time() - started) * 1e9), extra=reported, tool_calls=calls)

    def _pieces(self, payload: dict, timeout_s: float, ended: dict[str, Any]) -> Iterator[dict]:
        try:
            yield from self._streamed(payload, timeout_s, ended)
        except Exception as exc:
            if self._short:
                raise RuntimeError(f"The answer stopped: {self._short}") from exc
            raise

    @staticmethod
    def _told(what: str, **data: Any) -> None:
        """Tell whoever watches the turn this answer is for, if it is for one that is watched."""
        turn = _engine._TURN_CALL.get()
        if turn is not None:
            turn.heard(what, **data)

    def _streamed(self, payload: dict, timeout_s: float, ended: dict[str, Any]) -> Iterator[dict]:
        """The server's stream in the shape of Ollama's: each piece's words and thinking, the calls whole at the end.
        What the server reports of the answer goes into ``ended``."""
        self._bulbe_gate()
        self._told("engine", name="llama.cpp")
        request = urllib.request.Request(
            f"{self._host}/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream", **self._headers()})
        calls: dict[int, dict] = {}
        try:
            answer = urllib.request.urlopen(request, timeout=timeout_s)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"llama-server refused the request: {_engine._server_words(exc)}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise RuntimeError(f"llama-server unreachable at {self._host}: {exc}") from exc
        with answer:
            for raw in answer:
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith("error:"):
                    raise RuntimeError("llama-server reported an error mid-stream")
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                try:
                    piece = json.loads(line[len("data:"):])
                except ValueError:
                    continue
                if piece.get("error") is not None:
                    raise RuntimeError("llama-server reported an error mid-stream")
                ended.update(_engine._server_reported(piece))
                choices = piece.get("choices") or [{}]
                delta = choices[0].get("delta") or {}
                for place, call in enumerate(delta.get("tool_calls") or []):
                    function = call.get("function") or {}
                    held = calls.setdefault(call.get("index", place), {"function": {"name": "", "arguments": ""}})["function"]
                    held["name"] += function.get("name") or ""
                    held["arguments"] += function.get("arguments") or ""
                yield {"message": {"content": delta.get("content") or "", "thinking": delta.get("reasoning_content") or ""}}
        if "done_reason" not in ended:
            raise RuntimeError("llama-server's stream ended before its last chunk")
        yield {"message": {"tool_calls": [calls[index] for index in sorted(calls)]}}


def gguf_backend() -> GgufServerBackend | None:
    """The registry's backend for this machine's GGUF files, or None."""
    try:
        backend = _engine.get_backend_registry().get("llama_server")
    except Exception as exc:  # noqa: BLE001 - no registry, no file to run
        logger.debug("Inference registry unavailable: %s", exc)
        return None
    return backend if isinstance(backend, GgufServerBackend) else None
