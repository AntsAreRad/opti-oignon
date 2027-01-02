#!/usr/bin/env python3
"""The GGUF files of this machine, run by Opti-Oignon's own engine (``rust/oo_engine``).

The files, their names, the turns, the memory and the idle time are ``GgufServerBackend``'s; what runs a file is another
program. It has no address: it is spoken to on its two pipes alone, one line of JSON at a time. It is shut in: no
network, nothing of this machine but its libraries and the file it runs, read only, and no variable of this process.

It tells a thought, an answer and a call apart by itself, in the form the model's own template shows, and holds a call
to the tools it was given: no call it hands on names another tool or lacks what a tool asks for.
"""

import collections
import contextlib
import contextvars
import fcntl
import functools
import hashlib
import itertools
import json
import logging
import os
import queue
import re
import secrets
import select
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import Any

from . import inference_backend as _engine
from . import spare_memory
from .gguf_server import (
    _LATER_PART,
    _PROJECTOR,
    FIRST_WORD_WITHIN_S,
    LOAD_WITHIN_S,
    GgufServerBackend,
    parts_of,
)
from .inference_backend import (
    BackendLoadedModel,
    BackendModelInfo,
    ChatResponse,
    InferenceBackend,
    StreamChunk,
)

logger = logging.getLogger(__name__)

# Where ggml and llama.cpp are looked for: Ollama ships them, built for each processor and card.
LIBRARIES = ("/usr/local/lib/ollama", "/usr/lib/ollama", "/opt/ollama/lib/ollama")
# ggml's folders of cards, each with what the machine shows when it has one: the first that is there is used.
CARDS = {"cuda_v13": "/dev/nvidiactl", "cuda_v12": "/dev/nvidiactl", "vulkan": "/dev/dri"}
# For how many models what the card's driver built is kept, and how much of it for each (a model takes some 100 MB).
KEPT_FOR_CARDS = 12
BUILT_BYTES = 1024 ** 3
DEVICES = Path("/dev")
# In the name of a file that sees, what says nothing of the model it was made for.
_NO_NAME = re.compile(r"^(mmproj|model|gguf|clip|vision|f16|f32|bf16|)$")
_NOT_OF_NAME = re.compile(r"-\d{5}-of-\d{5}(?=\.gguf$)|[-_.]i?q\d+(_(k|m|s|l|xs|xxs|xl|\d))*(?=[-_.])")
# How a word is chosen when neither the request nor the model's file says: as the other engines do.
USUAL = {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.05}
_NAMES = {"max_tokens": "most", "temperature": "temperature", "top_k": "top_k", "top_p": "top_p", "min_p": "min_p", "seed": "seed",
          "repeat_penalty": "repeat_penalty", "presence_penalty": "presence_penalty", "frequency_penalty": "frequency_penalty"}
# In a request of ours: nothing is to be thought.
_STILL = "still"
# Why the engine stopped, in the words of the others.
_WHY = {"room": "length", "no word": "length"}
# How long a model of Ollama's that this engine refused is left to Ollama before it is tried here again.
GIVEN_BACK_FOR_S = 3600.0
# What ends the answer to a request.
_LAST = ("written", "counted", "vectors", "refused")
# How long a request that nobody reads any more has to end, before the engine does.
_HUSH_WITHIN_S = 10.0
# How long the engine may leave what it is told unread, and the longest line it takes.
_TOLD_WITHIN_S = 60.0
_ASKED = 64 * 1024 ** 2
# What a file made the engine say fills no memory: the longest line, how many wait and what they weigh, as they were said;
# then all that one request is answered, and its calls.
_LINE = 4 * 1024 ** 2
_WAITING = 4096
_WEIGHT = 4 * 1024 ** 2
_ANSWER = 64 * 1024 ** 2
_CALLS = 256
# How many texts are made vectors at once, for their answer to be a line.
_TEXTS = 32
# How often the folder the engine writes to is weighed, and how deep one looks in it.
_LOOKED_AT_S = 5.0
_DEEP = 32


def own_program() -> Path | None:
    """The engine built from ``rust/oo_engine`` (``scripts/build_oo_engine.sh``), or None."""
    program = Path(__file__).resolve().parent / "native" / "oo-engine"
    return program if program.is_file() and os.access(program, os.X_OK) else None


def own_libraries(configured: str | None = None) -> Path | None:
    """The folder of ggml's libraries: the one the configuration names, else the one Ollama ships."""
    return next((Path(folder).expanduser() for folder in ([configured] if configured else LIBRARIES)
                 if (Path(folder).expanduser() / "libggml-base.so").exists()), None)


def own_cards(libraries: Path, asked: str = "auto") -> str | None:
    """ggml's folder for the card of this machine; None when there is no card, no such folder, or it is not wanted."""
    names = CARDS if asked == "auto" else [asked] if asked in CARDS else []
    return next((name for name in names if os.path.exists(CARDS[name]) and (libraries / name).is_dir()), None)


def eyes_of(path: Path) -> Path | None:
    """The file that sees for the model at ``path`` (``mmproj``), beside it: the one whose name says nothing that the
    model's does not, and says most; one that names no model serves the only model of its folder."""
    def words(name: str) -> set[str]:
        return {word for word in re.split(r"[-_. ]+", _NOT_OF_NAME.sub("", name.lower())) if not _NO_NAME.match(word)}

    try:
        beside = sorted(path.parent.glob("*.gguf"))
    except OSError:
        return None
    alone = sum(not (_LATER_PART.search(one.name) or _PROJECTOR.search(one.name)) for one in beside) == 1
    mine = words(path.name)
    found = [(len(said), one) for one in beside if _PROJECTOR.search(one.name) and one.is_file()
             and _engine._is_within_dir(path.parent, one) and (said := words(one.name)) <= mine and (said or alone)]
    most = max((count for count, _ in found), default=0)
    # Of the same model in several precisions, the first by name; which of two models it is for is never guessed.
    return next((one for count, one in found if count == most), None)


def built_for(files: list[Path], libraries: Path) -> Path | None:
    """The folder where the card's driver keeps the programs it built for these files, half a minute of work the first
    time; None where none can be made. It is the only place the engine writes, so each model has its own: what a file
    would leave there is read back for that very file, and for no other."""
    try:
        said = [(str(one), one.stat()) for one in (*(file.resolve() for file in files), libraries.resolve())]
        key = hashlib.sha256(repr([(name, seen.st_dev, seen.st_ino, seen.st_size, seen.st_mtime_ns) for name, seen in said]).encode()).hexdigest()[:32]
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "opti-oignon" / "cards"
        base.mkdir(mode=0o700, parents=True, exist_ok=True)
        place = base / key
        if place.is_dir() and _grown(place) > BUILT_BYTES:
            if not _drop(place):
                return None
        for folder in (place, *(place / name for name in ("own", "over", "work"))):
            folder.mkdir(mode=0o700, exist_ok=True)
        os.utime(place)
        held = sorted((one for one in base.iterdir() if one.is_dir() and not one.is_symlink() and re.fullmatch(r"[0-9a-f]{32}", one.name)),
                      key=lambda one: one.stat().st_mtime, reverse=True)
        for old in held[KEPT_FOR_CARDS:]:
            _drop(old)
        return place
    except OSError as why:
        logger.warning("The card's programs will be built at each start: %s", why)
        return None


def _grown(place: Path, most: int | None = None, deepest: int = _DEEP) -> int:
    """What a folder weighs, each file and folder a page at least. One that was shut is opened: it hides nothing, and
    can go with the rest. Too deep, it is past the measure; past the measure, no more is looked at."""
    most = BUILT_BYTES if most is None else most

    def look(folder: int, deep: int) -> int:
        weight = 0
        with os.scandir(folder) as held:
            for one in held:
                with contextlib.suppress(OSError):
                    seen = one.stat(follow_symlinks=False)
                    weight += 4096 + seen.st_size
                    if stat.S_ISDIR(seen.st_mode):
                        os.chmod(one.name, 0o700, dir_fd=folder, follow_symlinks=False)
                        inside = os.open(one.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=folder)
                        try:
                            weight += look(inside, deep + 1) if deep < deepest else BUILT_BYTES + 1
                        finally:
                            os.close(inside)
                if weight > most:
                    break
        return weight

    first = os.open(place, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        return look(first, 0)
    finally:
        os.close(first)


def _use(place: Path, how: int) -> int | None:
    """Hold a folder, in this process or another's: those that use it share it, who drops it has it alone."""
    held = os.open(place / "lock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(held, how | fcntl.LOCK_NB)
        return held
    except OSError:
        os.close(held)
        return None


def _drop(place: Path) -> bool:
    """Whether it is gone: not while an engine uses it."""
    held = _use(place, fcntl.LOCK_EX)
    if held is None:
        return False
    try:
        # Every folder in it is opened on the way, the one the system leaves shut where it lays one over another too.
        with contextlib.suppress(OSError):
            _grown(place, sys.maxsize, 400)
        shutil.rmtree(place, ignore_errors=True)
    finally:
        os.close(held)
    return not place.exists()


def _laid(place: Path, usual: Path) -> list[str]:
    return ["--overlay-src", str(usual), "--overlay", str(place / "over"), str(place / "work"), "/built"]


@functools.lru_cache(maxsize=8)
def _lays_over(usual: Path, place: Path) -> bool:
    """Whether this system shows ``usual`` with what is written going to ``place`` instead."""
    command = [shutil.which("bwrap") or "bwrap", "--unshare-all", "--ro-bind", "/", "/", "--tmpfs", "/tmp", "--dir", "/tmp/built"]
    try:
        from .process_secrets import child_env

        return subprocess.run([*command, *_laid(place, usual)[:-1], "/tmp/built", "--", "/usr/bin/true"], env=child_env({}), capture_output=True, timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def confined(program: Path, libraries: Path, files: list[Path], cards: str | None = None, built: Path | None = None) -> list[str] | None:
    """The command that runs ``program`` with nothing to see but ``libraries`` and ``files`` (as ``/model/NAME``), and
    no one to speak to but its pipes; the cards' own devices with them when ``cards`` are used, and no other device, and
    ``built``, the one folder it writes to. None where this machine cannot shut a program in."""
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        return None
    command = [bwrap, "--unshare-all", "--die-with-parent", "--clearenv", "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr"]
    for folder in ("/lib", "/lib64", "/bin"):
        if os.path.islink(folder):
            command += ["--symlink", os.readlink(folder), folder]
        elif os.path.isdir(folder):
            command += ["--ro-bind", folder, folder]
    command += ["--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache", "--ro-bind-try", "/sys/devices/system/cpu", "/sys/devices/system/cpu"]
    command += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    if cards == "vulkan":
        command += ["--dev-bind-try", "/dev/dri", "/dev/dri", "--ro-bind-try", "/sys/dev/char", "/sys/dev/char", "--ro-bind-try", "/sys/devices", "/sys/devices"]
    elif cards:
        for device in sorted(DEVICES.glob("nvidia*")):
            if re.fullmatch(r"nvidia(\d+|ctl|-uvm)", device.name):
                command += ["--dev-bind-try", str(device), str(device)]
        if built is not None:
            # What was built for the other programs of this account is worth minutes: it is read, never written.
            usual = Path(os.environ.get("CUDA_CACHE_PATH") or Path.home() / ".nv" / "ComputeCache")
            command += _laid(built, usual) if usual.is_dir() and _lays_over(usual, built) else ["--bind", str(built / "own"), "/built"]
            command += ["--setenv", "CUDA_CACHE_PATH", "/built", "--setenv", "CUDA_CACHE_MAXSIZE", str(2 ** 32 - 1)]
    command += ["--ro-bind", str(program.resolve()), "/engine/oo-engine", "--ro-bind", str(libraries.resolve()), "/engine/lib"]
    for file in files:
        command += ["--ro-bind", str(file.resolve()), f"/model/{file.name}"]
    return [*command, "--chdir", "/", "--", "/engine/oo-engine"]


class NotOpened(RuntimeError):
    """The engine refused the file: a family it does not run, or what it needs is not there."""


class OwnEngineBackend(GgufServerBackend):
    """``GgufServerBackend`` over the engine of ours, which this process starts on the file a request names. A file made
    for vectors runs in a second engine, and the model a search asks its small questions (``aside``) in a third, unless it
    is the one that writes: a search never sends away the model it is for."""

    def __init__(self, *args: Any, program: str | None = None, libraries: str | None = None, threads: int | None = None,
                 cards: str | None = None, beside: bool = False, **more: Any):
        super().__init__(*args, **more)
        # The places beside this one: that of the files made for vectors, that of the model a search asks. None in them.
        self._vectors: OwnEngineBackend | None = None
        self._reader: OwnEngineBackend | None = None
        if not beside:
            self._vectors, self._reader = (
                OwnEngineBackend(*args, program=program, libraries=libraries, threads=threads, cards=cards, beside=True, **more) for _ in range(2))
            for place in self._beside():
                # What was read of a file, and what Ollama said of a model, is known to all.
                place._read, place._lent_said, place._asking = self._read, self._lent_said, self._asking
                place._lent_eyes = self._lent_eyes
        self._program = Path(program).expanduser() if program else None
        self._libraries = libraries
        self._threads = threads
        self._cards = str(cards or "auto")
        # What the engine says, for the one request it answers at a time.
        self._heard: _Pipes | None = None
        self._voice = threading.Lock()
        self._numbers = itertools.count(1)
        self._opened: dict[str, Any] = {}

    @property
    def display_name(self) -> str:
        return "Opti-Oignon engine"

    def endpoint(self) -> str | None:
        """Its requests never leave this process's pipes, unless a server someone else started answers them."""
        return _engine.ENDPOINT_IN_PROCESS if self._process() is not None else super().endpoint()

    def opened(self) -> dict[str, Any]:
        """What the engine said of the file it runs: its family, whose graph runs it, its room; {} when none runs."""
        return dict(self._opened) if self._process() is not None else {}

    def _place_of(self, model: str) -> "OwnEngineBackend":
        """The engine that runs ``model``, or will: the one of the vectors for a file made for them; the one that holds
        it; the one of a search's questions for one of these; else this one."""
        if self._vectors is None or self._reader is None:
            return self
        path = self._file(model)
        if path is not None and self._header(path).get("pooled"):
            return self._vectors
        for place in (self, self._reader):
            up = place._process()
            if up is not None and up[1] == path:
                return place
        return self._reader if path is not None and _engine._ASIDE.get() else self

    def _beside(self) -> list["OwnEngineBackend"]:
        return [place for place in (self._vectors, self._reader) if place is not None]

    def _make_room(self, path: Path) -> None:
        # Another model comes to write: the one that only answers searches gives it the card, and finds its place again
        # in what is left. One that is loading or answering stays.
        up = self._process()
        if self._reader is None or (up is not None and up[1] == path):
            return
        if self._reader._turn.acquire(blocking=False):
            try:
                if self._reader._running == 0:
                    self._reader._end()
            finally:
                self._reader._turn.release()

    def loaded_models(self) -> list[BackendLoadedModel] | None:
        """Those served, each with what its engine says it took of the card."""
        served = super().loaded_models()
        held = self.opened().get("held")
        for one in served or []:
            one.size_vram = held if isinstance(held, int) and not isinstance(held, bool) and held > 0 else None
        if served is None:
            return served
        return [*served, *(one for place in self._beside() if place._process() is not None for one in place.loaded_models() or [])]

    def context_for(self, model: str) -> int | None:
        place = self._place_of(model)
        return super().context_for(model) if place is self else place.context_for(model)

    def context_most(self, model: str) -> int | None:
        place = self._place_of(model)
        return super().context_most(model) if place is self else place.context_most(model)

    def unload_model(self, model_name: str) -> bool:
        # Asked of the one that holds it: its file may be gone since.
        return any([place.unload_model(model_name) for place in self._beside()]) or super().unload_model(model_name)

    def unload_all(self) -> int:
        return super().unload_all() + sum(place.unload_all() for place in self._beside())

    def delete(self, model: str) -> dict:
        place = self._place_of(model)
        return super().delete(model) if place is self else place.delete(model)

    def _startable(self) -> str | None:
        if not _engine._is_on_this_machine(self._configured):
            return f"{self._configured} is not on this machine: the server there is started there"
        if (self._program or own_program()) is None or not os.access(self._program or own_program(), os.X_OK):
            return "the engine is not built: run scripts/build_oo_engine.sh"
        if own_libraries(self._libraries) is None:
            return "ggml's libraries were not found: install Ollama, or name their folder in backends.yaml (llama_server.libraries)"
        if shutil.which("bwrap") is None and _engine._live_mode() != "daily":
            return "the security mode wants the engine shut in, and bubblewrap is not installed"
        return None

    # -- what is here ------------------------------------------------------

    def _eyes(self, path: Path) -> Path | None:
        """The file that sees for this one: the one beside it in the person's own directories, the one Ollama keeps for it."""
        if path in self._lent_eyes:
            return None if self._header(path).get("pooled") else self._lent_eyes[path]
        return eyes_of(path) if path.suffix.lower() == ".gguf" and not self._header(path).get("pooled") else None

    def goes_on(self) -> bool:
        """An engine built before this was known answers an unfinished message as a closed one."""
        return "on" in (self._opened.get("knows") or [])

    def replays_calls(self, model: str) -> bool:
        """Whether the template of ``model``, which this engine runs, writes its calls and their results again: the
        engine tried it when it opened the file, and one built before this says nothing of it."""
        place = self._place_of(model)
        up = place._process()
        return up is not None and up[1] == place._file(model) and place._opened.get("replays") is True

    def capabilities(self, model: str) -> tuple | None:
        known = super().capabilities(model)
        path = self._file(model)
        return (*known, "vision") if known and path is not None and self._eyes(path) is not None else known

    def _info(self, path: Path, name: str) -> BackendModelInfo:
        info = super()._info(path, name)
        if self._eyes(path) is not None:
            # As Ollama says it of a model that sees: the family of its second file.
            info.extra = {**(info.extra or {}), "families": [family for family in (info.family, "clip") if family]}
        return info

    def cost_model(self, model: str) -> dict | None:
        place = self._place_of(model)
        if place is not self:
            return place.cost_model(model)
        cost = super().cost_model(model)
        path = self._file(model)
        eyes = self._eyes(path) if cost is not None and path is not None else None
        if eyes is not None:
            cost["weights_gb"] += eyes.stat().st_size / 1024 ** 3
        return cost

    # -- the process -------------------------------------------------------

    def _placed(self, path: Path, layers: int | None, libraries: Path) -> dict[str, Any]:
        """The card to use and the layers it takes: the placement of the file, else what was admitted, else as many as
        the engine finds room for."""
        from .placement import load_placement_plan

        plan = load_placement_plan(path.stem)
        planned = plan.n_gpu_layers
        beyond = sorted(name for name, value in vars(plan).items() if name != "n_gpu_layers" and value not in (None, False))
        if beyond:
            logger.warning("placement.yaml: %s of %s is for llama-server (llama_server.engine: \"llama.cpp\"): this engine reads n_gpu_layers alone", ", ".join(beyond), path.name)
        layers = planned if isinstance(planned, int) else layers
        cards = own_cards(libraries, self._cards) if layers != 0 else None
        if cards is None:
            return {}
        # Below zero is "all" for the others.
        return {"cards": cards, **({"layers": min(layers, 999) if layers > 0 else 999} if layers is not None else {})}

    def _guesses(self, path: Path) -> list[str]:
        return []

    def _request(self, path: str, payload: dict | None = None, timeout_s: float | None = None) -> Any:
        """One round trip with a server started elsewhere: the engine started here has no address."""
        if self._process() is not None:
            raise RuntimeError("the engine is not asked by an address")
        return super()._request(path, payload, timeout_s)

    def served_path(self) -> str | None:
        up = self._process()
        return str(up[1]) if up is not None else super().served_path()

    def served_adapters(self) -> list | None:
        return [] if self._process() is not None else super().served_adapters()

    def _launch(self, path: Path, context: int, layers: int | None, stops: tuple[str, int, int], stopped: Callable[[], bool] | None,
                guesses: list[str], name: str) -> None:
        self._bulbe_gate()
        why = self._startable()
        if why:
            raise RuntimeError(f"{path.name} cannot be run: {why}")
        parts = parts_of(path)
        eyes = self._eyes(path)
        for part in [*parts, *([eyes] if eyes is not None else [])]:
            _engine._provenance_guard(part)
            self._still_wanted(stops, stopped)
        self._end()
        self._said.clear()
        self._served = self._adapters = None
        takes = spare_memory.room_to_start(path.name, self._needed.get((path, context), 0))
        program, libraries = self._program or own_program(), own_libraries(self._libraries)
        placed = self._placed(path, layers, libraries)
        files = [*parts, *([eyes] if eyes is not None else [])]
        built = built_for(files, libraries) if str(placed.get("cards")).startswith("cuda") else None
        command = confined(program, libraries, files, placed.get("cards"), built)
        inside, at = "/engine/lib", lambda file: f"/model/{file.name}"
        if command is None:
            logger.warning("bubblewrap is not installed: the engine runs %s without being shut in", path.name)
            command, inside, at = [str(program)], str(libraries), str
        asked: dict[str, Any] = {"model": at(path), "libraries": inside, **placed}
        if len(parts) > 1:
            asked["parts"] = [at(part) for part in parts if part != path]
        if eyes is not None:
            asked["eyes"] = at(eyes)
        if takes is not None:
            asked["bytes"] = takes
        asked.update(room=context, threads=self._threads or min(8, max(1, (os.cpu_count() or 2) // 2)))
        logger.info("Starting the engine on %s (%d tokens)", path.name, context)
        if built is not None and not any(any((built / kept).iterdir()) for kept in ("own", "over")):
            # The card's driver kept nothing for this file yet: what it has to build can take a minute, once.
            self._told("building")
        process, heard = self._held(command, built)
        self._as, self._heard, self._opened = name or path.name, heard, {}
        self._up = (process, path, context, "http://127.0.0.1")
        threading.Thread(target=self._listen, args=(process,), daemon=True, name="engine-says").start()
        spare_memory.watch(process, lambda held: self._ran_short(path, context, held))
        until = time.monotonic() + LOAD_WITHIN_S
        try:
            heard.tell({"open": asked}, lambda: self._still_wanted(stops, stopped))
            while True:
                self._still_wanted(stops, stopped)
                try:
                    said = heard.hear(0.2)
                except queue.Empty:
                    if time.monotonic() > until:
                        raise RuntimeError(f"{path.name} was not loaded within {LOAD_WITHIN_S / 60:g} minutes") from None
                    continue
                if said is None:
                    # An engine that was told to end is no engine that failed.
                    self._still_wanted(stops, stopped)
                if said is not None and said.get("refused"):
                    raise NotOpened(f"{path.name} could not be loaded: {str(said['refused'])[:2000]}")
                if said is None or not isinstance(said.get("opened"), dict):
                    raise RuntimeError(f"{path.name} could not be loaded: {str(self._reason())[:2000]}")
                self._opened = said["opened"]
                logger.info("%s runs on %s, with %s layers on the card", path.name, self._opened.get("way"), self._opened.get("layers") or "no")
                return
        except BaseException:
            self._end()
            raise

    def _held(self, command: list[str], built: Path | None) -> "tuple[subprocess.Popen, _Pipes]":
        """Start the engine from a thread that stays as long as it does: the system ends a program shut in with the thread
        that started it. That thread keeps the engine's folder for it, and ends an engine that fills it."""
        from .process_secrets import child_env

        made: queue.Queue[Any] = queue.Queue()

        def hold() -> None:
            used = None
            try:
                used = _use(built, fcntl.LOCK_SH) if built is not None else None
                self._bulbe_gate()
                process = subprocess.Popen(["/bin/sh", "-c", spare_memory.FIRST_TO_GO, "sh", *command], env=child_env({}), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
                try:
                    pipes = _Pipes(process)
                except BaseException:
                    process.kill()
                    raise
            except BaseException as why:  # noqa: BLE001 - raised again where the engine was asked for
                if used is not None:
                    os.close(used)
                made.put(why)
                return
            made.put((process, pipes))
            threading.Thread(target=pipes.listen, daemon=True, name="engine-answers").start()
            try:
                while not pipes.gone.wait(None if built is None else _LOOKED_AT_S):
                    with contextlib.suppress(OSError):
                        if _grown(built) > BUILT_BYTES:
                            logger.warning("The engine wrote more than the card's programs may weigh: it is ended")
                            pipes._kill()
            finally:
                process.wait()
                pipes.close()
                if used is not None:
                    os.close(used)

        threading.Thread(target=contextvars.copy_context().run, args=(hold,), daemon=True, name="engine-holds").start()
        one = made.get()
        if isinstance(one, BaseException):
            raise one
        return one

    # -- the requests ------------------------------------------------------

    def _ask(self, what: dict, within: float) -> Iterator[dict]:
        """What the engine answers to one request, piece by piece; the request ends with the one who reads it."""
        turn = _engine._TURN_CALL.get()
        stopped = turn.stopped if turn is not None and turn.stopped is not None else (lambda: False)
        while not self._voice.acquire(timeout=0.3):
            if stopped():
                raise _engine.CallStoppedError("the turn was stopped")
        up, heard, number, ended = self._process(), self._heard, next(self._numbers), True

        def wanted() -> None:
            if stopped():
                raise _engine.CallStoppedError("the turn was stopped")

        try:
            if up is None or heard is None:
                raise RuntimeError(f"the engine ended: {self._reason()}")
            try:
                heard.tell({"id": number, **what}, wanted)
            except BaseException:
                if heard.cut:
                    self._end(up)
                raise
            until, began, ended = time.monotonic() + within, heard.weighed, False
            while not ended:
                wanted()
                if time.monotonic() > until:
                    raise TimeoutError(f"the engine said nothing for {within:g} s")
                try:
                    one = heard.hear(0.3)
                except queue.Empty:
                    continue
                if one is None:
                    ended = True
                    raise RuntimeError(f"the engine ended: {self._reason()}")
                if heard.weighed - began > _ANSWER:
                    raise RuntimeError("the engine goes on and on: its answer is dropped")
                if one.get("id") != number:
                    continue
                ended = any(last in one for last in _LAST)
                until = time.monotonic() + within
                if "refused" in one:
                    raise RuntimeError(f"the engine refused the request: {str(one['refused'])[:2000]}")
                yield one
        finally:
            try:
                if not ended:
                    self._hush(up, heard, number)
            finally:
                self._voice.release()

    def _hush(self, up: tuple, heard: "_Pipes", number: int) -> None:
        """End a request nobody reads any more, or the engine with it when it does not."""
        until = time.monotonic() + _HUSH_WITHIN_S

        def in_time() -> None:
            if time.monotonic() > until:
                raise queue.Empty

        try:
            heard.tell({"stop": number}, in_time)
            while True:
                in_time()
                one = heard.hear(max(0.01, until - time.monotonic()))
                if one is None or (one.get("id") == number and any(last in one for last in _LAST)):
                    return
        except (queue.Empty, RuntimeError):
            logger.warning("The engine did not stop when it was asked to: it is ended")
            self._end(up)

    def _more(self, model: str, options: dict | None, think: bool | None) -> dict:
        more = super()._more(model, options, think)
        return {**more, _STILL: True} if think is False and self._process() is not None else more

    def _asked(self, payload: dict) -> dict[str, Any]:
        """A request in the shape of the other servers, as the engine reads it."""
        given = {**USUAL, **(self._opened.get("settings") or {}), **payload}
        asked = {ours: given[theirs] for theirs, ours in _NAMES.items() if given.get(theirs) is not None}
        # Words guessed ahead, for as long as the engine finds it faster. Read together, they give the model's numbers but
        # for their last bits: whoever asks for the same draw again has them read one by one.
        if not self._ahead or (isinstance(asked.get("seed"), int) and asked["seed"] >= 0):
            asked["ahead"] = False
        # No draw is the same as another unless it was asked to be.
        if not isinstance(asked.get("seed"), int) or asked["seed"] < 0:
            asked["seed"] = secrets.randbits(48)
        # A room below zero is one without an end.
        if not isinstance(asked.get("most"), int) or asked["most"] < 0:
            asked.pop("most", None)
        stops = payload.get("stop") or []
        now = time.localtime()
        asked.update(messages=payload["messages"], stops=[stops] if isinstance(stops, str) else [str(stop) for stop in stops],
                     now=[now.tm_year, now.tm_mon, now.tm_mday, now.tm_hour, now.tm_min, now.tm_sec])
        # An unfinished message of the assistant's, last: the engine writes on from its last word.
        last = payload["messages"][-1] if payload["messages"] else {}
        if (last.get("role") == "assistant" and isinstance(last.get("content"), str) and last["content"]
                and not last.get("tool_calls") and "on" in (self._opened.get("knows") or [])):
            asked.update(messages=payload["messages"][:-1], on=last["content"])
        for theirs, ours in (("tools", "tools"), ("chat_template_kwargs", "sets")):
            if payload.get(theirs):
                asked[ours] = payload[theirs]
        # Nothing to think: a family whose messages each say whom they are for is kept from one to itself. Its template
        # cannot ask for that, only for little. Not where tools are offered: its few words of thought are what makes it
        # take one, and without them it made an answer up.
        if payload.get(_STILL) and not payload.get("tools") and "still" in (self._opened.get("knows") or []):
            asked["still"] = True
        schema = (payload.get("response_format") or {}).get("schema")
        if schema is not None:
            asked["schema"] = schema
        # A thought past its budget is ended where it is written, and the reply goes on from it.
        turn = _engine._TURN_CALL.get()
        leave = getattr(turn.enough, "leave", None) if turn is not None else None
        if leave is not None and "thought" in (self._opened.get("knows") or []):
            asked["thought"] = leave()
        return asked

    def _pieces(self, payload: dict, timeout_s: float, ended: dict[str, Any]) -> Iterator[dict]:
        if self._process() is None:
            yield from super()._pieces(payload, timeout_s, ended)
            return
        calls: list[dict] = []
        self._told("engine", name="oo")
        for one in self._ask({"write": self._asked(payload)}, timeout_s):
            try:
                piece = self._piece(one, calls, ended)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(f"the engine said what means nothing: {exc}") from exc
            if piece is not None:
                yield piece
        yield {"message": {"tool_calls": calls}}

    def _piece(self, one: dict, calls: list[dict], ended: dict[str, Any]) -> dict | None:
        """What a line of an answer brings: a piece of text, or something to keep for its end."""
        if "reading" in one:
            self._told("reading", read=_count(one["reading"]["read"]), of=_count(one["reading"]["of"]))
        elif "read" in one:
            read = one["read"]
            self._told("read", read=_count(read["words"]), held=_count(read.get("held", 0)))
            ended.update(prompt_eval_count=_count(read["words"]), prompt_eval_duration=_nanoseconds(read["seconds"]))
            if read.get("loose"):
                logger.info("The answer is not held to all its schema asks: %s", ", ".join(map(_letters, read["loose"])))
        elif "call" in one:
            if len(calls) >= _CALLS:
                raise ValueError("calls without an end")
            _letters(one["call"]["name"])
            calls.append({"function": one["call"]})
        elif "written" in one:
            said = one["written"]
            turn = _engine._TURN_CALL.get()
            if said.get("cut") is True and turn is not None and hasattr(turn.enough, "closed"):
                turn.enough.closed = True
            ended.update(eval_count=_count(said["words"]), eval_duration=_nanoseconds(said["seconds"]), done_reason=_WHY.get(said["why"], "stop"))
        elif "text" in one or "thought" in one:
            return {"message": {"content": _letters(one.get("text", "")), "thinking": _letters(one.get("thought", "")), "sure": one.get("sure")}}
        return None

    def _given_back(self, model: str, why: Exception) -> InferenceBackend | None:
        """Ollama, for a model of its own that this engine refused: it runs it from now on, for a while. None for a file
        that is not Ollama's, or when Ollama does not answer."""
        name = _engine.ollama_name(model)
        if self._lender is None or not self._is_lent(name) or not self._ask_lender("there", self._lender.health_check)[1]:
            return None
        logger.warning("%s is left to Ollama: %s", name, why)
        self._lent_said[name] = (time.monotonic() + GIVEN_BACK_FOR_S, None)
        return self._lender

    def stream(self, model: str, messages: list[dict] | None = None, options: dict | None = None, keep_alive: str = "30m",
               think: bool | None = None, images: list | None = None) -> Generator[StreamChunk, None, None]:
        place = self._place_of(model)
        if place is not self:
            yield from place.stream(model, messages, options, keep_alive, think, images)
            return
        try:
            yield from self._written(model, messages, options, keep_alive, think, images)
        except NotOpened as why:
            # Refused before a word was written: the same request, asked whole of the other.
            other = self._given_back(model, why)
            if other is None:
                raise
            yield from other.stream(model, messages, options, keep_alive, think, images)

    def _written(self, model: str, messages: list[dict] | None, options: dict | None, keep_alive: str, think: bool | None,
                 images: list | None) -> Generator[StreamChunk, None, None]:
        if self._someone_elses():
            yield from super().stream(model, messages, options, keep_alive, think, images)
            return
        turn = _engine._TURN_CALL.get()
        if think is None and turn is not None:
            think = turn.think
        engine_options, schema, tools = _engine._split_extras(options)
        engine_options, within = _engine._pop_timeout(engine_options)
        if images:
            messages = _engine._inject_images(list(messages or []), images)
        with self._serving(model, options, turn.stopped if turn is not None else None):
            self._provenance_gate(model)
            ended: dict[str, Any] = {}
            payload = self._payload(model, list(messages or []), engine_options, schema, tools, think)
            for piece in self._pieces(payload, within or FIRST_WORD_WITHIN_S, ended):
                message = piece["message"]
                if message.get("tool_calls"):
                    ended["tool_calls"] = len(message["tool_calls"])
                if message.get("content") or message.get("thinking"):
                    yield StreamChunk(content=message["content"], thinking=message["thinking"], model=model)
            yield StreamChunk(done=True, model=model, extra=ended)

    def generate(self, model: str, messages: list[dict] | None = None, options: dict | None = None, keep_alive: str = "30m",
                 think: bool | None = None, images: list | None = None, prompt: str | None = None) -> ChatResponse:
        place = self._place_of(model)
        if place is not self:
            return place.generate(model, messages, options, keep_alive, think, images, prompt)
        if images and not self._someone_elses():
            said = [*(messages or []), *([{"role": "user", "content": str(prompt)}] if prompt is not None else [])]
            messages, prompt = _engine._inject_images(said, images), None
        try:
            return super().generate(model, messages, options, keep_alive, think, images, prompt)
        except NotOpened as why:
            other = self._given_back(model, why)
            if other is None:
                raise
            return other.generate(model, messages, options, keep_alive, think, None if prompt is None else images, prompt)

    def chances(self, model: str, messages: list[dict], among: list[str], options: dict | None = None) -> list[float] | None:
        """The chance of each word ``among`` to open the answer, thinking left out; None when another server answers, an
        engine built before knows nothing of it, or one of them is no single word of this model."""
        place = self._place_of(model)
        if place is not self:
            return place.chances(model, messages, among, options)
        if self._someone_elses() or not among:
            return None
        turn = _engine._TURN_CALL.get()
        given, _schema, _tools = _engine._split_extras(options)
        given, within = _engine._pop_timeout(given)
        read: dict = {}
        try:
            with self._serving(model, options, turn.stopped if turn is not None else None):
                self._provenance_gate(model)
                asked = {**self._asked(self._payload(model, list(messages), given, None, None, False)), "among": list(among), "most": 0}
                for one in self._ask({"write": asked}, within or FIRST_WORD_WITHIN_S):
                    read = one.get("read") or read
        except NotOpened as why:
            other = self._given_back(model, why)
            if other is None:
                raise
            return other.chances(model, messages, among, options)
        except RuntimeError as why:
            if "no single word" not in str(why):
                raise
        said = read.get("among") if isinstance(read, dict) else None
        if not isinstance(said, list) or len(said) != len(among) or not all(isinstance(one, int | float) and 0 <= one <= 1 for one in said):
            return None
        return [float(one) for one in said]

    def embed(self, model: str, text: str, timeout: float | None = None) -> list[float] | None:
        many = self.embed_many(model, [text], timeout)
        return many[0] if many else None

    def embed_many(self, model: str, texts: list[str], timeout: float | None = None) -> list[list[float]] | None:
        """One vector a text, from a file made for it; None for any other, or when another server answers."""
        place = self._place_of(model)
        if place is not self:
            return place.embed_many(model, texts, timeout)
        if self._someone_elses() or self.capabilities(model) != ("embedding",):
            return None
        try:
            return self._vectors_of(model, texts, timeout)
        except NotOpened as why:
            other = self._given_back(model, why)
            if other is None:
                raise
            return other.embed_many(model, texts, timeout)

    def _vectors_of(self, model: str, texts: list[str], timeout: float | None) -> list[list[float]]:
        with self._serving(model, None, None):
            self._provenance_gate(model)
            made: list[list[float]] = []
            for at in range(0, len(texts), _TEXTS):
                some = [str(text) for text in texts[at:at + _TEXTS]]
                for one in self._ask({"vector": {"texts": some}}, timeout or FIRST_WORD_WITHIN_S):
                    made.extend(one.get("vectors") or [])
        if len(made) != len(texts) or not all(isinstance(one, list) and all(isinstance(number, int | float) for number in one) for one in made):
            raise RuntimeError(f"{model} gave another number of vectors than it was given texts")
        return made


class _Pipes:
    """The two pipes of an engine, which may say anything: what it says waits as it was said and is read one line at a
    time, and what it is told goes as fast as it listens, while the one who tells can still be stopped."""

    def __init__(self, process: subprocess.Popen):
        self._process = process
        self._lines: collections.deque[bytes] = collections.deque()
        self._weight = 0
        self._over = False
        self._news = threading.Condition()
        self._telling = threading.Lock()
        # It was ended, or is about to be.
        self.gone = threading.Event()
        # One of our own, closed by nobody else: another file never takes its number while it is written to.
        self._to: int | None = os.dup(process.stdin.fileno())
        os.set_blocking(self._to, False)
        # A line went in part: no other can follow it.
        self.cut = False
        self.weighed = 0

    def listen(self) -> None:
        """Take what the engine says until it says nothing more, then see that it is gone."""
        try:
            with self._process.stdout as said:
                for line in iter(lambda: said.readline(_LINE), b""):
                    # A line that has no end is no answer.
                    if not line.endswith(b"\n"):
                        break
                    with self._news:
                        # The engine waits for who reads.
                        while self._process.poll() is None and self._lines and (len(self._lines) >= _WAITING or self._weight + len(line) > _WEIGHT):
                            self._news.wait(0.1)
                        self._lines.append(line)
                        self._weight += len(line)
                        self._news.notify_all()
        except (OSError, ValueError) as exc:
            logger.debug("The engine's answers ended: %s", exc)
        finally:
            self._kill()
            self.gone.set()
            with self._news:
                self._over = True
                self._news.notify_all()

    def hear(self, within: float) -> dict | None:
        """The next thing said; None once there will be nothing else. ``queue.Empty`` when nothing came in time."""
        with self._news:
            if not self._news.wait_for(lambda: self._lines or self._over, within):
                raise queue.Empty
            if not self._lines:
                return None
            line = self._lines.popleft()
            self._weight -= len(line)
            self._news.notify_all()
        self.weighed += len(line)
        try:
            one = json.loads(line)
        except (ValueError, RecursionError):
            one = None
        if isinstance(one, dict):
            return one
        # What says this is not our engine any more.
        self._kill()
        with self._news:
            self._lines.clear()
            self._weight, self._over = 0, True
            self._news.notify_all()
        return None

    def qsize(self) -> int:
        return len(self._lines)

    def tell(self, what: dict, wanted: Callable[[], None]) -> None:
        """One line to the engine; ``wanted`` raises when nobody wants it told any more."""
        line = json.dumps(what, ensure_ascii=False).encode("utf-8", errors="replace") + b"\n"
        if len(line) > _ASKED:
            raise RuntimeError(f"the request is too large: {len(line) >> 20} MB, where {_ASKED >> 20} may be told; fewer pictures, or smaller ones")
        left, until = memoryview(line), time.monotonic() + _TOLD_WITHIN_S
        with self._telling:
            if self._to is None:
                raise RuntimeError("the engine does not listen any more")
            ready = select.poll()
            ready.register(self._to, select.POLLOUT)
            try:
                while left:
                    wanted()
                    self.cut = len(left) < len(line)
                    if ready.poll(200):
                        left = left[os.write(self._to, left[:65536]):]
                        until = time.monotonic() + _TOLD_WITHIN_S
                    elif time.monotonic() > until:
                        raise RuntimeError("the engine does not listen any more")
                self.cut = False
            except OSError as exc:
                raise RuntimeError(f"the engine does not listen any more: {exc}") from exc

    def close(self) -> None:
        with self._telling:
            if self._to is not None:
                os.close(self._to)
                self._to = None

    def _kill(self) -> None:
        if self._process.poll() is None:
            # All that is shut in with it: it is the only one of its group.
            with contextlib.suppress(OSError):
                os.killpg(self._process.pid, signal.SIGKILL)


def _letters(said: Any) -> str:
    if not isinstance(said, str):
        raise TypeError("a text that is none")
    # Half a letter is no letter: it would go out in no answer.
    return said.encode("utf-8", errors="replace").decode("utf-8")


def _count(said: Any) -> int:
    if not isinstance(said, int) or not 0 <= said < 2 ** 53:
        raise ValueError("a count that is none")
    return said


def _nanoseconds(said: Any) -> int:
    if not isinstance(said, int | float) or not 0 <= said < 1e9:
        raise ValueError("a time that is none")
    return int(said * 1e9)
