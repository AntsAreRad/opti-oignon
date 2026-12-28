#!/usr/bin/env python3
"""What a run is doing at this moment, for whoever watches it: what the model reads or writes and how fast, the tool at
work and on what, how full the context is.

It is told by the engine (``heard``), by the dispatch of the tools (``tool``) and by the loop's events (``event``), and
read by the run's status. It is a view alone: nothing of the run reads it, and a run nobody watches goes the same way.
"""

import threading
import time
from typing import Any, Callable

# The end of what is being written that is shown, and the longest thing a tool is said to work on.
_SAID, _ON = 400, 200
# The longest text of a change that travels with a call's beginning, on each side.
EDIT = 20_000
# What says best on what each call works, among its arguments, in this order.
_MAINLY = ("command", "path", "query", "pattern", "url", "description", "prompt", "action", "name")
_CHARS = 4


def _sound(text: Any) -> str:
    """``text`` as it can be sent: half a letter, which no encoding takes, gives way to a mark."""
    return str(text).encode("utf-8", "replace").decode("utf-8")


def works_on(arguments: Any) -> str:
    """What a call works on, on one row: its command, its file, its question."""
    given = arguments if isinstance(arguments, dict) else {}
    for name in _MAINLY:
        value = given.get(name)
        if isinstance(value, str) and value.strip():
            row = " ".join(_sound(value[:4 * _ON]).split())
            return row if len(row) <= _ON else row[:_ON - 3] + "..."
    return ""


def edit(name: str, arguments: Any) -> dict[str, Any] | None:
    """The change a call asks for, when it is one to a file; None for any other, or for one too long to be carried."""
    given = arguments if isinstance(arguments, dict) else {}
    old, new = {"str_replace": ("old_str", "new_str"), "create_file": ("", "content")}.get(name, ("", ""))
    path, before = given.get("path"), given.get(old, "") if old else ""
    after = given.get(new, "" if old else None)
    if not new or not all(isinstance(one, str) for one in (path, before, after)) or max(len(before), len(after)) > EDIT:
        return None
    return {"path": path, "old": before, "new": after, "whole": name == "create_file"}


class Live:
    """One run at a time, told from the run's threads and read from any other."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self.begins("", 0)

    def begins(self, model: str, rounds: int) -> None:
        with self._lock:
            self._doing, self._since = "starting", self._clock()
            self._model, self._engine, self._most = model, "", rounds
            self._tool: tuple[str, str] | None = None
            self._reading: dict[str, int] = {}
            self._context: dict[str, int] = {}
            self._said = ""
            self._written, self._first = 0.0, None
            self._sure: tuple[float, int] = (0.0, 0)
            self._last: dict[str, float] = {}
            self._total = {"read": 0, "written": 0}
            self._limit = 0

    def _now(self, doing: str) -> None:
        if doing != self._doing:
            self._doing, self._since = doing, self._clock()

    def heard(self, what: str, data: dict[str, Any]) -> None:
        """What an engine says of an answer as it makes it: ``engine``, ``reading``, ``read``, ``piece``, ``ended``;
        and, before it is asked, the ``limit`` of the thought that comes with it."""
        with self._lock:
            if what == "limit":
                self._limit = int(data.get("tokens") or 0)
            elif what == "engine":
                self._engine = str(data.get("name") or "")
                self._reading, self._said, self._written, self._first, self._sure = {}, "", 0.0, None, (0.0, 0)
                self._now("reading")
            elif what in ("reading", "read"):
                self._reading.update({key: value for key, value in data.items()
                                      if key in ("read", "of", "held") and isinstance(value, int)})
            elif what == "piece":
                text = str(data.get("text") or "")
                if not text:
                    return
                self._now("thinking" if data.get("thought") else "writing")
                if self._first is None:
                    self._first = self._clock()
                # A sign of a script written without spaces is a token of its own.
                dense = sum(sign > "\u2e7f" for sign in text)
                self._written += dense + (len(text) - dense) / _CHARS
                self._said = (self._said + _sound(text))[-_SAID:]
                sure = data.get("sure")
                if isinstance(sure, int | float) and 0 <= sure <= 1:
                    self._sure = (self._sure[0] + sure, self._sure[1] + 1)
            elif what == "ended":
                for key, count, spent in (("read", "prompt_eval_count", "prompt_eval_duration"),
                                          ("written", "eval_count", "eval_duration")):
                    number, took = data.get(count), data.get(spent)
                    if isinstance(number, int) and number > 0:
                        # What the engine still held was not read again.
                        number -= min(self._reading.get("held", 0), number - 1) if key == "read" else 0
                        self._last[key] = number
                        self._total[key] += number
                        self._last.pop(f"{key}_speed", None)
                        if isinstance(took, int | float) and took > 0:
                            self._last[f"{key}_speed"] = round(number / (took / 1e9), 1)

    def tool(self, name: str, arguments: Any) -> None:
        with self._lock:
            self._tool = (_sound(name)[:80], works_on(arguments))
            self._doing, self._since = "tool", self._clock()

    def tool_ended(self) -> None:
        with self._lock:
            self._tool = None
            self._now("reading")

    def event(self, kind: str, data: dict[str, Any]) -> None:
        with self._lock:
            if kind == "round_start":
                self._tool = None
                self._doing, self._since = "reading", self._clock()
            elif kind in ("context", "compaction"):
                used = data.get("used", data.get("after"))
                if isinstance(used, int):
                    self._context["used"] = used
                self._context.update({key: data[key] for key in ("room", "window", "full") if isinstance(data.get(key), int)})
                if kind == "compaction":
                    self._context["compacted"] = self._context.get("compacted", 0) + 1

    def spent(self) -> dict[str, Any]:
        """The tokens of the run, and those of its last answer: counts alone, for once it has ended."""
        with self._lock:
            return {"last": dict(self._last), "total": dict(self._total)} if self._last else {}

    def view(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            out: dict[str, Any] = {"doing": self._doing, "seconds": round(now - self._since, 1), "model": self._model,
                                   "engine": self._engine, "most_rounds": self._most}
            if self._tool is not None:
                out["tool"], out["on"] = self._tool
            if self._doing == "reading" and self._reading:
                out["reading"] = dict(self._reading)
            if self._doing in ("thinking", "writing"):
                out["said"] = self._said
                out["written"] = int(self._written)
                spent = now - (self._first if self._first is not None else now)
                # Of the first moments a speed says nothing.
                if spent >= 0.5:
                    out["speed"] = round(self._written / spent, 1)
                if self._doing == "thinking" and self._limit:
                    out["limit"] = self._limit
                if self._sure[1]:
                    out["sure"] = round(self._sure[0] / self._sure[1], 3)
            if self._last:
                out["last"], out["total"] = dict(self._last), dict(self._total)
            if self._context:
                out["context"] = dict(self._context)
            return out
