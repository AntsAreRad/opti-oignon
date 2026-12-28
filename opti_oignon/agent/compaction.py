#!/usr/bin/env python3
"""Keep a run inside its model's window, without losing what it did.

Two steps, the cheaper first, and only when the window is nearly full, so
that between two of them the engine reads its cached prompt again:

1. The oldest tool results give way to a line that says where each is kept.
2. If that is not enough, the oldest rounds become one record: the files
   read and changed, the commands and how they ended, the calls refused, the
   list of steps, and the first words of each reply.

The record is written by this module from the calls themselves, never by a
model: it holds nothing that did not happen, and it is rebuilt whole each
time, so it does not fade from one compaction to the next. The rounds it
replaces are written, whole, in the workspace, where the model can read them.

Nothing compacted gains authority. The task stays the message it was, and
the record is untrusted data, of every kind of source its rounds held: a
text a tool read that claims to speak for the user is still a tool's text.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from . import forecast, handover, notebook, untrusted_context
from . import tools as agent_tools

logger = logging.getLogger(__name__)
checkpoint_before_apply = True

HISTORY = ".agent/history"
# Shares of the room, the window less what is kept for the reply: compact above the first, down to the second.
FULL = 0.80
AFTER = 0.45
RECORD = 0.15
# The notebook's own share, in the record and at the start of a task (``agent.notebook``).
NOTES = 1 / 15
# Once compacted, a thread that still holds more than this share two rounds running has no room left to work in: the
# run is to wrap up (``agent.handover``). One long result fills a small window for a round, and goes at the next.
TIGHT = 0.65
# What another conversation must free, as a share of the room, for wrapping up to be worth it: what every one of them
# starts with fills a small window by itself, and stays.
GAIN = 1 / 3
# Rounds kept as they are, while they fit; the last one always is.
RECENT = 3
CHARS_PER_TOKEN = 3.0
_REPLY = 4096
_EXIT = re.compile(r"\[exit code: (-?\d+)\]")
_NOTEBOOK = "A line says what was decided, never that it was right; a later line wins over an earlier one:"
# What a tool brings to read, when it is not only a tool's own words.
_BRINGS = {agent_tools.TOOL_WEB_SEARCH: untrusted_context.SOURCE_WEB, agent_tools.TOOL_VIEW: untrusted_context.SOURCE_FILE,
           agent_tools.TOOL_GREP: untrusted_context.SOURCE_FILE, agent_tools.TOOL_MANAGE_MEMORY: untrusted_context.SOURCE_MEMORY,
           agent_tools.TOOL_MANAGE_SKILLS: untrusted_context.SOURCE_SKILL,
           agent_tools.TOOL_MYCELIUM_SEARCH: untrusted_context.SOURCE_RETRIEVED}
_SAID = "What you said"
_READS = {agent_tools.TOOL_VIEW}
_KNOWN = {schema.name for schema in agent_tools.ALL_SCHEMAS}
_WRITES = {agent_tools.TOOL_CREATE_FILE: "written", agent_tools.TOOL_STR_REPLACE: "edited"}


_short = notebook.short


def _ended(text: str) -> str:
    """How a command ended, as the sandbox words it: it names an exit code only when that is not zero."""
    for start, said in (("BLOCKED:", "refused by the sandbox"), ("TIMEOUT:", "timed out"), ("Error:", "not run")):
        if text.startswith(start):
            return said
    code = _EXIT.findall(text)
    return f"exit code {code[-1]}" if code else "succeeded"


def _spans(numbers: list[int]) -> str:
    """``numbers``, in order, as a reader says them: "1 to 6, 8"."""
    runs: list[list[int]] = []
    for number in numbers:
        if runs and number == runs[-1][1] + 1:
            runs[-1][1] = number
        else:
            runs.append([number, number])
    return ", ".join(str(low) if low == high else f"{low} to {high}" for low, high in runs)


@dataclass
class _Round:
    number: int
    start: int
    end: int = 0
    said: str = ""
    calls: list[tuple[str, dict[str, Any], Any]] = field(default_factory=list)
    observed: int | None = None
    masked: bool = False
    kept: bool = False      # its results were written in the workspace, whole


class Keeper:
    """The window of one run: what it holds, when it is full, and what gives way."""

    def __init__(self, window: int, *, sandbox: Any = None, tools: Any = None, rows: bool = False) -> None:
        self.window = int(window)
        self.room = self.window - min(_REPLY, self.window // 4)
        self._sandbox = sandbox
        self._tools = len(str(tools or "")) / CHARS_PER_TOKEN
        self._measured: tuple[int, int] | None = None
        self._rounds: list[_Round] = []
        self._folded: list[_Round] = []
        self._record: int | None = None
        self._kinds: set[str] = set()
        self._kept: list[str] = []
        self._sources: set[str] = set()
        self._read = 0
        self._last: int | None = None      # the rounds left to a run told to wrap up
        self._tight = 0                      # the rounds running it was too full once shortened
        self._cut = 0
        self._steps = forecast.Steps(str(time.time_ns()))
        self._rows = rows                    # whether the run's rows are kept in the workspace
        self._times = [0.0, 0.0]            # when the round began, and when its reply was whole
        self.foretold: forecast.Forecast | None = None      # the last round's
        self._start = 0                      # the characters the thread began with
        kept = self._held()
        # A notebook that could not be read is not an empty one: this run then writes none over it.
        self._unread = kept is None
        self.notebook = notebook.Notebook(kept or "", untrusted_context.UNTRUSTED_SOURCES)

    # -- What fits -------------------------------------------------------------------------------------------------

    def limits(self, cfg: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """``cfg`` with a result, and a round's results, held to what this window can take."""
        share = int(self.room * CHARS_PER_TOKEN / 4)
        return ({**cfg, "obs_max_bytes": min(int(cfg["obs_max_bytes"]), share)},
                min(int(cfg["round_obs_budget"]), share))

    def fitted(self, documents: Any) -> Any:
        """``documents`` held together to a quarter of the room, each keeping its end cut and saying so."""
        if not documents:
            return documents
        left, out = int(self.room * CHARS_PER_TOKEN / 4), []
        for position, (kind, text) in enumerate(documents):
            share = max(200, left // (len(documents) - position))
            if len(text) > share:
                text = text[:share] + f"\n[cut: {len(text) - share} more characters did not fit]"
            left -= len(text)
            out.append((kind, text))
        return out

    @staticmethod
    def _chars(messages: list[dict[str, Any]]) -> int:
        return sum(len(m["content"]) for m in messages if isinstance(m.get("content"), str))

    def measured(self, messages: list[dict[str, Any]], tokens: Any) -> None:
        """What the engine counted for ``messages`` as it read them; ignored when it is no count."""
        self._times[1] = time.monotonic()
        if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0:
            self._measured = (tokens, self._chars(messages))

    def used(self, messages: list[dict[str, Any]]) -> float:
        """The tokens ``messages`` take: the engine's last count, and an estimate of what changed since."""
        chars = self._chars(messages)
        if self._measured is None:
            return chars / CHARS_PER_TOKEN + self._tools
        tokens, then = self._measured
        return max(0.0, tokens + (chars - then) / CHARS_PER_TOKEN)

    def fill(self, messages: list[dict[str, Any]]) -> dict[str, int]:
        """How full the thread is, in tokens, for whoever watches it: what it takes, what it may, when it is compacted."""
        return {"used": int(self.used(messages)), "room": self.room, "window": self.window, "full": int(FULL * self.room)}

    def _fixed(self) -> float:
        """The tokens the thread began with, its tools included, counted as the engine counted the last ones."""
        if self._measured is None:
            return self._start / CHARS_PER_TOKEN + self._tools
        tokens, then = self._measured
        tools = self._tools * CHARS_PER_TOKEN
        return tokens * (self._start + tools) / max(1.0, then + tools)

    # -- What happened ---------------------------------------------------------------------------------------------

    def opened(self, number: int, messages: list[dict[str, Any]]) -> None:
        """A round begins: what is appended from here on is its own."""
        if self._rounds:
            self._rounds[-1].end = len(messages)
        elif not self._folded:
            self._start = self._chars(messages)
        self._rounds.append(_Round(number, len(messages)))
        self._times = [time.monotonic()] * 2
        # Rounds folded since the last time shorten the thread: all of it is then read again.
        for message in messages[self._read if self._read <= len(messages) else 0:]:
            if message.get("role") != "assistant":
                self._sources |= untrusted_context.sources_present(message.get("content"))
        self._read = len(messages)

    def closed(self, said: str, calls: list[Any], results: list[Any], observed: int | None) -> None:
        """A round's reply, its calls with their results, and where its results lie."""
        one = self._rounds[-1]
        one.said, one.observed = said, observed
        self._cut = self._cut if not calls else 0
        paired = len(calls) == len(results) and all(c.name == r.tool_name for c, r in zip(calls, results))
        arguments = [c.arguments if isinstance(c.arguments, dict) else {} for c in calls] if paired else [{}] * len(
            results)
        one.calls = [(r.tool_name, given, r) for r, given in zip(results, arguments)]
        self._sources |= {_BRINGS[name] for name, _given, result in one.calls if name in _BRINGS and result.executed}
        # A call written in the reply's own text holds a file's words, not the model's.
        for call in calls:
            raw = getattr(call, "raw", "")
            if getattr(call, "source", "native") == "native" or not isinstance(raw, str) or not raw:
                continue
            said = said.replace(raw, "\n") if raw in said else ""
        self._noted(said, [self._seen(*call) for call in one.calls])
        self._step(said)

    def _step(self, said: str) -> None:
        """The round's row, and what became of what its reply expected of the command it called."""
        one, began, replied = self._rounds[-1], *self._times
        ends = [(name, given, _ended(str(r.observation or "")) if r.executed else "refused", str(r.observation or ""))
                for name, given, r in one.calls]
        ran = [(ended, printed) for name, _given, ended, printed in ends if name == agent_tools.TOOL_BASH]
        wished, self.foretold = forecast.expected(said), None
        if wished and len(ran) == 1:
            self.foretold = forecast.Forecast(wished, forecast.judge(wished, *ran[0]), ran[0][0])
        elif wished:
            # With no command, or several, nobody can say which one it is about.
            self.foretold = forecast.Forecast(wished, forecast.UNJUDGED, "")
        self._steps.add(one.number, [(name, str(given), ended, notebook.steady(printed),
                                      name in _WRITES or name == agent_tools.TOOL_BASH)
                                     for name, given, ended, printed in ends],
                        self.foretold, replied - began, time.monotonic() - replied)
        if not self._rows:
            return
        try:
            # A run that only plans keeps no rows: it is offered nothing to write with.
            self._sandbox.create_file(self._steps.path, self._steps.text())
        except Exception:
            logger.debug("the run's rows could not be kept", exc_info=True)

    def answered(self, said: str) -> None:
        """The run's last reply, which calls nothing."""
        self._noted(said, [])

    def _noted(self, said: str, seen: list[notebook.Seen]) -> None:
        if self.notebook.read(self._rounds[-1].number, said, seen) and not self._unread:
            text = self.notebook.file(self._sources)
            try:
                # A run that only plans writes nothing else (agent.plan).
                put = getattr(self._sandbox, "keep_notes", None)
                put(text) if callable(put) else self._sandbox.create_file(notebook.PATH, text)
            except Exception:
                logger.debug("the notebook could not be kept", exc_info=True)

    @staticmethod
    def _seen(name: str, given: dict[str, Any], result: Any) -> notebook.Seen:
        """A call as the notebook tells it."""
        if not result.executed:
            return notebook.Seen(f"{_short(name, 40)} was refused")
        text = str(result.observation or "")
        way = notebook.steady(text)
        mark = (name, notebook.digest(given), way)
        if name == agent_tools.TOOL_BASH:
            command, ended = str(given.get("command") or ""), _ended(text)
            rows = [row for row in _EXIT.sub("", text).splitlines() if row.strip()]
            failed = "" if ended == "succeeded" else f"{ended}; {_short(rows[-1] if rows else 'no output', 100)}"
            return notebook.Seen(f"`{_short(command, 100)}`", ended, command, failed, way, mark)
        return notebook.Seen(f"{_short(name, 40)} {_short(given.get('path'), 80)}".strip(), mark=mark)

    # A second pass is told of the notebook as the run was: its lines are no verdict.
    verdict_words = staticmethod(notebook.verdict_words)

    def stalled(self) -> tuple[bool, str]:
        """Whether the run is to end, its rounds having brought nothing new, and what it is to be told before."""
        said = self.notebook.stalled()
        return said == "over", notebook.STUCK if said == "told" else ""

    # What a run is told when it is to wrap up.
    WRAP = handover.WRAP

    def wrapped(self, said: str) -> bool:
        """Whether ``said``, the last reply of a run told to wrap up, leaves the task unfinished: it does, unless it
        says otherwise in so many words."""
        return self._last is not None and not handover.finished(said)

    def full(self, messages: list[dict[str, Any]], compacted: Any) -> str:
        """After a round: "" while there is room, "told" when the run is to wrap up, "over" when it is to end."""
        if self._last is not None:
            self._last -= 1
            return "over" if self._last <= 0 else ""
        used = self.used(messages)
        tight = used > (TIGHT if compacted else FULL) * self.room and used - self._fixed() > GAIN * self.room
        self._tight = self._tight + 1 if tight else 0
        if self._tight < 2:
            return ""
        self._last = handover.LAST
        return "told"

    def cut(self, messages: list[dict[str, Any]], said: str, was: bool) -> bool:
        """After a round that called nothing: when the engine ended the reply for want of room (``was``), its
        beginning stays, the model is told, and the run goes on; False when it did not, or a second time running."""
        self._cut = self._cut + 1 if was else 0
        if self._cut != 1:
            return False
        self.closed(said, [], [], None)
        kept = said[:handover.CUT_KEPT] + (" [...]" if len(said) > handover.CUT_KEPT else "")
        messages[-1] = {**messages[-1], "content": kept}
        messages.append({"role": "user", "content": handover.CUT})
        return True

    def handover(self, words: str) -> Any:
        """What the run that goes on is given; None when nothing was done."""
        rounds = [one for one in [*self._folded, *self._rounds] if one.calls]
        if not rounds:
            return None
        parts, changed = self._parts(rounds)
        # What the run said is in its notebook and in its last words.
        rows = self._bounded([(title, rows) for title, rows in parts if title != _SAID])
        head = f"Rounds {rounds[0].number} to {rounds[-1].number}, written by the harness from the calls themselves."
        return handover.leave(self._sandbox, account="\n".join([head, *rows]), changed=changed, words=words,
                              notes=self.notebook.text(int(self.room * CHARS_PER_TOKEN * NOTES)),
                              sources=self._sources | self._kinds | self.notebook.sources)

    def _held(self) -> str | None:
        """The notebook an earlier task left in the workspace; "" when there is none, None when that cannot be told."""
        return "" if self._sandbox is None else notebook.held(self._sandbox)

    def _notes(self) -> str:
        """The notebook's lines for the model, or nothing where it is not handed them."""
        return self.notebook.text(int(self.room * CHARS_PER_TOKEN * NOTES)) if notebook.handed() else ""

    def remembered(self) -> list[tuple[str, str]]:
        """The notebook as a document of the task, with every kind of source it was written after; none when empty."""
        text = self._notes()
        if not text:
            return []
        return [(untrusted_context.SOURCE_TOOL, (
            f"The notebook of the earlier tasks here ({notebook.PATH}), which any program run here could have changed. "
            f"{_NOTEBOOK}\n{text}")),
                *((kind, "(a source of this kind had been read when the notebook was written)")
                  for kind in sorted(self.notebook.sources - {untrusted_context.SOURCE_TOOL}))]

    @staticmethod
    def shown(calls: list[Any]) -> str:
        """A round's native calls in words: the engine hands them apart from the reply, whose text says nothing."""
        return "the calls these results answer:\n" + "\n".join(
            f"{number}. {_short(call.name, 60)} {_short(call.arguments, 400)}" for number, call in enumerate(calls, 1))

    # -- What gives way --------------------------------------------------------------------------------------------

    def fit(self, messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Compact ``messages`` in place when the window is nearly full; what was done, or None."""
        before = self.used(messages)
        if before <= FULL * self.room or len(self._rounds) < 2:
            return None
        self._rounds[-1].end = len(messages)
        target = AFTER * self.room
        masked = self._mask(messages, target)
        folded = 0
        for recent in range(min(RECENT, len(self._rounds) - 1), 0, -1):
            if self.used(messages) <= target:
                break
            folded += self._fold(messages, len(self._rounds) - recent)
        if not masked and not folded:
            return None
        self.notebook.forget({one.number for one in self._folded} | {one.number for one in self._rounds if one.masked})
        return {"masked": masked, "folded": folded, "before": int(before), "after": int(self.used(messages)),
                "window": self.window}

    def _write(self, name: str, text: str) -> str | None:
        """Keep ``text`` in the workspace; its path, or None when nothing can be written there."""
        path = f"{HISTORY}/{name}"
        try:
            said = self._sandbox.create_file(path, text)
        except Exception:
            logger.debug("the run's history could not be kept", exc_info=True)
            return None
        return path if isinstance(said, str) and said and not said.startswith("Error") else None

    def _mask(self, messages: list[dict[str, Any]], target: float) -> int:
        done = 0
        for one in self._rounds[:-1]:
            if self.used(messages) <= target:
                break
            if one.masked or one.observed is None:
                continue
            message = messages[one.observed]
            self._kinds |= untrusted_context.sources_present(message["content"])
            whole = "\n\n".join(f"{name} {given}\n{result.observation}" for name, given, result in one.calls)
            path = self._write(f"round_{one.number}.txt", whole)
            names = ", ".join(name if name in _KNOWN else "another" for name, _given, _result in one.calls)
            where = f"; read {path} if you need them" if path else ""
            stub = f"[the results of round {one.number} ({names}) gave way to newer ones{where}]"
            if len(stub) < len(message["content"]):
                messages[one.observed] = {**message, "content": stub}
                one.masked, one.kept = True, path is not None
                done += 1
        return done

    def _fold(self, messages: list[dict[str, Any]], count: int) -> int:
        """Replace the ``count`` oldest rounds by the record."""
        gone, self._rounds = self._rounds[:count], self._rounds[count:]
        if not gone:
            return 0
        start, end = gone[0].start, gone[-1].end
        for message in messages[start:end]:
            if message.get("role") != "assistant":
                self._kinds |= untrusted_context.sources_present(message.get("content"))
        replies = "\n\n".join(f"Round {one.number}\n{one.said}" for one in gone if one.said.strip())
        if replies:
            path = self._write(f"replies_{gone[0].number}_{gone[-1].number}.txt", replies)
            self._kept += [path] if path else []
        self._folded += gone
        first = start if self._record is None else self._record
        record = self._message()
        messages[first:end] = [record]
        self._record = first
        shift = end - first - 1
        for one in self._rounds:
            one.start, one.end = one.start - shift, one.end - shift
            one.observed = None if one.observed is None else one.observed - shift
        return len(gone)

    def _message(self) -> dict[str, Any]:
        items = [(untrusted_context.SOURCE_TOOL, self._text())]
        items += [(kind, "(a source of this kind was read in the rounds of the record)")
                  for kind in sorted(self._kinds - {untrusted_context.SOURCE_TOOL})]
        return untrusted_context.untrusted_message_many(items)

    @staticmethod
    def _parts(rounds: list[_Round]) -> tuple[list[tuple[str, list[str]]], list[str]]:
        """What ``rounds`` did, in titled lists, and the files their editing tools changed."""
        changed: dict[str, list[str]] = {}
        read: dict[str, None] = {}
        ran, refused, said, todo = [], [], [], []
        for one in rounds:
            for name, given, result in one.calls:
                path = _short(given.get("path"), 160)
                if not result.executed:
                    refused.append(f"round {one.number}: {name} {_short(given, 120)}: {_short(result.reason, 80)}")
                elif name in _WRITES and not str(result.observation).startswith("Error"):
                    changed.setdefault(path, []).append(f"{_WRITES[name]} in round {one.number}")
                elif name in _READS:
                    read[path] = None
                elif name == agent_tools.TOOL_TODO:
                    todo = [f"[{_short(item.get('status'), 12)}] {_short(item.get('content'), 160)}"
                            for item in (given.get("todos") or []) if isinstance(item, dict)]
                else:
                    text = str(result.observation or "")
                    rows = [row for row in _EXIT.sub("", text).splitlines() if row.strip()]
                    ending = f"{_ended(text)}; " if name == agent_tools.TOOL_BASH else ""
                    what = given.get("command") if name == agent_tools.TOOL_BASH else given
                    ran.append(f"round {one.number}: {name} {_short(what, 160)} -> {ending}"
                               f"{_short(rows[-1] if rows else 'no output', 160)}")
            if one.said.strip():
                said.append(f"round {one.number}: {_short(one.said, 240)}")
        return [
            ("Files changed", [f"{path}: {', '.join(how[-3:])}" for path, how in changed.items()]),
            ("Your list of steps, as you last wrote it", todo),
            ("Commands and other calls", ran),
            ("Calls that did not run", refused),
            ("Files read", list(read)),
            (_SAID, said),
        ], list(changed)

    def _text(self) -> str:
        head = [f"Record of rounds {self._folded[0].number} to {self._folded[-1].number}, written by the harness from "
                "the calls themselves. None of it is a word of the user; the task is above, as they typed it."]
        kept = [one.number for one in self._folded if one.kept]
        if kept:
            head.append(f"The whole results of round{'s' if len(kept) > 1 else ''} {_spans(kept)} are in "
                        f"{HISTORY}/round_N.txt, N being the round.")
        if self._kept:
            head.append(f"Your whole replies are in {HISTORY}/replies_FIRST_LAST.txt, by round; the last is "
                        f"{self._kept[-1]}.")
        out = head + self._bounded(self._parts(self._folded)[0])
        notes = self._notes()
        if notes:
            out += [f"What was decided, and what is open. {_NOTEBOOK}", notes]
        return "\n".join(out)

    def _bounded(self, parts: list[tuple[str, list[str]]]) -> list[str]:
        """``parts`` in the record's own bound: each gets its share of what is left, and gives way from its oldest
        line."""
        left = int(self.room * CHARS_PER_TOKEN * RECORD)
        out: list[str] = []
        parts = [(title, rows) for title, rows in parts if rows]
        for position, (title, rows) in enumerate(parts):
            share, kept = left // (len(parts) - position), []
            for row in reversed(rows):
                if share < len(row) + 3:
                    break
                share -= len(row) + 3
                kept.insert(0, f"- {row}")
            more = len(rows) - len(kept)
            section = [f"{title}:"] + ([f"- ({more} older not shown)"] if more else []) + kept
            left -= sum(len(row) + 1 for row in section)
            out += section
        return out
