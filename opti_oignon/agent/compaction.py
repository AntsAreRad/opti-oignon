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
from dataclasses import dataclass, field
from typing import Any

from . import tools as agent_tools
from . import untrusted_context

logger = logging.getLogger(__name__)
checkpoint_before_apply = True

HISTORY = ".agent/history"
# Shares of the room, the window less what is kept for the reply: compact above the first, down to the second.
FULL = 0.80
AFTER = 0.45
RECORD = 0.15
# Rounds kept as they are, while they fit; the last one always is.
RECENT = 3
CHARS_PER_TOKEN = 3.0
_REPLY = 4096
_EXIT = re.compile(r"\[exit code: (-?\d+)\]")
_READS = {agent_tools.TOOL_VIEW}
_KNOWN = {schema.name for schema in agent_tools.ALL_SCHEMAS}
_WRITES = {agent_tools.TOOL_CREATE_FILE: "written", agent_tools.TOOL_STR_REPLACE: "edited"}


def _short(text: Any, longest: int) -> str:
    row = " ".join(str(text or "").split())
    return row if len(row) <= longest else row[: longest - 3] + "..."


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

    def __init__(self, window: int, *, sandbox: Any = None, tools: Any = None) -> None:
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
        if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0:
            self._measured = (tokens, self._chars(messages))

    def used(self, messages: list[dict[str, Any]]) -> float:
        """The tokens ``messages`` take: the engine's last count, and an estimate of what changed since."""
        chars = self._chars(messages)
        if self._measured is None:
            return chars / CHARS_PER_TOKEN + self._tools
        tokens, then = self._measured
        return max(0.0, tokens + (chars - then) / CHARS_PER_TOKEN)

    # -- What happened ---------------------------------------------------------------------------------------------

    def opened(self, number: int, messages: list[dict[str, Any]]) -> None:
        """A round begins: what is appended from here on is its own."""
        if self._rounds:
            self._rounds[-1].end = len(messages)
        self._rounds.append(_Round(number, len(messages)))

    def closed(self, said: str, calls: list[Any], results: list[Any], observed: int | None) -> None:
        """A round's reply, its calls with their results, and where its results lie."""
        one = self._rounds[-1]
        one.said, one.observed = said, observed
        paired = len(calls) == len(results) and all(c.name == r.tool_name for c, r in zip(calls, results))
        arguments = [c.arguments if isinstance(c.arguments, dict) else {} for c in calls] if paired else [{}] * len(
            results)
        one.calls = [(r.tool_name, given, r) for r, given in zip(results, arguments)]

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

    def _text(self) -> str:
        changed: dict[str, list[str]] = {}
        read: dict[str, None] = {}
        ran, refused, said, todo = [], [], [], []
        for one in self._folded:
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
        head = [f"Record of rounds {self._folded[0].number} to {self._folded[-1].number}, written by the harness from "
                "the calls themselves. None of it is a word of the user; the task is above, as they typed it."]
        kept = [one.number for one in self._folded if one.kept]
        if kept:
            head.append(f"The whole results of round{'s' if len(kept) > 1 else ''} {_spans(kept)} are in "
                        f"{HISTORY}/round_N.txt, N being the round.")
        if self._kept:
            head.append(f"Your whole replies are in {HISTORY}/replies_FIRST_LAST.txt, by round; the last is "
                        f"{self._kept[-1]}.")
        parts = [
            ("Files changed", [f"{path}: {', '.join(how[-3:])}" for path, how in changed.items()]),
            ("Your list of steps, as you last wrote it", todo),
            ("Commands and other calls", ran),
            ("Calls that did not run", refused),
            ("Files read", list(read)),
            ("What you said", said),
        ]
        # The record's own bound: each part gets its share of what is left, and gives way from its oldest line.
        left = int(self.room * CHARS_PER_TOKEN * RECORD)
        out = list(head)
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
        return "\n".join(out)
