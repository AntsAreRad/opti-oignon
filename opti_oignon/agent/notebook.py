#!/usr/bin/env python3
"""The notebook of a run: what was decided and why, what failed, what is open, what comes next.

A thought is not kept from one reply to the next, and a long thread gives its oldest rounds up. What was settled in
them would be thought again, or contradicted without a word. So a reply says what it settles in lines of its own
("Decided: ... because ..."), and this module takes them by rule, never through a model: each is dated by its round
and stands beside what the run had seen just before. It says what was decided, never that it was right.

The model is asked for these lines, and handed them, only where the setting says so (``handed``): on small tasks it was
not seen to work better with them. The person reads what a run noted either way.

It also tells a run that goes on from one that only turns round: a round is work when it brings an observation, a
file or a line the run did not have.
"""

import hashlib
import re
from dataclasses import dataclass
from typing import Any

PATH = ".agent/notebook.md"
TOLD = ("- What you think is not kept from one reply to the next; what you write is. When a step settles something, "
        "put it in your reply on a line of its own: 'Decided: ... because ...', 'Failed: ...', 'Open: ...' or "
        "'Next: ...'. Do not settle it again, unless something you saw says it was wrong: then write 'Decided: ... "
        "instead of #N', N being its number when it has one.")
STUCK = ("[your last rounds brought nothing you had not already seen. Say in one line what you know, then try another "
         "way, or say what stops you.]")
# Rounds that bring nothing new before the run is told so, and as many again before it is ended.
PATIENCE = 6
# The lines a notebook holds, those one reply gives, and the characters of a line and of what stood before it.
MOST, _A_REPLY, _LONG, _BEFORE = 200, 12, 300, 400
# What is read of a file any program of the workspace can write: its characters, and those of one of its rows.
_READ, _ROW = 400_000, 1000



def handed() -> bool:
    """Whether the model is told of the notebook and handed its lines: ``notebook.enabled`` in the agent's settings."""
    from opti_oignon.agent import config_loader

    said = getattr(config_loader.get_agent_config(), "raw", {}).get("notebook")
    return isinstance(said, dict) and said.get("enabled") is True


_LINE = re.compile(r"^\s{0,12}(?:[-*]\s+|\d{1,3}[.)]\s+)?[*_`]{0,3}(Decided|Failed|Open|Next)[*_`]{0,3}\s?:[*_`]{0,3}\s*(\S.*)$",
                   re.IGNORECASE)
_FENCE = re.compile(r"^\s*(?:```|~~~)")
_INSTEAD = re.compile(r"\binstead of #(\d{1,6})\b", re.IGNORECASE)
_LINK = re.compile(r"\bhttps?://\S+")
_WORD = re.compile(r"[^\W\d_]{2,}")
_EMPTY = {"none", "nothing", "na"}
_KEPT = re.compile(r"^#(\d{1,6}) (?:\(([^()]{1,60})\) )?(Decided|Failed|Open|Next) \((task (\d{1,6}), round \d{1,6})\): (.*)$")
_TWICE = re.compile(r" \[([0-9a-f]{8})\] ended twice the same way: ")
_SOURCES = "Kinds of sources read:"
# What changes from one run of a command to the next and says nothing: how long it took, and where it was in memory.
_TIMES = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|s|sec|seconds?)\b|\b0x[0-9a-fA-F]+\b")


def short(text: Any, longest: int) -> str:
    row = " ".join(str(text or "").split())
    return row if len(row) <= longest else row[: longest - 3] + "..."


def digest(text: Any) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8", "replace")).hexdigest()


def steady(text: Any) -> str:
    """What ``text`` says, whenever it was printed: the digest of it without what changes at each run."""
    return digest(_TIMES.sub("", str(text or "")))


def fenced(row: str) -> bool:
    """Whether ``row`` opens or closes a block of code."""
    return bool(_FENCE.match(row))


@dataclass
class Seen:
    """One call as the run saw it end. ``command`` is the whole command of a shell call, ``failed`` how it failed."""

    what: str
    ended: str = ""
    command: str = ""
    failed: str = ""
    way: str = ""           # the digest of what a command printed
    mark: Any = None        # what makes the call new: a mark seen before brings nothing


@dataclass
class Line:
    number: int
    kind: str
    when: str
    text: str
    before: str = ""
    struck: str = ""

    def said(self) -> str:
        # Two spaces part the line from what stood before it: neither ever holds two in a row.
        return (f"#{self.number} " + (f"({self.struck}) " if self.struck else "") + f"{self.kind} ({self.when}): "
                + self.text + (f"  [{self.before}]" if self.before else ""))


def verdict_words(text: str) -> str:
    """``text`` without its notebook lines, when what is left still gives a verdict in the words it was asked for."""
    left = "\n".join(row for row in str(text or "").splitlines() if not _LINE.match(row))
    return left if re.search(r"\b(?:PASS|FAIL)\b", left) else text


def lines_of(text: str) -> list[tuple[str, str]]:
    """The notebook lines of a reply, outside its code: the kind of each and what it says."""
    inside, out = False, []
    for row in str(text or "").splitlines():
        if _FENCE.match(row):
            inside = not inside
            continue
        found = None if inside else _LINE.match(row[:4 * _LONG])
        if not found:
            continue
        said = short(found[2], _LONG)
        words = _WORD.findall(_LINK.sub("", said))
        if words and not (len(words) == 1 and words[0].lower() in _EMPTY):
            out.append((found[1].capitalize(), said))
    return out


def held(sandbox: Any) -> str | None:
    """The notebook kept in the workspace; "" when there is none, None when that cannot be told."""
    try:
        said = sandbox.view(PATH)
    except Exception:
        return None
    if not isinstance(said, str):
        return None
    return ("" if said.startswith("Error: Path not found") else None) if said.startswith("Error") else said


class Notebook:
    """The lines of a workspace, and whether the run at work goes on."""

    def __init__(self, kept: str = "", kinds: frozenset[str] = frozenset()) -> None:
        self.lines: list[Line] = []
        self.sources: set[str] = set()
        self.task = 1
        for row in kept[:_READ].splitlines():
            row = row.split("\t", 1)[-1].strip()
            if len(row) > _ROW:
                continue
            if row.startswith(_SOURCES):
                self.sources |= kinds & set(re.findall(r"[a-z_]+", row[len(_SOURCES):]))
            found = _KEPT.match(row)
            if found:
                number, struck, kind, when, task, rest = found.groups()
                text, _parted, before = rest.partition("  [")
                self.lines.append(Line(int(number), kind, when, text, before.removesuffix("]"), struck or ""))
                self.task = max(self.task, int(task) + 1)
        self.lines = self.lines[-MOST:]
        self._before: list[Seen] = []
        self._marks: dict[Any, int] = {}
        self._failures: dict[str, str] = {}
        self._idle = 0

    def read(self, number: int, said: str, seen: list[Seen]) -> bool:
        """A round, its words and what its calls then showed. Whether the notebook changed."""
        taken = self._take(number, said)
        noted = [self._note(number, one) for one in seen]
        marks = {one.mark for one in seen if one.mark is not None}
        self._idle = 0 if taken or marks - self._marks.keys() else self._idle + 1
        self._marks.update(dict.fromkeys(marks, number))
        self._before = seen or self._before
        while len(self.lines) > MOST:
            # The oldest settled line gives way; an open question only when nothing else is left.
            self.lines.remove(next((line for line in self.lines if line.struck or line.kind != "Open"), self.lines[0]))
        return taken or any(noted)

    def shown(self) -> list[dict[str, Any]]:
        """The lines as a person reads them, the last first."""
        return [{"number": line.number, "kind": line.kind, "when": line.when, "text": line.text,
                 "before": line.before, "struck": line.struck} for line in reversed(self.lines)]

    def strike(self, number: int) -> bool:
        """The person says that a line no longer stands: it stays, struck. False when no such line stands."""
        for line in self.lines:
            if line.number == number and not line.struck:
                line.struck = "taken back by the person"
                return True
        return False

    def forget(self, rounds: set[int]) -> None:
        """What only ``rounds`` showed left the thread: seen again, it is new."""
        self._marks = {mark: last for mark, last in self._marks.items() if last not in rounds}

    def stalled(self) -> str:
        """"" while the run goes on; "told" the round it is to be told it does not, "over" when it is to end."""
        if self._idle >= 2 * PATIENCE:
            return "over"
        return "told" if self._idle == PATIENCE else ""

    def text(self, longest: int) -> str:
        """The lines that fit in ``longest`` characters: the open ones, in half of it at most, then the latest."""
        rows = {line.number: line.said() for line in self.lines}
        still_open = [line.number for line in self.lines if line.kind == "Open" and not line.struck]
        left, chosen = longest - 40, set()
        for numbers, least in ((still_open, left // 2), (list(rows), 0)):
            for number in reversed(numbers):
                if number in chosen:
                    continue
                if left - len(rows[number]) - 1 < least:
                    break
                left -= len(rows[number]) + 1
                chosen.add(number)
        gone = len(rows) - len(chosen)
        return "\n".join([f"({gone} older not shown)"] * bool(gone) + [row for n, row in rows.items() if n in chosen])

    def file(self, sources: set[str]) -> str:
        """The notebook as it is kept in the workspace."""
        self.sources |= sources
        return "\n".join([
            "# What was decided here, taken by rule from the agent's own replies", "",
            "A line says what was decided, never that it was right. A later line wins over an earlier one.",
            f"{_SOURCES} {', '.join(sorted(self.sources)) or 'none'}", "", *(line.said() for line in self.lines), ""])

    # -- One round -------------------------------------------------------------------------------------------------

    def _add(self, kind: str, number: int, text: str, before: str) -> Line:
        line = Line(self.lines[-1].number + 1 if self.lines else 1, kind, f"task {self.task}, round {number}", text,
                    short(before, _BEFORE))
        self.lines.append(line)
        return line

    def _take(self, number: int, said: str) -> bool:
        taken = 0
        for kind, text in lines_of(said):
            if taken >= _A_REPLY:
                break
            if any(line.kind == kind and not line.struck and line.text == text for line in self.lines):
                continue
            replaced = {int(name) for name in _INSTEAD.findall(text)}
            before = "; ".join(f"{one.what}{' -> ' + one.ended if one.ended else ''}" for one in self._before[-3:])
            line = self._add(kind, number, text, f"just before: {before}" if before else "nothing had been read or run")
            for old in self.lines[:-1]:
                if old.number in replaced and not old.struck:
                    old.struck = f"replaced by #{line.number}"
            taken += 1
        return bool(taken)

    def _note(self, number: int, one: Seen) -> bool:
        """A command that fails twice the same way is a line of its own, and struck once it passes."""
        if not one.command:
            return False
        name = digest(one.command)[:8]
        noted = [line for line in self.lines if line.kind == "Failed" and not line.struck
                 and (twice := _TWICE.search(line.text)) and twice[1] == name]
        if not one.failed:
            self._failures.pop(name, None)
            for line in noted:
                line.struck = f"it passed in task {self.task}, round {number}"
            return bool(noted)
        again = self._failures.get(name) == one.way
        self._failures[name] = one.way
        if not again or noted:
            return False
        self._add("Failed", number, f"{one.what} [{name}] ended twice the same way: {one.failed}", "seen by the harness")
        return True
