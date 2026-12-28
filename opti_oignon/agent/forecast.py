#!/usr/bin/env python3
"""What a run expected of a command, beside what the command did.

A reply may say on a line of its own how the command it calls will end: "Expect: passes", "Expect: fails", or
"Expect: fails with <words>". The harness compares, by rule and never through a model: held, missed, or not judged
for anything it cannot tell. A miss is said to the model, with how the command did end; nothing is refused for it.

Each round is also a row in the workspace, expectation or not: the state it started from, what was called, how it
ended, and the time the model and the call took. The rows say how many rounds a rule could have chosen in the model's
place. They stay in the workspace, any program run there can write them, and no run reads them.
"""

import json
import re
from dataclasses import dataclass
from typing import Any

from . import notebook

checkpoint_before_apply = True

STEPS = ".agent/steps"
TOLD = ("- Before a command that tests your work, say how it will end, in your reply, on a line of its own: 'Expect: "
        "passes' or 'Expect: fails with ...'. When you were wrong, find out why before you change anything.")
HELD, MISSED, UNJUDGED = "held", "missed", "not judged"

_LINE = re.compile(r"^\s{0,12}(?:[-*]\s+)?[*_`]{0,3}Expect[*_`]{0,3}\s?:[*_`]{0,3}\s*(\S.*)$", re.IGNORECASE)
_PASSES = re.compile(r"^(?:it |they )?(?:will )?pass(?:es|ed)?\b[*_`]{0,3}\s*[.!]?$", re.IGNORECASE)
_FAILS = re.compile(r"^(?:it |they )?(?:will )?fail(?:s|ed)?\b[*_`]{0,3}\s*(?:with\s+(?:an?\s+|the\s+)?(?P<words>\S.*?)|[.!]?)$", re.IGNORECASE)
_LONG = 300


@dataclass
class Forecast:
    said: str
    judged: str
    ended: str

    def told(self) -> str:
        """What the model is told of a miss: how the command ended. Neither what it printed nor what was expected is
        quoted: a page the model read could have written both, and this is said outside of the marks of data."""
        return (f"[the command did not end as you said it would: it {_WAYS.get(self.ended, 'ended with ' + self.ended)}. "
                "Find out why before you go on.]")


_WAYS = {"succeeded": "succeeded", "timed out": "timed out"}


def expected(reply: str) -> str:
    """The first expectation a reply gives, outside its code; "" when it gives none."""
    inside = False
    for row in str(reply or "").splitlines():
        if notebook.fenced(row):
            inside = not inside
            continue
        found = None if inside else _LINE.match(row[:4 * _LONG])
        if found:
            return notebook.short(found[1], _LONG)
    return ""


def judge(said: str, ended: str, printed: str) -> str:
    """Whether ``said`` held, for a command that ``ended`` so and ``printed`` that."""
    failed = ended.startswith("exit code") or ended == "timed out"
    if not failed and ended != "succeeded":
        return UNJUDGED     # refused, or not run: nothing was tried
    said = said.strip(" *_`")
    if _PASSES.match(said):
        return MISSED if failed else HELD
    asked = _FAILS.match(said)
    if not asked:
        return UNJUDGED
    if not failed:
        return MISSED
    words = " ".join((asked["words"] or "").strip(" .`'\"*_").split()).lower()
    return HELD if not words or words in " ".join(printed.split()).lower() else MISSED


class Steps:
    """The rows of one run, and the state each of its rounds started from."""

    def __init__(self, name: str) -> None:
        self.path = f"{STEPS}/{name}.jsonl"
        self.rows: list[dict[str, Any]] = []
        self._state = notebook.digest("")
        self._last: dict[str, str] = {}

    def add(self, number: int, calls: list[tuple[str, str, str, str, bool]], forecast: Forecast | None,
            thought: float, acted: float) -> None:
        """A round. Each call is its tool, its arguments, how it ended, the digest of what it gave back, and whether
        it can have changed the workspace."""
        self.rows.append({
            "round": number, "state": self._state[:16], "model_s": round(thought, 2), "calls_s": round(acted, 2),
            "calls": [{"tool": name, "arguments": notebook.short(given, _LONG), "same": notebook.digest(given)[:16],
                       "ended": ended, "gave": gave[:16], "last": self._last.get(notebook.digest((name, given)), "")}
                      for name, given, ended, gave, _writes in calls],
            "expected": forecast.said if forecast else "", "judged": forecast.judged if forecast else ""})
        for name, given, ended, _gave, writes in calls:
            self._last[notebook.digest((name, given))] = ended
            if writes:
                self._state = notebook.digest(self._state + name + given)

    def text(self) -> str:
        return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.rows)
