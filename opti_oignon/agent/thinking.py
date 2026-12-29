#!/usr/bin/env python3
"""The thought a run's model may spend before each reply: told before, and ended gently when it is passed.

A model that thinks without a limit can spend its whole context before its first act, and one cut in the middle of
a thought acts on half of it. So the budget is told in the run's card before the first word; past it, the thought
is let run to the end of its paragraph, then handed back whole with the request to act on it.
"""

from typing import Any

# What a level lets a reply think, in tokens; a thought never takes more than this part of the context.
LEVELS = {"off": 0, "low": 600, "medium": 1500, "high": 4000}
DEFAULT = "medium"
_PART = 8
# A token is about this many characters, and this many words: what is counted here is what the model wrote.
_CHARS = 4
_WORDS = 0.75
# Past its budget a thought is ended at a paragraph's end; past these parts of it, at a line's end, then anywhere.
_TO_A_LINE, _ANYWHERE = 1.25, 1.5
_ENOUGH = "That is enough thought for this reply"
ACT = ("Do now what was asked, with what you have: the next small step, or the answer. What is still open can be settled "
       "later.")
# What an engine that can writes at the end of such a thought, as the model's own words: the reply goes on from there, and
# nothing is read again.
_CLOSED = "That is enough thought. I act now on what I have settled: the next small step, or the answer."
_CLOSED_NOTED = " I first write down what I decided, one line each."
_NOTED = "; it is not kept. Write first what it settled, one line each: 'Decided: ... because ...'."


def budget(level: str, window: int | None) -> int:
    """The tokens a reply may think at ``level``, in a context of ``window`` tokens."""
    if level not in LEVELS:
        raise ValueError(f"the thinking level is one of {', '.join(LEVELS)}")
    return min(LEVELS[level], window // _PART) if window else LEVELS[level]


def told(level: str, window: int | None) -> str:
    """What the card says of it, or nothing when no thought is allowed."""
    words = int(budget(level, window) * _WORDS) // 100 * 100
    if words <= 0:
        return ""
    return (f"- If you think before you reply, take at most about {words} words, each time. Settle one step, not the "
            "whole work: note what you decided, then act. What you cannot settle by thought, settle by running "
            "something. Past that length you will be asked to act on what you have.")


class Budget:
    """One reply's budget: handed each piece of the thought, it says when the thought is to end. ``text`` is all it
    was handed, nothing left out. ``leave`` it to an engine that ends a thought itself, and it only watches: it says so
    when the thought is twice as long and still goes on. ``closed`` is whether the engine ended it."""

    def __init__(self, tokens: int) -> None:
        self.tokens = tokens
        self.text = ""
        self.ended = self.cut = self.closed = False
        self._spent, self._most = 0.0, tokens

    def leave(self) -> dict[str, Any]:
        """What the engine is asked: how long the thought may be, and the words it ends with."""
        from opti_oignon.agent import notebook

        self._most = 2 * self.tokens
        return {"most": self.tokens, "say": _CLOSED + (_CLOSED_NOTED if notebook.handed() else "")}

    def __call__(self, piece: str) -> bool:
        # A sign of a script written without spaces is a token of its own.
        dense = sum(sign > "\u2e7f" for sign in piece)
        before, past = len(self.text), self._spent
        self.text += piece
        self._spent += dense + (len(piece) - dense) / _CHARS
        if self._spent < self._most:
            return False
        # Only a break past the budget ends it; the first piece past it may hold earlier ones.
        within = int(len(piece) * max(0.0, self._most - past) / (self._spent - past)) if self._spent > past else 0
        at = max(before + within - 1, 0)
        self.ended = "\n\n" in self.text[at:] or (
            self._spent >= self._most * _TO_A_LINE and "\n" in self.text[max(at, before):])
        if not self.ended and self._spent >= self._most * _ANYWHERE:
            self.ended = self.cut = True
        return self.ended

    def report(self) -> dict[str, Any]:
        return {"tokens": int(self._spent), "chars": len(self.text), "cut": self.cut}


def handed_back(thought: str) -> dict[str, str]:
    """The message that gives the model its thought back, whole, and asks it to act."""
    from opti_oignon.agent import notebook

    asked = f"{_ENOUGH}{_NOTED if notebook.handed() else '.'} {ACT}"
    return {"role": "user", "content": f"Your thoughts on this step so far:\n\n{thought.strip()}\n\n{asked}"}
