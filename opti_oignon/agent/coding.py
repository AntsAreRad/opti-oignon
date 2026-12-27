#!/usr/bin/env python3
"""How code is written here: what every run that can write is told, and the longer skills that come with the program.

Both are the platform's own text, as the harness card is: a skill is named from a closed list, never from a path a
request gives. No kind of task is guessed from its words: the person names a skill, or the model opens one itself.
"""

from functools import cache
from pathlib import Path
from typing import Any

NAMES = ("fix-bug", "large-project", "new-feature", "prove-tests", "refactor", "review")
_FOLDER = Path(__file__).with_name("coding_skills")

CORE = (
    "How code is written here:\n"
    "- First say what will be true when you are done, and which command will show it.\n"
    "- For a bug or something new, write a test before the code. Run it: it must fail, and for that reason, not for "
    "a typo or a missing import. Then make the least change that turns it green.\n"
    "- Go by small steps: one file or one change, then a run. A program of several files is built part by part, "
    "each one run before the next.\n"
    "- Never weaken a test, hide an error, or change what the task does not need.\n"
    "- When it works, break your change in one place and see a test fail: a test that stays green guards nothing. "
    "Put it back, then run the whole test suite, last.\n"
    "- Say what you did not check."
)


@cache
def text(name: str) -> str:
    """The whole text of the shipped skill ``name``."""
    if name not in NAMES:
        raise LookupError(f"no coding skill is named so: {', '.join(NAMES)}")
    return (_FOLDER / f"{name}.md").read_text(encoding="utf-8")


def when(name: str) -> str:
    """The line that says when ``name`` is the right one."""
    return text(name).split("## When to Use\n", 1)[1].split("\n", 1)[0].strip()


def named(name: str, registry: Any = None) -> str:
    """The text of the skill a person or the model named: the person's own, when it may enter a prompt here
    (``SkillRegistry.admits``), else a shipped one. Raises ``LookupError`` for anything else."""
    from . import skills

    kept = registry if registry is not None else skills.get_skill_registry()
    found = [one for one in kept.list(include_drafts=False) if name in (one.name, f"{one.category}/{one.name}")]
    if len(found) == 1 and kept.admits(found[0]):
        return found[0].body
    if name in NAMES:
        return text(name)
    raise LookupError(f"no skill that may be used here is named {name!r}")
