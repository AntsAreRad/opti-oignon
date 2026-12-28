#!/usr/bin/env python3
"""What a run tells its model of the harness it works in.

A model chooses well among what it knows it has. The tools section gives each
tool's schema; this card gives the rest: when to reach for which, what the
workspace holds and lacks, how much of the run is left to spend, what waits
for the user, and how many learned procedures exist.

Every line is read from the run it describes -- its own tool set, mode,
sandbox and limits -- so the card cannot promise a tool the run lacks. It is
the platform's own text: it carries no word of a file, a skill or a user, and
what the workspace answers is matched against a closed list of names. A part
that cannot be read is left out, never guessed.
"""

import logging
from typing import Any

from . import allowlists, coding
from . import tools as agent_tools

logger = logging.getLogger(__name__)
checkpoint_before_apply = True

# When to reach for each tool. Every tool of the registry has its line (a contract holds the two together), so a new
# tool says when it is the right one the day it is added.
WHEN = {
    agent_tools.TOOL_USE_BLENDER: "to act in the user's open Blender, one small step at a time",
    agent_tools.TOOL_USE_TERMINAL: "only for what the user's own machine must do; your copy has bash",
    agent_tools.TOOL_MYCELIUM_MAP: "first, in a project you do not know: how it is laid out, without opening a file",
    agent_tools.TOOL_MYCELIUM_SEARCH: "to find the code that answers a question, when you do not know its words",
    agent_tools.TOOL_GREP: "to find an exact name or text, and every place that uses what you are about to change",
    agent_tools.TOOL_GLOB: "to find files by their name",
    agent_tools.TOOL_LS: "to see one folder",
    agent_tools.TOOL_VIEW: "to read the lines you will change, before you change them; ask for a range in a long file",
    agent_tools.TOOL_STR_REPLACE: "to change part of a file that exists: copy the old text exactly as view shows it, "
                                  "without its line numbers",
    agent_tools.TOOL_CREATE_FILE: "for a new file, or to rewrite a short one whole",
    agent_tools.TOOL_BASH: "to run the tests, a program or a script; not to read or search files",
    agent_tools.TOOL_TODO: "when the work has three steps or more: write them, and keep their state true",
    agent_tools.TOOL_TASK: "for a search or a check that stands alone and would fill your context; say all it needs, "
                           "it sees nothing of this conversation",
    agent_tools.TOOL_WEB_SEARCH: "for what neither the workspace nor you can know, such as a recent version",
    agent_tools.TOOL_MANAGE_SKILLS: "before work of a kind done before: search for its procedure, then view it",
    agent_tools.TOOL_MANAGE_MEMORY: "for what the user told you to remember, not for the state of this task",
    agent_tools.TOOL_MANAGE_NOTES: "when the user asks for a note",
}
# The programs worth knowing of before calling them; the only names an answer of the workspace can put in the card.
PROGRAMS = ("python3", "pytest", "ruff", "mypy", "git", "node", "npm", "tsc", "cargo", "rustc", "go", "gcc", "make",
            "java", "R", "jq", "rg", "blender", "openscad", "freecadcmd")
# Programs a model tends to open with a window, which the workspace has none of: how each is run without.
_WINDOWLESS = {
    "blender": "write a Python script and run it with `blender -b --factory-startup --disable-autoexec "
               "--python-exit-code 1 -P script.py`; render with Cycles on the CPU, at a small size and few samples",
}
_PROBE = "for p in " + " ".join(PROGRAMS) + "; do command -v \"$p\" >/dev/null 2>&1 && echo \"have:$p\"; done; true"
_METHOD = (
    "Look before you change, change as little as the task needs, then run something that would fail if you were "
    "wrong. When a call fails, read why and change something: the same call again gives the same answer. In your "
    "last message, which calls no tool, say what you did, what you checked, and what you could not check."
)


def programs(sandbox: Any) -> tuple[list[str], list[str]] | None:
    """The programs the workspace has, and those it lacks; None when it cannot be asked."""
    try:
        if not getattr(sandbox, "active", False):
            return None
        lines = str(sandbox.bash(command=_PROBE, timeout=5)).splitlines()
    except Exception:
        logger.debug("the workspace's programs could not be read", exc_info=True)
        return None
    found = {line.strip()[5:] for line in lines if line.strip().startswith("have:")}
    if not found & set(PROGRAMS):
        return None
    return [name for name in PROGRAMS if name in found], [name for name in PROGRAMS if name not in found]


def one_folder(sandbox: Any) -> bool:
    """Whether the user's files are in one folder of the workspace; False when it cannot be asked."""
    try:
        return bool(sandbox.users_folder())
    except Exception:
        logger.debug("the workspace could not be listed", exc_info=True)
        return False


def _skills(registry: Any) -> int | None:
    try:
        return len(registry.list(include_drafts=False))
    except Exception:
        return None


def card(tool_set: Any, *, rounds: int, limits: dict[str, Any] | None = None, present: Any = None,
         registry: Any = None, verify: bool = False, plan: bool = False, beneath: bool = False) -> str:
    """The card of one run: ``tool_set`` is what it is offered, ``rounds`` its cap, ``limits`` the loop's
    hardening configuration, ``present`` what ``programs`` read of its workspace, ``beneath`` what ``one_folder``
    did."""
    names = [schema.name for schema in tool_set.schemas]
    held = [name for name in names if name not in allowlists.SESSION_STATE_TOOLS | allowlists.SUBAGENT_TOOLS]
    lines = [f"- You have {rounds} rounds. A round is one reply that calls tools: put calls that do not depend on "
             "each other in the same reply."]
    if limits:
        lines.append(f"- A result longer than {limits['obs_max_lines']} lines or {limits['obs_max_bytes']} bytes is "
                     "cut; the cut says where the whole of it is kept. Older results are dropped when the context "
                     "fills: note what you will need.")
    if any(allowlists.is_sandbox_tool(name) for name in names) and not plan:
        lines.append("- The workspace is a copy. The user reads your changes before any reaches their folder, so "
                     "work freely in it, and never ask them to run what you can run.")
    if beneath:
        lines.append("- The user's files are in one folder at the root of the workspace: ls gives its name. Every path "
                     "starts with that name, and a command starts beside the folder: cd into it first. What you make "
                     "for them goes in it: nothing beside it is written back.")
    if present:
        have, lack = present
        lines.append("- Programs in the workspace: " + ", ".join(have) + "."
                     + (" Not there: " + ", ".join(lack) + "." if lack else ""))
        lines += [f"- {name} runs without a window here: {how}." for name, how in _WINDOWLESS.items() if name in have]
    if allowlists.requires_approval(tool_set.mode) and held:
        lines.append("- In this mode the user is asked before each call, but for "
                     "todo and task. Make each one count, and do not repeat one they refused.")
    count = _skills(registry) if agent_tools.TOOL_MANAGE_SKILLS in names else None
    if count is not None:
        lines.append(f"- {count} learned procedure(s) can be searched with manage_skills; those nearest to the task "
                     "are given below." if count else "- No learned procedure is published yet.")
    if verify:
        lines.append("- A second pass will check your result against the task, with the workspace as you leave it.")
    if agent_tools.TOOL_WEB_SEARCH not in names:
        lines.append("- You have no access to the web in this run: say so where it matters, and invent nothing.")
    if agent_tools.TOOL_MANAGE_SKILLS in names and not plan:
        lines.append("- Coding skills to open with manage_skills (action view, and the name) before such work: "
                     + ", ".join(coding.NAMES) + ".")
    picks = [f"- {name}: {WHEN[name]}" for name in WHEN if name in names]
    return "\n".join(["How this run works:", *lines, "", "Which tool, when:", *picks]
                     + ([] if plan else ["", _METHOD, "", coding.CORE]))
