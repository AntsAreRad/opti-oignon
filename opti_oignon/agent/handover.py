#!/usr/bin/env python3
"""What a run that stops before its end leaves to the one that goes on with it.

The harness writes it from what happened, so that a model that wraps up badly, or not at all, loses nothing: the
files changed and what each was, the list of steps, the commands and how they ended, the calls refused. The model's
own part is its last words. The task is kept beside it by the server, as the person typed it, and never read back
from the workspace, which any program run there can write.

The run that goes on is given it as untrusted data, with one thing more: which of those files are no longer what
they were.
"""

import logging
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from . import notebook, untrusted_context

logger = logging.getLogger(__name__)
checkpoint_before_apply = True

# Rounds a run has to wrap up once it is told that the thread is nearly full.
LAST = 3
WRAP = (f"[the thread is nearly full, and shortening it no longer frees enough room. You have {LAST} rounds at most: "
        "finish the step under way, start no other, and leave the files in a state that works. Then answer without "
        "calling anything: say where you are, and end with a line 'Next: ...' naming the exact next action. Only when "
        "nothing at all is left to do, end with the line 'The task is finished.' instead. Another conversation goes on "
        "from there, in the same workspace.]")
_FINISHED = re.compile(r"(?:the |this |my )?task (?:is|has been) (?:now )?(?:finished|done|completed?)", re.IGNORECASE)
# What a run is told of a reply the engine ended for want of room, and the characters of it that stay.
CUT = ("[your reply was cut: the thread had no room left for the rest. It did not end, and nothing in it was run. Say "
       "it in fewer words, and write what is long into files, a part at a time.]")
CUT_KEPT = 1500
# The files whose state is kept, and the characters of the last words.
_FILES, _WORDS = 40, 1500
# The files past which a look at the whole workspace is not kept.
_MANY = 5000
# The characters kept of what the runs before the last one did.
_EARLIER = 6000


@dataclass
class Handover:
    account: str
    words: str = ""
    notes: str = ""
    files: dict[str, str] = field(default_factory=dict)
    # Every file that differs from what was copied in, whoever changed it, by its digest; None when nobody could look.
    looked: dict[str, str] | None = None
    # Every kind of untrusted source the run had read: what it left was written after them.
    sources: list[str] = field(default_factory=list)

    def shown(self) -> dict[str, Any]:
        """What the person reads of it."""
        return {"account": self.account, "words": self.words, "notes": self.notes,
                "files": sorted({*self.files, *list(self.looked or ())[:_FILES]})}

    def kept(self) -> dict[str, Any]:
        """All of it, as it is sealed beside an encrypted workspace; ``read`` gives it back."""
        return asdict(self)


def read(kept: Any) -> Handover | None:
    """What ``Handover.kept`` gave; None for anything else."""
    try:
        left = Handover(**{one.name: kept[one.name] for one in fields(Handover)})
    except (KeyError, TypeError):
        return None
    held = all(isinstance(one, str) for one in (left.account, left.words, left.notes))
    held = held and isinstance(left.sources, list) and all(isinstance(one, str) for one in left.sources)
    return left if held and isinstance(left.files, dict) and isinstance(left.looked, dict | None) else None


def look(sandbox: Any) -> dict[str, str] | None:
    """The files of the workspace that differ from what was copied in, by their digest: a command's as much as an
    editing tool's. The harness's own folder is never looked at. None when nobody can look, or there are too many."""
    try:
        from opti_oignon import sandbox_workspace

        entries = sandbox_workspace.generate_workspace_diff(sandbox.session_id, manager=sandbox.sandbox_manager).entries
    except Exception:
        logger.debug("the workspace's changes could not be read", exc_info=True)
        return None
    found = {one.path: str(one.current_hash or "") for one in entries}
    return found if len(found) <= _MANY else None


def state(sandbox: Any, path: str) -> str:
    """The digest of ``path`` as a run reads it; "" when it cannot be read."""
    try:
        said = sandbox.view(path)
    except Exception:
        return ""
    return "" if not isinstance(said, str) or said.startswith("Error") else notebook.digest(said)


def leave(sandbox: Any, *, account: str, changed: list[str], notes: str, words: str,
          sources: set[str] | None = None) -> Handover:
    said = str(words or "").strip()
    return Handover(account, said if len(said) <= _WORDS else "[...] " + said[-_WORDS:], notes,
                    {path: state(sandbox, path) for path in changed[-_FILES:]}, look(sandbox),
                    sorted(sources or ()))


def joined(before: Handover, after: Handover | None, sandbox: Any) -> Handover:
    """What two runs in a row leave, the second having gone on from the first; the first's alone when the second
    did nothing."""
    if after is None:
        return before
    earlier = before.account
    if len(earlier) > _EARLIER:
        earlier = earlier[:_EARLIER].rsplit("\n", 1)[0] + "\n(the rest is not shown)"
    paths = [*(path for path in before.files if path not in after.files), *after.files][-_FILES:]
    return Handover(f"{after.account}\n\nThe run before that one:\n{earlier}", after.words or before.words,
                    after.notes or before.notes, {path: state(sandbox, path) for path in paths},
                    after.looked, sorted({*before.sources, *after.sources}))


def _next(text: str) -> list[str]:
    """What ``text`` says is left to do, in lines of the notebook's."""
    return [said for kind, said in notebook.lines_of(text) if kind == "Next"]


def finished(text: str) -> bool:
    """Whether ``text`` says, on a line of its own, that the task is finished, and names nothing left to do."""
    lines = str(text or "").splitlines()
    return any(_FINISHED.fullmatch(line.strip(" \t>*_`#-.!")) for line in lines) and not _next(text)


def _copied(sandbox: Any) -> dict[str, str]:
    """The digests of the files as they were copied in, or last written to the person's folder."""
    from opti_oignon import sandbox_workspace

    try:
        session = sandbox.sandbox_manager.get_session(sandbox.session_id)
        held = sandbox_workspace.get_workspace_manifests().get_manifest(sandbox.session_id, session.workspace_path)
    except Exception:
        logger.debug("what was copied in could not be read", exc_info=True)
        return {}
    return held or {}


def _some(paths: list[str]) -> str:
    """``paths`` in words, the first ones when they are many."""
    more = len(paths) - _FILES
    return ", ".join(notebook.short(path, 160) for path in paths[:_FILES]) + (f" and {more} more" if more > 0 else "")


def taken_up(left: Handover, sandbox: Any) -> str:
    """``left`` in the words of the run that goes on, with what became of its files since."""
    moved, unseen = [], []
    now_there = look(sandbox) if left.looked is not None else None
    if now_there is not None:
        # A change the person took into their folder since is no difference any more, and the file is the same.
        copied = _copied(sandbox)
        moved = sorted(path for path in {*left.looked, *now_there}
                       if left.looked.get(path, copied.get(path, "")) != now_there.get(path, copied.get(path, "")))
    for path, was in left.files.items() if now_there is None else ():
        now = state(sandbox, path)
        if not was or not now:
            unseen.append(path)
        elif now != was:
            moved.append(path)
    parts = ["An earlier conversation worked on this task in this workspace, and stopped before its end. Go on from "
             "there: do not do again what is done. Check what you rely on before you build on it."]
    # What is cut for want of room is the end: the account, whose files can be looked at again, stands there.
    if _next(left.words):
        parts.append("What it said comes next: " + "; ".join(_next(left.words)))
    if moved:
        parts.append("Changed since it stopped, so read them again: " + _some(moved))
    if unseen:
        parts.append("Could not be compared with what they were: " + _some(unseen))
    if now_there is not None:
        others = [path for path in left.looked if path not in left.files and path not in moved]
        if others:
            parts.append("Also different from what was copied in, by a command or an earlier task: " + _some(others))
        if not moved:
            parts.append("The files of the workspace are as it left them.")
    elif left.files and not moved and not unseen:
        parts.append("The files it changed with its editing tools are as it left them.")
    if left.words:
        parts.append(f"Its last words:\n{left.words}")
    parts.append(left.account)
    return "\n\n".join(parts)


def documents(left: Handover, sandbox: Any) -> list[tuple[str, str]]:
    """``left`` as what a run is given: untrusted data, of every kind of source that had been read before it."""
    return [(untrusted_context.SOURCE_TOOL, taken_up(left, sandbox)),
            *((kind, "(a source of this kind had been read when what is above was written)")
              for kind in left.sources
              if kind in untrusted_context.UNTRUSTED_SOURCES and kind != untrusted_context.SOURCE_TOOL)]
