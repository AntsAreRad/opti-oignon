"""The names an agent's final answer gives that are nowhere: not in a file of the copy it worked on, not in anything
its model was given. A rule's look, with no model: a small model says ``parse_header()`` of a file that never held it.

Read: what stands alone between backquotes, when it is a name of code (an underscore, an inner capital, a call, a
qualified name, by its last part) or a file with a known ending. A name the answer itself writes in a code block is its
own proposal and is not asked for. Each is looked for as text: in the paths of the copy, in its files, and in every
message the model was sent (``Given``), but its own words. What is told is that the name was not found, never that the
answer is wrong: a library's name, or one to be made, is no fault. Nothing is told when the look could not go to its
end; what a compressed file holds is not seen, and the sentence says how the files were read."""
import json
import logging
import os
import re
import stat
import sys
import time

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

SECONDS = 1.5               # what a look at the copy may take
MOST = 40                   # names looked for in one answer
SHOWN = 8                   # names told
MAX_TEXT = 200_000          # characters read of an answer
MAX_GIVEN = 16_000_000      # characters kept of what a model was given
JUDGED = 80                 # characters an answer has, at least, to be known when it is given back
CHUNK = 4 << 20
OVERLAP = 1000              # bytes read again with the next part: more than the longest name, in two-byte letters
LAST = frozenset(("node_modules", ".venv", "venv", "__pycache__", "target"))    # large more often than useful
ENDINGS = (".py", ".md", ".ts", ".js", ".json", ".yaml", ".yml", ".toml", ".txt", ".rs", ".svelte", ".sh", ".html", ".css",
           ".cfg", ".ini", ".rst", ".tsx", ".jsx", ".sql", ".c", ".h", ".cpp", ".hpp", ".go", ".java", ".rb", ".php", ".vue")
_FENCED = re.compile(r"^[ \t]*(```|~~~).*?(?:^[ \t]*\1|\Z)", re.M | re.S)
_SPAN = re.compile(r"(?<!`)`([^`\n]{3,200})`(?!`)")
_NAME = re.compile(r"((?:[A-Za-z_]\w*(?:\.|::))*)([A-Za-z_]\w{2,79})(\(.*\))?", re.A)
_PATH = re.compile(r"[\w.-][\w./-]*", re.A)
_KNOWN = frozenset(dir(sys.modules["builtins"]))
_EDGE = {str: re.compile(r"\W", re.A), bytes: re.compile(rb"\W")}


def _there(text, name, first=True, last=True):
    """Whether ``text`` holds ``name`` as a whole word; one that touches the end of a part (``first``, ``last``: where
    the text itself begins and ends) may be cut, and is not counted."""
    edge, at = _EDGE[type(text)], text.find(name)
    while at != -1:
        end = at + len(name)
        if (edge.match(text, at - 1) if at else first) and (edge.match(text, end) if end < len(text) else last):
            return True
        # Past the word it stands in: a name begins no word there.
        out = edge.search(text, end)
        at = text.find(name, out.start()) if out else -1
    return False


class Given:
    """A model's client, and what it was given: every message but its own, and the tools it was offered."""

    def __init__(self, client):
        self._client, self._texts, self._size = client, {}, 0

    def __getattr__(self, name):
        return getattr(self._client, name)

    def stream(self, messages, tools=None):
        for one in messages or ():
            if one.get("role") != "assistant":
                self._keep(one.get("content"))
        self._keep(tools)
        ask = getattr(self._client, "stream", None) or self._client
        try:
            return ask(messages, tools=tools)
        except TypeError:
            return ask(messages)

    def _keep(self, text):
        if not text or self._size > MAX_GIVEN:
            return
        text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, default=str)
        if hash(text) not in self._texts:
            self._texts[hash(text)] = text
            self._size += len(text)

    def besides(self, answer):
        """What it was given, this answer taken out where it was given back whole to be judged; None when there was too
        much to keep. A short answer is left in: its words may be another's."""
        own = answer.strip()
        return None if self._size > MAX_GIVEN else [
            text.replace(own, " ") if len(own) >= JUDGED else text for text in self._texts.values()]


def said(answer):
    """``{name: as written}`` for the names of code and the files an answer gives, but those its code blocks write."""
    answer = answer[:MAX_TEXT] if isinstance(answer, str) else ""
    own = "\n".join(match.group(0) for match in _FENCED.finditer(answer))
    names = {}
    for match in _SPAN.finditer(_FENCED.sub("\n", answer)):
        words = match.group(1).strip()
        path = re.sub(r":\d+(?:-\d+)?$", "", words).removeprefix("./")
        if _PATH.fullmatch(path) and path.lower().endswith(ENDINGS) and ".." not in path:
            name = as_said = path
        else:
            code = _NAME.fullmatch(words)
            if code is None:
                continue
            before, name, call = code.groups()
            if name in _KNOWN or name.startswith("__") or not (
                    before or call or "_" in name.strip("_") or re.search(r"[a-z][A-Z]", name)):
                continue
            as_said = before + name + ("()" if call else "")
        if not _there(own, name):
            names.setdefault(name, as_said)
    return dict(list(names.items())[:MOST])


def _look(root, names, until):
    """The names not found under ``root``, or None when it could not all be read. No link is followed; Git's own folder
    is left."""
    names, whole = {name: name.encode() for name in names}, True

    def missed(_why):
        nonlocal whole
        whole = False

    def left(text, **edges):
        return {name: seen for name, seen in names.items() if not _there(text, seen, **edges)}

    for here, folders, listed, folder in os.fwalk(root, onerror=missed, follow_symlinks=False):
        folders[:] = sorted((one for one in folders if one != ".git"), key=lambda one: (one in LAST, one))
        top = os.path.relpath(here, root)
        names = left("\n".join(os.path.normpath(os.path.join(top, one)) for one in (*folders, *listed)).encode(errors="replace"))
        # What is under a linked folder is not looked at: a file named through one is not said to be absent.
        links = {one for one in folders if _is_link(one, folder)}
        names = {name: seen for name, seen in names.items() if not links.intersection(name.split("/")[:-1])}
        for one in listed:
            if not names:
                return []
            if time.monotonic() > until:
                return None
            try:
                held = os.open(one, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=folder)
            except OSError:
                # A link is not read; any other file that is there and cannot be is.
                whole = whole and _is_link(one, folder)
                continue
            with os.fdopen(held, "rb") as file:
                if not stat.S_ISREG(os.fstat(held).st_mode):
                    continue
                try:
                    kept, more = b"", file.read(CHUNK)
                    while names and more:
                        data, following = kept + more, file.read(CHUNK)
                        edges = {"first": not kept, "last": not following}
                        names = left(data, **edges)
                        if b"\0" in data:       # letters of two bytes
                            names = left(data.replace(b"\0", b""), **edges)
                        kept, more = data[-OVERLAP:], following
                        if time.monotonic() > until and names:
                            return None
                except OSError:
                    whole = False
    return list(names) if whole or not names else None


def _is_link(name, folder):
    try:
        return stat.S_ISLNK(os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode)
    except FileNotFoundError:
        return True
    except OSError:
        return False


def absent(answer, given, root, seconds=SECONDS):
    """The names ``answer`` gives, as it writes them, that are nowhere under ``root`` nor in the texts ``given``; []
    when there is none, and when the look could not be whole (``given`` None among them)."""
    until = time.monotonic() + seconds
    if given is None:
        return []
    names = {name: as_said for name, as_said in said(answer).items() if not any(_there(text, name) for text in given)}
    left = _look(root, names, until) if names else []
    return [as_said for name, as_said in names.items() if name in (left or ())]


def told(found):
    """The sentence a person reads of ``absent``'s names; '' for none."""
    if not found:
        return ""
    more = f" and {len(found) - SHOWN} more" if len(found) > SHOWN else ""
    return (f"Named in the answer, but found in no file of the copy, nor in anything the model was given: "
            f"{', '.join(f'`{one}`' for one in found[:SHOWN])}{more}. (Looked for by rule, each file read as text, Git's own "
            "folder aside: a library's name, or one still to be made, is no fault.)")
