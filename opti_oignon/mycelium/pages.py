"""A document's text -- a PDF's, a Word file's -- as the Mycelium cuts, searches and cites it: lines, a PDF's each page
opened by a line ``[Page N]``.

The bytes are read by a program apart, started with no secret, its memory, time and output bounded: ``pdftotext`` where
the system has it and bubblewrap to hold it (no network, none of the user's files), else ``page_reader.py``. A file
made to break its reader costs that program alone. No name and
no text is ever an argument or a file on the disk: bytes in by a pipe, text out by a pipe.

A page is then sewn: a line repeated at the edge of many pages (a running head, a foot, a number that goes with the
page's) left out, a
word cut at a line's end whole again -- its hyphen kept when the document writes the word with one more often than
without --, ligatures as letters, so that the words are found as they are typed. Measured on 60 articles against
their publisher's XML: 0.99 of the words, 0.62 of the paragraphs whole, where pypdf alone gives 0.39.

The text of a document is not read again at each search: the store keeps it by the file's sha256 (``Store.extract``),
and ``READER`` moves with any change of what is given here."""
import hashlib
import logging
import re
import shutil
import subprocess
import sys
import textwrap
import threading
from collections import Counter
from pathlib import Path

from ..process_secrets import child_env

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

logger = logging.getLogger(__name__)

READER = 1
KINDS = {".pdf": "pdf", ".docx": "docx"}
MAX_BYTES = 64_000_000          # a document's file
MAX_TEXT = 16_000_000           # its text, in bytes
TIMEOUT_S = 90.0
MEMORY = 2 * 1024 ** 3
WRAP = 200                      # a paragraph of a Word file is one line there: cut at spaces, so lines cite closely
EDGE = 2                        # the lines looked at for a running head or foot, at each end of a page
SHORT = 8                       # a page of no more lines than this has no head or foot told from its text

_MARK = re.compile(r"\[Page (\d+)\]")
_LETTERS = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
                          "\ufb05": "st", "\ufb06": "st", "\r": None, "\0": None, "\u00a0": " ", "\u2010": "-",
                          "\u2011": "-"})
_CUT = re.compile(r"(?<![^\W\d_])([^\W\d_]{2,})(\u00ad|-)$")
_slow = set()                   # the sha256 of the documents a reader was stopped on, in this process
_WORD = re.compile(r"[^\W\d_]+")


class Unread(Exception):
    """A document that could not be read: why, without a word of it; ``final`` when the same bytes would fail again."""

    def __init__(self, why, final=False):
        super().__init__(why)
        self.final = final


class Slow(Unread):
    """A reader stopped at TIMEOUT_S."""


def kind_of(path):
    """``pdf`` or ``docx`` by the file's name, or None."""
    return KINDS.get(Path(path).suffix.lower())


def text_of(data, kind):
    """The text of a document's bytes, '' when it holds no word (a scan); ``Unread`` when it could not be read."""
    sha = hashlib.sha256(data).digest()
    if sha in _slow:
        raise Unread("its reader took too long")        # not again in this process: each try holds a pass
    try:
        return _text_of(data, kind)
    except Slow:
        _slow.add(sha)
        raise


def _text_of(data, kind):
    if len(data) > MAX_BYTES:
        raise Unread("larger than a document may be", final=True)
    said = None
    program = shutil.which("pdftotext") if kind == "pdf" else None
    confined = _confined(program) if program else None
    if confined:
        code, said = _run(confined, data)
        if code != 0:
            said = None         # a file one reader refuses, the other may read
    if said is None:
        code, said = _run([sys.executable, "-E", "-P", "-B", str(Path(__file__).with_name("page_reader.py")), kind],
                          data)
        if code != 0:
            raise Unread("no reader for it is installed" if code == 3 else "its reader could not read it",
                         final=code == 4)
    pages = said.decode("utf-8", "replace").split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    if kind == "pdf":
        pages = sewn(pages)
        if not any(page.strip() for page in pages):
            return ""
        return "\n".join(f"[Page {n}]\n{page}" for n, page in enumerate(pages, 1))
    lines = [piece for line in "\n".join(pages).translate(_LETTERS).split("\n")
             for piece in (textwrap.wrap(line, WRAP, break_long_words=False, break_on_hyphens=False)
                           if not line.startswith("#") else [line]) or [""]]
    return "\n".join(lines).strip("\n")


def _run(argv, data):
    """(exit code, what it wrote) of a reader handed ``data``: bounded in memory, in time and in what it writes;
    ``Unread`` past the last two."""
    with subprocess.Popen([*_bounds(), *argv], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env=child_env()) as proc:

        def feed():
            try:
                proc.stdin.write(data)
                proc.stdin.close()
            except OSError:
                pass            # it ended before it had read the whole

        late = threading.Event()

        def end():
            late.set()
            proc.kill()

        timer = threading.Timer(TIMEOUT_S, end)
        feeder = threading.Thread(target=feed, daemon=True)
        timer.start()
        feeder.start()
        try:
            said = proc.stdout.read(MAX_TEXT + 1)
            if len(said) > MAX_TEXT:
                raise Unread("its text is larger than a document's may be", final=True)
            code = proc.wait()
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
            feeder.join(5)
    if late.is_set():
        raise Slow("its reader took too long")
    return code, said


def _bounds():
    """The words that start a program with its memory, its time and the files it writes (none) bounded; none where the
    system lacks them."""
    program = shutil.which("prlimit")
    return [] if program is None else [program, f"--as={MEMORY}", f"--cpu={int(TIMEOUT_S)}", "--fsize=0", "--"]


def _confined(program):
    """``pdftotext``'s command, in a namespace of its own: no network, no environment, nothing of the disk but the
    system's programs, read only. None without bubblewrap: a program in C++ never reads a stranger's file loose, and
    the reader in Python serves."""
    cage = shutil.which("bwrap")
    if cage is None or not Path(program).resolve().is_relative_to("/usr"):
        return None
    folders = [word for name in ("bin", "lib", "lib64") if Path("/" + name).exists()
               for word in (("--symlink", f"usr/{name}", f"/{name}") if Path("/" + name).is_symlink()
                            else ("--ro-bind", f"/{name}", f"/{name}"))]
    return [cage, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--ro-bind", "/usr", "/usr",
            *folders, "--", program, "-q", "-enc", "UTF-8", "-", "-"]


def _heads(line, page):
    """What a line at a page's edge would be on another page if it were a running head or foot: the same words, or the
    same with one number that goes with the page's."""
    line = " ".join(line.split()).lower()
    numbers = list(re.finditer(r"\d+", line))
    return [line] * bool(re.search(r"[^\W\d_]", line)) + [
        (line[:n.start()], int(n.group()) - page, line[n.end():]) for n in numbers if len(n.group()) < 7]


def sewn(pages):
    """The pages' lines without what repeats at their edges, their cut words whole (see the module's doc)."""
    pages = [page.translate(_LETTERS).split("\n") for page in pages]
    edges = []
    for page in pages:
        said = [i for i, line in enumerate(page) if line.strip()]
        edges.append(set(said[:EDGE] + said[-EDGE:]) if len(said) > SHORT else set())
    often = Counter(head for n, (page, edge) in enumerate(zip(pages, edges))
                    for head in {head for i in edge for head in _heads(page[i], n)})
    repeated = {head for head, n in often.items() if n >= max(3, 0.3 * len(pages))}
    words = Counter(re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", " ".join(" ".join(page) for page in pages).lower()))
    out = []
    for n, (page, edge) in enumerate(zip(pages, edges)):
        lines = []
        for i, line in enumerate(page):
            if i in edge and repeated.intersection(_heads(line, n)):
                continue
            line = " ".join(line.split())
            if not line:
                if lines and lines[-1]:
                    lines.append("")
                continue
            cut = _CUT.search(lines[-1]) if lines else None
            rest = _WORD.match(line)
            if cut and rest and line[0].islower():
                whole = words[(cut.group(1) + rest.group(0)).lower()]
                dashed = words[f"{cut.group(1)}-{rest.group(0)}".lower()]
                dash = "-" if cut.group(2) == "-" and dashed > whole else ""
                lines[-1] = lines[-1][:cut.start(2)] + dash + rest.group(0)
                line = line[rest.end():].lstrip()
                if not line:
                    continue
            # A line of the document that reads as a page's mark is not one.
            lines.append(" " + line if _MARK.fullmatch(line) else line)
        out.append("\n".join(lines).strip("\n"))
    return out


def page_said(path, lines, first, last):
    """``page 3`` or ``pages 3-4``: where lines ``first``..``last`` of a PDF's text stand in it; '' for another
    file."""
    if lines is None or kind_of(path) != "pdf":
        return ""
    at = [int(found.group(1)) for line in lines[:last] if (found := _MARK.fullmatch(line))]
    if not at:
        return ""
    opened = sum(1 for line in lines[:first] if _MARK.fullmatch(line))
    start = at[max(opened, 1) - 1]
    return f"page {start}" if start == at[-1] else f"pages {start}-{at[-1]}"
