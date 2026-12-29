#!/usr/bin/env python3
"""``oo code``: the agent at work on a copy of a folder, from the terminal.

The server does the work: this module holds no engine, no sandbox and no
tool of its own. A session is a conversation bound to a workspace of the
server, into which the folder is copied. Each task typed is one run of the
agent there; its steps are printed as they come. What the runs changed is
shown as a diff, and reaches the folder only when the user, at the keyboard,
says yes to that very diff: the server refuses to write one that moved since.
Deletions are asked for apart.

What the model or a file wrote is printed with every character that would
hide or move text as its escape (``output._plain``).
"""

import difflib
import json
import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import click

from ..process_secrets import child_env
from .client import CLIClientError, OOClient
from .output import _line, _plain, echo_error, echo_success, format_approval

checkpoint_before_apply = True

HELP = (
    "/diff      show what changed since the folder was copied, or last written\n"
    "/apply     show it, then write it to your folder if you say yes\n"
    "/plan TASK reads and proposes how to do it; nothing can be written or run\n"
    "/go        do the last plan\n"
    "/continue  go on from where the last task stopped, in a new conversation, with the same copy;\n"
    "           what follows it is added to the task\n"
    "/notes     what it noted here; /notes drop N takes line N back\n"
    "/undo      put the copy back as it was before the last task\n"
    "/check CMD the command that must pass after each task (/check off to stop)\n"
    "/keep PATH a file or folder that must stay as it is (/keep off to stop)\n"
    "/contract  turn on or off the look at what the check saw of each task\n"
    "/skill NAME TASK gives a task with a skill to follow; /skill lists them\n"
    "/think LEVEL how long the model may think before each reply: off, low, medium, high\n"
    "/ask       ask again for each call, once all were allowed\n"
    "/verify    turn the second pass that checks each result on or off\n"
    "/new       forget the earlier tasks of this session; the copy stays\n"
    "/help      list the commands\n"
    "/quit      end the session; changes not written are asked about\n"
    "Anything else is a task. Ctrl+C stops the run, not the session."
)
# Names whose files usually hold a secret: named before a folder that holds one is copied.
_SECRET_NAMES = (".env", ".netrc", "id_rsa", "id_ed25519", "credentials.json")
_SECRET_ENDS = (".pem", ".key", ".p12", ".jks", ".kdbx")
_LOOKED = 20000
# The longest an observation, and a file's diff, is printed: the rest is counted.
_OBSERVED = 6
# The most ignored names a copy is told to leave out.
_WEIGHED = 400_000
# The most projects of a folder that are offered.
_OFFERED = 12
_IGNORED = 20000
# The project's own instructions, the first of these names the folder holds.
_INSTRUCTIONS = ("AGENTS.md", "OO.md")
# What a run is handed of earlier tasks, of the instructions and of a check: how many, and how many characters.
_REMEMBERED = 6
_KEPT = 4000
_READ = 30000
# How many times a task is given again when its check fails.
_REPAIRS = 3
_CHECK_END = "oo-check-ended:"
_PATCH = ".agent/undo"
# What a task noted goes with what it did (agent/notebook.py): put aside with the copy, and put back with it.
_NOTES = ".agent/notebook.md"
_NOTES_ASIDE = f"{{ [ -f {_NOTES} ] && cp {_NOTES} {_PATCH}/notebook.md || rm -f {_PATCH}/notebook.md; }}"
_NOTES_BACK = f"{{ [ -f {_PATCH}/notebook.md ] && cp {_PATCH}/notebook.md {_NOTES} || rm -f {_NOTES}; }}"
# What a task changed and what its check saw of it: one script, the same for both programs, and the seconds it may take.
_CONTRACT = Path(__file__).with_name("contract.sh")
_CONTRACT_ROW, _CONTRACT_END, _CONTRACT_TIME = "oo-contract\t", "oo-contract-ended", 80
_NAMED = 6
_DIFF_LINES = 400
# How long a model may think before each reply; the server's own levels, and its own choice when none is asked.
THINKING = ("off", "low", "medium", "high")
_ENDS = {
    "cancelled": "stopped",
    "max_rounds": "stopped at its limit of rounds",
    "doom_loop": "stopped: it repeated the same call",
    "no_progress": "stopped: its last rounds brought nothing new",
    "context_full": "stopped: the thread had no room left",
    "error": "failed",
}


# The ends a task can be gone on from.
_GOES_ON = ("context_full", "max_rounds", "no_progress", "doom_loop", "cancelled")


def native_program() -> Path | None:
    """The same command built from ``rust/oo_code`` (``scripts/build_oo_code.sh``), or None: this module then runs."""
    program = Path(__file__).resolve().parent.parent / "native" / "oo-code"
    return program if program.is_file() and os.access(program, os.X_OK) else None


def run_native(program: Path, folder: Path, task: str | None, *, model: str, check: str, verify: bool, whole: bool, tries: int,
               api_url: str, color: bool, keep: Any = (), contract: bool = True, think: str = "", plain: bool = False,
               empty: bool = False) -> int:
    """Hand the terminal to the built program; its exit code."""
    # Each value is joined to its option, and the task follows "--": none can be read as an option.
    words = [str(program), f"--dir={folder}", f"--api-url={api_url}", f"--tries={tries}"]
    words += [f"--{name}={value}" for name, value in (("model", model), ("check", check), ("think", think)) if value]
    words += (["--verify"] if verify else []) + (["--all"] if whole else []) + (["--plain"] if plain else [])
    words += ["--empty"] if empty else []
    words += [f"--keep={name}" for name in keep] + ([] if contract else ["--no-contract"])
    words += ["--", task] if task else []
    env = child_env()
    if not color:
        env["NO_COLOR"] = "1"
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        # Ctrl+C belongs to the program, which stops its run with it.
        return subprocess.run(words, env=env, check=False,
                              preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)).returncode
    finally:
        signal.signal(signal.SIGINT, before)


def asked_in_app(client: Any) -> dict:
    """How ``oo code`` starts as chosen in the app (``oo_code_choices``); as when nothing was chosen, where the server
    does not say."""
    from ..oo_code_choices import read
    try:
        return read(client.get("/api/oo-code"))
    except (CLIClientError, OSError, ValueError):
        return read(None)


def share_terminal(program: Path, folder: Path, *, window: bool) -> int:
    """Open the shared terminal on ``folder``, here or in an Alacritty window of its own; its exit code."""
    words = [str(program), "--terminal", f"--dir={folder}"]
    if window:
        try:
            subprocess.Popen(["alacritty", "--title", "Shared with the agent", "-e", *words], env=child_env(),
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        except FileNotFoundError:
            echo_error("alacritty was not found: run this command without --window in the terminal to share.")
            return 2
        return 0
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        return subprocess.run(words, env=child_env(), check=False,
                              preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)).returncode
    finally:
        signal.signal(signal.SIGINT, before)


def empty_folder() -> list[Path]:
    """Make a new folder of the person's, for a session that starts from nothing: what ``/apply`` writes goes there.
    The folders that were made, that one first."""
    held, made = Path.home().resolve() / "oo-code", []
    if not held.is_dir():
        held.mkdir()
        made.append(held)
    name = time.strftime("%Y-%m-%d-%H%M")
    for more in ("", *(f"-{at}" for at in range(2, 100))):
        try:
            (held / f"{name}{more}").mkdir()
        except FileExistsError:
            continue
        return [held / f"{name}{more}", *made]
    raise OSError(f"{held} holds too many folders of this minute")


def leave_no_empty_folder(made: list[Path]) -> None:
    """Remove the folders ``empty_folder`` made where nothing was written there: one that holds anything stays."""
    for one in made:
        try:
            one.rmdir()
        except OSError:
            return


def refused_folder(folder: Path) -> str | None:
    """Why ``folder`` is not one to copy whole, or None: not a folder, the root, the home folder or one above it."""
    if not folder.is_dir():
        return f"{folder} is not a folder"
    home = Path.home().resolve()
    if folder == home or folder in home.parents:
        return f"{folder} holds your whole home: choose a project's folder, or start from nothing with --empty"
    return None


def ignored_in(folder: Path) -> list[str]:
    """What git ignores in ``folder``, a whole folder by its one name; nothing where git does not answer."""
    # The folder's own settings could name a program for git to run (fsmonitor): that one is turned off.
    try:
        said = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", "-C", str(folder), "ls-files", "-z", "--others", "--ignored",
             "--exclude-standard", "--directory"], env=child_env(), capture_output=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if said.returncode != 0:
        return []
    names = [name.rstrip("/") for name in said.stdout.decode("utf-8", errors="replace").split("\0")]
    return [name for name in names if name and name != "."][:_IGNORED]


def projects_in(folder: Path, left_out: Any = ()) -> list[str]:
    """The git projects ``folder`` holds, three folders down at most, the one worked on last first; what a project holds
    is its own. They are looked for nearest first, so that a heavy folder beside one does not hide it."""
    away, found, seen, level = {str(folder / name) for name in left_out}, [], 0, [str(folder)]
    for depth in range(4):
        below: list[str] = []
        for place in level:
            if seen > _WEIGHED:
                break
            try:
                entries = sorted(os.scandir(place), key=lambda entry: entry.name)
            except OSError:
                continue
            seen += len(entries)
            if depth and any(entry.name == ".git" for entry in entries):
                found.append(place)
                continue
            for entry in entries:
                try:
                    if entry.path not in away and entry.is_dir(follow_symlinks=False):
                        below.append(entry.path)
                except OSError:
                    continue
        level = below

    def worked(place: str) -> float:
        times = [0.0]
        for name in (".git", ".git/HEAD", ".git/index"):
            try:
                times.append(os.lstat(os.path.join(place, name)).st_mtime)
            except OSError:
                continue
        return max(times)

    return [os.path.relpath(place, folder) for place in sorted(found, key=lambda place: (-worked(place), place))]


def copy_caps() -> tuple[int, int] | None:
    """The most bytes and files the server of this installation copies, from the settings it reads; None where they
    cannot be read: the server then says it itself."""
    try:
        import yaml

        said = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "sandbox.yaml").read_text(encoding="utf-8"))
        return min(int(said["clone_max_bytes"]), 16 * 1024**3), int(said["clone_max_files"])
    except (ImportError, OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        return None


def over_the_caps(folder: Path, left_out: Any = ()) -> str:
    """By what ``folder`` goes over what is copied, in words, or nothing: the look ends as soon as it does."""
    caps = copy_caps()
    if caps is None:
        return ""
    away, size, files, left = {str(folder / name) for name in left_out}, 0, 0, [str(folder)]
    while left:
        try:
            entries = list(os.scandir(left.pop()))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.path in away or entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    left.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    size, files = size + entry.stat(follow_symlinks=False).st_size, files + 1
            except OSError:
                continue
            if size > caps[0]:
                return f"more than {_weight(caps[0])}"
            if files > caps[1]:
                return f"more than {caps[1]} files"
    return ""


def chosen_project(folder: Path, whole: bool) -> Path | None:
    """The folder to work on: ``folder`` where it can be copied, or the project of it chosen by its number; None where
    there is none, or none was chosen."""
    while True:
        left_out = [] if whole else ignored_in(folder)
        over = over_the_caps(folder, left_out)
        if not over:
            return folder
        projects = projects_in(folder, left_out)[:_OFFERED]
        if not projects:
            echo_error(too_large(folder, left_out))
            return None
        click.echo(f"{_line(folder)} is too large to copy: {over}. The projects in it, the last worked on first:")
        for at, name in enumerate(projects, 1):
            click.echo(f"  {at:>2}  {_line(name)}")
        while True:
            try:
                typed = click.prompt("Which one? Its number, or Enter to leave", default="", show_default=False).strip()
            except click.Abort:
                click.echo()
                return None
            if not typed:
                return None
            if typed.isascii() and typed.isdigit() and 0 < int(typed[:4]) <= len(projects):
                break
        folder = folder / projects[int(typed[:4]) - 1]


def too_large(folder: Path, left_out: Any = ()) -> str:
    """What is said of a folder the server finds too large to copy: what weighs in it, and the git projects it holds."""
    away, weights, seen = {str(folder / name) for name in left_out}, {}, 0
    left, projects = [(str(folder), "")], projects_in(folder, left_out)
    while left and seen < _WEIGHED:
        place, top = left.pop()
        try:
            entries = sorted(os.scandir(place), key=lambda entry: entry.name)
        except OSError:
            continue
        for entry in entries:
            seen += 1
            if seen > _WEIGHED:
                break
            if entry.path in away or entry.is_symlink():
                continue
            name = top or entry.name
            held = weights.setdefault(name, [0, 0])
            try:
                if entry.is_dir(follow_symlinks=False):
                    left.append((entry.path, name))
                elif entry.is_file(follow_symlinks=False):
                    held[0] += entry.stat(follow_symlinks=False).st_size
                    held[1] += 1
            except OSError:
                continue
    least = "at least " if left or seen > _WEIGHED else ""
    rows = [f"{_line(folder)} is too large to copy. What weighs most in it:"]
    for name, (size, files) in sorted(weights.items(), key=lambda one: (-one[1][0], one[0]))[:5]:
        rows.append(f"  {least}{_weight(size)}  {files} file(s)  {_line(name)}")
    rows.append(f"Projects in it: {', '.join(_line(name) for name in sorted(projects)[:8])}. Give one with --dir, or "
                "start oo code from it." if projects else
                "Give the folder of one project with --dir, or start oo code from it.")
    return "\n".join(rows)


def _weight(size: int) -> str:
    """A size in the unit that reads best, a thousand by a thousand."""
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.1f} MB"


def secrets_in(folder: Path, left_out: Any = ()) -> list[str]:
    """The files of ``folder`` whose name says they may hold a secret, among the first ones met, by their path."""
    found, seen, away = [], 0, {Path(name) for name in left_out}
    for path in folder.rglob("*"):
        seen += 1
        if seen > _LOOKED or len(found) >= 10:
            break
        name, own = path.name, path.relative_to(folder)
        if away and (own in away or any(parent in away for parent in own.parents)):
            continue
        if name in _SECRET_NAMES or name.startswith(".env.") or name.endswith(_SECRET_ENDS):
            found.append(str(path.relative_to(folder)))
    return found


def shown_call(result: dict[str, Any]) -> list[str]:
    """One tool result as rows: the tool and whether it ran, then the first lines of what it gave."""
    ran = bool(result.get("executed"))
    head = f"  {'ran' if ran else 'not run'}  {_line(result.get('tool_name', '?'))}"
    if not ran and result.get("reason"):
        head += f": {_line(result['reason'])}"
    lines = _plain(result.get("observation") or "").strip().splitlines()
    rows = [head] + [f"    | {line[:200]}" for line in lines[:_OBSERVED]]
    if len(lines) > _OBSERVED:
        rows.append(f"    ({len(lines) - _OBSERVED} more lines)")
    return rows


def contract_words(output: str) -> list[tuple[str, str]] | None:
    """What the contract's script found, a word and a name a row; None when it compared nothing."""
    rows = [row for row in output.split("\n") if row.startswith(_CONTRACT_ROW)]
    found = [(word, name) for word, _, name in (row[len(_CONTRACT_ROW):].partition("\t") for row in rows)]
    compared = _CONTRACT_END in output.split("\n") and ("nothing_kept", "") not in found
    return found if compared else None


def contract_names(found: list[tuple[str, str]], word: str, most: int = _NAMED) -> str:
    """The names found under ``word``, the first ones, and how many more there are."""
    names = [_line(name) for one, name in found if one == word]
    more = len(names[most:]) + sum(int(count) for one, count in found if one == f"more:{word}" and count.isdigit())
    return ", ".join(names[:most]) + (f" and {more} more" if more else "")


# What each word means to a person. A row under "Held" is a fact the trials saw, never a judgement of the work.
_CONTRACT_SAID = (
    ("seen", "Held: the check fails without this change, and passes with it."),
    ("own_holds", "Held: the check also passes with its own files as they were before this task: {}"),
    ("own_only", "Not observed: only the check's own files that this task wrote see its work: {}"),
    ("own_fails", "Not observed: the check passes only with its own files as this task changed them: {}"),
    ("only_own", "Not observed: this task changed only files that say what the check does: {}"),
    ("unseen", "Not observed: the check passes without this change too, so it does not show the work."),
    ("anywhere", "Not observed: the check passes in an empty folder too, so it does not look at the copy it runs in."),
    ("named", "Not observed: whether this file is the work or what judges it, for the check names it: {}"),
    ("blind", "Not observed: the check passes without the change to: {}"),
    ("untried", "Not observed: the check was not tried without the change to: {}"),
    ("late", "Not observed: the check takes too long to be run again without the change."),
    ("unsteady", "Not observed: the check does not say the same thing twice, so nothing can be told from it."),
    ("elsewhere", "Not observed: the check does not pass in a second copy, so it was not tried without the change."),
    ("no_room", "Not observed: there was no room for a second copy, to try the check without the change."),
    ("nothing_kept", "Not observed: the copy as it was could not be read, so nothing was compared."),
)


def contract_rows(found: list[tuple[str, str]] | None) -> list[str]:
    """The contract of a task whose check passed, as rows: what held, and what nothing here observed."""
    if found is None:
        found = [("nothing_kept", "")]
    if not found:
        return ["Not observed: this task changed no file."]
    words = {word for word, _ in found}
    return [said.format(contract_names(found, word)) for word, said in _CONTRACT_SAID if word in words]


class CodeSession:
    """One session of ``oo code``: its workspace on the server, its runs, and the way back to the folder."""

    def __init__(self, client: OOClient, folder: Path, *, model: str = "", verify: bool = False,
                 color: bool = True, say: Callable[[str], None] | None = None,
                 confirm: Callable[[str], bool] | None = None, pause: float = 0.4, check: str = "",
                 left_out: Any = (), tries: int = 1, keep: Any = (), contract: bool = True,
                 think: str = "", allow: Callable[[str], str] | None = None) -> None:
        self.client, self.folder, self.model = client, folder, model
        self.verify, self.color, self.pause, self.think = verify, color, pause, think
        self.say = say or click.echo
        self.confirm = confirm or (lambda question: click.confirm(question, default=False))
        if allow is None and confirm is not None:
            def allow(question: str) -> str:
                return "y" if self.confirm(question) else "n"
        self.allow = allow or (lambda question: click.prompt(f"{question} [y/n/a]  a: all, for this session", default="n",
                                                             show_default=False))
        self.all_allowed = False    # the person's "a": every call of the agent runs without being asked about
        self.session = self.conversation = ""
        self.lasts = False
        self.left_out, self.tries = list(left_out), max(1, tries)
        self.check, self.told, self.planned, self.saved = check, [], "", False
        self.spoken = ""            # the model's last words, as they came
        # What must stay as it is, each with the digest of what it was: None until it is read.
        self.kept: dict[str, str | None] = {name: None for name in keep if name.strip() and "\n" not in name}
        self.contract, self.seal, self.failed, self.answered = contract, "", "", False
        self.skill = ""             # what the task under way was given to follow
        self.resumes, self.before = False, ""   # the next run goes on from the last one's; what the check says first

    # -- The workspace ---------------------------------------------------------

    def open(self) -> dict[str, Any]:
        """Make the workspace, copy the folder there and bind a conversation to it; a failure leaves none behind."""
        made = self.client.post("/api/sandbox/create", {"label": f"oo code: {self.folder.name}"[:80]})
        self.session, self.lasts = made["session_id"], made.get("lasts") is True
        try:
            copied = self.client.post(f"/api/sandbox/{self.session}/clone", {
                "src_path": str(self.folder), **({"left_out": self.left_out} if self.left_out else {})})
            talk = self.client.post("/api/conversations", {"title": f"oo code: {self.folder.name}"[:80]})
            self.conversation = str(talk["id"])
            self.client.post("/api/sandbox/bind",
                             {"conversation_id": self.conversation, "session_id": self.session})
        except BaseException:
            self.close()
            raise
        return copied

    def left(self) -> str:
        """What becomes of a copy left with its changes: it is kept, encrypted, or goes with the server."""
        return ("the copy is kept with its changes, among the saved workspaces of the application" if self.lasts else
                "the copy lasts only as long as the server runs, its changes with it")

    def close(self) -> None:
        """Remove the workspace; the conversation, which holds no file, stays with the others."""
        session, self.session = self.session, ""
        if session:
            try:
                self.client.delete(f"/api/sandbox/{session}")
            except CLIClientError as exc:
                echo_error(f"the workspace was not removed: {exc}", color=self.color)

    # -- A run -----------------------------------------------------------------

    def documents(self, checked: str = "") -> list[dict[str, str]]:
        """What a task comes with: the project's instructions, the earlier tasks, and the check that failed. The
        server hands them to the model as data, apart from the task."""
        found = []
        for name in _INSTRUCTIONS:
            path = self.folder / name
            if path.is_file() and not path.is_symlink():
                found.append({"name": f"The project's instructions ({name})", "kind": "file",
                              "content": path.read_text(encoding="utf-8", errors="replace")[:_READ]})
                break
        if self.told:
            said = "\n\n".join(f"Task: {task}\nAnswer: {answer}" for task, answer in self.told[-_REMEMBERED:])
            found.append({"name": "Earlier in this session, oldest first", "kind": "retrieved",
                          "content": said[-_READ:]})
        if self.kept:
            found.append({"name": "Files and folders that must stay as they are", "kind": "file",
                          "content": "\n".join(self.kept)[:_READ]})
        if checked:
            found.append({"name": f"The check failed after the last attempt: {self.failed or self.check}"[:200],
                          "kind": "tool",
                          "content": checked[-_READ:]})
        return found

    def work(self, task: str) -> str:
        """One task to its end: a way back kept, then attempts, each from the copy as it was, until one passes the
        check. The last one stays when none does. Without a check, or a way back, there is one attempt."""
        self.hold()
        self.keep()
        told = list(self.told)
        for left in range(self.tries - 1, -1, -1):
            ended = self._attempt(task)
            if ended != "check_failed" or not left or not self.saved:
                break
            if not self._restore():
                echo_error("the copy could not be put back: the last attempt stays", color=self.color)
                break
            # What a failed attempt said of its work is not true of the copy any more.
            self.told = list(told)
            self.say(f"Starting over from the copy as it was; {left} attempt(s) left.")
        return ended

    def _attempt(self, task: str) -> str:
        """The run, then the check, and the task again with the check's output while it fails."""
        ended = self.run(task)
        for attempt in range(_REPAIRS + 1):
            if ended != "done" or not (self.check or self.kept):
                return ended
            listed = self._look("list") if self.check and self.contract else None
            passed, output, self.failed = True, "", self.check
            if self.check:
                passed, output = self.checked()
            # After the check, which could move them too.
            held = self._look("kept") if self.kept else None
            moved = contract_names(held or [], "moved", 20)
            if moved:
                self.failed = self.check if not passed else "files that must stay as they are"
                passed, output = False, f"{output}\nThese files must stay as they are, and changed: {moved}\n"
            if passed:
                if self.check:
                    echo_success(f"The check passes: {_line(self.check)}", color=self.color)
                self._observe(listed, held)
                return ended
            last = attempt == _REPAIRS
            echo_error(f"The check fails: {_line(self.failed)}" + ("" if last else "; trying again"),
                       color=self.color)
            for row in _plain(output).strip().splitlines()[-_OBSERVED:]:
                self.say(f"    | {row[:200]}")
            if not last:
                ended = self.run(task, checked=output)
        return "check_failed"

    def go_on(self, added: str = "") -> str:
        """Go on with the task that stopped before its end, in a conversation of its own: the workspace goes there
        with what the last run left, and the check says first where things stand. Its task, "" when none was left."""
        left = (self.client.get(f"/api/sandbox/handover?conversation_id={self.conversation}") or {}).get("handover")
        if not left:
            self.say("Nothing was left to go on from: the last task ended, or did nothing.")
            return ""
        talk = str(self.client.post("/api/conversations", {"title": f"oo code: {self.folder.name}"[:80]})["id"])
        try:
            self.client.post("/api/sandbox/handover", {"conversation_id": self.conversation, "to": talk})
        except BaseException as failed:
            # An answer that was lost is no refusal: where the workspace is says which.
            if not (self.client.get(f"/api/sandbox/bind/{talk}") or {}).get("session_id"):
                self.client.delete(f"/api/conversations/{talk}")
                raise
            if not isinstance(failed, Exception):
                self.conversation, self.resumes = talk, True
                raise
        self.conversation, self.resumes = talk, True
        if self.check:
            passed, output = self.checked()
            self.failed = self.check
            self.before = "" if passed else output
            self.say(f"The check {'passes' if passed else 'fails'} where it stopped: {_line(self.check)}")
        return "\n\n".join(filter(None, (str(left.get("task") or ""), added)))

    def notes(self, words: list[str]) -> None:
        """Show the notebook of the workspace, or take a line of it back ("drop N")."""
        place = f"/api/sandbox/{self.session}/notebook"
        if len(words) == 2 and words[0] == "drop" and words[1].isascii() and words[1].isdigit():
            lines = self.client.post(f"{place}/{words[1]}/take-back", {}).get("lines") or ()
        elif words:
            self.say("/notes shows what it noted here; /notes drop N takes line N back.")
            return
        else:
            lines = self.client.get(place).get("lines") or ()
        if not lines:
            self.say("It has noted nothing here yet.")
        for one in reversed(lines):
            struck = f" ({_line(one.get('struck'))})" if one.get("struck") else ""
            self.say(f"#{one.get('number')}{struck} {_line(one.get('kind'))}: {_line(one.get('text'))}")

    def plan(self, task: str) -> str:
        """Ask for a plan: the run reads, and can neither write nor run a command."""
        ended = self.run(task, plan=True)
        self.planned = task if ended == "done" else ""
        if self.planned:
            self.say("/go does it; or type what to change.")
        return ended

    def _bash(self, command: str, timeout: int = 120) -> dict[str, Any]:
        return self.client.post("/api/sandbox/execute", {
            "session_id": self.session, "tool_name": "bash", "arguments": {"command": command, "timeout": timeout}})

    def _inside(self) -> str:
        """The copy's place in the workspace, quoted for its shell."""
        return shlex.quote(self.folder.name)

    def checked(self) -> tuple[bool, str]:
        """Run the check in the copy; whether it passed, and what it printed."""
        # Its output is kept in a file and its end printed: the sandbox keeps the start of a long one, and would lose
        # the mark that says how the check ended.
        done = self._bash(f"mkdir -p {_PATCH}; ( cd {self._inside()} && ( {self.check}\n) ) > {_PATCH}/check.txt 2>&1; "
                          f"code=$?; tail -c {_READ} {_PATCH}/check.txt; echo; echo {_CHECK_END}$code")
        output = str(done.get("result") or "")
        head, mark, code = output.rpartition(_CHECK_END)
        return bool(mark) and code.strip().split()[:1] == ["0"], head or output

    def _look(self, mode: str, listed: str = "", asked: str = "") -> list[tuple[str, str]] | None:
        """One look at the workspace, by the mode of the contract's script; None when nothing could be compared."""
        if mode in ("list", "try") and not self.saved:
            return None
        values = {"MODE": mode, "NAME": self.folder.name, "CHECK": self.check, "LIMIT": str(_CONTRACT_TIME),
                  "KEEP": asked or "\n".join(self.kept), "MARKS": "\n".join(mark or "" for mark in self.kept.values()),
                  "SEAL": self.seal, "LISTED": listed}
        named = "\n".join(f"{name}={shlex.quote(value)}" for name, value in values.items())
        return contract_words(str(self._bash(f"{named}\n{_CONTRACT.read_text(encoding='utf-8')}").get("result") or ""))

    def hold(self) -> None:
        """Read what each name to keep holds now, once; a name nothing answers to is said, and not held."""
        for name in [name for name, mark in self.kept.items() if mark is None]:
            found = dict(self._look("mark", asked=name) or ())
            if "marked" in found:
                self.kept[name] = found["marked"]
                continue
            del self.kept[name]
            echo_error(f"Not held: {_line(name)}: " + ("nothing in the copy has this name" if "nothing" in found
                                                       else "the copy could not be read"), color=self.color)

    def _observe(self, listed: list[tuple[str, str]] | None, held: list[tuple[str, str]] | None) -> None:
        """Say what held and what nothing observed, once a task passed; the next tasks are told it too."""
        rows = []
        if self.kept:
            names = ", ".join(_line(name) for name in self.kept)
            rows.append(f"Held: stayed as it was: {names}" if held is not None
                        else f"Not observed: whether these stayed as they were: {names}")
        if self.check and self.contract:
            rows += contract_rows(None if listed is None else self._look("try", dict(listed).get("listed", "")))
        for row in rows:
            self.say(row)
        if rows and self.answered:
            task, answer = self.told[-1]
            self.told[-1] = (task, answer + "\n\nLooked at after this answer:\n" + "\n".join(rows))

    def keep(self) -> None:
        """Keep the copy as it is, for /undo; said when it cannot be."""
        done = self._bash(f"mkdir -p {_PATCH} && {_NOTES_ASIDE} && tar -cf {_PATCH}/before.tar {self._inside()} && "
                          f"sha256sum < {_PATCH}/before.tar && echo kept")
        said = str(done.get("result") or "").strip()
        self.saved, self.seal = said.endswith("kept"), said[:64]
        if not self.saved:
            self.say("(no way back could be kept for this task: /undo will not work)")

    def _restore(self) -> bool:
        done = self._bash(f"tar -tf {_PATCH}/before.tar > /dev/null && rm -rf {self._inside()} && "
                          f"tar -xpf {_PATCH}/before.tar && {_NOTES_BACK} && echo restored")
        return str(done.get("result") or "").strip().endswith("restored")

    def undo(self) -> bool:
        """Put the copy back as it was before the last task. The folder itself is not touched."""
        if not self.saved:
            self.say("There is nothing to undo.")
            return False
        if not self._restore():
            echo_error("the copy could not be put back", color=self.color)
            return False
        self.saved = False
        if self.told:
            self.told.pop()
        self.say("The copy is as it was before the last task.")
        return True

    def run(self, task: str, *, plan: bool = False, checked: str = "") -> str:
        """Give the agent one task and follow it to its end; how it ended, by name. Ctrl+C stops the run."""
        events: list[dict[str, Any]] = []
        closing = threading.Event()
        ready = threading.Event()
        follower = threading.Thread(target=self.client.follow_agent, args=(events.append, ready, closing),
                                    daemon=True)
        follower.start()
        ready.wait(5.0)
        asked: set[str] = set()
        shown = 0
        try:
            asking: dict[str, Any] = {"task": task, "model": self.model, "verify": self.verify,
                                      "conversation_id": self.conversation, "documents": self.documents(checked or self.before)}
            self.before = ""
            if plan:
                asking["plan"] = True
            if self.think:
                asking["think"] = self.think
            if self.skill:
                asking["skill"] = self.skill
            if self.resumes:
                asking["resume"], self.resumes = True, False
            self.client.post("/api/agent/run", asking)
            while True:
                try:
                    status = self.client.get("/api/agent/status")
                    if status.get("running"):
                        self._answer(asked)
                    else:
                        time.sleep(self.pause)
                    shown = self._print(events, shown)
                    if not status.get("running"):
                        ended = str(status.get("stop_reason") or "")
                        self.say(f"[{_ENDS.get(ended, 'done')}, {status.get('rounds', 0)} rounds]")
                        said = [str((event.get("data") or {}).get("final_text") or "") for event in events
                                if event.get("kind") == "done"]
                        self.answered = bool(said and said[-1].strip())
                        if self.answered:
                            self.told = [one for one in self.told if one[0] != task][-_REMEMBERED + 1:]
                            self.told.append((task, said[-1].strip()[:_KEPT]))
                        if ended in _GOES_ON:
                            self.say("/continue goes on from there, in a new conversation with the same copy.")
                        return ended
                    time.sleep(self.pause)
                except KeyboardInterrupt:
                    self.say("\nstopping...")
                    self.client.post("/api/agent/cancel")
        finally:
            closing.set()

    def _print(self, events: list[dict[str, Any]], shown: int) -> int:
        while shown < len(events):
            event, shown = events[shown], shown + 1
            kind, data = event.get("kind"), event.get("data") or {}
            if kind == "model_output" and str(data.get("content") or "").strip():
                self.spoken = str(data["content"])
                self.say(_plain(data["content"]).strip())
            elif kind == "call_unreadable":
                self.say("  the model's call could not be read: asked to write it again")
            elif kind == "asked_again" and data.get("for") == "answer":
                self.say("  asked once more for the answer")
            elif kind == "asked_again":
                self.say("  citations: asked once more for their sentences")
            elif kind == "done" and (data.get("citations") or data.get("named")):
                # What the citations' check and the look at its names add, and the answer it kept when that is not the last one said.
                final = str(data.get("final_text") or "")
                rest = final[len(self.spoken):] if self.spoken and final.startswith(self.spoken) else final
                if rest.strip():
                    self.say(_plain(rest).strip())
            elif kind == "tool_result":
                for row in shown_call(data):
                    self.say(row)
            elif kind == "verifier_output" and str(data.get("content") or "").strip():
                self.say("  check: " + _plain(data["content"]).strip())
            elif kind == "compaction" and data.get("window"):
                self.say(f"  context: {data.get('after', 0)} of {data['window']} tokens held; older results and rounds "
                         "are kept in the workspace")
            elif kind == "notebook":
                self.say(f"  notebook: {data.get('lines', 0)} line(s) of the earlier tasks handed to it")
            elif kind == "context_full":
                self.say("  the thread is nearly full: it was asked to finish this step and say what comes next")
            elif kind == "reply_cut":
                self.say("  its reply was cut for want of room: it was asked to say it in fewer words")
            elif kind == "forecast":
                self.say(f"  expected: {_line(data.get('expected'))} -> "
                         + ("held" if data.get("held") is True else f"missed, {_line(data.get('ended'))}"))
            elif kind == "thought_ended":
                self.say(f"  thought: about {data.get('tokens', 0)} tokens, then asked to act on it"
                         + (" (ended in the middle of a line)" if data.get("cut") else ""))
            elif kind == "error":
                echo_error(_line(data.get("error", "the run failed")), color=self.color)
        return shown

    def _allowed(self, typed: str) -> bool:
        """What the person typed of a held call; "a" stands for every call of the session after it."""
        word = typed.strip().lower()
        if word in ("a", "all"):
            self.all_allowed = True
            self.say("The agent's calls are no longer asked about in this session; /ask asks again. "
                     "What is written to your folder still is.")
        return word in ("y", "yes", "a", "all")

    def _answer(self, asked: set[str]) -> None:
        """Ask the user for each call of this session the server holds; each is asked once."""
        for held in self.client.get("/api/security/tool-approval/pending").get("pending") or ():
            aid = str(held.get("approval_id") or "")
            if not aid or aid in asked or str(held.get("conversation_id") or "") != self.conversation:
                continue
            asked.add(aid)
            stopped = False
            try:
                if self.all_allowed:
                    allowed = True
                    self.say(f"  allowed: {_line(held.get('tool_name'))}")
                else:
                    self.say(format_approval(held, color=self.color))
                    allowed = self._allowed(self.allow("Allow this call?"))
            except (KeyboardInterrupt, click.Abort):
                allowed, stopped = False, True
            try:
                self.client.answer_approval(aid, allowed)
            except CLIClientError as exc:
                echo_error(f"the answer came too late: {exc}", color=self.color)
            if stopped:
                raise KeyboardInterrupt

    # -- Back to the folder ------------------------------------------------------

    def changes(self) -> dict[str, Any]:
        return self.client.get(f"/api/sandbox/{self.session}/diff")

    def show(self, diff: dict[str, Any]) -> bool:
        """Print a diff whole, or say what of it cannot be; whether there is any."""
        entries = diff.get("entries") or []
        if not entries:
            self.say("Nothing changed.")
            return False
        for entry in entries:
            self.say(f"{entry['kind']}  {_line(entry['path'])}")
            for row in self._rows_of(entry, diff.get("cloned_mount") or ""):
                self.say(row)
        return True

    def _rows_of(self, entry: dict[str, Any], mount: str) -> list[str]:
        if entry["kind"] == "deleted":
            return []
        new = self.client.get(f"/api/sandbox/preview/{self.session}/{quote(entry['path'])}")
        if new.get("is_binary"):
            return [f"    (not text, {new.get('size', 0)} bytes)"]
        old = ""
        if entry["kind"] == "modified" and mount and entry["path"].startswith(mount + "/"):
            try:
                old = (self.folder / entry["path"][len(mount) + 1:]).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                return ["    (your file cannot be read as text: the change is not shown)"]
        rows = [_plain(row.rstrip("\n")) for row in difflib.unified_diff(
            old.splitlines(), str(new.get("content") or "").splitlines(), "yours", "changed", lineterm="")][2:]
        if len(rows) > _DIFF_LINES:
            rows = rows[:_DIFF_LINES] + [f"    ({len(rows) - _DIFF_LINES} more lines of this change are not shown)"]
        if new.get("truncated"):
            rows.append("    (the file is long: its end is not shown)")
        return rows

    def apply(self) -> bool:
        """Show the diff, ask, and write it; whether nothing is left to write."""
        diff = self.changes()
        if not self.show(diff):
            return True
        writes = [entry["path"] for entry in diff["entries"] if entry["kind"] != "deleted"]
        gone = [entry["path"] for entry in diff["entries"] if entry["kind"] == "deleted"]
        yes = bool(writes) and self.confirm(f"Write {len(writes)} file(s) to {self.folder}?")
        drop = bool(gone) and self.confirm(f"Delete {len(gone)} file(s) from {self.folder}?")
        if not yes and not drop:
            self.say("Nothing was written.")
            return False
        # What an earlier writing left approved, one that failed or an answer since changed, is no yes to this one.
        self.client.post(f"/api/sandbox/{self.session}/reject")
        if yes:
            self.client.post(f"/api/sandbox/{self.session}/approve", {"paths": writes})
        if drop:
            self.client.post(f"/api/sandbox/{self.session}/confirm-deletions", {"paths": gone})
        done = self.client.post(f"/api/sandbox/{self.session}/apply", {"diff_hash": diff["diff_hash"]})
        for entry in done.get("refused") or ():
            echo_error(f"{_line(entry['path'])}: {_line(entry['error'])}", color=self.color)
        echo_success(f"{len(done.get('applied') or ())} written, {len(done.get('deleted') or ())} deleted",
                     color=self.color)
        return not done.get("refused") and yes == bool(writes) and drop == bool(gone)

    def leave(self) -> bool:
        """What is asked before the session ends: whether it may, its changes written or given up by a yes."""
        try:
            if not self.changes().get("entries") or self.apply():
                return True
        except CLIClientError as exc:
            echo_error(f"the changes were not written: {exc}", color=self.color)
        return self.confirm("Leave, and lose what was not written?")


def converse(session: CodeSession, first: str | None, read: Callable[[], str | None]) -> None:
    """Run the first task when there is one, then each line typed, until /quit or the end of input."""
    line = first
    while True:
        if line is None:
            line = read()
        if line is None or line.strip() in ("/quit", "/exit"):
            return
        text, line = line.strip(), None
        if not text:
            continue
        try:
            if text == "/diff":
                session.show(session.changes())
            elif text == "/apply":
                session.apply()
            elif text == "/undo":
                session.undo()
            elif text == "/new":
                session.told, session.planned = [], ""
                session.say("The earlier tasks are forgotten; the copy stays as it is.")
            elif text.startswith("/plan ") and text[6:].strip():
                session.plan(text[6:].strip())
            elif text == "/check" or text.startswith("/check "):
                named = text[7:].strip()
                if named:
                    session.check = "" if named == "off" else named
                session.say(f"The check: {_line(session.check)}" if session.check else "No check is set.")
            elif text == "/keep" or text.startswith("/keep "):
                named = text[6:].strip()
                if named == "off":
                    session.kept = {}
                elif named:
                    session.kept.setdefault(named, None)
                    session.hold()
                session.say("Must stay as they are: " + ", ".join(_line(name) for name in session.kept)
                            if session.kept else "Nothing is held to stay as it is.")
            elif text.split()[0] == "/notes":
                session.notes(text[len("/notes"):].split())
            elif text == "/contract":
                session.contract = not session.contract
                session.say(f"The look at what the check saw is {'on' if session.contract else 'off'}.")
            elif text == "/go" and not session.planned:
                session.say("There is no plan to do: /plan TASK makes one.")
            elif text.split()[:1] == ["/think"]:
                level = text[len("/think"):].strip()
                if level in THINKING:
                    session.think = level
                    session.say(f"The model may think at the level {level} before each reply.")
                else:
                    session.say(f"/think {' or '.join(THINKING)}; it is now {session.think or 'medium'}.")
            elif text.split()[:1] == ["/skill"] and len(text.split(None, 2)) < 3:
                for one in session.client.get("/api/agent/coding-skills").get("skills") or ():
                    session.say(f"{_line(one.get('name'))}: {_line(one.get('when'))}")
                session.say("/skill NAME TASK: a skill is given a task to do.")
            elif text == "/ask":
                session.all_allowed = False
                session.say("Each call that has to be is asked about.")
            elif text == "/verify":
                session.verify = not session.verify
                session.say(f"The second pass is {'on' if session.verify else 'off'}.")
            elif text.startswith("/") and text != "/go" and text.split()[0] not in ("/skill", "/continue"):
                session.say(HELP)
            else:
                # /go gives the planned task again, in the words the user typed: the plan itself is among the
                # earlier answers the run reads.
                task = session.planned if text == "/go" else (
                    session.go_on(text[len("/continue"):].strip()) if text.split()[0] == "/continue" else text)
                if not task:
                    continue
                if text.split()[0] == "/skill":
                    _word, session.skill, task = text.split(None, 2)
                try:
                    session.work(task)
                finally:
                    session.skill = ""
                session.planned = ""
                count = len(session.changes().get("entries") or ())
                if count:
                    session.say(f"{count} file(s) changed in the copy: /diff to read them, /apply to keep them.")
                    if not session.check and session.contract:
                        session.say("Not observed: no check is set, so nothing here shows that the work does what was "
                                    "asked (/check CMD).")
        except CLIClientError as exc:
            echo_error(str(exc), color=session.color)
        except (KeyboardInterrupt, click.Abort):
            session.say("[stopped]")


def parse_event(raw: Any) -> dict[str, Any] | None:
    """An agent event as the server sends it, or None for a frame that is none."""
    try:
        event = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return event if isinstance(event, dict) and isinstance(event.get("kind"), str) else None
