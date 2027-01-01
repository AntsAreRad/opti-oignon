#!/usr/bin/env python3
"""
CODE EXECUTOR -- OPTI-OIGNON 1.4.0 (F3)

Sandboxed code execution: Python, R and Bash, and the other languages of
``_MORE_LANGUAGES`` this machine holds.

Every run is a client of the server's sandbox manager, the runner the agent's
tools use: the script is written into a sandbox workspace by the shared file
handler, so the command validator reads it, and runs through
``SandboxManager.execute_command``. There is no other runner. Without a usable
sandbox a run is refused, never moved to this machine:
- Off unless the user turns on the ``code_execution`` setting
- Timeout enforcement (default 30s, at most 120s)
- Output, memory and file size limits: the sandbox's own
- One sandbox per run, destroyed after it; one per conversation in
  persistent mode, destroyed by a reset
- Output images copied out only as regular files, never through a link

Architecture:
    - CodeBlock: dataclass for a parsed code block from LLM output
    - ExecutionResult: dataclass for execution outcome
    - CodeExecutor: main engine (execute, detect_language, extract_code_blocks)
    - Module-level singleton: code_executor

Author: Leon
"""

import hashlib
import logging
import os
import re
import secrets
import shutil
import stat
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class CodeBlock:
    """A fenced code block parsed from LLM output."""
    code: str
    language: str
    start_pos: int
    end_pos: int


@dataclass
class ExecutionResult:
    """Result of a code execution."""
    success: bool
    stdout: str
    stderr: str
    return_code: int
    execution_time: float
    language: str
    truncated: bool = False
    error_message: str = ""
    output_files: list[str] = field(default_factory=list)
    working_dir: str = ""
    # False when the code never ran: execution is off, the language or its
    # runtime is missing, or the sandbox is unavailable or refused the run.
    ran: bool = True


# Regex to match fenced code blocks.
# Handles: optional leading spaces, language tag with special chars (c++, c#),
# optional newline after language tag, alternative fence styles.
_CODE_BLOCK_RE = re.compile(
    # Linear on a long run: blanks from their start, the tag to its last non-blank, the code to an unblanked fence.
    r"(?:(?<![ \t])[ \t]+)?```((?:[^\n`]*[^\n` \t])?)[ \t]*\n(.*?)(?<![ \t])[ \t]*```",
    re.DOTALL,
)

# Image file extensions to detect as output
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp", ".pdf"}

# Script files to exclude from output detection
_SCRIPT_FILES = {"script.py", "script.R", "script.sh", "script.js", "script.pl", "script.rb", "script.php", "script.c",
                 "script.cpp", "script.java", "script.rs", "program"}

# Stable output directory for images from ephemeral executions. A run of a
# conversation copies them into the conversation's own folder (_outputs_of),
# a run of none into the directory itself; a conversation's deletion removes
# its folder, and the files at the top, whose conversation is not known
# (forget_outputs). From then on this process copies out nothing of it. A
# check of an answer's code keeps none (execute(keep_outputs=False)).
_OUTPUT_DIR = None
_OUTPUTS_LOCK = threading.Lock()
_FORGOTTEN_OUTPUTS: set[str] = set()

def _output_path() -> str:
    """Where the stable output directory is, made or not."""
    if _OUTPUT_DIR is not None and os.path.isdir(_OUTPUT_DIR):
        return _OUTPUT_DIR
    try:
        from .config import DATA_DIR
        return os.path.join(DATA_DIR, "exec_outputs")
    except ImportError:
        return os.path.join(tempfile.gettempdir(), "opti_exec_outputs")


def _get_output_dir() -> str:
    """Get or create a stable directory for execution output files."""
    global _OUTPUT_DIR
    if _OUTPUT_DIR is None or not os.path.isdir(_OUTPUT_DIR):
        _OUTPUT_DIR = _output_path()
        os.makedirs(_OUTPUT_DIR, exist_ok=True)
    return _OUTPUT_DIR


def _outputs_of(conv_id: str | None, root: str | None = None) -> str:
    """The folder a run's images are copied into, under ``root`` (the output directory, made when not given): its
    conversation's, named by a digest of the conversation's id (never the id itself as a path), or the output
    directory itself for a run of no conversation."""
    root = root if root is not None else _get_output_dir()
    if not conv_id:
        return root
    return os.path.join(root, "c-" + hashlib.sha256(conv_id.encode("utf-8")).hexdigest()[:32])


# A copy's free name: counted for its first tries, then drawn at random, so that no number of earlier copies of one
# name leaves it none. A file name holds at most this many bytes.
_COUNTED_TRIES = 100
_DRAWN_TRIES = 32
_NAME_MAX = 255


def _fit_name(head: str, stem: str, tail: str) -> str:
    """``head + stem + tail``, cut a whole character at a time so the name holds in ``_NAME_MAX`` bytes: the stem from
    its end, then, when a tail is longer than a name leaves room for, the tail from its end. Never a byte of a
    character: a name is cut where its characters end."""
    room = _NAME_MAX - len(os.fsencode(head))
    while stem and len(os.fsencode(stem + tail)) > room:
        stem = stem[:-1]
    while tail and len(os.fsencode(stem + tail)) > room:
        tail = tail[:-1]
    return head + stem + tail


def _create_free(output_dir: str, stamp: str, fname: str) -> tuple[str, int]:
    """A new file for a copy in ``output_dir``, named ``<stamp>_<fname>``, else ``<stamp>-<n>_<fname>``, then
    ``<stamp>-<random>_<fname>`` (what follows the first ``_`` stays the file's name, cut to fit a file name): its
    path, and a descriptor open for writing, mode 0o600. Never a file already there, nor through a link at the name
    (``O_EXCL``): another copy is never overwritten."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    stem, suffix = os.path.splitext(fname)
    marks = [""] + [f"-{n}" for n in range(1, _COUNTED_TRIES)]
    marks += [f"-{secrets.token_hex(6)}" for _ in range(_DRAWN_TRIES)]
    for mark in marks:
        path = os.path.join(output_dir, _fit_name(f"{stamp}{mark}_", stem, suffix))
        try:
            return path, os.open(path, flags, 0o600)
        except FileExistsError:
            continue
    raise FileExistsError(f"no free name for {fname} in {output_dir}")


def _drop_partial(path: str) -> None:
    """A copy that failed half-way: overwritten, then removed; removed as it is when the overwrite fails too (a full
    disk), and said when even that fails. Never raised: the run keeps its result and its other copies."""
    try:
        _overwrite_and_remove(Path(path))
        return
    except OSError as exc:
        logger.warning(f"A failed copy of a code output could not be overwritten ({exc}); removed as it is")
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning(f"A failed copy of a code output stayed: {path} ({exc})")


def _overwrite_and_remove(path: Path, said: list | None = None) -> bool:
    """Overwrite a file's bytes in place, then remove it; whether it was there. A filesystem that writes in place no
    longer holds them; a copy-on-write filesystem, a snapshot or a backup may. A link is refused, never followed.

    A file another link also names -- a backup made of links, say -- is removed without its overwrite: those bytes
    are the other copy's too. One this process may not write is made writable first, being the process's own; one
    that stays unwritable is removed without its overwrite. Each removal without its overwrite is said: in ``said``
    when it is given, in the log otherwise."""
    # Never blocks: a FIFO with no reader refuses the open rather than wait for one.
    nofollow = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    reason = None
    try:
        fd = os.open(path, os.O_WRONLY | nofollow)
    except FileNotFoundError:
        return False
    except PermissionError:
        try:
            fd, reason = _made_writable(path, nofollow)
        except FileNotFoundError:
            return False
    if fd is not None:
        try:
            held = os.fstat(fd)
            if not stat.S_ISREG(held.st_mode):
                reason = "not a regular file"
            elif held.st_nlink > 1:
                reason = "other links hold its bytes"
            else:
                left = held.st_size
                block = b"\0" * 65536
                while left > 0:
                    left -= os.write(fd, block[:min(len(block), left)])
                os.fsync(fd)
        finally:
            os.close(fd)
    os.unlink(path)
    if reason is not None:
        if said is None:
            logger.warning("a file removed without its overwrite (%s)", reason)
        else:
            said.append(reason)
    return True


def _made_writable(path: Path, nofollow: int) -> tuple:
    """(a descriptor that writes ``path``, None) once the file is made readable and writable by its owner -- it is
    this process's own --, or (None, why) when it cannot be; only a regular file no other link names is changed."""
    try:
        held = os.lstat(path)
    except FileNotFoundError:
        raise
    except OSError as exc:
        return None, type(exc).__name__
    if not stat.S_ISREG(held.st_mode):
        return None, "not a regular file"
    if held.st_nlink > 1:
        return None, "other links hold its bytes"
    try:
        os.chmod(path, stat.S_IMODE(held.st_mode) | stat.S_IRUSR | stat.S_IWUSR)
        return os.open(path, os.O_WRONLY | nofollow), None
    except OSError as exc:
        return None, type(exc).__name__


def _erase_files(paths: list[str]) -> tuple[int, list[str]]:
    """Each of ``paths`` overwritten and removed (``_overwrite_and_remove``); the count removed, and each that stays,
    named. A link is removed, never followed; a folder is emptied the same way, then removed."""
    removed, stayed = 0, []
    for path in paths:
        try:
            held = os.lstat(path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            stayed.append(f"{path} ({type(exc).__name__})")
            continue
        try:
            if stat.S_ISDIR(held.st_mode):
                inner, left = _erase_files([os.path.join(path, name) for name in sorted(os.listdir(path))])
                removed += inner
                stayed.extend(left)
                if not left:
                    os.rmdir(path)
            elif stat.S_ISLNK(held.st_mode):
                os.unlink(path)
                removed += 1
            elif _overwrite_and_remove(Path(path)):
                removed += 1
        except OSError as exc:
            stayed.append(f"{path} ({type(exc).__name__})")
    return removed, stayed

# The user setting that turns code execution on, and its value when it is
# unset or cannot be read. The settings screen writes it.
CODE_EXECUTION_SETTING = "code_execution"
CODE_EXECUTION_DEFAULT = False

_NO_SANDBOX = "Code execution needs the sandbox, which is off or unavailable."


def _user_setting(key: str, default):
    """A user setting, or ``default`` when it is unset or cannot be read."""
    try:
        from .config import config
        return config.get_user_preference(key, default)
    except Exception:
        return default


def _server_sandbox():
    """The server's sandbox manager, or None when the sandbox is off or missing."""
    try:
        from .sandbox_manager import sandbox_manager
    except Exception:
        return None
    return sandbox_manager


def _write_script(manager, session_id: str, name: str, code: str) -> str:
    """Write a script into a sandbox workspace through the shared file handler.

    The handler validates the path, holds its size limit and registers the
    content with the command validator, as it does for every sandbox client.
    Returns "" once the script is written, or the handler's error.
    """
    from .file_tools import _handle_sandbox_create_file
    reply = _handle_sandbox_create_file(session_id, name, code, _sandbox_manager=manager)
    return "" if reply.startswith("File created:") else reply

# Language aliases for normalization
_LANGUAGE_ALIASES = {
    "python": "python",
    "python3": "python",
    "py": "python",
    "r": "r",
    "rlang": "r",
    "bash": "bash",
    "sh": "bash",
    "shell": "bash",
    "zsh": "bash",
    "javascript": "javascript",
    "js": "javascript",
    "mjs": "javascript",
    "node": "javascript",
    "perl": "perl",
    "pl": "perl",
    "ruby": "ruby",
    "rb": "ruby",
    "php": "php",
    "c": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "java": "java",
    "rust": "rust",
    "rs": "rust",
}

# The languages run beside Python, R and Bash: the program each needs, its script, the command. Run when a reader asks
# for it, never by the check of an answer's code (``CHECKED_LANGUAGES``): a page's script fails under Node, and a part
# of a C program does not compile, with nothing wrong in either.
_MORE_LANGUAGES = {
    "javascript": ("node", "script.js", "node script.js"),
    "perl": ("perl", "script.pl", "perl script.pl"),
    "ruby": ("ruby", "script.rb", "ruby script.rb"),
    "php": ("php", "script.php", "php script.php"),
    "c": ("gcc", "script.c", "gcc -O1 -o program script.c -lm && ./program"),
    "cpp": ("g++", "script.cpp", "g++ -O1 -std=c++20 -o program script.cpp && ./program"),
    # Java keeps by default more room than a command may have, and warns when two of it run at once.
    "java": ("java", "script.java", "java -Xmx512m -XX:CompressedClassSpaceSize=64m -XX:ReservedCodeCacheSize=64m "
                                    "-XX:-UsePerfData script.java"),
    "rust": ("rustc", "script.rs", "rustc -O -o program script.rs && ./program"),
}
# Where the sandbox looks for a program, and the only tree of this machine it sees them in.
_SANDBOX_PATH = "/usr/local/bin:/usr/bin:/bin"
_SANDBOX_TREE = "/usr/"


def _in_the_sandbox(program: str) -> bool:
    """Whether the sandbox can run ``program``: found on its own path, held by the tree it sees, and itself rather than
    rustup's stand-in, whose compiler stays in the user's own folder."""
    found = shutil.which(program, path=_SANDBOX_PATH)
    if found is None:
        return False
    real = os.path.realpath(found)
    return real.startswith(_SANDBOX_TREE) and os.path.basename(real) != "rustup"


# Heuristics for language detection when no language tag is given. Each is
# only searched for (multiline): a line-start blank run is read on its own
# line, and a word before "<-" from its start, which finds a match exactly
# where the wider readings did, in linear time.
_PYTHON_INDICATORS = [
    r"\bimport\s+\w+",
    r"\bfrom\s+\w+\s+import\b",
    r"\bdef\s+\w+\s*\(",
    r"\bclass\s+\w+",
    r"\bprint\s*\(",
    r"\bif\s+__name__\b",
    r"\bpd\.DataFrame\b",
    r"\bnp\.\w+",
    r"^[^\S\n]*#\s*!.*python",
]

_R_INDICATORS = [
    r"\blibrary\s*\(",
    r"\brequire\s*\(",
    r"<-\s*\w+",
    r"\b\w+\s*<-",
    r"\bc\s*\(",
    r"\bdata\.frame\s*\(",
    r"\bggplot\s*\(",
    r"\bmutate\s*\(",
    r"\bfilter\s*\(",
    r"\bpipe\b|%>%",
    r"^[^\S\n]*#\s*!.*Rscript",
]

_BASH_INDICATORS = [
    r"^[^\S\n]*#!/bin/(ba)?sh",
    r"\bsudo\s+",
    r"\bapt(-get)?\s+",
    r"\bpip\s+install\b",
    r"\becho\s+",
    r"\bcd\s+",
    r"\bls\b",
    r"\bgrep\b",
    r"\bawk\b",
    r"\bsed\b",
    r"\bcat\s+",
    r"\bchmod\b",
    r"\bmkdir\b",
]


class CodeExecutor:
    """Execute code inside the server's sandbox."""

    # What the check of an answer's code runs, and what a reader may run.
    CHECKED_LANGUAGES = frozenset({"python", "r", "bash"})
    SUPPORTED_LANGUAGES = CHECKED_LANGUAGES | _MORE_LANGUAGES.keys()

    # Safety limits (output, memory and file size are the sandbox's own)
    DEFAULT_TIMEOUT = 30       # seconds
    MAX_TIMEOUT = 120          # absolute maximum

    def __init__(self, sandbox_mgr=None):
        self._sandbox_mgr = sandbox_mgr  # None: the server's own, looked up per run
        self._persistent_mode = False  # one sandbox per conversation
        self._persistent_sessions = {}  # conv_id -> sandbox session id
        self._sessions_lock = threading.Lock()
        self._detect_available_languages()

    def _detect_available_languages(self):
        """Check which language runtimes are available on the system."""
        self._available = {}
        # Python
        for cmd in ["python3", "python"]:
            if shutil.which(cmd):
                self._available["python"] = cmd
                break
        # R
        if shutil.which("Rscript"):
            self._available["r"] = "Rscript"
        # Bash
        for cmd in ["/bin/bash", "/usr/bin/bash"]:
            if os.path.isfile(cmd) and os.access(cmd, os.X_OK):
                self._available["bash"] = cmd
                break
        if "bash" not in self._available and shutil.which("bash"):
            self._available["bash"] = shutil.which("bash")
        for language, (program, _script, _command) in _MORE_LANGUAGES.items():
            if _in_the_sandbox(program):
                self._available[language] = program
        logger.info(f"Code executor: available languages = {list(self._available.keys())}")

    @property
    def enabled(self) -> bool:
        """Whether the user turned code execution on; only a real True does."""
        return _user_setting(CODE_EXECUTION_SETTING, CODE_EXECUTION_DEFAULT) is True

    @property
    def persistent_mode(self) -> bool:
        """Whether each conversation keeps one sandbox across runs."""
        return self._persistent_mode

    @persistent_mode.setter
    def persistent_mode(self, value: bool):
        self._persistent_mode = bool(value)
        if not value:
            self.cleanup_all_persistent_dirs()

    def _manager(self):
        """The sandbox manager runs go to, or None when there is none."""
        return self._sandbox_mgr if self._sandbox_mgr is not None else _server_sandbox()

    @staticmethod
    def _destroy(manager, session_id: str):
        try:
            manager.destroy_sandbox(session_id)
        except Exception as e:
            logger.warning(f"Could not destroy sandbox {session_id}: {e}")

    def _conversation_session(self, manager, conv_id: str) -> str:
        """The live sandbox of a conversation, made on its first run."""
        with self._sessions_lock:
            session_id = self._persistent_sessions.get(conv_id)
            if session_id is not None and manager.get_workspace_path(session_id):
                return session_id
            session = manager.create_sandbox(None, label="code execution")
            # The audit keeps the conversation on each row, which its deletion forgets.
            attribute = getattr(manager, "set_conversation", None)
            if callable(attribute):
                attribute(session.session_id, conv_id)
            self._persistent_sessions[conv_id] = session.session_id
            logger.info(f"Created persistent sandbox for {conv_id[:8]}")
            return session.session_id

    def reset_persistent_dir(self, conv_id: str) -> bool:
        """Destroy the sandbox of a conversation.

        Returns:
            True if a sandbox was destroyed, False if none existed.
        """
        with self._sessions_lock:
            session_id = self._persistent_sessions.pop(conv_id, None)
        if session_id is None:
            return False  # nothing to destroy: the sandbox manager is not loaded to learn it
        manager = self._manager()
        if manager is None:
            return False
        self._destroy(manager, session_id)
        logger.info(f"Reset persistent sandbox for {conv_id[:8]}")
        return True

    def cleanup_all_persistent_dirs(self):
        """Destroy the sandbox of every conversation."""
        with self._sessions_lock:
            session_ids = list(self._persistent_sessions.values())
            self._persistent_sessions.clear()
        manager = self._manager()
        if manager is None:
            return
        for session_id in session_ids:
            self._destroy(manager, session_id)
        if session_ids:
            logger.info(f"Cleaned up {len(session_ids)} persistent sandboxes")

    def list_persistent_files(self, conv_id: str) -> list[str]:
        """List the regular files in the sandbox of a conversation.

        Returns:
            List of filenames (not full paths), or empty list.
        """
        with self._sessions_lock:
            session_id = self._persistent_sessions.get(conv_id)
        manager = self._manager()
        if session_id is None or manager is None:
            return []
        workspace = manager.get_workspace_path(session_id)
        if not workspace:
            return []
        return sorted(
            name for name in self._regular_files(workspace)
            if not name.startswith("script.")
        )

    @staticmethod
    def _regular_files(directory: str) -> list[str]:
        """Names of the regular files directly in ``directory``; a link is never followed."""
        try:
            names = os.listdir(directory)
        except OSError:
            return []
        found = []
        for name in names:
            try:
                mode = os.lstat(os.path.join(directory, name)).st_mode
            except OSError:
                continue
            if stat.S_ISREG(mode):
                found.append(name)
        return found

    def get_available_languages(self) -> list[str]:
        """Return list of languages with available runtimes."""
        return list(self._available.keys())

    def is_language_available(self, language: str) -> bool:
        """Check if a specific language runtime is installed."""
        lang = self._normalize_language(language)
        return lang in self._available

    def execute(
        self,
        code: str,
        language: str = "python",
        timeout: int | None = None,
        conv_id: str | None = None,
        keep_outputs: bool = True,
    ) -> ExecutionResult:
        """Execute code inside a sandbox session and return the result.

        Args:
            code: source code to execute
            language: one of python/r/bash (or alias)
            timeout: max seconds (None = DEFAULT_TIMEOUT, capped at MAX_TIMEOUT)
            conv_id: if provided and persistent_mode is on, reuse its sandbox
            keep_outputs: False for a run whose images nobody is told of
                (the checks of an answer's code, whose results name no
                file): none is copied out or named in the result; they go
                with its sandbox, or, in persistent mode, stay in the
                conversation's sandbox like every file it writes

        Returns:
            ExecutionResult with stdout, stderr, timing, etc.; ``ran`` is
            False when the code never ran.
        """
        start_time = time.monotonic()
        language = self._normalize_language(language)

        if not self.enabled:
            return self._refusal(language, "Code execution is disabled. Enable it in Settings.")

        if language not in self.SUPPORTED_LANGUAGES:
            return self._refusal(language, f"Unsupported language: {language}")

        if language not in self._available:
            return self._refusal(
                language,
                f"Runtime not found for {language}. "
                f"Available: {', '.join(self._available.keys()) or 'none'}",
            )

        manager = self._manager()
        if manager is None:
            return self._refusal(language, _NO_SANDBOX)

        if timeout is None:
            timeout = self.DEFAULT_TIMEOUT
        timeout = min(timeout, self.MAX_TIMEOUT)

        # The conversation's own sandbox, or one made for this run only
        use_persistent = self._persistent_mode and bool(conv_id)
        try:
            if use_persistent:
                session_id = self._conversation_session(manager, conv_id)
            else:
                session_id = manager.create_sandbox(None, label="code execution").session_id
        except Exception as e:
            return self._refusal(language, f"The sandbox could not open a session for this run: {e}")

        try:
            result = self._run_in_sandbox(
                manager, session_id, code, language, timeout, copy_out=not use_persistent, conv_id=conv_id,
                keep_outputs=keep_outputs,
            )
        except Exception as e:
            logger.exception(f"Code execution failed: {e}")
            result = self._refusal(language, f"Internal error: {e}")
        finally:
            if not use_persistent:
                self._destroy(manager, session_id)
        result.execution_time = time.monotonic() - start_time
        return result

    @property
    def works_out(self) -> bool:
        """Whether a program the application asked for itself may run here (``work_out``): under bubblewrap alone,
        which gives it no network and none of the user's files. Nobody reads such a program before it runs, so the
        weaker isolation, which a person may choose for their own code, is not enough."""
        return "python" in self._available and getattr(self._manager(), "bwrap_in_use", False) is True

    def work_out(self, code: str, timeout: int) -> tuple[bool, str]:
        """Run a short Python program the application asked a model for (``worked_answers``, which has its own setting),
        in a sandbox made for it and removed after: whether it ended well, and what it printed or why it failed. It
        keeps no file, and needs no ``code_execution``, which is for the code of an answer."""
        manager = self._manager()
        if not self.works_out:
            return False, _NO_SANDBOX
        try:
            session_id = manager.create_sandbox(None, label="worked answer").session_id
        except Exception as e:  # noqa: BLE001 - no room for one more sandbox is no answer worked out
            return False, f"The sandbox could not open a session for this run: {e}"
        try:
            result = self._run_in_sandbox(manager, session_id, code, "python", min(timeout, self.MAX_TIMEOUT),
                                          copy_out=False, keep_outputs=False)
        except Exception as e:  # noqa: BLE001 - as above
            logger.warning("a worked answer could not run: %s", e)
            return False, f"Internal error: {e}"
        finally:
            self._destroy(manager, session_id)
        return result.success, result.stdout if result.success else result.stderr or result.error_message or ""

    @staticmethod
    def _refusal(language: str, reason: str) -> ExecutionResult:
        """The result of a run that never happened."""
        return ExecutionResult(
            success=False, stdout="", stderr="",
            return_code=-1, execution_time=0.0,
            language=language,
            error_message=reason,
            ran=False,
        )

    def _detect_output_files(
        self, workspace: str, files_before: set,
    ) -> list[str]:
        """Find new image files created during execution.

        Only regular files count: a link is never followed out of the
        workspace, whatever it points at.

        Args:
            workspace: the sandbox workspace
            files_before: set of filenames present before execution

        Returns:
            List of absolute paths to new output files (images only).
        """
        new_names = set(self._regular_files(workspace)) - files_before - _SCRIPT_FILES
        output_paths = []
        for name in sorted(new_names):
            ext = os.path.splitext(name)[1].lower()
            if ext in _IMAGE_EXTENSIONS:
                output_paths.append(os.path.join(workspace, name))
        return output_paths

    @staticmethod
    def _copy_out(paths: list[str], conv_id: str | None = None) -> list[str]:
        """Copy images out of a sandbox that is about to go, into the folder
        of the run's conversation (``_outputs_of``); nothing of a conversation
        this process forgot.

        Each file is opened without following a link, and copied only while
        it is a regular file with a single name; anything else stays behind.
        """
        with _OUTPUTS_LOCK:
            if conv_id and conv_id in _FORGOTTEN_OUTPUTS:
                logger.info("Code outputs not copied out: their conversation was deleted")
                return []
            output_dir = _outputs_of(conv_id)
            os.makedirs(output_dir, mode=0o700, exist_ok=True)
            return CodeExecutor._copy_into(paths, output_dir)

    @staticmethod
    def _copy_into(paths: list[str], output_dir: str) -> list[str]:
        """Each regular file of ``paths`` copied into ``output_dir`` under a name of its own (``_create_free``): never
        over another copy, nor through a link; the copies' paths. A copy that fails is dropped (``_drop_partial``)."""
        stable_paths = []
        for fpath in paths:
            fname = os.path.basename(fpath)
            try:
                fd = os.open(fpath, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            except OSError as e:
                logger.debug(f"Could not open output file: {e}")
                continue
            with os.fdopen(fd, "rb") as src:
                try:
                    st = os.fstat(src.fileno())
                    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                        continue
                    # Named by the second: two runs in one second keep a copy each
                    stable_path, out = _create_free(output_dir, str(int(time.time())), fname)
                except OSError as e:
                    logger.debug(f"Could not copy output file: {e}")
                    continue
                try:
                    with os.fdopen(out, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                except OSError as e:
                    logger.debug(f"Could not copy output file: {e}")
                    _drop_partial(stable_path)
                    continue
                stable_paths.append(stable_path)
        return stable_paths

    @staticmethod
    def _detect_table_output(stdout: str) -> str | None:
        """Detect tabular output in stdout and convert to markdown table.

        Handles pandas DataFrame repr and simple aligned columns.
        Returns markdown table string or None if no table detected.
        """
        lines = stdout.strip().split("\n")
        if len(lines) < 2:
            return None

        # Detect pandas-style DataFrame output:
        # Has an index column (numbers), aligned whitespace columns
        # Pattern: lines with consistent column alignment
        # Check if first data line starts with a number or whitespace+number (index)
        # and has at least 2 columns of data

        # Strategy: find runs of lines that look tabular
        # A line is "tabular" if it has 2+ whitespace-separated fields
        tabular_runs = []
        current_run = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                if len(current_run) >= 3:
                    tabular_runs.append(current_run)
                current_run = []
                continue

            # Split by 2+ spaces (common in DataFrame repr and column output)
            fields = re.split(r"\s{2,}", stripped)
            if len(fields) >= 2:
                current_run.append(stripped)
            else:
                if len(current_run) >= 3:
                    tabular_runs.append(current_run)
                current_run = []

        if len(current_run) >= 3:
            tabular_runs.append(current_run)

        if not tabular_runs:
            return None

        # Convert the longest tabular run to markdown
        longest = max(tabular_runs, key=len)

        # Split each line into columns using 2+ whitespace
        rows = []
        for line in longest:
            fields = re.split(r"\s{2,}", line.strip())
            rows.append(fields)

        if not rows:
            return None

        # Normalize column count
        max_cols = max(len(r) for r in rows)
        if max_cols < 2:
            return None

        for row in rows:
            while len(row) < max_cols:
                row.append("")

        # Build markdown table
        # First row is header
        md_parts = []
        header = rows[0]
        md_parts.append("| " + " | ".join(header) + " |")
        md_parts.append("| " + " | ".join(["---"] * len(header)) + " |")
        for row in rows[1:]:
            md_parts.append("| " + " | ".join(row) + " |")

        return "\n".join(md_parts)

    def _run_in_sandbox(
        self,
        manager,
        session_id: str,
        code: str,
        language: str,
        timeout: int,
        copy_out: bool,
        conv_id: str | None = None,
        keep_outputs: bool = True,
    ) -> ExecutionResult:
        """Write the script into the session's workspace and run it there."""
        workspace = manager.get_workspace_path(session_id) or ""
        files_before = set(os.listdir(workspace)) if os.path.isdir(workspace) else set()

        script, command = self._command(language)
        error = _write_script(manager, session_id, script, code)
        if error:
            return self._refusal(language, error)

        outcome = manager.execute_command(session_id, command, timeout=timeout)
        if outcome.blocked:
            return self._refusal(language, outcome.block_reason or "The sandbox refused the command.")

        if outcome.timed_out:
            result = ExecutionResult(
                success=False,
                stdout=outcome.stdout,
                stderr=f"Execution timed out after {timeout}s",
                return_code=-1,
                execution_time=float(timeout),
                language=language,
                truncated=outcome.truncated_stdout,
                error_message=f"Timeout: code exceeded {timeout}s limit",
            )
        else:
            result = ExecutionResult(
                success=(outcome.return_code == 0),
                stdout=outcome.stdout,
                stderr=outcome.stderr,
                return_code=outcome.return_code,
                execution_time=0.0,  # filled by caller
                language=language,
                truncated=outcome.truncated_stdout or outcome.truncated_stderr,
            )
        result.working_dir = workspace

        # Detect new output files (images); a run that keeps none looks for none
        new_files = self._detect_output_files(workspace, files_before) if keep_outputs else []
        if new_files and copy_out:
            # The sandbox goes with this run: copy images to the stable output dir
            result.output_files = self._copy_out(new_files, conv_id)
        elif new_files:
            # Persistent mode: files stay in the conversation's sandbox
            result.output_files = new_files
        return result

    def _command(self, language: str) -> tuple[str, str]:
        """The script name and the command that runs it in the workspace.

        Python and Bash take the script as their first argument: the command
        validator reads a script it was told about only when the command
        names it right after the interpreter.
        """
        if language == "python":
            return "script.py", f"{self._available['python']} script.py"
        elif language == "r":
            return "script.R", "Rscript --vanilla script.R"
        elif language == "bash":
            return "script.sh", "bash script.sh"
        elif language in _MORE_LANGUAGES:
            return _MORE_LANGUAGES[language][1:]
        else:
            raise ValueError(f"No command builder for language: {language}")

    @staticmethod
    def _normalize_language(lang: str) -> str:
        """Normalize a language name/alias to canonical form."""
        if not lang:
            return "python"
        lang_lower = lang.strip().lower()
        return _LANGUAGE_ALIASES.get(lang_lower, lang_lower)

    def detect_language(self, code: str) -> str:
        """Auto-detect code language from content.

        Uses simple heuristic scoring: count indicator matches for each language.

        Returns:
            "python", "r", "bash", or "python" as default
        """
        scores = {"python": 0, "r": 0, "bash": 0}

        for pattern in _PYTHON_INDICATORS:
            if re.search(pattern, code, re.MULTILINE):
                scores["python"] += 1

        for pattern in _R_INDICATORS:
            if re.search(pattern, code, re.MULTILINE):
                scores["r"] += 1

        for pattern in _BASH_INDICATORS:
            if re.search(pattern, code, re.MULTILINE):
                scores["bash"] += 1

        best = max(scores, key=scores.get)
        if scores[best] == 0:
            return "python"  # default fallback
        return best

    def extract_code_blocks(self, response: str, languages=CHECKED_LANGUAGES) -> list[CodeBlock]:
        """Extract the fenced code blocks of an LLM response written in one of ``languages``.

        Matches patterns like:
            ```python
            print("hello")
            ```

        Returns:
            List of CodeBlock with code, language, positions
        """
        blocks = []
        for match in _CODE_BLOCK_RE.finditer(response):
            raw_lang = match.group(1).strip()
            code = match.group(2)
            # Strip trailing whitespace but keep leading (indentation matters)
            code = code.rstrip()

            # Normalize language; if empty, try auto-detect
            if raw_lang:
                language = self._normalize_language(raw_lang)
            else:
                language = self.detect_language(code)

            # Only include if it looks like executable code
            # Skip tiny blocks that are probably inline examples
            if len(code.strip()) < 3:
                continue

            # Skip blocks tagged with non-executable languages
            if language not in languages:
                continue

            blocks.append(CodeBlock(
                code=code,
                language=language,
                start_pos=match.start(),
                end_pos=match.end(),
            ))
        return blocks

    def format_result(self, result: ExecutionResult) -> str:
        """Format an ExecutionResult as a readable markdown string for display.

        Includes:
        - Inline images for output files (matplotlib, ggplot, etc.)
        - Markdown tables for tabular stdout
        - Syntax-highlighted error blocks
        """
        lang_label = result.language.capitalize()
        time_str = f"{result.execution_time:.1f}s"
        parts = []

        if result.error_message:
            parts.append(f"**Code Execution -- {lang_label}**\n")
            parts.append(f"Error: {result.error_message}")
            return "\n".join(parts)

        status = "Success" if result.success else f"Failed (exit code {result.return_code})"
        parts.append(f"**Code Execution -- {lang_label}, {time_str}**\n")
        parts.append(f"Status: {status}")
        if result.truncated:
            parts.append("(output was truncated)")

        if result.stdout.strip():
            # Try to detect and render tabular output
            table_md = self._detect_table_output(result.stdout)
            if table_md:
                parts.append(f"\n{table_md}")
                # If there are non-table lines, show them as raw output
                non_table_lines = []
                in_table = False
                for line in result.stdout.strip().split("\n"):
                    fields = re.split(r"\s{2,}", line.strip())
                    if len(fields) >= 2:
                        in_table = True
                    elif in_table:
                        in_table = False
                    if not in_table and line.strip():
                        non_table_lines.append(line)
                if non_table_lines:
                    parts.append(f"\n```\n{''.join(non_table_lines).rstrip()}\n```")
            else:
                parts.append(f"\n```\n{result.stdout.rstrip()}\n```")

        if result.stderr.strip():
            # Syntax-highlighted error output
            err_lang = "python" if result.language == "python" else "r" if result.language == "r" else ""
            label = "Warnings" if result.success else "Errors"
            parts.append(f"\n{label}:")
            parts.append(f"```{err_lang}\n{result.stderr.rstrip()}\n```")

        if not result.stdout.strip() and not result.stderr.strip():
            parts.append("\n(no output)")

        # Inline images for output files
        if result.output_files:
            parts.append("")
            for fpath in result.output_files:
                fname = os.path.basename(fpath)
                ext = os.path.splitext(fname)[1].lower()
                if ext == ".svg":
                    # SVG rendered inline if possible, otherwise as image
                    parts.append(f"![{fname}]({fpath})")
                elif ext == ".pdf":
                    parts.append(f"[{fname}]({fpath}) (PDF output)")
                else:
                    parts.append(f"![{fname}]({fpath})")

        return "\n".join(parts)


# Module-level singleton
code_executor = CodeExecutor()


def forget_conversation(conversation_id: str) -> int:
    """Destroy a deleted conversation's code sandbox, its scripts and files with it; 1 when it had one. A sandbox that
    could not be destroyed is said (``_destroy``)."""
    return 1 if code_executor.reset_persistent_dir(conversation_id) else 0


def forget_outputs(conversation_id: str) -> int:
    """A deleted conversation's code outputs gone: its folder, and every file at the top of the output directory,
    whose conversation is not known -- a run of no conversation's, or one an older version copied out with none kept
    --, each overwritten, then removed; the count removed. From then on this process copies out nothing of the
    conversation (``unforget_conversation`` lets it again). Raises when one stays: the deletion is then refused."""
    with _OUTPUTS_LOCK:
        _FORGOTTEN_OUTPUTS.add(conversation_id)
        try:
            root = _output_path()
            if not os.path.isdir(root):
                return 0
            top = [entry.path for entry in os.scandir(root) if not entry.is_dir(follow_symlinks=False)]
            removed, stayed = _erase_files([_outputs_of(conversation_id, root), *top])
            if stayed:
                raise OSError(f"code outputs that stayed: {', '.join(stayed)}")
        except BaseException:
            # The deletion is refused, and the conversation stays: its runs copy out again.
            _FORGOTTEN_OUTPUTS.discard(conversation_id)
            raise
    return removed


def unforget_conversation(conversation_id: str) -> None:
    """Copy out the conversation's code outputs again: its deletion was refused, and it stays."""
    with _OUTPUTS_LOCK:
        _FORGOTTEN_OUTPUTS.discard(conversation_id)


def empty_outputs() -> None:
    """The account wipe: every code output, of every conversation and of none, overwritten and removed. Raises when
    one stays; the output directory not there holds none, and is not made."""
    with _OUTPUTS_LOCK:
        root = _output_path()
        if not os.path.isdir(root):
            return
        _removed, stayed = _erase_files([entry.path for entry in os.scandir(root)])
    if stayed:
        raise OSError(f"code outputs that stayed: {', '.join(stayed)}")


# Convenience exports
execute_code = code_executor.execute
extract_code_blocks = code_executor.extract_code_blocks
detect_language = code_executor.detect_language
format_result = code_executor.format_result
