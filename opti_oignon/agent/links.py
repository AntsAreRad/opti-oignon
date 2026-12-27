"""The programs of this machine a run may ask something of, while the person shares them.

Two doors, each opened by the person and closed with its window: the shared
terminal (``oo terminal``) and an open Blender (``bridges/blender_oo.py``).
The decision is made there, by the person at that window, never here: this
module carries a request and brings back the answer. A door is a socket file
in a folder of this user's alone; one held by anyone else is not used.
"""

from __future__ import annotations

import json
import os
import socket
import stat
import struct
import time
from collections.abc import Callable
from typing import Any

TERMINAL = "use_terminal"
BLENDER = "use_blender"
# Each tool and the door it goes through.
DOORS = {TERMINAL: "terminal.sock", BLENDER: "blender.sock"}

# How long a person has to answer, and what is carried each way at most.
ANSWER_S = 600.0
# The longest request each window reads.
_LONGEST = {TERMINAL: 64 * 1024, BLENDER: 256 * 1024}
_ANSWERED = 1024 * 1024
_POLL_S = 0.2


def _door(tool: str) -> str | None:
    """The tool's socket file, or None where its folder is not this user's alone."""
    run = os.environ.get("XDG_RUNTIME_DIR")
    if not run:
        return None
    folder = os.path.join(run, "oo")
    try:
        held = os.lstat(folder)
    except OSError:
        return None
    if not stat.S_ISDIR(held.st_mode) or held.st_uid != os.getuid() or held.st_mode & 0o077:
        return None
    return os.path.join(folder, DOORS[tool])


def _opened(tool: str) -> socket.socket | None:
    """A connection to the tool's window, held by this user's own program; None when there is none."""
    path = _door(tool)
    if path is None:
        return None
    line = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        line.settimeout(2)
        line.connect(path)
        if struct.unpack("3i", line.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1] == os.getuid():
            return line
    except OSError:
        pass
    line.close()
    return None


def shared() -> list[str]:
    """The tools whose window is open now."""
    found = []
    for tool in DOORS:
        line = _opened(tool)
        if line is not None:
            line.close()
            found.append(tool)
    return found


def _ask(tool: str, request: dict[str, Any], stopped: Callable[[], bool]) -> dict[str, Any]:
    """Put ``request`` to the tool's window and wait for the person; closing the line withdraws it."""
    sent = json.dumps(request).encode("utf-8") + b"\n"
    if len(sent) > _LONGEST[tool]:
        return {"ran": False, "why": "the request is too long to be read by a person"}
    line = _opened(tool)
    if line is None:
        return {"ran": False, "why": "the user no longer shares it"}
    with line:
        try:
            line.sendall(sent)
            line.settimeout(_POLL_S)
            held, until = b"", time.monotonic() + ANSWER_S
            while not held.endswith(b"\n"):
                if stopped():
                    return {"ran": False, "why": "the run was stopped"}
                if time.monotonic() > until:
                    return {"ran": False, "why": "the user gave no answer"}
                try:
                    piece = line.recv(65536)
                except TimeoutError:
                    continue
                if not piece or len(held) > _ANSWERED:
                    # It may have begun: said so, since a second try could do it twice.
                    return {"ran": False, "why": "the window closed before its answer; it may have been done"}
                held += piece
            said = json.loads(held)
        except (OSError, ValueError, RecursionError) as why:
            return {"ran": False, "why": f"no answer that can be read came back ({type(why).__name__})"}
    return said if isinstance(said, dict) else {"ran": False, "why": "no answer that can be read came back"}


def _told(said: dict[str, Any]) -> str:
    if said.get("ran") is not True:
        return f"Not done: {said.get('why') or 'no reason was given'}. Do not try the same thing another way."
    if said.get("failed"):
        return f"Error: {said.get('why')}"
    if said.get("withheld"):
        return f"Done ({said.get('ended')}). The user kept its output for themselves."
    ended = f"[{said['ended']}]\n" if said.get("ended") else ""
    return ended + str(said.get("output") or "(no output)")


def make_handler(tool: str, stopped: Callable[[], bool] = lambda: False) -> Callable[[dict[str, Any]], str]:
    """The run's handler for ``tool``; ``stopped`` is the run's stop, which withdraws a request that waits."""

    def handler(arguments: dict[str, Any]) -> str:
        given = {key: value for key, value in dict(arguments or {}).items() if value is not None}
        if tool == TERMINAL:
            command = given.get("command")
            if not isinstance(command, str) or not command.strip():
                return f"Error: {tool} wants a command."
            given = {"command": command}
        return _told(_ask(tool, given, stopped))

    return handler
