"""``oo code`` beside a server of its own: whether one is needed, and becoming the launcher that starts it."""

import fcntl
import os
import socket
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# This command again, by its package and not ``-m``, which would import the files of the folder it is started from
# before the package's own: that folder is the person's project, whose code runs in the sandbox alone.
_AGAIN = "import sys; sys.path[:] = [p for p in sys.path if p]; from opti_oignon.cli.main import cli; cli(prog_name='oo')"
_LAUNCHER = Path(__file__).resolve().parents[2] / "scripts" / "launch.sh"


def start_again(api_url: str) -> list[str] | None:
    """The words that start this command again beside a server of its own (``scripts/launch.sh --with``), or None:
    one answers, the address is not the one the launcher serves, or this process was started so already."""
    where = urlsplit(api_url)
    if (where.scheme, where.port) != ("http", 8001) or where.hostname not in ("localhost", "127.0.0.1"):
        return None
    _hold_server()
    try:
        socket.create_connection(("127.0.0.1", 8001), 2).close()
        return None
    except OSError:
        pass
    if "OO_BESIDE_SERVER" in os.environ or not os.access(_LAUNCHER, os.X_OK):
        return None
    return [str(_LAUNCHER), "--with", sys.executable, "-c", _AGAIN, *sys.argv[1:]]


def replace_with(words: list[str]) -> None:
    """Become ``words``, scripts/launch.sh and what follows it, the environment as it is: the script takes the
    platform's secrets out of it, for the backend alone (UL16). Its python3 is the one that runs here."""
    path = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", os.defpath)])
    os.execve(words[0], words, {**os.environ, "PATH": path})


_held: list[Any] = []


def _hold_server() -> None:
    """Say, for as long as this process lives, that it uses the server: a launcher that would stop it waits. One
    that is stopping it is waited for."""
    if _held:
        return
    try:
        # The launcher looks for it in the same place (scripts/launch.sh, others_done).
        place = Path(os.environ.get("XDG_RUNTIME_DIR") or Path.home() / ".cache") / "oo"
        place.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = open(place / "server.lock", "a", encoding="ascii")  # noqa: SIM115 - held until the process ends
        fcntl.flock(lock, fcntl.LOCK_SH)
        _held.append(lock)
    except (OSError, RuntimeError):
        return
