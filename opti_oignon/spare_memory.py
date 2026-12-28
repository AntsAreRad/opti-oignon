"""What stays free for the rest of the machine while a model runs in a process of its own.

A model's weights are read from its file, and the system takes their memory back when it needs it. What an engine writes
(the text it holds, the numbers of a reading) it cannot take back: past what is free, the system stops programs, and not
always the engine. So an engine starts only where there is room, is the first the system would stop, and is ended here
before that when the machine runs short and its own memory is a part of it.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

# Never less than this stays free: a twentieth of the machine's memory, between these two.
LEAST = 512 << 20
MOST = 2 << 30
# An engine that holds less than this is not what fills the machine.
ITS_PART = 256 << 20
# No program fills memory faster, in bytes a second: how long to look away is told by it.
_FILLS = 20e9
# Started after this line, a program is the first the system stops when memory runs out. It is never refused.
FIRST_TO_GO = 'echo 900 2>/dev/null >/proc/self/oom_score_adj; exec "$@"'

RAN_SHORT = "error: this computer was running out of memory, so the model was ended; a shorter context or a smaller model needs less"


def free_and_kept() -> tuple[int, int] | None:
    """The bytes free on this machine and those that must stay so; None where they cannot be read."""
    said = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            name, _, value = line.partition(":")
            if name in ("MemTotal", "MemAvailable"):
                said[name] = int(value.split()[0]) << 10
        return said["MemAvailable"], min(MOST, max(LEAST, said["MemTotal"] // 20))
    except (OSError, ValueError, KeyError, IndexError):
        return None


def room_to_start(name: str, needs: int = 0) -> int | None:
    """The bytes an engine may write to, None where that is not known; raises where there are none to give, or less than
    it ``needs``: what it held when it was last ended for want of memory."""
    known = free_and_kept()
    if known is None:
        return None
    free, kept = known
    if free - kept < max(ITS_PART, needs):
        last = f"; it held {needs / 2**30:.1f} GB when it was last ended for want of memory" if needs > ITS_PART else ""
        raise RuntimeError(f"{name} was not started: this computer has {free / 2**30:.1f} GB of memory free, and {kept / 2**30:.1f} GB stay "
                           f"free for the rest{last}; close a program, or shorten the context, and try again")
    return free - kept


def written_by(group: int) -> int:
    """The bytes the processes of ``group`` wrote to memory, those moved to the disk with them."""
    total = 0
    for place in Path("/proc").iterdir():
        if not place.name.isdigit():
            continue
        try:
            if os.getpgid(int(place.name)) != group:
                continue
            for line in (place / "status").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith(("RssAnon:", "RssShmem:", "VmSwap:")):
                    total += int(line.split()[1]) << 10
        except (OSError, ValueError, IndexError):
            continue
    return total


def _look(process: subprocess.Popen, ran_short: Callable[[int], None]) -> None:
    low = 0
    while process.poll() is None:
        known = free_and_kept()
        if known is None:
            # Not read this time: that says nothing of the next.
            time.sleep(0.5)
            continue
        free, kept = known
        low = low + 1 if free < kept else 0
        # Seen three times in a row, or once where the rest is nearly gone too.
        if (low >= 3 or free < kept // 2) and (held := written_by(process.pid)) >= ITS_PART:
            logger.warning("This computer has %.1f GB of memory free: the model is ended", free / 2**30)
            ran_short(held)
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass
            return
        time.sleep(min(1.0, max(0.05, (free - kept) / _FILLS)))


def watch(process: subprocess.Popen, ran_short: Callable[[int], None]) -> None:
    """End ``process``, which leads its group, when the machine runs short and it is a part of why; ``ran_short`` is
    called just before, with the bytes it held. The watch ends with the process."""
    threading.Thread(target=_look, args=(process, ran_short), daemon=True, name="engine-memory").start()
