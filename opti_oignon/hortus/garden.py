"""The garden that lives before anything is sown: one plot under the common sky, the same for everybody.

It opened on a fixed day and has lived every day since, so what it is now follows from the date alone: nothing is stored
and nothing is asked of the person. The engine lives some eight hundred days in a second; the garden is kept in memory, and
a page that comes back only asks for the days that have passed since.
"""

import threading

from . import engine, sky

checkpoint_before_apply = True

FIRST_DAY = 20454                                                           # 2026-01-01
EPOCH = 719163                                                              # the ordinal of 1970-01-01
STRIDE = 400                                                                # the most days the engine lives in one request

WHO = ("blackbird", "blackbird", "crow", "crow", "gardener", "ants", "queen ant", "aphids")
DEEDS = ("came", "took a worm", "sheltered", "fled", "left", "died", "took the place", "mowed",
         "flew", "landed", "took a queen", "killed a queen", "gave up", "closed her chamber", "died out", "fell",
         "scythed")

_held = {"day": None, "state": None}
_lock = threading.Lock()


def _of():
    """The seed and the name of the common garden: those of ``sky.common``."""
    return {"seed": sky.COMMON_SEED.hex(), "id": sky.COMMON_ID.hex()}


def plot():
    """What each square is made of, its height in millimetres, the four beds and the onion's."""
    return engine.ask("plot", **_of())


def _until(day):
    """The garden at the midnight that opens ``day``; never before its first."""
    day = max(day, FIRST_DAY)
    with _lock:
        if _held["state"] is None or _held["day"] > day:
            _held.update(day=FIRST_DAY, state=engine.ask("open", day=FIRST_DAY, **_of())["state"])
        while _held["day"] < day:
            told = engine.ask("live", state=_held["state"], days=min(STRIDE, day - _held["day"]), **_of())
            _held.update(day=told["day"], state=told["state"])
        return _held["state"]


def look(when):
    """The garden at ``when``, a local datetime, square by square, with what happened in it since midnight."""
    state = _until(when.toordinal() - EPOCH)
    told = engine.ask("look", state=state, quarter=when.hour * 4 + when.minute // 15, **_of())
    told["events"] = [{"minute": minute, "who": WHO[who], "bird": who if who < 4 else None, "deed": DEEDS[deed], "square": cell}
                      for minute, who, deed, cell in told["events"]]
    return told


def reset():
    """Forget the garden held in memory."""
    with _lock:
        _held.update(day=None, state=None)
