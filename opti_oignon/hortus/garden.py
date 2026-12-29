"""The garden that lives before anything is sown: one plot under the common sky, the same for everybody.

It opened on a fixed day and has lived every day since, so what it is now follows from the date alone: nothing is stored
and nothing is asked of the person. The engine lives some eight hundred days in a second; the garden is kept in memory, and
a page that comes back only asks for the days that have passed since.
"""

import threading

from . import drawing, engine, sky

checkpoint_before_apply = True

FIRST_DAY = 20454                                                           # 2026-01-01
EPOCH = 719163                                                              # the ordinal of 1970-01-01
STRIDE = 400                                                                # the most days the engine lives in one request

WHO = ("blackbird", "blackbird", "crow", "crow", "gardener", "ants", "queen ant", "aphids", "apple tree", "elder",
       # what opens, in the engine's order: a plant and what of it
       "hazel flower", "snowdrop flower", "elder leaf", "hazel leaf", "apple leaf", "maple flower", "blackthorn flower",
       "dandelion flower", "birch leaf", "beech leaf", "oak leaf", "ash leaf", "apple flower", "spruce shoot", "pine shoot",
       "hawthorn flower", "elder flower", "elder ripe", "ginkgo",
       # the wild side: the flowers that sow themselves, and who comes
       "snowdrops", "primroses", "daisies", "dandelions", "white deadnettle", "viper's bugloss", "oxeye daisies", "clover",
       "selfheal", "knapweed", "foxgloves", "honeybees", "bumblebees", "mining bees", "hoverflies", "mushrooms",
       "hedgehog", "hedgehog and young", "song thrush", "glow-worms", "seedling", "onion")
DEEDS = ("came", "took a worm", "sheltered", "fled", "left", "died", "took the place", "mowed",
         "flew", "landed", "took a queen", "killed a queen", "gave up", "closed her chamber", "died out", "fell",
         "scythed", "opened", "lost blossom to the frost", "set its apples", "set hardly an apple", "pecked an apple",
         "ate berries", "came up", "nested", "sprang up", "went to sleep", "woke", "broke a snail", "put up a stem", "laid down its leaves")
FLOWERS = WHO[WHO.index("snowdrops"):WHO.index("honeybees")]
SOWN = ("birch", "maple", "ash", "oak", "beech", "hazel", "elder", "hawthorn", "holly")  # the seedlings, in the engine's order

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
    told["flowers"] = [{"name": FLOWERS[kind], "square": cell, "open": open_, "size": size} for cell, kind, open_, size, *_ in told["flowers"]]
    told["visitors"] = [{"name": FLOWERS[kind], "square": cell, "by": by} for cell, kind, *by in told["visitors"]]
    told["saplings"] = [{"name": SOWN[kind], "square": cell, "tall": tall} for cell, kind, tall in told["saplings"]]
    return told


def _drawn(what, when, night):
    day, quarter = when.toordinal() - EPOCH, when.hour * 4 + when.minute // 15
    state = _until(day)
    return drawing.of(lambda: engine.ask(what, state=state, quarter=quarter, night=night, **_of()), (day, quarter, what, night))


def picture(when, night):
    """The plot as it looks at ``when``, by day or by night; the trees and the small plants follow the year."""
    return _drawn("picture", when, night)


def section(when, night):
    """The garden cut open at ``when``: what lives in a metre of earth, how wet and how warm it is."""
    return _drawn("section", when, night)


def window(when, night):
    """The plot through the window of the room, from the house's side."""
    return _drawn("window", when, night)


def tree(when, night):
    """The apple tree alone, that of the low branch."""
    return _drawn("tree", when, night)


def reset():
    """Forget the garden held in memory, and its pictures."""
    drawing.reset()
    with _lock:
        _held.update(day=None, state=None)
