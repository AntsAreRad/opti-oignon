"""The line of the day: what the beetle says of the garden's sky, or nothing.

He says a line only while the fact it carries is true and already happened: each line stands beside its condition, and the
condition reads the sky alone (``sky.Sky``), never the machine, the person or an earlier visit. "They" are the laws of the
sky, "the lamp" is the moon, "the light" is the day's. The lines with an "I" are a closed list, kept letter for letter; one a
day at most, and none two days running. Where no line is true, he says nothing.

Nothing is stored and no clock is read: the caller gives the day, the minute and the clock's distance from UTC.
"""

import functools
from typing import NamedTuple

from ..allium import rng
from . import sky

checkpoint_before_apply = True

DOMAIN = "world.sky.line"
LOW_CLOUD, HIGH_CLOUD = 32, 64                                              # tenths of an eighth of the sky
STRONG_WIND, STILL = 60, 25                                                 # tenths of a metre a second
WARM_NIGHT, COLD_NIGHT = 155, 20                                            # tenths of a degree
DRY_DAYS = 14
NOON = 720


class Line(NamedTuple):
    """One line: its words, the parts of the day it may be said in, its condition, whether it is a closed one, and on one day
    in how many it may be said: what is true half the year is not said half the year."""

    text: str
    when: tuple
    true: object
    closed: bool = False
    every: int = 1


def clock(minute):
    return f"{minute // 60 % 24:02d}:{minute % 60:02d}"


class Hours:
    """What the sky did and does around one minute of one local day. ``utc`` is the clock's lead over UTC, in seconds."""

    def __init__(self, held, day, minute, utc=0):
        self.sky, self.today, self.minute, self.utc = held, day, minute, utc
        self.now = self.at(0)
        self.rise, self.set = held.sun_up(self.now)
        #: The day whose night this is, or was last.
        self.night = day if minute >= self.set else day - 1

    def at(self, away):
        """The weather ``away`` days from this one."""
        return _day(self.sky, self.today + away)

    @property
    def part(self):
        """``night``, ``morning`` (from the light to noon) or ``afternoon`` (to its end)."""
        if not self.rise <= self.minute < self.set:
            return "night"
        return "morning" if self.minute < NOON else "afternoon"

    def falls(self, away=0):
        """The quarters of an hour of a day it rains in, as rain: none on a day of snow or sleet."""
        now = self.at(away)
        return tuple(at for at, fell in enumerate(showers(self.sky, now)) if fell) if now.form == sky.RAIN else ()

    def fell(self, start, end):
        """Whether rain fell between two minutes, counted from this day's midnight; ``start`` may be the evening before."""
        ends = [(away, at) for away in (-1, 0) for at in self.falls(away)]
        return any(start <= 1440 * away + 15 * at < end for away, at in ends)

    def dry(self, start, end):
        """No rain and no snow between two minutes, either day."""
        whole = [(away, at) for away in (-1, 0) for at, fell in enumerate(showers(self.sky, self.at(away))) if fell]
        return not any(start <= 1440 * away + 15 * at < end for away, at in whole)

    @property
    def evening(self):
        """The minute the light went out the day before, counted from this day's midnight."""
        return self.sky.sun_up(self.at(-1))[1] - 1440

    def clear(self):
        away = self.night - self.today
        return max(self.at(away).cloud, self.at(away + 1).cloud) <= LOW_CLOUD

    def covered(self):
        away = self.night - self.today
        return min(self.at(away).cloud, self.at(away + 1).cloud) >= HIGH_CLOUD

    def phase(self, quarter):
        """Whether the moon passes this quarter (0 new, 1 first, 2 full, 3 last) between the two noons around the night."""
        noon = self.night * 86400 + 43200 - self.utc
        return sky.passes(noon, noon + 86400, quarter)

    def crescent(self):
        """A growing moon, thin."""
        moon = sky.moon(self.night * 86400 + 75600 - self.utc)
        return moon.turn < sky.ONE // 2 and sky.ONE // 50 < moon.lit < sky.ONE // 4

    def longest(self, away=0):
        """Whether a day is the year's longest: the first that no neighbour is longer than, nor any the week before as long."""
        long = self.at(away).daylight
        return (all(self.at(away - one).daylight < long for one in range(1, 8))
                and all(self.at(away + one).daylight <= long for one in range(1, 8)))

    def shortest(self, away=0):
        short = self.at(away).daylight
        return (all(self.at(away - one).daylight > short for one in range(1, 8))
                and all(self.at(away + one).daylight >= short for one in range(1, 8)))

    def first_frost(self):
        """The first morning under zero since the summer."""
        if self.now.low >= 0 or not self.now.rime:
            return False
        for away in range(1, 220):
            before = self.at(-away)
            if before.low < 0:
                return False
            if before.daylight >= 15 * 60:
                return True
        return False

    def drought_ends(self):
        """The quarter of an hour the rain came after two dry weeks, or None."""
        falls = self.falls()
        if not falls or any(self.at(-away).wet for away in range(1, DRY_DAYS + 1)):
            return None
        return falls[0]

    def white(self):
        """The quarter of an hour the air passed under zero this morning, or None when it had before midnight."""
        before, after = self.at(-1), self.at(1)
        if self.now.low >= 0 or not self.now.rime or self.sky.warmth(self.now, 0, before, after) < 0:
            return None
        return next((at for at in range(1, 48) if self.sky.warmth(self.now, 15 * at, before, after) < 0), None)


@functools.lru_cache(maxsize=1024)
def _day(held, day):
    return held.day(day)


@functools.lru_cache(maxsize=64)
def showers(held, now):
    """The rain of each quarter of an hour of a day of this sky."""
    return tuple(held.showers(now))


NIGHT, MORNING, AFTERNOON, ANY = ("night",), ("morning",), ("afternoon",), ("night", "morning", "afternoon")

LINES = (
    # The closed list: exact words, no hour and no number in them.
    Line("This morning I wanted to go out. They could have put the rain in the night.", MORNING,
         lambda h: h.fell(h.rise, h.minute) and h.dry(h.evening, h.rise), True),
    Line("For once they put the rain in the night. I went out this morning and everything was already washed.", MORNING,
         lambda h: h.fell(0, h.rise) and h.dry(h.rise, 1440) and _last_rain_was_by_day(h), True),
    Line("Wind all day. I went out once, and it took me all the way to the fence.", AFTERNOON,
         lambda h: h.now.wind >= STRONG_WIND, True),
    Line("A clear night, and frost on the grass by morning. I had stayed out under the stars, and came in white.", MORNING,
         lambda h: h.now.rime and h.now.low < 0 and h.clear(), True),
    Line("Dew at dawn on every leaf in the garden. Except the one I sat on all night.", MORNING, lambda h: h.now.dew, True, 6),
    Line("I wanted to count the stars tonight. They put the clouds over all of them first.", NIGHT,
         lambda h: h.covered(), True, 6),
    Line("Full moon and a clear sky. My shadow was out on the path before me.", NIGHT,
         lambda h: h.phase(2) and h.clear(), True),
    Line("Half a lamp tonight. I went only as far as it lit.", NIGHT,
         lambda h: (h.phase(1) or h.phase(3)) and not h.covered(), True),
    Line("The shortest night of the year. I was only halfway across the garden when they put the light back on.", MORNING,
         lambda h: h.longest(-1), True),
    Line("The shortest day. They put the light out while I was still on the path.", NIGHT,
         lambda h: h.minute >= h.set and h.shortest(), True),
    # His plain register: no "I", and an hour where the sky has one.
    Line("It rained on the garden last night. The stones are still dark from it.", MORNING,
         lambda h: h.minute < 600 and h.fell(h.evening, h.rise), False, 3),
    Line("Rain in the night. By morning they had put it all away, except on the leaves.", MORNING,
         lambda h: h.minute < 660 and h.fell(0, h.rise - 60) and h.dry(h.rise - 60, h.minute)),
    Line("Rain at breakfast. They could have put it in the night.", MORNING,
         lambda h: h.fell(420, min(h.minute, 540)) and h.dry(h.evening, h.rise)),
    Line("No stars tonight. They left the clouds on.", NIGHT, lambda h: h.covered(), False, 6),
    Line("A clear night, and cold. The stars sit very low over the garden.", NIGHT,
         lambda h: h.clear() and h.at(h.night - h.today + 1).low < COLD_NIGHT and not h.phase(2)),
    Line("Grey all day and no rain. The clouds passed over without stopping.", AFTERNOON,
         lambda h: h.minute >= 960 - (h.rise > 420) * 60 and h.now.cloud >= HIGH_CLOUD and not h.now.wet),
    Line("A warm night. The garden stayed out late.", MORNING, lambda h: h.now.low >= WARM_NIGHT, False, 3),
    Line("The first frost. The garden was put away under white.", MORNING, lambda h: h.first_frost()),
    Line("A still, clear night. The dew was on the grass before the light came.", MORNING,
         lambda h: h.clear() and h.now.dew and h.now.wind < STILL),
    Line("Full moon. They left the lamp on all night.", NIGHT, lambda h: h.phase(2) and not h.covered()),
    Line("Full moon on a clear night. The lamp was so bright they left the small stars out.", NIGHT,
         lambda h: h.phase(2) and h.clear()),
    Line("Cloud over the whole sky tonight. Behind it, they kept the lamp on full all the same.", NIGHT,
         lambda h: h.phase(2) and h.covered()),
    Line("New moon. They left the lamp off.", NIGHT, lambda h: h.phase(0)),
    Line("New moon and a clear sky. The Milky Way lay across the garden from fence to fence.", NIGHT,
         # Near the longest days the night is never black this far from the equator.
         lambda h: h.phase(0) and h.clear() and h.now.daylight < 15 * 60),
    Line("A thin crescent tonight. They lit only the edge of the lamp.", NIGHT,
         lambda h: h.set <= h.minute < h.set + 120 and h.crescent() and not h.covered()),
    Line("The longest day. They kept the light on until {set}.", NIGHT, lambda h: h.minute >= h.set and h.longest()),
    Line("The shortest day. The light went out at {set}, and the year turns.", NIGHT,
         lambda h: h.minute >= h.set and h.shortest()),
    Line("Two dry weeks, then rain at {rain}. The whole garden smelled of it.", ANY,
         lambda h: (at := h.drought_ends()) is not None and h.minute >= 15 * (at + 1)),
    Line("A cold night. By {white} the grass had gone white.", MORNING, lambda h: h.white() is not None),
)


def _last_rain_was_by_day(h):
    """Whether the last wet day before this one had a shower after its light came: what "for once" says."""
    for away in range(1, 60):
        now = h.at(-away)
        if now.wet:
            return any(15 * at >= h.sky.sun_up(now)[0] for at in h.falls(-away))
    return False


def true_lines(h):
    """Every line that is true at this minute."""
    return [line for line in LINES if h.part in line.when and line.true(h)]


def _chosen(h):
    """The line drawn for this day and this part of it, whatever was said the day before; a night's is one night's, on
    both sides of midnight."""
    day = h.night if h.part == "night" else h.today
    key = int.from_bytes(rng.key(sky.seed_of(h.sky), DOMAIN, (day,))[:8], "big")
    held = [line for line in true_lines(h) if (rng.noise(key, 8 + LINES.index(line)) >> 32) % line.every == 0]
    if not held:
        return None
    return held[(rng.noise(key, ("night", "morning", "afternoon").index(h.part)) >> 32) % len(held)]


@functools.lru_cache(maxsize=16)
def _of_the_day(held, day, utc):
    """Every line drawn at some moment of a day, from its first light to the next one's."""
    rise, down = held.sun_up(_day(held, day))
    after = held.sun_up(_day(held, day + 1))[0] + 1440
    moments = {rise, NOON, down, after - 1, *range(rise, after, 15)}
    # The sun's going is a moment some lines wait for, and so are the two hours after it.
    moments |= {down + 119, down + 120}
    return frozenset(LINES.index(line) for minute in moments
                     if (line := _chosen(Hours(held, day + minute // 1440, minute % 1440, utc))) is not None)


def said(h):
    """What the beetle says now, or None: what he could have said the day before, at any hour, he does not say again."""
    line, day = _chosen(h), h.night if h.part == "night" else h.today
    if line is None or (day > 1 and LINES.index(line) in _of_the_day(h.sky, day - 1, h.utc)):
        return None
    return line.text.format(set=clock(h.set), rain=clock(15 * (h.drought_ends() or 0)), white=clock(15 * (h.white() or 0)))
