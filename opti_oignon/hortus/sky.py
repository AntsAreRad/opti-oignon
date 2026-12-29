"""The garden's sky: the weather of a day and the moon, pure functions of the sky's seed and the date.

One sky covers a garden and whatever is planted in it. Nothing here runs from day to day: a day's weather is drawn from
noise addressed by the sky, the variable and the day; what one day keeps of the days before is a fixed sum over the last
fifteen, and of its month a noise that turns slowly. So any day can be asked alone, in any order, and always has the
same weather: yesterday's, or a day in ten years.

The numbers come from thirty years of real days at one place in Central Europe (``tables/sky_v1.json``, written by
``scripts/hortus_author_sky.py``): how often it rains and for how long, how much, the clouds, the warmth, the wind, thunder,
hail, dew, white frost, fog, snow, and how these go together. It is a sky like that one, never a copy of any of its days, and
it forecasts nothing about the real one.

Everything is an integer: temperatures in tenths of a degree, rain in tenths of a millimetre, cloud in tenths of an eighth
of the sky, wind in tenths of a metre a second, shares in Q16, one standard deviation in 4096ths. The reference; its Rust twin
is ``rust/hortus/src/sky.rs`` and gives the same numbers.

The moon is a function of the date alone (Meeus, *Astronomical Algorithms*, eq. 48.4, six terms, in integers): the lit part is
within 0.004 of the true one and a phase within an hour, from 2000 to 2060. Nothing in the weather reads it.
"""

import functools
from pathlib import Path
from typing import NamedTuple

from ..allium import lawfiles, rng, wire
from ..allium.ref import civil

checkpoint_before_apply = True

TABLE = Path(__file__).resolve().parent / "tables" / "sky_v1.json"
DOMAIN = "world.sky"
ONE = 1 << 16
DEVIATION = 4096
MEMORY = 15
NODES = 17
STEP = 1638                                                                 # 0.4 of a deviation, the step between two nodes
FIRST_NODE = -13107                                                         # -3.2 deviations
QUARTERS = 96
CHANNELS = ("cloud", "temp", "swing", "wind", "rain", "wet")
#: Days whose snow may still lie: no thaw is waited for longer.
SNOW_MEMORY = 90
#: Snow melts by this much, in tenths of a millimetre of water, for each degree of the day's mean above freezing.
MELT = 25
SNOW_SEEN = 8
#: The days between two nodes of the slow noise.
MONTH = 32
#: The local day numbers a sky answers for: 1970 to 2200.
DAYS = range(0, 84006)
RAIN, SLEET, SNOW = 0, 1, 2
#: The keys after the six variables': the odds, the showers, the slow noise of the wet days and that of the warmth.
ODDS, SHOWERS, SLOW_WET, SLOW_TEMP = range(6, 10)
KEYS = 10


class Day(NamedTuple):
    """The weather of one local day."""

    day: int
    wet: bool
    rain: int
    form: int
    thunder: bool
    hail: bool
    cloud: int
    mean: int
    low: int
    high: int
    wind: int
    sun: int
    daylight: int
    power: int
    dew: bool
    rime: bool
    fog: bool
    falling: bool


class Moon(NamedTuple):
    """The moon at one minute: how far round it is (Q16 of a turn, 0 new, a half full) and its lit part (Q16)."""

    turn: int
    lit: int


@functools.cache
def table():
    """The numbers of the sky, read once and never changed."""
    return wire.parse(TABLE.read_bytes(), lenient=True)


@functools.cache
def _waves():
    return tuple(lawfiles.sine())


def _lerp(a, b, share):
    return a + (((b - a) * share) >> 16)


class Sky:
    """One sky: 32 bytes of seed, 16 of identity, and the half of the world it is over."""

    def __init__(self, seed, identity, south=False):
        if len(seed) != rng.SEED_BYTES or len(identity) != 16:
            raise ValueError("a sky has a seed of 32 bytes and an identity of 16")
        self.table = table()
        self.south = bool(south)
        halves = (int.from_bytes(identity[:8], "big"), int.from_bytes(identity[8:], "big"))
        self._keys = [int.from_bytes(rng.key(seed, DOMAIN, (*halves, at))[:8], "big") for at in range(KEYS)]
        self._white = {}

    # -- noise -------------------------------------------------------------------------------------------------------

    def _deviate(self, channel, day):
        """White noise of one variable on one day, as a normal deviate (4096ths). ``day`` may be before the first."""
        held = self._white.get((channel, day))
        if held is None:
            word = rng.noise(self._keys[channel], day + MEMORY) >> 48
            normal = self.table["normal"]
            held = _lerp(normal[word >> 8], normal[(word >> 8) + 1], (word & 255) << 8)
            if len(self._white) > 4096:
                self._white.clear()
            self._white[channel, day] = held
        return held

    def _chance(self, day, what):
        """A Q16 draw of ``day`` for one of its odds."""
        return rng.noise(self._keys[ODDS], day * 8 + what) >> 48

    def _with_month(self, deviate, day, name, channel):
        """A deviate with its share of the slow noise, which goes in straight lines from one node to the next."""
        fast, slow = self.table["slow"][name]
        node, rest = day // MONTH, (day % MONTH) * ONE // MONTH
        drift = _lerp(self._deviate(channel, node), self._deviate(channel, node + 1), rest)
        return (deviate * fast + drift * slow) >> 16

    # -- the calendar ------------------------------------------------------------------------------------------------

    def _date(self, day):
        """``(month, neighbour, share, place)``: the month and the one beside it, how much of that one, the place in 366."""
        _, month, dom = civil.civil_from_days(day + (183 if self.south else 0))
        away = dom - 16
        month -= 1
        place = civil.days_from_civil(2000, month + 1, dom) - 10957
        beside = (month + (1 if away >= 0 else 11)) % 12
        return month, beside, abs(away) * ONE // 31, place

    # -- one variable ------------------------------------------------------------------------------------------------

    def wet(self, day):
        """Whether any rain or snow falls on ``day``."""
        month, beside, share, _ = self._date(day)
        level = self.table["wet"]
        weights = self.table["memory"]["wet"]
        hidden = sum(weight * self._deviate(5, day - at) for at, weight in enumerate(weights)) >> 16
        return self._with_month(hidden, day, "wet", SLOW_WET) > _lerp(level[month], level[beside], share)

    def _hidden(self, day, wet, variable, season):
        """The deviate of one variable on ``day``: its memory of the days before, and its share of the others' noise."""
        weights = self.table["memory"][CHANNELS[variable]]
        links = self.table["links"][season][wet][variable]
        total = 0
        for at, weight in enumerate(weights):
            if weight:
                total += weight * (sum(link * self._deviate(other, day - at) for other, link in enumerate(links) if link) >> 16)
        return total >> 16

    def _read(self, name, date, kind, deviate):
        """The value a deviate stands for, between the quantiles of the two nearest months."""
        month, beside, share, _ = date
        at = min(max(deviate - FIRST_NODE, 0), (NODES - 1) * STEP - 1)
        node, rest = at // STEP, (at % STEP) * ONE // STEP
        out = []
        for one in (month, beside):
            row = self.table["quantiles"][name][one][kind]
            out.append(_lerp(row[node] * 256, row[node + 1] * 256, rest))
        return _lerp(out[0], out[1], share) + 128 >> 8

    # -- a day -------------------------------------------------------------------------------------------------------

    def day(self, day):
        """The weather of local day ``day`` (days since 1970-01-01)."""
        if day not in DAYS:
            raise ValueError("a sky answers for the days of 1970 to 2199")
        table = self.table
        date = self._date(day)
        season = (date[0] + 1) // 3 % 4
        wet = self.wet(day)
        hidden = [self._hidden(day, int(wet), at, season) for at in range(5)]
        hidden[1] = self._with_month(hidden[1], day, "temp", SLOW_TEMP)
        cloud = min(max(self._read("cloud", date, int(wet), hidden[0]), 0), 80)
        mean = table["climate"][date[3]] + self._read("temp", date, int(wet), hidden[1])
        swing = max(self._read("swing", date, int(wet), hidden[2]), 3)
        wind = max(self._read("wind", date, int(wet), hidden[3]), 3)
        rain = max(self._read("rain", date, 0, hidden[4]), 1) if wet else 0
        low = mean - ((swing * table["below_mean"]) >> 16)
        high = low + swing
        heat = min(max(high // 40, 0), 8)
        size = (rain >= 1) + (rain >= 20) + (rain >= 80)
        month = date[0]
        thunder = self._chance(day, 0) < table["thunder"][heat][size] * table["thunder_month"][month] >> 12
        # Thunder without a drop in the gauge is a storm that passed beside: it is heard, and brings no hail.
        hail = thunder and wet and self._chance(day, 1) < table["hail"]
        veil = (cloud >= 20) + (cloud >= 45) + (cloud >= 68)
        air = (wind >= 25) + (wind >= 40) + (wind >= 55)
        dawn = self._chance(day, 2)
        daylight = table["daylight"][date[3]]
        eighth, part = cloud // 10, (cloud % 10) * ONE // 10
        lit = table["sun"][eighth] if eighth == 8 else _lerp(table["sun"][eighth], table["sun"][eighth + 1], part)
        lit = min(lit * table["sun_month"][month] >> 12, ONE)
        # By a clear night the ground is colder than the air: it is white with the air still two degrees above.
        rime = low < 20 and dawn < table["rime"][veil][air]
        return Day(
            day=day, wet=wet, rain=rain, form=self._form(day, mean) if wet else RAIN, thunder=thunder, hail=hail, cloud=cloud,
            mean=mean, low=low, high=high, wind=wind, sun=(daylight * lit) >> 16, daylight=daylight,
            power=table["power"][date[3]], dew=low > 0 and not rime and dawn < table["dew"][veil][air], rime=rime,
            fog=self._chance(day, 3) < table["fog"][veil][air] * table["fog_month"][month] >> 12, falling=not wet and self.wet(day + 1),
        )

    def _form(self, day, mean):
        """Rain, sleet or snow, by the day's mean and a draw."""
        table = self.table["snow"]
        share = table[min(max(mean // 10 + 6, 0), len(table) - 1)]
        draw = self._chance(day, 4)
        if draw < share * share >> 16:
            return SNOW
        return SLEET if draw < share else RAIN

    def lying(self, day):
        """The snow on the ground at the end of ``day``, in tenths of a millimetre of water; under ten it is not seen."""
        depth = 0
        for one in range(max(day - SNOW_MEMORY, DAYS.start), day + 1):
            now = self.day(one)
            depth += now.rain if now.form == SNOW else now.rain // 2 if now.form == SLEET else 0
            depth = max(depth - max(now.mean, 0) * MELT // 10, 0)
        return depth

    # -- inside a day ------------------------------------------------------------------------------------------------

    def showers(self, now):
        """The rain of each quarter of an hour of a day: 96 numbers whose sum is the day's rain, to the tenth."""
        fallen = [0] * QUARTERS
        if not now.rain:
            return fallen
        table = self.table["showers"]
        kind = int(now.thunder)
        size = (now.rain >= 10) + (now.rain >= 40) + (now.rain >= 120)
        stream = rng.Stream(rng.key(_seed(self._keys[SHOWERS]), DOMAIN + ".shower", (now.day,)), DOMAIN)
        weights = [0] * QUARTERS
        for _ in range(1 + _pick(table["count"][kind][size], stream.unit())):
            quarters = max(4 * (1 + _pick(table["hours"][kind][size], stream.unit())) - stream.below(4), 1)
            first = 4 * _pick(table["start"][kind], stream.unit()) + stream.below(4)
            for at in range(first, min(first + quarters, QUARTERS)):
                # A shower comes and goes: its middle is its heaviest.
                middle = min(at - first, first + quarters - 1 - at) + 1
                weights[at] += middle * (64 + stream.below(192))
        total, left = sum(weights), now.rain
        for at, weight in enumerate(weights):
            fallen[at] = now.rain * weight // total
            left -= fallen[at]
        order = sorted((at for at in range(QUARTERS) if weights[at]), key=lambda at: (-(now.rain * weights[at] % total), at))
        for at in order[:left]:
            fallen[at] += 1
        return fallen

    def sun_up(self, now):
        """The minutes of the sun's rise and set, on a clock whose noon is the sun's."""
        return 720 - now.daylight // 2, 720 - now.daylight // 2 + now.daylight

    def warmth(self, now, minute, before=None, after=None):
        """The air's temperature at a minute of the day: up along a sine from sunrise to the afternoon, down through the night."""
        rise, set_ = self.sun_up(now)
        top = min(720 + 150, set_ - 30)
        sine = _waves()
        if rise <= minute <= top:
            return now.low + ((now.high - now.low) * sine[(minute - rise) * 256 // (top - rise)] >> 15)
        if minute > top:
            after = after or self.day(now.day + 1)
            start, end, warm, cold = top, 1440 + self.sun_up(after)[0], now.high, after.low
        else:
            before = before or self.day(max(now.day - 1, DAYS.start))
            was = min(720 + 150, self.sun_up(before)[1] - 30)
            start, end, warm, cold = was - 1440, rise, before.high, now.low
        # Cooling is quick at first, then slow: the end of the same sine.
        return warm - ((warm - cold) * sine[(minute - start) * 256 // (end - start)] >> 15)


# The garden everybody has before sowing: of the small seeds, the first whose plot lies as the page's drawing has it.
COMMON_SEED, COMMON_ID = (41).to_bytes(32, "big"), bytes(16)


@functools.lru_cache(maxsize=2)
def common(south=False):
    """The sky of a garden with nobody in it yet: the same for everyone, and nobody's own."""
    return Sky(COMMON_SEED, COMMON_ID, south)


def seed_of(held):
    """32 bytes of this sky's own, for the draws that are about it and not of it."""
    return _seed(held._keys[SHOWERS])


def passes(start, end, quarter):
    """Whether the moon passes a quarter (0 new, 1 first, 2 full, 3 last) between two Unix times less than a week apart."""
    before, after = ((moon(second).turn - quarter * (ONE // 4)) % ONE for second in (start, end))
    return after < before


def _seed(word):
    return word.to_bytes(8, "big") * 4


def _pick(cumulated, draw):
    """The first place whose cumulated share is over a Q16 draw."""
    return next(at for at, share in enumerate(cumulated) if draw < share)


_TURN = 1 << 32
_ARGUMENTS = ((3553491206, 110319921), (4265488421, 8919168), (1610176038, 118231372))
_J2000 = 946728000


def _sine(turn):
    """The sine of a 32-bit turn in Q15, between two entries of the shared table."""
    table = _waves()
    turn %= _TURN
    at, rest = turn >> 22, (turn >> 6) & 0xFFFF
    return table[at] * ONE + (table[(at + 1) & 1023] - table[at]) * rest >> 16


def moon(second):
    """The moon at Unix time ``second``."""
    t = second - _J2000
    d, m, a = ((start + ((rate * t) >> 16)) % _TURN for start, rate in _ARGUMENTS)
    terms = ((-75030693, a), (25053976, m), (-15199412, 2 * d - a), (-7850246, 2 * d), (-2553119, 2 * a), (-1312351, d))
    angle = _TURN // 2 - d + (sum(factor * _sine(turn) for factor, turn in terms) >> 15)
    return Moon(turn=((_TURN // 2 - angle) % _TURN) >> 16, lit=(32768 + _sine(angle + _TURN // 4)) & 0x1FFFF)
