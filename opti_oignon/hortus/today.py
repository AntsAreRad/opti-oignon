"""The garden's weather at one moment, in the few closed words the app's page makes its line of, and the beetle's line.

Until something is sown the garden has the common sky (``sky.common``): the same one for everybody, which says nothing of
the weather at the person's own window. No clock is read here: the caller gives the moment, with its distance from UTC.
"""

from datetime import timedelta

from . import almanac, sky

checkpoint_before_apply = True

EPOCH = 719163                                                              # the ordinal of 1970-01-01
QUARTER_NAMES = ("new", "first quarter", "full", "last quarter")
BETWEEN = ("waxing crescent", "waxing gibbous", "waning gibbous", "waning crescent")


def _falling(now, tenths, most):
    if not tenths:
        return None
    if now.form == sky.SNOW:
        return "snow"
    if now.form == sky.SLEET:
        return "sleet"
    if now.hail and tenths == most:
        return "hail"
    if now.thunder:
        return "a storm"
    return "light rain" if tenths < 5 else "rain" if tenths < 25 else "heavy rain"


def moon_name(h):
    """The moon of this night: a quarter by its name on its own night, else what lies between two."""
    for quarter, name in enumerate(QUARTER_NAMES):
        if h.phase(quarter):
            return name
    return BETWEEN[sky.moon(h.night * 86400 + 86400 - h.utc).turn * 4 // sky.ONE]


def weather(when, held=None):
    """The garden's sky at ``when``, an aware local datetime."""
    held = held or sky.common()
    utc = int((when.utcoffset() or timedelta()).total_seconds())
    minute = when.hour * 60 + when.minute
    h = almanac.Hours(held, when.toordinal() - EPOCH, minute, utc)
    now, falls = h.now, almanac.showers(held, h.now)
    # A first snow lies only once it has fallen: what lies at the day's end is not told in its morning.
    lies = held.lying(h.today) >= sky.SNOW_SEEN and (held.lying(h.today - 1) >= sky.SNOW_SEEN or any(falls[: minute // 15 + 1]))
    ground = "snow" if lies else None
    if ground is None and h.rise - 60 <= minute < h.rise + 150:
        ground = "white frost" if now.rime else "dew" if now.dew else None
    falling = _falling(now, falls[minute // 15], max(falls))
    return {
        "day": when.date().isoformat(),
        "part": h.part,
        "tenths": held.warmth(now, minute, h.at(-1), h.at(1)),
        "low": now.low,
        "high": now.high,
        "sky": "fog" if now.fog and h.rise - 120 <= minute < h.rise + 150 and not falling
        else "clear" if now.cloud < 16 else "a few clouds" if now.cloud < 40 else "cloudy" if now.cloud < 68 else "overcast",
        "falling": falling,
        "wind": "still" if now.wind < 20 else "a light wind" if now.wind < 40 else "wind" if now.wind < 70 else "a strong wind",
        "ground": ground,
        "light": [almanac.clock(h.rise), almanac.clock(h.set)],
        "moon": moon_name(h),
        "lit": round(100 * sky.moon(h.night * 86400 + 86400 - utc).lit / sky.ONE),
        "line": almanac.said(h),
    }
