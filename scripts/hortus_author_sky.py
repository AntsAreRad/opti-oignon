#!/usr/bin/env python3
"""Author the garden's sky: thirty years of real days at one place, turned into the integer table both engines read.

The days are the daily climate observations of the Deutscher Wetterdienst for Potsdam (station 3987), 1991 to 2020: open
data of its Climate Data Center, used with attribution (CC BY 4.0). They are not kept in the repository; the table names
the files it was made from by digest. What is kept of them is what a sky needs and no day of theirs:

* how often a day of each month is wet, and how long wet and dry weather last;
* the amounts of rain, the clouds, the mean temperature, its swing in the day and the wind, each as a table of quantiles by
  month, for dry days and for wet ones, with the memory each has from one day to the next and the links between them;
* the odds of thunder by the day's heat and rain, of hail in thunder, of dew, white frost and fog by clouds and wind, and of
  snow by temperature;
* how a day's rain falls in the day, from the hourly gauge of the same place.

Everything written is an integer. The arithmetic that makes the table is done here once, in floats, and never at run time.

Usage: ``python3 scripts/hortus_author_sky.py DIR`` where DIR holds, unpacked, ``kl/tag.txt`` (daily climate),
``ph/tag.txt`` (daily phenomena) and ``rr/tag.txt`` (hourly rain).
"""

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "opti_oignon" / "hortus" / "tables" / "sky_v1.json"
FIRST, LAST = 1991, 2020
LATITUDE = 52.4
MEMORY = 15                                                                 # days a variable remembers, itself included
NODES = [round(-3.2 + 0.4 * i, 1) for i in range(17)]                       # where a quantile table is read
Z = 4096                                                                    # one standard deviation
Q16 = 65536
#: The share of a variable that turns over a month rather than over days: what makes a dry summer or a mild winter.
SLOW = {"wet": 0.06, "temp": 0.07}
VARIABLES = ("cloud", "temp", "swing", "wind", "rain")
PHENOMENA = ("NEBEL", "GEWITTER", "TAU", "REIF", "HAGEL")
CLIMATE = ("RSK", "RSKF", "SDK", "SHK_TAG", "NM", "TMK", "TXK", "TNK", "TGK", "FM")


def _rows(path):
    with open(path, encoding="latin-1") as handle:
        reader = csv.reader(handle, delimiter=";")
        head = [name.strip() for name in next(reader)]
        for row in reader:
            yield dict(zip(head, (cell.strip() for cell in row), strict=False))


def observed(folder):
    """The days of the thirty years as columns, a missing value a NaN."""
    import numpy as np

    def number(text):
        value = float(text)
        return math.nan if value <= -999 else value

    days = {}
    for row in _rows(folder / "kl" / "tag.txt"):
        if FIRST <= int(row["MESS_DATUM"][:4]) <= LAST:
            days[row["MESS_DATUM"]] = {name: number(row[name]) for name in CLIMATE}
    for row in _rows(folder / "ph" / "tag.txt"):
        if row["MESS_DATUM"] in days:
            days[row["MESS_DATUM"]].update({name: number(row[name]) for name in PHENOMENA})
    keys = sorted(days)
    out = {name: np.array([days[key].get(name, math.nan) for key in keys]) for name in CLIMATE + PHENOMENA}
    dates = [dt.date(int(key[:4]), int(key[4:6]), int(key[6:])) for key in keys]
    out["day"] = np.array([date.toordinal() for date in dates])
    out["month"] = np.array([date.month - 1 for date in dates])
    out["yday"] = np.array([_yday(date.month, date.day) for date in dates])
    return out


def _yday(month, day):
    """The place of a date in a year of 366 days, from 0: a date keeps its place in every year."""
    return (dt.date(2000, month, day) - dt.date(2000, 1, 1)).days


def _scores(np, norm, values, classes):
    """Each value as the normal deviate of its rank among the days of its class."""
    out = np.full(len(values), np.nan)
    jitter = np.random.default_rng(1).random(len(values)) * 1e-6
    for one in np.unique(classes):
        at = np.where((classes == one) & ~np.isnan(values))[0]
        if len(at):
            rank = np.argsort(np.argsort(values[at] + jitter[at]))
            out[at] = norm.ppf((rank + 0.5) / len(at))
    return out


def _weights(np, target):
    """The fifteen weights of a moving average of white noise whose memory is the closest to ``target`` (lags 1..14)."""
    from scipy.optimize import least_squares

    lags = MEMORY - 1
    care = np.array([3.0, 2.0, 1.5] + [1.0] * (lags - 3))

    def memory(a):
        a = a / np.sqrt((a * a).sum())
        return np.array([(a[k:] * a[:-k]).sum() for k in range(1, MEMORY)])

    start = np.array([0.7**k for k in range(MEMORY)])
    # Never below nothing: a memory that changes sign would undo the links between variables.
    a = least_squares(lambda a: (memory(a) - target) * care, start, bounds=(0, 2)).x
    a = a / np.sqrt((a * a).sum())
    return [int(round(value * Q16)) for value in a], memory(a)


def _memory(np, z):
    out = []
    for lag in range(1, MEMORY):
        a, b = z[:-lag], z[lag:]
        good = ~np.isnan(a * b)
        out.append(float(np.corrcoef(a[good], b[good])[0, 1]))
    return np.array(out)


def _wet_memory(np, wet, chance):
    """The memory of the hidden variable whose crossing of a threshold makes a wet day."""
    from scipy.optimize import brentq
    from scipy.stats import multivariate_normal, norm

    middle = norm.ppf(chance.mean())
    out = []
    for lag in range(1, MEMORY):
        both = (wet[:-lag] & wet[lag:]).mean() - ((chance[:-lag] * chance[lag:]).mean() - chance.mean() ** 2)
        out.append(brentq(lambda r, both=both: multivariate_normal.cdf([middle, middle], cov=[[1, r], [r, 1]]) - both,
                          -0.5, 0.98))
    return np.array(out)


def _daylight():
    """``(minutes of day, evaporating power of the sun above the air in 0.01 mm)`` by day of the year (FAO-56, eq. 21-34)."""
    minutes, power = [], []
    phi = math.radians(LATITUDE)
    for j in range(1, 367):
        turn = 2 * math.pi * j / 366
        distance = 1 + 0.033 * math.cos(turn)
        tilt = 0.409 * math.sin(turn - 1.39)
        set_ = math.acos(-math.tan(phi) * math.tan(tilt))
        light = (24 * 60 / math.pi) * 0.0820 * distance * (
            set_ * math.sin(phi) * math.sin(tilt) + math.cos(phi) * math.cos(tilt) * math.sin(set_))
        # The sun is seen from its upper edge, bent by the air: 0.83 degrees under the horizon.
        seen = math.acos((math.sin(math.radians(-0.83)) - math.sin(phi) * math.sin(tilt)) / (math.cos(phi) * math.cos(tilt)))
        minutes.append(round(24 * 60 * seen / math.pi))
        power.append(round(40.8 * light))
    return minutes, power


def _showers(np, folder, days):
    """How many showers, how long, and when they start, from the hourly gauge."""
    thunder = {dt.date.fromordinal(int(day)).strftime("%Y%m%d"): value
               for day, value in zip(days["day"], days["GEWITTER"], strict=True)}
    hours = collections.defaultdict(lambda: [0.0] * 24)
    for row in _rows(folder / "rr" / "tag.txt"):
        stamp, value = row["MESS_DATUM"], float(row["R1"])
        if value >= 0 and stamp[:8] in thunder:
            hours[stamp[:8]][int(stamp[8:])] = value
    counts = np.zeros((2, 4, 3))
    lengths = np.zeros((2, 4, 8))
    starts = np.zeros((2, 24))
    for key, fallen in hours.items():
        total = sum(fallen)
        if total < 0.1 or math.isnan(thunder[key]):
            continue
        kind, size = int(thunder[key] > 0), int(np.digitize(total, (1, 4, 12)))
        spells, hour = 0, 0
        while hour < 24:
            if fallen[hour] < 0.1:
                hour += 1
                continue
            first = hour
            while hour < 24 and fallen[hour] >= 0.1:
                hour += 1
            spells += 1
            lengths[kind, size, min(hour - first, 8) - 1] += 1
            if first:                                                       # an hour 0 may be the end of yesterday's
                starts[kind, first] += sum(fallen[first:hour]) if kind else 1
        if spells:
            counts[kind, size, min(spells, 3) - 1] += 1
    starts[:, 0] = (starts[:, 1] + starts[:, 23]) / 2
    # A few hundred storms leave holes from hour to hour: each hour is read with its neighbours.
    smooth = sum(np.roll(starts, shift, axis=1) * weight for shift, weight in ((-2, 1), (-1, 2), (0, 3), (1, 2), (2, 1)))

    def cumulated(table):
        share = np.cumsum(table, axis=-1) / table.sum(axis=-1, keepdims=True)
        out = np.rint(share * Q16).astype(int)
        out[..., -1] = Q16
        return out.tolist()

    return {"count": cumulated(counts), "hours": cumulated(lengths), "start": cumulated(smooth)}


def table(folder):
    import numpy as np
    from scipy.stats import norm

    days = observed(folder)
    month, n = days["month"], len(days["day"])
    wet = days["RSK"] >= 0.1
    chance = np.array([wet[month == m].mean() for m in range(12)])
    turn = 2 * np.pi * days["yday"] / 366
    waves = np.stack([np.ones(n)] + [f(k * turn) for k in (1, 2, 3) for f in (np.cos, np.sin)], axis=1)
    fit = np.linalg.lstsq(waves, days["TMK"], rcond=None)[0]
    place = 2 * np.pi * np.arange(366) / 366
    climate = np.stack([np.ones(366)] + [f(k * place) for k in (1, 2, 3) for f in (np.cos, np.sin)], axis=1) @ fit
    values = {
        "cloud": days["NM"], "temp": days["TMK"] - climate[days["yday"]], "swing": days["TXK"] - days["TNK"],
        "wind": days["FM"], "rain": np.where(wet, days["RSK"], np.nan),
    }
    classes = month * 2 + wet
    z = {name: _scores(np, norm, value, classes) for name, value in values.items()}
    quantiles = {}
    share = norm.cdf(NODES)
    for name, value in values.items():
        kinds = (True,) if name == "rain" else (False, True)
        quantiles[name] = [[np.rint(np.nanquantile(value[(month == m) & (wet == kind)], share) * 10).astype(int).tolist()
                            for kind in kinds] for m in range(12)]
    seen = {name: _memory(np, z[name]) for name in VARIABLES if name != "rain"} | {
        "wet": _wet_memory(np, wet, chance[month])}
    memory = {name: _weights(np, (value - SLOW.get(name, 0)) / (1 - SLOW.get(name, 0)))[0] for name, value in seen.items()}
    memory["rain"] = [Q16] + [0] * (MEMORY - 1)
    season = (month + 1) // 3 % 4
    # The links: noise shared between two variables of one day, so that their scores go together as they did.
    exact = {name: np.array(memory[name]) / Q16 for name in VARIABLES}
    links = []
    for s in range(4):
        pair = []
        for kind in (False, True):
            at = (season == s) & (wet == kind)
            together = np.eye(5)
            for i, one in enumerate(VARIABLES):
                for j, other in enumerate(VARIABLES[:i]):
                    if "rain" in (one, other) and not kind:
                        continue
                    a, b = z[one][at], z[other][at]
                    good = ~np.isnan(a * b)
                    held = float((exact[one] * exact[other]).sum())
                    together[i, j] = together[j, i] = np.corrcoef(a[good], b[good])[0, 1] / held
            low, vectors = np.linalg.eigh(together)
            together = vectors @ np.diag(np.maximum(low, 0.02)) @ vectors.T
            scale = np.sqrt(np.diag(together))
            root = np.linalg.cholesky(together / np.outer(scale, scale))
            pair.append([[int(round(root[i, j] * Q16)) for j in range(i + 1)] for i in range(5)])
        links.append(pair)

    known = ~np.isnan(days["GEWITTER"])

    def odds(event, where):
        hits, seen = (event & where).sum(), where.sum()
        return int(round((hits + 0.5) / (seen + 1) * Q16)) if seen else 0

    thunder = days["GEWITTER"] > 0
    heat = np.clip(days["TXK"] // 4, 0, 8).astype(int)
    size = np.digitize(days["RSK"], (0.1, 2, 8))
    veil = np.digitize(days["NM"], (2, 4.5, 6.8))
    air = np.digitize(np.nan_to_num(days["FM"], nan=4.0), (2.5, 4, 5.5))

    def by_night(name, where):
        return [[odds(days[name] > 0, known & where & (veil == a) & (air == b)) for b in range(4)] for a in range(4)]

    def by_month(event, guess):
        """What the odds above miss of a month: seen over guessed, in 4096ths."""
        return [int(round(4096 * float(np.nansum(event[month == m]) / np.nansum(guess[month == m])))) for m in range(12)]

    storm_odds = [[odds(thunder, known & (heat == a) & (size == b)) for b in range(4)] for a in range(9)]
    fog_odds = by_night("NEBEL", np.ones(n, bool))
    form = days["RSKF"]
    white = []
    for degree in range(-6, 9):
        at = wet & (days["TMK"] >= degree) & (days["TMK"] < degree + 1)
        white.append(int(round(Q16 * float((form[at] == 7).mean() + 0.5 * (form[at] == 8).mean()))))
    minutes, power = _daylight()
    lit = days["SDK"] * 60 / np.array(minutes)[days["yday"]]
    eighth = np.rint(days["NM"]).astype(int)
    sun = [int(round(Q16 * min(1.0, float(np.nanmean(lit[eighth == k]))))) for k in range(9)]
    normal = [int(round(Z * float(norm.ppf(min(max(i / 256, 0.0007), 0.9993))))) for i in range(257)]
    names = {"daily_climate": "kl", "daily_phenomena": "ph", "hourly_rain": "rr"}
    return {
        "name": "sky_v1",
        "v": 1,
        "source": {
            "what": "Daily and hourly observations at Potsdam, station 3987, 1991-2020",
            "who": "Deutscher Wetterdienst, Climate Data Center",
            "licence": "CC BY 4.0",
            "sha256": {name: hashlib.sha256((folder / part / "tag.txt").read_bytes()).hexdigest()
                       for name, part in names.items()},
        },
        "observed": {
            "rain": [int(round(np.nansum(days["RSK"][month == m]) / 30 * 10)) for m in range(12)],
            "wet": [int(round(chance[m] * Q16)) for m in range(12)],
            "wet_after_wet": [int(round(Q16 * float((wet[1:] & wet[:-1] & (month[1:] == m)).sum()
                                                    / (wet[:-1] & (month[1:] == m)).sum()))) for m in range(12)],
            "temp": [int(round(float(np.nanmean(days["TMK"][month == m])) * 10)) for m in range(12)],
            "temp_spread": [int(round(float(np.nanstd(days["TMK"][month == m])) * 10)) for m in range(12)],
            "frost": [int(round(float((days["TNK"][month == m] < 0).sum()) / 30 * 10)) for m in range(12)],
            "thunder": [int(round(float(thunder[known & (month == m)].mean() * (month == m).sum()) / 30 * 10))
                        for m in range(12)],
            "snow_lying": [int(round(float((days["SHK_TAG"][month == m] > 0).sum()) / 30 * 10)) for m in range(12)],
        },
        "normal": normal,
        "memory": memory,
        "links": links,
        "wet": [int(round(-Z * float(norm.ppf(p)))) for p in chance],
        "climate": [int(round(value * 10)) for value in climate],
        "quantiles": quantiles,
        "below_mean": int(round(Q16 * float(np.nanmean((days["TMK"] - days["TNK"]) / np.maximum(values["swing"], 1))))),
        "sun": sun,
        "sun_month": by_month(lit, np.array(sun)[eighth] / Q16),
        "thunder": storm_odds,
        "thunder_month": by_month(np.where(known, thunder, np.nan), np.where(known, np.array(storm_odds)[heat, size], np.nan) / Q16),
        "hail": odds(days["HAGEL"] > 0, known & thunder),
        "dew": by_night("TAU", days["TNK"] > 0),
        "rime": by_night("REIF", days["TGK"] < 0),
        "fog": fog_odds,
        "fog_month": by_month(np.where(known, days["NEBEL"] > 0, np.nan),
                              np.where(known, np.array(fog_odds)[veil, air], np.nan) / Q16),
        "slow": {name: [int(round(math.sqrt(1 - share) * Q16)), int(round(math.sqrt(1.5 * share) * Q16))]
                 for name, share in SLOW.items()},
        "snow": [*white, 0],                                                # and never above nine degrees
        "showers": _showers(np, folder, days),
        "daylight": minutes,
        "power": power,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="where the observations are, unpacked")
    made = table(parser.parse_args(argv).folder)
    # One entry a line, as the other tables: a change reads as a diff.
    lines = []
    for key in sorted(made):
        value = made[key]
        if isinstance(value, dict):
            inner = ",\n".join(f"  {json.dumps(k)}: {json.dumps(value[k], separators=(', ', ': '))}" for k in sorted(value))
            lines.append(f"{json.dumps(key)}: {{\n{inner}\n }}")
        else:
            lines.append(f"{json.dumps(key)}: {json.dumps(value, separators=(', ', ': '))}")
    OUT.write_text("{\n " + ",\n ".join(lines) + "\n}\n", encoding="ascii")
    print("written", OUT.relative_to(ROOT), OUT.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
