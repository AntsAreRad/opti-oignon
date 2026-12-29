#!/usr/bin/env python3
"""Author the garden's year: how much warmth opens each plant, and how a warm end of summer keeps the leaves.

The dates are those of the field observers of the Deutscher Wetterdienst within 55 km of Potsdam and below 130 m, 1961 to
2024, set against the daily means of the Potsdam station: open data of its Climate Data Center, used with attribution (CC
BY 4.0). None of them is kept in the repository; the table names the files it was made from by digest.

* **What opens** opens when the warmth above a base, added up from a day of the year, reaches a sum (Reaumur's old law, of
  1735). The base, the day and the sum are fitted by plant.
* **What turns or falls** keeps its mean day, moved by how warm 7 August to 26 September were: summed coolness said it no better.
* The first leaf of the elder and of the hazel is not in those records. Their mean day is an estimate, named below, and a
  neighbour's law moves it.

``--check`` fits on the odd years and reads the even ones, against a calendar that says the mean day every year.

Usage: ``python3 scripts/hortus_author_year.py DIR [--check]`` where DIR holds ``kl/tag.txt`` (daily climate) and
``pheno/PLANT.csv``: station; year; phase; date; quality; day of the year.
"""

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "opti_oignon" / "hortus" / "tables" / "year_v1.json"
FIRST, LAST = 1961, 2024
FLOWER, SPROUT, LEAF, SHOOT, RIPE, TURN, FALL = 5, 3, 4, 8, 62, 31, 32
#: what opens: the observers' plant and what they watched
OPENS = {
    "snowdrop_flower": ("Schneegloeckchen", FLOWER), "hazel_flower": ("Hasel", FLOWER), "dandelion_flower": ("Loewenzahn", FLOWER),
    "blackthorn_flower": ("Schlehe", FLOWER), "apple_leaf": ("Apfel", SPROUT), "apple_flower": ("Apfel", FLOWER), "hawthorn_flower": ("Zweigriffliger_Weissdorn", FLOWER),
    "elder_flower": ("Schwarzer_Holunder", FLOWER), "elder_ripe": ("Schwarzer_Holunder", RIPE), "birch_leaf": ("Haenge-Birke", LEAF),
    "beech_leaf": ("Rotbuche", LEAF), "oak_leaf": ("Stiel-Eiche", LEAF), "ash_leaf": ("Esche", LEAF),
    "maple_flower": ("Spitz-Ahorn", FLOWER), "spruce_shoot": ("Fichte", SHOOT), "pine_shoot": ("Kiefer", SHOOT),
}
#: what opens and nobody wrote down: its mean day (estimated) and the plant whose law moves it
GUESSED = {"elder_leaf": (70, "hazel_flower"), "hazel_leaf": (96, "blackthorn_flower")}
TURNS = {
    "birch_turn": ("Haenge-Birke", TURN), "beech_turn": ("Rotbuche", TURN), "oak_turn": ("Stiel-Eiche", TURN),
    "birch_fall": ("Haenge-Birke", FALL), "beech_fall": ("Rotbuche", FALL), "oak_fall": ("Stiel-Eiche", FALL),
    "apple_fall": ("Apfel", FALL),
}
SKY = (1991, 2020)
WEEKS = (219, 270)                                                          # the days whose warmth keeps the leaves


def _place(date):
    """The place of a date in the year, as the engine counts it: 29 February has its own even when there is none."""
    return (dt.date(2000, date.month, date.day) - dt.date(2000, 1, 1)).days


def warmth(folder):
    """The daily means by year and place, in tenths of a degree; a place the year has not is None."""
    held = {year: [None] * 366 for year in range(FIRST, LAST + 1)}
    with open(folder / "kl" / "tag.txt", encoding="latin-1") as handle:
        rows = csv.reader(handle, delimiter=";")
        head = [name.strip() for name in next(rows)]
        when, mean = head.index("MESS_DATUM"), head.index("TMK")
        for row in rows:
            date = dt.datetime.strptime(row[when].strip(), "%Y%m%d").date()
            if date.year in held and float(row[mean]) > -99:
                held[date.year][_place(date)] = round(float(row[mean]) * 10)
    return held


def dates(folder, plant, phase):
    """The middle day of each year seen by three observers or more."""
    by = collections.defaultdict(list)
    with open(folder / "pheno" / f"{plant}.csv", encoding="ascii") as handle:
        for _, year, what, _, _, day in csv.reader(handle, delimiter=";"):
            if int(what) == phase and FIRST <= int(year) <= LAST:
                by[int(year)].append(_place(dt.date(int(year), 1, 1) + dt.timedelta(int(day) - 1)))
    return {year: statistics.median_low(days) for year, days in by.items() if len(days) >= 3}


def opening(days, base, start, need):
    total = 0
    for place in range(start, 366):
        if days[place] is not None:
            total += max(0, days[place] - base)
        if total >= need:
            return place
    return 365


def summed(days, base, start, until):
    return sum(max(0, warm - base) for warm in days[start:until + 1] if warm is not None)


def _off(warm, seen, law):
    return statistics.mean(abs(opening(warm[year], *law) - day) for year, day in seen.items())


def fit(warm, seen):
    best = None
    for base in range(0, 80, 10):
        for start in range(0, 91, 5):
            if start >= min(seen.values()):
                break
            needs = sorted(summed(warm[year], base, start, day) for year, day in seen.items())
            for share in (0.4, 0.45, 0.5, 0.55, 0.6):
                law = (base, start, max(1, needs[int(share * (len(needs) - 1))]))
                off = _off(warm, seen, law)
                if best is None or off < best[0]:
                    best = (off, law)
    return best[1]


def _late(days):
    held = [warm for warm in days[WEEKS[0]:WEEKS[1]] if warm is not None]
    return statistics.mean(held)


def turning(warm, seen):
    """Its mean day, the mean warmth of the weeks before, and the days later (Q8) for each tenth of a degree."""
    xs, ys = [_late(warm[year]) for year in seen], list(seen.values())
    mx, my = statistics.mean(xs), statistics.mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum((x - mx) ** 2 for x in xs)
    return round(my), round(mx), round(slope * 256)


def turned(days, law):
    return law[0] + (_late(days) - law[1]) * law[2] / 256


def check(folder):
    warm = warmth(folder)
    print(f"{'':20} years  mean | odd fitted, even read | the calendar")
    for table, laws in ((OPENS, True), (TURNS, False)):
        for name, (plant, phase) in table.items():
            seen = dates(folder, plant, phase)
            odd = {y: d for y, d in seen.items() if y % 2}
            even = {y: d for y, d in seen.items() if not y % 2}
            mean = statistics.mean(odd.values())
            if laws:
                off = _off(warm, even, fit(warm, odd))
            else:
                law = turning(warm, odd)
                off = statistics.mean(abs(turned(warm[y], law) - d) for y, d in even.items())
            flat = statistics.mean(abs(mean - d) for d in even.values())
            print(f"{name:20} {len(seen):5} {statistics.mean(seen.values()):5.0f} | {off:22.1f} | {flat:6.1f}")


def author(folder):
    warm = warmth(folder)
    opens, spread = {}, {}
    for name, (plant, phase) in OPENS.items():
        seen = dates(folder, plant, phase)
        opens[name] = fit(warm, seen)
        # what the garden's own years are read against: the days of the thirty years its sky was made from
        days = [day for year, day in seen.items() if SKY[0] <= year <= SKY[1]]
        spread[name] = [len(days), round(statistics.mean(days)), round(statistics.pstdev(days) * 10)]
    for name, (day, like) in GUESSED.items():
        base, start, _ = opens[like]
        opens[name] = (base, start, statistics.median_low(summed(days, base, start, day) for days in warm.values()))
    turns = {name: turning(warm, dates(folder, *what)) for name, what in TURNS.items()}
    used = [folder / "kl" / "tag.txt", *sorted({folder / "pheno" / f"{plant}.csv" for plant, _ in [*OPENS.values(), *TURNS.values()]})]
    return {
        "about": "How much warmth opens each plant (base and sum in tenths of a degree, from a place of the year) and when leaves turn (day, mean warmth, "
                 "days later in Q8 per tenth). Dates observed near Potsdam, 1961-2024, Deutscher Wetterdienst, CC BY 4.0; estimated ones are named. Observed: "
                 "years, mean day and spread in tenths, 1991-2020.",
        "estimated": sorted(GUESSED),
        "observed": spread,
        "opens": {name: list(law) for name, law in opens.items()},
        "sources": {path.name if path.parent.name == "pheno" else "kl/tag.txt": hashlib.sha256(path.read_bytes()).hexdigest() for path in used},
        "turns": {name: list(law) for name, law in turns.items()},
        "weeks": list(WEEKS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    said = parser.parse_args()
    if said.check:
        check(said.folder)
        return
    OUT.write_text(json.dumps(author(said.folder), indent=1, sort_keys=True) + "\n", encoding="ascii")
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
