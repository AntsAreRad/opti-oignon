"""The garden's sky: real weather in its habits, no real day in it, and the same for ever once its seed is given.

  * JV1 -- A DAY ASKED ALONE IS THE DAY MET IN ITS ORDER: any order, any sky, either half of the world.
  * JV2 -- BOTH ENGINES GIVE THE SAME SKY: every field, every quarter of an hour, the snow lying, the moon.
  * JV3 -- A DAY'S SHOWERS ADD UP TO ITS RAIN, to the tenth, and fall inside the day.
  * JV4 -- WHAT CANNOT GO TOGETHER DOES NOT: hail without thunder, snow on a warm day, dew on a frozen or white morning,
    a low above the high, rain on a dry day.
  * JV5 -- ITS HABITS ARE THOSE OF THE REAL DAYS it was made from: rain, wet days and what follows them, warmth and its
    spread, frost, thunder, month by month, and the length of the dry spells.
  * JV6 -- THE MOON IS THE REAL ONE: at known phases, within an hour and a half, and nothing of the weather reads it.
  * JV7 -- IT IS ALL WHOLE NUMBERS, WITH NO CLOCK, NO FILE BUT ITS TABLE AND NO NETWORK, and the engine refuses by name.
  * JV8 -- THE SKY IS PINNED: a change of one number of the law is seen.
  * JV9 -- THE GARDEN READS THE BEING'S ARITHMETIC AND NOTHING ELSE OF IT: its draws, its codec, its sine and its calendar;
    never its store, its journal or its service. It supersedes AO4, whose doors are otherwise the same.

Local-only. JV2, JV5 and JV7 need the native artefact ``scripts/build_oo_core.sh`` builds.
"""
from __future__ import annotations

import ast
import hashlib
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _isolation import REPO  # noqa: E402

from opti_oignon.allium.ref import civil  # noqa: E402
from opti_oignon.hortus import engine, sky  # noqa: E402

BUDGET_S = {
    "test_jv1_a_day_alone_is_the_day_met_in_its_order": 6.0,
    "test_jv2_both_engines_give_the_same_sky": 10.0,
    "test_jv3_the_showers_add_up": 4.0,
    "test_jv4_what_cannot_go_together_does_not": 6.0,
    "test_jv5_its_habits_are_those_of_the_real_days": 30.0,
    "test_jv6_the_moon_is_the_real_one": 4.0,
    "test_jv7_whole_numbers_and_refusals_by_name": 6.0,
    "test_jv8_the_sky_is_pinned": 4.0,
    "test_jv9_the_garden_reads_the_beings_arithmetic_and_nothing_else": 20.0,
}
YEAR = 365


@pytest.fixture
def native():
    engine.reset()
    if not engine.built():
        pytest.skip("the native core is not built here: scripts/build_oo_core.sh")


def _sky(n, south=False):
    draw = random.Random(n)
    return sky.Sky(draw.randbytes(32), draw.randbytes(16), south)


def _ask(n, first, days, south=False, **more):
    draw = random.Random(n)
    return engine.ask("sky", seed=draw.randbytes(32).hex(), id=draw.randbytes(16).hex(), south=south,
                      **{"from": first}, days=days, **more)


def test_jv1_a_day_alone_is_the_day_met_in_its_order():
    for south in (False, True):
        whole = _sky(3, south)
        met = {day: (whole.day(day), whole.showers(whole.day(day)), whole.lying(day)) for day in range(20600, 20660)}
        for day in random.Random(5).sample(sorted(met), 25):
            alone = _sky(3, south)
            assert (alone.day(day), alone.showers(alone.day(day)), alone.lying(day)) == met[day], day
    assert [_sky(3).day(day) for day in range(20600, 20660)] != [_sky(4).day(day) for day in range(20600, 20660)]


def test_jv2_both_engines_give_the_same_sky(native):
    draw = random.Random(2)
    for n, first in enumerate((0, 1, 83606, *(draw.randrange(83000) for _ in range(5)))):
        south = bool(n % 2)
        told, held = _ask(n, first, 150, south, quarters=True), _sky(n, south)
        for at, row in enumerate(told["days"]):
            now = held.day(first + at)
            assert [int(field) for field in now] == row, (n, first + at)
            assert held.showers(now) == told["quarters"][at], (n, first + at)
        assert held.lying(first) == told["lying"]
    times = [draw.randrange(-2208988800, 7258118400) for _ in range(500)]
    assert [list(sky.moon(second)) for second in times] == engine.ask("moon", at=times)["moon"]


def test_jv3_the_showers_add_up():
    held, wet = _sky(7), 0
    for day in range(20000, 20000 + 3 * YEAR):
        now = held.day(day)
        fallen = held.showers(now)
        assert len(fallen) == sky.QUARTERS and min(fallen) >= 0 and sum(fallen) == now.rain, now
        assert (now.rain > 0) == now.wet
        wet += now.wet
    assert wet > YEAR


def test_jv4_what_cannot_go_together_does_not():
    for south in (False, True):
        held, seen = _sky(9, south), {"hail": 0, "snow": 0, "rime": 0, "dew": 0, "fog": 0}
        for day in range(10000, 10000 + 8 * YEAR):
            now = held.day(day)
            assert now.low < now.high and now.low <= now.mean <= now.high and 0 <= now.cloud <= 80 and now.wind > 0, now
            assert 0 <= now.sun <= now.daylight, now
            assert not now.hail or (now.thunder and now.wet), now
            assert now.form == sky.RAIN or (now.wet and now.mean < 90), now
            assert not (now.dew and now.rime) and (not now.dew or now.low > 0) and (not now.rime or now.low < 20), now
            assert now.falling == (not now.wet and held.wet(day + 1)), now
            for name, held_true in (("hail", now.hail), ("snow", now.form == sky.SNOW), ("rime", now.rime), ("dew", now.dew), ("fog", now.fog)):
                seen[name] += held_true
        assert all(seen.values()), seen


def test_jv5_its_habits_are_those_of_the_real_days(native):
    real, years, days = sky.table()["observed"], 120, []
    for n in range(4):
        for first in range(3650, 3650 + 30 * YEAR, YEAR):
            days += _ask(n, first, YEAR)["days"]
    name = {field: at for at, field in enumerate(sky.Day._fields)}
    months = [[] for _ in range(12)]
    after_wet = [[] for _ in range(12)]
    spells, dry = [], 0
    for at, day in enumerate(days):
        month = civil.civil_from_days(day[0])[1] - 1
        months[month].append(day)
        if at and days[at - 1][name["wet"]]:
            after_wet[month].append(day[name["wet"]])
        spells, dry = (spells + [dry], 0) if day[name["wet"]] else (spells, dry + 1)

    def mean(rows, field):
        return sum(row[name[field]] for row in rows) / len(rows)

    for month, rows in enumerate(months):
        rain = sum(row[name["rain"]] for row in rows) / years
        assert abs(rain - real["rain"][month]) < 0.18 * real["rain"][month], ("rain", month, rain, real["rain"][month])
        assert abs(mean(rows, "wet") - real["wet"][month] / 65536) < 0.05, ("wet days", month)
        assert abs(sum(after_wet[month]) / len(after_wet[month]) - real["wet_after_wet"][month] / 65536) < 0.09, ("wet after wet", month)
        warm = mean(rows, "mean")
        spread = (sum((row[name["mean"]] - warm) ** 2 for row in rows) / len(rows)) ** 0.5
        assert abs(warm - real["temp"][month]) < 9, ("warmth", month, warm, real["temp"][month])
        assert abs(spread - real["temp_spread"][month]) < 6, ("spread", month, spread)
        frost = sum(row[name["low"]] < 0 for row in rows) / years
        assert abs(frost - real["frost"][month] / 10) < 2.0, ("frost", month, frost)
        thunder = sum(row[name["thunder"]] for row in rows) / years
        assert abs(thunder - real["thunder"][month] / 10) < 1.5, ("thunder", month, thunder)
    # 3.2 dry spells of ten days a year and 0.27 of twenty, counted on the real days of 1988 to 2020.
    assert 2.4 < sum(one >= 10 for one in spells) / years < 3.9
    assert 0.1 < sum(one >= 20 for one in spells) / years < 0.5


#: Published phases (UTC): the quarter, and when.
PHASES = ((0, 2000, 1, 6, 18, 14), (2, 2000, 1, 21, 4, 40), (0, 2024, 4, 8, 18, 21), (2, 2026, 3, 3, 11, 38),
          (0, 2026, 8, 12, 17, 37), (2, 2026, 9, 26, 16, 49))


def test_jv6_the_moon_is_the_real_one():
    for quarter, *when in PHASES:
        at = int(datetime(*when, tzinfo=timezone.utc).timestamp())
        assert sky.passes(at - 5400, at + 5400, quarter), (quarter, when)
        assert not sky.passes(at - 3 * 86400, at - 5400, quarter) and not sky.passes(at + 5400, at + 3 * 86400, quarter)
        lit = sky.moon(at).lit
        assert lit < 200 if quarter == 0 else lit > sky.ONE - 200, (when, lit)
    source = (REPO / "opti_oignon" / "hortus" / "sky.py").read_text(encoding="utf-8")
    held = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == "Sky")
    assert "moon" not in {node.id for node in ast.walk(held) if isinstance(node, ast.Name)}, "the moon makes the weather"


def test_jv7_whole_numbers_and_refusals_by_name(native):
    for name in ("sky", "almanac"):
        tree = ast.parse((REPO / "opti_oignon" / "hortus" / f"{name}.py").read_text(encoding="utf-8"))
        assert not [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, float)]
        # The one stroke left is the path of the table.
        strokes = [ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)]
        assert all("Path(__file__)" in one for one in strokes), strokes
        assert not {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names} & {
            "time", "datetime", "random", "os", "socket"}, name
    for path in sorted((REPO / "rust" / "hortus" / "src").glob("*.rs")):
        code = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        assert not re.search(r"\bf(32|64)\b|std::(time|fs|net|env)|\bunsafe\s*\{|(?<![\w.])\d+\.\d", code), path.name
    good = {"seed": "00" * 32, "id": "00" * 16, "from": 20000, "days": 1}
    assert len(engine.ask("sky", **good)["days"]) == 1
    for wrong in ({"seed": "00"}, {"id": 5}, {"from": -1}, {"from": 84006}, {"days": 0}, {"days": 401},
                  {"from": 84000, "days": 60}, {"south": 1}, {"quarters": "yes"}):
        with pytest.raises(engine.NoGarden) as said:
            engine.ask("sky", **{**good, **wrong})
        assert said.value.code == "bad_request", wrong
    for op, more, code in (("grow", {}, "unknown_op"), ("moon", {"at": [1 << 40]}, "bad_request"), ("moon", {}, "bad_request")):
        with pytest.raises(engine.NoGarden) as said:
            engine.ask(op, **more)
        assert said.value.code == code
    with pytest.raises(ValueError):
        sky.common().day(84006)


def test_jv8_the_sky_is_pinned():
    held = sky.common()
    rows = [(tuple(int(field) for field in held.day(day)), tuple(held.showers(held.day(day)))) for day in range(20800, 21000)]
    assert hashlib.sha256(repr(rows).encode()).hexdigest() == PINNED
    table = sky.table()
    source = table["source"]
    assert source["licence"] == "CC BY 4.0" and len(source["sha256"]) == 3 and "Potsdam" in source["what"]


def test_jv9_the_garden_reads_the_beings_arithmetic_and_nothing_else():
    import test_allium_offpath_contracts as offpath
    from test_sheet_style_contracts import _again

    beside = {f"opti_oignon.hortus.{path.stem}" for path in (REPO / "opti_oignon" / "hortus").glob("*.py")} & set(
        offpath.census.importers())
    for name in beside:
        reached = set()
        tree = offpath.census.parse_file(REPO.joinpath(*name.split(".")).with_suffix(".py"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and "allium" in (node.module or ""):
                reached |= {f"{node.module}.{alias.name}" for alias in node.names}
        assert reached and reached <= {"allium.rng", "allium.wire", "allium.lawfiles", "allium.ref.civil"}, (name, reached)
    doors = "census.importers() == frozenset(ENTRIES), sorted(census.importers())"
    witness = "census.importers(overrides=doors) == frozenset(ENTRIES) | set(doors)"
    _again(offpath, "test_ao4_the_being_is_entered_only_through_the_terminal_and_the_read_route_by_named_producers", {
        doors: doors.replace("frozenset(ENTRIES)", f"frozenset(ENTRIES) | set({sorted(beside)!r})"),
        witness: witness + f" | set({sorted(beside)!r})"})()


PINNED = "89682d8c68cee03b9dd814af3e288ee6bfc72805bfacadd26c0686c6046e6f0b"
