"""What the beetle says of the garden's sky, and where the app shows it.

  * JD1 -- EACH LINE STANDS ON ITS FACT: over four years, whenever a line is said, the weather it names is recounted from
    the sky by another hand and is there, already past, in that part of the day.
  * JD2 -- THE CLOSED LINES ARE THE CLOSED LINES: letter for letter, by their digests, with no number in them; no other line
    says "I".
  * JD3 -- THE VOICE KEEPS ITS RULES: never "you", no question, no exclamation, nothing the being's own nets refuse.
  * JD4 -- HE DOES NOT REPEAT HIMSELF: never yesterday's line at the same hour, silent more often than not, and a night says
    one thing on both sides of midnight.
  * JD5 -- THE ROUTE SAYS THE SKY OF THIS MOMENT, in closed words, stores nothing and says it is the garden's own.
  * JD6 -- THE PAGE MAKES ONE PLAIN SENTENCE OF IT, true minus sign and all, and says whose sky it is.

Local-only. JD6 needs Node >= 22.6.
"""
from __future__ import annotations

import hashlib
import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts  # noqa: E402
from _isolation import REPO  # noqa: E402

from opti_oignon.hortus import almanac, sky, today  # noqa: E402

BUDGET_S = {
    "test_jd1_each_line_stands_on_its_fact": 20.0,
    "test_jd2_the_closed_lines_are_the_closed_lines": 1.0,
    "test_jd3_the_voice_keeps_its_rules": 2.0,
    "test_jd4_he_does_not_repeat_himself": 12.0,
    "test_jd5_the_route_says_the_sky_of_this_moment": 18.0,
    "test_jd6_the_page_makes_one_plain_sentence": 4.0,
}
FIRST, UTC = 20820, 3600
#: The digests of the closed lines, each kept one by one: with the speaker's name, as they are read aloud.
CLOSED = {"c2de3fb71672", "4e56ec4c7773", "c8bd4914d169", "3caf3d55b6d5", "4177cda60bb9", "fe25394f48a9", "e1ac383c6238",
          "60487c7aeb51", "3a8a1a84b4e2", "505106570c39"}


def _when(day, minute):
    zone = timezone(timedelta(seconds=UTC))
    return datetime(1970, 1, 1, tzinfo=zone) + timedelta(days=day, minutes=minute)


def _fell(held, day, start, end, rain=True):
    """Tenths fallen between two minutes counted from ``day``'s midnight, over three days, by a plain sum."""
    total = 0
    for away in (-1, 0, 1):
        now = held.day(day + away)
        if rain and now.form != sky.RAIN:
            continue
        total += sum(fell for at, fell in enumerate(held.showers(now)) if start <= 1440 * away + 15 * at < end)
    return total


def _claims(held, day, minute, line):
    """Every claim of a line, checked against the sky; the claims found, by name."""
    now, night = held.day(day), day if minute >= 720 else day - 1
    rise, down = held.sun_up(now)
    evening = held.sun_up(held.day(day - 1))[1] - 1440
    clouds = held.day(night).cloud, held.day(night + 1).cloud
    dark = minute >= down or minute < rise
    middle = night * 86400 + 86400 - UTC
    lit = sky.moon(middle).lit / sky.ONE
    found = {}

    def claim(words, held_true):
        if re.search(words, line):
            found[words] = held_true

    claim(r"\btonight\b|Full moon|New moon|thin crescent", dark)
    claim(r"put the rain in the night\.$|could have put it in the night", _fell(held, day, rise, minute) > 0
          and _fell(held, day, evening, rise, rain=False) == 0)
    claim(r"For once they put the rain|Rain in the night|rained on the garden last night", _fell(held, day, evening, rise) > 0)
    claim(r"already washed", _fell(held, day, rise, 1440, rain=False) == 0)
    claim(r"put it all away", _fell(held, day, rise, minute, rain=False) == 0)
    claim(r"clouds over all|clouds on\.|Cloud over the whole", min(clouds) >= 60)
    claim(r"[Cc]lear (night|sky)", max(clouds) <= 36)
    claim(r"Grey all day and no rain", now.cloud >= 60 and now.rain == 0)
    claim(r"[Ff]ull moon|lamp on full|Full moon", lit > 0.98)
    claim(r"New moon", lit < 0.02)
    claim(r"Half a lamp", 0.4 < lit < 0.6)
    claim(r"thin crescent", 0.01 < lit < 0.4 and sky.moon(middle).turn < sky.ONE // 2)
    claim(r"Dew at dawn|The dew was", now.dew and minute >= rise)
    claim(r"\bfrost\b|gone white|came in white|under white", now.low < 0 and now.rime and minute >= rise)
    claim(r"and cold\.", min(held.day(night).low, held.day(night + 1).low) < 40)
    claim(r"[Aa] warm night", now.low >= 150)
    claim(r"Wind all day", now.wind >= 55)
    claim(r"Two dry weeks", not any(held.day(day - away).rain for away in range(1, 15)) and _fell(held, day, 0, minute) > 0)
    lengths = [held.day(day + away).daylight for away in range(-8, 9)]
    claim(r"longest day|shortest night", max(lengths) in lengths[7:9])
    claim(r"shortest day", min(lengths) == lengths[8] and minute >= down)
    return found


def test_jd1_each_line_stands_on_its_fact():
    held, said, bare = sky.common(), Counter(), []
    for day in range(FIRST, FIRST + 4 * 365):
        for minute in (330, 480, 590, 690, 990, 1110, 1290):
            line = almanac.said(almanac.Hours(held, day, minute, UTC))
            if line is None:
                continue
            found = _claims(held, day, minute, line)
            assert found and all(found.values()), (day, minute, line, found, held.day(day))
            hour = re.search(r"\b(\d\d):(\d\d)\b", line)
            if hour:
                at = int(hour[1]) * 60 + int(hour[2])
                assert at <= minute, (day, minute, line)
                assert "rain at" not in line or _fell(held, day, 0, at) == 0 < _fell(held, day, at, at + 15), (day, line)
                assert "white" not in line or held.warmth(held.day(day), at) < 0 <= held.warmth(held.day(day), at - 15), (day, line)
            said[re.sub(r"\d\d:\d\d", "", line)[:40]] += 1
    texts = {re.sub(r"\{\w+\}", "", line.text)[:40] for line in almanac.LINES}
    bare = texts - set(said)
    assert set(said) <= texts and len(bare) <= 3, bare


def test_jd2_the_closed_lines_are_the_closed_lines():
    closed = [line.text for line in almanac.LINES if line.closed]
    assert {hashlib.sha256(f"Beetle: {text}".encode()).hexdigest()[:12] for text in closed} == CLOSED and len(closed) == len(CLOSED)
    assert not [text for text in closed if re.search(r"\d|[{}]", text)]
    assert not [line.text for line in almanac.LINES if not line.closed and re.search(r"\b(I|me|my)\b", line.text)]


def test_jd3_the_voice_keeps_its_rules():
    from opti_oignon.allium import ethics

    texts = [line.text for line in almanac.LINES]
    assert len(set(texts)) == len(texts) and all(text.isascii() and text.endswith(".") for text in texts)
    assert not [text for text in texts if re.search(r"[?!]|\b(you|your|yours)\b", text, re.IGNORECASE)]
    refused = {text for text in texts if _refused(ethics, f"Beetle: {text.format(set='21:48', rain='17:30', white='05:45')}")}
    assert all("wanted" in text and hashlib.sha256(f"Beetle: {text}".encode()).hexdigest()[:12] in CLOSED for text in refused), refused


def _refused(ethics, line):
    try:
        return bool(ethics.check(line))
    except ethics.EthicsError:
        return True


def test_jd4_he_does_not_repeat_himself():
    held, asked, spoken = sky.common(), 0, 0
    for day in range(FIRST, FIRST + 2 * 365):
        for minute in (480, 1290):
            now, before = (almanac.said(almanac.Hours(held, day - away, minute, UTC)) for away in (0, 1))
            asked, spoken = asked + 1, spoken + (now is not None)
            assert now is None or now != before, (day, now)
        late = almanac._chosen(almanac.Hours(held, day, 1435, UTC))
        early = almanac._chosen(almanac.Hours(held, day + 1, 5, UTC))
        # What only the evening holds goes at midnight; the rest is the same night's.
        same = {line for line in almanac.true_lines(almanac.Hours(held, day, 1435, UTC))} == {
            line for line in almanac.true_lines(almanac.Hours(held, day + 1, 5, UTC))}
        assert not same or late is early, day
    # Nor at any other hour of the day after: a day goes from its light to the next one's.
    before, lines = set(), 0
    for day in range(FIRST, FIRST + 365):
        rise, after = held.sun_up(held.day(day))[0], held.sun_up(held.day(day + 1))[0] + 1440
        heard = {almanac.said(almanac.Hours(held, day + minute // 1440, minute % 1440, UTC)) for minute in range(rise + 7, after, 95)} - {None}
        assert not heard & before, (day, heard & before)
        before, lines = heard, lines + len(heard)
    assert lines > 120, f"{lines} lines in a year"
    assert asked / 5 < spoken < asked / 2, (asked, spoken)


def test_jd5_the_route_says_the_sky_of_this_moment(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from opti_oignon.api import routes_garden as routes

    app = FastAPI()
    app.include_router(routes.router)
    assert [one.dependency for one in routes.router.dependencies] == [routes._get_current_user], "served to anyone"
    with TestClient(app) as client:
        app.dependency_overrides[routes._get_current_user] = lambda: {"id": 1}
        words = {"sky": set(), "falling": set(), "wind": set(), "ground": set(), "moon": set()}
        for step in range(400):
            day, minute = FIRST + step * 11 % 730, step * 47 % 1440
            monkeypatch.setattr(routes, "_now", lambda day=day, minute=minute: _when(day, minute))
            told = client.get("/api/garden/sky").json()
            held = sky.common().day(day)
            assert (told["low"], told["high"]) == (held.low, held.high) and told["day"] == _when(day, 0).date().isoformat()
            fell = sky.common().showers(held)[minute // 15]
            assert (told["falling"] is not None) == (fell > 0), (day, minute, told)
            assert told["falling"] not in ("snow", "sleet") or held.form != sky.RAIN
            for name in words:
                words[name].add(told[name])
    # A first snow is on the ground once it has fallen, not before.
    held, firsts = sky.common(), 0
    for day in range(FIRST, FIRST + 5 * 365):
        if held.lying(day) < sky.SNOW_SEEN or held.lying(day - 1) >= sky.SNOW_SEEN:
            continue
        falls = held.showers(held.day(day))
        first = next(at for at, fell in enumerate(falls) if fell)
        said = [today.weather(_when(day, 15 * at + 5))["ground"] for at in (first - 1, first) if at >= 0]
        assert said[-1] == "snow" and said[0] != "snow" or first == 0, (day, first, said)
        firsts += first > 0
    assert firsts > 10, firsts
    assert words["sky"] == {"clear", "a few clouds", "cloudy", "overcast", "fog"}
    assert words["wind"] == {"still", "a light wind", "wind", "a strong wind"}
    assert words["falling"] <= {None, "snow", "sleet", "hail", "a storm", "light rain", "rain", "heavy rain"} and len(words["falling"]) > 4
    assert words["ground"] <= {None, "snow", "white frost", "dew"} and len(words["moon"]) == 8
    source = (REPO / "opti_oignon" / "api" / "routes_garden.py").read_text(encoding="utf-8")
    assert not re.search(r"^(from|import) .*(hortus|allium)", source, re.MULTILINE), "the garden is loaded before it is asked"


_DRIVER = r"""
const w = await import(process.env.OO_WEATHER);
const need = (got, want) => { if (got !== want) throw new Error(`${JSON.stringify(got)} for ${JSON.stringify(want)}`); };
const now = { day: '2026-12-29', part: 'night', tenths: -92, low: -94, high: -38, sky: 'overcast', falling: null, wind: 'a light wind',
	ground: 'snow', light: ['08:08', '15:52'], moon: 'waning gibbous', lit: 69, line: null };
need(w.dayOf(now.day), '29 December');
need(w.skySaid(now), 'Overcast, \u22129\u00b0, a light wind, snow on the ground.');
need(w.skySaid({ ...now, falling: 'heavy rain', tenths: 124, wind: 'still', ground: null }), 'Heavy rain, 12\u00b0, no wind.');
need(w.skySaid({ ...now, ground: 'white frost', tenths: -4 }), 'Overcast, 0\u00b0, a light wind, white frost on the grass.');
need(w.lightSaid(now), 'A waning gibbous moon, 69% lit.');
need(w.lightSaid({ ...now, moon: 'full' }), 'Full moon.');
need(w.lightSaid({ ...now, moon: 'first quarter' }), 'The moon is at its first quarter.');
need(w.lightSaid({ ...now, part: 'morning' }), 'Light from 08:08 to 15:52.');
console.log('PASS ' + process.argv[2]);
"""


def test_jd6_the_page_makes_one_plain_sentence():
    run_ts({"OO_WEATHER": "frontend/src/lib/garden/weather.ts"}, _DRIVER, "said")
    page = read("frontend/src/routes/(app)/(use)/garden/+page.svelte")
    assert "{skySaid(sky)} {lightSaid(sky)}" in page and "{#if sky.line}" in page and "<q>{sky.line}</q>" in page
    assert "Its sky is its own, not the one at your window." in page
    assert "readGardenSky().catch(() => null)" in page, "the page breaks where no server answers"
