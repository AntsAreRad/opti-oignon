"""The garden that lives under the page's drawing: one for everybody, the same whoever asks and whenever.

Its own laws (water, worms, birds, lawn) are the engine's contracts, ``rust/hortus/tests/garden.rs``.

  * JL1 -- THE GARDEN IS A FACT OF THE DATE: asked every day, asked once after months, asked backwards, it is the same, and
    a visit leaves nothing behind.
  * JL2 -- THE ENGINE REFUSES BY NAME what is not a garden, not a day, not an hour.
  * JL3 -- THE ROUTE GIVES THE GARDEN OF THIS MOMENT to who is known, says 503 where no engine is built, and tells of
    nothing later than now.
  * JL4 -- ONLY OPEN GROUND CHANGES COLOUR: each open pixel is the drawing's own, by day and by night, and lies in the
    square its colour is asked of; a moist green garden leaves the drawing as it is.
  * JL5 -- WHAT IS TOLD HAPPENED: a line for each kind of event, worms counted, the latest first, nothing for the rest.
  * JL7 -- THE SMALL ONES SHOW AS THEY ARE: an old nest is a heap of earth, a trail a row of ants to the elder, a queen two
    pixels, a founding nest nothing; the engine gives a nest only once it has workers, and never more ants out than it has.
  * JL8 -- WHAT THE PAGE SAYS OF A YEAR AGREES WITH ITSELF: the lawn's cut is seen the same afternoon, the aphids are said
    gone when they are, and no ant is out while it pours.
  * JL6 -- THE PAGE SAYS WHAT LIVES AND WHAT IS STILL DRAWN, and stays a drawing where nothing answers.

Local-only. JL1 to JL3 need the native artefact ``scripts/build_oo_core.sh`` builds; JL4 and JL5 need Node >= 22.6.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts  # noqa: E402
from _isolation import REPO  # noqa: E402

from opti_oignon.hortus import engine, garden, sky  # noqa: E402

BUDGET_S = {
    "test_jl1_the_garden_is_a_fact_of_the_date": 8.0,
    "test_jl2_the_engine_refuses_by_name": 4.0,
    "test_jl3_the_route_gives_the_garden_of_this_moment": 8.0,
    "test_jl4_only_open_ground_changes_colour": 6.0,
    "test_jl5_what_is_told_happened": 4.0,
    "test_jl7_the_small_ones_show_as_they_are": 8.0,
    "test_jl8_what_the_page_says_of_a_year_agrees_with_itself": 12.0,
    "test_jl6_the_page_says_what_lives": 1.0,
}
GROUND = {"OO_GROUND": "frontend/src/lib/garden/ground.ts"}
OPENED = datetime(2026, 1, 1)


@pytest.fixture
def native():
    engine.reset()
    garden.reset()
    if not engine.built():
        pytest.skip("the native core is not built here: scripts/build_oo_core.sh")
    yield
    garden.reset()


def test_jl1_the_garden_is_a_fact_of_the_date(native):
    whens = [OPENED + timedelta(days=day, minutes=minute) for day, minute in ((0, 0), (40, 700), (41, 640), (300, 500), (300, 1439), (700, 720))]
    once = []
    for when in whens:
        garden.reset()
        once.append(garden.look(when))
    garden.reset()
    assert [garden.look(when) for when in whens] == once, "what it is depends on who asked before"
    assert [garden.look(when) for when in reversed(whens)] == once[::-1], "asked backwards it is another garden"
    assert once[3] != once[4] and once[1]["day"] == garden.FIRST_DAY + 40
    # Before its first day it is the garden of its first day, never an error.
    assert garden.look(OPENED - timedelta(days=30))["day"] == garden.FIRST_DAY
    drawn = garden.plot()
    # The common garden lies as the drawing has it: the onion at the east end, seven squares and a half from the fence.
    assert drawn["wide"] == 32 and drawn["onion"] == 3 and drawn["beds"][3] % 32 == 27


def test_jl2_the_engine_refuses_by_name(native):
    who = {"seed": sky.COMMON_SEED.hex(), "id": sky.COMMON_ID.hex()}
    state = engine.ask("open", day=garden.FIRST_DAY, **who)["state"]
    wrong = [("open", {"day": -1}), ("open", {"day": "1"}), ("live", {"state": state, "days": 0}), ("live", {"state": state, "days": 401}),
             ("live", {"state": state[2:], "days": 1}), ("live", {"state": "ff" * (len(state) // 2), "days": 1}),
             ("look", {"state": state, "quarter": 96}), ("look", {"state": state, "quarter": -1}), ("look", {"quarter": 1})]
    for op, said in wrong:
        with pytest.raises(engine.NoGarden) as refusal:
            engine.ask(op, **said, **who)
        assert refusal.value.code == "bad_request", (op, said.keys())
    assert set(engine.ask("engine")["ops"]) == {"engine", "live", "look", "moon", "open", "plot", "sky"}


def test_jl3_the_route_gives_the_garden_of_this_moment(native, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from opti_oignon.api import routes_garden as routes

    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        app.dependency_overrides[routes._get_current_user] = lambda: {"id": 1}
        seen = set()
        for day in range(280, 330):
            when = OPENED + timedelta(days=day, hours=8 + day % 9, minutes=20)
            monkeypatch.setattr(routes, "_now", lambda when=when: when)
            told = client.get("/api/garden/life").json()
            assert {"birds", "events", "green", "moss", "plot", "pond", "snow", "wet"} <= set(told)
            assert all(len(told[name]) == 768 for name in ("green", "moss", "pond", "snow", "wet"))
            assert all(event["minute"] <= when.hour * 60 + 15 for event in told["events"]), "it tells what is still to come"
            seen |= {event["deed"] for event in told["events"]}
        assert {"came", "left", "took a worm"} <= seen <= set(garden.DEEDS)
        garden.reset()
        monkeypatch.setattr(engine, "_state", {"checked": True, "call": None})
        answer = client.get("/api/garden/life")
        assert answer.status_code == 503 and "not_built" in answer.json()["detail"]


_DRIVER = r"""
const g = await import(process.env.OO_GROUND);
const need = (got, want) => { if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${JSON.stringify(got)} for ${JSON.stringify(want)}`); };
const clause = process.argv[2];
const flat = (n) => Array(768).fill(n);
const life = { ants: [], aphids: 0, ladybirds: 0, elder: 700, queens: [], birds: [], events: [], green: flat(100), moss: flat(0), pond: flat(0), snow: flat(0), wet: flat(40), plot: { wide: 32, beds: [1, 2, 3, 187], onion: 3 } };
if (clause === 'open') {
	const open = g.openGround();
	const said = [];
	for (let at = 0; at < open.length; at++) if (open[at] !== '.') said.push([at % g.WIDE, Math.floor(at / g.WIDE), open[at], g.squareAt(at % g.WIDE, Math.floor(at / g.WIDE))]);
	console.log('OPEN ' + JSON.stringify([open.length, said]));
}
if (clause === 'turned') {
	const colours = JSON.parse(process.env.OO_COLOURS);
	const calm = life, dry = { ...life, green: flat(12) }, white = { ...life, snow: flat(80) }, flood = { ...life, pond: flat(200) };
	for (const night of [false, true]) for (const [kind, held] of Object.entries(colours[night ? 1 : 0])) for (const colour of held) {
		need(g.turned(kind, colour, 5, 0, calm, night), colour);
		need(g.turned(kind, colour, 5, 99, calm, night), colour);
		if (kind === 't') { if (g.turned(kind, colour, 5, 50, dry, night) === colour) throw new Error(`a sleeping lawn keeps ${colour}`); }
		for (const other of [white, flood]) if (g.turned(kind, colour, 5, 99, other, night) === colour) throw new Error(`nothing lies on ${colour}`);
	}
	// The night draws a few blades and the onion's shadow over the earth, which stay: most of the earth's colours darken.
	for (const night of [false, true]) for (const kind of ['p', 'b']) {
		const held = colours[night ? 1 : 0][kind];
		if (held.filter((colour) => g.turned(kind, colour, 5, 0, { ...life, wet: flat(110) }, night) !== colour).length * 2 < held.length) throw new Error(`wet earth stays pale: ${held}`);
	}
	// The onion's earth is asked of its own square, wherever the drawing has it.
	const here = flat(0); here[187] = 110;
	if (g.turned('b', colours[0].b[0], 5, 0, { ...life, wet: here }, false) === colours[0].b[0]) throw new Error('the bed is not read from its square');
	for (const square of [0, 31, 187, 400, 767]) need(g.squareAt(...g.pixelOf(square)), square);
}
if (clause === 'told') {
	const at = (minute, bird, deed) => ({ minute, who: bird >= 4 ? 'gardener' : bird >= 2 ? 'crow' : 'blackbird', bird: bird >= 4 ? null : bird, deed, square: 0 });
	need(g.told([]), []);
	need(g.told([at(0, 1, 'took the place'), at(0, 2, 'died'), at(480, 0, 'came'), at(480, 0, 'took a worm'), at(495, 0, 'took a worm'), at(510, 0, 'sheltered'), at(555, 0, 'left')]),
		['08:30 A blackbird went into the hedge, out of the rain.', '08:00 A blackbird took 2 worms.', '08:00 A blackbird came down.', 'One of the crows did not live through the night.', 'A new blackbird has taken the place of the old one.']);
	need(g.told([at(600, 1, 'took a worm'), at(615, 2, 'took a worm'), at(630, 1, 'fled'), at(900, 4, 'mowed'), at(900, 4, 'scythed')], 6),
		['15:00 The long grass was cut.', '15:00 The lawn was cut.', '10:30 A blackbird flew into the hedge: a crow was near.', '10:15 A crow took a worm.', '10:00 A blackbird took a worm.']);
	need(g.birdsNow({ ...life, birds: [[1, 300, 0, 0, 0], [2, -1, 0, 0, 0], [3, -2, 0, 0, 0], [4, -2, 0, 0, 1]] }), ['A blackbird is on the lawn.', 'A blackbird is in the hedge.']);
	need(g.birdOn(0, 300, false, false).length > 15 && g.birdOn(3, 300, true, true).length > g.birdOn(0, 300, false, false).length, true);
}
if (clause === 'small') {
	const at = (minute, who, deed) => ({ minute, who, bird: who === 'crow' ? 2 : null, deed, square: 0 });
	need(g.told([at(0, 'ants', 'died out'), at(0, 'aphids', 'fell'), at(870, 'ants', 'flew'), at(870, 'ants', 'flew'), at(885, 'queen ant', 'landed'), at(900, 'crow', 'took a queen')]),
		['15:00 A crow took a queen ant.', '14:45 A queen ant came down and began to dig.', '14:30 The winged ants flew.', 'Hardly an aphid is left on the elder.', 'A nest of ants has died out.']);
	need(g.told([at(915, 'ants', 'killed a queen'), at(930, 'queen ant', 'gave up'), at(945, 'queen ant', 'closed her chamber')]),
		['15:45 A queen ant closed her chamber over her.', '15:30 A queen ant stopped digging and went.', '15:15 A queen ant dug too near an old nest, and its workers killed her.']);
	need(g.antsOn(life, false), []);
	need(g.antsOn({ ...life, ants: [[300, 40, 5, 0]] }, false), []);
	const old = g.antsOn({ ...life, ants: [[300, 4000, 900, 0]] }, false), thin = g.antsOn({ ...life, ants: [[300, 4000, 900, 30]] }, false), full = g.antsOn({ ...life, ants: [[300, 4000, 900, 400]] }, true);
	need([old.length, thin.length > 4 + 2, full.length > thin.length], [4, true, true]);
	const [x, y] = g.pixelOf(700), [nestX, nestY] = g.pixelOf(300);
	for (const [across, down] of thin.slice(4)) if (across < Math.min(x, nestX) || across > Math.max(x, nestX) || down < Math.min(y, nestY) || down > Math.max(y, nestY)) throw new Error('the trail leaves its way');
	need(g.antsOn({ ...life, queens: [300] }, false).map(([across, down]) => [across, down]), [[nestX, nestY], [nestX + 1, nestY]]);
	need(g.smallNow(life), []);
	need(g.smallNow({ ...life, ants: [[300, 4000, 0, 0]], aphids: 20, ladybirds: 9 }), ['The ants are in their nests.']);
	need(g.smallNow({ ...life, ants: [[300, 4000, 900, 60], [9, 5, 1, 0]], aphids: 3560, ladybirds: 9 }), ['The ants have a trail to the elder.', 'About 4000 aphids are on the elder.', '9 ladybirds are after them.']);
	need(g.smallNow({ ...life, ants: [[300, 4000, 900, 3]], aphids: 130, ladybirds: 1 }), ['The ants are out.', 'About 150 aphids are on the elder.', 'A ladybird is after them.']);
}
console.log('PASS ' + clause);
"""


def test_jl4_only_open_ground_changes_colour():
    from PIL import Image

    said = next(line for line in run_ts(GROUND, _DRIVER, "open").splitlines() if line.startswith("OPEN "))
    length, pixels = json.loads(said[5:])
    assert length == 200 * 190 and len(pixels) > 2400
    colours = [{}, {}]
    for night, name in enumerate(("day", "night")):
        drawn = Image.open(REPO / "frontend" / "static" / "garden" / "views" / name / "plot.png").convert("RGBA")
        assert drawn.size == (200, 190)
        for x, y, kind, square in pixels:
            red, green, blue, there = drawn.getpixel((x, y))
            assert there == 255 and square is not None, (x, y)
            colours[night].setdefault(kind, {}).setdefault(f"{red:02x}{green:02x}{blue:02x}", 0)
            colours[night][kind][f"{red:02x}{green:02x}{blue:02x}"] += 1
    # The night's frame has its own animals and flowers where the day's has open grass: what the ground's colours are is most of it.
    ground = [{kind: [colour for colour, times in held.items() if times * 40 > sum(held.values())] for kind, held in one.items()} for one in colours]
    for one, held in zip(ground, colours):
        assert all(sum(held[kind][colour] for colour in one[kind]) * 10 >= 9 * sum(held[kind].values()) for kind in one), held
    run_ts(GROUND, _DRIVER, "turned", env={"OO_COLOURS": json.dumps(ground)})


def test_jl5_what_is_told_happened():
    run_ts(GROUND, _DRIVER, "told")


def test_jl7_the_small_ones_show_as_they_are(native):
    run_ts(GROUND, _DRIVER, "small")
    winter, seen = garden.look(OPENED + timedelta(days=5, hours=12)), set()
    assert winter["ants"] and all(out == 0 and trail == 0 for _, _, out, trail in winter["ants"]) and winter["aphids"] == 0
    for day in range(110, 230):
        told = garden.look(OPENED + timedelta(days=day, hours=15))
        for square, workers, out, trail in told["ants"]:
            assert 0 <= square < 768 and workers > 0 and 0 <= trail <= out <= workers * 3 // 10
        seen |= {event["deed"] for event in told["events"]} | {"trail" for nest in told["ants"] if nest[3] >= 20}
        seen |= {name for name in ("aphids", "ladybirds", "queens") if told[name]}
    assert {"flew", "landed", "aphids", "ladybirds"} <= seen, seen


def test_jl8_what_the_page_says_of_a_year_agrees_with_itself(native):
    held, cut, gone, poured = sky.common(), 0, 0, 0
    for day in range(80, 330):
        told = garden.look(OPENED + timedelta(days=day, hours=16, minutes=50))
        deeds = [event["deed"] for event in told["events"]]
        cut += "mowed" in deeds
        assert deeds.count("mowed") <= 1 and deeds.count("scythed") <= 1
        if "fell" in deeds:
            gone += 1
            assert told["aphids"] < 50, (day, told["aphids"])
        falls = held.showers(held.day(garden.FIRST_DAY + day))[64:68]
        if sum(falls) >= 12:
            poured += 1
            assert all(nest[2] == 0 for nest in told["ants"]), (day, told["ants"])
    assert cut >= 3 and gone <= 1 and poured >= 2, (cut, gone, poured)


def test_jl6_the_page_says_what_lives():
    page = read("frontend/src/routes/(app)/(use)/garden/+page.svelte")
    assert "readGardenLife().catch(() => null)" in page, "the page breaks where no engine answers"
    assert "{#if life && view.id === 'plot'}\n\t\t\t\t\t\t\t<LivingGround" in page
    said = " ".join(page.split())
    assert "the birds, the ants and the elder's aphids and ladybirds are alive, as they are now. The rest is still a summer drawing" in said
    layer = read("frontend/src/lib/components/garden/LivingGround.svelte")
    assert 'aria-hidden="true"' in layer and "pointer-events: none" in layer, "the layer takes the clicks of the drawing"
