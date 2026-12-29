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
  * JL9 -- THE TREES BEAR WHAT THE YEAR GAVE THEM: a plant opens once a year, bees are at open blossom only, no apple
    comes before the last petal; what the page says of them is what is.
  * JL6 -- THE PAGE SAYS WHAT LIVES AND WHAT ONLY STANDS THERE, and shows its summer drawing where nothing answers.
  * JL11 -- THE WILD SIDE IS TOLD AS IT IS: a flower is said in flower when a patch of it is, a visitor where it is, the
    hedgehog by night and asleep in winter; every event has its words, and what never came is never said.
  * JL12 -- THE MOON IS TONIGHT'S: dark when new, whole when full, its light on the right as it grows and on the left as
    it wanes, on the very dots of the moon the night sky was drawn with.
  * JL13 -- THE PLOT'S MOON HANGS IN ITS OWN AIR: behind no tree and over no ground whichever corner the plot is seen from,
    under the title and the weather's words, and the plot's sky has no other moon.
  * JL14 -- THE GROUND CUT OPEN IS THE ENGINE'S TOO, with its water and its warmth; the page says in words what they are,
    names all that is drawn there and nothing else, and keeps its winter drawing where no engine answers.
  * JL15 -- THE WINDOW AND THE LOW BRANCH ARE THAT GARDEN TOO: the glass is the engine's behind a frame that is cut out where
    the glass is and nowhere else, what is on the sill is found before what is behind it, and the tree is the garden's own.
    The onion is out in its bed: its door on the sill is empty.
  * JL16 -- THE ONION AND THE BEETLE ARE SAID AS THEY ARE: each turn of the onion's year has its words, never another's, and the
    beetle keeps its one name wherever it is, so that it can always be asked.
  * JL10 -- THE PICTURE IS THE ENGINE'S, pixel for pixel, its air seen through; its open ground is where the page looks for it,
    from either corner; it is drawn once a quarter of an hour, by day and by night.

Local-only. JL1 to JL3, JL10 and JL14 to JL16 need the native artefact ``scripts/build_oo_core.sh`` builds; JL4 and JL5 need Node >= 22.6.
"""
from __future__ import annotations

import json
import re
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
    "test_jl9_the_trees_bear_what_the_year_gave_them": 12.0,
    "test_jl10_the_picture_is_the_engines": 12.0,
    "test_jl11_the_wild_side_is_told_as_it_is": 12.0,
    "test_jl12_the_moon_is_tonights": 2.0,
    "test_jl14_the_ground_cut_open": 8.0,
    "test_jl16_the_onion_and_the_beetle": 12.0,
    "test_jl15_the_window_and_the_low_branch": 8.0,
    "test_jl13_the_plots_moon_hangs_in_its_own_air": 8.0,
}
GROUND = {"OO_GROUND": "frontend/src/lib/garden/ground.ts"}
OPENED = datetime(2026, 1, 1)
PATH, BED = 1, 2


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
            assert {"birds", "events", "green", "moss", "picture", "plot", "pond", "snow", "wet"} <= set(told)
            assert all(len(told[name]) == 768 for name in ("green", "moss", "pond", "snow", "wet"))
            assert all(event["minute"] <= when.hour * 60 + 15 for event in told["events"]), "it tells what is still to come"
            seen |= {event["deed"] for event in told["events"]}
        assert {"came", "left", "took a worm"} <= seen <= set(garden.DEEDS)
        night = client.get("/api/garden/life?night=true").json()
        assert night["picture"]["image"] != told["picture"]["image"] and night["birds"] == told["birds"]
        assert night["picture"]["image"].startswith("data:image/png;base64,")
        garden.reset()
        monkeypatch.setattr(engine, "_state", {"checked": True, "call": None})
        answer = client.get("/api/garden/life")
        assert answer.status_code == 503 and "not_built" in answer.json()["detail"]


_DRIVER = r"""
const g = await import(process.env.OO_GROUND);
const need = (got, want) => { if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${JSON.stringify(got)} for ${JSON.stringify(want)}`); };
const clause = process.argv[2];
const flat = (n) => Array(768).fill(n);
const life = { flowers: [], visitors: [], nest: [-1, 0, -1, 0], mushrooms: [], hedgehog: [-1, 0, 0], thrush: false, glowing: 0, saplings: [], onion: [1, 4, 65, 0], ginkgos: [], apples: [0, 0], berries: 0, blossom: 0, bees: false, leaves: [0, 0, 0], ants: [], aphids: 0, ladybirds: 0, elder: 700, queens: [], birds: [], events: [], green: flat(100), moss: flat(0), pond: flat(0), snow: flat(0), wet: flat(40), plot: { wide: 32, beds: [1, 2, 3, 187], onion: 3 } };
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
if (clause === 'trees') {
	const at = (minute, who, deed, bird = null) => ({ minute, who, bird, deed, square: 0 });
	need(g.told([at(480, 'apple flower', 'opened'), at(480, 'oak leaf', 'opened'), at(480, 'apple tree', 'lost blossom to the frost')]),
		['08:00 The night was cold enough to take some of the apple blossom.', '08:00 The apple tree has opened its first flowers.']);
	need(g.told([at(600, 'crow', 'pecked an apple', 2), at(615, 'crow', 'pecked an apple', 2), at(630, 'blackbird', 'ate berries', 0)]),
		["10:30 A blackbird ate of the elder's berries.", '10:00 A crow pecked at a fallen apple.']);
	need(g.told([at(0, 'ginkgo', 'came up')]), ['A seedling nobody planted has come up: a ginkgo.']);
	need(g.treesNow(life), []);
	need(g.treesNow({ ...life, blossom: 80 }), ['The apple tree is in flower.']);
	need(g.treesNow({ ...life, blossom: 80, bees: true, apples: [90, 0] }), ['The apple tree is in flower, and bees are at it.']);
	need(g.treesNow({ ...life, berries: 40, apples: [90, 4] }), ['Apples are coming down into the long grass.', 'There are berries on the elder.']);
	need(g.treesNow({ ...life, apples: [0, 4] }), ['The last apples lie in the long grass.']);
}
if (clause === 'wild') {
	const at = (minute, who, deed) => ({ minute, who, bird: null, deed, square: 0 });
	need(g.told([at(0, 'hedgehog', 'woke'), at(0, 'mushrooms', 'sprang up'), at(0, 'mushrooms', 'sprang up'), at(480, 'daisies', 'opened'), at(900, 'bumblebees', 'nested')]),
		['15:00 A bumblebee queen has found a hole for her nest.', '08:00 The daisies are opening in the lawn.', 'Mushrooms have come up in the night.', 'The hedgehog is awake: its winter is over.']);
	need(g.told([at(0, 'seedling', 'came up'), at(30, 'hedgehog and young', 'came'), at(45, 'hedgehog and young', 'took a worm'), at(45, 'hedgehog and young', 'took a worm')]),
		['00:45 The hedgehog and her young took 2 worms.', '00:30 The hedgehog and her young came through the hedge.', 'A young tree nobody planted has come up.']);
	need(g.told([at(500, 'song thrush', 'came'), at(515, 'song thrush', 'broke a snail'), at(530, 'song thrush', 'broke a snail')]),
		['08:35 The song thrush broke 2 snails on its stone.', '08:20 The song thrush came to its stone.']);
	need(g.told([at(500, 'nobody', 'came')]), []);
	need([g.flowersNow(life), g.wildNow(life)], [[], []]);
	const patch = (name, open) => ({ name, square: 3, open, size: 90 });
	need(g.flowersNow({ ...life, flowers: [patch('clover', 40), patch('daisies', 30), patch('daisies', 30), patch('knapweed', 5)],
		visitors: [{ name: 'clover', square: 3, by: [0, 4, 0, 1] }, { name: 'daisies', square: 4, by: [0, 1, 0, 6] }] }),
		['In flower: daisies and clover.', 'Bumblebees at the clover and hoverflies at the daisies.']);
	need(g.flowersNow({ ...life, visitors: [{ name: 'clover', square: 3, by: [1, 1, 0, 0] }, { name: 'clover', square: 9, by: [0, 1, 0, 0] }, { name: 'daisies', square: 4, by: [0, 0, 0, 1] }] }),
		['A honeybee at the clover, bumblebees at the clover and a hoverfly at the daisies.']);
	need(g.wildNow({ ...life, saplings: [{ name: 'ash' }] }), ['A young tree nobody planted: ash.']);
	need(g.wildNow({ ...life, hedgehog: [40, 3, 0], glowing: 2, mushrooms: [[5, 1, 4, 100], [6, 0, 4, 100], [7, 0, 4, 100]], saplings: [{ name: 'oak' }, { name: 'ash' }, { name: 'oak' }] }),
		['The hedgehog is out, her three young behind her.', 'Two glow-worms are lit in the grass.', 'Mushrooms are up on the logs and in the leaves.', 'Young trees nobody planted: ash and oak.']);
	need(g.wildNow({ ...life, hedgehog: [40, 0, 0], thrush: true, glowing: 1 }), ['The hedgehog is out in the grass.', 'The song thrush is at its stone.', 'A glow-worm is lit in the grass.']);
	need(g.wildNow({ ...life, hedgehog: [-1, 0, 1] }), ['The hedgehog is asleep for the winter.']);
	const lives = JSON.parse((await import('node:fs')).readFileSync(process.env.OO_LIVES, 'utf8'));
	console.log('SAID ' + JSON.stringify(lives.map((one) => [g.told(one.events, 500).length, g.flowersNow({ ...life, ...one }), g.wildNow({ ...life, ...one })])));
}
if (clause === 'moon') {
	const dark = JSON.parse(process.env.OO_DISC);
	const lit = (phase, share) => g.moonOn(phase, share).filter(([, , colour]) => colour !== '36393f');
	need(g.moonOn('full', 100).map(([x, y]) => [x, y]).sort(), dark.sort());
	need([lit('new', 3).length, lit('full', 97).length], [0, dark.length]);
	const side = (phase, share) => lit(phase, share).reduce((held, [x]) => held + Math.sign(x - 11), 0);
	for (const [phase, share] of [['waxing crescent', 12], ['first quarter', 50], ['waxing gibbous', 80]]) if (side(phase, share) <= 0) throw new Error(`${phase} is lit on the left`);
	for (const [phase, share] of [['waning crescent', 12], ['last quarter', 50], ['waning gibbous', 80]]) if (side(phase, share) >= 0) throw new Error(`${phase} is lit on the right`);
	for (const share of [10, 30, 50, 70, 90]) if (Math.abs(lit('waxing gibbous', share).length / dark.length - share / 100) > 0.05) throw new Error(`${share} is not what is lit`);
}
if (clause === 'served') {
	const { open: runs, turned } = JSON.parse(process.env.OO_PICTURE);
	const open = g.openGround(runs);
	need(open.length, g.WIDE * g.HIGH);
	const said = [];
	for (let at = 0; at < open.length; at++) if (open[at] !== '.') said.push([open[at], g.squareAt(at % g.WIDE, Math.floor(at / g.WIDE), turned)]);
	for (const square of [0, 31, 187, 400, 767]) need(g.squareAt(...g.pixelOf(square, turned), turned), square);
	console.log('SERVED ' + JSON.stringify(said));
}
if (clause === 'below') {
	const cut = { image: '', things: {}, warm: [180, 170, 160], wet: [90, 90, 95], worms: 11, nest: [4321, 1340] };
	need(g.belowNow(cut), ['The earth is moist all the way down.', 'It is 17\u00b0 at ten centimetres.', '11 earthworms live under each square metre.', 'The largest nest has about 4300 ants and 1300 young.']);
	need(g.belowNow({ ...cut, wet: [3, 14, 95], worms: 1, nest: [1, 0] }), ['The earth is dry down to forty centimetres and moist at the bottom.', 'It is 17\u00b0 at ten centimetres.', 'An earthworm lives under each square metre.', 'The largest nest has one ant.']);
	need(g.belowNow({ ...cut, wet: [130, 40, 5], warm: [-21, -4, 12], worms: 0, nest: [] }), ['The earth is soaked on top, half dry further down and dry at the bottom.', 'It is 0\u00b0 at ten centimetres.', 'The frost goes down to ten centimetres.']);
	need(g.belowNow({ ...cut, wet: [130, 90, 95], warm: [-41, -33, -12] }).slice(0, 3), ['The earth is soaked on top and moist below ten centimetres.', 'It is \u22123\u00b0 at ten centimetres.', 'The frost goes below thirty centimetres.']);
	need(g.belowNow({ ...cut, warm: [-1, 2, 12] })[2], 'The frost goes down to two centimetres.');
}
if (clause === 'cut') {
	const box = [1, 2, 3, 4], names = JSON.parse(process.env.OO_NAMES);
	need(names.filter((name) => g.thingsDrawn({ [name]: box }, 'below').length !== 1), []);
	need(g.thingsDrawn({ Gate: box, 'Ants deep': box, onion: box }, 'below').map((one) => one.name), ['The onion', 'Black garden ants']);
}
if (clause === 'glass') {
	const box = [90, 60, 120, 110], names = JSON.parse(process.env.OO_NAMES);
	need(names.filter((name) => g.thingsDrawn({ [name]: box }, 'window').length !== 4), []);
	const seen = g.thingsDrawn({ Hazel: [98, 80, 104, 90], Gate: box }, 'window');
	need(seen.map((one) => one.name), ['Its little house', 'Lavender', 'Pothos', 'Hazel']);
	need([g.thingAt(seen, 100, 85).name, g.thingAt(seen, 60, 90).name, g.thingAt(g.thingsDrawn({ Hazel: box }, 'window'), 92, 62).name], ['Lavender', 'Its little house', 'Hazel']);
	console.log('TREE ' + JSON.stringify(g.TREE.size));
}
if (clause === 'onion') {
	const said = (...onion) => g.onionNow({ ...life, onion });
	need([said(0, 0, 100, 0), said(1, 0, 65, 0), said(1, 1, 65, 0), said(1, 2, 65, 0), said(1, 9, 65, 0), said(2, 9, 80, 0), said(2, 7, 80, 1), said(2, 9, 80, 2), said(3, 9, 100, 2), said(4, 3, 100, 0)], [
		'The onion is at rest, its leaves gone.', 'The onion is putting out its first leaf.', 'The onion has one leaf.', 'The onion has two leaves.', 'The onion has nine leaves.', 'The onion is filling its bulb.',
		'The onion has a stem up, and a bud on it.', 'The onion is in flower.', "The onion's leaves are down and drying.", 'The onion is asleep for the winter.']);
	const event = (who, deed) => ({ minute: 0, who, bird: null, deed, square: 187 });
	need(g.told(['laid down its leaves', 'opened', 'put up a stem', 'went to sleep', 'woke'].map((deed) => event('onion', deed))), [
		'The onion is awake, and grows again.', 'The onion has gone to sleep for the winter.', 'The onion is putting up a stem: it will flower this year.', 'The onion is in flower.', 'The onion has laid down its leaves.']);
	need(JSON.parse(process.env.OO_DEEDS).filter((deed) => deed !== 'flew' && g.told([event('onion', deed)]).length === 1), ['opened', 'went to sleep', 'woke', 'put up a stem', 'laid down its leaves']);
	need(g.told([event('hedgehog', 'woke')]), ['The hedgehog is awake: its winter is over.']);
	const lives = JSON.parse((await import('node:fs')).readFileSync(process.env.OO_LIVES, 'utf8'));
	console.log('SAID ' + JSON.stringify(lives.map((one) => [g.told(one.events, 500), g.onionNow({ ...life, ...one })])));
}
if (clause === 'beetle') {
	const box = [1, 2, 3, 4], names = JSON.parse(process.env.OO_NAMES);
	const shown = names.map((name) => g.thingsDrawn({ [name]: box }));
	need(shown.map((one) => one.map((thing) => thing.name)), names.map(() => [g.SPEAKS]));
	need(new Set(shown.map(([one]) => one.where)).size, names.length);
	need(g.thingsDrawn({ 'Beetle below': box }, 'below').map((one) => one.name), [g.SPEAKS]);
}
if (clause === 'named') {
	const box = [1, 2, 3, 4];
	need(g.thingsDrawn({ Gate: box, Hedgehog: box, 'Apple tree': box, onion: box }).map((one) => one.name), ['The onion', 'Apple tree', 'Hedgehog']);
	need(g.thingsDrawn({}), []);
}
console.log('PASS ' + clause);
"""


def test_jl4_only_open_ground_changes_colour():
    from PIL import Image

    said = next(line for line in run_ts(GROUND, _DRIVER, "open").splitlines() if line.startswith("OPEN "))
    length, pixels = json.loads(said[5:])
    assert length == 208 * 218 and len(pixels) > 2400
    colours = [{}, {}]
    for night, name in enumerate(("day", "night")):
        drawn = Image.open(REPO / "frontend" / "static" / "garden" / "views" / name / "plot.png").convert("RGBA")
        assert drawn.size == (208, 218)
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


def test_jl9_the_trees_bear_what_the_year_gave_them(native):
    """JL9 -- THE TREES BEAR WHAT THE YEAR GAVE THEM: each plant opens once a year; bees are at open blossom only; no
    apple before the last petal, none in the grass before the tree has any; what the page says of them is what is."""
    run_ts(GROUND, _DRIVER, "trees")
    opened, blossom, before, fruit = [], 0, None, set()
    for day in range(0, 365):
        told = garden.look(OPENED + timedelta(days=day, hours=13))
        opened += [event["who"] for event in told["events"] if event["deed"] == "opened"]
        up, down = told["apples"]
        blossom += told["blossom"] > 0
        assert not told["bees"] or told["blossom"] > 0, day
        assert all(0 <= share <= 100 for share in (*told["leaves"], told["blossom"])), told["leaves"]
        if "elder ripe" not in opened:
            assert told["berries"] == 0, day
        if before is None and up:
            before = day
            assert "apple flower" in opened and any(event["deed"] == "set its apples" for event in told["events"]), day
        assert not down or before is not None, day
        fruit |= {event["deed"] for event in told["events"]} & {"pecked an apple", "ate berries"}
    wild = [name for name in opened if name in garden.FLOWERS]
    opened = [name for name in opened if name not in garden.FLOWERS]
    assert len(wild) == len(set(wild)) >= 8, wild
    assert len(opened) == len(set(opened)) == 18 and set(opened) <= set(garden.WHO), opened
    assert 8 <= blossom <= 10 and 100 < before < 160 and fruit == {"pecked an apple", "ate berries"}, (blossom, before, fruit)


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


def test_jl11_the_wild_side_is_told_as_it_is(native, tmp_path):
    names = set(garden.WHO)
    assert len(garden.FLOWERS) == 11 and len(garden.WHO) == 51 and len(garden.DEEDS) == 31
    lives, seen = [], {}
    for day in range(0, 365, 3):
        for hour in (0, 12, 23):
            when = OPENED + timedelta(days=day, hours=hour, minutes=40)
            told = garden.look(when)
            assert {event["who"] for event in told["events"]} <= names
            assert all(event["minute"] <= hour * 60 + 40 for event in told["events"]), "it tells what is still to come"
            light = 4 < hour < 18
            square, young, asleep = told["hedgehog"]
            assert square == -1 or (not light and not asleep), when
            assert square == -1 or 0 <= square < 768
            assert young in ((0, 2, 3) if 230 < day < 320 else (0,)), (when, young)
            assert not told["glowing"] or (not light and 155 < day < 225), when
            assert not told["thrush"] or light, when
            assert light or not told["visitors"], when
            open_ = {(one["name"], one["square"]) for one in told["flowers"] if one["open"] > 0}
            assert all((one["name"], one["square"]) in open_ for one in told["visitors"]), when
            assert all(0 <= one["open"] <= 100 and 0 < one["size"] <= 100 and one["name"] in garden.FLOWERS for one in told["flowers"]), when
            for name in ("hedgehog", "glowing", "visitors", "mushrooms", "saplings"):
                seen[name] = seen.get(name, 0) + bool(told[name] if name != "hedgehog" else square >= 0)
            lives.append({key: told[key] for key in ("flowers", "visitors", "nest", "mushrooms", "hedgehog", "thrush", "glowing", "saplings")}
                         | {"events": [one for one in told["events"] if one["who"] in garden.WHO[garden.WHO.index("snowdrops"):]]})
    assert all(seen.values()), seen
    (tmp_path / "lives.json").write_text(json.dumps(lives), encoding="utf-8")
    said = json.loads(next(line for line in run_ts(GROUND, _DRIVER, "wild", env={"OO_LIVES": str(tmp_path / "lives.json")}).splitlines()
                           if line.startswith("SAID "))[5:])
    for one, (lines, flowers, wild) in zip(lives, said):
        # A run of one deed is one line, and only a leaving goes unsaid.
        assert bool(lines) == any(event["deed"] != "left" for event in one["events"]), one["events"]
        assert not flowers or any(patch["open"] >= 15 for patch in one["flowers"])
        assert any("asleep" in line for line in wild) == bool(one["hedgehog"][2] and one["hedgehog"][0] < 0)


def test_jl12_the_moon_is_tonights():
    from PIL import Image

    held = Image.open(REPO / "frontend" / "static" / "garden" / "views" / "night" / "sky_full.png").convert("RGBA")
    assert held.width == 571
    disc = [[x, y] for x in range(23) for y in range(23) if held.getpixel((185 + x, 73 + y))[3] == 255]
    around = [(x, y) for x in range(180, 213) for y in range(68, 101) if held.getpixel((x, y))[3] == 255]
    assert len(disc) == len(around) == 377, "the moon is not all of the sky's"
    run_ts({"OO_GROUND": "frontend/src/lib/garden/moon.ts"}, _DRIVER, "moon", env={"OO_DISC": json.dumps(disc)})
    page = read("frontend/src/routes/(app)/(use)/garden/+page.svelte")
    over = " ".join(page.split())
    assert ("{#if $darkMode && sky && view.sky === 'sky_full'} <TrueMoon phase={sky.moon} lit={sky.lit} scale={skyScale} top={MOON.top * skyScale} "
            "right={(MOON.sky - MOON.left - MOON.wide) * skyScale} />") in over


def test_jl13_the_plots_moon_hangs_in_its_own_air(native):
    from PIL import Image

    held = dict(re.findall(r"(left|top): (\d+)", read("frontend/src/lib/garden/moon.ts").split("PLOT_MOON = {")[1].split("}")[0]))
    left, top = int(held["left"]), int(held["top"])
    corners = set()
    for seed in range(1, 25):
        who = {"seed": bytes([seed] * 32).hex(), "id": bytes([seed] * 16).hex()}
        # In full leaf, when the wood is at its widest.
        state = engine.ask("open", day=garden.FIRST_DAY + 180, **who)["state"]
        drawn = engine.ask("picture", state=state, quarter=92, night=True, **who)
        pixels = bytes.fromhex(drawn["pixels"])
        for y in range(top, top + 12):
            for x in range(left, left + 12):
                assert pixels[y * 208 + (207 - x if drawn["turned"] else x)] == 0, (seed, x, y)
        corners.add(drawn["turned"])
    assert corners == {False, True}
    # The drawing stands 48 over the foot of a window that holds it whole; the weather's words end 270 down, on two lines.
    for tall in range(600, 1400):
        scale = min(5, max(2, (tall - 48) // 218))
        assert tall - 48 - (218 - top) * scale >= 270 or tall < 640, tall
    sky_ = Image.open(REPO / "frontend" / "static" / "garden" / "views" / "night" / "sky_stars.png").convert("RGBA")
    solid = [[sky_.getpixel((x, y))[3] == 255 for x in range(sky_.width)] for y in range(sky_.height)]
    assert sky_.size == (571, 375) and not any(all(row[x:x + 5]) for row in solid for x in range(sky_.width) if len(row[x:x + 5]) == 5), "another moon"
    page = " ".join(read("frontend/src/routes/(app)/(use)/garden/+page.svelte").split())
    assert ("{#if $darkMode && sky && view.id === 'plot'} <TrueMoon phase={sky.moon} lit={sky.lit} scale={moonScale} "
            "top={PLOT_MOON.top * scale} left={moonLeft} />") in page


def test_jl10_the_picture_is_the_engines(native, monkeypatch):
    import base64
    import io

    from PIL import Image

    from opti_oignon.hortus import drawing

    corners = set()
    for seed in range(1, 5):
        monkeypatch.setattr(sky, "COMMON_SEED", bytes([seed]) * 32)
        garden.reset()
        when = OPENED + timedelta(days=150, hours=11)
        state = garden._until(when.toordinal() - garden.EPOCH)
        for night in (False, True):
            told = garden.picture(when, night)
            asked = engine.ask("picture", state=state, quarter=44, night=night, **garden._of())
            image = Image.open(io.BytesIO(base64.b64decode(told["image"].split(",")[1]))).convert("RGBA")
            assert image.size == (208, 218) and told["turned"] == asked["turned"]
            pixels = bytes.fromhex(asked["pixels"])
            want = [(*asked["palette"][key].to_bytes(3, "big"), 0 if key == 0 else 255) for key in pixels]
            assert list(image.getdata()) == want, (seed, night)
        corners.add(told["turned"])
        plot = garden.plot()
        said = next(line for line in run_ts(GROUND, _DRIVER, "served", env={"OO_PICTURE": json.dumps(told)}).splitlines()
                    if line.startswith("SERVED "))
        right, there = 0, json.loads(said[7:])
        for kind, square in there:
            assert square is not None
            right += {"p": plot["kind"][square] == PATH, "b": plot["kind"][square] == BED}.get(kind, plot["kind"][square] not in (PATH, BED))
        assert len(there) > 2000 and right * 12 > 11 * len(there), (seed, right, len(there))
    assert corners == {False, True}
    # Drawn once a quarter, by day and by night; a visit to another hour draws again.
    drawing.reset()
    drawn, ask = [], engine.ask
    monkeypatch.setattr(engine, "ask", lambda op, **said: (drawn.append(op), ask(op, **said))[1])
    for minute, night in ((0, False), (9, False), (0, True), (3, False), (16, False)):
        garden.picture(when + timedelta(minutes=minute), night)
    assert drawn.count("picture") == 3, drawn
    for bad in ((b"abc", 2, [1]), (b"ab", 2, [])):
        with pytest.raises(ValueError):
            drawing.png(*bad)


def test_jl14_the_ground_cut_open(native, monkeypatch):
    import base64
    import io

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image

    from opti_oignon.api import routes_garden as routes

    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes._get_current_user] = lambda: {"id": 1}
    known = re.search(r"pub const NAMES: \[&str; \d+\] = \[(.*?)\];", read("rust/hortus_view/src/below.rs"), re.S).group(1)
    known = {*re.findall(r'"([^"]+)"', known), "onion"}
    with TestClient(app) as client:
        for day, night in ((20, False), (174, False), (278, True)):
            when = OPENED + timedelta(days=day, hours=22 if night else 11)
            monkeypatch.setattr(routes, "_now", lambda when=when: when)
            told = client.get(f"/api/garden/life?night={str(night).lower()}").json()["below"]
            state = garden._until(when.toordinal() - garden.EPOCH)
            asked = engine.ask("section", state=state, quarter=when.hour * 4, night=night, **garden._of())
            image = Image.open(io.BytesIO(base64.b64decode(told["image"].split(",")[1]))).convert("RGBA")
            assert image.size == (428, 375) and set(told) == {"image", "things", "warm", "wet", "worms", "nest"}
            want = [(*asked["palette"][key].to_bytes(3, "big"), 0 if key == 0 else 255) for key in bytes.fromhex(asked["pixels"])]
            assert list(image.getdata()) == want, day
            assert (told["warm"], told["wet"]) == (asked["warm"], asked["wet"])
            assert "onion" in told["things"] and set(told["things"]) <= known
    run_ts(GROUND, _DRIVER, "below")
    run_ts({"OO_GROUND": "frontend/src/lib/garden/views.ts"}, _DRIVER, "cut", env={"OO_NAMES": json.dumps(sorted(known))})
    page = " ".join(read("frontend/src/routes/(app)/(use)/garden/+page.svelte").split())
    assert "$: below = view.id === 'below' && life ? life.below : null;" in page
    assert "below || glass ? thingsDrawn((below ?? glass)?.things ?? {}, view.id) : thingsOf(view, $darkMode)" in page
    assert "{#each belowNow(below) as line}" in page and "{:else if below} The fence and the ivy on it are still a drawing." in page


def test_jl15_the_window_and_the_low_branch(native):
    import base64
    import io

    from PIL import Image

    known = set()
    for day, night in ((20, False), (174, False), (200, True), (278, True)):
        when = OPENED + timedelta(days=day, hours=22 if night else 11)
        state = garden._until(when.toordinal() - garden.EPOCH)
        for what, told, size in (("window", garden.window(when, night), (200, 150)), ("tree", garden.tree(when, night), (228, 190))):
            asked = engine.ask(what, state=state, quarter=when.hour * 4, night=night, **garden._of())
            image = Image.open(io.BytesIO(base64.b64decode(told["image"].split(",")[1]))).convert("RGBA")
            assert image.size == size and set(told) == {"image", "things"}
            want = [(*asked["palette"][key].to_bytes(3, "big"), 0 if key == 0 else 255) for key in bytes.fromhex(asked["pixels"])]
            assert list(image.getdata()) == want, (what, day)
            if what == "window":
                known |= set(told["things"])
                glass = image.getchannel("A")
    # The frame is open on the glass alone: nothing of the page is seen through it, and no old garden is left in it.
    for part in ("day", "night"):
        with Image.open(REPO / f"frontend/static/garden/frame/{part}.png") as held, Image.open(REPO / f"frontend/static/garden/views/{part}/window.png") as still:
            frame, still = held.convert("RGBA"), still.convert("RGBA")
        assert frame.size == still.size == glass.size
        opened = left = 0
        for at, (ours, was, behind) in enumerate(zip(frame.getdata(), still.getdata(), glass.getdata())):
            # The onion is out in its bed: its door on the sill is empty.
            door = 51 <= at % 200 < 68 and 79 <= at // 200 < 104 and ours[3] == 255
            assert ours == was or (ours[3] == 0 and behind == 255) or door, at
            opened += ours[3] == 0 and was[3] > 0
            left += ours != was and ours[3] == 255
        assert 9000 < opened < 10500 and left == 198, (opened, left)
    assert {"Apple tree", "Elder", "Daisies"} <= known
    said = run_ts({"OO_GROUND": "frontend/src/lib/garden/views.ts"}, _DRIVER, "glass", env={"OO_NAMES": json.dumps(sorted(known))})
    assert "TREE [228,190]" in said
    page = " ".join(read("frontend/src/routes/(app)/(use)/garden/+page.svelte").split())
    assert "$: glass = view.id === 'window' && life ? life.window : null;" in page
    assert "$: tree = view.id === 'branch' && life ? life.tree : null;" in page
    assert """{#if glass} <img class="oo-garden-frame" src="/garden/frame/{dark ? 'night' : 'day'}.png" alt="" draggable="false" /> {/if}""" in page
    assert "The room is still a drawing; the garden is not." in page and "The branch says nothing yet: the tree is as it is in the garden." in page


def test_jl16_the_onion_and_the_beetle(native, tmp_path):
    seen, kept = {}, []
    for day in range(0, 560, 7):
        told = garden.look(OPENED + timedelta(days=day, hours=11))
        phase, leaves, bulb, flowers = told["onion"]
        assert 0 <= phase <= 4 and 0 <= leaves <= 9 and 20 <= bulb <= 100 and 0 <= flowers <= 2, (day, told["onion"])
        seen[phase, flowers] = day
        kept.append({"onion": told["onion"], "events": told["events"]})
    assert {phase for phase, _ in seen} == {0, 1, 2, 3, 4}, seen
    lives = tmp_path / "lives.json"
    lives.write_text(json.dumps(kept), encoding="utf-8")
    said = next(line for line in run_ts(GROUND, _DRIVER, "onion", env={"OO_LIVES": str(lives), "OO_DEEDS": json.dumps(garden.DEEDS)}).splitlines() if line.startswith("SAID "))
    said = json.loads(said[5:])
    assert {0, 1, 2} == {flowers for _, flowers in seen}, seen
    assert len({now for _, now in said}) >= 9, "the onion is always at the same"
    names = re.search(r"pub const NAMES: \[&str; \d+\] = \[(.*?)\];", read("rust/hortus_view/src/scene.rs"), re.S).group(1)
    names = [name for name in re.findall(r'"([^"]+)"', names) if name.startswith("Beetle")]
    assert len(names) == 4, names
    run_ts({"OO_GROUND": "frontend/src/lib/garden/views.ts"}, _DRIVER, "beetle", env={"OO_NAMES": json.dumps(names)})
    page = read("frontend/src/routes/(app)/(use)/garden/+page.svelte")
    assert "$: today = life ? [onionNow(life), ...birdsNow(life)," in page


def test_jl6_the_page_says_what_lives():
    page = read("frontend/src/routes/(app)/(use)/garden/+page.svelte")
    assert "readGardenLife(night).catch(() => null)" in page, "the page breaks where no engine answers"
    assert "$: alive = view.id === 'plot' ? life : null;" in page
    assert "$: source = (alive?.picture ?? below ?? glass ?? tree)?.image ?? drawingSource(view.id, $darkMode);" in page, "no drawing where nothing answers"
    assert '{#if alive} <LivingGround life={alive} {source} night={dark} {scale} />' in " ".join(page.split())
    said = " ".join(page.split())
    assert "{#if alive} The beetle only passes through: nothing in the garden meets it." in said
    layer = read("frontend/src/lib/components/garden/LivingGround.svelte")
    assert 'aria-hidden="true"' in layer and "pointer-events: none" in layer, "the layer takes the clicks of the drawing"
    run_ts({"OO_GROUND": "frontend/src/lib/garden/views.ts"}, _DRIVER, "named")
