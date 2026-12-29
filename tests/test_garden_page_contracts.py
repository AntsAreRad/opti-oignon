"""The garden's page: four drawings of a garden that does not live yet, and says so.

  * GP1 -- EACH VIEW HAS ITS DRAWINGS, by day and by night, of the size the page counts in, and each name stands on
    something drawn there; the low branch's signs have theirs.
  * GP2 -- A NAME IS FOUND WHERE IT IS DRAWN: the smallest thing under the pointer, nothing beside it; a drawing is
    shown at whole dots of the screen, never past its size nor under one.
  * GP3 -- NOTHING IS TOLD AS IF IT HAD HAPPENED: no hour, no day but the first to come, no verb of a life, and the
    page says it is a drawing.
  * GP4 -- THE PAGE HAS NO BAND: its title and its views on the ground, a sky by night only and never in the room, its
    view in the address, and its names reached by the keys.
  * GP5 -- THE MENU HOLDS IT, and lets go of it when the componion is put away.
  * GP6 -- NO RIM AROUND A DRAWING BY NIGHT: nothing of the old rim in a file, nothing the page draws around one, and
    the black beasts and seeds still seen on the ground.
  * GP7 -- A PICTURE DRAWN AGAIN STOPS NO GUARD: the comment guard counts it apart; a text under a picture's name, on
    either side, still fails it.

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts, ssr  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BUDGET_S = {
    "test_gp6_no_rim_around_a_drawing_by_night": 8.0,
    "test_gp7_a_picture_drawn_again_stops_no_guard": 4.0,
    "test_gp1_each_view_has_its_drawings": 6.0,
    "test_gp2_a_name_is_found_where_it_is_drawn": 4.0,
    "test_gp3_nothing_is_told_as_if_it_had_happened": 4.0,
    "test_gp4_the_page_has_no_band": 12.0,
    "test_gp5_the_menu_holds_it": 12.0,
}
_VIEWS = "frontend/src/lib/garden/views.ts"
_PAGE = "frontend/src/routes/(app)/(use)/garden/+page.svelte"
_DRIVER = r"""
const g = await import(process.env.OO_VIEWS);
const clause = process.argv[2];
const need = (held, said) => { if (!held) throw new Error(said); };
if (clause === 'told') console.log('TOLD ' + JSON.stringify({ views: g.VIEWS, signs: g.SIGNS }));
if (clause === 'found') {
	const below = g.viewOf('below');
	const at = (x, y, night = false) => g.thingAt(g.thingsOf(below, night), x, y)?.name ?? null;
	need(at(110, 150) === 'Robin' && at(110, 150, true) === 'Apple tree', 'the bird before its tree, and gone at night');
	need(at(212, 240) === 'The onion' && at(275, 340) === 'Earthworm' && at(420, 10) === null, 'each in its place');
	const things = [{ name: 'a', where: '', box: [0, 0, 2, 2] }];
	need(g.thingAt(things, 1.9, 0)?.name === 'a' && !g.thingAt(things, 2, 0) && !g.thingAt(things, 0, 2), 'to its edge');
	need(g.viewOf(null).id === 'plot' && g.viewOf('nowhere').id === 'plot', 'the plot when none is named');
	for (const view of g.VIEWS) {
		for (const dots of [1, 1.25, 2, 3]) for (let room = 0; room < 1200; room += 37) {
			const scale = g.scaleIn(view, room, dots);
			need(scale >= 1 && scale <= view.scale, `${view.id} ${room} ${scale}`);
			need(scale === 1 || Math.abs(scale * dots - Math.round(scale * dots)) < 1e-9, `whole dots: ${scale} at ${dots}`);
			need(scale === 1 || view.size[0] * scale <= room + 1e-6, `${view.id} is wider than ${room}`);
		}
		need(g.scaleIn(view, 1200) === view.scale, `${view.id} at its size`);
	}
	need(g.scaleIn(g.viewOf('plot'), 350, 2) === 1.5, 'a dense screen has steps between');
	need(g.scaleIn(g.viewOf('plot'), 350, 0) === 1, 'a screen that does not say');
}
console.log(`PASS ${clause}`);
"""


@pytest.fixture(scope="module")
def told():
    said = run_ts({"OO_VIEWS": _VIEWS}, _DRIVER, "told")
    return json.loads(re.search(r"^TOLD (.*)$", said, re.M).group(1))


def _drawing(part, name):
    from PIL import Image

    with Image.open(REPO / f"frontend/static/garden/views/{part}/{name}.png") as image:
        return image.convert("RGBA")


def test_gp1_each_view_has_its_drawings(told):
    assert [one["id"] for one in told["views"]] == ["plot", "window", "below", "branch"]
    named = set()
    for view in told["views"]:
        drawn = {part: _drawing(part, view["id"]) for part in ("day", "night")}
        assert drawn["day"].tobytes() != drawn["night"].tobytes(), "the night has its own"
        for part, image in drawn.items():
            assert list(image.size) == view["size"], (part, view["id"])
            alpha = image.getchannel("A")
            assert set(alpha.getdata()) == {0, 255}, "the page's ground shows"
            names = [one["name"] for one in view[part]]
            assert len(set(names)) == len(names), names
            for one in view[part]:
                left, top, right, bottom = one["box"]
                assert 0 <= left < right <= image.width and 0 <= top < bottom <= image.height, one
                held = list(alpha.crop((left, top, right, bottom)).getdata())
                assert sum(1 for dot in held if dot) >= 0.2 * len(held), (part, view["id"], one["name"], "stands on nothing")
        named.add(view["id"])
        if view["sky"]:
            assert _drawing("night", view["sky"]).size == (571, 375)
            named.add(view["sky"])
    for sign in told["signs"]:
        assert _drawing("day", sign["drawing"]).size == _drawing("night", sign["drawing"]).size == (62, 54)
        named.add(sign["drawing"])
    kept = {one.stem for one in (REPO / "frontend/static/garden/views").glob("*/*.png")}
    assert kept == named, "a drawing no page shows"


def test_gp2_a_name_is_found_where_it_is_drawn():
    run_ts({"OO_VIEWS": _VIEWS}, _DRIVER, "found")


def test_gp3_nothing_is_told_as_if_it_had_happened(told):
    words = [view["said"] for view in told["views"]]
    words += [f"{one['name']} {one['where']}" for view in told["views"] for part in ("day", "night") for one in view[part]]
    page = read(_PAGE).split("</script>", 1)[1].split("<style>", 1)[0]
    page = re.sub(r"<!--.*?-->", " ", page, flags=re.S)
    for said in [*words, *re.findall(r">([^<>{}]+)<", page)]:
        assert not re.search(r"\d{1,2}[:.]\d\d|\bday (?!1\b)\d|\b(sang|came|ate|grew|opened|slept|sleeps|sings|awake)\b", said, re.I), said
    assert "before day 1" in page
    assert re.search(r"A drawing for now\. .*nothing here has happened yet\.", " ".join(page.split()))


def _shown(name, address="", night=False):
    path = f"frontend/src/lib/components/sheet/__contract_garden_{name}.svelte"
    ssr().plant(path, (
        "<script>\n\timport Page from '../../../routes/(app)/(use)/garden/+page.svelte';\n"
        "\timport { darkMode } from '$lib/stores/ui';\n"
        f"\tglobalThis.__ooPath = '/garden{address}';\n\tdarkMode.set({'true' if night else 'false'});\n</script>\n"
        "<Page />\n{(globalThis.__ooPath = undefined, '')}\n"))
    return ssr().render(path, {}).html


def test_gp4_the_page_has_no_band():
    day, night = _shown("Day", "?view=below"), _shown("Night", "?view=below", night=True)
    assert "/garden/views/day/below.png" in day and "sky" not in day.replace("oo-garden-sky", ""), "no sky by day"
    assert "/garden/views/night/below.png" in night and "/garden/views/night/sky_full.png" in night
    assert "sky_" not in _shown("Room", "?view=window", night=True), "the room has no sky"
    assert "/garden/views/day/plot.png" in _shown("Plot")
    for html in (day, night):
        assert "<header" not in html and html.index("<h1") < html.index('role="tablist"') < html.index("below.png")
    assert re.search(r'<button[^>]*aria-pressed="false"[^>]*>\s*<span[^>]*>Robin</span>', day), "reached by the keys"
    assert "Robin" not in night, "it is not drawn at night"
    branch = _shown("Branch", "?view=branch")
    assert "What it will say" in branch and "It hangs lower" in branch and "aria-pressed" not in branch
    page = read(_PAGE)
    assert "$: view = viewOf($page.url.searchParams.get('view'));" in page and "replaceState: true" in page
    assert "on:focus={() => (over = thing)}" in page and "on:blur={() => (over = null)}" in page


def test_gp5_the_menu_holds_it():
    table = read("frontend/src/lib/nav/destinations.ts")
    assert re.search(r"id: 'componion', label: 'Garden', href: '/garden',.*ready: true", table)
    for path in ("routes/+layout", "lib/components/layout/AppShell", "lib/components/layout/Sidebar",
                 "lib/components/palette/CommandPalette"):
        assert "visibleDestinations(DESTINATIONS, { componion: $componionShown })" in read(f"frontend/src/{path}.svelte"), path
    said = "The little onion on Home and on the message field, and its garden."
    assert said in read("frontend/src/lib/settings/catalog.ts")
    assert said in read("frontend/src/lib/components/settings/sections/AppearanceSection.svelte")


def test_gp6_no_rim_around_a_drawing_by_night():
    from PIL import Image

    static, rim, ground, seen = REPO / "frontend/static/garden", (131, 119, 111), 42, 0
    for path in (*(static / "night").glob("*.png"), *(static / "views/night").glob("*.png")):
        day = Path(str(path).replace("/night/", "/day/"))
        if not day.exists():
            continue
        with Image.open(path) as one, Image.open(day) as other:
            night, light = one.convert("RGBA"), other.convert("RGBA")
        pairs = list(zip(night.getdata(), light.getdata(), strict=True))
        assert not [a for a, b in pairs if a[:3] == rim and a[3] and b[:3] != rim], path.name
        seen += 1
        if path.stem in ("ants", "beetle", "s_beetle", "seeds"):
            drawn = [max(a[:3]) for a, _ in pairs if a[3]]
            assert sum(tone > ground + 25 for tone in drawn) > 0.8 * len(drawn), (path.name, "sinks into the ground")
    assert seen >= 48
    drawing = read("frontend/src/lib/components/sheet/Sprite.svelte")
    assert not re.search(r"filter|shadow|outline|border", drawing[drawing.index("<style>"):]), "a rim drawn by the page"


def test_gp7_a_picture_drawn_again_stops_no_guard():
    import test_comment_only_guard_contracts as comments

    picture, name = b"\x89PNG\r\n\x1a\n\xff", "frontend/static/one.png"
    guard, restore = comments._load()
    try:
        rc, out = comments._git_run(guard, {name: picture + b"1"}, {name: picture + b"2"})
        assert rc == 0 and "1 picture(s) redrawn, not compared" in out and "0 changed file(s) compared" in out, out
        rc, out = comments._git_run(guard, {name: picture}, {name: b"caf\xe9"})
        assert rc == 1, out
        rc, out = comments._git_run(guard, {name: b"a word"}, {name: picture})
        assert rc == 1 and name in out, out
    finally:
        restore()
