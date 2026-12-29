"""The garden's page on a screen of any height: the drawing stands at its foot, and no word crosses a window.

  * GM1 -- A TALLER PAGE SHOWS A LARGER DRAWING, a quarter more at most, only where it holds all of it, and in whole dots
    of the screen; a page that says no height changes nothing.
  * GM2 -- THE VIEW TAKES THE PAGE'S HEIGHT, by a grid: the sheet's own rule keeps a tab's blocks from growing. A
    window's title stands over it, in the flow of the page, and the night's sky stays behind the words.
  * GM3 -- THE MOON CROSSES NO WORD: on a wide page it hangs under the title; on one column it is past the edge.
  * GM4 -- THE DRAWING STAYS IN VIEW while a long list is read beside it: it keeps to the foot of the window, and nothing
    between it and what scrolls makes a window of its own. The weather's words stand under the title.
  * GM5 -- THE PLOT IS SEEN WHOLE: in any window that can hold it at twice its size the drawing is no taller than the window,
    and no smaller than it need be; the other views keep the sizes GM1 gave them.
  * GM6 -- THE VIEWS STAND CLEAR OF THE TREES: their buttons are in a bubble of the page's own colour, over the drawing.

  * GM7 -- THE BEETLE SPEAKS WHEN IT IS ASKED: its line comes at the foot of the plot once the beetle is chosen, in the
    drawing or in the list, and nowhere before; there is no band of words under the views, and what is still only a drawing
    says so beside it. The beetle, six dots high, is pointed at as if it had twelve.
  * GM8 -- THE STARS GO DOWN TO THE FOOT OF THE PAGE AND THE SKY DOES NOT: the sheets hold stars alone, the same in both, in
    every part of their height. No star is seen through the earth, and none stands among the words of the title and weather.
  * GM9 -- THE NIGHT'S SKY GOES DOT BY DOT, ALONG A SOFT ARC: whole at the top, nothing at its end, higher over the garden than
    at the sides, uneven, and the same each time.
  * GM10 -- THE LIGHT PAGE'S GARDEN STANDS ON CHARCOAL, in each view that has a sky by night, with stars and no moon in it, its
    words of the page's own ground; the room has none. No drawing keeps the pale rim that parted it from paper. The lists, the
    names and the views stand in bubbles of the page's ground. (With what GP4 held of the page beside its bare sky by day.)

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts, ssr  # noqa: E402
from _isolation import REPO  # noqa: E402

BUDGET_S = {
    "test_gm1_a_taller_page_shows_a_larger_drawing": 4.0,
    "test_gm5_the_plot_is_seen_whole": 4.0,
    "test_gm6_the_views_stand_clear_of_the_trees": 1.0,
    "test_gm7_the_beetle_speaks_when_it_is_asked": 4.0,
    "test_gm8_the_stars_go_down_to_the_foot": 3.0,
    "test_gm9_the_sky_goes_dot_by_dot": 6.0,
    "test_gm10_the_light_page_has_a_sky_too": 14.0,
    "test_gm2_the_view_takes_the_pages_height": 1.0,
    "test_gm3_the_moon_crosses_no_word[sky_crescent]": 2.0,
    "test_gm4_the_drawing_stays_in_view": 1.0,
    "test_gm3_the_moon_crosses_no_word[sky_full]": 2.0,
}
_DRIVER = r"""
const g = await import(process.env.OO_VIEWS);
const need = (held, said) => { if (!held) throw new Error(said); };
for (const view of g.VIEWS) for (const dots of [1, 1.25, 1.5, 2]) for (let tall = 0; tall < 2200; tall += 41) {
	const scale = g.scaleIn(view, 4000, dots, tall), base = g.scaleIn(view, 4000, dots);
	need(scale >= base && scale <= view.scale * 1.25 + 1e-9, `${view.id} ${tall} ${scale}`);
	need(Math.abs(scale * dots - Math.round(scale * dots)) < 1e-9, `whole dots ${scale}`);
	need(scale === base || view.size[1] * scale <= tall - 80, `${view.id} is taller than ${tall}`);
	need(g.scaleIn(view, 700, dots, tall) * view.size[0] <= 700 + 1e-6, `${view.id} is wider than its room`);
}
const at = (id, tall) => g.scaleIn(g.viewOf(id), 1476, 1, tall);
need(at('window', 1064) === 5 && at('plot', 1064) === 5 && at('below', 1064) === 2, 'a large screen');
need(at('window', 950) === 4 && at('window', 0) === 4, "the title's place is counted");
console.log('PASS ' + process.argv[2]);
"""
# What gm1 held for the three other views, and the plot whole in any window it can be whole in.
_WHOLE = r"""
const g = await import(process.env.OO_VIEWS);
const need = (held, said) => { if (!held) throw new Error(said); };
for (const view of g.VIEWS) for (const dots of [1, 1.25, 1.5, 2]) for (let tall = 0; tall < 2200; tall += 41) {
	const scale = g.scaleIn(view, 4000, dots, tall), base = g.scaleIn(view, 4000, dots);
	need(scale <= view.scale * 1.25 + 1e-9 && scale >= (view.id === 'plot' ? Math.floor(2 * dots) / dots : base), `${view.id} ${tall} ${scale}`);
	need(Math.abs(scale * dots - Math.round(scale * dots)) < 1e-9, `whole dots ${scale}`);
	need(scale <= base || view.size[1] * scale <= tall - 80, `${view.id} is taller than ${tall}`);
	need(g.scaleIn(view, 700, dots, tall) * view.size[0] <= 700 + 1e-6, `${view.id} is wider than its room`);
	if (view.id !== 'plot' || tall < 2 * view.size[1] + 48) continue;
	need(view.size[1] * scale <= tall - 48, `the plot is cut, or on the beetle's words, in a window of ${tall}`);
	need(scale === base || scale > base || (scale + 1 / dots) * view.size[1] > tall - 48, `smaller than it need be: ${scale} in ${tall}`);
}
const at = (id, tall, dots = 1) => g.scaleIn(g.viewOf(id), 1476, dots, tall);
need(at('window', 1064) === 5 && at('plot', 1180) === 5 && at('plot', 1064) === 4 && at('below', 1064) === 2, 'a large screen');
need(at('window', 950) === 4 && at('window', 0) === 4, "the title's place is counted");
need(at('plot', 814) === 3 && at('plot', 814, 2) === 3.5 && at('plot', 0) === 4, 'a low window');
console.log('PASS ' + process.argv[2]);
"""


def test_gm1_a_taller_page_shows_a_larger_drawing():
    run_ts({"OO_VIEWS": "frontend/src/lib/garden/views.ts"}, _DRIVER, "larger")


def test_gm5_the_plot_is_seen_whole():
    run_ts({"OO_VIEWS": "frontend/src/lib/garden/views.ts"}, _WHOLE, "whole")


def test_gm6_the_views_stand_clear_of_the_trees():
    page = read("frontend/src/routes/(app)/(use)/garden/+page.svelte")
    wide = page[page.index("@container (min-width: 1040px)"):]
    views = re.search(r"\.oo-garden :global\(\.oo-tablist\) \{([^{}]*)\}", wide).group(1)
    assert "background-color: var(--oo-bg-surface);" in views and "clip-path: inset(0 round 99px);" in views
    assert page.count("clip-path: inset(0 round ") == 5 and "border-radius" not in page, "a pale line by night"
    # The bubble is the page's own ground, and over the drawing.
    assert "z-index: 1;" in views and re.search(r"padding: \dpx;", views)
    assert "background-color: var(--oo-bg-surface);" in read("frontend/src/lib/components/layout/AppShell.svelte").split(".oo-sheet {")[1].split("}")[0]
    # Where the page is paper, the bubble is that paper, by day, by night and in high contrast.
    rules = dict(re.findall(r"\n(:root[^{}]+?) \{([^{}]*)\}", read("frontend/src/styles/style-sheet.css")))
    of = " .oo-shell[data-phone='false'] .oo-garden :is(.oo-tablist, .oo-garden-side, .oo-garden-voice p, .oo-garden-name)"
    for theme in ("[data-oo-theme]", "[data-oo-theme='night']", "[data-oo-theme='high-contrast']"):
        ground, bubble = (rules[f":root[data-oo-style='sheet']{theme}{which}"].split() for which in (" .oo-shell", of))
        assert set(ground) <= set(bubble), theme
    assert "background-color: var(--oo-bg-base);" in rules[f":root[data-oo-style='sheet'][data-oo-theme]{of}"]
    assert "background-color: var(--oo-bg-base);" in read("frontend/src/lib/components/layout/AppShell.svelte").split(".oo-shell {")[1].split("}")[0]


_POINT = r"""
const g = await import(process.env.OO_VIEWS);
const need = (held, said) => { if (!held) throw new Error(said); };
for (const night of [false, true]) {
	const things = g.thingsOf(g.viewOf('plot'), night), beetle = things.find((one) => one.name === g.SPEAKS);
	need(beetle, 'nobody says the line of the day');
	const [left, top, right, bottom] = beetle.box, middle = (left + right) / 2;
	for (const y of [top - 2, top, bottom - 1, bottom + 2]) need(g.thingAt(things, middle, y) === beetle, `missed at ${y}`);
	need(g.thingAt(things, middle, top - 5) !== beetle && g.thingAt(things, middle, bottom + 5) !== beetle, 'everywhere is the beetle');
}
need(g.thingsDrawn({ Beetle: [1, 1, 15, 7] })[0].name === g.SPEAKS, 'the engine names another');
console.log('PASS ' + process.argv[2]);
"""


def test_gm7_the_beetle_speaks_when_it_is_asked():
    run_ts({"OO_VIEWS": "frontend/src/lib/garden/views.ts"}, _POINT, "point")
    page = read("frontend/src/routes/(app)/(use)/garden/+page.svelte")
    flat = " ".join(page.split())
    assert "<footer" not in page and page.count("sky.line") == 2, "said somewhere else too"
    voice = flat.split('<div class="oo-garden-voice" role="status"', 1)[1].split("</div>", 1)[0]
    assert "{#if sky && chosen?.name === SPEAKS}" in voice and "{#if sky.line}<q>{sky.line}</q>{:else}" in voice
    # Once it speaks, its name leaves the drawing, and it speaks on the plot alone; the words come through a veil of dots, and stay when it has passed.
    assert "{#if named && !(view.id === 'plot' && chosen === named && named.name === SPEAKS)}" in page
    assert "mask-image: url('/garden/veil.png');" in page and "\n\t\t\tmask-position: 0 0;\n\t\t\topacity: 1;" in page
    side = flat.split('<p class="oo-garden-note">', 1)[1].split("</p>", 1)[0]
    assert "The beetle only passes through: nothing in the garden meets it." in side and "{said} A drawing for now." in side
    style = page[page.index("<style>"):]
    assert "animation: oo-garden-rises" in style and "@keyframes oo-garden-rises" in style
    wide = style.split("@container (min-width: 1040px)")[1]
    assert re.search(r"\.oo-garden\[data-view='plot'\] \.oo-garden-keep \{\s*bottom: 48px;", wide), "the words are on the drawing"
    # The sheet's rule gives a tab's blocks the height of what they hold: only a least height keeps the place of words unsaid.
    assert re.search(r"\.oo-garden-voice \{[^}]*min-height: 48px;[^}]*margin-right: 286px;", wide)
    assert "const VOICE = 48;" in read("frontend/src/lib/garden/views.ts")


def test_gm8_the_stars_go_down_to_the_foot():
    from PIL import Image

    sheets = {}
    for name in ("sky_stars", "sky_full"):
        with Image.open(REPO / "frontend" / "static" / "garden" / "views" / "night" / f"{name}.png") as image:
            assert image.size == (571, 375)
            dots = image.convert("RGBA").load()
        sheets[name] = {(x, y): dots[x, y] for y in range(375) for x in range(571) if dots[x, y][3]}
    stars, full = sheets["sky_stars"], sheets["sky_full"]
    assert {dot[3] for dot in [*stars.values(), *full.values()]} == {255}, "a blue is left in a sheet"
    for part in range(5):
        assert 10 <= sum(1 for _, y in stars if y // 75 == part) <= 90, part
    # The moon's sheet is the other with its moon on it: laid on the stars again, it shows no star twice.
    assert all(180 < x < 215 and 70 < y < 100 for x, y in set(stars) ^ set(full))
    page = read("frontend/src/routes/(app)/(use)/garden/+page.svelte")
    flat = " ".join(page.split())
    assert "'background-image': `url('${drawingSource('sky_stars', true)}')`" in flat
    assert "src={drawingSource($darkMode ? view.sky : 'sky_stars', true)}" in flat, "the light page would have a moon in its sheet"
    assert "background-position: right top;" in page and "background-repeat" not in page
    assert "view.id !== 'below' ? { bottom: '0px', height: 'auto' }" in flat and "bottom: `${EARTH * scale}px`" in flat
    # The earth of the garden cut open is drawn from this row down, from one side to the other.
    with Image.open(REPO / "frontend" / "static" / "garden" / "views" / "night" / "below.png") as image:
        alpha = image.convert("RGBA").getchannel("A")
        row = image.height - int(re.search(r"const EARTH = (\d+);", page).group(1))
        held = [sum(1 for x in range(alpha.width) if alpha.getpixel((x, y))) / alpha.width for y in (row - 40, row + 6)]
    assert held[0] < 0.7 and held[1] > 0.9, held
    # The title and the weather end 330 across and 226 down on one column, 344 and 266 on a wide page: no star is there.
    cut = re.findall(r"clip-path: polygon\((\d+)px 0, 100% 0, 100% 100%, 0 100%, 0 (\d+)px, \1px \2px\);", page)
    assert [tuple(map(int, one)) for one in cut] == [(330, 226), (344, 266)]


_SKY = r"""
const g = await import(process.env.OO_SKY);
const need = (held, said) => { if (!held) throw new Error(said); };
for (const [name, sky] of [['night', g.NIGHT]]) for (const width of [360, 420, 1040, 1142, 1622, 2560]) {
	const scale = Math.max(width > 640 && width < 1040 ? 3 : 2, Math.ceil(width / 571));
	const wide = Math.ceil(width / scale), tall = Math.ceil((sky.side * 1.1) / scale), dots = g.skyDots(sky, wide, tall, scale);
	const said = `${name} ${width}`, first = sky.tones[0];
	need(sky.tones.every((tone, at) => !at || tone < sky.tones[at - 1]), `${said}: a tone out of its order`);
	need(dots.length === wide * tall && dots.every((held) => held === 0 || sky.tones.includes(held)), `${said}: another tone`);
	const row = (y) => dots.subarray(y * wide, (y + 1) * wide), mean = (held) => held.reduce((sum, one) => sum + one, 0) / held.length;
	need(row(0).every((held) => held === first) && mean(row(tall - 1)) < 1, `${said}: from all of it to nothing`);
	let before = first;
	for (let y = 0; y + 8 <= tall; y += 8) {
		const held = mean(dots.subarray(y * wide, (y + 8) * wide));
		need(before - held < first * ((8 * scale * 1.7) / sky.fade + 0.05), `${said}: an edge is seen at ${y}`);
		before = held;
	}
	// Where a column has lost half of its strength.
	const half = [];
	for (let left = 0; left + 8 <= wide; left += 8) {
		let y = 0;
		for (let held = first; held > first / 2 && y + 8 <= tall; y += 4) {
			held = 0;
			for (let down = 0; down < 8; down++) for (let along = 0; along < 8; along++) held += dots[(y + down) * wide + left + along] / 64;
		}
		half.push(y * scale);
	}
	const at = (share) => { const near = half.slice(Math.floor(share * half.length * 0.9), Math.floor(share * half.length * 0.9) + Math.ceil(half.length / 10)); return mean(near); };
	need(at(0) > at(0.62) + 30, `${said}: no arc, ${at(0)} and ${at(0.62)}`);
	need(half.some((held, one) => one && Math.abs(held - half[one - 1]) >= scale * 4), `${said}: as even as a ruler`);
	const again = g.skyDots(sky, wide, tall, scale);
	need(dots.every((held, one) => held === again[one]), `${said}: another sky each time`);
}
console.log('PASS ' + process.argv[2]);
"""


def test_gm9_the_sky_goes_dot_by_dot():
    run_ts({"OO_SKY": "frontend/src/lib/garden/sky.ts"}, _SKY, "sky")


def _shown(name, address="", night=False):
    path = f"frontend/src/lib/components/sheet/__contract_room_{name}.svelte"
    ssr().plant(path, (
        "<script>\n\timport Page from '../../../routes/(app)/(use)/garden/+page.svelte';\n"
        "\timport { darkMode } from '$lib/stores/ui';\n"
        f"\tglobalThis.__ooPath = '/garden{address}';\n\tdarkMode.set({'true' if night else 'false'});\n</script>\n"
        "<Page />\n{(globalThis.__ooPath = undefined, '')}\n"))
    return ssr().render(path, {}).html


def test_gm10_the_light_page_has_a_sky_too():
    day, night = _shown("Day", "?view=below"), _shown("Night", "?view=below", night=True)
    assert "/garden/views/day/below.png" in day and "/garden/views/night/below.png" in night
    assert "/garden/views/night/sky_stars.png" in day and "sky_full" not in day, "no moon by day"
    assert "/garden/views/night/sky_full.png" in night
    for html, inked in ((day, True), (night, False)):
        assert ('class="oo-garden-sky' in html) is not inked and ("oo-garden-inked" in html) is inked
        assert "<header" not in html and html.index("<h1") < html.index('role="tablist"') < html.index("below.png")
    for dark in (False, True):
        room = _shown(f"Room{dark}", "?view=window", night=dark)
        assert "sky_" not in room and "oo-garden-sky" not in room and "oo-garden-inked" not in room, "the room has no sky"
    plot, branch = _shown("Plot"), _shown("Branch", "?view=branch")
    assert "/garden/views/day/plot.png" in plot and "oo-garden-inked" in plot and "oo-garden-inked" in branch
    assert re.search(r'<button[^>]*aria-pressed="false"[^>]*>\s*<span[^>]*>Robin</span>', day), "reached by the keys"
    assert "Robin" not in night, "it is not drawn at night"
    assert "What it will say" in branch and "It hangs lower" in branch and "aria-pressed" not in branch
    page = read("frontend/src/routes/(app)/(use)/garden/+page.svelte")
    assert "$: view = viewOf($page.url.searchParams.get('view'));" in page and "replaceState: true" in page
    assert "on:focus={() => (over = thing)}" in page and "on:blur={() => (over = null)}" in page
    assert "{#if $darkMode}<SkyDots sky={NIGHT}" in page and "{#if $darkMode && sky && view.sky === 'sky_full'}" in page
    from PIL import Image

    for name, most in (("below", 25), ("branch", 0)):
        with Image.open(REPO / "frontend" / "static" / "garden" / "views" / "day" / f"{name}.png") as image:
            pale = sum(1 for dot in image.convert("RGBA").getdata() if dot[3] and min(dot[:3]) > 180)
        assert pale <= most, (name, pale, "a rim of paper on the charcoal")
    coal = "background-color: color-mix(in srgb, var(--oo-fg-primary) 87%, var(--oo-bg-base));"
    ground = re.search(r"\n\t\.oo-garden-inked,\s*\.oo-garden-inked \.oo-garden-voice p \{([^}]*)\}", page)
    assert ground and coal in ground.group(1) and read("frontend/src/styles/style-sheet.css").count(coal) == 1
    inked = re.search(r"\.oo-garden-inked \.oo-garden-voice :is\(q, span\),\s*\.oo-garden-inked h1,\s*\.oo-garden-inked \.oo-garden-today,\s*\.oo-garden-inked \.oo-garden-today \.oo-garden-date \{\s*color: ([^;]+);", page)
    assert inked and inked.group(1) == "var(--oo-bg-base)"
    side = re.search(r"\n\t\.oo-garden-side \{([^}]*)\}", page).group(1)
    assert "background-color: var(--oo-bg-surface);" in side and "clip-path: inset(0 round 24px);" in side


def test_gm2_the_view_takes_the_pages_height():
    page = read("frontend/src/routes/(app)/(use)/garden/+page.svelte")
    assert "bind:clientHeight={height}" in page and "width >= 1040 ? height : 0" in page
    wide = page[page.index("@container (min-width: 1040px)"):]
    rule = {name.strip(): body for name, body in re.findall(r"\n\t\t([^{}\n]+(?:,\n\t\t[^{}\n]+)*) \{([^{}]*)\}", wide)}
    panel = rule[".oo-garden :global(.oo-tabpanel)"]
    assert "display: grid;" in panel and "flex: 1;" in panel and "grid-template-rows: 1fr auto;" in panel
    assert "position: relative;" in panel, "the sky would cover the words"
    assert "position: relative;" in rule[".oo-garden[data-view='window'] h1"], "the title crosses the window"
    assert "min-height: 750px;" in rule[".oo-garden-view"] and "\n\t\t\theight:" not in rule[".oo-garden-view"]


def test_gm4_the_drawing_stays_in_view():
    page = read("frontend/src/routes/(app)/(use)/garden/+page.svelte")
    narrow, wide = page[page.index("<style>"):].split("@container (min-width: 1040px)")
    rule = {name.strip(): body for name, body in re.findall(r"\n\t\t([^{}\n]+) \{([^{}]*)\}", wide)}
    assert {"position: sticky;", "bottom: 0;", "align-self: end;"} <= {line.strip() for line in rule[".oo-garden-keep"].splitlines()}
    # `hidden` would make the page's own box the window it keeps to; the box that scrolls is the one above.
    around = re.search(r"\n\t\.oo-garden \{([^{}]*)\}", narrow).group(1)
    assert "overflow: clip;" in around and "overflow: hidden;" not in around
    # A box whose size is bound is given a position of its own by the framework, and no rule undoes it.
    assert re.findall(r'<div class="oo-garden-keep"[^>]*>', page) == ['<div class="oo-garden-keep">']
    assert page.count("position: sticky;") == 2 and "position: sticky;" in re.search(r"\.oo-garden-voice \{([^}]*)\}", narrow).group(1)
    today, title = rule[".oo-garden-today"], rule["h1"]
    assert "position: absolute;" in today and "position: absolute;" in title
    # Two lines of 62 pixels at 1.05, under 22 of air.
    assert int(re.search(r"top: (\d+)px;", today).group(1)) >= 22 + 2 * 62 * 1.05
    assert "position: relative;" in rule[".oo-garden[data-view='window'] .oo-garden-today"]


@pytest.mark.parametrize("sky", ["sky_crescent", "sky_full"])
def test_gm3_the_moon_crosses_no_word(sky):
    from PIL import Image

    page = read("frontend/src/routes/(app)/(use)/garden/+page.svelte")
    assert "skyScale = Math.max(width > 640 && width < 1040 ? 3 : 2, Math.ceil(width / 571));" in page
    with Image.open(REPO / "frontend" / "static" / "garden" / "views" / "night" / f"{sky}.png") as image:
        across, tall = image.size
        dots = image.convert("RGBA").load()
    # The rows the moon is on: a run of ten drawn dots that are not the sky's own blue; no star is that wide.
    rows = {}
    for y in range(tall):
        run = 0
        for x in range(across):
            run = run + 1 if dots[x, y][3] and dots[x, y][:3] != (34, 39, 54) else 0
            if run >= 10:
                rows.setdefault(y, []).append(x)
    assert len(rows) >= 12, "the moon is found"
    top, right = min(rows), max(x for held in rows.values() for x in held)
    for width in range(320, 2600, 7):
        scale = max(3 if 640 < width < 1040 else 2, -(-width // across))
        if width >= 1040:
            assert top * scale >= 146, (width, "the moon is on the title")
        else:
            assert width - (across - right - 1) * scale <= 0, (width, "the moon is on the choice of a view")
