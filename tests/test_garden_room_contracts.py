"""The garden's page on a screen of any height: the drawing stands at its foot, and no word crosses a window.

  * GM1 -- A TALLER PAGE SHOWS A LARGER DRAWING, a quarter more at most, only where it holds all of it, and in whole dots
    of the screen; a page that says no height changes nothing.
  * GM2 -- THE VIEW TAKES THE PAGE'S HEIGHT, by a grid: the sheet's own rule keeps a tab's blocks from growing. A
    window's title stands over it, in the flow of the page, and the night's sky stays behind the words.
  * GM3 -- THE MOON CROSSES NO WORD: on a wide page it hangs under the title; on one column it is past the edge.

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts  # noqa: E402
from _isolation import REPO  # noqa: E402

BUDGET_S = {
    "test_gm1_a_taller_page_shows_a_larger_drawing": 4.0,
    "test_gm2_the_view_takes_the_pages_height": 1.0,
    "test_gm3_the_moon_crosses_no_word[sky_crescent]": 2.0,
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


def test_gm1_a_taller_page_shows_a_larger_drawing():
    run_ts({"OO_VIEWS": "frontend/src/lib/garden/views.ts"}, _DRIVER, "larger")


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
