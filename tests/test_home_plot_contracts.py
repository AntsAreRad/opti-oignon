"""Home's plot: the season's ground, drawn around the componion.

  * HP1 -- IT TAKES NOBODY'S PLACE: behind the first three rows from eight squares across, never on a narrower sheet,
    and every other part stands where it stood.
  * HP2 -- IT IS ONE DRAWING, BY DAY AND BY NIGHT, with its plants' names inside it, and nothing told as if it lived.
  * HP3 -- IT IS ONLY LOOKED AT: no click is taken, drawings turned off take it away, and the componion on it still opens
    the search.

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BUDGET_S = {
    "test_hp1_it_takes_nobodys_place": 6.0,
    "test_hp2_one_drawing_by_day_and_by_night": 6.0,
    "test_hp3_it_is_only_looked_at": 2.0,
}
_GARDEN = "frontend/src/lib/garden"
_DRIVER = r"""
const home = await import(process.env.OO_HOME);
const { SPRITES } = await import(process.env.OO_SPRITES);
const clause = process.argv[2];
const need = (held, said) => { if (!held) throw new Error(said); };
if (clause === 'place') {
	for (const cols of [4, 6]) need(home.homeSheet(cols, 0, 3, []).plot === null, `none ${cols} across`);
	for (const cols of [8, 10]) {
		const { plot, stage, free } = home.homeSheet(cols, 0, 3, []);
		need(plot.col === 1 && plot.row === 1 && plot.cols === cols && plot.rows === 3, 'the first three rows');
		need(stage.col + stage.cols - 1 === cols && stage.rows === plot.rows, 'the componion at its right end');
		need(free.some((one) => one.row === 1), 'the squares behind it are still drawn');
	}
}
if (clause === 'names') {
	need(Object.keys(home.PLOTS).length > 0, 'a season has one');
	for (const plot of Object.values(home.PLOTS)) {
		const [width, height] = SPRITES[plot.sprite];
		need(plot.names.length > 0 && plot.names.every((one) => one.right >= 0 && one.right < width && one.top >= 0 && one.top + 9 <= height), 'inside the drawing');
		need(!plot.names.some((one) => /\b(sings?|sleeps?|is|are|looks?|waits?)\b/i.test(one.said)), 'a name, not a story');
	}
}
console.log(`PASS ${clause}`);
"""
_MODULES = {"OO_HOME": f"{_GARDEN}/homeSheet.ts", "OO_SPRITES": f"{_GARDEN}/sprites.ts"}


def test_hp1_it_takes_nobodys_place():
    run_ts(_MODULES, _DRIVER, "place")


def test_hp2_one_drawing_by_day_and_by_night():
    from PIL import Image

    run_ts(_MODULES, _DRIVER, "names")
    size = tuple(map(int, re.search(r"^\tplot: \[(\d+), (\d+)\],$", read(f"{_GARDEN}/sprites.ts"), re.M).groups()))
    shown = []
    for part in ("day", "night"):
        with Image.open(REPO / f"frontend/static/garden/{part}/plot.png") as image:
            assert image.size == size, part
            drawn = image.convert("RGBA")
        assert drawn.getpixel((0, 0))[3] == 0 and set(drawn.getchannel("A").getdata()) == {0, 255}, "the paper shows"
        shown.append(drawn.tobytes())
    assert shown[0] != shown[1], "the night has its own"


def test_hp3_it_is_only_looked_at():
    garden = read("frontend/src/lib/components/sheet/HomeGarden.svelte")
    drawn = garden.split('<div class="oo-home-plot"', 1)[1].split("{/if}", 1)[0]
    assert "<Sprite name={plot.sprite} />" in drawn and "<button" not in drawn and "href" not in drawn
    rule = re.search(r"\.oo-home-plot \{([^}]*)\}", garden).group(1)
    assert "pointer-events: none;" in rule and "z-index: 0;" in rule
    assert '<PictureButton label="Search" popup="dialog" on:click={() => openPalette()}>' in garden
    page = read("frontend/src/routes/(app)/(use)/+page.svelte")
    assert "$: plot = (sheet?.plot && $drawings !== 'none' && PLOTS[seasonOf(now)]) || null;" in page
    assert "{#if told && !plot}" in page and "<HomeGarden {sheet} {plot} />" in page
