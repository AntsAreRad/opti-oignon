"""The other night, in the colours of the Nord theme: a choice beside day and night, and a night in all the rest.

  * NN1 -- ITS FILE HOLDS EVERY ROLE of the first night, once, on an element that names both the night and its colours,
    above the accents.
  * NN2 -- EVERY PAIR READS ON IT, those the components set together included.
  * NN3 -- THE FIRST PAINT AND THE THEME PATH AGREE ON IT, the browser's own colour too; it shows at night alone, a
    system that asks for more contrast is heard, and a value that means nothing is the first night.
  * NN4 -- IT IS CHOSEN LIKE THE OTHERS: one is checked at a time, Night gives the first back, and Match system keeps
    the night picked last.
  * NN5 -- WITH NO ACCENT CHOSEN, BARK IS WORN BY DAY AND MOSS BY NIGHT, from the first paint on; one that is chosen is
    worn by both, and Reset forgets it. Succeeds GD2 (deselected by name in ``pyproject.toml``).

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import functools
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_design_tokens_contracts as _ds  # noqa: E402
import test_sheet_style_contracts as _st  # noqa: E402
from _frontend import read, ssr  # noqa: E402

BUDGET_S = {
    "test_nn1_its_file_holds_every_role": 25.0,
    "test_nn2_every_pair_reads_on_it": 25.0,
    "test_nn3_the_first_paint_and_the_theme_path_agree": 10.0,
    "test_nn4_it_is_chosen_like_the_others": 20.0,
    "test_nn5_bark_by_day_and_moss_by_night": 15.0,
}

_NORD = "frontend/src/styles/night-nord.css"
_SELF = '[data-oo-night="nord"][data-oo-night][data-oo-theme="night"][data-oo-theme][data-oo-theme]'


def _roles():
    """``({role: value}, {other: value})`` as the file declares them, and it holds one rule."""
    ((selector, body, context),) = _ds._rules(read(_NORD))
    declared = _ds._declarations(body)
    assert selector.strip() == _SELF and not context and len(dict(declared)) == len(declared), selector
    mark = _ds._ROLE_PREFIX
    return ({name.removeprefix(mark): value for name, value in declared if name.startswith(mark)},
            {name: value for name, value in declared if not name.startswith(mark)})


def test_nn1_its_file_holds_every_role():
    roles, others = _roles()
    first = dict(_ds._palette_declarations(_st._SHEET["night"])[1])
    assert {f"{_ds._ROLE_PREFIX}{role}" for role in roles} | {"color-scheme"} == set(first)
    assert others == {"color-scheme": "dark"}
    assert (roles["bg"], roles["part-3"]) == ("#2E3440", "#81A1C1"), "the terminal's own ground and blue"
    assert max(re.sub(r"[^\[]", "", one).count("[") for one, *_ in _ds._rules(read("frontend/src/styles/accents.css"))) // 2 < _SELF.count("[")


def test_nn2_every_pair_reads_on_it():
    roles, _ = _roles()
    tokens, worn = _ds._derivation(), {"night": (roles, "dark")}
    pairs, low = _ds._contrast_failures(tokens, worn)
    with _st._palette_files(_st._FIVE):
        paints, _ = _ds._tree_paints()
    drawn, under = _ds._pair_findings(paints, tokens, worn)
    assert pairs >= 70 and drawn >= 100 and not low and not under, (pairs, drawn, low[:6], under[:6])
    assert _ds._contrast_failures(tokens, {"night": ({**roles, "text-muted": "#616E88"}, "dark")})[1], "a planted low pair is caught"


def test_nn3_the_first_paint_and_the_theme_path_agree():
    rows = []
    for palette in ("day", "night", "high-contrast", "system", None):
        for media in _ds._MEDIA:
            for blocked in (False, True):
                for style in (None, "classic"):
                    for night in ("nord", "charcoal", None, "slate", "constructor"):
                        row = _ds._row(palette, None, media, blocked, next(iter(_ds._SIZES)), len(rows))
                        rows.append({**row, "stored": {**row["stored"], "oo-night": night, "oo-style": style}})
    out = _ds._node("matrix", {"rows": rows})
    assert len(out) == len(rows) >= 200
    wrong, worn = [], 0
    for row, result in zip(rows, out, strict=True):
        pre, post = result["pre"], result["post"]
        shown = pre["state"]["attributes"]
        nord = row["stored"]["oo-night"] == "nord" and not row["blocked"]
        ground = (pre["themeColour"] or "").upper() == "#2E3440"
        worn += nord and shown["data-oo-theme"] == "night"
        if (pre["threw"] or post["threw"] or pre["writes"] or post["writes"] or pre["state"] != post["state"]
                or shown["data-oo-night"] != ("nord" if nord else "charcoal")
                or ground != (nord and shown["data-oo-theme"] == "night")):
            wrong.append((row["stored"], row["media_name"], row["blocked"], shown, pre["themeColour"]))
    assert worn >= 4 and not wrong, f"{len(wrong)} rows: {json.dumps(wrong[:3])}"


@pytest.mark.usefixtures("desk")
def test_nn4_it_is_chosen_like_the_others():
    told = _picked(["nord", "system", "night", "nord", "day", "system", "night"])
    assert told == [["night", "nord", "nord"], ["system", "nord", "system"], ["night", "charcoal", "night"],
                    ["night", "nord", "nord"], ["day", "nord", "day"], ["system", "nord", "system"],
                    ["night", "charcoal", "night"]]
    section = "frontend/src/lib/components/settings/sections/AppearanceSection.svelte"
    for style in ("sheet", "classic"):
        html = _section(section, style)
        group = html[html.index('aria-label="Theme palette"'):]
        checked = re.findall(r'role="radio"[^>]*aria-checked="(true|false)"', group)[:6]
        assert checked.count("true") == 1, (style, checked)
        assert "Nord" in group
    assert _picked(["nord", "reset"])[-1] == ["system", "charcoal", "system"]


def test_nn5_bark_by_day_and_moss_by_night():
    import test_garden_doors_contracts as doors

    worn = 'shown != (kept if kept in ("own", *offered) and not row["blocked"] else ' \
           '"bark" if pre["state"]["attributes"]["data-oo-theme"] == "day" else "moss")'
    _st._again(doors, "test_gd2_the_prerender_and_the_theme_path_agree_on_the_accent", {
        'shown != (kept if kept in offered and not row["blocked"] else "own")': worn})()
    told = _picked(["day", "night", "accent sage", "day", "accent bark", "night", "forget"], "accent")
    assert told == [["bark", False], ["moss", False], ["sage", True], ["sage", True], ["bark", True], ["bark", True],
                    ["moss", False]]


@pytest.fixture
def desk():
    yield
    _picked(["night", "system"])


@functools.cache
def _planted(path, text):
    """The component planted once: the renderer's copy takes a path a single time."""
    ssr().plant(path, text)
    return path


def _picked(looks, told="look"):
    path = f"frontend/src/lib/components/settings/__contract_looks_{told}.svelte"
    says = {"look": "[get(palette), get(night), get(look)]", "accent": "[get(accent), get(accentChosen)]"}[told]
    _planted(path, """<script>
	import { get } from 'svelte/store';
	import { accent, accentChosen, look, night, palette, resetAccent, resetLook, setAccent, setLook } from '$lib/stores/preferences';
	export let looks = [];
	const told = looks.map((one) => {
		if (one === 'reset') resetLook();
		else if (one === 'forget') resetAccent();
		else if (one.startsWith('accent ')) setAccent(one.slice(7));
		else setLook(one);
		return SAYS;
	});
</script>
<p data-told={JSON.stringify(told)}></p>
""".replace("SAYS", says))
    import html as _html

    out = ssr().render(path, {"looks": looks}).html
    return json.loads(_html.unescape(re.search(r'data-told="([^"]*)"', out).group(1)))


def _section(section, style):
    path = f"frontend/src/lib/components/settings/sections/__contract_nord_{style}.svelte"
    ssr().plant(path, "<script>\n\timport Section from './AppearanceSection.svelte';\n"
                      "\timport { setLook, setStyle } from '$lib/stores/preferences';\n"
                      f"\tsetStyle('{style}');\n\tsetLook('nord');\n</script>\n<Section />\n"
                      "{(setStyle('sheet'), '')}\n")
    return ssr().render(path, {}).html
