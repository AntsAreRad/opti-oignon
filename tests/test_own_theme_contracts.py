"""A theme of the reader's own, made from four colours, and the appearance kept in a file.

  * OT1 -- WHATEVER IS PICKED, EVERY WORD CAN BE READ: thousands of themes picked at random by the worked colours alone,
    and the farthest of them by every pair the design lists and every one a component sets together.
  * OT2 -- WHAT WAS PICKED IS KEPT WHERE IT CAN BE READ, and what was moved is said; a theme's four must be colours, and
    its name is one short line.
  * OT3 -- THE FIRST PAINT AND THE THEME PATH AGREE ON IT, the browser's own colour too: worn for the day or the night it
    is, never for high contrast, and not at all when one colour of it is missing or is not one. Leaving it takes each
    of its colours off.
  * OT4 -- IT STARTS AS WHAT SHOWS AND IS PICKED LIKE THE OTHERS: a day or a night picked by its name takes its place,
    Match system keeps it, Reset takes it off, and none of these loses it.
  * OT5 -- THE FILE GIVES BACK WHAT WAS WORN, and is read by a closed list: what is not known is counted, not worn.
  * OT6 -- ITS EDITOR SHOWS WHERE IT IS WORN, by the name it was given, and its colours paint nowhere else.

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import functools
import html as _html
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_design_tokens_contracts as _ds  # noqa: E402
import test_sheet_style_contracts as _st  # noqa: E402
from _frontend import read, run_ts, ssr  # noqa: E402

BUDGET_S = {
    "test_ot1_whatever_is_picked_every_word_can_be_read": 40.0,
    "test_ot2_what_was_picked_is_kept_where_it_can_be_read": 5.0,
    "test_ot3_the_first_paint_and_the_theme_path_agree": 10.0,
    "test_ot4_it_starts_as_what_shows_and_is_picked_like_the_others": 20.0,
    "test_ot5_the_file_gives_back_what_was_worn": 20.0,
    "test_ot6_its_editor_shows_where_it_is_worn": 20.0,
    "test_ot6b_its_editor_shows_where_it_is_worn_and_it_paints_three_things": 20.0,
}

_OWN = "frontend/src/lib/theme/own.ts"
_LEFT_TO_THE_PALETTE = {"shadow-1", "shadow-2", "edge"}

_DRIVER = """
const O = await import(process.env.OO_OWN);
const A = await import(process.env.OO_APPLY);
const input = JSON.parse(process.env.OO_INPUT);
const clause = process.argv[2];
let seed = 7;
const next = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const any = () => '#' + [0, 0, 0].map(() => Math.floor(next() * 256).toString(16).padStart(2, '0')).join('');
let out;
if (clause === 'many') {
	const GROUNDS = ['bg', 'surface', 'surface-2', 'sunken', 'tint-1', 'tint-2', 'tint-3'].map((one) => 'role-' + one);
	const INKS = ['role-text', 'role-text-muted', 'role-primary-ink', 'role-secondary-ink', 'role-stop-ink', 'role-warn-ink',
		'role-success-ink', 'own-titles', 'own-heads'];
	const low = [];
	for (let i = 0; i < input.many; i += 1) {
		const picked = { ground: any(), accent: any(), titles: any(), heads: any() };
		const { colours } = O.own(picked);
		const pairs = [['role-on-primary', 'role-primary'], ['role-text', 'own-here'], ...INKS.flatMap((ink) => GROUNDS.map((ground) => [ink, ground]))];
		for (const [ink, ground] of pairs) if (O.contrast(colours[ink], colours[ground]) < 4.5) low.push([picked, ink, ground]);
	}
	out = { low: low.slice(0, 3), names: A.OWN_NAMES, far: input.far.map((picked) => O.own(picked)) };
} else if (clause === 'one') {
	out = { made: input.picked.map((picked) => O.own(picked)), names: input.names.map(O.ownName), from: input.from.map(O.ownFrom),
		turned: input.turned.map((hex) => O.fromWheel(O.toWheel(hex))) };
} else {
	const style = new Map();
	const root = { setAttribute() {}, classList: { add() {}, remove() {}, toggle: () => false },
		style: { setProperty: (name, value) => (value === '' ? style.delete(name) : style.set(name, value)) } };
	const stored = (own) => ({ getItem: (key) => ({ 'oo-palette': own ? 'night' : 'day', 'oo-own-worn': 'on', 'oo-own': input.own })[key] ?? null });
	A.applyTo(root, A.resolve(stored(true), {}));
	const worn = style.size;
	A.applyTo(root, A.resolve(stored(false), {}));
	out = { worn, left: [...style.keys()] };
}
console.log('RESULT ' + JSON.stringify(out));
console.log('PASS ' + clause);
"""


def _told(clause, **given):
    out = run_ts({"OO_OWN": _OWN, "OO_APPLY": "frontend/src/lib/theme/apply.ts"}, _DRIVER, clause,
                 env={"OO_INPUT": json.dumps(given)})
    return json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])


def _picked(ground, accent, titles, heads):
    return {"ground": ground, "accent": accent, "titles": titles, "heads": heads}


_NIGHT = _picked("#1F2A24", "#C9A66B", "#E8D9A8", "#9CC08A")
_DAY = _picked("#EEF1F4", "#35608F", "#8A5A1E", "#3F6B3C")


def test_ot1_whatever_is_picked_every_word_can_be_read():
    ends = ("#000000", "#FFFFFF", "#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#808080")
    far = [_NIGHT, _DAY, *(_picked(one, one, one, one) for one in ends), _picked("#000000", "#FFFFFF", "#000000", "#0000FF"),
           _picked("#FFFFFF", "#FFFF00", "#FFFFFF", "#00FFFF"), _picked("#7A2030", "#2030FF", "#101010", "#40FF40")]
    told = _told("many", many=2000, far=far)
    assert not told["low"], told["low"]
    roles = {name.removeprefix("role-") for name in told["names"] if name.startswith("role-")}
    every = dict(_ds._palette_declarations(_st._SHEET["night"])[1])
    assert {f"{_ds._ROLE_PREFIX}{one}" for one in roles | _LEFT_TO_THE_PALETTE} | {"color-scheme"} == set(every)

    tokens, palettes = _ds._derivation(), _st._sheet_palettes()
    with _st._palette_files(_st._FIVE):
        paints, _ = _ds._tree_paints()
    low = []
    for picked, made in zip(far, told["far"], strict=True):
        assert set(made["colours"]) == set(told["names"]), "each colour is worked out, and no other"
        pid = "night" if made["dark"] else "day"
        base, scheme = palettes[pid]
        worn = {**base, **{name.removeprefix("role-"): colour for name, colour in made["colours"].items() if name.startswith("role-")}}
        pairs, one = _ds._contrast_failures(tokens, {pid: (worn, scheme)})
        drawn, two = _ds._pair_findings(paints, tokens, {pid: (worn, scheme)})
        assert pairs >= 70 and drawn >= 100, (pairs, drawn)
        low += [(picked, said) for said in (*one, *two)]
    assert not low, (len(low), low[:8])


def test_ot2_what_was_picked_is_kept_where_it_can_be_read():
    quiet = _picked("#302F2D", "#F2DDBF", "#F5EFE2", "#CFE8C4")
    loud = _picked("#7F7F7F", "#302F2D", "#F5EFE2", "#CFE8C4")
    told = _told("one", picked=[quiet, loud, _DAY], turned=["#88C0D0", "#000000", "#FFFFFF", "#2D7F01"],
                 names=["  Under\n the   trees ", "", None, "a" * 60, "\u202eabc\u0000", 7],
                 **{"from": [{"name": "x", "picked": _DAY}, {"picked": {**_DAY, "accent": "red"}}, {"picked": None}, None, [],
                                         {"picked": {**_DAY, "heads": "#12345g"}}, {"picked": {"ground": "#123456"}}]})
    first, second, third = told["made"]
    assert first["dark"] and not first["moved"], first["moved"]
    held = first["colours"]
    assert (held["role-bg"], held["role-primary-ink"], held["own-titles"], held["own-heads"]) == tuple(quiet.values())
    assert second["moved"]["ground"] == second["colours"]["role-bg"] != loud["ground"], "no word is read on a middle grey"
    assert second["moved"]["accent"] == second["colours"]["role-primary-ink"]
    assert not third["dark"] and set(third["moved"]) == {"accent", "titles", "heads"} and third["colours"]["role-bg"] == _DAY["ground"]
    assert told["names"] == ["Under the trees", "My own", "My own", "a" * 40, "abc", "My own"]
    assert told["from"] == [{"name": "x", "picked": _DAY}] + [None] * 6
    assert told["turned"] == ["#88C0D0", "#000000", "#FFFFFF", "#2D7F01"]


def _kept(picked, **changed):
    made = _told("one", picked=[picked], names=[], turned=[], **{"from": []})["made"][0]
    colours = {name: colour for name, colour in {**made["colours"], **changed.pop("colours", {})}.items() if colour is not None}
    return json.dumps({"name": "x", "picked": picked, "dark": made["dark"], "colours": colours, **changed})


def test_ot3_the_first_paint_and_the_theme_path_agree():
    night, day = _kept(_NIGHT), _kept(_DAY)
    broken = [None, "", "null", "{", "[]", '{"dark": true}', '{"dark": true, "colours": null}', _kept(_NIGHT, dark="yes"),
              _kept(_NIGHT, colours={"own-here": None}), _kept(_NIGHT, colours={"role-bg": "red"}),
              _kept(_NIGHT, colours={"role-bg": "#1F2A24;x"}), _kept(_NIGHT, colours={"role-text": "#e8e8e8"})]
    rows, meant = [], []
    for palette in ("day", "night", "high-contrast", "system", None):
        for media in _ds._MEDIA:
            for blocked in (False, True):
                for worn in ("on", "off", None):
                    for own, kind in ((night, "night"), (day, "day"), *((one, None) for one in (broken if worn == "on" else ()))):
                        row = _ds._row(palette, None, media, blocked, next(iter(_ds._SIZES)), len(rows))
                        rows.append({**row, "stored": {**row["stored"], "oo-night": "nord", "oo-own": own, "oo-own-worn": worn}})
                        meant.append(kind if worn == "on" and not blocked else None)
    out = _ds._node("matrix", {"rows": rows})
    assert len(out) == len(rows) >= 300
    wrong, seen = [], {"night": 0, "day": 0}
    for row, result, kind in zip(rows, out, meant, strict=True):
        pre, post = result["pre"], result["post"]
        shown = pre["state"]["attributes"]
        own = kind is not None and shown["data-oo-theme"] == kind
        ground = {"night": _NIGHT, "day": _DAY}[kind]["ground"] if own else None
        if own:
            seen[kind] += 1
        painted = json.dumps(pre["state"]).count("--oo-role-") + json.dumps(pre["state"]).count("--oo-own-")
        if (pre["threw"] or post["threw"] or pre["writes"] or post["writes"] or pre["state"] != post["state"]
                or shown["data-oo-colours"] != ("own" if own else "palette") or painted != (32 if own else 0)
                or (pre["themeColour"] == ground) != own):
            wrong.append((row["stored"]["oo-palette"], row["media_name"], row["blocked"], kind, shown, painted, pre["themeColour"]))
    assert min(seen.values()) >= 2 and not wrong, f"{seen} {len(wrong)} rows: {json.dumps(wrong[:3])}"
    assert _told("leave", own=night) == {"worn": 33, "left": ["font-size"]}


_STORY = """<script>
	import { get } from 'svelte/store';
	import * as P from '$lib/stores/preferences';
	import * as F from '$lib/settings/appearanceFile';
	export let steps = [];
	const told = steps.map(([does, given]) => {
		let said = null;
		if (does === 'look') P.setLook(given);
		else if (does === 'own') P.setOwnTheme(given);
		else if (does === 'reset') P.resetLook();
		else if (does === 'choose') P[given[0]](given[1]);
		else if (does === 'write') said = F.writeAppearance(P.appearanceNow());
		else if (does === 'read') said = F.readAppearance(given);
		else if (does === 'open') { said = F.readAppearance(given); P.wearAppearance(said.held); }
		return [get(P.look), get(P.shownPalette), get(P.ownTheme), get(P.lookLabels).own, said];
	});
</script>
<p data-told={JSON.stringify(told)}></p>
"""


@functools.cache
def _planted(path, text):
    """The component planted once: the renderer's copy takes a path a single time."""
    ssr().plant(path, text)
    return path


def _story(*steps):
    path = "frontend/src/lib/components/settings/__contract_own_story.svelte"
    out = ssr().render(_planted(path, _STORY), {"steps": [list(one) for one in steps]}).html
    return json.loads(_html.unescape(re.search(r'data-told="([^"]*)"', out).group(1)))


@pytest.fixture
def desk():
    yield
    _story(("choose", ("setStyle", "sheet")), ("choose", ("setDensity", "comfortable")), ("choose", ("resetAccent", None)),
           ("choose", ("setComponionShown", True)), ("reset", None))


def test_ot4_it_starts_as_what_shows_and_is_picked_like_the_others(desk):
    mine, light = {"name": "Mine", "picked": _NIGHT}, {"name": "Mine", "picked": _DAY}
    told = _story(("look", "nord"), ("look", "own"), ("own", mine), ("look", "day"), ("look", "system"), ("look", "own"),
                  ("look", "night"), ("look", "system"), ("look", "own"), ("own", light), ("look", "high-contrast"), ("look", "own"),
                  ("look", "day"), ("look", "own"), ("reset", None))
    assert [one[:2] for one in told] == [
        ["nord", "night"], ["own", "night"], ["own", "night"], ["day", "day"], ["system", "night"], ["own", "night"],
        ["night", "night"], ["system", "night"], ["own", "night"], ["own", "day"], ["high-contrast", "high-contrast"], ["own", "day"],
        ["day", "day"], ["own", "day"], ["system", "night"]]
    assert told[1][2] == {"name": "My own", "picked": _picked("#2E3440", "#88C0D0", "#ECEFF4", "#ECEFF4")}, "it starts as Nord"
    assert told[1][3] == "My own" and told[2][3] == "Mine"
    assert all(one[2] == mine for one in told[2:9]) and all(one[2] == light for one in told[9:]), "none of these loses it"
    # Its colours are those of the first paint: the store keeps them worked out.
    store = read("frontend/src/lib/stores/preferences.ts")
    assert "const text = JSON.stringify({ ...theme, dark, colours });" in store and "if (made) keepOwn(made);" in store


def test_ot5_the_file_gives_back_what_was_worn(desk):
    mine = {"name": "Mine <b>", "picked": _NIGHT}
    wrote = _story(("own", mine), ("choose", ("setDensity", "compact")), ("choose", ("setStyle", "classic")),
                   ("choose", ("setAccent", "sage")), ("choose", ("setComponionShown", False)), ("write", None))[-1][4]
    held = json.loads(wrote)
    assert set(held) == {"kind", "version", "theme", "choices"} and held["theme"] == mine
    assert held["choices"] == {
        "oo-palette": "night", "oo-night": held["choices"]["oo-night"], "oo-own-worn": "on", "oo-style": "classic", "oo-accent": "sage",
        "oo-density": "compact", "oo-type-scale": "default", "oo-motion": "system", "oo-drawings": "all", "oo-componion": "off"}
    other = {"name": "Other", "picked": _DAY}
    back = _story(("own", other), ("choose", ("setDensity", "spacious")), ("choose", ("setStyle", "sheet")),
                  ("choose", ("resetAccent", None)), ("choose", ("setComponionShown", True)), ("open", wrote), ("write", None))
    assert back[-2][:4] == ["own", "night", mine, "Mine <b>"] and back[-1][4] == wrote and back[-2][4]["unknown"] == 0

    odd = {**held, "choices": {**held["choices"], "oo-density": "huge", "oo-auth-token": "x", "__proto__x": "y", "constructor": "on"}}
    odd["theme"] = {"name": "x", "picked": {**_NIGHT, "accent": "url(x)"}}
    read_back = _story(("read", json.dumps(odd)))[-1][4]
    assert read_back["unknown"] == 5 and read_back["held"]["theme"] is None
    assert set(read_back["held"]["choices"]) == set(held["choices"]) - {"oo-density"}
    refused = [_story(("read", text))[-1][4] for text in ("", "{", "null", "[]", "{}", '"x"', json.dumps({**held, "version": 2}), wrote + " " * 70000)]
    assert all(set(one) == {"why"} for one in refused) and "later version" in refused[6]["why"], refused
    section = read("frontend/src/lib/components/settings/sections/AppearanceFile.svelte")
    assert "$ownTheme && JSON.stringify(read.held.theme) !== JSON.stringify($ownTheme)) waiting = read;" in section, "asked first"


def _section(look, style="sheet"):
    path = "frontend/src/lib/components/settings/sections/__contract_own_section.svelte"
    _planted(path, "<script>\n\timport Section from './AppearanceSection.svelte';\n"
                      "\timport { setLook, setOwnTheme, setStyle } from '$lib/stores/preferences';\n"
                      "\texport let look; export let style; export let theme;\n"
                      "\tsetStyle(style);\n\tsetOwnTheme(theme);\n\tsetLook(look);\n</script>\n<Section />\n")
    return ssr().render(path, {"look": look, "style": style, "theme": {"name": "Mine <b>", "picked": _NIGHT}}).html


def test_ot6_its_editor_shows_where_it_is_worn(desk):
    for style in ("sheet", "classic"):
        worn, not_worn = _section("own", style), _section("night", style)
        assert "Mine &lt;b" in worn and "Mine <b>" not in worn and "Mine &lt;b" in not_worn, "by the name it was given"
        assert 'aria-label="Colour to change"' in worn and 'aria-label="Colour to change"' not in not_worn
        assert re.search(r'role="slider"[^>]*aria-label="Accent, hue and strength"[^>]*aria-valuetext="Hue \d+, strength \d+ percent"', worn)
        assert "Save to a file" in not_worn and "Open a file" in not_worn
    # What it paints besides its roles, it paints under a root that wears it.
    rules = _ds._rules(read("frontend/src/styles/own-theme.css"))
    assert len(rules) == 4
    for selector, body, _ in rules:
        assert all(one.strip().startswith(':root[data-oo-colours="own"]') for one in re.split(r",\s*(?=:root)", selector)), selector
        assert not re.search(r"#[0-9A-Fa-f]{3}|rgb", body)
    assert "@import './own-theme.css';" in read("frontend/src/styles/theme.css")
    pages = ("(use)/memory/+page.svelte", "(use)/oo-code/+page.svelte", "(use)/garden/+page.svelte")
    assert all('class="oo-title-aside"' in read(f"frontend/src/routes/(app)/{one}") for one in pages)


def test_ot6b_its_editor_shows_where_it_is_worn_and_it_paints_three_things(desk):
    """OT6, since the page has no picture under it: a theme of the reader's own has none to hide."""
    for style in ("sheet", "classic"):
        worn, not_worn = _section("own", style), _section("night", style)
        assert "Mine &lt;b" in worn and "Mine <b>" not in worn and "Mine &lt;b" in not_worn, "by the name it was given"
        assert 'aria-label="Colour to change"' in worn and 'aria-label="Colour to change"' not in not_worn
        assert re.search(r'role="slider"[^>]*aria-label="Accent, hue and strength"[^>]*aria-valuetext="Hue \d+, strength \d+ percent"', worn)
        assert "Save to a file" in not_worn and "Open a file" in not_worn
    rules = _ds._rules(read("frontend/src/styles/own-theme.css"))
    assert len(rules) == 3
    for selector, body, _ in rules:
        assert all(one.strip().startswith(':root[data-oo-colours="own"]') for one in re.split(r",\s*(?=:root)", selector)), selector
        assert not re.search(r"#[0-9A-Fa-f]{3}|rgb", body)
    assert "@import './own-theme.css';" in read("frontend/src/styles/theme.css")
    for one in ("memory", "oo-code", "garden"):
        assert 'class="oo-title-aside"' in read(f"frontend/src/routes/(app)/(use)/{one}/+page.svelte"), one
