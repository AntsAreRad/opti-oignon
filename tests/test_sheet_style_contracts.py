"""Contracts for the interface's two styles: Sheet, the paper sheet of the garden, and Linen, the plainer one.

A style is the root's ``data-oo-style`` (``sheet`` unless ``classic`` was chosen), beside the palette it wears. Sheet
brings a day and a night palette of its own; high contrast is one palette for both. These contracts take over the
design-token contracts that counted three palettes: DS3's hex half, DS5, DS7, DS26 and DS29.

  * ST1 -- FIVE PALETTE FILES, AND NO COLOUR ELSEWHERE: the two of Sheet declare exactly the roles and their scheme,
    under a selector that names the style and the palette; no other file declares a role or spells a colour.
  * ST2 -- THE PRE-RENDER AND THE THEME PATH AGREE, STYLE INCLUDED: over the whole matrix of stored choices, the same
    attributes, and a theme-color that is the ground of the palette shown under the style shown.
  * ST3 -- EVERY PAIR READS IN SHEET'S PALETTES TOO: the design's pairs, the pairs the components draw, and the marks.
  * ST4 -- LINEN IS LEFT AS IT WAS: every rule of the Sheet sheet asks for the style on the root.
  * ST5 -- A DRAWING FOR EACH NAME, BY DAY AND BY NIGHT, of the size the page is told; a small sprite of the componion
    holds at most twelve colours.
  * ST6 -- A SPECIMEN IS KEPT AND IN SEASON: one id has one specimen; none is shown in a month it is not found in; the
    componion sleeps from ten to six.
  * ST7 -- HOME'S SQUARES NEVER OVERLAP: at every width, each square belongs to one part, and no drawing of the season
    repeats what a tile shows.
  * ST8 -- THE THREE NEW SETTINGS HAVE THEIR PLACE: NV7 and the palette's sources (NV14) hold with the 57 groups the
    catalog has now, Style, Garden drawings and Componion among the Appearance ones.
  * ST9 -- A MESSAGE SAYS WHO IN ITS MARGIN: CM15 holds, and under Sheet every reply names its model once, there.
  * ST10 -- THE SQUARES BESIDE A PAGE: every one is drawn, no two drawings overlap or leave them, a number is hidden only
    under a drawing; what stands beside a project is found in its season, and one drawing at most ends a panel.
  * ST11 -- A TICK CHANGES ITS OWN BOX AND NOTHING ELSE, and nothing at all when the page counted other boxes.
  * ST12 -- A NOTE GOES TO A CHAT AS A DOCUMENT, whole, under a name that is a file's; Home attaches the one named.
  * ST13 -- A CHAT STARTED IN A PROJECT IS IN IT BEFORE ITS MESSAGE IS SENT, and is not kept when it cannot be.
  * ST14 -- PREFERENCES SHOWS ONE SECTION AT A TIME ON THE SHEET, beside the list of them all.

Local-only. Needs Node >= 22.6 and ``frontend/node_modules``.
"""
from __future__ import annotations

import inspect
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_design_tokens_contracts as _ds  # noqa: E402
from _colour import contrast, over  # noqa: E402
from _frontend import REPO, files, read, run_ts, ssr  # noqa: E402

BUDGET_S = {
    "test_st1_five_palette_files_and_no_colour_elsewhere": 25.0,
    "test_st2_the_prerender_and_the_theme_path_agree_style_included": 25.0,
    "test_st3_every_pair_reads_in_sheets_palettes_too": 40.0,
    "test_st4_linen_is_left_as_it_was": 3.0,
    "test_st5_a_drawing_for_each_name_by_day_and_by_night": 5.0,
    "test_st6_a_specimen_is_kept_and_in_season": 8.0,
    "test_st7_homes_squares_never_overlap": 8.0,
    "test_st8_the_three_new_settings_have_their_place": 15.0,
    "test_st9_a_message_says_who_in_its_margin": 15.0,
    "test_st10_the_squares_beside_a_page": 8.0,
    "test_st11_a_tick_changes_its_own_box_and_nothing_else": 8.0,
    "test_st12_a_note_goes_to_a_chat_as_a_document": 40.0,
    "test_st13_a_chat_started_in_a_project_is_in_it_before_its_message": 3.0,
    "test_st14_preferences_shows_one_section_at_a_time_on_the_sheet": 40.0,
}

_STYLES = "frontend/src/styles"
_SHEET = {pid: f"{_STYLES}/sheet-{pid}.css" for pid in ("day", "night")}
_FIVE = {**_ds._PALETTE_FILES, **{f"sheet-{pid}": path for pid, path in _SHEET.items()}}
_GARDEN = "frontend/src/lib/garden"


@contextmanager
def _palette_files(listed):
    kept = _ds._PALETTE_FILES
    _ds._PALETTE_FILES = listed
    try:
        yield
    finally:
        _ds._PALETTE_FILES = kept


def _sheet_palettes():
    """What each palette holds under Sheet: its own day and night, and the one high contrast."""
    with _palette_files({**_ds._PALETTE_FILES, **_SHEET}):
        return _ds._palettes()


def test_st1_five_palette_files_and_no_colour_elsewhere():
    listed = [p for p in files((".css",), within=_STYLES) if re.search(r"/(?:theme|sheet)-[^/]+\.css$", p)]
    assert sorted(listed) == sorted(_FIVE.values()), listed
    expected = {f"{_ds._ROLE_PREFIX}{role}" for role in _ds._ROLES_WITH_THE_LOADER} | {"color-scheme"}
    for pid, path in _FIVE.items():
        selector, declared = _ds._palette_declarations(path)
        names, bare = [name for name, _ in declared], pid.removeprefix("sheet-")
        assert len(names) == len(set(names)) and set(names) == expected, (path, sorted(set(names) ^ expected))
        assert dict(declared)["color-scheme"] == _ds._SCHEMES[bare], path
        if pid.startswith("sheet-"):
            parts = [part.strip().replace("'", '"') for part in selector.split(",")]
            assert parts == [
                f'[data-oo-style="sheet"][data-oo-theme="{bare}"]',
                f'[data-oo-style="sheet"] [data-oo-theme="{bare}"]:not([data-oo-style])',
            ], (path, parts)

    with _palette_files(_FIVE):
        for path, text in _ds._sources(_ds._STYLED).items():
            assert path in _FIVE.values() or not _ds._roles_declared(path, text), f"{path} declares a role"
        sources = _ds._sources(_ds._EVERY)
        sources[_ds._TAILWIND] = read(_ds._TAILWIND)
        shown = {c for held in _ds._theme_colour_map(_ds._prerender_script()).values() for c in held}
        assert not _ds._hex_findings(sources, shown)
        assert not _ds._stray_page_hexes(read(_ds._APP_HTML))
        assert not _ds._literal_findings(_ds._sources(_ds._EVERY, exclude=tuple(_FIVE.values())))


def test_st2_the_prerender_and_the_theme_path_agree_style_included():
    static = _ds._html_attributes()
    assert (static.get("data-oo-theme"), static.get("data-oo-style")) == ("night", "sheet"), static
    grounds = {"classic": {pid: roles["bg"].upper() for pid, (roles, _) in _ds._palettes().items()},
               "sheet": {pid: roles["bg"].upper() for pid, (roles, _) in _sheet_palettes().items()}}
    metas = _ds._theme_colour_metas()
    assert len(metas) == 1 and metas[0]["content"].upper() == grounds["sheet"]["night"], metas

    rows = []
    for index, row in enumerate(_ds._matrix()):
        for style in (None, "sheet", "classic", "linen"):
            drawings = (None, "all", "home", "none", "some")[index % 5]
            rows.append({**row, "stored": {**row["stored"], "oo-style": style, "oo-drawings": drawings}})
    out = _ds._node("matrix", {"rows": rows})
    assert len(out) == len(rows) and len(rows) >= 6000, (len(out), len(rows))
    wrong = []
    for row, result in zip(rows, out):
        pre, post, kept = result["pre"], result["post"], row["stored"]
        attributes = pre["state"]["attributes"]
        style = "classic" if kept["oo-style"] == "classic" and not row["blocked"] else "sheet"
        drawings = kept["oo-drawings"] if kept["oo-drawings"] in ("home", "none") and not row["blocked"] else "all"
        ground = grounds[style].get(attributes.get("data-oo-theme"), "?")
        if (pre["threw"] or post["threw"] or pre["writes"] or post["writes"] or pre["state"] != post["state"]
                or attributes.get("data-oo-style") != style or attributes.get("data-oo-drawings") != drawings
                or (pre["themeColour"] or "").upper() != ground):
            wrong.append((kept, row["media_name"], row["blocked"], attributes, pre["themeColour"], post["state"]))
    assert not wrong, f"{len(wrong)} rows: {json.dumps(wrong[:3])}"

    broken = _ds._node("broken")
    assert broken["threw"] is None and broken["state"]["attributes"].get("data-oo-theme") == "night", broken


def test_st3_every_pair_reads_in_sheets_palettes_too():
    tokens, palettes = _ds._derivation(), _sheet_palettes()
    del palettes["high-contrast"]
    checked, failures = _ds._contrast_failures(tokens, palettes)
    assert checked >= 214 and not failures, (checked, failures[:8])
    dimmed = {"night": ({**palettes["night"][0], "text-muted": "#8C8881"}, palettes["night"][1])}
    assert _ds._contrast_failures(tokens, dimmed)[1], "a planted low pair is caught"

    with _palette_files(_FIVE):
        paints, _ = _ds._tree_paints()
    checked, findings = _ds._pair_findings(paints, tokens, palettes)
    assert checked >= 300 and not findings, (checked, findings[:8])

    low = []
    inks = [*_ds._MARK_TOKENS, *(n for n in tokens if n.startswith(_ds._CHART_PREFIXES)), *_ds._STATUS_INKS]
    for pid, (roles, scheme) in palettes.items():
        resolver = _ds._colour_resolver(tokens, roles, scheme, pid)
        for ink in inks:
            for ground in _ds._MARK_GROUNDS_OF.get(ink, _ds._MARK_GROUNDS):
                base = resolver.colour(ground)
                ratio = contrast(over(resolver.colour(ink), base), base)
                if ratio < 3.0:
                    low.append(f"{pid}: {ink} on {ground}: {ratio:.2f}")
    assert not low, low


def test_st4_linen_is_left_as_it_was():
    asks = re.compile(r"^:root\[data-oo-style='sheet'\]\[data-oo-theme(?:='[\w-]+')?\]")
    seen, loose = 0, []
    for selector, body, _ in _ds._rules(read(f"{_STYLES}/style-sheet.css")):
        if selector.strip().startswith("@font-face"):
            continue
        if selector.strip() == "[data-oo-style='sheet']":  # its fonts and its measures
            assert all(name .startswith(("--oo-font-", "--oo-gutter", "--oo-square")) for name, _ in _ds._declarations(body)), body
            continue
        depth, start, parts = 0, 0, []
        for at, char in enumerate(selector):
            depth += (char == "(") - (char == ")")
            if char == "," and depth == 0:
                parts.append(selector[start:at])
                start = at + 1
        for part in [*parts, selector[start:]]:
            seen += 1
            if not asks.match(part.strip()):
                loose.append(part.strip())
    assert seen >= 50 and not loose, (seen, loose)


def _sizes():
    text = read(f"{_GARDEN}/sprites.ts")
    return {name: (int(w), int(h)) for name, w, h in re.findall(r"^\s*(\w+): \[(\d+), (\d+)\],?$", text, re.M)}


def test_st5_a_drawing_for_each_name_by_day_and_by_night():
    from PIL import Image

    sizes, static = _sizes(), REPO / "frontend/static/garden"
    assert len(sizes) >= 40, sizes
    for part in ("day", "night"):
        assert {one.stem for one in (static / part).glob("*.png")} == set(sizes), part
        for name, size in sizes.items():
            with Image.open(static / part / f"{name}.png") as image:
                assert image.size == size, (part, name, image.size, size)
                if name in ("small", "small_asleep") and part == "day":
                    colours = {c for _, c in image.convert("RGBA").getcolors() if c[3]}
                    assert len(colours) <= 12, (name, len(colours))


_GARDEN_DRIVER = r"""
const clause = process.argv[2];
const plants = await import(process.env.OO_SPECIMENS);
const home = await import(process.env.OO_HOME);
const need = (held, said) => { if (!held) { console.error(said); process.exit(1); } };
if (clause === 'season') {
	const at = (m) => new Date(2026, m, 12).toISOString();
	const seasons = ['winter','winter','spring','spring','spring','summer','summer','summer','autumn','autumn','autumn','winter'];
	const met = new Set();
	for (let m = 0; m < 12; m += 1) for (let i = 0; i < 300; i += 1) {
		const one = plants.specimenOf(`chat-${i}`, at(m));
		need(plants.FOUND[seasons[m]].includes(one.kind), `${one.kind} in month ${m}`);
		need(one.kind === plants.specimenOf(`chat-${i}`, at(m)).kind, 'kept');
		met.add(one.kind);
	}
	need(met.size === 12, `every specimen is met: ${met.size}`);
	need(!['flower','daisy','bee','mushroom','beetle'].some((k) => plants.FOUND.winter.includes(k)), 'none of these in winter');
	need(plants.specimenOf('x', 'not a date').kind === plants.specimenOf('x', null).kind, 'a date that cannot be read');
	const hour = (h) => plants.asleepAt(new Date(2026, 0, 5, h, 0));
	need(hour(22) && hour(0) && hour(5) && !hour(6) && !hour(12) && !hour(21), 'its night');
}
if (clause === 'squares') {
	for (const season of Object.keys(home.GARDEN)) for (const cols of [4, 6, 8, 10]) for (let tiles = 0; tiles < 4; tiles += 1) for (const least of [0, 6, 9]) {
		const shown = [{ small: 'worm', large: 'worm' }, { small: 's_apple', large: 'apple' }].slice(0, tiles);
		const extras = home.besides(home.GARDEN[season].extras, shown);
		need(!extras.some((one) => shown.some((s) => s.small === one.sprite || s.large === one.sprite)), 'a drawing shown twice');
		need(new Set(home.GARDEN[season].extras.map((one) => one.sprite)).has(home.GARDEN[season].about), 'the line tells of a drawing');
		const sheet = home.homeSheet(cols, least, tiles, extras);
		const held = new Map();
		for (const one of [sheet.head, sheet.plain, ...sheet.tiles, ...sheet.extras, ...sheet.free])
			for (let r = one.row; r < one.row + one.rows; r += 1) for (let c = one.col; c < one.col + one.cols; c += 1) {
				need(c >= 1 && c <= cols && r <= sheet.rows, `out of the sheet: ${c},${r}`);
				need(!held.has(`${c},${r}`), `square ${c},${r} held twice, ${cols} across, ${tiles} tiles`);
				held.set(`${c},${r}`, one);
			}
		need(held.size === cols * sheet.rows, `every square is drawn: ${held.size} of ${cols * sheet.rows}`);
		need(sheet.tiles.length === tiles && sheet.extras.length === extras.length && sheet.rows >= least, 'every part has its place');
	}
}
console.log(`PASS ${clause}`);
"""
_MODULES = {"OO_SPECIMENS": f"{_GARDEN}/specimens.ts", "OO_HOME": f"{_GARDEN}/homeSheet.ts"}


def test_st6_a_specimen_is_kept_and_in_season():
    run_ts(_MODULES, _GARDEN_DRIVER, "season")


def test_st7_homes_squares_never_overlap():
    run_ts(_MODULES, _GARDEN_DRIVER, "squares")


def _again(module, name, changes):
    """The contract ``name`` of ``module`` with the figures that moved, each found exactly once, and nothing else."""
    text = inspect.getsource(getattr(module, name))
    text = text[text.index("def "):]
    for old, new in changes.items():
        assert text.count(old) == 1, (name, old, text.count(old))
        text = text.replace(old, new)
    held = dict(vars(module))
    exec(compile(text, f"{name} again", "exec"), held)  # noqa: S102 - the suite's own source
    return held[name]


def test_st8_the_three_new_settings_have_their_place(monkeypatch):
    import test_command_palette_contracts as palette
    import test_navigation_contracts as navigation

    added = {one: ("use", "appearance") for one in ("appearance-style", "appearance-garden", "appearance-componion")}
    monkeypatch.setattr(navigation, "_PLACEMENT", {**navigation._PLACEMENT, **added})
    _again(navigation, "test_nv7_every_settings_group_is_placed_exactly_once",
           {"== 54, f\"the catalog holds its 54 groups": "== 57, f\"the catalog holds its 57 groups",
            'counts["use"] == 11': 'counts["use"] == 14'})()
    _again(palette, "test_nv14_the_sources_cover_every_place_command_group_and_chat",
           {"== 54 and len(live) == 53": "== 57 and len(live) == 56"})("sources")


def test_st9_a_message_says_who_in_its_margin():
    import test_chat_surface_contracts as surface

    _again(surface, "test_cm15_a_reply_can_be_copied_and_only_the_last_asked_again",
           {'assert named == 0, "the chip\'s own model is not repeated"': 'assert named == 1, "the margin names it once"'})()


_PAGES_DRIVER = r"""
const clause = process.argv[2];
const need = (held, said) => { if (!held) { console.error(said); process.exit(1); } };
if (clause === 'margin') {
	const { margin, BESIDE, atFoot, numberOf } = await import(process.env.OO_MARGIN);
	const { GARDEN } = await import(process.env.OO_HOME);
	// The third finds its first square free and the next one taken.
	const tight = [[1, 1], [2, 2], [3, 1]].map(([cols, rows]) => ({ sprite: `${cols}x${rows}`, label: '', cols, rows, scale: 1 }));
	for (const season of Object.keys(GARDEN)) {
		const foot = atFoot(GARDEN[season].extras);
		need(foot.length <= 1 && foot.every((one) => one.rows === 1), 'one low drawing at most ends a panel');
		for (const extras of [GARDEN[season].extras, BESIDE[season], foot, tight]) for (const cols of [1, 2, 3]) for (let rows = 0; rows < 10; rows += 1) for (const skip of [0, 1]) {
			const { squares, drawn } = margin(cols, rows, 8, skip, extras);
			need(squares.length === cols * rows && new Set(squares.map((s) => `${s.col},${s.row}`)).size === cols * rows, 'every square once');
			const under = new Set();
			const firsts = new Set(drawn.map((one) => `${one.col},${one.row}`));
			for (const one of drawn) {
				need(one.row > skip && one.col >= 1 && one.col + one.cols - 1 <= cols && one.row + one.rows - 1 <= rows, `${one.extra.sprite} leaves the squares`);
				for (let r = 0; r < one.rows; r += 1) for (let c = 0; c < one.cols; c += 1) {
					need(!under.has(`${one.col + c},${one.row + r}`), `${one.extra.sprite} is over another`);
					under.add(`${one.col + c},${one.row + r}`);
				}
			}
			for (const s of squares) {
				const at = `${s.col},${s.row}`;
				const said = (s.row - 1) * 8 + 8 - cols + s.col;
				need(s.number === (under.has(at) && !firsts.has(at) ? null : said), `square ${at} says ${s.number}`);
			}
		}
	}
	need(margin(3, 5, 8, 1, BESIDE.winter).drawn.length === 2, 'both stand beside a project that has the room');
	const summerOnly = ['redclover', 'knapweed', 'cornflower', 'daisy', 'bumblebee'];
	need(!BESIDE.winter.some((one) => summerOnly.includes(one.sprite)), 'no flower of summer in winter');
	const things = [{ id: 'b', created_at: '2026-01-02' }, { id: 'a', created_at: '2026-01-02' }, { id: 'c', created_at: '2026-01-01' }];
	need(numberOf('c', things) === 1 && numberOf('a', things) === 2 && numberOf('b', things) === 3 && numberOf('z', things) === null, 'numbered as they were made');
}
if (clause === 'tick') {
	const { tick } = await import(process.env.OO_WORDS);
	const body = '# Title\n- [ ] one\n```\n- [ ] in code\n```\n> 1. [x] two\n- plain\n* [X] three  \nend';
	need(tick(body, 0, 3) === body.replace('- [ ] one', '- [x] one'), 'the first box');
	need(tick(body, 1, 3) === body.replace('> 1. [x] two', '> 1. [ ] two'), 'the second, unticked, past the code');
	need(tick(body, 2, 3) === body.replace('* [X] three', '* [ ] three'), 'the third');
	need(tick(body, 0, 4) === null && tick(body, 3, 3) === null && tick(body, -1, 3) === null, 'a guess changes nothing');
}
console.log(`PASS ${clause}`);
"""


def test_st10_the_squares_beside_a_page():
    run_ts({"OO_MARGIN": f"{_GARDEN}/margin.ts", "OO_HOME": f"{_GARDEN}/homeSheet.ts"}, _PAGES_DRIVER, "margin")


def test_st11_a_tick_changes_its_own_box_and_nothing_else():
    run_ts({"OO_WORDS": "frontend/src/lib/notes/words.ts"}, _PAGES_DRIVER, "tick")


_NOTE_PROBE = """<script>
	import { encodeNoteBody } from '$lib/api/notes';
	import { noteDocument } from '$lib/notes/document';
	const of = (title, body) => noteDocument({ id: 'n', title, body_crdt_b64: encodeNoteBody(body) });
	const words = '# Sol\\n\\n- [x] \\u00e9t\\u00e9';
	const all = [of('Lecture : a/b', words), of('', words), of('x'.repeat(300), '')];
</script>
<pre>{JSON.stringify(all)}</pre>
"""


def test_st12_a_note_goes_to_a_chat_as_a_document():
    import html

    path = "frontend/src/oo_probe/NoteDocument.svelte"
    server = ssr()
    if not (server.root / "src/oo_probe/NoteDocument.svelte").exists():
        server.plant(path, _NOTE_PROBE)
    shown = server.render(path).html
    named, bare, long = json.loads(html.unescape(re.search(r"<pre>(.*?)</pre>", shown, re.S).group(1)))
    words = "# Sol\n\n- [x] \u00e9t\u00e9"
    assert named["content"] == words and named["size_bytes"] == len(words.encode()), named
    assert re.fullmatch(r"Lecture +a b\.md", named["filename"]) and named["extension"] == ".md", named
    assert len(bare["filename"]) > len(".md") and len(long["filename"]) <= 83 and long["content"] == "", (bare, long)
    home = read("frontend/src/routes/(app)/(use)/+page.svelte")
    assert "searchParams.get('note')" in home and "!one.deleted" in home, "Home reads the note the address names"
    assert re.search(r"given = noteDocument\(note, saver\.held\(note\.id\)\)", home) and "{given}" in home, "and gives it to the message field"


def test_st13_a_chat_started_in_a_project_is_in_it_before_its_message():
    store = read("frontend/src/lib/stores/conversations.ts")
    body = store[store.index("export async function createConversationIn("):]
    body = body[:body.index("\n}\n")]
    steps = [body.index(step) for step in ("await createNewConversation()", "await place(id)", "await deleteConv(id)", "throw err", "return id")]
    assert steps == sorted(steps), "made, placed, and removed when it could not be placed"
    composer = "frontend/src/lib/components/projects/ProjectComposer.svelte"
    callers = [p for p in files((".svelte", ".ts")) if "createConversationIn(" in read(p)]
    assert sorted(callers) == sorted([composer, "frontend/src/lib/stores/conversations.ts"]), callers
    text = read(composer)
    start = text[text.index("async function start("):text.index("onMount(")]
    made = start.index("await createConversationIn((made) => linkConversation(projectId, made))")
    assert made < start.index("holdMessage(") < start.index("await goto(") and "return false" in start, start


def test_st14_preferences_shows_one_section_at_a_time_on_the_sheet():
    import test_workshop_pages_contracts as pages

    root = pages._hub_page("use")
    sections = [e for e in root.iter("section") if "oo-hub-section" in (e.get("class") or "").split()]
    shown = [e for e in sections if not e.has("hidden")]
    links = [a for a in root.iter("a") if (a.get("href") or "").startswith("/preferences?s=")]
    assert len(sections) == len(links) >= 5 and len(shown) == 1, (len(sections), len(links), len(shown))
    current = [a for a in links if a.has("aria-current")]
    assert len(current) == 1 and shown[0].get("aria-labelledby") == "oo-hub-" + current[0].get("href").split("=")[1]
    hub = read(pages._HUB)
    assert "s.groups.some((g) => g.id === target)" in hub, "a link to one setting shows the section that holds it"
