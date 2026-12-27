"""Contracts for what the garden's drawings do, the accent the reader chooses, and a run that can be read again.

  * GD1 -- ONE FILE FOR THE ACCENTS: st1 of tests/test_sheet_style_contracts.py holds with it, and it declares, for each
    accent the theme path offers and for day and night, the five roles that carry an accent and no other.
  * GD2 -- THE PRE-RENDER AND THE THEME PATH AGREE ON THE ACCENT, for every stored choice, one nobody offers included.
  * GD3 -- EVERY ACCENT READS, in both styles, by day and by night: the design's pairs, the drawn pairs, the marks.
  * GD4 -- THE CATALOG HOLDS 58 GROUPS, the accent among the Appearance ones (st8, one more).
  * GD5 -- THE TWO CENSUSES THAT LEANT ON A PALETTE STILL CATCH A LOW PAIR: ds21 and sh22, their samples made low by
    what they hold and no longer by the palette of the day.
  * GD6 -- EACH TAB OF THE INSPECTOR AND OF AUTOMATE HAS ITS PANEL: cm8, the runs' panel in the place of the one that
    started pipelines nothing ran.
  * GD7 -- EVERY DRAWING BESIDE A PAGE LEADS SOMEWHERE that exists, and says where in words.
  * GD8 -- EVERY MOVING DRAWING IS THE SIZE ITS TABLE SAYS, by day and by night.
  * GD9 -- A KEPT RUN READS AS THE STREAM DID, a draft counts as writing, and a new pipeline's id is its own.
  * GD10 -- A STEP WHOSE TEXT WAS KEPT IS A BUTTON that says whether it is open; the others are words.
  * GD11 -- WHAT A PROJECT'S PAGE SAYS AND DOWNLOADS: ld27 and pf11, read where the project's page keeps them now.

Local-only. Needs Node >= 22.6 and ``frontend/node_modules``.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_design_tokens_contracts as _ds  # noqa: E402
import test_project_context_words_contracts as _words  # noqa: E402
import test_sheet_style_contracts as _st  # noqa: E402
from _colour import contrast, over  # noqa: E402
from _frontend import REPO, read, run_ts, ssr  # noqa: E402

BUDGET_S = {
    "test_gd1_one_file_for_the_accents": 25.0,
    "test_gd2_the_prerender_and_the_theme_path_agree_on_the_accent": 25.0,
    "test_gd3_every_accent_reads_in_both_styles": 60.0,
    "test_gd4_the_catalog_holds_58_groups": 15.0,
    "test_gd5_the_two_censuses_still_catch_a_low_pair[drawn]": 40.0,
    "test_gd5_the_two_censuses_still_catch_a_low_pair[stop]": 10.0,
    "test_gd6_each_tab_has_its_panel": 10.0,
    "test_gd7_every_drawing_leads_somewhere": 40.0,
    "test_gd8_every_moving_drawing_is_the_size_its_table_says": 8.0,
    "test_gd9_a_kept_run_reads_as_the_stream_did": 8.0,
    "test_gd10_a_step_whose_text_was_kept_is_a_button": 40.0,
    "test_gd11_what_a_projects_page_says_and_downloads[index]": 10.0,
    "test_gd11_what_a_projects_page_says_and_downloads[files]": 10.0,
    "test_gd12_what_a_reply_waits_on_is_the_last_thing_of_the_thread": 5.0,
    "test_gd13_a_link_to_a_section_shows_it_where_the_page_holds_them_all": 5.0,
    "test_gd15_a_beetle_rolls_its_ball_under_a_plain_reply_and_never_slips": 5.0,
    "test_gd14_a_drawing_goes_on_while_words_arrive_and_the_waiting_line_is_plain": 5.0,
}

_ACCENTS = "frontend/src/styles/accents.css"
_FIVE_ROLES = {"tint-1", "primary", "on-primary", "primary-ink", "syn-keyword"}
_LIB = "frontend/src/lib"

no_engine, owned, world, chat = _words.no_engine, _words.owned, _words.world, _words.chat


def _offered():
    """The accents the theme path offers, its first (the style's own) left out."""
    listed = re.search(r"export const ACCENTS[^=]*= \[([^\]]*)\]", read(f"{_LIB}/theme/apply.ts")).group(1)
    names = re.findall(r"'(\w+)'", listed)
    assert names[0] == "own" and len(names) >= 5, names
    return names[1:]


def _accents():
    """``{accent: {day or night: {role: value}}}`` as the accents' file declares them."""
    out = {}
    for selector, body, context in _ds._rules(read(_ACCENTS)):
        name, pid = (re.search(rf'data-oo-{one}="([\w-]+)"', selector).group(1) for one in ("accent", "theme"))
        parts = [part.strip() for part in selector.split(",")]
        assert not context and parts == [
            f'[data-oo-accent="{name}"][data-oo-accent][data-oo-theme="{pid}"][data-oo-theme]',
            f':root[data-oo-accent="{name}"] [data-oo-theme="{pid}"]:not([data-oo-accent])',
        ], parts
        declared = _ds._declarations(body)
        assert all(one.startswith(_ds._ROLE_PREFIX) for one, _ in declared) and len(dict(declared)) == len(declared)
        assert pid not in out.setdefault(name, {}), (name, pid)
        out[name][pid] = {one.removeprefix(_ds._ROLE_PREFIX): value for one, value in declared}
    return out


def test_gd1_one_file_for_the_accents():
    _st._again(_st, "test_st1_five_palette_files_and_no_colour_elsewhere", {
        "assert path in _FIVE.values() or not": f'assert path in (*_FIVE.values(), "{_ACCENTS}") or not',
        "exclude=tuple(_FIVE.values())": f'exclude=(*_FIVE.values(), "{_ACCENTS}")',
        "sources = _ds._sources(_ds._EVERY)\n":
            f'sources = _ds._sources(_ds._EVERY)\n        assert sources.pop("{_ACCENTS}")\n',
    })()
    accents = _accents()
    assert list(accents) == _offered(), list(accents)
    for name, by in accents.items():
        assert set(by) == {"day", "night"} and all(set(roles) == _FIVE_ROLES for roles in by.values()), (name, by)
    assert "@import './accents.css';" in read("frontend/src/styles/theme.css")


def test_gd2_the_prerender_and_the_theme_path_agree_on_the_accent():
    rows, offered = [], _offered()
    for palette in ("day", "night", "high-contrast", None):
        for style in (None, "classic"):
            for blocked in (False, True):
                for accent in (None, "own", *offered, "magenta", "constructor"):
                    row = _ds._row(palette, None, "light", blocked, next(iter(_ds._SIZES)), len(rows))
                    rows.append({**row, "stored": {**row["stored"], "oo-style": style, "oo-accent": accent}})
    out = _ds._node("matrix", {"rows": rows})
    assert len(out) == len(rows) >= 100
    wrong = []
    for row, result in zip(rows, out):
        pre, post, kept = result["pre"], result["post"], row["stored"]["oo-accent"]
        shown = pre["state"]["attributes"].get("data-oo-accent")
        if (pre["threw"] or post["threw"] or pre["writes"] or post["writes"] or pre["state"] != post["state"]
                or shown != (kept if kept in offered and not row["blocked"] else "own")):
            wrong.append((row["stored"], row["blocked"], shown, post["state"]))
    assert not wrong, f"{len(wrong)} rows: {json.dumps(wrong[:3])}"


def test_gd3_every_accent_reads_in_both_styles():
    tokens = _ds._derivation()
    with _st._palette_files(_st._FIVE):
        paints, _ = _ds._tree_paints()
    low, seen = [], 0
    for style, palettes in (("sheet", _st._sheet_palettes()), ("classic", _ds._palettes())):
        for name, by in _accents().items():
            worn = {pid: ({**palettes[pid][0], **roles}, palettes[pid][1]) for pid, roles in by.items()}
            pairs, one = _ds._contrast_failures(tokens, worn)
            drawn, two = _ds._pair_findings(paints, tokens, worn)
            assert pairs >= 214 and drawn >= 300, (pairs, drawn)
            low += [f"{style} {name}: {said}" for said in (*one, *two)]
            for pid, (roles, scheme) in worn.items():
                resolver = _ds._colour_resolver(tokens, roles, scheme, pid)
                for ink in _ds._MARK_TOKENS:
                    for ground in _ds._MARK_GROUNDS:
                        base = resolver.colour(ground)
                        if contrast(over(resolver.colour(ink), base), base) < 3.0:
                            low.append(f"{style} {name}: {pid}: {ink} on {ground}")
            seen += 1
    assert seen == 2 * len(_offered()) and not low, low[:12]
    roles, scheme = _ds._palettes()["day"]
    pale = {"day": ({**roles, "primary": "#A9C6AC", "primary-ink": "#A9C6AC"}, scheme)}
    assert _ds._contrast_failures(tokens, pale)[1], "a planted pale accent is caught"


def test_gd4_the_catalog_holds_58_groups(monkeypatch):
    changes = {
        '"appearance-garden", "appearance-componion")': '"appearance-garden", "appearance-componion", "appearance-accent")',
        "== 57, f\\\"the catalog holds its 57 groups": "== 58, f\\\"the catalog holds its 58 groups",
        "'counts[\"use\"] == 14'": "'counts[\"use\"] == 15'",
        "== 57 and len(live) == 56": "== 58 and len(live) == 57",
    }
    _st._again(_st, "test_st8_the_three_new_settings_have_their_place", changes)(monkeypatch)


@pytest.mark.parametrize("half", ("drawn", "stop"))
def test_gd5_the_two_censuses_still_catch_a_low_pair(half):
    if half == "stop":
        import test_shell_contracts as shell

        _st._again(shell, "test_sh22_the_stop_label_reaches_four_and_a_half_to_one_on_every_ground",
                   {"var(--oo-fg-stop) 8%,": "var(--oo-fg-stop) 40%,"})()
        return
    # The sample's own palettes: a status ink that is too near the text an accent carries.
    held = "_, caught = _pair_findings(paints, tokens, palettes)\n"
    near = ("_, caught = _pair_findings(paints, tokens, {pid: ({**roles, 'stop-ink': '#808080', 'warn-ink': '#808080'},"
            " scheme) for pid, (roles, scheme) in palettes.items()})\n")
    _st._again(_ds, "test_ds21_the_pairs_the_components_draw_pass_in_every_palette", {held: near})()


def test_gd6_each_tab_has_its_panel():
    import test_chat_surface_contracts as surface

    _st._again(surface, "test_cm8_every_panel_has_its_tab", {
        '("PipelinePanel", "ExecPipelinePanel",': '("ExecPipelinePanel", "RunsPanel",',
    })()
    gone = ("components/panels/PipelinePanel.svelte", "components/panels/PipelineStepEditor.svelte", "api/pipelines.ts")
    assert not [one for one in gone if (REPO / _LIB / one).exists()]


_DOORS_PROBE = """<script lang="ts">
	import { doorOf } from '$lib/garden/doors';
	import { GARDEN } from '$lib/garden/homeSheet';
	import { BESIDE } from '$lib/garden/margin';
	import { DESTINATIONS } from '$lib/nav/destinations';
	const drawn = [...Object.values(GARDEN).flatMap((one) => one.extras), ...Object.values(BESIDE).flat()];
	const doors = Object.fromEntries(drawn.map((one) => [one.sprite, doorOf(one.sprite)]));
	const ready = DESTINATIONS.filter((one) => one.ready).map((one) => one.href);
</script>
<pre>{JSON.stringify({ doors, ready })}</pre>
"""


def test_gd7_every_drawing_leads_somewhere():
    import html

    server = ssr()
    if not (server.root / "src/oo_probe/Doors.svelte").exists():
        server.plant("frontend/src/oo_probe/Doors.svelte", _DOORS_PROBE)
    told = json.loads(html.unescape(re.search(r"<pre>(.*?)</pre>", server.render("frontend/src/oo_probe/Doors.svelte").html, re.S)[1]))
    doors, ready = told["doors"], told["ready"]
    assert len(doors) >= 12 and all(doors.values()), {name for name, door in doors.items() if not door}
    for name, door in doors.items():
        assert door["name"].strip() and door["href"].split("?")[0] in ready, (name, door)
    assert doors["worm"]["name"] == "Knowledge" and doors["mushroom"]["name"] == "Memory", doors
    assert re.search(r"id: 'memory'", read(f"{_LIB}/settings/catalog.ts")), "the section the mushroom opens"

    square = "frontend/src/lib/components/sheet/DrawnSquare.svelte"
    worm = server.render(square, {"extra": {"sprite": "worm", "label": "Earthworm", "scale": 2}, "number": 7}).html
    assert re.search(r'<a [^>]*href="/workshop/knowledge"', worm) and "Knowledge" in worm, worm
    assert "mycelium.png" in worm, "the worm is among the mycelium's threads"
    bird = server.render(square, {"extra": {"sprite": "ladybird", "label": "Ladybird", "scale": 2}, "number": 8}).html
    assert "mycelium.png" not in bird and 'href="/workshop/verify"' in bird, bird


_STRIPS_DRIVER = r"""
const strips = await import(process.env.OO_STRIPS);
console.log('RESULT ' + JSON.stringify({ sheets: strips.SHEETS }));
console.log('PASS strips');
"""


def test_gd8_every_moving_drawing_is_the_size_its_table_says():
    from PIL import Image

    out = run_ts({"OO_STRIPS": f"{_LIB}/garden/strips.ts"}, _STRIPS_DRIVER, "strips")
    told = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    sizes = {name: (one["w"] * one["cols"], one["h"] * len(one["rows"])) for name, one in told["sheets"].items()}
    for name, one in told["sheets"].items():
        rows = [row for row, _, _ in one["rows"].values()]
        assert rows == list(range(len(rows))) and all(frames <= one["cols"] for _, frames, _ in one["rows"].values()), name
    for part in ("day", "night"):
        drawn = {one.stem: one for one in (REPO / "frontend/static/strips" / part).glob("*.png")}
        assert set(drawn) == set(sizes), (part, sorted(drawn))
        for name, size in sizes.items():
            with Image.open(drawn[name]) as image:
                assert image.size == size, (part, name, image.size, size)


def test_gd14_a_drawing_goes_on_while_words_arrive_and_the_waiting_line_is_plain():
    strip = read(f"{_LIB}/components/sheet/Strip.svelte")
    keys = re.findall(r"\{#key ([^}]+)\}", strip)
    assert keys == ["drawing"] and "$: drawing = JSON.stringify(played);" in strip, (
        f"an object as the key is new at every update, and its drawing starts over at each word: {keys}"
    )
    status = read(f"{_LIB}/components/chat/StreamingStatus.svelte")
    waiting = status[status.index("{:else if waiting !== null}"):status.index('<p class="sr-only" role="status">')]
    assert re.sub(r"\s+", " ", waiting).startswith('{:else if waiting !== null} <p class="oo-waiting"> {#if onion} <PixelStrip'), (
        f"one line: the onion beside its words, in every style: {waiting}"
    )
    bed = read(f"{_LIB}/components/sheet/RunBed.svelte")
    style = bed[bed.index("<style>"):]
    assert "border" not in style and "background-image" not in bed and "Soil" not in bed, "a frame, or a drawn ground"


_BEETLE_DRIVER = r"""
const strips = await import(process.env.OO_STRIPS);
const progress = await import(process.env.OO_PROGRESS);
const need = (held, said) => { if (!held) { console.error(said); process.exit(1); } };
const waiting = progress.start(0);
need(!strips.rolling(null) && !strips.rolling(waiting), 'nothing rolls before the first word: the onion waits');
const plain = progress.observe(waiting, { type: 'token', content: 'Onions' }, 10);
need(plain.writing && strips.rolling(plain), 'the words of a plain reply come: it rolls');
const ended = progress.observe(plain, { type: 'done', content: 'Onions', metadata: {} }, 20);
need(ended.end !== null && !strips.rolling(ended), 'the reply is over');
const step = { state: 'running', index: 0, label: 'Plan' };
need(!strips.rolling({ ...plain, runs: [{ parent: null, steps: [step] }] }), 'a run of steps has its own drawing');
need(strips.rolling({ ...plain, runs: [{ parent: null, steps: [] }] }), 'a run with no step is none');
const [, frames, ms] = strips.SHEETS.beetle.rows.roll;
console.log('RESULT ' + JSON.stringify({ turn: frames * ms, w: strips.SHEETS.beetle.w }));
console.log('PASS beetle');
"""


def test_gd15_a_beetle_rolls_its_ball_under_a_plain_reply_and_never_slips():
    from PIL import Image

    out = run_ts({"OO_STRIPS": f"{_LIB}/garden/strips.ts", "OO_PROGRESS": f"{_LIB}/chat/progress.ts"},
                 _BEETLE_DRIVER, "beetle")
    told = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    lane = read(f"{_LIB}/components/sheet/ReplyBeetle.svelte")
    turns = int(re.search(r"oo-beetle-roll (\d+)ms linear infinite", lane).group(1)) / told["turn"]
    gone = int(re.search(r"translateX\((\d\d+)px\)", lane).group(1))
    # The ball, measured on the drawing: the widest run of the row through its middle, right of the beetle.
    with Image.open(REPO / "frontend/static/strips/day/beetle.png") as image:
        cell = image.convert("RGBA").crop((0, 0, told["w"], image.height))
    rows = [y for y in range(cell.height) if cell.getpixel((23, y))[3]]
    around = 3.1416 * (rows[-1] - rows[0]) * 2
    assert turns == int(turns) and abs(gone / turns - around) < 6, f"{gone / turns} px a turn for a ball {around} px around"
    assert lane.count("animation: none;") == 2, "reduced motion holds it still"
    page = read("frontend/src/routes/(app)/(use)/chat/[id]/+page.svelte")
    assert page.index("isStreaming={true}") < page.index("<ReplyBeetle {loader} />") < page.index("<ToolAsk"), "under the reply"


_RUN_DRIVER = r"""
const progress = await import(process.env.OO_PROGRESS);
const kept = await import(process.env.OO_KEPT);
const kinds = await import(process.env.OO_KINDS);
const need = (held, said) => { if (!held) { console.error(said); process.exit(1); } };
const steps = [
	{ index: 0, label: 'Plan', step_type: 'think', state: 'done', model: 'm', reason: null, duration_ms: 900, output: 'A plan.' },
	{ index: 1, label: 'Draft', step_type: 'direct', state: 'failed', model: null, reason: 'the model stopped', duration_ms: null, output: '' },
	{ index: 2, label: 'Edit', step_type: 'direct', state: 'not_run', model: null, reason: null, duration_ms: null, output: '' }
];
const frames = kept.framesOf({ id: 'g', name: 'G', steps });
const asDone = progress.observe(progress.start(0), { type: 'done', content: '', metadata: { steps: frames, duration_ms: 900, cancelled: false } }, 0);
need(asDone.runs.length === 1 && asDone.runs[0].steps.map((one) => one.label).join() === 'Plan,Draft,Edit', 'every kept step is read again, the first one too');
need(frames.length === 3 && frames.every((f, i) => f.index === i && f.total === 3 && f.name === 'G'), 'one frame a step');
need(frames[1].reason === 'the model stopped' && frames[0].duration_ms === 900, 'the reason and the time');
need(kept.spentBy({ id: 'g', name: 'G', steps }) === 900, 'the time measured');
need(kept.spentBy({ id: 'g', name: 'G', steps: [steps[1]] }) === null, 'no time measured');
need(kinds.idFor('My review', []) === 'my-review', 'an id from the name');
need(kinds.idFor('My review', ['my-review', 'my-review-2']) === 'my-review-3', 'never one that is taken');
need(kinds.idFor('\u00c9t\u00e9 !', []) === 'ete' && kinds.idFor('??', []) === 'pipeline', 'accents, and no letter at all');
need(kinds.kindName('web_search') === 'Search the web' && kinds.kindName('new_kind') === 'new kind', 'a kind in words');
console.log('PASS run');
"""


def test_gd9_a_kept_run_reads_as_the_stream_did():
    run_ts({"OO_PROGRESS": f"{_LIB}/chat/progress.ts", "OO_KEPT": f"{_LIB}/chat/keptRun.ts",
            "OO_KINDS": f"{_LIB}/chat/stepKinds.ts"}, _RUN_DRIVER, "run")
    from opti_oignon.pipelines import VALID_STEP_TYPES

    kinds = re.findall(r"^\t(\w+): \{ name:", read(f"{_LIB}/chat/stepKinds.ts"), re.M)
    assert set(kinds) == set(VALID_STEP_TYPES), "a kind of step the interface has no words for"


def test_gd10_a_step_whose_text_was_kept_is_a_button():
    step = {"label": "Plan", "state": "done", "stepType": "think", "given": [], "durationMs": 900, "reason": None,
            "done": None, "total": None, "unit": None, "progress": None}
    run = {"id": "r", "name": "G", "since": 0, "steps": [{**step, "index": 0}, {**step, "index": 1, "label": "Edit"}]}
    path = "frontend/src/lib/components/chat/StepList.svelte"
    shown = ssr().render(path, {"run": run, "readable": [0], "read": 0, "region": "run-text"}).html
    buttons = re.findall(r"<button[^>]*>(.*?)</button>", shown, re.S)
    assert [one.strip() for one in buttons] == ["Plan"], shown
    assert 'aria-expanded="true"' in shown and 'aria-controls="run-text"' in shown, shown
    plain = ssr().render(path, {"run": run}).html
    assert "<button" not in plain and "Plan" in plain and "Edit" in plain, plain


@pytest.mark.parametrize("half", ("index", "files"))
def test_gd11_what_a_projects_page_says_and_downloads(half, request, monkeypatch):
    if half == "index":
        _st._again(_words, "test_ld27_the_projects_panel_reads_the_index_answers", {
            '(_FRONT / "components" / "panels" / "ProjectDetail.svelte")':
                '(_FRONT / "components" / "projects" / "ProjectQuestion.svelte")',
        })(request.getfixturevalue("chat"), monkeypatch)
        return
    import test_project_forgetting_contracts as forgetting

    _st._again(forgetting, "test_pf11_the_panel_names_the_projects_apart", {
        "components/panels/ProjectDetail.svelte": "components/projects/ProjectOutputs.svelte",
    })()
    page = read(f"{_LIB}/components/panels/ProjectDetail.svelte")
    assert "<ProjectOutputs" in page and "<ProjectQuestion" in page, "the page shows both"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_gd12_what_a_reply_waits_on_is_the_last_thing_of_the_thread():
    """The thread scrolls to its end: the question stands under the words a step has already written."""
    page = read("frontend/src/routes/(app)/(use)/chat/[id]/+page.svelte")
    ask = page.index("<ToolAsk request={$streamingAsk} />")
    assert page.count("<ToolAsk") == 1
    assert page.index("streamContent={words}") < ask < page.index("bind:this={bottomSentinel} />")


def test_gd13_a_link_to_a_section_shows_it_where_the_page_holds_them_all():
    """A phone and Linen draw every section of Preferences on one page: the mushroom's link still shows Memory."""
    hub = read(f"{_LIB}/components/settings/SettingsHub.svelte")
    arrive = hub.split("function arrive(", 1)[1].split("\n\t}\n", 1)[0]
    assert "else if (held && wanted && !listed) revealSection(held.id);" in arrive, arrive
    reveal = hub.split("function revealSection(", 1)[1].split("\n\t}\n", 1)[0]
    assert "getElementById(`oo-hub-${id}`)" in reveal and "() => section.scrollIntoView();" in reveal, reveal
    assert "new ResizeObserver(show)" in reveal and "grown.observe(section.parentElement);" in reveal, "a panel that loads moves it away"
    assert "window.addEventListener(move, release" in reveal, "the page is held against the reader"
    assert "id={`oo-hub-${s.id}`}>{s.label}</h2>" in hub
    assert "href: '/preferences?s=memory'" in read(f"{_LIB}/garden/doors.ts")
