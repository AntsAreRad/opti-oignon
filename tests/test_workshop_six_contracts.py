"""The Workshop is six pages: what is used first, what is good as it is last, and nothing lost on the way.

  * WK1 -- SIX PAGES IN THE MENU; a page reached from another is found by a search and is no entry of a menu.
  * WK2 -- EVERY GROUP HAS ONE PART of its page, every part something to show, and a part that leads elsewhere leads to
    a page of its own.
  * WK3 -- THE OLD ADDRESSES LAND: the two pages that became one, each group where it went.
  * WK4 -- THE OVERVIEW SAYS WHAT WAS READ: a figure that was not is said so, and what is worth a look has its reason.
  * WK5 -- A PART IS NAMED BY THE ADDRESS, a group's address shows its part, and the parts not shown keep their drafts.
  * WK6 -- WHAT THE TEN PAGES HELD STILL HOLDS under the new names: the contracts named in ``_AGAIN``, deselected by name
    in ``pyproject.toml``, run again with only what moved changed, each change found exactly once.
  * WK7 -- THE MARK IS A CUT ONION IN LINES (CN3 again): no fill, no colour and no ground of its own, in the ink around it.
  * WK9 -- EVERY GROUP HAS ITS NEW PAGE (TE4 again): those of the two pages that became one, each where it went.
  * WK10 -- A CLOSED REGISTRATION NAMES THE PAGE (DK4 again) as the menu now does.

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_navigation_contracts as _nav  # noqa: E402
import test_sheet_style_contracts as _st  # noqa: E402
from _frontend import read, run_ts  # noqa: E402
from test_plugin_digest_and_closed_registration_contracts import (
    world,  # noqa: E402, F401 - a fixture
)

BUDGET_S = {
    "test_wk1_six_pages_in_the_menu": 6.0,
    "test_wk2_every_group_has_one_part": 6.0,
    "test_wk3_the_old_addresses_land": 6.0,
    "test_wk4_the_overview_says_what_was_read": 6.0,
    "test_wk5_a_part_is_named_by_the_address": 2.0,
    "test_wk7_the_mark_is_a_cut_onion_in_lines": 1.0,
    "test_wk9_every_group_has_its_new_page": 15.0,
    "test_wk10_a_closed_registration_names_the_page": 10.0,
    "test_wk6_what_the_ten_pages_held[nv4]": 20.0,
    "test_wk6_what_the_ten_pages_held[nv6]": 20.0,
    "test_wk6_what_the_ten_pages_held[nv19]": 20.0,
    "test_wk6_what_the_ten_pages_held[nv20]": 20.0,
    "test_wk6_what_the_ten_pages_held[nv12]": 20.0,
    "test_wk6_what_the_ten_pages_held[sh24]": 20.0,
    "test_wk6_what_the_ten_pages_held[pf24]": 20.0,
    "test_wk6_what_the_ten_pages_held[pf31]": 20.0,
    "test_wk6_what_the_ten_pages_held[mb2]": 20.0,
    "test_wk6_what_the_ten_pages_held[mb6]": 20.0,
    "test_wk6_what_the_ten_pages_held[gd7]": 20.0,
    "test_wk6_what_the_ten_pages_held[pf1]": 20.0,
}

_DRIVER = """
const D = await import(process.env.OO_DEST);
const C = await import(process.env.OO_CATALOG);
const L = await import(process.env.OO_LEGACY);
const O = await import(process.env.OO_OVER);
const input = JSON.parse(process.env.OO_INPUT);
const shown = D.visibleDestinations(D.DESTINATIONS, { componion: true });
const groups = [...C.SETTINGS_SECTIONS.flatMap((one) => one.groups), ...C.INLINE_GROUPS].filter((one) => one.space === 'workshop');
console.log('RESULT ' + JSON.stringify({
	menu: D.menuOf(shown).filter((one) => one.space === 'workshop').map((one) => [one.label, one.href]),
	apart: shown.filter((one) => one.within).map((one) => [one.id, one.within]),
	ids: D.DESTINATIONS.map((one) => one.id),
	placed: groups.map((one) => [one.id, one.section]), parts: C.WORKSHOP_PARTS, intros: Object.keys(C.WORKSHOP_INTROS),
	holding: [C.partHolding('models', 'cascading'), C.partHolding('models', 'nothing'), C.partHolding('observability', 'cache')],
	landed: (input.old ?? []).map((url) => L.legacyTarget(new URL(url, 'http://localhost'), C)),
	over: (input.figures ?? []).map((one) => ({ tiles: O.tilesOf(one).map((tile) => [tile.said, tile.more]), looks: O.looksOf(one).map((look) => [look.title, look.said]),
		aside: O.asideOf(one), rows: O.rowsOf(one).map((row) => row[1]) }))
}));
console.log('PASS ' + process.argv[2]);
"""


def _told(**given):
    out = run_ts({"OO_DEST": "frontend/src/lib/nav/destinations.ts", "OO_CATALOG": "frontend/src/lib/settings/catalog.ts",
                  "OO_LEGACY": "frontend/src/lib/nav/legacy.ts", "OO_OVER": "frontend/src/lib/workshop/overview.ts"},
                 _DRIVER, "workshop", env={"OO_INPUT": json.dumps(given)})
    return json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])


def test_wk1_six_pages_in_the_menu():
    told = _told()
    assert told["menu"] == [["Overview", "/workshop"], ["Models", "/workshop/models"], ["Extensions", "/workshop/extensions"],
                            ["Safety", "/workshop/security"], ["Devices and copies", "/workshop/devices"],
                            ["Activity", "/workshop/observability"]]
    assert told["apart"] == [["benchmarks", "models"], ["knowledge", "memory"], ["verify", "memory"]]
    assert {within for _, within in told["apart"]} <= set(told["ids"])
    assert "menuOf(visibleDestinations(DESTINATIONS," in read("frontend/src/lib/components/layout/Sidebar.svelte")
    assert "menuOf" not in read("frontend/src/lib/components/palette/CommandPalette.svelte"), "a search finds them all"
    memory = read("frontend/src/routes/(app)/(use)/memory/+page.svelte")
    assert 'href="/workshop/knowledge"' in memory and 'href="/workshop/verify"' in memory


def test_wk2_every_group_has_one_part():
    told = _told()
    placed = {}
    for group, section in told["placed"]:
        placed.setdefault(section, []).append(group)
    assert set(placed) == {"models", "extensions", "security", "devices", "observability", "knowledge"}
    for section, parts in told["parts"].items():
        listed = [group for part in parts for group in part.get("groups", [])]
        assert sorted(listed) == sorted(placed[section]), section
        assert len({part["id"] for part in parts}) == len(parts) and parts[0].get("groups"), section
        for part in parts:
            assert bool(part.get("groups")) != bool(part.get("page")), (section, part)
            assert not part.get("page") or [part["page"], section] in told["apart"], (section, part)
    assert all(section in told["parts"] or len(groups) <= 4 for section, groups in placed.items()), placed
    assert told["holding"] == ["fine", None, None]
    assert set(told["intros"]) == set(placed), "each page says what it is"


def test_wk3_the_old_addresses_land():
    lands = {
        "/workshop/network": "/workshop/devices", "/workshop/backup": "/workshop/devices",
        "/workshop/network?g=proxy": "/workshop/security?g=proxy",
        "/workshop/network?g=remote-access": "/workshop/security?g=remote-access",
        "/workshop/network?g=device-sync": "/workshop/devices?g=device-sync",
        "/workshop/backup?g=your-data": "/workshop/devices?g=your-data",
        "/workshop/backup?g=conversation-config-maintenance": "/workshop/devices?g=conversation-config-maintenance",
        "/workshop/backup?g=nothing&q=x": "/workshop/devices?g=nothing&q=x",
        "/settings?section=network": "/workshop/security", "/settings?section=data": "/workshop/devices",
        "/settings?tab=backup": "/workshop/devices?g=backup-restore",
        "/workshop/models": None, "/workshop/devices": None, "/workshop/networks": None,
    }
    assert dict(zip(lands, _told(old=list(lands))["landed"], strict=True)) == lands
    for name in ("network", "backup"):
        page = read(f"frontend/src/routes/(app)/(workshop)/workshop/{name}/+page.ts")
        assert "redirect(308, legacyTarget(url, catalog)" in page, name


def test_wk4_the_overview_says_what_was_read():
    unread = {"models": None, "inHand": None, "plugins": None, "skills": None, "drafts": None, "mode": None, "devices": None,
              "requests": None, "card": None, "memoryFree": None, "disk": None, "missing": []}
    full = {"models": 9, "inHand": ["small"], "plugins": 1, "skills": 11, "drafts": 2, "mode": "daily", "devices": 0,
            "requests": 38, "card": {"used": 5.4, "of": 8}, "memoryFree": 39.2, "disk": {"free": 25, "of": 1700},
            "missing": ["semantic_cache"]}
    roomy = {**full, "drafts": 0, "missing": [], "disk": {"free": 400, "of": 1700}, "mode": "bulbe", "inHand": []}
    nothing, some, well = _told(figures=[unread, full, roomy])["over"]
    assert nothing == {"tiles": [["Not read", ""]] * 5, "looks": [], "aside": "not all could be read", "rows": ["Not read"] * 3}
    assert some["tiles"] == [["9 models on this PC", "small in hand"], ["1 plugin, 11 skills", "2 waiting for you"],
                             ["Daily mode", ""], ["No other device", ""], ["38 requests in a day", ""]]
    assert some["looks"] == [["The disk is nearly full", "25 GB left of 1.7 TB"],
                             ["2 skills wait for you", "The agent wrote them: read each before it is used"],
                             ["A part of the app is not there", "semantic cache"]]
    assert some["aside"] == "three things to see" and some["rows"] == ["5.4 GB of 8.0 GB", "39 GB free", "25 GB free of 1.7 TB"]
    assert (well["looks"], well["aside"]) == ([], "all is well")
    assert well["tiles"][0][1] == "None in hand now" and well["tiles"][2][0] == "Bulbe: nothing goes out"
    page = read("frontend/src/lib/components/workshop/Overview.svelte")
    assert "Promise.allSettled(asked)" in page and "$securityModeStatus.available ? $securityModeStatus.mode : null" in page
    # Nothing is said before each figure answered.
    assert "{#if read}, <span class=\"oo-title-aside\">{asideOf(said)}</span>{/if}" in page


def test_wk5_a_part_is_named_by_the_address():
    hub = _nav._code("frontend/src/lib/components/settings/SettingsHub.svelte")
    arrive = hub[hub.index("function arrive("):hub.index("afterNavigate(")]
    assert "partHolding(section ?? '', HOST_OF[named] ?? named)) || url?.searchParams.get('t') || ''" in arrive
    assert "<div hidden={away(group.id)}>" in hub and "<div hidden={block.ids.every(away)}>" in hub, "a part is hidden, not dropped"
    tabs = read("frontend/src/lib/components/settings/PageParts.svelte")
    assert "`/workshop/${section}?t=${part.id}`" in tabs and "aria-current={part.id === current ? 'true' : undefined}" in tabs
    assert '<PageParts section="models" current="speed" />' in read(
        "frontend/src/routes/(app)/(workshop)/workshop/benchmarks/+page.svelte")


def _moved(url):
    """Where the old map's address leads now that its page is one of six."""
    for old, new in (("/workshop/network?g=device-sync", "/workshop/devices?g=device-sync"),
                     ("/workshop/network", "/workshop/security"), ("/workshop/backup", "/workshop/devices")):
        if url.startswith(old):
            return new + url[len(old):]
    return url


_REACH = "{#if space === 'workshop' && section === 'security'}{#if shownPart === 'state'}<SecurityGrade />{:else if " \
         "shownPart === 'out'}<NetworkReachability />{/if}{/if}"
# The contract, its half, and what moved in it.
_AGAIN = {
    "nv4": ("navigation", "test_nv4_every_old_url_resolves_to_the_page_that_holds_it", ("map",), {}),
    "nv6": ("navigation", "test_nv6_the_announcer_names_the_visible_destination_from_the_table", ("node",), {
        "ids == [d[\"id\"] for d in shown]": "ids == [d[\"id\"] for d in shown if switch == \"on\" or d[\"id\"] != \"componion\"]"}),
    "nv19": ("navigation", "test_nv19_the_settings_search_reads_both_spaces_and_links_to_the_page", ("node",), {}),
    "nv20": ("navigation", "test_nv20_the_settings_search_finds_a_group_by_its_page_and_its_former_section", ("node",), {
        "\"Security\", \"Plugins & Extensions\"": "\"Safety\", \"Plugins & Extensions\""}),
    "nv12": ("command_palette", "test_nv12_the_palette_is_a_combobox_over_a_grouped_listbox_in_the_modal", ("aria",), {
        "\"Models and inference\"": "\"Safety\""}),
    "sh24": ("shell", "test_sh24_the_network_page_shows_the_server_reachability", (), {
        "network_only.search(sample)": "True", "network_only.search(\n        _markup(_HUB)\n    )": "_REACH in _flat(_markup(_HUB))"}),
    "pf24": ("workshop_pages", "test_pf24_every_group_is_titled_once_at_its_own_level", ("page",), {
        "len(pages) >= 7": "len(pages) == 6"}),
    "pf31": ("workshop_pages", "test_pf31_the_security_page_explains_its_grade", ("page",), {
        "head and security.match(markup, head.end())": "head is None and _REACH in _flat(markup)"}),
    "mb2": ("phone", "test_mb2_a_conversation_and_the_workshop_have_no_bar", (), {"len(out[\"/chat\"][1]) == 4": "len(out[\"/chat\"][1]) == 5"}),
    "mb6": ("phone", "test_mb6_every_phone_header_holds_the_stop", ("/workshop", "Stop all", "Overview"), {}),
    "gd7": ("garden_doors", "test_gd7_every_drawing_leads_somewhere", (), {
        "doors[\"worm\"][\"name\"] == \"Knowledge\" and doors[\"mushroom\"][\"name\"] == \"Memory\"":
            "doors[\"worm\"][\"name\"] == \"Memory\" and doors[\"mushroom\"][\"name\"] == \"About you\"",
        "href=\"/workshop/knowledge\"\', worm) and \"Knowledge\" in worm": "href=\"/memory\"\', worm) and \"Memory\" in worm"}),
    "pf1": ("page_frame", "test_pf1_every_page_names_the_tab", (), {
        "\"Models and inference\", \"Security\"": "\"Models\", \"Safety\""}),
}


@pytest.mark.parametrize("name", list(_AGAIN))
def test_wk6_what_the_ten_pages_held(name, monkeypatch):
    suite, contract, half, moved = _AGAIN[name]
    module = __import__(f"test_{suite}_contracts")
    monkeypatch.setattr(_nav, "_LEGACY_MAP", tuple((old, _moved(new)) for old, new in _nav._LEGACY_MAP))
    probe = json.loads(json.dumps(_nav._PROBE_CATALOG))
    probe["INLINE_GROUPS"][0]["section"] = "devices"
    monkeypatch.setattr(_nav, "_PROBE_CATALOG", probe)
    monkeypatch.setattr(module, "_REACH", _REACH, raising=False)
    monkeypatch.setattr(module, "_flat", lambda markup: "".join(re.split(r"\n\s*", markup)), raising=False)
    if hasattr(module, "_PAGE_HEADS"):
        monkeypatch.setattr(module, "_PAGE_HEADS", {"security": "oo-sec-grade"})
    try:
        _st._again(module, contract, moved)(*half)
    finally:
        if suite == "phone":
            # The renderer is the session's: it is left as a desktop's.
            module._sh._shell(f"WorkshopDesktopAgain{name}", False, True)


def test_wk7_the_mark_is_a_cut_onion_in_lines():
    mark = read("frontend/src/lib/components/layout/OnionMark.svelte")
    drawn = mark[mark.index("<svg "):mark.index("</svg>")]
    assert "rotate(14 " in drawn and drawn.count("<path") >= 7 and 'aria-hidden="true"' in drawn
    assert re.findall(r'fill="([^"]*)"', drawn) == ["none"] and re.findall(r'stroke="([^"]*)"', drawn) == ["currentColor"]
    assert not re.search(r"<script|href|url\(|<image|<rect|<foreignObject|\son\w+=", drawn), "a mark with a ground, or that asks for something"
    for name in ("Sidebar", "PhoneHeader"):
        assert "<OnionMark height=" in read(f"frontend/src/lib/components/layout/{name}.svelte")


def test_wk9_every_group_has_its_new_page(monkeypatch):
    import test_tell_ended_contracts as ended

    def goes(group, place):
        if place[1] == "network":
            return ("workshop", "devices" if group == "device-sync" else "security")
        return ("workshop", "devices") if place[1] == "backup" else place

    # NV14, which TE4 runs through three others, met no page that a preference hides: the garden is one.
    again = _st._again
    ready = "(d[\"id\"], d[\"label\"], d[\"href\"]) for d in ready\n"
    met = {ready: ready[:-1] + " if switch == \"on\" or d[\"id\"] != \"componion\"\n"}
    monkeypatch.setattr(_st, "_again", lambda module, name, changes: again(
        module, name, {**changes, **(met if name.startswith("test_nv14_") else {})}))
    monkeypatch.setattr(_nav, "_PLACEMENT", {group: goes(group, place) for group, place in _nav._PLACEMENT.items()})
    # The appearance kept in a file is one group more than TE4 counts.
    _st._again(ended, "test_te4_its_place_in_the_preferences", {
        '\\"appearance-ended\\": (\\"use\\", \\"chats\\")}': '\\"appearance-ended\\": (\\"use\\", \\"chats\\"), \\"appearance-file\\": (\\"use\\", \\"appearance\\")}',
        r'"== 59, f\\\"the catalog holds its 59 groups"': r'"== 60, f\\\"the catalog holds its 60 groups"',
        r"'counts[\"use\"] == 16'": r"'counts[\"use\"] == 17'",
        '"== 59 and len(live) == 58"': '"== 60 and len(live) == 59"',
    })(monkeypatch)


def test_wk10_a_closed_registration_names_the_page(world):  # noqa: F811 - the fixture
    import test_plugin_digest_and_closed_registration_contracts as registration

    _st._again(registration, "test_dk4_who_registers", {"\"Security > Authentication mode).\"": "\"Safety > Authentication mode).\""})(world)
