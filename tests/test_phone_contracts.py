"""Contracts of the phone's layout, under 768 px.

  * MB1 -- the tab bar holds the Use pages of the destination table, five at most, the componion's only when it is
    ready and shown, and no settings page; it writes no list of its own and says which page is current;
  * MB2 -- a conversation has no tab bar, nor has the Workshop;
  * MB3 -- the page's sheet keeps clear of the bar and of the safe area, and of nothing where there is no bar;
  * MB4 -- the way back to the latest message stands in the conversation's column, over the composer, never fixed to
    the screen, and is not in the page when it has nothing to do;
  * MB5 -- one place says whether the screen is a phone's;
  * MB6 -- every header a phone draws holds Stop all, once: Home's and a page's say "Stop all", a conversation's says
    "Stop" and is named the same; Home says the machine's state;
  * MB7 -- the space sheet holds the switch, which says where it stands, then Preferences, then Search, and the stop;
  * MB8 -- the composer's options fit a phone's row: names alone, "Web" said "Web search", the one on with its check;
  * MB9 -- every shared control is a 44 px target on a phone;
  * MB10 -- a conversation's details hold the model and the preset, both panels, export, the space, Preferences and
    Search; a dialog they open waits until the sheet is shut;
  * MB11 -- a phone's Home lists the recent chats from the one store, newest first, without the one its tile shows,
    and draws nothing when there is none.
"""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_navigation_contracts as _nav  # noqa: E402
import test_shell_contracts as _sh  # noqa: E402
from _frontend import files, read, run_ts, ssr  # noqa: E402

BUDGET_S = {
    "test_mb1_the_tabs_are_the_tables_use_pages": 2.0,
    "test_mb2_a_conversation_and_the_workshop_have_no_bar": 2.0,
    "test_mb3_the_page_keeps_clear_of_the_bar": 2.0,
    "test_mb4_the_way_to_the_latest_message_is_in_the_column": 2.0,
    "test_mb5_one_place_says_the_screen_is_a_phones": 2.0,
    "test_mb6_every_phone_header_holds_the_stop[home]": 2.0,
    "test_mb6_every_phone_header_holds_the_stop[page]": 2.0,
    "test_mb6_every_phone_header_holds_the_stop[chat]": 2.0,
    "test_mb6_every_phone_header_holds_the_stop[workshop]": 2.0,
    "test_mb6b_stopped_the_header_keeps_resume_on_screen": 2.0,
    "test_mb7_the_space_sheet": 2.0,
    "test_mb8_the_options_fit_a_phones_row": 2.0,
    "test_mb9_shared_controls_are_forty_four_pixels": 2.0,
    "test_mb10_the_conversations_details": 2.0,
    "test_mb11_homes_recent_chats": 2.0,
}

_SRC = "frontend/src"
_LAYOUT = f"{_SRC}/lib/components/layout"
_CHAT = f"{_SRC}/lib/components/chat"
_ROUTES = f"{_SRC}/routes/(app)/(use)"
_CSS = f"{_SRC}/styles/responsive.css"
_PHONE = "@media (max-width: 767.98px)"

_DRIVER = r"""
const D = await import(process.env.OO_DEST);
const P = await import(process.env.OO_PHONE);
const S = await import(process.env.OO_SPACE);
const R = await import(process.env.OO_RESUME);
const clause = process.argv[2];
const input = JSON.parse(process.env.OO_INPUT);
const ids = (path, list = D.DESTINATIONS, componion = true) => {
  const frame = P.phoneFrame(path, S.spaceOf(path) ?? 'use', D.visibleDestinations(list, { componion }));
  return [frame.header, frame.tabs.map((tab) => tab.id)];
};
let out;
if (clause === 'frame') {
  const ready = D.DESTINATIONS.map((d) => ({ ...d, ready: true }));
  const many = [...ready, { ...ready[0], id: 'more', href: '/more' }];
  out = { paths: Object.fromEntries(input.map((path) => [path, ids(path)])), ready: ids('/', ready)[1],
    hidden: ids('/', ready, false)[1], many: ids('/', many)[1].length };
} else {
  out = R.recentChats(input).map((chat) => chat.id);
}
console.log('RESULT ' + JSON.stringify(out));
console.log('PASS ' + clause);
"""


def _node(clause, data):
    out = run_ts({"OO_DEST": f"{_SRC}/lib/nav/destinations.ts", "OO_PHONE": f"{_SRC}/lib/nav/phone.ts",
                  "OO_SPACE": f"{_SRC}/lib/nav/space.ts",
                  "OO_RESUME": f"{_SRC}/lib/home/resume.ts"}, _DRIVER, clause, env={"OO_INPUT": json.dumps(data)})
    return json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])


def _phone(name, path, open_=False):
    return _sh._shell(name, True, open_, path=path)


def _bars(root):
    return [nav for nav in root.iter("nav") if "oo-tabbar" in nav.classes()]


def _words(html):
    return re.sub(r"\s+", " ", re.sub(r"<!--.*?-->|<[^>]+>", " ", html)).strip()


def _drawn(name, script, body, phone=True):
    path = f"{_CHAT}/__contract_phone_{name}.svelte"
    ssr().plant(path, (
        f"<script>\n\timport {{ isPhone }} from '$lib/stores/ui';\n"
        f"\timport {{ estop }} from '$lib/stores/estop';\n{script}\n\t{_sh._estop(True)}\n"
        f"\tisPhone.set({'true' if phone else 'false'});\n</script>\n{body}\n"))
    return ssr().render(path, {}).html


@pytest.fixture(scope="module", autouse=True)
def _a_wide_screen_after():
    """The renderer is the session's: the suites that follow find the wide screen they started with."""
    yield
    path = f"{_CHAT}/__contract_phone_wide_again.svelte"
    ssr().plant(path, "<script>\n\timport { isPhone, sidebarOpen } from '$lib/stores/ui';\n"
                      "\tisPhone.set(false);\n\tsidebarOpen.set(true);\n</script>\n")
    ssr().render(path, {})


def test_mb1_the_tabs_are_the_tables_use_pages():
    out = _node("frame", ["/", "/notes", "/notes/n1", "/projects/p1", "/preferences"])
    four = ["home", "chats", "notes", "projects"]
    assert out["paths"] == {"/": ["home", four], "/notes": ["page", four], "/notes/n1": ["page", four],
                            "/projects/p1": ["page", four], "/preferences": ["page", four]}, out["paths"]
    assert (out["ready"], out["hidden"], out["many"]) == (four + ["componion"], four, 5), out
    bar = _nav._code(f"{_LAYOUT}/PhoneTabBar.svelte")
    assert "href={tab.href}" in bar and not re.findall(r"""href=["']/|label:\s*['"]""", bar), "no list of its own"
    for path, current in (("/", "Home"), ("/notes", "Notes"), ("/projects/p1", "Projects"), ("/preferences", None)):
        bars = _bars(_phone(f"Tabs{path.replace('/', '_')}", path))
        assert len(bars) == 1, (path, len(bars))
        said = [_sh._name(link) for link in bars[0].iter("a") if link.has("aria-current")]
        assert said == ([current] if current else []), (path, said)


def test_mb2_a_conversation_and_the_workshop_have_no_bar():
    out = _node("frame", ["/chat", "/chat/c1", "/chat/c1/", "/workshop", "/workshop/models"])["paths"]
    assert out["/chat"][0] == "page" and len(out["/chat"][1]) == 4, "the chats index keeps it"
    assert out["/chat/c1"] == out["/chat/c1/"] == ["chat", []], out
    assert out["/workshop"] == out["/workshop/models"] == ["page", []], out
    for path in ("/chat/c1", "/workshop"):
        assert not _bars(_phone(f"NoTabs{path.replace('/', '_')}", path)), path
    assert not _bars(_sh._shell("DesktopNoTabs", False, True, path="/notes")), "nor a desktop"


def test_mb3_the_page_keeps_clear_of_the_bar():
    css = read(_CSS)
    assert re.search(r":root\s*\{\s*--oo-tabbar-h:\s*0px;\s*\}", css), "nothing to keep clear of without a bar"
    height = re.search(r"\.oo-shell\[data-tabs='true'\]\s*\{\s*--oo-tabbar-h:\s*(\d+)px;", css)
    bar = _sh._style(f"{_LAYOUT}/PhoneTabBar.svelte")
    tab = int(re.search(r"min-height:\s*(\d+)px", bar).group(1))
    assert height and int(height.group(1)) >= tab + 2 * 4 + 8 + 2, "the tabs, their padding, the space under, the edge"
    sheet = [rules for selector, rules in _sh._rules(_sh._style(f"{_LAYOUT}/AppShell.svelte"))
             if "data-phone" in selector and ".oo-sheet" in selector]
    assert [rule.get("padding-bottom") for rule in sheet] == [
        "calc(var(--oo-tabbar-h) + env(safe-area-inset-bottom, 0px))"], sheet
    for path, said in (("/notes", "true"), ("/chat/c1", None)):
        shell = next(e for e in _phone(f"Clear{path.replace('/', '_')}", path).iter() if "oo-shell" in e.classes())
        assert shell.get("data-tabs") == said, (path, shell.attrs)


def test_mb4_the_way_to_the_latest_message_is_in_the_column():
    fab = f"{_CHAT}/ScrollToBottomFab.svelte"
    style = _sh._style(fab)
    assert "position: absolute" in style and "bottom: 100%" in style and "fixed" not in style, style
    assert not [p for p in files((".svelte", ".css", ".ts")) if "scroll-fab" in read(p)], "no fixed one left"
    page = _sh._markup(f"{_ROUTES}/chat/[id]/+page.svelte")
    holder = page[:page.index("<ScrollToBottomFab")].rsplit("<div", 1)[1]
    assert re.match(r'\s+class="relative shrink-0\b', holder), f"it stands on the composer's own box: {holder}"
    assert _words(ssr().render(fab, {"visible": False}).html) == "" and "<button" not in ssr().render(fab, {"visible": False}).html
    assert 'aria-label="Scroll to the latest message"' in ssr().render(fab, {"visible": True}).html


def test_mb5_one_place_says_the_screen_is_a_phones():
    sources = files((".svelte", ".ts"))
    asked = [p for p in sources if re.search(r"innerWidth\s*<|clientWidth\s*<\s*\d", _nav._code(p))]
    assert not asked, asked
    writers = [p for p in sources if re.search(r"\bisPhone\.(?:set|update)\(", _nav._code(p))]
    assert writers == [f"{_LAYOUT}/AppShell.svelte"], writers
    store = _nav._code(f"{_SRC}/lib/stores/ui.ts")
    assert "window.matchMedia(PHONE_QUERY).matches" in store, "known before the first paint"
    assert "isPhone = writable<boolean>(phoneNow)" in store and "sidebarOpen = writable<boolean>(!phoneNow)" in store
    assert "refreshSecurityMode();" in _nav._code(f"{_LAYOUT}/AppShell.svelte"), "a shut drawer reads no mode"


@pytest.mark.parametrize("path, seen, more", (("/", "Stop all", "Opti-Oignon"), ("/notes", "Stop all", "Notes"),
                                              ("/chat/c1", "Stop", "Chat"), ("/workshop", "Stop all", "System status")),
                         ids=("home", "page", "chat", "workshop"))
def test_mb6_every_phone_header_holds_the_stop(path, seen, more):
    root = _phone(f"Header{path.replace('/', '_')}", path)
    headers = [h for h in root.iter("header") if "oo-phone-header" in h.classes()]
    assert len(headers) == 1, len(headers)
    stops = [b for b in headers[0].iter("button") if _sh._name(b).startswith("Stop all (")]
    assert len(stops) == 1, [_sh._name(b) for b in headers[0].iter("button")]
    source = _sh._style(f"{_LAYOUT}/StopAllButton.svelte")
    assert source, "control"
    quiet = "".join(_sh._name(e) for e in stops[0].iter("span") if "oo-sr-only" in e.classes())
    assert quiet.replace(" ", "").startswith("all(" if seen == "Stop" else "("), (path, quiet)
    said = _sh._name(headers[0])
    assert more in said and ("Ollama" in said) == (path == "/"), (path, said)
    assert _nav._markup(f"{_LAYOUT}/PhoneHeader.svelte").count("<StopAllButton") == 1, "one stop for every variant"


def test_mb6b_stopped_the_header_keeps_resume_on_screen():
    for path in ("/", "/chat/c1", "/notes"):
        root = _sh._render(_sh._wrapper(f"Stopped{path.replace('/', '_')}", f"{_LAYOUT}/AppShell.svelte", [
            "isPhone.set(true);", "sidebarOpen.set(false);", _sh._estop(True, stopped=True), _sh._mode("daily"),
            _sh._backend(True, "Ollama", True)], body="<p>page</p>", path=path))
        header = next(h for h in root.iter("header") if "oo-phone-header" in h.classes())
        assert sum(_sh._name(b).startswith("Resume") for b in header.iter("button")) == 1, path
        word = [e for e in header.iter("span") if _sh._name(e) == "Stopped"]
        assert len(word) == 1 and "oo-sr-only" in word[0].classes(), "said, not drawn: the pill fits"
    rules = {selector: found for selector, found in _sh._rules(_sh._style(f"{_LAYOUT}/StopAllButton.svelte"))
             if "header" in selector and ".oo-stop-error" in selector and ".oo-stop-reason" in selector}
    assert len(rules) == 1, rules
    found = next(iter(rules.values()))
    assert found.get("position") == "absolute" and "100vw" in found.get("max-width", ""), (
        f"what the stop says takes no width from the header: {found}")


def test_mb7_the_space_sheet():
    html = _drawn("Space", "\timport SpaceSheet from '$lib/components/layout/SpaceSheet.svelte';",
                  "<SpaceSheet open onClose={async () => {}} />")
    said = _words(html)
    use, preferences, search = said.index("Workshop"), said.index("Preferences"), said.index("Search")
    assert use < preferences < search, said
    assert re.findall(r'aria-pressed="(true|false)"', html) == ["true", "false"], html
    assert 'href="/preferences"' in html and "Stop all" in said, said
    rows = _nav._code(f"{_LAYOUT}/SpaceRows.svelte")
    assert rows.index("await leave()") < rows.index("openPalette()"), "the palette waits until the sheet is shut"


def test_mb8_the_options_fit_a_phones_row():
    script = ("\timport ComposerOptions from './ComposerOptions.svelte';\n"
              "\timport { thinkingEnabled, webSearchEnabled } from '$lib/stores/chatOptions';\n"
              "\tthinkingEnabled.set(true);\n\twebSearchEnabled.set(false);")
    phone, desk = (_drawn(f"Options{n}", script, "<ComposerOptions />", phone=n == "Phone") for n in ("Phone", "Desk"))
    chips = re.findall(r"<button.*?</button>", phone, flags=re.S)
    assert [_words(chip) for chip in chips] == ["Thinking", "Web search auto", "Sandbox", "Code"], chips
    assert re.search(r'Web<span class="oo-sr-only[^"]*"> search</span>', chips[1]), chips[1]
    assert ["<svg" in chip for chip in chips] == [True, False, False, False], "a check on the one that is on, no icon"
    assert "oo-chip-check" in chips[0]
    assert phone.count("<svg") == 1 and desk.count("<svg") == 4, "a desktop keeps the icons"
    assert "Web search" in _words(desk) and 'oo-sr-only' not in desk, desk
    rules = _sh._style(f"{_CHAT}/ComposerOptions.svelte").split(_PHONE, 1)[1]
    assert "padding: 4px" in rules, "the focus ring is not cut"
    assert "flex-wrap: nowrap" in rules and "overflow-x: auto" in rules


def test_mb9_shared_controls_are_forty_four_pixels():
    css = read(_CSS)
    for name, desk in (("sm", "28px"), ("md", "36px")):
        assert re.findall(rf"--oo-control-{name}:\s*(\w+);", css) == [desk, "44px"], name
    assert css.index(_PHONE) < css.rindex("--oo-control-sm") < css.index("/* -- Touch target utility")
    small = {}
    for path in files(".svelte", within=f"{_SRC}/lib/ds"):
        boxes = re.findall(r"min-height:\s*(2\d|3\d|4[0-3])px", read(path).split("<style", 1)[-1])
        if boxes:
            small[path] = boxes
    switch = _sh._style(f"{_SRC}/lib/ds/Switch.svelte")
    assert "min-height: 0" in switch and "inset: -12px" in switch.split(_PHONE, 1)[1].split("}", 1)[0], (
        "a switch keeps its track and spreads its target")
    assert not small, f"a control writes a box of its own: {small}"
    link = _sh._style(f"{_SRC}/lib/ds/Button.svelte").split(_PHONE, 1)[1].split("}", 1)[0]
    assert "data-variant='link'" in link and "min-height: var(--oo-control-sm)" in link, "a link drawn as one too"
    hand = read(f"{_SRC}/app.css")
    assert re.search(r"button\.h-5\.rounded-full \{\s*min-height: 0;", hand), "a track drawn by hand is not stretched"
    links = {f"{_LAYOUT}/PhoneTabBar.svelte": "60px", f"{_CHAT}/ChatPhoneTitle.svelte": "44px"}
    for path, height in links.items():
        assert re.search(rf"(?:min-)?height:\s*{height}", _sh._style(path)), path


def test_mb10_the_conversations_details():
    html = _drawn("More", "\timport ChatMoreSheet from './ChatMoreSheet.svelte';",
                  "<ChatMoreSheet open onClose={async () => {}} />")
    said = _words(html)
    for word in ("Model:", "Preset:", "Inspector", "Automate", "Export the conversation", "Workshop", "Preferences",
                 "Search", "Stop all"):
        assert word in said, (word, said)
    sheet = _nav._code(f"{_CHAT}/ChatMoreSheet.svelte")
    assert sheet.index("await onClose()") < sheet.index("dispatchPanel({"), "a panel waits until the sheet is shut"
    menu = _nav._code(f"{_CHAT}/ChatMoreMenu.svelte")
    assert menu.index("await leave()") < menu.index("openExportDialog(id"), "so does the export dialog"
    assert "{#if routeId && !$isPhone}" in read(f"{_ROUTES}/chat/+layout.svelte"), "one header on a phone"
    header = _nav._markup(f"{_LAYOUT}/PhoneHeader.svelte")
    assert header.count("on:click={openSheet}") == 2 and "onOpen={openSheet}" in header, "the title and More open it"
    assert "afterNavigate(closeSheet);" in _nav._code(f"{_LAYOUT}/PhoneHeader.svelte")


def test_mb11_homes_recent_chats():
    chats = [{"id": f"c{n}", "title": f"Chat {n}", "updated_at": f"2026-01-0{n}", "message_count": 1} for n in range(1, 9)]
    chats.append({"id": "empty", "title": "Nothing said", "updated_at": "2026-01-09", "message_count": 0})
    assert _node("recent", chats) == ["c7", "c6", "c5", "c4", "c3"], "newest first, without the tile's, five"
    assert _node("recent", chats[:1]) == _node("recent", []) == []
    script = ("\timport RecentChats from '$lib/components/home/RecentChats.svelte';\n"
              "\timport { conversations } from '$lib/stores/conversations';\n\tconversations.set(%s);")
    html = _drawn("Recent", script % json.dumps(chats[:3]), "<RecentChats />")
    assert re.findall(r'href="([^"]+)"', html) == ["/chat", "/chat/c2", "/chat/c1"], html
    assert re.search(r"<h2[^>]*>Recent chats</h2>", html)
    assert "<section" not in _drawn("RecentNone", script % "[]", "<RecentChats />")
    source = _nav._code(f"{_SRC}/lib/components/home/RecentChats.svelte")
    assert "loadConversations()" in source and "$lib/api" not in source, "the one store, asked for here"
    assert "{#if $isPhone}<RecentChats />{/if}" in read(f"{_ROUTES}/+page.svelte")
