"""The Memory page draws the index as it is: each file a knot, each link of the store a thread, nothing else.

  * GR1 -- WHAT IS GIVEN IS WHAT THE STORE HOLDS: every file in the order it came, with its passages, its lines and its
    first words, and the store's own links; a file taken out and one that comes are the only things that change.
  * GR2 -- A SECRET SOURCE IS NEVER DRAWN, its files, its links and its figures left out, from the moment it is secret.
  * GR3 -- TOO MANY FILES ARE DRAWN BY FOLDER, as deep as the drawing allows; a folder says how many it holds and
    opens; one too wide says how many it leaves out; no file is counted twice.
  * GR4 -- THE ROUTES read and never write: a corpus that cannot be read is named and counted nowhere, one that is all
    secret is not told, a project's file is said by its own name, and a name that is no corpus's is refused.
  * GR5 -- WHAT HAS GROWN NEVER MOVES, the same files give the same drawing, no two knots lie on each other, and a file
    taken out draws its thread back without breaking another's.
  * GR6 -- THE PAGE says every figure from the store, follows the index while it is open, and gives each colour to the
    palette; Memory is in the menu.
  * GR7 -- THE PHONE'S BAR HOLDS MEMORY, its fifth and last tab; the garden is reached from the drawer. Succeeds MB1 of
    tests/test_phone_contracts.py (deselected by name in ``pyproject.toml``), which held four.
  * GR8 -- THE CLOSEST IN MEANING are the index's own vectors' word: by a file's passages together, under the encoder in
    use, a secret file never among them, a file with no vector close to nothing.

GR1-GR4 and GR8 run the real store, index and links on stores in the test's folder. Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_mycelium_link_contracts as _rs  # noqa: E402
import test_phone_contracts as _mb  # noqa: E402
from _frontend import read, run_ts  # noqa: E402

from opti_oignon.mycelium import growth  # noqa: E402
from opti_oignon.mycelium.index import Indexer  # noqa: E402

BUDGET_S = {
    "test_gr1_what_is_given_is_what_the_store_holds": 6.0,
    "test_gr2_a_secret_source_is_never_drawn": 6.0,
    "test_gr3_too_many_files_are_drawn_by_folder": 6.0,
    "test_gr3b_a_folders_links_are_its_files_own": 6.0,
    "test_gr4_the_routes_read_and_never_write": 8.0,
    "test_gr5_what_has_grown_never_moves": 15.0,
    "test_gr6_the_page": 2.0,
    "test_gr7_the_phones_bar_holds_memory": 30.0,
    "test_gr8_the_closest_in_meaning": 6.0,
}


def _named(grown):
    paths = [knot["path"] for knot in grown["knots"]]
    return {(paths[a], paths[b]): places for a, b, places in grown["links"]}


def test_gr1_what_is_given_is_what_the_store_holds(tmp_path):
    store, root = _rs._project(tmp_path)
    try:
        grown = growth.growth(store)
        held = store.db.execute("SELECT id, path FROM file ORDER BY id").fetchall()
        assert [(knot["id"], knot["path"]) for knot in grown["knots"]] == held and len(held) > 10
        assert _named(grown) == _rs._edges(store) and grown["links"]
        assert grown["files"] == len(held) and grown["left"] == 0
        assert grown["passages"] == store.db.execute("SELECT COUNT(*) FROM part").fetchone()[0]
        by = {knot["path"]: knot for knot in grown["knots"]}
        assert by["app/a.py"]["said"] == "A." and by["docs/guide.md"]["said"] == "Guide"
        assert by["app/a.py"]["lines"] == len((root / "app/a.py").read_text().splitlines())
        assert by["app/a.py"]["changed"] == int(os.stat(root / "app/a.py").st_mtime)
        assert growth.counts(store) == {"files": len(held), "passages": grown["passages"], "links": len(grown["links"])}

        (root / "app/b.py").unlink()
        (root / "docs/new.md").write_text("# New\n\nIt came last.\n", encoding="utf-8")
        Indexer(store).index("oo", root)
        after = growth.growth(store)
        assert [knot["path"] for knot in after["knots"]] == [path for _, path in held if path != "app/b.py"] + ["docs/new.md"]
        assert not any("app/b.py" in pair for pair in _named(after)) and _named(after) == _rs._edges(store)
    finally:
        store.close()


def test_gr2_a_secret_source_is_never_drawn(tmp_path):
    store, root = _rs._project(tmp_path)
    try:
        Indexer(store).index("vault", _rs._write(tmp_path / "vault", {"hidden/key.md": "# The hidden thing\n\nWords.\n"}),
                             sensitivity="secret")
        whole = json.dumps([growth.growth(store), growth.counts(store)])
        assert "hidden" not in whole and "vault" not in whole and "app/a.py" in whole
        assert growth.growth(store, "hidden")["files"] == 0
        store.source("oo", root, sensitivity="secret")
        assert growth.growth(store) == {"knots": [], "links": [], "files": 0, "passages": 0, "left": 0}
        assert growth.counts(store) == {"files": 0, "passages": 0, "links": 0}
    finally:
        store.close()


def test_gr3_too_many_files_are_drawn_by_folder(tmp_path):
    files = {f"{top}/{sub}/n{at}.md": f"# Note {at}\n\nWords.\n" for top in ("a", "b") for sub in ("x", "y") for at in range(3)}
    files |= {"a/own.md": "# Own\n\nWords.\n", "wide.md": "# Wide\n\nWords.\n"}
    store, _root = _rs._project(tmp_path, files=files)
    try:
        assert len(growth.growth(store, limit=14)["knots"]) == 14
        deep = growth.growth(store, limit=13)
        assert sorted((knot["path"], knot.get("files")) for knot in deep["knots"]) == [
            ("a/own.md", None), ("a/x", 3), ("a/y", 3), ("b/x", 3), ("b/y", 3), ("wide.md", None)]
        flat = growth.growth(store, limit=5)
        assert sorted((knot["path"], knot.get("files")) for knot in flat["knots"]) == [("a", 7), ("b", 6), ("wide.md", None)]
        for grown in (deep, flat):
            assert sum(knot.get("files", 1) for knot in grown["knots"]) == grown["files"] == 14
            assert sum(knot["passages"] for knot in grown["knots"]) == grown["passages"] and grown["left"] == 0
        opened = growth.growth(store, "a", limit=5)
        assert sorted(knot["path"] for knot in opened["knots"]) == ["a/own.md", "a/x", "a/y"] and opened["files"] == 7
        narrow = growth.growth(store, "a/x", limit=2)
        assert (len(narrow["knots"]), narrow["left"], narrow["files"]) == (2, 1, 3)
        # A name is a folder's whole name, and nothing in it is a pattern.
        assert growth.growth(store, "a/")["files"] == 7
        assert [growth.growth(store, under)["files"] for under in ("%", "a%", "a/x/n", "..")] == [0, 0, 0, 0]
    finally:
        store.close()


def test_gr3b_a_folders_links_are_its_files_own(tmp_path):
    # Two files of a folder naming one of another: the link of the folders is both.
    calls = "from two.c import f\n\n\ndef g():\n    return f()\n"
    more = {**_rs.PROJECT, "one/a.py": calls, "one/b.py": calls, "two/c.py": "def f():\n    return 1\n"}
    store, _root = _rs._project(tmp_path, files=more)
    try:
        flat = growth.growth(store, limit=9)
        between = _named(flat)
        by = {knot["path"]: "files" in knot for knot in flat["knots"]}

        def folder(path):
            return next((one for one, holds in by.items() if path == one or (holds and path.startswith(one + "/"))), None)

        wanted = {}
        for (one, other), places in _rs._edges(store).items():
            a, b = folder(one), folder(other)
            if a and b and a != b:
                wanted[a, b] = wanted.get((a, b), 0) + places
        assert between == wanted and between["one", "two"] == 2
    finally:
        store.close()


def test_gr4_the_routes_read_and_never_write(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from opti_oignon.api import routes_mycelium as routes
    from opti_oignon.mycelium import place
    from opti_oignon.mycelium.store import Store, StoreError

    folder = tmp_path / "stores"
    folder.mkdir()
    project = "project_0123abcd-012"
    for corpus, sensitivity in ((project, "private"), ("papers", "private"), ("vault", "secret")):
        root = _rs._write(tmp_path / corpus, {"0123abcd-345_plan.md": "# The plan\n\nWords.\n"} if corpus == project else _rs.PROJECT)
        store = _rs._plain(folder / f"{corpus}.db")
        Indexer(store).index("files", root, sensitivity=sensitivity)
        store.close()
    (folder / "broken.db").write_bytes(b"not a store at all" * 90)

    def opened(corpus):
        path = place.path_for(corpus)
        if not path.is_file():
            raise place.NoStore("none")
        import sqlite3
        return Store(path, lambda p: sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False), read_only=True)

    monkeypatch.setattr(place, "folder", lambda: folder)
    monkeypatch.setattr(place, "open_to_read", opened)
    monkeypatch.setattr(routes, "_project_names", lambda: {"0123abcd-012": "Growth trial"})
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    app = FastAPI()
    app.include_router(routes.router)
    client = TestClient(app)
    refused = client.get("/api/mycelium").status_code
    assert refused in (401, 403, 503) or routes._get_current_user.__module__ != routes.__name__
    app.dependency_overrides[routes._get_current_user] = lambda: {"id": 1}

    said = {one["corpus"]: one for one in client.get("/api/mycelium").json()}
    assert set(said) == {project, "papers", "broken"}
    assert (said[project]["name"], said[project]["kind"], said[project]["files"]) == ("Growth trial", "project", 1)
    assert said["broken"] == {"corpus": "broken", "name": "broken", "kind": "corpus", "read": False}
    drawn = client.get(f"/api/mycelium/{project}").json()
    assert [(knot["path"], knot["said"]) for knot in drawn["knots"]] == [("plan.md", "The plan")]
    whole = client.get("/api/mycelium/papers").json()
    assert client.get("/api/mycelium/papers", params={"under": "docs"}).json()["files"] < whole["files"] == said["papers"]["files"]
    assert [client.get(f"/api/mycelium/{name}").status_code for name in ("none", "No%20Name", "broken")] == [404, 422, 422]
    assert client.get("/api/mycelium/vault").json()["knots"] == []
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before, "a store was written, or a file made"
    assert issubclass(place.NoStore, StoreError) and isinstance(routes, types.ModuleType)


_DRIVER = """
const { Mycelium, WIDE, DEEP, INKS, draw } = await import(process.env.OO_MYC);
const files = Array.from({ length: 400 }, (_, at) => ({ path: at % 9 ? `d${at % 23}/s${at % 5}/f${at}.md` : `f${at}.md`, passages: at % 60 }));
const grow = (many) => {
	const myc = new Mycelium();
	files.slice(0, many).forEach((file, at) => myc.arrive(file, at > 7 ? [myc.knots[at - 7]] : []));
	return myc;
};
const spots = (myc) => JSON.stringify(myc.knots.map((knot) => knot.spot));
const began = performance.now();
const whole = grow(400), took = performance.now() - began;
const some = grow(90);
const same = spots(grow(400)) === spots(whole) && spots(whole).startsWith(spots(some).slice(0, -1));
let nearest = 1e9, inside = true, joined = true;
for (const one of whole.knots) {
	const [x, y] = one.spot;
	inside &&= x >= 0 && y >= 0 && x < WIDE && y < DEEP;
	for (const other of whole.knots) if (one !== other) nearest = Math.min(nearest, Math.hypot(x - other.spot[0], y - other.spot[1]));
}
for (const thread of whole.threads) {
	const [first] = thread.points;
	if (thread.parent) joined &&= String(thread.parent.points[thread.at]) === String(first);
	thread.points.forEach(([x, y], at) => at && (joined &&= Math.max(Math.abs(x - thread.points[at - 1][0]), Math.abs(y - thread.points[at - 1][1])) === 1));
}
const inks = Object.fromEntries(INKS.map((name, at) => [name, at + 1]));
const sheet = new Uint32Array(WIDE * DEEP), again = new Uint32Array(WIDE * DEEP);
draw(sheet, whole, [], inks); draw(again, whole, [], inks);
const before = spots(whole);
const leaving = whole.knots.filter((_, at) => at % 3 === 0);
for (const knot of leaving) { whole.leave(knot); whole.leave(knot); }
const held = whole.knots.filter((knot) => !knot.gone).every((knot) => {
	for (let thread = knot.thread, end = thread.points.length; thread; end = thread.at + 1, thread = thread.parent) if (thread.length < end) return false;
	return true;
});
const flows = whole.threads.every((thread) => thread.flow >= 0);
const left = whole.threads.filter((thread) => thread.length === 0).length;
for (const knot of whole.knots) whole.leave(knot);
draw(again, whole, [], inks);
const cords = new Set([...whole.folders.values()].map((folder) => folder.cord));
console.log('RESULT ' + JSON.stringify({ same, inside, joined, apart: nearest >= 4, held, flows, drew: left > 0, still: spots(whole) === before,
	steady: sheet.some((dot) => dot > 0), near: whole.near(...whole.knots[0].spot),
	bare: whole.threads.every((thread) => cords.has(thread) || thread.length === 0), took: took < 3000 }));
console.log('PASS ' + process.argv[2]);
"""


def test_gr5_what_has_grown_never_moves():
    out = run_ts({"OO_MYC": "frontend/src/lib/mycelium/mycelium.ts"}, _DRIVER, "grow")
    told = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    assert told == {"same": True, "inside": True, "joined": True, "apart": True, "held": True, "flows": True, "drew": True,
                    "still": True, "steady": True, "near": None, "bare": True, "took": True}


def test_gr6_the_page():
    ground = read("frontend/src/lib/components/memory/MyceliumGround.svelte")
    page = read("frontend/src/routes/(app)/(use)/memory/+page.svelte")
    theme, menu = read("frontend/src/styles/theme.css"), read("frontend/src/lib/nav/destinations.ts")
    inks = json.loads(read("frontend/src/lib/mycelium/mycelium.ts").split("export const INKS = ", 1)[1].split(" as const", 1)[0].replace("'", '"'))
    assert len(inks) == 11 and all(f"--oo-myc-{name}: " in theme for name in inks)
    assert all(f"\t{name}: 'var(--oo-myc-{name})'" in read("frontend/src/lib/mycelium/mycelium.ts") for name in inks)
    assert "INK_TOKENS[name]" in ground and "#" not in ground.split("<style>")[1]
    assert "myc.leave(knot);" in ground and "return whileSeen(follow, AGAIN_MS);" in page
    assert "if (document.visibilityState === 'visible') await again();" in read("frontend/src/lib/placed.ts")
    for figure in ("growth.files", "growth.passages", "growth.links.length"):
        assert f"counted({figure}, " in page, figure
    words = read("frontend/src/lib/components/memory/OnionWords.svelte")
    assert "counted(onion.receipts.length, " in words and "counted(onion.core.length, " in words
    # On a phone the words follow the drawing, which is wider than the screen.
    assert "{#if !$isPhone}<OnionWords " in page and "{#if $isPhone}<OnionWords " in page
    # The growth can be seen again, from the first file, and stopped; with less motion it is whole at once.
    assert "Watch it grow" in page and "ground?.upTo(event.detail)" in page
    assert "if (still()) return upTo(shown.knots.length);" in ground and "scrollBehavior() === 'auto'" in ground
    assert "All on this PC." in page and "could not be read." in page
    assert "{ id: 'memory', label: 'Memory', href: '/memory', space: 'use', icon: 'bulb', ready: true }," in menu


def test_gr7_the_phones_bar_holds_memory():
    out = _mb._node("frame", ["/", "/notes/n1", "/memory", "/garden", "/preferences"])
    five = ["home", "chats", "notes", "projects", "memory"]
    assert out["paths"] == {"/": ["home", five], **{path: ["page", five] for path in
                            ("/notes/n1", "/memory", "/garden", "/preferences")}}, out["paths"]
    assert (out["ready"], out["hidden"], out["many"]) == (five, five, 5), out
    bar = _mb._nav._code(f"{_mb._LAYOUT}/PhoneTabBar.svelte")
    assert "href={tab.href}" in bar and "href=\"/" not in bar, "no list of its own"
    for path, current in (("/memory", "Memory"), ("/projects/p1", "Projects"), ("/preferences", None)):
        bars = _mb._bars(_mb._phone(f"Memory{path.replace('/', '_')}", path))
        assert len(bars) == 1, (path, len(bars))
        said = [_mb._sh._name(link) for link in bars[0].iter("a") if link.has("aria-current")]
        assert said == ([current] if current else []), (path, said)
    # The renderer is the session's: it is left as a desktop's.
    _mb._sh._shell("MemoryDesktopAgain", False, True)


def test_gr8_the_closest_in_meaning(tmp_path):
    from opti_oignon.mycelium.vectors import to_blob

    store = _rs._plain(tmp_path / "near.db")
    try:
        for source, sensitivity, names in (("open", "private", "abcd"), ("hidden", "secret", "s")):
            root = _rs._write(tmp_path / source, {f"{name}.md": f"# {name}\n\nWords of {name}.\n" for name in names})
            Indexer(store).index(source, root, sensitivity=sensitivity)
        ids = {path[0]: one for one, path in store.db.execute("SELECT id, path FROM file")}
        assert growth.near(store, ids["a"]) == [], "no encoder is in use"
        ways = {"a": (1, 0, 0), "b": (1, 2, 0), "c": (2, 1, 0), "s": (1, 0, 0)}
        for name, way in ways.items():
            sha = f"text of {name}"
            store.db.execute("UPDATE part SET embed_sha = ? WHERE file = ?", (sha, ids[name]))
            store.db.execute("INSERT INTO vector VALUES (?, 'kept', 3, ?)", (sha, to_blob(way)))
            # Another encoder's word, the other way round, is not read.
            store.db.execute("INSERT INTO vector VALUES (?, 'older', 3, ?)", (sha, to_blob(way[::-1])))
        store.meta("encoder", json.dumps({"key": "kept", "card": {}}))
        assert growth.near(store, ids["a"]) == [{"id": ids["c"], "path": "c.md"}, {"id": ids["b"], "path": "b.md"}]
        assert growth.near(store, ids["a"], limit=1) == [{"id": ids["c"], "path": "c.md"}]
        assert growth.near(store, ids["d"]) == growth.near(store, ids["s"]) == growth.near(store, 10**9) == []
    finally:
        store.close()
    page = read("frontend/src/routes/(app)/(use)/memory/+page.svelte")
    assert "if (looked === knot) close =" in page, "an answer that comes late is another file's"
