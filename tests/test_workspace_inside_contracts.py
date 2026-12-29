"""A workspace of the sandbox seen from inside: its files, its pictures, what ran, and nothing of the host.

  * IN1 -- A PICTURE IS SHOWN BY WHAT IT IS: its first bytes say its kind, never its name; a drawing, a page, a link out
    and one over the cap are refused.
  * IN2 -- THE FOLDER OPENS ON THIS PC ALONE, by one fixed command that carries none of the platform's secrets.
  * IN3 -- BOTH ASK WHOSE WORKSPACE IT IS, before anything is read or started.
  * IN4 -- THE TREE, WHAT CHANGED, WHAT RAN, and why a file cannot be written back, as the server lists them.
  * IN5 -- THE PAGE loses nobody's words: a file changed since it was opened is not written over, one with unsaved words
    is not left; and the explorer opens on a yes that says what it means.

Nothing is opened here: the program that would start is recorded. Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_sandbox_panel_reads_follow_no_link_contracts as _reads  # noqa: E402
from _frontend import read, run_ts  # noqa: E402
from _isolation import source  # noqa: E402

BUDGET_S = {
    "test_in1_a_picture_is_shown_by_what_it_is": 5.0,
    "test_in2_the_folder_opens_on_this_pc_alone": 5.0,
    "test_in3_both_ask_whose_workspace_it_is": 5.0,
    "test_in4_the_tree_what_changed_and_what_ran": 6.0,
    "test_in5_the_page_loses_nobodys_words": 1.0,
}

_PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 24
_ME = {"sub": None}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The real routes over the real manager, on a workspace of the test's own."""
    beside, manager, restore = _reads._window(tmp_path)
    try:
        spec = importlib.util.spec_from_file_location(
            "opti_oignon.api.routes_workspace_inside", source("api", "routes_workspace_inside.py"))
        routes = importlib.util.module_from_spec(spec)
        monkeypatch.setattr(sys.modules["opti_oignon.api"], "routes_sandbox", beside, raising=False)
        spec.loader.exec_module(routes)
        sid, folder, _real = _reads._workspace(manager, "inside")
        started = []
        monkeypatch.setattr(routes, "subprocess", SimpleNamespace(
            DEVNULL=-3, Popen=lambda words, **how: started.append((words, how))))
        monkeypatch.setattr(routes, "shutil", SimpleNamespace(which=lambda name: f"/usr/bin/{name}"))
        yield SimpleNamespace(routes=routes, manager=manager, sid=sid, folder=folder, started=started, outside=tmp_path)
        manager.destroy_sandbox(sid)
    finally:
        restore()


def _from(host):
    return SimpleNamespace(client=SimpleNamespace(host=host) if host else None)


def test_in1_a_picture_is_shown_by_what_it_is(world, monkeypatch):
    kinds = {"plot.txt": (_PNG, "image/png"), "a b/photo": (b"\xff\xd8\xff\xe0" + b"\0" * 9, "image/jpeg"),
             "x.gif": (b"GIF89a" + b"\0" * 9, "image/gif"), "w": (b"RIFF\0\0\0\0WEBPVP8 ", "image/webp")}
    (world.folder / "a b").mkdir()
    for name, (held, kind) in kinds.items():
        (world.folder / name).write_bytes(held)
        assert world.routes.show_picture(world.sid, name, current_user=_ME) == {
            "kind": kind, "data": base64.b64encode(held).decode()}, name
    (world.folder / "drawing.png").write_bytes(b"<svg xmlns='http://www.w3.org/2000/svg'><script/></svg>")
    (world.folder / "page.png").write_bytes(b"<html>")
    (world.folder / "sound.webp").write_bytes(b"RIFF\0\0\0\0WAVEfmt ")
    (world.outside / "secret.png").write_bytes(_PNG)
    (world.folder / "link.png").symlink_to(world.outside / "secret.png")

    def refused(name):
        return _reads._refusal(world.routes.show_picture, world.sid, name, current_user=_ME)[0]

    assert [refused(name) for name in ("drawing.png", "page.png", "sound.webp")] == [415] * 3
    assert [refused(name) for name in ("link.png", "../secret.png", "none.png")] == [404] * 3
    monkeypatch.setattr(world.routes, "_PICTURE_CAP", len(_PNG) - 1)
    assert refused("plot.txt") == 413


def test_in2_the_folder_opens_on_this_pc_alone(world, monkeypatch):
    process_secrets = sys.modules["opti_oignon.process_secrets"]
    for name in process_secrets.SECRET_NAMES:
        monkeypatch.setenv(name, "not for a child")

    def opened(host):
        return _reads._refusal(world.routes.explore_workspace, world.sid, _from(host), current_user=_ME)

    assert [opened(host)[0] for host in ("192.0.2.7", "", "localhost.example")] == [403] * 3 and world.started == []
    assert opened("127.0.0.1") == ("answered", {"session_id": world.sid, "opened": True})
    [(words, how)] = world.started
    assert words == ["/usr/bin/xdg-open", str(world.manager.get_session(world.sid).workspace_path)]
    assert "shell" not in how and how["start_new_session"] is True
    assert not [name for name in how["env"] if process_secrets.withheld(name)]
    monkeypatch.setattr(world.routes, "shutil", SimpleNamespace(which=lambda name: None))
    assert opened("::1")[0] == 503 and len(world.started) == 1


def test_in3_both_ask_whose_workspace_it_is(world):
    (world.folder / "plot.png").write_bytes(_PNG)
    world.manager.get_session(world.sid).owner_user_id = "someone else"
    for sid, code in ((world.sid, 403), ("ws-none", 404)):
        assert _reads._refusal(world.routes.show_picture, sid, "plot.png", current_user=_ME)[0] == code
        assert _reads._refusal(world.routes.explore_workspace, sid, _from("127.0.0.1"), current_user=_ME)[0] == code
    assert world.started == []


_DRIVER = """
const I = await import(process.env.OO_INSIDE);
const files = ['R/plot.R', 'R/deep/a.R', 'README.md', 'data/b.csv', 'data/a.csv'].map((path) => ({ path, size: 1 }));
const changes = [{ path: 'R/deep/a.R', kind: 'added' }, { path: 'README.md', kind: 'modified' }, { path: 'old.R', kind: 'deleted' }];
const rows = (open) => I.treeOf(files, changes, new Set(open)).map((row) => [row.path, row.depth, row.folder, row.mark]);
const ran = (timestamp, more = {}) => ({ timestamp, command: `c${timestamp}\\nmore`, return_code: 0, blocked: false, timed_out: false, ...more });
const many = Array.from({ length: 60 }, (_, index) => ({ path: `lib/f${index}.R`, size: 1 }));
const text = (content, more = {}) => I.whyNotWritten({ content, size: new TextEncoder().encode(content).length, truncated: false, is_binary: false, ...more });
console.log('RESULT ' + JSON.stringify({
	closed: rows([]), open: rows(['R', 'R/deep']), folders: I.foldersOf('a/b/c.txt'),
	first: [...I.openAtFirst(files, [])].sort(), big: [...I.openAtFirst([...many, ...files], changes)].sort(),
	done: I.doneIn([ran(1), ran(5), ran(6, { return_code: 2 }), ran(7, { return_code: null, timed_out: true }), ran(8, { return_code: null, blocked: true }), ran(9, { return_code: null })], 5),
	most: I.doneIn([ran(1), ran(2), ran(3)], 0, 2).map((one) => one.at),
	why: [text('caf\\u00e9\\n'), text('a\\n', { size: 3 }), text('a', { truncated: true }), text('00', { is_binary: true })].map((one) => one.length > 0)
}));
console.log('PASS ' + process.argv[2]);
"""


def test_in4_the_tree_what_changed_and_what_ran():
    out = run_ts({"OO_INSIDE": "frontend/src/lib/sandbox/inside.ts"}, _DRIVER, "inside")
    told = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    assert told["closed"] == [["data", 0, True, ""], ["R", 0, True, ""], ["README.md", 0, False, "changed"]]
    assert told["open"] == [["data", 0, True, ""], ["R", 0, True, ""], ["R/deep", 1, True, ""],
                            ["R/deep/a.R", 2, False, "new"], ["R/plot.R", 1, False, ""], ["README.md", 0, False, "changed"]]
    assert told["folders"] == ["a", "a/b"]
    assert told["first"] == ["R", "R/deep", "data"] and told["big"] == ["R", "R/deep"], "a large one opens where it changed"
    assert [(one["command"], one["ended"]) for one in told["done"]] == [
        ("c9", "did not end"), ("c8", "refused"), ("c7", "stopped, too long"), ("c6", "failed (2)"), ("c5", "worked")]
    assert told["most"] == [3, 2] and told["why"] == [False, True, True, True]


def test_in5_the_page_loses_nobodys_words():
    page = read("frontend/src/lib/components/panels/WorkspaceInside.svelte")
    save = page[page.index("async function save("):page.index("async function run(")]
    look, write = save.index("previewSandboxFile(id, held.path)"), save.index("tool_name: 'create_file'")
    changed = save.index("if (now.content !== held.content || now.size !== held.size) {")
    assert look < changed < write and "return;" in save[changed:write]
    choose = page[page.index("async function choose("):page.index("async function save(")]
    assert choose.index("if (unsaved && path !== shown) {") < choose.index("shown = path;")
    assert page.count("exploreWorkspace(id)") == 1 and "onConfirm={explore}" in page
    assert "runs with your own rights" in page, "the yes says what it means"
    assert "tool_name: 'bash', arguments: { command }" in page, "the reader's line goes where the agent's go"
    listed = read("frontend/src/lib/components/panels/SandboxWorkspaceList.svelte")
    assert 'href="/oo-code/{encodeURIComponent(session.session_id)}"' in listed
