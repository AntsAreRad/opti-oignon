"""Contracts of the programs a person shares with the agent: a terminal and an open Blender.

  * LK1 -- nothing is offered while no window is open, in Bulbe, or for a
    door whose folder is not this user's alone.
  * LK2 -- an open window's tool is offered, and its request and its answer
    are carried as they are; a refusal says so and is not run.
  * LK3 -- a stopped run withdraws the request that waits.
  * LK4 -- every tool has a class of the closed table and the lists are that
    table read per mode, now seventeen and eleven (MA6 and MA7 of
    tests/test_mycelium_map_contracts.py, superseded, counted two fewer).
  * LK5 -- the add-on opens no port, calls no operator that fetches, and its deletions and scripts are never
    covered by "Allow every simple action".
  * LK6 -- what is allowed is what was read: a request is shown whole or refused, a yes is to the request it was
    pressed for and never to the one that took its place, a script runs only as the editor shows it, and opening
    another file does not stop the window's reading.
  * LK7 -- a request longer than the window reads is not sent.

What the terminal refuses, asks and runs is held by TM1-TM11, beside it
(rust/oo_code/tests/review.rs and terminal.rs).
"""

from __future__ import annotations

import ast
import json
import os
import socket
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_provenance_gate_contracts as pv

from opti_oignon.agent import allowlists, links, tools

BUDGET_S = {
    "test_lk1_nothing_is_offered_while_nothing_is_shared": 4.0,
    "test_lk2_a_request_and_its_answer_are_carried": 4.0,
    "test_lk3_a_stopped_run_withdraws_its_request": 6.0,
    "test_lk4_every_tool_has_a_class_and_the_lists_are_the_table_now_seventeen_and_eleven": 10.0,
    "test_lk5_the_add_on_opens_no_port_and_always_asks_for_what_cannot_be_foreseen": 2.0,
    "test_lk6_what_is_allowed_is_what_was_read": 6.0,
    "test_lk7_a_request_the_window_would_not_read_is_not_sent": 4.0,
}
_ADDON = Path(links.__file__).resolve().parent.parent / "bridges" / "blender_oo.py"


@pytest.fixture
def run(monkeypatch):
    # A door's path holds 107 characters at most, as the session's own folder is short: never under a long TMPDIR.
    with tempfile.TemporaryDirectory(prefix="oo-doors-", dir="/tmp") as folder:
        monkeypatch.setenv("XDG_RUNTIME_DIR", folder)
        (Path(folder) / "oo").mkdir(mode=0o700)
        yield Path(folder) / "oo"


class _Window:
    """A window's door: answers each request with ``answer``, or keeps it waiting when that is None."""

    def __init__(self, folder: Path, tool: str, answer: dict | None) -> None:
        self.asked: list[dict] = []
        self.left = threading.Event()
        self.door = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.door.bind(str(folder / links.DOORS[tool]))
        self.door.listen(2)
        threading.Thread(target=self._serve, args=(answer,), daemon=True).start()

    def _serve(self, answer) -> None:
        while True:
            try:
                line, _ = self.door.accept()
            except OSError:
                return
            with line:
                line.settimeout(5)
                held = b""
                while not held.endswith(b"\n"):
                    piece = line.recv(4096)
                    if not piece:
                        break
                    held += piece
                if not held:
                    continue
                self.asked.append(json.loads(held))
                if answer is None:
                    if line.recv(1) == b"":
                        self.left.set()
                else:
                    line.sendall(json.dumps(answer).encode() + b"\n")


def test_lk1_nothing_is_offered_while_nothing_is_shared(run):
    assert links.shared() == []
    assert not {links.TERMINAL, links.BLENDER} & set(tools.build_tool_set("daily").names)
    assert links.make_handler(links.TERMINAL)({"command": "ls"}).startswith("Not done: the user no longer shares it")
    _Window(run, links.TERMINAL, {"ran": True})
    assert links.shared() == [links.TERMINAL]
    handlers = {name: links.make_handler(name) for name in links.DOORS}
    assert tools.with_links(tools.build_tool_set("bulbe"), handlers).names == tools.build_tool_set("bulbe").names
    os.chmod(run, 0o755)
    assert links.shared() == []


def test_lk2_a_request_and_its_answer_are_carried(run):
    window = _Window(run, links.TERMINAL, {"ran": True, "ended": "exit code 0", "output": "words"})
    handler = links.make_handler(links.TERMINAL)
    offered = tools.with_links(tools.build_tool_set("daily"), {links.TERMINAL: handler})
    assert offered.names == [*tools.build_tool_set("daily").names, links.TERMINAL]
    assert offered.tool_handlers[links.TERMINAL]({"command": "ls", "force": True}) == "[exit code 0]\nwords"
    assert window.asked == [{"command": "ls"}], "nothing but the command reaches the window"
    assert handler({"command": " "}).startswith("Error") and len(window.asked) == 1
    asked = {"action": "add", "shape": "cube", "location": [0, 0, 1]}
    blender = _Window(run, links.BLENDER, {"ran": False, "why": "the user did not allow it"})
    assert links.make_handler(links.BLENDER)({**asked, "name": None}).startswith("Not done: the user did not allow it")
    assert blender.asked == [asked]
    assert "kept its output" in links._told({"ran": True, "withheld": True, "output": "", "ended": "exit code 0"})
    assert links._told({"ran": "yes"}).startswith("Not done")


def test_lk3_a_stopped_run_withdraws_its_request(run):
    window = _Window(run, links.TERMINAL, None)
    said = links.make_handler(links.TERMINAL, lambda: bool(window.asked))({"command": "ls"})
    assert said.startswith("Not done: the run was stopped") and window.left.wait(5)


def test_lk4_every_tool_has_a_class_and_the_lists_are_the_table_now_seventeen_and_eleven():
    loaded, restore = pv._agent_window()
    try:
        prov, held, allow = loaded[pv._PROV], loaded[pv._TOOLS], loaded[pv._ALLOW]
        names, table = [schema.name for schema in held.ALL_SCHEMAS], dict(prov.TOOL_EFFECTS)
        effects = prov.EFFECTS
        daily = {n for n in names if prov.permitted(table[n], "daily")}
        bulbe = {n for n in names if prov.permitted(table[n], "bulbe")}
        lists = (set(allow.DAILY_ALLOWLIST), set(allow.BULBE_ALLOWLIST))
        unknown_mode = {n for n in names if prov.permitted(table[n], "fortress")}
    finally:
        restore()
    chat = sorted(set(pv._declared_chat_tool_names()))
    assert effects == ("none", "session", "sandbox", "deferred", "network", "approved"), effects
    assert len(names) == 17 and len(chat) >= 9, (names, chat)
    assert [name for name in names + chat if table.get(name) not in effects] == []
    assert set(table) == set(names) | set(chat)
    assert (daily, bulbe) == lists and (len(daily), len(bulbe)) == (17, 11)
    assert unknown_mode == bulbe
    assert {name for name in names if table[name] == "approved"} == allowlists.LINK_TOOLS == set(links.DOORS)


def test_lk5_the_add_on_opens_no_port_and_always_asks_for_what_cannot_be_foreseen():
    tree = ast.parse(_ADDON.read_text(encoding="utf-8"))
    families = [ast.unparse(node.args[0]) for node in ast.walk(tree)
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "socket.socket"]
    assert families == ["socket.AF_UNIX"] * 2
    called = {ast.unparse(node.func).removeprefix("bpy.ops.") for node in ast.walk(tree)
              if isinstance(node, ast.Call) and ast.unparse(node.func).startswith("bpy.ops.")}
    assert {name for name in called if not name.startswith("mesh.primitive_")} == {"ed.undo_push"}, called
    asked = next(ast.unparse(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "ALWAYS_ASKED")
    assert ast.literal_eval(asked.removeprefix("frozenset(").removesuffix(")")) == {"script", "delete"}


def _addon(texts, timers):
    """The add-on, over a stand-in for Blender's own module: texts, timers and classes, nothing drawn."""
    class Text:
        def __init__(self):
            self.words = ""

        def as_string(self):
            return self.words

        def from_string(self, words):
            self.words = words

    class Texts(dict):
        def new(self, name):
            self[name] = Text()
            return self[name]

    held = Texts() if texts is None else texts
    bpy = SimpleNamespace(
        types=SimpleNamespace(Operator=object, Panel=object),
        props=SimpleNamespace(BoolProperty=lambda **k: False, IntProperty=lambda **k: 0),
        app=SimpleNamespace(timers=SimpleNamespace(register=lambda what, **how: timers.append(how))),
        data=SimpleNamespace(texts=held, objects={}),
        context=SimpleNamespace(window_manager=SimpleNamespace(windows=[]), scene=SimpleNamespace(objects=[])),
        ops=SimpleNamespace(ed=SimpleNamespace(undo_push=lambda **k: None)))
    module = types.ModuleType("blender_oo_under_test")
    before = sys.modules.get("bpy")
    sys.modules["bpy"] = bpy
    try:
        exec(compile(_ADDON.read_text(encoding="utf-8"), str(_ADDON), "exec"), module.__dict__)
    finally:
        sys.modules.pop("bpy") if before is None else sys.modules.__setitem__("bpy", before)
    return module, held


def test_lk6_what_is_allowed_is_what_was_read(run):
    timers, folder = [], run
    addon, texts = _addon(None, timers)
    for wrong in ({"action": "delete", "code": "x" * 500, "name": "Everything"}, {"action": "scene", "why": "x"}, {"action": ["scene"]},
                  {"action": "script", "code": "1", "name": "x"},
                  {"action": "move", "name": "A", "to": [1] * 900}):
        with pytest.raises(addon.Refused):
            addon.examined(wrong)
    assert "Cube" in addon.examined({"action": "delete", "name": "Cube"})
    ran = []
    addon.act = lambda asked: ran.append(asked) or {"ran": True, "output": "x"}
    addon.door_folder = lambda: str(folder)
    screen = SimpleNamespace(report=lambda *a: None)
    addon.OO_OT_share.execute(screen, None)
    assert timers and timers[0].get("persistent") is True, "opening another file must not stop the reading"

    def ask(request):
        line = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        line.connect(str(folder / "blender.sock"))
        line.sendall(json.dumps(request).encode() + b"\n")
        until = time.monotonic() + 5
        while addon._sharing.asked != request and time.monotonic() < until:
            time.sleep(0.01)
        assert addon._sharing.asked == request
        return line

    def allow(number):
        addon.OO_OT_answer.execute(SimpleNamespace(allowed=True, number=number, report=lambda *a: None), None)

    try:
        first = ask({"action": "delete", "name": "One"})
        shown = addon._sharing.number
        first.close()
        addon._tick()
        second = ask({"action": "delete", "name": "Two"})
        allow(shown)
        assert ran == [] and addon._sharing.asked is not None, "the yes was to a request that has gone"
        allow(addon._sharing.number)
        assert ran == [{"action": "delete", "name": "Two"}]
        second.close()
        script = ask({"action": "script", "code": "print(1)"})
        allow(addon._sharing.number)
        assert len(ran) == 1, "a script not yet open in the editor was not read"
        addon._tick()
        texts[addon.SCRIPT].from_string("print(2)")
        allow(addon._sharing.number)
        assert len(ran) == 1, "the text shown is not the script"
        addon._tick()
        allow(addon._sharing.number)
        assert ran[1:] == [{"action": "script", "code": "print(1)"}]
        script.close()
    finally:
        addon._sharing.close()


def test_lk7_a_request_the_window_would_not_read_is_not_sent(run):
    window = _Window(run, links.TERMINAL, {"ran": True})
    said = links.make_handler(links.TERMINAL)({"command": "echo " + "a" * (64 * 1024)})
    assert "too long" in said and window.asked == []
    source = (Path(links.__file__).resolve().parents[2] / "rust/oo_code/src/terminal.rs").read_text(encoding="utf-8")
    assert "const ASKED: usize = 64 * 1024;" in source and links._LONGEST[links.TERMINAL] == 64 * 1024
