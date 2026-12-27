#!/usr/bin/env python3
"""The delivered plugins do what the page says of them, and the Code panel says what a run gave.

Every delivered plugin that works on an answer returned the answer rewritten, and the chat read nothing of it; most
were shown a placeholder in place of the answer, for want of a permission their manifests never asked. The commands
they document (``/note``, ``/tasks``, ``/summary``, ``/gh``) reached no plugin.

  * PW1 -- each plugin that works on an answer, in its real worker, reads it and changes it, and is named;
  * PW2 -- the plugins' text is kept beside the answer, encrypted, and the answer's own words do not move;
  * PW3 -- a plugin not allowed to read the answer changes nothing of it, nor of what the next one is shown;
  * PW4 -- a command reaches the plugin that declares it and no other; an unknown one, a plugin that is off and words
    the plugin does not know are each said;
  * PW5 -- what one conversation said is neither summed up nor compared in another;
  * PW6 -- a manifest's commands are read in their closed shape, and never take a word of the chat's;
  * PW7 -- the question enforcer adds its instruction to a complex question and leaves a simple one;
  * PW8 -- a run's pictures come back whole, within bounds, never through a link;
  * PW9 -- the page: plain words, the commands suggested, what is runnable.

The workers are real, as plain processes. Local-only.
"""

import importlib
import json
import os
import re
import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import _frontend
import pytest

BUDGET_S = {
    "test_pw1_each_plugin_changes_the_answer_it_reads": 20.0,
    "test_pw1b_the_code_laid_out_is_the_same_program": 2.0,
    "test_pw1c_json_keeps_its_keys_and_its_numbers": 2.0,
    "test_pw2_the_plugins_text_is_kept_beside_the_answer": 5.0,
    "test_pw2b_the_chat_hands_it_to_the_page_and_the_store": 5.0,
    "test_pw3_a_plugin_that_may_not_read_changes_nothing": 3.0,
    "test_pw4_a_command_reaches_its_plugin_alone": 15.0,
    "test_pw4b_a_command_works_inside_the_real_walls": 15.0,
    "test_pw5_conversations_stay_apart": 10.0,
    "test_pw6_commands_are_read_in_their_closed_shape": 3.0,
    "test_pw7_the_question_enforcer_works_on_the_question": 6.0,
    "test_pw8_the_pictures_of_a_run_come_back": 5.0,
    "test_pw9_the_words_of_the_page": 10.0,
    "test_pw9b_the_page_shows_them": 40.0,
    "test_pw9d_the_changed_text_arrives_with_the_answer": 20.0,
    "test_pw9c_a_plugin_that_did_not_start_is_not_said_on": 2.0,
    "test_pw10_a_plugin_that_asks_for_more_waits_for_the_user_again": 3.0,
    "test_pw10b_the_page_says_why_it_is_off": 10.0,
    "test_pw11_a_plugin_put_off_by_its_update_stops_at_once": 15.0,
    "test_pw11b_an_install_that_did_not_start_says_so": 5.0,
}

_PLUGINS = Path(__file__).resolve().parent.parent / "opti_oignon" / "plugins"
_FOLDERS = {"citation-gen": "citation_gen", "code-formatter": "code_formatter"}

_LONG = " ".join(f"The river number {n} carries sand toward the wide delta every spring." for n in range(40))
_CODE = "Here:\n\n```python\ndef add(a, b):\n  total = a + b\n  return total\n\nprint(add(1, 2))\n```\n"


def _live(name):
    return importlib.import_module(name)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A registry of this contract's own over real workers, the one the hooks and the routes read."""
    isolation, manifests = _live("opti_oignon.plugin_isolation"), _live("opti_oignon.plugin_manifest")
    hooks = _live("opti_oignon.plugin_hooks").hook_manager
    registry = manifests.PluginRegistry(tmp_path / "plugins.db")
    manager = _live("opti_oignon.plugin_subprocess").PluginSubprocessManager(
        log_dir=tmp_path / "logs", data_root=tmp_path / "data",
        posture_provider=lambda: isolation.PluginPosture(mode=isolation.MODE_DIRECT, strict=False))
    loader = _live("opti_oignon.plugin_loader").PluginLoader(registry=registry, subprocess_manager=manager)
    monkeypatch.setattr(manifests, "plugin_registry", registry)

    def on(name, config=None, enable=True):
        import yaml

        home = tmp_path / "plugins" / name
        shutil.copytree(_PLUGINS / _FOLDERS.get(name, name), home, ignore=shutil.ignore_patterns("__pycache__"))
        data = yaml.safe_load((home / "manifest.yaml").read_text(encoding="utf-8"))
        registry.register(manifests.PluginManifest.from_dict(data), plugin_dir=str(home))
        if config:
            assert registry.set_config(name, config)
        if enable:
            loader.enable_plugin(name)

    def after(answer, conversation="c1", **data):
        report = hooks.execute("post_inference", conversation_id=conversation, redact_sensitive=True,
                               data={"response": answer, "message": "q", **data})
        assert report.failed == 0, [one.error for one in report.results]
        return _live("opti_oignon.plugin_answers").text_of(report, answer)

    yield SimpleNamespace(on=on, after=after, registry=registry, loader=loader, hooks=hooks,
                          answers=_live("opti_oignon.plugin_answers"))
    for name in list(loader.loaded_plugins):
        hooks.unregister_plugin(name)
    loader.shutdown_all()
    manager.stop_all()
    hooks.reset_stats()


def test_pw1_each_plugin_changes_the_answer_it_reads(world):
    seen = {
        "auto-tldr": (_LONG, None, "**TL;DR:**"),
        "calculator": ("It is calc(6*(7+1)), then calculate: 2+2\nand calc(x).", None, "- `6*(7+1)` = **48**\n- `2+2` = **4**"),
        "chain-of-thought-enforcer": ("Reasoning: it rains.\n\nAnswer: take a coat.", None, "coat"),
        "code-formatter": (_CODE, None, "    total = a + b"),
        "code-guardian": (_CODE, None, "```\n"),
        "markdown-beautifier": ("#Title\ntext", None, "# Title"),
        "response-stats": (_LONG, None, "words"),
        "task-extractor": ("You should do this.\n\n- [ ] Write the report before Friday\n", None, "`/tasks`"),
        "tone-shifter": ("It is plain.", {"active_mode": "academic"}, "It appears to be plain."),
    }
    for name, (answer, config, expected) in seen.items():
        world.on(name, config)
        kept = world.after(answer)
        assert kept is not None, f"{name} changed nothing"
        assert expected in kept["text"] and kept["text"] != answer and kept["by"] == [name], (name, kept)
        world.loader.disable_plugin(name)
        world.hooks.unregister_plugin(name)
    assert world.after("It is plain.") is None, "none is on: nothing is kept"
    world.on("diff-tracker")
    assert world.after(_CODE) is None, "a first version has nothing to be compared with"
    assert "```diff" in world.after(_CODE.replace("add(1, 2)", "add(1, 3)"))["text"]


def test_pw1b_the_code_laid_out_is_the_same_program():
    import runpy

    laid = runpy.run_path(str(_PLUGINS / "code_formatter/entry_point.py"))
    nested = "def f(a):\n    if a:\n      return [\n        1,\n      ]\n    text = \"\"\"x\n  kept\n\"\"\"\n    return text"
    assert laid["format_python"](nested) == nested.replace("      return [\n        1,\n      ]",
                                                           "        return [\n          1,\n        ]")
    assert laid["format_python"]("if a:\n\tb = 1\n\t# why\n\tc") == "if a:\n    b = 1\n    # why\n    c"
    assert laid["format_python"]("if a:\n  # one\n  b\n# two\nc") == "if a:\n    # one\n    b\n# two\nc"
    words = 'if a:\n  s = f"""\n  {b}"""\n  c'
    assert laid["format_python"](words) == 'if a:\n    s = f"""\n  {b}"""\n    c', "the words of a string stay"
    for kept in ("def (", "x = 1", "print('a'", 's = """a\n   \nb"""\nprint(1)', "  x = 1",
                 'if x:\n  s = f"""{\n  a =}"""'):
        assert laid["format_python"](kept) == kept
    text = 'a\n```python\nif x:\n  y()\n```\nb\n```json\n{"a":1}\n```\nc\n```sh\nls  \n```'
    assert laid["format_response_blocks"](text) == (
        'a\n```python\nif x:\n    y()\n```\nb\n```json\n{\n  "a": 1\n}\n```\nc\n```sh\nls  \n```', 2)


def test_pw1c_json_keeps_its_keys_and_its_numbers():
    import runpy

    laid = runpy.run_path(str(_PLUGINS / "code_formatter/entry_point.py"))
    for kept in ('{"a":1,"a":2}', '{"a":1e400}', '{"a":0.12345678901234567890}', '{"a":NaN}', '{"a":1.50}', '  {"a":1}'):
        assert laid["format_json"](kept) == kept
    assert laid["format_json"]('{"b":[1.5,12345678901234567890]}') == '{\n  "b": [\n    1.5,\n    12345678901234567890\n  ]\n}'
    for block in ('```jsonl\n{"a":1}\n```', '1. x\n   ```json\n{"a":1}\n   ```'):
        assert laid["format_response_blocks"](block) == (block, 0)


def test_pw2_the_plugins_text_is_kept_beside_the_answer(tmp_path, monkeypatch):
    store = _live("opti_oignon.conversation")
    # A seal of the test's own: the machine that runs it may hold no key.
    monkeypatch.setattr(store, "_encrypt", lambda text: "sealed:" + text.encode().hex())
    monkeypatch.setattr(store, "_decrypt", lambda text: bytes.fromhex(text.removeprefix("sealed:")).decode())
    manager = store.ConversationManager(db_path=tmp_path / "c.db")
    talk = manager.create_conversation(title="t")
    asked = manager.add_message(talk.id, "user", "q")
    said = manager.add_message(talk.id, "assistant", "the answer", model="m",
                               metadata={"web_sources": [{"n": 1, "title": "t", "url": "https://a.example/"}]})
    kept = {"text": "the changed answer", "by": ["auto-tldr"]}
    assert manager.keep_with_answer(talk.id, said.id, "plugin_text", kept)
    assert not manager.keep_with_answer(talk.id, asked.id, "plugin_text", kept), "a question is no answer"
    assert not manager.keep_with_answer("other", said.id, "plugin_text", kept)
    read = manager.get_messages(talk.id)[-1]
    assert read.content == "the answer" and read.metadata["plugin_text"] == kept
    assert read.metadata["web_sources"][0]["url"] == "https://a.example/", "what it already kept stays"
    route = _live("opti_oignon.api.routes_conversations")
    assert route._plugin_text_of(read) == kept
    assert route._plugin_text_of(SimpleNamespace(metadata={"plugin_text": {"text": 3, "by": ["a b"]}})) is None
    sealed = store._sealed_metadata({"plugin_text": kept})
    assert "changed" not in sealed
    with sqlite3.connect(tmp_path / "c.db") as raw:
        assert "changed answer" not in str(raw.execute("SELECT metadata FROM messages").fetchall())
    assert store._opened_metadata(json.loads(sealed)) == {"plugin_text": kept}


def test_pw2b_the_chat_hands_it_to_the_page_and_the_store():
    """The chat's own frame and the store are given the same text, from the turn's saved row."""
    source = (_PLUGINS.parent / "api/routes_chat.py").read_text(encoding="utf-8")
    assert "_plugin_answers.text_of(post_report, full_response)" in source
    kept = source[source.index("done_metadata[_plugin_answers.KEY] = plugin_text"):]
    assert "conversation_manager.keep_with_answer, conversation_id, rows[-1]" in kept[:700]
    assert kept.index("keep_with_answer") < kept.index('_send_token(websocket, "done"')


def test_pw3_a_plugin_that_may_not_read_changes_nothing(world):
    from opti_oignon.plugin_manifest import PluginManifest

    def manifest(name, permissions):
        world.registry.register(PluginManifest(name=name, version="1.0.0", author="a", description="d",
                                               entry_point="e.py", permissions=permissions), plugin_dir="/nowhere")
    manifest("blind", [])
    manifest("reader", ["inference_content"])
    shown = []
    world.hooks.register("post_inference", "blind", lambda ctx: {"response": ctx.data["response"] + " (mine)"}, priority=1)
    world.hooks.register("post_inference", "blind", lambda ctx: {"response": "6 words", "note": "n"}, priority=0)
    world.hooks.register("post_inference", "reader",
                         lambda ctx: shown.append(ctx.data["response"]) or {"response": ctx.data["response"] + "!"}, priority=2)
    try:
        assert world.after("the answer") == {"text": "the answer!", "by": ["reader"]}
        assert shown == ["the answer"]
    finally:
        world.hooks.unregister_plugin("blind")
        world.hooks.unregister_plugin("reader")


def test_pw4_a_command_reaches_its_plugin_alone(world, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    routes = _live("opti_oignon.api.routes_plugins")
    monkeypatch.setattr(routes, "_get_registry", lambda: world.registry)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes._get_current_user] = lambda: {"id": "u"}
    client = TestClient(app)

    def give(text):
        answer = client.post("/api/plugins/command", json={"text": text, "conversation_id": "c1"})
        return answer.status_code, answer.json()

    world.on("scratchpad")
    world.on("task-extractor", enable=False)
    status, said = give("/note buy seeds")
    assert status == 200 and said["plugin"] == "scratchpad" and said["text"].startswith("Note #1 saved")
    assert "buy seeds" in give("/notes")[1]["text"]
    world.loader.disable_plugin("scratchpad")
    world.loader.enable_plugin("scratchpad")
    assert "buy seeds" in give("/notes")[1]["text"], "a note outlives the plugin's process"
    offered = client.get("/api/plugins/commands").json()["commands"]
    assert {one["plugin"] for one in offered} == {"scratchpad"} and offered[0]["usage"] == "/note <text>"
    assert give("/tasks")[0] == 404 and give("hello")[0] == 404 and give("/notesomething")[0] == 404
    status, said = give("/notes please")
    assert status == 422 and "/notes" in said["detail"]
    listed = client.get("/api/plugins").json()
    assert isinstance(listed["blocked"], str)
    assert {p["name"]: bool(p["commands"]) for p in listed["plugins"]} == {"scratchpad": True, "task-extractor": True}
    # Another plugin with the same hook is not called.
    called = []
    world.hooks.register("tool_call", "other", lambda ctx: called.append(ctx.data), priority=1)
    try:
        assert give("/notes")[0] == 200 and called == []
    finally:
        world.hooks.unregister_plugin("other")
    monkeypatch.setattr(routes._emergency_stop, "guard_http", lambda: (_ for _ in ()).throw(
        routes.HTTPException(status_code=503, detail="stopped")))
    assert give("/notes")[0] == 503


def test_pw4b_a_command_works_inside_the_real_walls(tmp_path, monkeypatch):
    """The posture this machine gives its plugins, and not a plain process: the notes are written inside bubblewrap."""
    isolation, manifests = _live("opti_oignon.plugin_isolation"), _live("opti_oignon.plugin_manifest")
    posture = isolation.resolve_posture()
    if posture.mode != isolation.MODE_BWRAP:
        pytest.skip(f"no bubblewrap here: {posture.reason[:120]}")
    import yaml

    hooks = _live("opti_oignon.plugin_hooks").hook_manager
    registry = manifests.PluginRegistry(tmp_path / "plugins.db")
    manager = _live("opti_oignon.plugin_subprocess").PluginSubprocessManager(
        log_dir=tmp_path / "logs", data_root=tmp_path / "data", posture_provider=lambda: posture)
    loader = _live("opti_oignon.plugin_loader").PluginLoader(registry=registry, subprocess_manager=manager)
    monkeypatch.setattr(manifests, "plugin_registry", registry)
    data = yaml.safe_load((_PLUGINS / "scratchpad/manifest.yaml").read_text(encoding="utf-8"))
    registry.register(manifests.PluginManifest.from_dict(data), plugin_dir=str(_PLUGINS / "scratchpad"))
    try:
        loader.enable_plugin("scratchpad")
        run = _live("opti_oignon.plugin_answers").run_command
        assert "saved" in run("/note behind the walls", registry.list_plugins())["text"]
        assert "behind the walls" in run("/notes", registry.list_plugins())["text"]
        assert list((tmp_path / "data").rglob("scratchpad.db"))
    finally:
        hooks.unregister_plugin("scratchpad")
        loader.shutdown_all()
        manager.stop_all()
        hooks.reset_stats()


def test_pw5_conversations_stay_apart(world):
    world.on("session-summarizer")
    world.on("diff-tracker")
    world.after("The harbour of Brest is deep. " + _CODE, conversation="one", message="Where is it deep?")
    assert world.after(_CODE.replace("add(1, 2)", "add(1, 3)"), conversation="two") is None, "another conversation's code"
    records = world.registry.list_plugins()

    def summary(conversation):
        return world.answers.run_command("/summary", records, conversation)["text"]
    assert "Brest" in summary("one") and "Brest" not in summary("two") and "Nothing" in summary("three")
    assert "again" in world.answers.run_command("/summary reset", records, "one")["text"]
    assert "Nothing" in summary("one") and "1 answer" in summary("two")


def test_pw6_commands_are_read_in_their_closed_shape(tmp_path):
    answers = _live("opti_oignon.plugin_answers")

    def record(name, lines, state="enabled", hooks=("tool_call",)):
        home = tmp_path / name
        home.mkdir()
        (home / "manifest.yaml").write_text(json.dumps({"name": name, "commands": lines}), encoding="utf-8")
        return SimpleNamespace(state=state, plugin_dir=str(home), manifest=SimpleNamespace(name=name, hooks=list(hooks)))
    odd = [{"usage": "/code run"}, {"usage": "note"}, {"usage": "/Note"}, {"usage": 3}, "x", {"usage": "/a " + "b" * 90}]
    first = record("b-first", [*odd, {"usage": "/go  <x>", "about": "A\nline"}])
    assert answers.declared(first.plugin_dir) == [{"command": "/go", "usage": "/go <x>", "about": "A line"}]
    second = record("a-second", [{"usage": "/go now"}, {"usage": "/mine"}])
    off = record("off", [{"usage": "/off"}], state="disabled")
    no_hook = record("no-hook", [{"usage": "/none"}], hooks=("post_inference",))
    assert [(c["plugin"], c["usage"]) for c in answers.commands([first, second, off, no_hook])] == [
        ("a-second", "/go now"), ("a-second", "/mine")]
    assert answers.declared(tmp_path / "nowhere") == []
    for home in _PLUGINS.iterdir():
        text = (home / "manifest.yaml").read_text(encoding="utf-8") if (home / "manifest.yaml").exists() else ""
        assert len(answers.declared(home)) == text.count("- usage:"), home.name


def test_pw7_the_question_enforcer_works_on_the_question(world):
    world.on("chain-of-thought-enforcer")

    def asked(question):
        report = world.hooks.execute("pre_inference", data={"message": question, "model": "m"}, redact_sensitive=True)
        assert report.failed == 0
        return report.final_data["message"]
    question = "Why does the tide rise twice a day, and how does the moon explain it?"
    assert asked(question).startswith(question + "\n\n") and asked("Hello there") == "Hello there"


def test_pw8_the_pictures_of_a_run_come_back(tmp_path, monkeypatch):
    route = _live("opti_oignon.api.routes_code")
    made = {}
    for name, body in {"a.png": b"\x89PNG1", "b.svg": b"<svg/>", "c.jpg": b"x" * 40, "d.txt": b"t"}.items():
        made[name] = tmp_path / name
        made[name].write_bytes(body)
    link = tmp_path / "l.png"
    os.symlink(made["a.png"], link)
    paths = [str(p) for p in (*made.values(), link, tmp_path / "gone.png")]
    assert [(one["name"], one["src"][:22]) for one in route._images(paths)] == [
        ("a.png", "data:image/png;base64,"), ("c.jpg", "data:image/jpeg;base64")]
    monkeypatch.setattr(route, "_PICTURE_BYTES", 30)
    assert [one["name"] for one in route._images(paths)] == ["a.png"], "one too heavy is only named"
    assert route._images(None) == []
    said = route.list_languages()
    assert "python" in said["languages"] and said["enabled"] is route.code_executor.enabled


_DRIVER = r"""
const { fixed, permissionWords, settingFields, settingValues, startFailure, suggested, whenItActs, written } = await import(process.env.OO_WORDS);
const { runsAs, took } = await import(process.env.OO_RUNS);
const all = [{ command: '/note', usage: '/note <text>', about: '' }, { command: '/notes', usage: '/notes', about: '' },
  { command: '/note', usage: '/note delete <number>', about: '' }, { command: '/tasks', usage: '/tasks', about: '' }];
const ask = (text) => suggested(text, all).map((one) => one.usage);
console.log('RESULT ' + JSON.stringify({
  acts: whenItActs({ hooks: ['post_inference', 'tool_call'], permissions: [], commands: all }),
  none: whenItActs({ hooks: ['tool_call'], permissions: [], commands: [] }),
  permission: [permissionWords('inference_content'), permissionWords('odd')],
  bwrap: startFailure('p', 'not started: bubblewrap is not available (x)'), plain: startFailure('p', 'boom'),
  slash: ask('/').length, note: ask('/note'), del: ask('/note d'), whole: ask('/tasks'), text: ask('/note buy'), prose: ask('a /note'),
  written: [written('/note delete <number>'), written('/notes'), fixed('/gh issues <owner/repo>')],
  runs: [runsAs('Py'), runsAs('sh'), runsAs('R'), runsAs('sql'), runsAs(null), runsAs('constructor')],
  took: [took(0.1234), took(2.34)]
}));
const schema = { tone: { type: 'string', enum: ['none', 'formal'], default: 'none' }, on: { type: 'boolean', default: true },
  max_words: { type: 'integer', default: 5 }, rules: { type: 'object', default: {} } };
const fields = settingFields(schema, { tone: 'formal', other: 1 });
const set = (key, value) => settingValues(fields.map((one) => (one.key === key ? { ...one, value } : one)), { other: 1 });
console.log('FIELDS ' + JSON.stringify([fields.map((one) => [one.name, one.kind, one.value]), set('max_words', '7'), set('max_words', ''), set('rules', '{')]));
console.log('PASS ' + process.argv[2]);
"""


def test_pw9_the_words_of_the_page():
    lib = "frontend/src/lib"
    out = _frontend.run_ts({"OO_WORDS": f"{lib}/plugins/words.ts", "OO_RUNS": f"{lib}/chat/runnable.ts"}, _DRIVER, "words")
    said = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    assert said == {
        "acts": "Works on each answer, answers /note, /notes, /tasks", "none": "",
        "permission": ["Reads your questions and the answers", "odd"],
        "bwrap": {"said": "p did not start: plugins run inside bubblewrap, and it does not work on this machine.",
                  "detail": "not started: bubblewrap is not available (x)"},
        "plain": {"said": "p did not start: boom", "detail": ""},
        "slash": 4, "note": ["/note <text>", "/notes", "/note delete <number>"], "del": ["/note delete <number>"],
        "whole": [], "text": [], "prose": [],
        "written": ["/note delete ", "/notes", "/gh issues"],
        "runs": ["python", "bash", "r", None, None, None], "took": ["123 ms", "2.3 s"],
    }
    drawn, right, empty, odd = json.loads(next(line for line in out.splitlines() if line.startswith("FIELDS "))[len("FIELDS "):])
    assert drawn == [["Tone", "choice", "formal"], ["On", "switch", True], ["Max words", "number", 5], ["Rules", "json", "{}"]]
    assert right == {"values": {"other": 1, "tone": "formal", "on": True, "max_words": 7, "rules": {}}}
    assert empty == {"wrong": "Max words: a number is needed"} and odd == {"wrong": "Rules: this is not valid JSON"}


_FRAME = """
const { responseOf } = await import(process.env.OO_STREAM);
const { commandOf } = await import(process.env.OO_RANGES);
const { looksLikeCommand } = await import(process.env.OO_WORDS);
const some = [{ command: '/note' }, { command: '/gh' }];
const of = (text, ranges = []) => commandOf(text, ranges, some)?.command ?? null;
console.log('COMMANDS ' + JSON.stringify([of('/note x'), of(' /Note\\nx'), of('/gh\\tauth t'), of('/notes'), of('/note x', [[0, 3]]), of('say /note')]));
console.log('LOOKS ' + JSON.stringify(['/gh auth x', '/GH', '/code x', '/home/me', 'a /gh', '/'].map(looksLikeCommand)));
const changed = { text: 'theirs', by: ['auto-tldr'] };
const frame = (metadata) => responseOf({ type: 'done', content: 'the model', metadata }, 'c');
console.log('RESULT ' + JSON.stringify([frame({ plugin_text: changed }).plugin_text, frame({}).plugin_text ?? null, frame({ plugin_text: changed }).content]));
console.log('PASS ' + process.argv[2]);
"""


def test_pw9d_the_changed_text_arrives_with_the_answer():
    """Not only when the conversation is opened again: the last frame's own reader keeps it."""
    lib = "frontend/src/lib"
    out = _frontend.run_ts({"OO_STREAM": f"{lib}/chat/stream.ts", "OO_RANGES": f"{lib}/pasteRanges.ts",
                            "OO_WORDS": f"{lib}/plugins/words.ts"}, _FRAME, "frame")
    said = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    assert said == [{"text": "theirs", "by": ["auto-tldr"]}, None, "the model"]
    assert 'COMMANDS ["/note","/note","/gh",null,null,null]' in out, out[-600:]
    assert "LOOKS [true,true,false,false,false,false]" in out, out[-600:]


def _words(html):
    return " ".join(re.sub(r"<[^>]+>", " ", html).split())


def test_pw9b_the_page_shows_them():
    page = _frontend.ssr()
    lib = "frontend/src/lib/components"
    message = {"id": 1, "role": "assistant", "content": "the model wrote this", "timestamp": None, "model": "m",
               "token_estimate": 1, "plugin_text": {"text": "the plugin wrote that", "by": ["auto-tldr", "response-stats"]}}
    shown = _words(page.render(f"{lib}/chat/ChatMessage.svelte", {"message": message}).html)
    assert "the plugin wrote that" in shown and "the model wrote this" not in shown
    assert "Changed by auto-tldr, response-stats" in shown and "Show the model's words" in shown.replace("&#39;", "'")
    plain = _words(page.render(f"{lib}/chat/ChatMessage.svelte", {"message": {**message, "plugin_text": None}}).html)
    assert "the model wrote this" in plain and "Changed by" not in plain
    reply = _words(page.render(f"{lib}/plugins/CommandReply.svelte",
                               {"command": "/notes", "plugin": "scratchpad", "text": "**Scratchpad**: none"}).html)
    assert "scratchpad /notes" in reply and "Not part of the conversation" in reply
    block = {"type": "code", "code": "print(1)", "closed": True}
    code = f"{lib}/chat/markdown/CodeBlock.svelte"
    assert "Open to run" in page.render(code, {"node": {**block, "lang": "python"}}).html
    assert "Open to run" not in page.render(code, {"node": {**block, "lang": "sql"}}).html
    assert "Open to run" not in page.render(code, {"node": {**block, "lang": "python", "closed": False}}).html


def test_pw9c_a_plugin_that_did_not_start_is_not_said_on():
    """One switch for both panels, which reads the server's answer; no panel calls the routes itself."""
    lib = _PLUGINS.parents[1] / "frontend/src/lib"
    store = (lib / "stores/plugins.ts").read_text(encoding="utf-8")
    assert "if (answer.success) {" in store and "startFailure(plugin.name, answer.error" in store
    for panel in ("components/settings/PluginsPanel.svelte", "components/panels/PluginsQuickPanel.svelte"):
        source = (lib / panel).read_text(encoding="utf-8")
        assert "<PluginSwitch {plugin} on:changed={load} />" in source and "enablePlugin" not in source, panel


def test_pw10_a_plugin_that_asks_for_more_waits_for_the_user_again(tmp_path):
    """Enabled for what it asked then: a new version that reads the messages is not on until the user says so."""
    from opti_oignon import plugin_manifest as pm

    def version(number, *permissions):
        return pm.PluginManifest(name="tidy", version=number, description="d", author="a", entry_point="plugin.py",
                                 hooks=["post_inference"], permissions=list(permissions))

    registry = pm.PluginRegistry(tmp_path / "plugins.db")
    registry.register(version("1.0.0"), str(tmp_path), auto_enable=True)
    assert registry.register(version("1.0.1"), str(tmp_path)).state == pm.PLUGIN_STATE_ENABLED, "nothing more is asked"
    registry.register(version("1.1.0", "inference_content"), str(tmp_path))
    kept = pm.PluginRegistry(tmp_path / "plugins.db")
    assert kept.get("tidy").state == pm.PLUGIN_STATE_DISABLED
    assert kept.asks_more("tidy") == ["inference_content"] and kept.asks_more("nobody") == []
    kept.register(version("1.1.1", "inference_content", "network_outbound"), str(tmp_path))
    assert kept.asks_more("tidy") == ["inference_content", "network_outbound"], "a second update names all it asks"
    kept.set_state("tidy", pm.PLUGIN_STATE_ENABLED)
    kept.set_state("tidy", pm.PLUGIN_STATE_DISABLED)
    assert kept.asks_more("tidy") == [], "turned off by the user, it is off for no other reason"
    kept.set_state("tidy", pm.PLUGIN_STATE_ENABLED)
    assert kept.register(version("1.2.0"), str(tmp_path)).state == pm.PLUGIN_STATE_ENABLED, "less is asked"


def test_pw10b_the_page_says_why_it_is_off(tmp_path, monkeypatch):
    from opti_oignon import plugin_manifest as pm
    from opti_oignon.api import routes_plugins

    registry = pm.PluginRegistry(tmp_path / "plugins.db")
    for number, asked in (("1.0.0", []), ("1.1.0", ["inference_content"])):
        registry.register(pm.PluginManifest(name="tidy", version=number, description="d", author="a",
                                            entry_point="plugin.py", hooks=["post_inference"], permissions=asked),
                          str(tmp_path), auto_enable=not asked)
    monkeypatch.setattr(routes_plugins, "_get_registry", lambda: registry)
    monkeypatch.setattr(routes_plugins, "_blocked", lambda: "")
    (one,) = routes_plugins.list_plugins(state=None).plugins
    assert (one.state, one.asks_more) == ("disabled", ["inference_content"])
    lib = "frontend/src/lib"
    said = _frontend.run_ts({"OO_WORDS": f"{lib}/plugins/words.ts"}, """
const { asksMore } = await import(process.env.OO_WORDS);
console.log(asksMore(['inference_content', 'odd']));
console.log('PASS asks');
""", "asks")
    assert "asks for more: Reads your questions and the answers, odd. Turn it on to allow it." in said, said
    switch = next((_PLUGINS.parents[1] / lib).rglob("PluginSwitch.svelte")).read_text(encoding="utf-8")
    assert "plugin.asks_more?.length}" in switch and "{asksMore(plugin.asks_more)}" in switch


def test_pw11_a_plugin_put_off_by_its_update_stops_at_once(world, tmp_path):
    """Its old hook would be handed what the new version asks for, and the user never allowed."""
    import yaml

    world.on("code-formatter", enable=False)
    home = tmp_path / "plugins" / "code-formatter"
    asked = yaml.safe_load((home / "manifest.yaml").read_text(encoding="utf-8"))

    def version(number, *permissions):
        (home / "manifest.yaml").write_text(yaml.safe_dump({**asked, "version": number,
                                                            "permissions": list(permissions)}), encoding="utf-8")
        world.loader.install_plugin(home)

    version("0.9.0")
    world.loader.enable_plugin("code-formatter")
    assert "code-formatter" in world.loader.loaded_plugins, "control: it runs"
    version("0.9.1")
    assert "code-formatter" in world.loader.loaded_plugins, "an update that asks for nothing more leaves it on"
    version("1.1.0", "inference_content")
    assert world.registry.get("code-formatter").state == "disabled"
    assert "code-formatter" not in world.loader.loaded_plugins, "its worker is still there"
    assert world.after(_CODE) is None, "it is off, and still read the answer"


def test_pw11b_an_install_that_did_not_start_says_so(tmp_path):
    from opti_oignon import plugin_installer, plugin_manifest

    source = Path(plugin_installer.__file__).read_text(encoding="utf-8")
    said = source.split("installed from URL", 1)[1].split("logger.info(msg)", 1)[0]
    assert said.index("if refused:") < said.index("elif auto_enable:") and "but it did not start: {refused}" in said
    assert source.count("self._loader.stop_if_put_off(m.name)") == 1, "the other way in lets it run on"
    assert plugin_manifest.PLUGIN_STATE_DISABLED == "disabled"
