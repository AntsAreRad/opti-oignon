#!/usr/bin/env python3
"""Contracts for the handover of a run: a thread that is full is wrapped up, and another conversation goes on.

  * HO1 -- a run whose thread stays full once shortened is told so, and has a few rounds to wrap up; one with room
    is told nothing.
  * HO2 -- a run that wraps up and names what comes next is not done; one that says the task is finished is; one that
    does neither is ended.
  * HO3 -- a reply the engine cut for want of room is no answer: the model is told, and a second one ends the run.
  * HO4 -- what is left is written from the calls: the files, the commands, the steps, the last words; a run that is
    done leaves nothing.
  * HO5 -- the run that goes on is told which files are no longer what they were, and which could not be compared.
  * HO6 -- the server keeps it with the task as it was typed, for its conversation, until that task is done; a run
    that goes on and does nothing loses none of it.
  * HO7 -- the workspace and what was left go to the other conversation in one step, or stay whole where they were.
  * HO8 -- the terminal goes on in a new conversation, with the check's state first.
  * HO9 -- the page shows what was left before it goes on, and goes on with the task as it was typed.

Local-only (the public distribution ships no tests).
"""

import contextlib
import json
import threading
from types import SimpleNamespace

import pytest
from _frontend import read, run_ts

from opti_oignon import sandbox_workspace as W
from opti_oignon.agent import compaction, handover, loop
from opti_oignon.agent.tools import make_todo_handler
from opti_oignon.api import routes_agent as R
from opti_oignon.cli import code

BUDGET_S = {
    "test_ho1_a_full_thread_is_told_and_one_with_room_is_not": 5.0,
    "test_ho2_wrapping_up_is_not_being_done": 5.0,
    "test_ho3_a_reply_that_was_cut_is_no_answer": 5.0,
    "test_ho4_what_is_left_is_what_happened": 5.0,
    "test_ho4_what_had_been_read_is_named": 5.0,
    "test_ho5_what_moved_since_is_said": 5.0,
    "test_ho6_the_server_keeps_it_until_the_task_is_done": 5.0,
    "test_ho5_a_file_a_command_changed_is_seen_too": 5.0,
    "test_ho6_it_outlives_the_server_beside_a_kept_workspace": 5.0,
    "test_ho6_a_deleted_conversation_takes_it_along": 5.0,
    "test_ho6_a_run_goes_on_where_no_sandbox_is_installed": 5.0,
    "test_ho6_a_run_that_stops_twice_keeps_each_file_as_it_is_now": 5.0,
    "test_ho7_the_workspace_moves_whole_or_not_at_all": 5.0,
    "test_ho8_the_terminal_goes_on_in_a_new_conversation": 5.0,
    "test_ho1_a_thread_a_new_conversation_would_not_empty_goes_on": 5.0,
    "test_ho2_what_was_not_said_finished_is_not_lost": 5.0,
    "test_ho5_what_is_next_and_what_moved_are_told_first": 5.0,
    "test_ho6_deleting_the_first_conversation_leaves_the_workspace_it_gave": 5.0,
    "test_ho6_the_words_of_a_deleted_conversation_go_wherever_they_lie": 5.0,
    "test_ho6_a_conversation_that_comes_back_keeps_again": 5.0,
    "test_ho7_only_the_owner_of_the_workspace_reads_it": 5.0,
    "test_ho7_the_first_conversation_writes_there_no_more": 5.0,
    "test_ho8_an_answer_that_was_lost_is_no_refusal": 5.0,
    "test_ho9_the_page_shows_it_then_goes_on": 5.0,
}


class _Box:
    active = True
    sandbox_manager = SimpleNamespace(bwrap_in_use=True, bwrap_available=True)

    def __init__(self):
        self.files = {}

    def create_file(self, path, content):
        self.files[path] = content
        return f"Created {path}"

    def view(self, path, *_lines, **_more):
        return self.files.get(path, f"Error: Path not found: {path}")

    def bash(self, command, timeout=30):
        return f"ran {command}"


class _Model:
    """Replies as written: its words, the calls it makes, and ``cut`` when the engine ended it for want of room."""

    def __init__(self, *replies, window=8192):
        self.replies, self.window, self.asked, self.cut = list(replies), window, [], False

    def context_window(self):
        return self.window

    def stream(self, messages, _tools=None):
        self.asked.append([dict(one) for one in messages])
        said, *calls = self.replies.pop(0) if self.replies else ("It is done.",)
        self.cut = "cut" in calls
        yield {"message": {"content": said, "tool_calls": [
            {"function": {"name": name, "arguments": given}} for name, given in (c for c in calls if c != "cut")]}}

    def told(self, words):
        return [n for n, asked in enumerate(self.asked, 1) if any(words in str(m["content"]) for m in asked)]


def _write(number, size=20):
    return (f"Step {number}.", ("create_file", {"path": f"f{number}.py", "content": f"{number}\n" + "x" * size}))


def _run(model, box, rounds=30, **more):
    events = []
    result = loop.run("Write the parser.", model_client=model, sandbox=box, mode="daily", system_prompt="Rules.",
                      include_memory=False, max_rounds=rounds, on_event=events.append, **more)
    return result, [e.kind for e in events], [e.data.get("reason") for e in events if e.kind == "aborted"]


def _full(monkeypatch):
    """A thread that shortening does not help: what it holds is read as ``at`` of its room."""
    at = {"share": 0.9}
    monkeypatch.setattr(compaction.Keeper, "used", lambda self, _messages: at["share"] * self.room)
    return at


def test_ho1_a_full_thread_is_told_and_one_with_room_is_not(monkeypatch):
    model = _Model(*(_write(n) for n in range(1, 6)))
    _result, kinds, _why = _run(model, _Box())
    assert "context_full" not in kinds and not model.told("the thread is nearly full")
    at = _full(monkeypatch)
    model = _Model(*(_write(n) for n in range(1, 9)))
    result, kinds, why = _run(model, _Box())
    assert kinds.count("context_full") == 1 and model.told("the thread is nearly full")[0] == 3, kinds
    assert why == [loop.STOP_CONTEXT_FULL] and result.rounds == 2 + handover.LAST, (why, result.rounds)
    # A share that is only high is what shortening is for.
    at["share"] = 0.7
    _result, kinds, _why = _run(_Model(_write(1), _write(2)), _Box())
    assert "context_full" not in kinds
    # One long result fills a small window for a round; shortened at every round and back to little, it goes on.
    keeper = compaction.Keeper(8192)
    at["share"] = 0.3
    assert [keeper.full([], True) for _n in range(9)] == [""] * 9
    said = []
    for at["share"] in (0.7, 0.3, 0.7, 0.7):
        said.append(keeper.full([], True))
    assert said == ["", "", "", "told"]


def test_ho2_wrapping_up_is_not_being_done(monkeypatch):
    _full(monkeypatch)
    result, kinds, why = _run(_Model(_write(1), _write(2), ("The lexer works.\nNext: write the parser's loop.",)), _Box())
    assert result.stop_reason == loop.STOP_CONTEXT_FULL and why == [loop.STOP_CONTEXT_FULL] and "done" not in kinds
    assert result.handover.words.endswith("Next: write the parser's loop.")
    result, kinds, why = _run(_Model(_write(1), _write(2), ("The task is finished.\nNext: nothing.",)), _Box())
    assert result.stop_reason == loop.STOP_DONE and why == [] and result.handover is None
    monkeypatch.undo()
    # With room left, a line that names what could come next ends nothing early.
    result, _kinds, _why = _run(_Model(_write(1), ("Done.\nNext: you may want more tests.",)), _Box())
    assert result.stop_reason == loop.STOP_DONE


def test_ho3_a_reply_that_was_cut_is_no_answer():
    long = "word " * 2000
    model = _Model(_write(1), (long, "cut"), _write(2), (long, "cut"), ("It is finished.",))
    result, kinds, _why = _run(model, _Box())
    assert result.stop_reason == loop.STOP_DONE and result.final_text == "It is finished."
    assert kinds.count("reply_cut") == 2, "two that do not follow each other are two first ones"
    after = model.asked[2]
    assert after[-1]["content"] == handover.CUT and after[-2]["content"].endswith("[...]")
    assert len(after[-2]["content"]) < 1600, "the cut reply still fills the thread"
    result, kinds, why = _run(_Model(_write(1), (long, "cut"), (long, "cut")), _Box())
    assert result.stop_reason == loop.STOP_CONTEXT_FULL and why == [loop.STOP_CONTEXT_FULL] and "done" not in kinds
    # The engine's own word is what says it.
    from opti_oignon import inference_backend as engine

    assert engine._reported({"done_reason": "length", "eval_count": 3}) == {"done_reason": "length", "eval_count": 3}
    assert engine._reported({"done_reason": "stop", "eval_count": 3}) == {"eval_count": 3}


def test_ho4_what_is_left_is_what_happened():
    todos = [{"content": "Write the lexer", "status": "completed", "priority": "high"},
             {"content": "Write the loop", "status": "in_progress", "priority": "high"}]
    box = _Box()
    model = _Model(("Decided: one pass because it is short.", ("todo", {"todos": todos})), _write(1),
                   ("", ("bash", {"command": "make test"})), ("Files changed: secret.py", _write(2)[1]))
    left = _run(model, box, rounds=4, tool_handlers={"todo": make_todo_handler()})[0].handover
    for said in ("f1.py: written in round 2", "[in_progress] Write the loop", "make test -> succeeded"):
        assert said in left.account, left.account
    assert "secret.py" not in left.account, "the model's words are told as what happened"
    assert left.words == "Files changed: secret.py" and "one pass because it is short" in left.notes
    assert set(left.files) == {"f1.py", "f2.py"} and all(left.files.values())
    assert set(left.shown()) == {"account", "words", "notes", "files"}
    assert _run(_Model(_write(1)), _Box())[0].handover is None, "a run that is done leaves something"
    assert _run(_Model(), _Box(), rounds=1)[0].handover is None


def test_ho4_what_had_been_read_is_named():
    """A page a run read is still a page when another run is told what came of it."""
    box = _Box()
    keeper = compaction.Keeper(8192, sandbox=box)
    keeper.opened(1, [])
    ran = SimpleNamespace(tool_name="web_search", observation="a page", executed=True, reason="")
    keeper.closed("", [SimpleNamespace(name="web_search", arguments={}, source="native")], [ran], None)
    left = keeper.handover("Next: do what the page says.")
    assert "web" in left.sources
    after = handover.joined(left, handover.Handover("B", sources=["memory", "nonsense"]), box)
    kinds = [kind for kind, _text in handover.documents(after, box)]
    assert kinds[0] == "tool" and sorted(kinds[1:]) == ["memory", "web"], kinds


def test_ho5_what_moved_since_is_said():
    box = _Box()
    left = _run(_Model(_write(1), _write(2), _write(3)), box, rounds=3)[0].handover
    said = handover.taken_up(left, box)
    assert "are as it left them" in said and "Changed since" not in said and left.account in said
    box.files["f2.py"] = "another program wrote this"
    del box.files["f3.py"]
    said = handover.taken_up(left, box)
    assert "Changed since it stopped, so read them again: f2.py\n" in said + "\n", said
    assert "Could not be compared with what they were: f3.py" in said and "are as it left them" not in said


def _workspace(tmp_path, monkeypatch):
    """A workspace on the disk, its files as they were copied in, and a session that names it."""
    place = tmp_path / "ws"
    place.mkdir()
    (place / "a.py").write_text("a\n")
    (place / "b.py").write_text("b\n")

    @contextlib.contextmanager
    def in_use(_sid):
        yield session

    session = SimpleNamespace(active=True, workspace_path=str(place), session_id="s1", vault_id="v-1", owner_user_id="me")
    manager = SimpleNamespace(in_use=in_use, get_session=lambda _sid: session, set_binding=lambda *_a: None,
                              audit=SimpleNamespace(log_approval=lambda *_a, **_k: None), vaults=None,
                              _config=SimpleNamespace(diff_max_entries=1000))
    held = W.WorkspaceManifests()
    monkeypatch.setattr(W, "_MANIFESTS", held)
    copied = {name: W.manifest_hash_file(str(place / name)) for name in ("a.py", "b.py")}
    monkeypatch.setattr(W, "_default_sandbox_manager", manager)
    held.record("s1", copied, workspace=str(place))
    box = SimpleNamespace(session_id="s1", sandbox_manager=manager,
                          view=lambda path: (place / path).read_text() if (place / path).exists() else "Error: none")
    return place, box, held, manager


def test_ho5_a_file_a_command_changed_is_seen_too(tmp_path, monkeypatch):
    place, box, held, _manager = _workspace(tmp_path, monkeypatch)
    (place / "a.py").write_text("by the tool\n")
    (place / "made.txt").write_text("by a command\n")
    # The harness's own folder is no work of the run.
    (place / ".agent").mkdir()
    (place / ".agent/notebook.md").write_text("ours\n")
    left = handover.leave(box, account="did", changed=["a.py"], notes="", words="")
    assert set(left.looked) == {"a.py", "made.txt"} and left.shown()["files"] == ["a.py", "made.txt"]
    said = handover.taken_up(left, box)
    assert "by a command or an earlier task: made.txt" in said and "are as it left them" in said, said
    (place / "made.txt").write_text("again\n")
    (place / "b.py").unlink()
    said = handover.taken_up(left, box)
    assert "read them again: b.py, made.txt" in said and "are as it left them" not in said, said
    (place / "made.txt").write_text("by a command\n")
    (place / "b.py").write_text("b\n")
    # What the person wrote to their folder since is the same file.
    held.record("s1", {name: W.manifest_hash_file(str(place / name)) for name in ("a.py", "b.py", "made.txt")},
                workspace=str(place))
    assert "are as it left them" in handover.taken_up(left, box)
    assert handover.read(json.loads(json.dumps(left.kept()))) == left
    for broken in (None, {}, {**left.kept(), "account": 3}, {**left.kept(), "looked": "x"}):
        assert handover.read(broken) is None, broken


class _Loop:
    def __init__(self):
        self.ends, self.given = None, None

    def run(self, **given):
        self.given = given
        reason, left = self.ends
        return SimpleNamespace(stop_reason=reason, final_text="", rounds=1, handover=left)


def _over(manager, engine, task, *ends, chat="a", **more):
    engine.ends = ends
    assert manager.start(task, model_client=lambda *_a, **_k: None, consult=False, conversation_id=chat, **more)["started"]
    manager._thread.join(10)


def _manager(monkeypatch):
    engine = _Loop()
    monkeypatch.setattr(R.agent_loop, "run", engine.run)
    monkeypatch.setattr(R.AgentRunManager, "_teacher_post_run", lambda *_a: None)
    return R.AgentRunManager(), engine


def test_ho6_the_server_keeps_it_until_the_task_is_done(monkeypatch):
    manager, engine = _manager(monkeypatch)
    first, second = handover.Handover("ran A", "words A"), handover.Handover("ran B", "")
    _over(manager, engine, "Write it", "context_full", first)
    kept = manager.left("a")
    assert (kept["task"], kept["why"], kept["account"]) == ("Write it", "context_full", "ran A")
    assert manager.left("b") is None
    # Going on is told what was left, as data; doing nothing then loses nothing.
    _over(manager, engine, "Write it", "error", None, resume=True)
    assert manager.start("Write it", model_client=None, conversation_id="z", resume=True) == {
        "started": False, "reason": "nothing_left"}
    kind, text = engine.given["documents"][0]
    assert kind == "tool" and "ran A" in text and "words A" in text
    assert manager.left("a")["account"] == "ran A"
    # Stopped again: both are told, the last one first.
    _over(manager, engine, "Write it", "context_full", second, resume=True)
    account = manager.left("a")["account"]
    assert account.index("ran B") < account.index("ran A") and manager.left("a")["words"] == "words A"
    # A plan takes nothing away; the end of the task does, and so does another task.
    _over(manager, engine, "Think", "done", None, plan=True)
    assert manager.left("a") is not None
    _over(manager, engine, "Write it", "done", None, resume=True)
    assert manager.left("a") is None
    _over(manager, engine, "Write it", "context_full", first)
    _over(manager, engine, "Something else", "done", None)
    assert manager.left("a") is None and "documents" not in engine.given
    for number in range(R._MOST_LEFT + 3):
        _over(manager, engine, "x", "max_rounds", first, chat=f"c{number}")
    assert len(manager._left) == R._MOST_LEFT and manager.left("c0") is None
    manager._running = True
    assert manager.left("c9") is None, "it is offered while a run is at work"


def test_ho6_a_run_goes_on_where_no_sandbox_is_installed(monkeypatch):
    import sys

    import opti_oignon

    manager, engine = _manager(monkeypatch)
    monkeypatch.setitem(sys.modules, "opti_oignon.sandbox_workspace", None)
    monkeypatch.delattr(opti_oignon, "sandbox_workspace", raising=False)
    _over(manager, engine, "Write it", "context_full", handover.Handover("ran A", ""))
    assert manager.left("a")["account"] == "ran A" and manager.left("b") is None
    _over(manager, engine, "Something else", "done", None)
    assert manager.left("a") is None


def test_ho6_it_outlives_the_server_beside_a_kept_workspace(tmp_path, monkeypatch):
    _place, _box, _held, sessions = _workspace(tmp_path, monkeypatch)
    sealed = {}
    sessions.vaults = SimpleNamespace(
        keep_handover=lambda vault, left: sealed.pop(vault, None) if left is None else sealed.update(
            {vault: json.loads(json.dumps(left))}),
        handover=sealed.get)
    places = W.WorkspaceBindings()
    monkeypatch.setattr(W, "_BINDINGS", places)
    places.bind("a", "s1", "me", sessions)
    manager, engine = _manager(monkeypatch)
    _over(manager, engine, "Write it", "context_full", handover.Handover("ran A", "words A", files={"f": "1"}))
    assert sealed["v-1"]["conversation_id"] == "a"
    again = R.AgentRunManager()
    assert again.left("a") == manager.left("a") and again.left("a")["task"] == "Write it"
    # It is read for its own conversation only, goes with the workspace, and is removed with the task's end.
    again = R.AgentRunManager()
    assert again.hand_over("a", "b", lambda: places.move("a", "b", "me", sessions)) is True
    assert sealed["v-1"]["conversation_id"] == "b" and R.AgentRunManager().left("a") is None
    sealed["v-1"]["conversation_id"] = "z"
    assert R.AgentRunManager().left("b") is None
    _over(again, engine, "Write it", "done", None, chat="b", resume=True)
    assert sealed == {}
    # A conversation that is deleted while its run is at work leaves nothing.
    _over(again, engine, "Write it", "context_full", handover.Handover("ran A"), chat="b")
    assert again.forget("b") == 1
    sealed.clear()      # the vaults' own part of a deletion
    _over(again, engine, "Write it", "context_full", handover.Handover("ran A"), chat="b")
    assert sealed == {} and again.left("b") is None


def test_ho6_a_deleted_conversation_takes_it_along():
    from opti_oignon import conversation, sandbox_manager, sandbox_vaults

    names = [row[0] for row in conversation._FORGETTERS]
    assert names.index("agent handover") < names.index("workspace binding"), names
    # Saved or open, a workspace the conversation only borrowed keeps none of its words.
    kept, sealed = [], []
    store = SimpleNamespace(
        saved=lambda: [{"readable": True, "vault_id": "v-1", "conversation_id": "a", "session_id": "ws-1"}],
        left_by=lambda _v, _c: True,
        keep_handover=lambda vault, left: kept.append((vault, left)), about=lambda _v: {"name": "x"},
        _seal=lambda *given: sealed.append(given))
    assert sandbox_vaults.VaultStore.forget_chat(store, "a") == 1 and kept == [("v-1", None)] and sealed
    opened = SimpleNamespace(session_id="ws-2", vault_id="v-2", bound_conversation_id="a")
    other = SimpleNamespace(session_id="ws-3", vault_id="v-3", bound_conversation_id="b")
    held = SimpleNamespace(_vaults=SimpleNamespace(keep_handover=lambda v, left: kept.append((v, left)),
                                                   left_by=lambda v, _c: v == "v-2",
                                                   forget_chat=lambda _c: 0),
                           _keeping=threading.RLock(), _lock=threading.RLock(), _forgotten_chats=set(),
                           _sessions={"ws-2": opened, "ws-3": other}, destroy_sandbox=lambda _s: True)
    sandbox_manager.SandboxManager.forget_kept(held, "a")
    assert kept == [("v-1", None), ("v-2", None)]


class _Sessions:
    def __init__(self):
        self.audit, self.held = SimpleNamespace(log_approval=lambda *_a, **_k: None), {}

    def get_session(self, sid):
        return SimpleNamespace(active=True, owner_user_id="me") if sid in ("s1", "s2") else None

    def set_binding(self, sid, chat):
        self.held[sid] = chat


def test_ho7_the_workspace_moves_whole_or_not_at_all(monkeypatch):
    manager, engine = _manager(monkeypatch)
    sessions, places = _Sessions(), W.WorkspaceBindings()
    places.bind("a", "s1", "me", sessions)
    places.bind("busy", "s2", "me", sessions)

    def give(to, user="me"):
        return manager.hand_over("a", to, lambda: places.move("a", to, user, sessions))

    assert give("b") is False and places.snapshot() == {"a": "s1", "busy": "s2"}, "nothing was left to go on from"
    _over(manager, engine, "Write it", "context_full", handover.Handover("ran A"))
    for to, user, refused in (("busy", "me", W.WorkspaceAlreadyBound), ("b", "you", W.WorkspaceOwnerMismatch),
                              ("a", "me", W.WorkspaceBindingError)):
        with pytest.raises(refused):
            give(to, user)
        assert places.snapshot() == {"a": "s1", "busy": "s2"} and manager.left("a"), to
    assert give("b") is True
    assert places.snapshot() == {"b": "s1", "busy": "s2"} and sessions.held["s1"] == "b"
    assert manager.left("b")["task"] == "Write it" and manager.left("a") is None
    with pytest.raises(W.WorkspaceNotFound):
        places.move("a", "c", "me", sessions)
    manager._running = True
    assert manager.hand_over("b", "c", lambda: pytest.fail("moved under a run")) is False


class _Server:
    def __init__(self, left, refuse=False):
        self.left, self.refuse, self.asked, self.gone, self.bound = left, refuse, [], [], {}

    def get(self, path):
        return {"handover": self.left} if path.startswith("/api/sandbox/handover?") else self.bound

    def post(self, path, body=None, **_more):
        self.asked.append((path, body))
        if path == "/api/sandbox/handover" and self.refuse:
            raise code.CLIClientError("no")
        return {"id": "new"}

    def delete(self, path):
        self.gone.append(path)
        return {}


def test_ho8_the_terminal_goes_on_in_a_new_conversation(tmp_path, monkeypatch):
    def session(server):
        said = []
        one = code.CodeSession(server, tmp_path)
        monkeypatch.setattr(one, "say", said.append)
        one.conversation, one.session, one.check = "old", "s1", "make test"
        monkeypatch.setattr(one, "checked", lambda: (False, "1 failed"))
        return one, said

    server = _Server({"task": "Write it", "why": "context_full"})
    one, _said = session(server)
    assert one.go_on() == "Write it" and one.conversation == "new" and one.resumes and one.before == "1 failed"
    assert ("/api/sandbox/handover", {"conversation_id": "old", "to": "new"}) in server.asked
    # A move that is refused leaves the session where it was, and no empty conversation behind.
    server = _Server({"task": "Write it"}, refuse=True)
    one, _said = session(server)
    with pytest.raises(code.CLIClientError):
        one.go_on()
    assert one.conversation == "old" and not one.resumes and server.gone == ["/api/conversations/new"]
    one, _said = session(_Server({"task": "Write it"}))
    assert one.go_on("In French.") == "Write it\n\nIn French."
    server = _Server(None)
    one, said = session(server)
    assert one.go_on() == "" and server.asked == [] and "Nothing was left" in said[0]
    rust = read("rust/oo_code/src/session.rs")
    for name in code._GOES_ON:
        assert f'"{name}"' in rust.split("const GOES_ON", 1)[1].split(";\n", 1)[0], name
    assert '"/continue" =>' in rust and "/continue  go on" in rust and "/continue  go on" in code.HELP


_DRIVER = r"""
const mod = await import(process.env.OO_RUN);
console.log('RESULT ' + JSON.stringify([
  ...JSON.parse(process.env.OO_GIVEN).map((one) => mod.handoverText(one)), mod.taskWith('A', ' \n'), mod.taskWith('A', ' B ')]));
console.log('PASS ' + process.argv[2]);
"""


def test_ho9_the_page_shows_it_then_goes_on():
    given = [{"account": "ran A", "words": "Next: B", "notes": ""}, {"account": "ran A", "words": "", "notes": "#1"}]
    out = run_ts({"OO_RUN": "frontend/src/lib/agentRun.ts"}, _DRIVER, "page", env={"OO_GIVEN": json.dumps(given)})
    said = json.loads(next(row for row in out.splitlines() if row.startswith("RESULT "))[7:])
    assert said[0] == "Its last words:\nNext: B\n\nran A" and said[1].endswith("what is open:\n#1"), said
    assert said[2:] == ["A", "A\n\nB"], said
    panel = read("frontend/src/lib/components/panels/AgentPanel.svelte")
    card = panel.split("{#if left && !running && !settling}", 1)[1].split("{/if}", 1)[0]
    assert card.index("{left.task}") < card.index("{handoverText(left)}") < card.index("bind:value={added}") < card.index(
        "on:click={goOn}")
    going = panel.split("async function goOn(", 1)[1].split("\n\t}\n", 1)[0]
    assert going.index("createConversationAfter(from)") < going.index("following = { task: taskWith(taken.task, added)") < going.index(
        "resuming = true") < going.index("await start()")
    start = panel.split("async function start(", 1)[1].split("\n\t}\n", 1)[0]
    assert "const resumed = resuming;" in start and "...(resumed ? { resume: true } : {})" in start
    assert "given && !resumed ? { documents:" in start, "it is told an empty plan"


def test_ho6_a_run_that_stops_twice_keeps_each_file_as_it_is_now():
    box = _Box()
    box.files = {"a.py": "2", "b.py": "1"}
    before = handover.Handover("A" * 9000 + "\nend", files={"a.py": "old"})
    both = handover.joined(before, handover.Handover("B", files={"b.py": "x"}), box)
    assert both.files == {"a.py": handover.state(box, "a.py"), "b.py": handover.state(box, "b.py")}
    assert len(both.account) < 6200 and "the rest is not shown" in both.account


def test_ho1_a_thread_a_new_conversation_would_not_empty_goes_on(monkeypatch):
    """What every conversation starts with fills a small window by itself: another one would have no more room."""
    at = {"share": 0.9}
    monkeypatch.setattr(compaction.Keeper, "used", lambda self, _messages: at["share"] * self.room)
    for size, said in ((14000, ["", "", ""]), (3000, ["", "told", ""])):
        keeper = compaction.Keeper(8192)
        keeper.opened(1, [{"role": "system", "content": "r" * size}])
        assert [keeper.full([], True) for _n in range(3)] == said, size
    # Counted as the engine counts, not as characters are guessed.
    keeper = compaction.Keeper(8192)
    keeper.opened(1, [{"role": "system", "content": "r" * 14000}])
    keeper._measured = (1000, 14000)
    assert [keeper.full([], True) for _n in range(2)] == ["", "told"]


_UNFINISHED = (
    "The loop is not written yet, and the tests still fail.", "**Next step:** the loop", "## Next\nThe loop",
    "Prochaine action : la boucle", "", "The task is finished, except the loop.",
    "The task is finished.\nNext: write the tests.")


def test_ho2_what_was_not_said_finished_is_not_lost(monkeypatch):
    _full(monkeypatch)
    for said in _UNFINISHED:
        result, kinds, _why = _run(_Model(_write(1), _write(2), (said,)), _Box())
        assert result.stop_reason == loop.STOP_CONTEXT_FULL and result.handover.files, (said, kinds)
    assert "'The task is finished.'" in handover.WRAP


def test_ho5_what_is_next_and_what_moved_are_told_first():
    box = _Box()
    box.files["a.py"] = "2"
    left = handover.Handover("did " * 9000, "w" * 1400 + "\nNext: write the loop.", files={"a.py": "other"})
    cut = compaction.Keeper(8192).fitted([("file", "x" * 3000)] * 3 + handover.documents(left, box))[3][1]
    assert "write the loop" in cut and "a.py" in cut, cut


def _kept_workspaces(*sessions, sealed=()):
    from opti_oignon import sandbox_manager, sandbox_vaults

    sealed, gone = dict(sealed), []
    vaults = SimpleNamespace(keep_handover=lambda v, left: sealed.pop(v, None) if left is None else None,
                             handover=sealed.get, forget_chat=lambda _c: 0)
    vaults.left_by = lambda v, chat: sandbox_vaults.VaultStore.left_by(vaults, v, chat)
    held = SimpleNamespace(_vaults=vaults, _keeping=threading.RLock(), _lock=threading.RLock(), _forgotten_chats=set(),
                           _sessions={one.session_id: one for one in sessions},
                           destroy_sandbox=lambda sid: gone.append(sid) or True)
    return (lambda chat: sandbox_manager.SandboxManager.forget_kept(held, chat)), sealed, gone


def test_ho6_deleting_the_first_conversation_leaves_the_workspace_it_gave():
    from opti_oignon import sandbox_vaults

    for bound, goes in (("b", []), ("a", ["a"]), (None, ["a"])):
        forget, sealed, gone = _kept_workspaces(
            SimpleNamespace(session_id="a", vault_id="v-a", bound_conversation_id=bound),
            sealed={"v-a": {"conversation_id": bound}})
        forget("a")
        assert gone == goes and (bound != "b" or "v-a" in sealed), (bound, gone, sealed)
        deleted = []
        card = {"readable": True, "vault_id": "v-a", "by_chat": True, "session_id": "a", "conversation_id": bound}
        store = SimpleNamespace(saved=lambda card=card: [card], delete=deleted.append, left_by=lambda _v, _c: False)
        sandbox_vaults.VaultStore.forget_chat(store, "a")
        assert deleted == (["v-a"] if goes else []), bound
    forget, _sealed, gone = _kept_workspaces(SimpleNamespace(session_id="a", vault_id="v", bound_conversation_id="b"))
    forget(None)
    assert gone == ["a"], "every conversation is deleted, and a workspace one made stays"


def test_ho6_the_words_of_a_deleted_conversation_go_wherever_they_lie():
    """Detached since, or put away by a server that stopped before it wrote whose they were."""
    from opti_oignon import sandbox_vaults

    forget, sealed, _gone = _kept_workspaces(
        SimpleNamespace(session_id="ws-1", vault_id="v-1", bound_conversation_id=None),
        SimpleNamespace(session_id="ws-2", vault_id="v-2", bound_conversation_id=None),
        sealed={"v-1": {"conversation_id": "a"}, "v-2": {"conversation_id": "b"}})
    forget("a")
    assert sealed == {"v-2": {"conversation_id": "b"}}
    kept = []
    store = SimpleNamespace(
        saved=lambda: [{"readable": True, "vault_id": v, "conversation_id": None, "session_id": v} for v in ("v-1", "v-2")],
        left_by=lambda v, chat: sandbox_vaults.VaultStore.left_by(store, v, chat),
        handover=lambda v: {"conversation_id": "a" if v == "v-1" else "b"}, about=lambda _v: {}, _seal=lambda *_g: None,
        keep_handover=lambda vault, left: kept.append((vault, left)))
    assert sandbox_vaults.VaultStore.forget_chat(store, "a") == 1 and kept == [("v-1", None)]

    def unreadable(_v):
        raise RuntimeError("no key")

    assert sandbox_vaults.VaultStore.left_by(SimpleNamespace(handover=unreadable), "v", "a") is True


def test_ho6_a_conversation_that_comes_back_keeps_again(monkeypatch):
    manager, engine = _manager(monkeypatch)
    monkeypatch.setattr(R, "_MANAGER", manager)
    R.forget_conversation("a")
    _over(manager, engine, "Write it", "context_full", handover.Handover("ran A"))
    assert manager.left("a") is None
    R.unforget_conversation("a")
    _over(manager, engine, "Write it", "context_full", handover.Handover("ran A"))
    assert manager.left("a")["account"] == "ran A"


def test_ho7_only_the_owner_of_the_workspace_reads_it(monkeypatch):
    from fastapi import HTTPException

    from opti_oignon.api import routes_sandbox as S

    manager, engine = _manager(monkeypatch)
    _over(manager, engine, "Write it", "context_full", handover.Handover("ran A"))
    monkeypatch.setattr(R, "get_run_manager", lambda: manager)
    monkeypatch.setattr(S, "_require_sandbox", lambda: None)
    bound = {"a": "s1"}
    monkeypatch.setattr(S, "_require_bindings", lambda: SimpleNamespace(
        get_sandbox_for=lambda chat, manager=None: bound.get(chat)))
    monkeypatch.setattr(S, "sandbox_manager", SimpleNamespace(
        get_session=lambda sid: SimpleNamespace(owner_user_id="me", active=True)))
    monkeypatch.setattr(S, "_current_uid", lambda user: user["sub"])
    assert S.left_to_go_on("a", {"sub": "me"})["handover"]["account"] == "ran A"
    with pytest.raises(HTTPException) as refused:
        S.left_to_go_on("a", {"sub": "you"})
    assert refused.value.status_code == 403
    # Without its workspace there is nothing to go on in, and nobody to say whose it is.
    bound.clear()
    assert S.left_to_go_on("a", {"sub": "me"}) == {"handover": None}
    assert "/handover" not in read("opti_oignon/api/routes_agent.py").split("router = APIRouter(", 1)[1]


def test_ho7_the_first_conversation_writes_there_no_more():
    from opti_oignon import quick_sandbox as Q

    boxes = {sid: SimpleNamespace(session_id=sid, active=True, bound_conversation_id=chat, vault_id=None)
             for sid, chat in (("ws-1", "b"), ("made", "b"), ("ws-2", None))}
    mgr = SimpleNamespace(get_session=boxes.get)
    places = Q.QuickSandboxManager.__new__(Q.QuickSandboxManager)
    places._lock, places._mgr, away = threading.RLock(), mgr, []
    places._config = SimpleNamespace(max_concurrent_quick_sessions=5, auto_destroy_minutes=5)

    def one(bound):
        return SimpleNamespace(bound_sandbox_id=bound, expired=False, hand_out=lambda: None, last_activity=0,
                               put_away=lambda: away.append(bound), spare=lambda: True)

    places._sessions = {"a": one("ws-1"), "made": one(None)}
    assert places.get_or_create_session("a").bound_sandbox_id is None and away == ["ws-1"], "it still writes there"
    with pytest.raises(Q.QuickSandboxFull, match="another chat"):
        places.get_or_create_session("made")
    assert away == ["ws-1"], "the workspace it gave was put away under the other chat"


def test_ho8_an_answer_that_was_lost_is_no_refusal(tmp_path, monkeypatch):
    server = _Server({"task": "Write it"}, refuse=True)
    server.bound = {"session_id": "s1", "bound": True}
    one = code.CodeSession(server, tmp_path)
    one.conversation, one.session = "old", "s1"
    assert one.go_on() == "Write it" and one.conversation == "new" and one.resumes and server.gone == []
    rust = read("rust/oo_code/src/session.rs").split("fn go_on(", 1)[1].split("\n    }\n", 1)[0]
    assert rust.index("/api/sandbox/bind/") < rust.index("self.api.delete("), "the built program deletes it unasked"
    store = read("frontend/src/lib/stores/conversations.ts")
    going = store.split("async function createConversationAfter(", 1)[1].split("\n}\n", 1)[0]
    assert going.index("createConversationIn(") < going.index("handOver(from, id)") < going.index("getConversationBinding(id)") < going.index("throw failure")
