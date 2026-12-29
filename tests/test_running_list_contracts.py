"""What works for the reader now is one list, and each job has a stop that ends it and no other.

  * RL1 -- EACH KIND OF WORK IS SAID BY WHAT DOES IT: its own name, how far it went as it is counted, the page it is
    seen on; what is not loaded is not loaded for the asking, and one that cannot answer hides no other.
  * RL2 -- A STOP REACHES ITS OWN JOB, and says when nothing was there to stop.
  * RL3 -- THE HOLDERS THEMSELVES: a conversation's turns, the long document's job, the agent's run, from their start
    to their end.
  * RL4 -- A PASS OVER A PROJECT'S FILES is counted, ends after the file it is at, and says of the others that they
    were not read; nothing of it stays listed, even when it fails.
  * RL5 -- THE ROUTES: signed in only, a kind outside the list is refused, a job that ended is 404.
  * RL6 -- IN WORDS: what is counted, never a time; a stop asked is said; the reply on screen keeps its Stop there.
  * RL8 -- A STOP NEVER REACHES THE NEXT RUN: an agent's run and the coding agent's have a name each time, and two passes
    over one project are listed once and end together.
  * RL9 -- FILES LEFT BY A CRASH are no work: what is listed is what a worker of this process does.
  * RL10 -- WHAT CANNOT BE READ HAS NOT ENDED: its kind is said, and what was known of it stays.
  * RL11 -- WHAT WAITS FOR AN APPROVAL SAYS SO, a reply's or an agent's, until its stop is asked; a queue that cannot be
    read hides nothing.
  * RL7 -- ONE READER, that asks nothing while the page is hidden (but for TE3's end), and the list stands under the recent chats.

Local-only. Needs Node >= 22.6. No engine, no network.
"""
from __future__ import annotations

import re
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_auto_title_contracts as _tt  # noqa: E402
from _frontend import read, run_ts  # noqa: E402

from opti_oignon import running  # noqa: E402

BUDGET_S = {
    "test_rl1_each_kind_is_said_by_what_does_it": 3.0,
    "test_rl2_a_stop_reaches_its_own_job": 3.0,
    "test_rl3_the_holders_themselves": 20.0,
    "test_rl4_a_pass_over_a_projects_files": 6.0,
    "test_rl5_the_routes": 10.0,
    "test_rl6_in_words": 6.0,
    "test_rl7_one_reader": 3.0,
    "test_rl8_a_stop_never_reaches_the_next_run": 6.0,
    "test_rl9_files_left_by_a_crash": 6.0,
    "test_rl11_what_waits_for_an_approval_says_so": 3.0,
    "test_rl11_the_queue_itself": 6.0,
    "test_rl10_what_cannot_be_read_has_not_ended": 6.0,
}
_LIB = "frontend/src/lib"
_NAMES = ("conversation", "projects", "project_context", "writing.desk", "rag.batch_ingest", "api.routes_chat",
          "api.routes_agent", "api.routes_coding")


@pytest.fixture
def world(monkeypatch):
    """Each holder a stand-in in its module's place; ``asked`` the stops that reached one."""
    asked = []

    def put(name, **held):
        module = types.ModuleType(f"opti_oignon.{name}")
        for key, value in held.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, f"opti_oignon.{name}", module)

    def stops(kind, *known):
        return lambda *ids: asked.append((kind, *ids)) or (not known or ids[0] in known)

    put("conversation", conversation_manager=SimpleNamespace(
        title_of=lambda one: {"c1": ("Bats", "auto")}.get(one)))
    put("projects", project_store=SimpleNamespace(
        list_documents=lambda project: [{"id": "d0", "title": "Other"}, {"id": "d1", "title": "The report"}],
        get_project=lambda project: SimpleNamespace(name="Growth trial")))
    put("api.routes_chat", live_chat_turns=SimpleNamespace(
        running=lambda: [("c1", False), ("c2", True)], stop=stops("reply", "c1")))
    put("api.routes_agent", _MANAGER=SimpleNamespace(
        at_work=lambda: {"run": "r7", "conversation": "c1", "rounds": 3, "stopping": False},
        cancel=lambda run: {"cancelled": stops("agent", "r7")(run)}))
    put("api.routes_coding", _run_state=SimpleNamespace(is_running=True, should_stop=False, run="r8", stop=stops("coding", "r8")))
    put("writing.desk", desk=SimpleNamespace(
        running=lambda: {"project": "p1", "document": "d1", "kind": "write", "done": 3, "total": 9, "stopping": False},
        stop=stops("document", "d1")))
    job = SimpleNamespace(job_id="j1", source_path="/home/x/papers/", collection="default", completed_files=2,
                          failed_files=1, skipped_files=1, total_files=12, status="running")
    put("rag.batch_ingest", _engine_instance=SimpleNamespace(
        working=lambda: [job], cancel_job=stops("files", "j1")))
    put("project_context", project_indexer=SimpleNamespace(
        passing=lambda: [{"project": "p1", "done": 5, "total": 8, "stopping": False}], stop_pass=stops("index", "p1")))
    return SimpleNamespace(put=put, asked=asked)


def _said(kind, id_, title, done=0, total=0, href="", stopping=False):
    return {"kind": kind, "id": id_, "title": title, "done": done, "total": total, "href": href, "stopping": stopping}


ALL = [_said("reply", "c1", "Bats", href="/chat/c1"), _said("reply", "c2", "", href="/chat/c2", stopping=True),
       _said("agent", "r7", "Bats", 3, href="/chat/c1"), _said("coding", "r8", ""),
       _said("document", "d1", "The report", 4, 9, "/projects/p1/write/d1"),
       _said("files", "j1", "papers", 4, 12, "/workshop/knowledge"),
       _said("index", "p1", "Growth trial", 5, 8, "/projects/p1")]


def test_rl1_each_kind_is_said_by_what_does_it(world, monkeypatch):
    assert running.jobs() == ALL
    world.put("writing.desk", desk=SimpleNamespace(running=lambda: {
        "project": "p1", "document": "d1", "kind": "plan", "done": 0, "total": 1, "stopping": True}))
    assert _said("plan", "d1", "The report", href="/projects/p1/write/d1", stopping=True) in running.jobs()

    def broken(*_a, **_k):
        raise RuntimeError("no list now")

    world.put("api.routes_chat", live_chat_turns=SimpleNamespace(running=broken))
    assert [one["kind"] for one in running.jobs()] == ["agent", "coding", "plan", "files", "index"]
    for name in _NAMES:
        monkeypatch.delitem(sys.modules, f"opti_oignon.{name}")
    before = set(sys.modules)
    assert running.jobs() == [] and set(sys.modules) == before, "nothing is loaded to say that nothing works"
    assert not any(running.stop(kind, "c1") for kind in ("reply", "document", "plan", "files", "index", "agent", "coding"))
    assert set(sys.modules) == before


def test_rl2_a_stop_reaches_its_own_job(world):
    for kind, id_, reached in (("reply", "c1", ("reply", "c1")), ("document", "d1", ("document", "d1")),
                               ("plan", "d1", ("document", "d1")), ("files", "j1", ("files", "j1")),
                               ("index", "p1", ("index", "p1")), ("agent", "r7", ("agent", "r7")), ("coding", "r8", ("coding", "r8"))):
        world.asked.clear()
        assert running.stop(kind, id_) is True and world.asked == [reached], (kind, world.asked)
    for kind in ("reply", "document", "files", "index", "agent", "coding"):
        assert running.stop(kind, "none") is False, kind
    world.asked.clear()
    assert running.stop("reply", "") is False and running.stop("model", "c1") is False and world.asked == []


def test_rl3_the_holders_themselves(monkeypatch, tmp_path):
    from opti_oignon.api import routes_agent, routes_chat
    from opti_oignon.writing import desk

    # The titles, from the store itself.
    mod, _loaded, restore = _tt._load(tmp_path, opaque=True)
    try:
        held = mod.ConversationManager(tmp_path / "c.db")
        named = held.create_conversation(title="Bats").id
        monkeypatch.setitem(sys.modules, "opti_oignon.conversation", SimpleNamespace(conversation_manager=held))
        assert running._chat(named) == ("Bats", f"/chat/{named}") and running._chat("gone") == ("", "/chat/gone")
    finally:
        restore()
        monkeypatch.undo()

    turns = routes_chat.live_chat_turns
    monkeypatch.setattr(routes_chat, "_live_turns", {})
    monkeypatch.setattr(routes_chat, "_anonymous_turns", set())
    monkeypatch.setattr(routes_chat, "_begin_cached_turn", lambda turn: None)
    one, two, _none = (routes_chat._open_turn(name) for name in ("c1", "c1", ""))
    assert turns.running() == [("c1", False)], "a turn of no conversation is no chat's"
    one.stop.set()
    assert turns.running() == [("c1", False)], "one of its turns goes on"
    two.stop.set()
    assert turns.running() == [("c1", True)]
    routes_chat._close_turn(one)
    routes_chat._close_turn(two)
    assert turns.running() == []

    worker, go = desk.Desk(halted=lambda: (False,)), threading.Event()
    store = SimpleNamespace(list_documents=lambda project: [{"id": "d1"}])
    assert worker.running() is None
    worker._start(store, "p1", "d1", "write", 4, lambda stopped, tell: (tell(done=2), go.wait(5)))
    for _ in range(200):
        if (worker.running() or {}).get("done") == 2:
            break
        threading.Event().wait(0.01)
    held = {"project": "p1", "document": "d1", "kind": "write", "done": 2, "total": 4}
    assert worker.running() == {**held, "stopping": False}
    assert worker.stop("d1") and worker.running() == {**held, "stopping": True}
    go.set()
    worker.wait(5)
    assert worker.running() is None and worker.job("d1")["state"] == "stopped"

    manager, seen = routes_agent.AgentRunManager(), []
    assert manager.at_work() is None

    def building(*_a, **_k):
        manager.cancel()
        seen.append(manager.at_work())
        raise RuntimeError("no tool set here")

    monkeypatch.setattr(routes_agent, "_AGENT_OK", True)
    monkeypatch.setattr(routes_agent.agent_tools, "build_tool_set", building)
    assert manager.start("a task", model_client=None, conversation_id="c9")["started"] is False
    assert seen[0].pop("run")
    assert seen == [{"conversation": "c9", "rounds": 0, "stopping": True}] and manager.at_work() is None


def test_rl4_a_pass_over_a_projects_files():
    from opti_oignon import project_context as pc

    def indexer(read):
        made = pc.ProjectIndexer.__new__(pc.ProjectIndexer)
        made._passes, made._passes_lock = {}, threading.Lock()
        made._store = SimpleNamespace(list_files=lambda project: [
            SimpleNamespace(id=str(n), filename=f"{n}.md") for n in range(3)])
        made.index_file = lambda project, file_id, mycelium: read(made, file_id)
        made.index_mycelium = lambda project: passes.append(project) or []
        return made

    seen, passes = [], []

    def whole(made, file_id):
        seen.append(made.passing())
        return pc.IndexResult(file_id=file_id, success=True)

    made = indexer(whole)
    assert [one.success for one in made.reindex_project("p1")] == [True] * 3 and passes == ["p1"]
    assert seen == [[{"project": "p1", "done": n, "total": 3, "stopping": False}] for n in range(3)]
    assert made.passing() == [] and made.stop_pass("p1") is False

    def stopping(made, file_id):
        assert made.stop_pass("p2") is False and made.stop_pass("p1") is True
        assert made.passing()[0]["stopping"] is True
        return pc.IndexResult(file_id=file_id, success=True)

    left = []
    made = indexer(stopping)
    done = made.reindex_project("p1", left_out=left)
    assert [(one.file_id, one.success) for one in done] == [("0", True), ("1", False), ("2", False)]
    assert all(one.error == "Stopped before this file" and one.filename for one in done[1:])
    assert passes == ["p1"] and left == ["the indexing was stopped before it"], "a stop does not begin another long pass"
    assert made.passing() == []

    def failing(_made, _file_id):
        raise RuntimeError("the store is locked")

    made = indexer(failing)
    with pytest.raises(RuntimeError):
        made.reindex_project("p1")
    assert made.passing() == []


def test_rl5_the_routes(world):
    from fastapi import FastAPI, HTTPException
    from fastapi.testclient import TestClient

    from opti_oignon.api import routes_running as rr

    app = FastAPI()
    app.include_router(rr.router)

    def nobody():
        raise HTTPException(status_code=401)

    app.dependency_overrides[rr._get_current_user] = nobody
    client = TestClient(app)
    assert client.get("/api/running").status_code == 401
    assert client.post("/api/running/stop", json={"kind": "reply", "id": "c1"}).status_code == 401 and world.asked == []
    app.dependency_overrides[rr._get_current_user] = lambda: {"id": "u"}
    assert client.get("/api/running").json() == {"jobs": ALL, "unread": []}
    got = client.post("/api/running/stop", json={"kind": "reply", "id": "c1"})
    assert (got.status_code, got.json(), world.asked) == (200, {"stopping": True}, [("reply", "c1")])
    assert client.post("/api/running/stop", json={"kind": "reply", "id": "c7"}).status_code == 404
    for odd in ({"kind": "model", "id": "c1"}, {"kind": "reply", "id": ""}, {"kind": "reply"}, {"kind": "files", "id": "x" * 201}):
        assert client.post("/api/running/stop", json=odd).status_code == 422, odd
    mounted = read("opti_oignon/api/app.py")
    assert mounted.count("app.include_router(running_router)") == 1


def test_rl8_a_stop_never_reaches_the_next_run(monkeypatch):
    from opti_oignon import project_context as pc
    from opti_oignon.api import routes_agent, routes_coding

    manager, names, stops = routes_agent.AgentRunManager(), [], []

    def building(*_a, **_k):
        names.append(manager.at_work()["run"])
        stops.append((manager.cancel(names[0])["cancelled"], manager.at_work()["stopping"], manager.cancel()["cancelled"]))
        raise RuntimeError("no tool set here")

    monkeypatch.setattr(routes_agent, "_AGENT_OK", True)
    monkeypatch.setattr(routes_agent.agent_tools, "build_tool_set", building)
    for _ in range(2):
        manager.start("a task", model_client=None)
    assert len(set(names)) == 2, names
    assert stops == [(True, True, True), (False, False, True)], "the first name ends nothing of the second run; Stop all names none"

    state, named = routes_coding._RunState(), []
    for _ in range(2):
        go = threading.Event()
        assert state.start(SimpleNamespace(execute_all_steps=lambda should_stop, go=go: go.wait(5) and []), "t")
        named.append(state.run)
        assert state.stop(named[0]) is (len(named) == 1) and state.should_stop is (len(named) == 1)
        thread = state.thread
        go.set()
        thread.join(5)
    assert len(set(named)) == 2 and state.stop(named[1]) is False and state.stop() is False

    made = pc.ProjectIndexer.__new__(pc.ProjectIndexer)
    made._passes, made._passes_lock = {}, threading.Lock()
    made._store = SimpleNamespace(list_files=lambda project: [SimpleNamespace(id=str(n), filename=f"{n}.md") for n in range(4)])
    made.index_mycelium = lambda project: []
    inner = []

    def read(project, file_id, mycelium):
        # A second pass over the same project begins at the first one's second file, and is stopped at its own second.
        if threading.current_thread() is threading.main_thread() and file_id == "1":
            other = threading.Thread(target=lambda: inner.extend(made.reindex_project("p1")))
            other.start()
            other.join(5)
            assert made.passing() == [{"project": "p1", "done": 1, "total": 4, "stopping": True}]
        elif threading.current_thread() is not threading.main_thread() and file_id == "1":
            assert made.passing() == [{"project": "p1", "done": 2, "total": 8, "stopping": False}], "one line for both"
            assert made.stop_pass("p1") is True
        return pc.IndexResult(file_id=file_id, success=True)

    made.index_file = read
    assert [one.success for one in made.reindex_project("p1")] == [True, True, False, False]
    assert [one.success for one in inner] == [True, True, False, False] and made.passing() == []


def test_rl9_files_left_by_a_crash(tmp_path, monkeypatch):
    from opti_oignon.rag import batch_ingest

    first = batch_ingest.BatchIngestEngine(data_dir=tmp_path)
    for name, state in (("j1", "running"), ("j2", "pending"), ("j3", "running")):
        first.db.create_job(name, "c", "folder", "/x/papers")
        first.db.update_job_status(name, state)
    engine = batch_ingest.BatchIngestEngine(data_dir=tmp_path)
    monkeypatch.setattr(batch_ingest, "_engine_instance", engine)
    assert [one for one in running.jobs() if one["kind"] == "files"] == []
    engine._workers["j3"] = threading.current_thread()
    assert [(one["id"], one["title"], one["stopping"]) for one in running.jobs() if one["kind"] == "files"] == [("j3", "papers", False)]
    assert running.stop("files", "j3") is True
    assert [(one["id"], one["stopping"]) for one in running.jobs() if one["kind"] == "files"] == [("j3", True)], "until its worker ends"
    engine.db.update_job_status("j3", "completed")
    assert [one for one in running.jobs() if one["kind"] == "files"] == []


def test_rl10_what_cannot_be_read_has_not_ended(world):
    def broken(*_a, **_k):
        raise RuntimeError("the store is locked")

    world.put("projects", project_store=SimpleNamespace(
        list_documents=broken, get_project=lambda project: SimpleNamespace(name="Growth trial") if project == "p1" else broken()))
    world.put("project_context", project_indexer=SimpleNamespace(
        passing=lambda: [{"project": name, "done": 5, "total": 8, "stopping": False} for name in ("p1", "p2")]))
    unread = []
    assert [one["kind"] for one in running.jobs(unread)] == ["reply", "reply", "agent", "coding", "files"]
    assert unread == ["document", "plan", "index"]
    run_ts({"OO_WORDS": f"{_LIB}/running/words.ts"}, _DRIVER, "words")
    store = re.sub(r"/\*.*?\*/|//[^\n]*", "", read(f"{_LIB}/stores/running.ts"), flags=re.S)
    assert "const now = stillKnown(get(running), await getRunning());" in store


_DRIVER = r"""
const W = await import(process.env.OO_WORDS);
const same = (a, b, what) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${what}: ${JSON.stringify(a)} is not ${JSON.stringify(b)}`); };
const job = (kind, done = 0, total = 0, more = {}) => ({ kind, id: 'x', title: '', done, total, href: '', stopping: false, ...more });
same([job('reply'), job('document', 4, 9), job('plan'), job('files', 3, 12), job('files'), job('index', 2, 8), job('index', 8, 8), job('agent', 3), job('agent'), job('coding')].map(W.lineOf),
  ['Reply being written', 'Section 4 of 9', 'Plan being made', '3 of 12 files read', 'Waits to be read', '2 of 8 files indexed', 'Index being finished', 'Agent at work, round 3', 'Agent at work', 'Steps being carried out'], 'lines');
same(W.lineOf(job('document', 4, 9, { stopping: true })), 'Stopping', 'a stop asked');
same([W.lineOf(job('reply', 0, 0, { waiting: true })), W.lineOf(job('agent', 3, 0, { waiting: true, stopping: true }))], ['Waits for your approval', 'Stopping'], 'an answer is awaited');
same([W.nameOf(job('reply', 0, 0, { title: 'Bats' })), W.nameOf(job('reply')), W.nameOf(job('files'))], ['Bats', 'A reply', 'Files'], 'names');
const list = [job('reply', 0, 0, { href: '/chat/a' }), job('agent', 0, 0, { href: '/chat/a' }), job('reply', 0, 0, { href: '/chat/b' })];
same(W.elsewhere(list, '/chat/a').map((one) => [one.kind, one.href]), [['agent', '/chat/a'], ['reply', '/chat/b']], 'the reply on screen');
same(W.jobsOf({ jobs: [job('reply'), job('toString'), null, job('files', 1.5), { kind: 'reply' }] }).length, 1, 'the closed shape');
same([W.jobsOf(null), W.jobsOf([]), W.jobsOf({ jobs: 'x' })], [[], [], []], 'nothing');
const known = [job('document'), job('plan'), job('files'), job('files', 1, 2, { id: 'y' })];
same(W.stillKnown(known, { jobs: [job('files')], unread: ['document', 'plan', 'x'] }).map((one) => one.kind + one.id), ['filesx', 'documentx', 'planx'], 'unread is not ended');
same(W.stillKnown(known, { jobs: [], unread: [] }), [], 'read and gone');
same([W.unreadOf({ unread: ['files', 3, 'toString'] }), W.unreadOf(null), W.unreadOf({})], [['files'], [], []], 'the closed shape of what is unread');
console.log('PASS words');
"""


def test_rl11_what_waits_for_an_approval_says_so(world):
    def broken():
        raise RuntimeError("no queue now")

    held = {**ALL[0], "waiting": True}, {**ALL[2], "waiting": True}
    for pending, first, agent in (([{"conversation_id": "c1"}, {"conversation_id": "c2"}], *held),
                                  ([{"conversation_id": "c9"}, {"conversation_id": ""}], ALL[0], ALL[2])):
        world.put("tool_call_approval", tool_call_approval=SimpleNamespace(pending=lambda pending=pending: pending))
        assert running.jobs() == [first, ALL[1], agent, *ALL[3:]], "one whose stop was asked is stopping"
    world.put("tool_call_approval", tool_call_approval=SimpleNamespace(pending=broken))
    unread = []
    assert running.jobs(unread) == ALL and unread == [], "the work is said without it"


def test_rl11_the_queue_itself():
    from opti_oignon import tool_call_approval

    queue = tool_call_approval.tool_call_approval
    asked, _event = queue.submit(conversation_id="rl11", tool_name="web_search", arguments={})
    try:
        assert "rl11" in running._asking()
    finally:
        queue.withdraw(asked, "turn_stopped")
    assert "rl11" not in running._asking()


def test_rl6_in_words():
    run_ts({"OO_WORDS": f"{_LIB}/running/words.ts"}, _DRIVER, "words")


def test_rl7_one_reader():
    store = re.sub(r"/\*.*?\*/|//[^\n]*", "", read(f"{_LIB}/stores/running.ts"), flags=re.S)
    assert "export const refreshRunning = oneAtATime(" in store and "setInterval" not in store
    assert "if (watching && !document.hidden) {" in store and "(document.hidden && !awaited() ? quiet() : void refreshRunning())" in store
    assert "drop: () => running.set([])" in store
    readers = [path for path in Path(read.__globals__["REPO"], _LIB).rglob("*") if path.suffix in (".ts", ".svelte")
               and "'/api/running'" in re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)]
    assert [path.parent.name for path in readers] == ["api"], readers
    bar = read(f"{_LIB}/components/layout/Sidebar.svelte")
    assert bar.index('id="oo-side-recent-title"') < bar.index("<RunningJobs {phone} left={afterNavigate} />") \
        < bar.index('<div class="oo-side-foot">')
    shown = read(f"{_LIB}/components/layout/RunningJobs.svelte")
    assert "{#if jobs.length > 0}" in shown and "label={`Stop ${nameOf(job)}`}" in shown
    assert "elsewhere($running, $page.url?.pathname ?? '')" in shown
