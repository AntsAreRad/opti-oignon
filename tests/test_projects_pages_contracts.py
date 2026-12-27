"""Contracts of the Projects pages, and of the question a reply waits on.

  * PP1 -- the list: the starred first, the archived only when asked for, each project a link; the page says it is
    empty once, and only once the list was read;
  * PP2 -- a project opens on its chats, by their titles, each a link; one deleted since says so and is no link;
  * PP3 -- a project that is not there is told apart from one that could not be read, and an answer that comes after
    another project was asked for is let go;
  * PP4 -- the settings say what they do: the model a project names answers in its chats when the turn names neither a
    model nor a preset and that model is installed, and no project can fail a turn; a file added is made searchable
    unless the settings say no;
  * PP5 -- a chat started from a project is linked before its first message is sent, even when the project's
    name is not read yet, and is not kept when it cannot be;
  * PP6 -- an action that fails never empties the list;
  * PP8 -- the settings' answer, come once the form is gone or shows another project, writes in no draft;
  * PP7 -- a chat is in the project it was put in last, and leaves the one it was in;
  * TA1 -- the question a reply waits on stands in the thread, whole, with Allow and Deny, until the server says it
    was answered or the reply ends; a refused tool is never said to have been used.
"""
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_navigation_contracts as _nav  # noqa: E402
import test_shell_contracts as _sh  # noqa: E402
from _frontend import read, run_ts, ssr  # noqa: E402

BUDGET_S = {
    "test_pp1_the_list": 2.0,
    "test_pp2_the_chats_by_their_titles": 2.0,
    "test_pp3_missing_and_unread_are_two_things": 2.0,
    "test_pp4_the_settings_do_what_they_say": 2.0,
    "test_pp5_a_projects_chat_is_linked_before_it_speaks": 2.0,
    "test_pp8_a_saved_form_writes_in_no_other": 2.0,
    "test_pp7_a_chat_is_in_one_project": 2.0,
    "test_pp6_a_failed_action_empties_nothing": 2.0,
    "test_ta1_the_question_stands_in_the_thread": 2.0,
}

_SRC = "frontend/src"
_LIB = f"{_SRC}/lib"
_PANELS = f"{_LIB}/components/panels"
_HOME = f"{_SRC}/routes/(app)/(use)/+page.svelte"

_DRIVER = r"""
const W = await import(process.env.OO_WORDS);
const A = await import(process.env.OO_ASK);
const P = await import(process.env.OO_PROGRESS);
const clause = process.argv[2];
let out;
if (clause === 'words') {
  const at = (id, name, u, c, settings) => ({ id, name, updated_at: u, created_at: c, settings });
  const all = [at('a', 'Zed', '3', '1', {}), at('b', 'Ada', '1', '3', undefined), at('s', 'Mid', '0', '0', { starred: true }),
    at('x', 'Old', '9', '9', { archived: true })];
  const ids = (sort, archived) => W.listed(all, sort, archived).map((p) => p.id).join('');
  out = { updated: ids('updated', false), name: ids('name', false), created: ids('created', false), all: ids('updated', true),
    counts: [W.counted(0, 'file'), W.counted(1, 'file'), W.counted(2, 'file')],
    model: [[{ settings: { default_model: 'small' } }, null], [{ settings: { default_model: 'small' } }, 'writer'],
      [{ settings: { default_model: 'removed' } }, null], [null, null]].map(([p, preset]) => W.automaticModel(p, preset, [{ name: 'small' }], 'big')),
    index: [W.indexesFiles(undefined), W.indexesFiles({}), W.indexesFiles({ auto_index: false })] };
} else {
  const ask = { type: 'tool_call_pending', content: '', metadata: { approval_id: 'q1', tool_name: 'web_search', arguments: { query: 'x' } } };
  const frame = (type, metadata = {}) => ({ type, content: '', metadata });
  const asked = A.askAfter(null, ask);
  const id = (value) => value && value.approval_id;
  const line = (approved, success) => {
    let state = P.start(0);
    for (const f of [ask, frame('tool_call_resolved', { approval_id: 'q1', tool_name: 'web_search', approved }),
      frame('tool_call', { tool_name: 'web_search', success, execution_time: 0.2 })]) state = P.observe(state, f, 1, () => null);
    return state.line.key;
  };
  const after = (tool) => {
    let state = P.start(0);
    for (const f of [ask, frame('tool_call_resolved', { approval_id: 'q1', approved: false }), frame('tool_call', { tool_name: tool, success: false })])
      state = P.observe(state, f, 1, () => null);
    return state.line.key + ':' + state.line.values.tool;
  };
  out = { asked: id(asked), args: asked.arguments, token: id(A.askAfter(asked, frame('token'))),
    other: id(A.askAfter(asked, frame('tool_call_resolved', { approval_id: 'q2' }))),
    gone: ['q1'].map((q) => A.askAfter(asked, frame('tool_call_resolved', { approval_id: q }))),
    ended: ['done', 'error'].map((type) => A.askAfter(asked, frame(type))),
    broken: A.askAfter(null, frame('tool_call_pending', { tool_name: 'web_search' })),
    words: ['web_search', 'my_tool', 'constructor'].map(A.askWords),
    said: P.observe(P.start(0), ask, 1, () => null).said.map((l) => l.key), others: ['web_search', 'fetch_url'].map(after),
    lines: [line(true, true), line(false, false), line(true, false)] };
}
console.log('RESULT ' + JSON.stringify(out));
console.log('PASS ' + clause);
"""


def _node(clause):
    out = run_ts({"OO_WORDS": f"{_LIB}/projects/words.ts", "OO_ASK": f"{_LIB}/chat/toolAsk.ts",
                  "OO_PROGRESS": f"{_LIB}/chat/progress.ts"}, _DRIVER, clause)
    return json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])


def _project(ident, name, **more):
    return {"id": ident, "name": name, "description": "", "system_instructions": "", "settings": {},
            "created_at": "2026-01-01", "updated_at": "2026-01-02", "files": [], "outputs": [], "conversations": [], **more}


def _drawn(name, script, body, path=f"{_PANELS}"):
    where = f"{path}/__contract_projects_{name}.svelte"
    ssr().plant(where, (
        "<script>\n\timport { isPhone } from '$lib/stores/ui';\n\timport { estop } from '$lib/stores/estop';\n"
        "\timport { projects, projectsRead, projectError, activeProjectDetail, detailFailure } from '$lib/stores/projects';\n"
        "\timport { conversations } from '$lib/stores/conversations';\n"
        f"\t{_sh._estop(True)}\n\tisPhone.set(false);\n\tprojects.set([]);\n\tprojectsRead.set(true);\n"
        "\tprojectError.set(null);\n\tactiveProjectDetail.set(null);\n\tdetailFailure.set(null);\n\tconversations.set([]);\n"
        f"{script}\n</script>\n{body}\n"))
    return ssr().render(where, {}).html


def _words(html):
    return re.sub(r"\s+", " ", re.sub(r"<!--.*?-->|<[^>]+>", " ", html)).strip()


def test_pp1_the_list():
    out = _node("words")
    assert (out["updated"], out["name"], out["created"], out["all"]) == ("sab", "sba", "sba", "sxab"), out
    assert out["counts"] == ["0 files", "1 file", "2 files"]
    listing = "\timport ProjectList from './ProjectList.svelte';\n"
    rows = [_project("p 1", "Garden", settings={"starred": True}), _project("p2", "Attic", settings={"archived": True})]
    html = _drawn("list", listing + f"\tprojects.set({json.dumps(rows)});", "<ProjectList />")
    assert re.findall(r'<a class="oo-project-row[^"]*" href="([^"]+)"', html) == ["/projects/p%201"], html[:3000]
    assert "Starred: " in _words(html) and "Show the archived (1)" in _words(html) and "Actions for Garden" in html
    assert _words(_drawn("none", listing, "<ProjectList />")).count("No projects yet") == 1
    assert "No projects yet" not in _words(_drawn("early", listing + "\tprojectsRead.set(false);", "<ProjectList />"))
    source = _nav._code(f"{_PANELS}/ProjectList.svelte")
    assert "let creating = openCreate;" in source, "the dialog an address opens can be shut"


def _detail(name, detail, more="", ident="p1"):
    return _drawn(name, "\timport ProjectDetail from './ProjectDetail.svelte';\n"
                  f"\tactiveProjectDetail.set({json.dumps(detail)});\n{more}", f'<ProjectDetail id="{ident}" />')


def test_pp2_the_chats_by_their_titles():
    links = [{"conversation_id": "c 1", "linked_at": "2026-01-01"}, {"conversation_id": "zz9", "linked_at": "2026-01-01"}]
    chat = "\tconversations.set([{ id: 'c 1', title: 'Leeks', updated_at: '2026-01-01', message_count: 1 }]);"
    html = _detail("chats", _project("p1", "Garden", conversations=links), chat)
    assert '<h1' in html and "Garden" in _words(html) and 'href="/?project=p1"' in html, html[:3000]
    assert re.search(r'href="/chat/c%201"', html) and "Leeks" in _words(html)
    assert "zz9" not in _words(html), "an id is no title"
    chats = _nav._code(f"{_LIB}/components/projects/ProjectChats.svelte")
    assert "title === null ? 'A deleted chat'" in chats and re.search(r"\{#if row\.gone\}\s*<span", chats)
    asked = _nav._code(f"{_LIB}/stores/conversations.ts").split("async function titleElsewhere(", 1)[1].split("\n}\n", 1)[0]
    assert "err.status === 404 ? null : undefined" in asked, "only a chat the server does not have is a deleted one"


def test_pp3_missing_and_unread_are_two_things():
    gone = _words(_detail("gone", None, "\tdetailFailure.set({ missing: true, reason: 'Not found' });"))
    unread = _words(_detail("unread", None, "\tdetailFailure.set({ missing: false, reason: 'No answer' });"))
    assert "This project is not here" in gone and "could not be read" not in gone
    assert "could not be read: No answer" in unread and "not here" not in unread
    other = _words(_detail("other", _project("p2", "Attic")))
    assert "Attic" not in other and "Reading the project" in other, "another project is never shown for this one"
    select = _nav._code(f"{_LIB}/stores/projects.ts").split("async function selectProject(", 1)[1].split("\n}\n", 1)[0]
    assert "if (get(activeProjectId) === projectId) activeProjectDetail.set(detail);" in select
    assert "if (get(activeProjectId) !== projectId) return;" in select.split("catch", 1)[1]


def _routed(monkeypatch, settings, installed=("small",), project="p1", store=None, **asked):
    import opti_oignon.api.routes_chat as rc
    from opti_oignon.api.schemas import ChatRequest
    held = store or SimpleNamespace(
        get_project_for_conversation=lambda conversation: project if conversation == "c1" else None,
        get_project=lambda ident: SimpleNamespace(settings=settings) if ident == "p1" else None)
    monkeypatch.setattr(rc, "_project_store", held)
    monkeypatch.setattr(rc, "model_router", SimpleNamespace(is_model_available=lambda name: name in installed))
    return rc._in_its_project(ChatRequest(conversation_id="c1", message="m", **asked), asked.get("conversation", "c1"))


def test_pp4_the_settings_do_what_they_say(monkeypatch):
    wish = {"default_model": "small"}
    assert _routed(monkeypatch, wish).model == "small"
    assert _routed(monkeypatch, wish, model="big").model == "big", "the turn's own model comes first"
    kept = _routed(monkeypatch, wish, preset="writer")
    assert kept.model is None and kept.preset == "writer", "so does its preset"
    for settings in ({}, None, {"default_model": ""}, {"default_model": None}):
        assert _routed(monkeypatch, settings).model is None
    assert _routed(monkeypatch, wish, installed=()).model is None, "a model removed since is not asked for"
    assert _routed(monkeypatch, wish, project=None).model is None
    broken = SimpleNamespace(get_project_for_conversation=lambda conversation: 1 / 0)
    assert _routed(monkeypatch, wish, store=broken).model is None, "a project never fails a turn"
    source = read("opti_oignon/api/routes_chat.py")
    assert "        _in_its_project(request, conversation_id),\n" in source
    words = _node("words")
    assert words["index"] == [True, True, False]
    assert words["model"] == ["small", "big", "big", "big"], "the chip names the model the server will use"
    for name in ("ChatHeader", "ChatMoreSheet"):
        assert "<ModelSelector project={$conversationProject} />" in _nav._code(f"{_LIB}/components/chat/{name}.svelte")
    assert "<ModelSelector {project} />" in _nav._code(_HOME)
    manager = _nav._code(f"{_PANELS}/FileManager.svelte")
    assert re.search(r"if \(autoIndex\) \{\s*doing = [^\n]*\n\s*await index\(kept\.id", manager)
    assert "autoIndex={indexesFiles(detail.settings)}" in _nav._code(f"{_PANELS}/ProjectDetail.svelte")
    settings = _nav._code(f"{_LIB}/components/projects/ProjectSettings.svelte")
    assert "default_model: draft.model," in settings, "Automatic is saved as such: the server merges what it is sent"


def test_pp5_a_projects_chat_is_linked_before_it_speaks():
    home = _nav._code(_HOME)
    start = home.split("async function start(", 1)[1].split("\n\t}\n", 1)[0]
    assert start.index("createNewConversation()") < start.index("await linked(id, wanted)") < start.index("holdMessage(")
    assert "if (wanted && !(await linked(id, wanted))) return false;" in start
    linked = home.split("async function linked(", 1)[1].split("\n\t}\n", 1)[0]
    assert linked.index("linkConversation(projectId, id)") < linked.index("catch") < linked.index("deleteConv(id)")
    path = f"{_LIB}/components/home/__contract_projects_home.svelte"
    ssr().plant(path, (
        "<script>\n\timport Home from '../../../routes/(app)/(use)/+page.svelte';\n"
        "\timport { projects, projectsRead } from '$lib/stores/projects';\n\timport { estop } from '$lib/stores/estop';\n"
        f"\t{_sh._estop(True)}\n\texport let at = '/';\n"
        "\tprojectsRead.set(false);\n"
        f"\tprojects.set({json.dumps([_project('p1', 'Garden')])});\n\tglobalThis.__ooPath = at;\n</script>\n<Home />\n"
        "{((globalThis.__ooPath = undefined), '')}\n"))
    assert "In Garden" in _words(ssr().render(path, {"at": "/?project=p1"}).html)
    assert "In Garden" not in _words(ssr().render(path, {"at": "/"}).html)
    assert "In a project, reading its name" in _words(ssr().render(path, {"at": "/?project=p9"}).html), "said before it is known"


def test_pp8_a_saved_form_writes_in_no_other():
    source = _nav._code(f"{_LIB}/components/projects/ProjectSettings.svelte")
    save = source.split("async function save()", 1)[1].split("\n\t}\n", 1)[0]
    assert "onDestroy(() => (alive = false));" in source and save.index("const { id } = project;") < save.index("await updateProject(id, {")
    writes = [line.strip() for line in save.splitlines() if "draft = " in line]
    assert writes == ["if (alive && project.id === id && JSON.stringify(draft) === sent) draft = draftOf(project);"], writes


def test_pp7_a_chat_is_in_one_project(tmp_path):
    from opti_oignon.projects import ProjectStore
    store = ProjectStore(db_path=tmp_path / "p.db", storage_base=tmp_path / "files")
    first, second = store.create_project("One"), store.create_project("Two")
    assert store.link_conversation(first.id, "c1") and store.link_conversation(first.id, "c2")
    assert store.link_conversation(second.id, "c1") and store.link_conversation(second.id, "c1")
    assert store.get_project_for_conversation("c1") == second.id, "the last one chosen"
    assert store.link_conversation(first.id, "c1") and store.get_project_for_conversation("c1") == first.id, "chosen again"
    assert store.link_conversation(second.id, "c1") and store.get_project_for_conversation("c2") == first.id
    link = _nav._code(f"{_LIB}/stores/projects.ts").split("async function linkConversation(", 1)[1].split("\n}\n", 1)[0]
    assert "if (before && before !== projectId) await api.unlinkConversation(before, conversationId)" in link
    assert store.link_conversation("absent", "c1") is False and store.get_project_for_conversation("c1") == second.id


def test_pp6_a_failed_action_empties_nothing():
    store = _nav._code(f"{_LIB}/stores/projects.ts")
    assert store.count("projects.set([])") == 1 and "projects.set([])" in store.split("drop: () => {", 1)[1], "a sign-out alone"
    assert store.count("projectError.set(") == 2, "the list's own reading alone writes the list's error"


def test_ta1_the_question_stands_in_the_thread():
    out = _node("ask")
    assert out["asked"] == out["token"] == out["other"] == "q1" and out["args"] == {"query": "x"}, out
    assert out["gone"] == [None] and out["ended"] == [None, None] and out["broken"] is None, out
    assert out["words"] == ["The model asks to search the web", "The model asks to use my_tool", "The model asks to use constructor"]
    assert out["lines"] == ["tool_used", "tool_refused", "tool_failed"], out["lines"]
    assert out["said"] == ["tool_pending"], "the question is announced"
    assert out["others"] == ["tool_refused:web_search", "tool_failed:fetch_url"], out["others"]
    ask = {"approval_id": "q1", "tool_name": "web_search", "arguments": {"query": "leeks"}, "labels": {"query": "unendorsed"}}
    html = _drawn("ask", f"\timport ToolAsk from './ToolAsk.svelte';\n\tconst request = {json.dumps(ask)};",
                  "<ToolAsk {request} />", path=f"{_LIB}/components/chat")
    words = _words(html)
    assert "leeks" in words and "the model chose it" in words, "the call is shown whole"
    assert words.index("leeks") < words.index("Allow") < words.index("Deny")
    page = _nav._code(f"{_SRC}/routes/(app)/(use)/chat/[id]/+page.svelte")
    assert "{#if loader && writing && $streamingAsk}<ToolAsk request={$streamingAsk} />{/if}" in page
    assert re.search(r"if \(askedFor\) \{\s*shouldAutoScroll = true;\s*tick\(\)\.then\(scrollToBottom\);", page), "and is brought into view"
    chat = _nav._code(f"{_LIB}/stores/chat.ts")
    assert "streamingAsk.set(null);" in chat.split("function resetStreaming()", 1)[1].split("\n}\n", 1)[0]
    assert "askAfter(asked, frame)" in chat.split("function feedLoader(", 1)[1].split("\n}\n", 1)[0]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
