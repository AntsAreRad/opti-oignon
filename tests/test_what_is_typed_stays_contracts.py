"""What the reader typed or chose is never replaced, lost or dropped without a word.

  * KP1 -- a question left with no answer is asked again from its own message, the engine back;
  * KP2 -- a note asked about goes with the words still held by its editor, not the server's older ones;
  * KP3 -- a reply's code put in the Code panel keeps aside the code the reader had there, which can come back;
  * KP4 -- a note action's words replace the passage they were asked about, wherever it stands now, and no other;
  * KP5 -- a branch is deleted once the reader has said yes;
  * KP6 -- what a panel says stays true: the deletions the server refused, the workspace a chat no longer has, the
    run that ended while the link was lost, the artifacts of the open chat;
  * KP7 -- the projects of one reader are not left in the tab for the next;
  * KP8 -- a workspace refused for want of a place says how to free one, never to reload the page.
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts, ssr  # noqa: E402

BUDGET_S = {
    "test_kp1_a_question_left_with_no_answer_is_asked_again": 20.0,
    "test_kp2_a_note_goes_with_the_words_its_editor_holds": 15.0,
    "test_kp3_the_code_the_reader_had_comes_back": 15.0,
    "test_kp4_an_action_replaces_the_passage_it_was_asked_about": 5.0,
    "test_kp5_a_branch_waits_for_a_yes": 2.0,
    "test_kp8_no_place_left_says_how_to_free_one": 3.0,
    "test_kp6_what_a_panel_says_stays_true": 2.0,
    "test_kp7_no_project_is_left_for_the_next_reader": 15.0,
}

_LIB = "frontend/src/lib"
_PANELS = f"{_LIB}/components/panels"

_STORY = r"""
<script context="module">
	import { get } from 'svelte/store';
	import { noteDocument } from '$lib/notes/document';
	import * as code from '$lib/stores/codeDraft';
	import * as P from '$lib/stores/projects';
	import { dropAll } from '$lib/stores/signOut';

	async function story() {
		const out = {};
		const note = { id: 'n', title: 'Leeks', body_crdt_b64: '', tags: [], pinned: false };
		out.note = [noteDocument(note, { body: 'just typed' }), noteDocument(note, { title: 'Pears' }), noteDocument(note, null)]
			.map((one) => [one.filename, one.content, one.size_bytes]);
		const now = () => [get(code.codeDraft).code, get(code.codeBefore)?.code ?? null];
		out.code = [];
		code.takeCode({ code: 'first', language: 'python' }); out.code.push(now());
		code.codeDraft.set({ code: 'mine', language: 'r' });
		code.takeCode({ code: 'mine', language: 'python' }); out.code.push(now());
		code.takeCode({ code: 'theirs', language: 'python' }); out.code.push(now());
		code.bringBack(); out.code.push([...now(), get(code.codeDraft).language]);
		P.projects.set([{ id: 'p', name: 'Secret garden' }]); P.projectsRead.set(true); P.conversationProjectId.set('p');
		let come;
		const before = [globalThis.fetch, globalThis.window];
		globalThis.window = { location: { origin: 'http://here', pathname: '/projects' } };
		globalThis.fetch = () => new Promise((yes) => { come = () => yes(new Response(JSON.stringify([{ id: 'q', name: 'Late' }]),
			{ status: 200, headers: { 'Content-Type': 'application/json' } })); });
		const late = P.loadProjects();
		for (let n = 0; n < 100 && !come; n += 1) await new Promise((yes) => setTimeout(yes, 5));
		dropAll();
		out.dropped = [get(P.projects).length, get(P.projectsRead), get(P.conversationProjectId), ...now()];
		come?.(); await late;
		[globalThis.fetch, globalThis.window] = before;
		out.late = [typeof come, get(P.projects).length];
		globalThis.__ooKeptStory = out;
	}
</script>
<script>
	export let go = false;
	if (go) { globalThis.__ooKeptStory = null; story().catch((error) => { globalThis.__ooKeptStory = { error: String(error?.stack ?? error) }; }); }
</script>
<pre>{JSON.stringify(globalThis.__ooKeptStory)}</pre>
"""
_TOLD: dict = {}


def _told():
    if not _TOLD:
        path = f"{_LIB}/components/chat/__contract_kept_story.svelte"
        ssr().plant(path, _STORY)
        ssr().render(path, {"go": True})
        out = None
        for _ in range(100):
            out = json.loads(html.unescape(re.search(r"<pre>(.*?)</pre>", ssr().render(path, {}).html, re.S).group(1)))
            if out is not None:
                break
            time.sleep(0.05)
        _TOLD.update(out or {"error": "the story never ended"})
    assert "error" not in _TOLD, _TOLD["error"]
    return _TOLD


def test_kp1_a_question_left_with_no_answer_is_asked_again():
    def shown(role, **props):
        return ssr().render(f"{_LIB}/components/chat/ChatMessage.svelte",
                            {"message": {"role": role, "content": "Where do shallots go?", "id": 1}, **props}).html

    assert 'aria-label="Ask again"' in shown("user", isLast=True), "a question with no answer cannot be asked again"
    assert 'aria-label="Ask again"' in shown("assistant", isLast=True), "control"
    assert "Ask again" not in shown("user", isLast=False), "an answered question"
    assert "Ask again" not in shown("user", isLast=True, isRetrying=True), "a reply is being written"


def test_kp2_a_note_goes_with_the_words_its_editor_holds():
    assert _told()["note"] == [["Leeks.md", "just typed", 10], ["Pears.md", "", 0], ["Leeks.md", "", 0]]
    home = read("frontend/src/routes/(app)/(use)/+page.svelte")
    assert "given = noteDocument(note, saver.held(note.id));" in home


def test_kp3_the_code_the_reader_had_comes_back():
    assert _told()["code"] == [["first", None], ["mine", None], ["theirs", "mine"], ["mine", "theirs", "r"]]
    assert "takeCode({ code: node.code, language });" in read(f"{_LIB}/components/chat/markdown/CodeBlock.svelte")
    panel = read(f"{_PANELS}/CodePanel.svelte")
    assert "takeCode({ code: block.code," in panel and "<TextButton on:click={bringBack}>Bring it back</TextButton>" in panel


def test_kp4_an_action_replaces_the_passage_it_was_asked_about():
    run_ts({"OO_WORDS": f"{_LIB}/notes/words.ts"}, r"""
const { placeOf } = await import(process.env.OO_WORDS);
const got = [placeOf('one two one', 'one', 8), placeOf('one two one', 'two', 0), placeOf('one two one', 'one', 5),
	placeOf('one two', 'three', 0), placeOf('one', '', 0)];
if (JSON.stringify(got) !== '[8,4,null,null,null]') { console.error(JSON.stringify(got)); process.exit(1); }
console.log('PASS place');
""", "place")
    panel, editor = read(f"{_PANELS}/NoteActionPanel.svelte"), read(f"{_PANELS}/NoteEditor.svelte")
    run = panel.split("async function run(", 1)[1].split("\n\t}\n", 1)[0]
    assert run.index("const asked = selection;") < run.index("await runNoteAction({ action: kind, selection: asked, model })")
    assert "askedFor = asked;" in run and "onInsert(result.text, askedFor);" in panel
    insert = editor.split("async function insert(", 1)[1].split("\n\t}\n", 1)[0]
    assert "const at = placeOf(body, asked, from);" in insert and "if (at === null) {" in insert
    assert "body.slice(0, at) + text + body.slice(at + asked.length)" in insert, insert


def test_kp5_a_branch_waits_for_a_yes():
    page = read(f"{_LIB}/components/chat/BranchExplorer.svelte")
    assert "on:click={() => (leaving = branch)}" in page and page.count("handleDelete(") == 2, "deleted at a click"
    dialog = page.split("<ConfirmDialog", 1)[1].split("</ConfirmDialog>", 1)[0]
    assert "open={leaving !== null}" in dialog and "onConfirm={deleteAsked}" in dialog and "danger" in dialog


def test_kp6_what_a_panel_says_stays_true():
    review = read(f"{_PANELS}/SandboxDiffReview.svelte").split("async function handleConfirmDeletions", 1)[1]
    assert review.index("await loadDiff();") < review.index("error = result.refused"), "the reload wiped the reasons"
    gone = read(f"{_PANELS}/SandboxPanel.svelte").split("async function handleDestroy", 1)[1].split("\n\t}\n", 1)[0]
    assert gone.index("await destroySandbox(sessionId);") < gone.index("workspaceBinding.applyUnbound(chat);")
    agent = read(f"{_PANELS}/AgentPanel.svelte").split("socket.onopen = () => {", 1)[1].split("refreshPending();", 1)[0]
    assert "error = null;" in agent and "getAgentStatus()" in agent and "stopReason = 'lost';" in agent
    assert "lost: 'Ended while the link was lost'" in read(f"{_LIB}/agentStop.ts")
    late = read(f"{_PANELS}/ArtifactPanel.svelte")
    assert "if (convId === $activeConversationId) artifacts = found;" in late, "the artifacts of another chat"


def test_kp7_no_project_is_left_for_the_next_reader():
    told = _told()
    assert told["dropped"] == [0, False, None, "", None], told["dropped"]
    assert told["late"] == ["function", 0], "a list asked for before the sign-out came back after it"


def test_kp8_no_place_left_says_how_to_free_one():
    run_ts({"OO_CLIENT": f"{_LIB}/api/client.ts"}, r"""
globalThis.window = { location: { origin: 'http://localhost', pathname: '/' } };
globalThis.document = { cookie: '' };
const { apiPost } = await import(process.env.OO_CLIENT);
const told = async (detail) => {
	globalThis.fetch = async () => new Response(JSON.stringify({ detail }), { status: 409, headers: { 'Content-Type': 'application/json' } });
	try { await apiPost('/api/sandbox/create', {}); return 'no error'; } catch (error) { return error.detail; }
};
const full = await told('Maximum concurrent sessions reached (5)'), other = await told('held by another chat');
const good = full === 'All 5 places for open workspaces are taken. Save one under Automate, Sandbox: its files are kept and its place is free.'
	&& other === 'Conflict updating sandbox/create: held by another chat. Try refreshing first.';
if (!good) { console.error(full, '|', other); process.exit(1); }
console.log('PASS places');
""", "places")
