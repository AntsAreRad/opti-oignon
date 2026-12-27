"""Contracts of the Notes page.

  * NT1 -- what is typed is saved by itself: after a pause, or a while without one, one request a note at a time, the
    last words last, and only the fields typed in; a save that fails keeps the words and is tried again by itself,
    less and less often, and one note's never waits on another's;
  * NT2 -- a note is named, summed up in the list and tagged by the same three rules everywhere;
  * NT3 -- the address names the open note: the list is links, the open one says it is current, a note that is not
    there is said so, and a phone draws the list or the note;
  * NT4 -- the editor shows what was typed and not saved yet over what the server holds, and says where it stands;
  * NT5 -- leaving the note or the tab sends what is held, on any page, and the tab asks while something is not saved;
    a sign-out sends it first, asks when it cannot, and leaves nothing of one reader to the next;
  * NT6 -- deleting asks first, over a stop, and nothing typed is sent to a note that is going away;
  * NT7 -- nothing typed is lost to an answer that comes late, and nothing written elsewhere to what is typed: another
    field's change is kept, the same field's stops the save until the reader chooses, and so does a deletion;
  * NT8 -- the server refuses a change made over an older version, and writes nothing in a deleted note;
  * NT9 -- what is typed while an answer is on its way is judged like the rest, one's own words are no change of
    another's, and an answer that comes after a sign-out puts nothing back.
"""
import base64
import html
import json
import re
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_navigation_contracts as _nav  # noqa: E402
import test_shell_contracts as _sh  # noqa: E402
from _frontend import read, run_ts, ssr  # noqa: E402

BUDGET_S = {
    "test_nt1_what_is_typed_is_saved": 2.0,
    "test_nt2_names_words_and_tags": 2.0,
    "test_nt3_the_address_names_the_note": 2.0,
    "test_nt4_the_editor_shows_what_is_not_saved": 2.0,
    "test_nt5_leaving_sends_what_is_held": 2.0,
    "test_nt6_deleting_asks_and_sends_nothing": 2.0,
    "test_nt7_nothing_is_lost_on_either_side": 2.0,
    "test_nt9_what_is_typed_while_an_answer_is_on_its_way": 2.0,
    "test_nt8_the_server_refuses_an_older_version": 2.0,
}

_SRC = "frontend/src"
_LIB = f"{_SRC}/lib"
_PANELS = f"{_SRC}/lib/components/panels"

_DRIVER = r"""
const W2 = await import(process.env.OO_SAVER);
const { noteSaver } = W2;
const W = await import(process.env.OO_WORDS);
const clause = process.argv[2];
const turn = async () => { for (let i = 0; i < 8; i++) await Promise.resolve(); };
function bench() {
  const sent = [], told = [], timers = new Map(), waits = [];
  let next = 0;
  const saver = noteSaver(
    (id, patch, base) => new Promise((yes, no) => { sent.push(id + ':' + JSON.stringify(patch) + ':' + base); waits.push({ yes, no }); }),
    (id, state) => told.push(id + ':' + state),
    (act, ms) => { timers.set(++next, { act, ms }); return next; },
    (timer) => timers.delete(timer), () => false);
  const fire = async () => { const all = [...timers.values()]; timers.clear(); all.forEach((t) => t.act()); await turn(); };
  return { saver, sent, told, timers, waits, fire };
}
let out;
if (clause === 'saver') {
  const a = bench();
  a.saver.edit('n', { body: '1' }, 'v1'); a.saver.edit('n', { body: '2' }, 'v9'); a.saver.edit('n', { pinned: true }, 'v9');
  const quiet = [a.sent.length, [...a.timers.values()].map((t) => t.ms).sort((x, y) => x - y), a.saver.unsaved(), a.saver.held('n')];
  await a.fire();
  a.saver.edit('n', { body: '3' }, 'v9'); await a.fire();
  const during = [...a.sent];
  a.waits[0].yes({ base: 'v2' }); await turn();
  const after = [...a.sent], held = a.saver.unsaved();
  a.waits[1].yes({ base: 'v3' }); await turn();
  const b = bench();
  b.saver.edit('n', { body: 'x' }, 'v1'); b.saver.edit('m', { body: 'y' }, 'v1');
  const all = b.saver.flush(); await turn();
  b.waits[0].no(new Error('down')); b.waits[1].yes({ base: 'v2' });
  const flushed = await all;
  const kept = [b.saver.held('n'), b.saver.held('m'), b.told.at(-2), b.told.at(-1)];
  const waited = [];
  for (let i = 0; i < 7; i++) {
    waited.push([...b.timers.values()].map((t) => t.ms));
    await b.fire(); b.waits.at(-1).no(new Error('down')); await turn();
  }
  await b.fire(); b.waits.at(-1).yes({ base: 'v2' }); await turn();
  const again = [b.saver.unsaved(), b.told.at(-1), b.timers.size];
  const c = bench();
  c.saver.edit('n', { body: 'gone' }, 'v1'); await c.saver.forget('n'); await c.fire();
  const lost = [c.sent.length, c.saver.unsaved(), await c.saver.flush('n')];
  c.saver.edit('n', { body: 'out' }, 'v1'); await c.fire();
  let left = false; const leave = c.saver.forget('n').then(() => (left = true)); await turn();
  const waits = left; c.waits.at(-1).yes({ base: 'v2' }); await leave;
  const d = bench();
  d.saver.edit('n', { body: 'mine' }, 'v1'); await d.fire(); d.waits[0].yes({ base: 'v5', stuck: 'changed' }); await turn();
  d.saver.edit('n', { body: 'mine too' }, 'v5'); await d.fire();
  const stuck = [d.sent.length, d.told.at(-1), d.saver.base('n'), d.saver.held('n').body, await d.saver.flush('n')];
  void d.saver.overwrite('n'); await turn();
  out = { quiet, during, after, held, end: [a.saver.unsaved(), a.saver.held('n'), a.told.at(-1), a.timers.size],
    flushed, kept, waited, again, lost, waits: [waits, left], stuck, over: d.sent.at(-1),
    ms: [W2.SAVE_AFTER_MS, W2.SAVE_WITHIN_MS, W2.RETRY_FIRST_MS, W2.RETRY_MOST_MS] };
} else {
  out = { names: ['', '  ', null, ' Leek '].map(W.noteName), tags: W.tagsOf(' a, b,,a , '),
    words: ['', '\n\n# Plan\nbody', '- [ ] buy `leeks`', '> **so** said', 'x'.repeat(200)].map((b) => W.firstWords(b)),
    clash: [[{ body: 'mine' }, { body: 'theirs' }], [{ body: 'mine' }, { title: 'theirs' }], [{ body: 'mine' }, { body: 'mine' }],
      [{ tags: ['a'] }, { tags: ['b'] }], [{ title: ' ' }, { title: 'Untitled note' }]]
      .map(([typed, now]) => { const at = { title: 't', body: 'b', tags: [], pinned: false }; return W.clash(at, typed, { ...at, ...now }); }) };
}
console.log('RESULT ' + JSON.stringify(out));
console.log('PASS ' + clause);
"""


def _node(clause):
    out = run_ts({"OO_SAVER": f"{_SRC}/lib/notes/saver.ts", "OO_WORDS": f"{_SRC}/lib/notes/words.ts"}, _DRIVER, clause)
    return json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])


def _note(ident, title, body="", **more):
    return {"id": ident, "title": title, "body_crdt_b64": base64.b64encode(body.encode()).decode(), "tags": [],
            "pinned": False, "deleted": False, "mobile_allowed": False, "updated_at": "2026-01-01", **more}


def _page(name, notes, ident, phone=False, listed=True, more="", search=""):
    path = f"{_PANELS}/__contract_notes_{name}.svelte"
    ssr().plant(path, (
        "<script>\n\timport NotesPanel from './NotesPanel.svelte';\n"
        "\timport { isPhone } from '$lib/stores/ui';\n\timport { estop } from '$lib/stores/estop';\n"
        "\timport { notes, listed, search, error, noteMisses, noteStates } from '$lib/stores/notes';\n"
        "\timport { saver } from '$lib/stores/noteSaver';\n"
        f"\t{_sh._estop(True)}\n\tisPhone.set({json.dumps(phone)});\n\tnotes.set({json.dumps(notes)});\n"
        f"\tlisted.set({json.dumps(listed)});\n\tsearch.set({json.dumps(search)});\n\terror.set(null);\n"
        f"\tnoteStates.set({{}});\n\tnoteMisses.set({{}});\n\tsaver.forget();\n\t{more}\n</script>\n<NotesPanel id={{{json.dumps(ident)}}} />\n"))
    return ssr().render(path, {}).html


def _words(html):
    return re.sub(r"\s+", " ", re.sub(r"<!--.*?-->|<[^>]+>", " ", html)).strip()


def test_nt1_what_is_typed_is_saved():
    out = _node("saver")
    after, within, first, most = out["ms"]
    assert 300 <= after <= 2000 and after < within <= 15000, out["ms"]
    assert out["quiet"] == [0, [after, within], True, {"body": "2", "pinned": True}], "one save, after a pause"
    assert out["during"] == ['n:{"body":"2","pinned":true}:v1'], "one request at a time, over the version typed over"
    assert out["after"][1:] == ['n:{"body":"3"}:v2'] and out["held"] is True, "the last words go last, alone"
    assert out["end"] == [False, None, "n:saved", 0], out["end"]
    assert out["flushed"] is False and out["kept"][:2] == [{"body": "x"}, None], "a failure keeps the words"
    assert sorted(out["kept"][2:]) == ["m:saved", "n:failed"], out["kept"]
    waited = [one for [one] in out["waited"]]
    assert waited[:3] == [first, 2 * first, 4 * first] and waited[-1] == most == max(waited), waited
    assert out["again"] == [False, "n:saved", 0] and out["lost"] == [0, False, True], out
    assert out["waits"] == [False, True], "letting go waits for the request already out"
    assert out["stuck"] == [1, "n:changed", "v5", "mine too", False], out["stuck"]
    assert out["over"] == 'n:{"body":"mine too"}:v5', out["over"]


def test_nt2_names_words_and_tags():
    out = _node("words")
    assert out["names"] == ["Untitled note", "Untitled note", "Untitled note", "Leek"]
    assert out["tags"] == ["a", "b"]
    assert out["words"] == ["", "Plan", "buy leeks", "so said", "x" * 120 + "..."], out["words"]
    assert out["clash"] == [True, False, False, True, False], "only a field changed on both sides, to two things"


def test_nt3_the_address_names_the_note():
    notes = [_note("n 1", "Leek bed", "# Plan"), _note("n2", " ", pinned=True, tags=["garden"])]
    html = _page("open", notes, "n 1")
    links = re.findall(r'<a href="(/notes/[^"]+)"([^>]*)>', html)
    assert [href for href, _ in links] == ["/notes/n2", "/notes/n%201"], "the pinned first"
    assert [href for href, rest in links if 'aria-current="page"' in rest] == ["/notes/n%201"], links
    assert "Pinned: " in _words(html) and "garden" in _words(html) and 'aria-label="Leek bed"' in html
    absent = _page("absent", notes, "zz", more="noteMisses.set({ zz: { missing: true, reason: '' } });")
    assert "This note is not here" in _words(absent)
    for phone in (False, True):
        early = _page(f"early_{phone}", [], "zz", listed=False, phone=phone)
        assert "not here" not in _words(early) and "Reading the note" in _words(early) and 'href="/notes"' in early
        unread = _page(f"unread_{phone}", [], "zz", phone=phone, more="noteMisses.set({ zz: { missing: false, reason: 'down' } });")
        assert "could not be read: down" in _words(unread) and "Reading the note" not in _words(unread)
    source = _nav._code(f"{_PANELS}/NotesPanel.svelte")
    assert "id !== null && !note && !miss && ($listed || $error)) void readNote(id);" in source, "a list that stops short"
    empty = _words(_page("empty", [], None))
    assert empty.count("No notes yet") == 1 and "No note open" not in empty, "one empty state"
    assert "No matching notes" in _words(_page("nomatch", notes, None, search="zzz"))
    alone, opened = _page("phone_list", notes, None, phone=True), _page("phone_note", notes, "n2", phone=True)
    assert "<h1" in alone and "<article" not in alone and "No note open" not in alone
    assert "<h1" not in opened and "<article" in opened and '<a class="oo-note-back' in opened
    assert _nav._code(f"{_SRC}/routes/(app)/(use)/notes/+layout.svelte").count("$page.params?.id") == 1
    assert "activeNoteId" not in _nav._code(f"{_SRC}/lib/stores/notes.ts"), "the address alone says which is open"


def test_nt4_the_editor_shows_what_is_not_saved():
    notes = [_note("n1", "Served", "served words")]
    typed = "saver.edit('n1', { title: 'Typed', body: 'typed words', tags: ['t1'], pinned: false }, {});"
    html = _page("held", notes, "n1", more=typed + " noteStates.set({ n1: 'failed' });")
    assert 'value="Typed"' in html and "typed words" in html and 'value="t1"' in html, html[:2000]
    said = re.search(r'data-state="failed">([^<]+)', html)
    assert said and said.group(1) == "Not saved" and "Try again" in _words(html)
    assert "did not reach the server" in _words(html.split('<div role="status"', 1)[1]) and "Drop mine" not in _words(html)
    listing = _words(html.split("<article", 1)[0])
    assert "Not saved" in listing, "the list says which note is not saved"
    changed = _words(_page("changed", notes, "n1", more=typed + " noteStates.set({ n1: 'changed' });"))
    assert all(one in changed for one in ("changed elsewhere", "Keep mine as a new note", "Replace the other", "Drop mine"))
    gone = _words(_page("gone", notes, "n1", more=typed + " noteStates.set({ n1: 'gone' });"))
    assert "deleted elsewhere" in gone and "Keep mine as a new note" in gone and "Replace the other" not in gone
    html = _page("partly", notes, "n1", more="saver.edit('n1', { title: 'Typed' }, {});")
    assert 'value="Typed"' in html and "served words" in html, "a field not typed in is the server's"
    html = _page("served", notes, "n1", more="saver.forget('n1');")
    assert 'value="Served"' in html and "served words" in html and "Try again" not in _words(html)
    assert re.search(r'data-state="saved">Saved<', html)
    writing = read(f"{_SRC}/lib/ds/Writing.svelte")
    assert "scrollHeight" not in writing and "content: attr(data-words)" in writing, "the page never jumps at a key"


def test_nt5_leaving_sends_what_is_held():
    page, editor = _nav._code(f"{_PANELS}/NotesPanel.svelte"), _nav._code(f"{_PANELS}/NoteEditor.svelte")
    held = _nav._code(f"{_SRC}/lib/stores/noteSaver.ts").split("if (typeof window !== 'undefined')", 1)[1]
    assert re.search(r"'beforeunload', \(event\) => \{\s*if \(!saver\.unsaved\(\)\) return;\s*void saver\.flush\(\);\s*"
                     r"event\.preventDefault\(\);", held), held
    assert "'online', () => void saver.flush()" in held and "'visibilitychange', () => void saver.flush()" in held
    assert re.search(r"onDestroy\(\(\) => \{\s*shownNotes\.delete\(note\.id\);\s*void saver\.flush\(note\.id\);", editor)
    assert "{#key note.id}<NoteEditor" in page, "nothing of one note shows in another"
    fields = re.findall(r"<Writing\s.*?/>", editor, re.S)
    assert len(fields) == 2 and "edited({ title })" in fields[0] and "on:input={writes}" in fields[1], "every key is held"
    menu = _nav._code(f"{_SRC}/lib/components/ui/UserMenu.svelte")
    assert re.search(r"if \(await settled\(\)\) await signOut\(\);\s*else losing = true;", menu) and "open={losing}" in menu
    auth = _nav._code(f"{_SRC}/lib/stores/auth.ts")
    assert "dropAll();" in auth.split("async function doLogout()", 1)[1].split("\n}\n", 1)[0]
    change = auth.split("async function doChangePassword(", 1)[1].split("\n}\n", 1)[0]
    assert change.index("if (!(await settled())) return false;") < change.index("authApi.changePassword(")


def test_nt6_deleting_asks_and_sends_nothing():
    editor = _nav._code(f"{_PANELS}/NoteEditor.svelte")
    remove = editor.split("async function remove()", 1)[1].split("\n\t}\n", 1)[0]
    assert remove.index("await saver.forget(note.id)") < remove.index("await removeNote(note.id)"), remove
    assert remove.index("await removeNote") < remove.index("await goto('/notes'") < remove.index("catch"), remove
    assert "if (typed) edited(typed);" in remove.split("catch", 1)[1], "a note that stays keeps its words"
    choose = editor.split("async function choose(", 1)[1].split("\n\t}\n", 1)[0]
    assert "asking = true" in choose and "removeNote" not in choose
    assert "<StopAllButton" in editor.split("<ConfirmDialog", 1)[1].split("</ConfirmDialog>", 1)[0]


# The real stores over a server held in the page: a list's answer can be kept back, and a note changed behind them.
_STORY = r"""
<script context="module">
	import { get } from 'svelte/store';
	import * as N from '$lib/stores/notes';
	import * as S from '$lib/stores/noteSaver';
	import { dropAll } from '$lib/stores/signOut';
	import { encodeNoteBody, decodeNoteBody } from '$lib/api/notes';

	const rows = new Map();
	let version = 0, held = null, asked = [];
	const stamp = () => 'v' + String(++version).padStart(4, '0');
	const put = (id, body, more = {}) => rows.set(id, { id, title: 'T', body_crdt_b64: encodeNoteBody(body), tags: [], pinned: false,
		mobile_allowed: false, created_at: '', deleted: false, ...more, updated_at: stamp() });
	const answer = (status, value) => new Response(JSON.stringify(value), { status, headers: { 'Content-Type': 'application/json' } });
	async function server(url, options = {}) {
		const id = String(url).split('?')[0].split('/api/notes')[1].slice(1), method = options.method ?? 'GET';
		if (!id && method === 'GET') {
			const list = [...rows.values()];
			if (held) await held.promise;
			return answer(200, list);
		}
		const sent = options.body ? JSON.parse(options.body) : {};
		if (method === 'POST') { put('new', '', sent); return answer(200, rows.get('new')); }
		if (!rows.has(id)) return answer(404, { detail: 'Note not found' });
		if (method === 'DELETE') { rows.delete(id); return answer(200, { deleted: true, id }); }
		if (method === 'PATCH') {
			asked.push(Object.keys(sent).sort().join());
			const { base_updated_at: base, ...fields } = sent;
			if (base !== undefined && base !== rows.get(id).updated_at) return answer(409, { detail: 'changed' });
			rows.set(id, { ...rows.get(id), ...fields, updated_at: stamp() });
		}
		return answer(200, rows.get(id));
	}
	const row = (id) => get(N.notes).find((one) => one.id === id);
	const body = (one) => (one ? decodeNoteBody(one.body_crdt_b64) : null);
	const state = (id) => get(N.noteStates)[id];
	async function story() {
		const out = {}, before = [globalThis.fetch, globalThis.window];
		globalThis.fetch = server;
		globalThis.window = { location: { origin: 'http://here', pathname: '/notes' } };
		try {
			put('a', 'old'); put('b', 'old b'); put('c', 'old c');
			await N.loadNotes();
			held = {}; held.promise = new Promise((yes) => (held.go = yes));
			const late = N.loadNotes();
			S.saver.edit('a', { body: 'old + typed' }, row('a')); await S.saver.flush('a');
			const made = await N.createNote({ title: 'N' });
			await N.removeNote('b');
			S.saver.edit('c', { body: 'c typed' }, row('c'));
			held.go(); held = null; await late;
			out.late = [body(row('a')), Boolean(row(made)), Boolean(row('b')), S.saver.held('c').body, asked.join('|')];
			await S.saver.flush();
			// The title is changed elsewhere while the body is typed: both stand.
			let seen = row('a'); put('a', 'old + typed', { title: 'Theirs' });
			S.saver.edit('a', { body: 'mine' }, seen);
			out.apart = [await S.saver.flush('a'), rows.get('a').title, body(rows.get('a')), row('a').title];
			// The body is changed on both sides: nothing is sent until the reader says.
			seen = row('a'); put('a', 'theirs');
			S.saver.edit('a', { body: 'mine 2' }, seen);
			out.clash = [await S.saver.flush('a'), body(rows.get('a')), state('a'), S.saver.held('a').body];
			await N.loadNotes(); await S.letGo('a');
			out.dropped = [body(row('a')), S.saver.unsaved(), state('a')];
			seen = row('a'); put('a', 'theirs 2');
			S.saver.edit('a', { body: 'mine 3' }, seen); await S.saver.flush('a');
			out.over = [await S.saver.overwrite('a'), body(rows.get('a'))];
			rows.delete('a');
			S.saver.edit('a', { body: 'mine 4' }, row('a')); await S.saver.flush('a'); await N.loadNotes();
			out.gone = [state('a'), Boolean(row('a'))];
			const id = await S.keepAsNew(row('a'));
			out.kept = [body(rows.get(id)), Boolean(row('a')), S.saver.unsaved()];
			await N.readNote('zz');
			out.missing = get(N.noteMisses).zz.missing;
			S.saver.edit(id, { body: 'x' }, row(id)); dropAll();
			out.left = [get(N.notes).length, S.saver.unsaved(), get(N.listed)];
		} catch (error) {
			out.error = String(error?.stack ?? error);
		} finally {
			[globalThis.fetch, globalThis.window] = before;
		}
		globalThis.__ooNotesStory = out;
	}
</script>
<script>
	export let go = false;
	if (go) { globalThis.__ooNotesStory = null; void story(); }
</script>
<pre>{JSON.stringify(globalThis.__ooNotesStory)}</pre>
"""


def _told(name, story):
    path = f"{_PANELS}/__contract_{name}.svelte"
    ssr().plant(path, story)
    ssr().render(path, {"go": True})
    out = None
    for _ in range(100):
        out = json.loads(html.unescape(re.search(r"<pre>(.*?)</pre>", ssr().render(path, {}).html, re.S).group(1)))
        if out is not None:
            break
        time.sleep(0.05)
    assert out and "error" not in out, out
    return out


def test_nt7_nothing_is_lost_on_either_side():
    out = _told("notes_story", _STORY)
    assert out["late"] == ["old + typed", True, False, "c typed", "base_updated_at,body_crdt_b64"], out["late"]
    assert out["apart"] == [True, "Theirs", "mine", "Theirs"], out["apart"]
    assert out["clash"] == [False, "theirs", "changed", "mine 2"], out["clash"]
    assert out["dropped"] == ["theirs", False, "saved"] and out["over"] == [True, "mine 3"], out
    assert out["gone"] == ["gone", True] and out["kept"] == ["mine 4", False, False], out
    assert out["missing"] is True and out["left"] == [0, False, False], out


# What happens while an answer is on its way: `when` acts between the server's write and its answer.
_MEANWHILE = _STORY.replace("held = null, asked = []", "held = null, asked = [], when = {}").replace(
    "		return answer(200, rows.get(id));", """		const act = when[method]; delete when[method];
		const kept = answer(200, rows.get(id));
		if (act) act();
		return kept;""").replace(
    "if (method === 'POST') { put('new', '', sent); return answer(200, rows.get('new')); }",
    "if (method === 'POST') { put('new', '', sent); when.POST?.(); return answer(200, rows.get('new')); }")
_MEANWHILE = _MEANWHILE.split("			put('a', 'old')", 1)[0] + """			const type = (id, patch) => S.saver.edit(id, patch, row(id));
			const stored = (id) => [rows.get(id).title, body(rows.get(id))];
			put('a', 'old'); put('b', 'old'); put('c', 'old'); put('d', 'old'); put('e', 'old');
			await N.loadNotes();
			// The body is typed while the title goes out, and was changed elsewhere.
			put('a', 'theirs'); type('a', { title: 'Mine' });
			when.GET = () => type('a', { body: 'mine' });
			out.other = [await S.saver.flush('a'), stored('a'), state('a'), S.saver.held('a')];
			// The same field typed on while it goes out is no change of another's.
			type('b', { body: 'one' });
			when.PATCH = () => type('b', { body: 'one two' });
			out.on = [await S.saver.flush('b'), stored('b')];
			// The words arrive, their answer does not.
			type('c', { body: 'one' });
			when.PATCH = () => { throw new TypeError('lost'); };
			const first = await S.saver.flush('c');
			type('c', { body: 'one two' });
			out.lost = [first, await S.saver.flush('c'), stored('c')];
			// Another device's clock runs ahead.
			N.keepNote({ ...row('d'), updated_at: 'v9999' }); rows.set('d', { ...rows.get('d'), updated_at: 'v9999' });
			type('d', { body: 'after' }); await S.saver.flush('d');
			out.clock = [body(row('d')), state('d')];
			N.keepNote({ ...row('d'), body_crdt_b64: encodeNoteBody('older'), updated_at: 'v0001' });
			out.clock.push(body(row('d')));
			// Words typed while they are put in a new note.
			put('e', 'theirs'); type('e', { body: 'mine' }); await S.saver.flush('e');
			when.POST = () => type('e', { body: 'mine and more' });
			const id = await S.keepAsNew(row('e'));
			out.moved = [await S.saver.flush(id), body(rows.get(id)), body(rows.get('e'))];
			// An answer that comes once the reader signed out.
			type('b', { body: 'last' });
			when.PATCH = () => dropAll();
			await S.saver.flush('b');
			out.after = get(N.notes).length;
""" + _MEANWHILE.split("out.left = [get(N.notes).length, S.saver.unsaved(), get(N.listed)];\n", 1)[1]


def test_nt9_what_is_typed_while_an_answer_is_on_its_way():
    out = _told("notes_meanwhile", _MEANWHILE.replace("__ooNotesStory", "__ooNotesMeanwhile"))
    assert out["other"] == [False, ["Mine", "theirs"], "changed", {"body": "mine"}], out["other"]
    assert out["on"] == [True, ["T", "one two"]], out["on"]
    assert out["lost"] == [False, True, ["T", "one two"]], "one's own words are no change of another's"
    assert out["clock"] == ["after", "saved", "after"], "a write accepted is shown, an older reading is not"
    assert out["moved"] == [True, "mine and more", "theirs"], out["moved"]
    assert out["after"] == 0, "nothing of one reader comes back once they signed out"
    assert "beforeSignOut({ settle: async () => true, drop: forgetNotes })" in _nav._code(f"{_LIB}/stores/notes.ts")
    auth = _nav._code(f"{_LIB}/stores/auth.ts")
    assert "if (reader !== null && reader !== user.user_id) dropAll();" in auth, "another reader after a session that ended"
    assert "if (!(await settled())) return false;" in auth
    after = _nav._code(f"{_PANELS}/NoteEditor.svelte").split("async function remove()", 1)[1].split("catch", 1)[1]
    assert after.index("edited(typed)") < after.index("show(note)"), "what is held is what is shown"


def test_nt8_the_server_refuses_an_older_version(tmp_path):
    from fastapi import HTTPException

    from opti_oignon.api import routes_notes as routes
    from opti_oignon.api.schemas import NoteUpdateRequest
    from opti_oignon.notes.notes_store import NoteChangedError, NotesStore
    store, user = NotesStore(tmp_path), {"sub": None}

    def change(**fields):
        return routes.update_note(first.id, NoteUpdateRequest(**fields), store=store, updates_store=None, current_user=user)

    first = store.add_note("One", body_crdt=b"words")
    second = change(title="Two", base_updated_at=first.updated_at)
    with pytest.raises(HTTPException) as refused:
        change(title="Three", mobile_allowed=True, base_updated_at=first.updated_at)
    kept = store.get_note(first.id)
    assert refused.value.status_code == 409 and kept.title == "Two" and not kept.mobile_allowed, "nothing was written"
    with pytest.raises(NoteChangedError):  # another write between the route's reading and its own
        store.update_note(first.id, title="Three", base_updated_at=first.updated_at)
    assert store.get_note(first.id).title == "Two"
    assert change(title="Four").title == "Four" and second.title == "Two", "without a version, as before"
    assert store.delete_note(first.id)
    assert store.update_note(first.id, body_crdt=b"back").deleted
    assert bytes(store.get_note(first.id).body_crdt or b"") == b"", "a deleted note keeps no words"
