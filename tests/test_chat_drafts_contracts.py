"""What is typed for a chat and not sent comes back with the chat, and is written nowhere in clear.

  * CD1 -- THE STORE KEEPS ONE DRAFT A CONVERSATION, encrypted, its pasted ranges with it; the conversation keeps its
    date, no peer is told, no export, search or message holds a word of it, and it goes with the conversation.
  * CD2 -- A DRAFT THAT CANNOT BE READ IS NONE: the conversation opens without it.
  * CD3 -- IN BULBE, OR WHERE THE MODE CANNOT BE READ, NOTHING IS KEPT and what was kept before is let go of; a chat
    that is no more is 404, and a store that cannot encrypt keeps nothing in clear and says so.
  * CD4 -- THE KEEPER HOLDS AT ONCE AND HANDS OVER LATER: one request a chat at a time with the words of that moment,
    a failure goes again, what was sent is let go of at once, and an answer that comes late never takes the place of
    words typed since nor reaches another reader.
  * CD5 -- THE BROWSER'S OWN STORAGE HOLDS NONE OF IT, a sign-out lets go of everything, a page that starts a chat and
    a plugin's command stay in the tab, and the composer changes its words with the place on screen.
  * CD7 -- WHAT A PEER CHANGES in a conversation leaves this machine's draft of it, and its pin.
  * CD8 -- A QUESTION SENT AND NEVER ANSWERED IS BACK IN ITS CHAT when its turn stored nothing, whatever ended it; not
    one that is stored, not over other words, not a retry's, and not in Bulbe.

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_auto_title_contracts as _tt  # noqa: E402
from _frontend import read, run_ts  # noqa: E402

BUDGET_S = {
    "test_cd8_a_question_never_answered_is_back_in_its_chat": 8.0,
    "test_cd6_an_empty_field_keeps_its_height": 3.0,
    "test_cd7_what_a_peer_changes_leaves_the_draft_and_the_pin": 6.0,
    "test_cd1_the_store_keeps_one_draft_a_conversation": 6.0,
    "test_cd2_a_draft_that_cannot_be_read_is_none": 6.0,
    "test_cd3_nothing_is_kept_in_bulbe": 8.0,
    "test_cd4_the_keeper_holds_at_once_and_hands_over_later": 8.0,
    "test_cd5_the_browser_holds_none_of_it": 4.0,
}
WORDS = "The zanzibar plan, not sent"
_LIB = "frontend/src/lib"


def _rows(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute("SELECT conversation_id, body FROM drafts").fetchall()
    finally:
        conn.close()


def _snapshot(manager, conv_id):
    """What a peer would be sent of the conversation."""
    conn = manager._get_connection()
    try:
        sent = manager._sync_snapshot(conn, conv_id)
    finally:
        conn.close()
    assert sent, "a snapshot of nothing proves nothing"
    return sent


def test_cd1_the_store_keeps_one_draft_a_conversation(tmp_path):
    mod, _loaded, restore = _tt._load(tmp_path, opaque=True)
    try:
        path = tmp_path / "c.db"
        manager = mod.ConversationManager(path)
        one, two = (manager.create_conversation(title=name).id for name in ("One", "Two"))
        told = _tt._spy(mod)
        before = _tt._row(path, one)
        assert manager.draft_of(one) is None
        assert manager.keep_draft(one, "first words", [(0, 5)]) is True
        assert manager.keep_draft(one, WORDS, [(4, 12)]) is True and manager.keep_draft(two, "other", []) is True
        assert manager.draft_of(one) == {"text": WORDS, "pasted": [[4, 12]]}
        assert manager.draft_of(two) == {"text": "other", "pasted": []}
        assert _tt._row(path, one) == before and told == [], "the conversation is as it was, and nobody is told"
        rows = dict(_rows(path))
        assert set(rows) == {one, two} and all(body.startswith("E:") for body in rows.values()), rows
        manager._get_connection().execute("PRAGMA wal_checkpoint(TRUNCATE)")
        assert b"zanzibar" not in path.read_bytes(), "a draft is encrypted as the messages are"
        for told_by in (manager.export_conversation_json(one), manager.export_conversation_markdown(one),
                        manager.export_conversation_html(one), json.dumps(_snapshot(manager, one), default=str)):
            assert "zanzibar" not in str(told_by)
        assert manager.get_messages(one) == []
        assert manager.keep_draft("nobody", WORDS) is False and manager.draft_of("nobody") is None
        assert manager.keep_draft(two, "") is True and manager.draft_of(two) is None
        assert manager.delete_conversation(one) is True and _rows(path) == [], "it goes with the conversation"
    finally:
        restore()


def test_cd7_what_a_peer_changes_leaves_the_draft_and_the_pin(tmp_path):
    mod, _loaded, restore = _tt._load(tmp_path, opaque=True)
    try:
        manager = mod.ConversationManager(tmp_path / "c.db")
        one = manager.create_conversation(title="One").id
        manager.keep_draft(one, WORDS, [(4, 12)])
        manager.pin(one, True)
        sent = _snapshot(manager, one)
        sent = sent if "conversation" in sent else {"conversation": sent}
        sent["conversation"]["title"] = "Named there"
        assert manager.apply_synced_conversation(sent, updated_at="2099-01-01T00:00:00") is True
        assert manager.get_conversation(one).title == "Named there", "the record is applied"
        assert manager.draft_of(one) == {"text": WORDS, "pasted": [[4, 12]]}
        assert [held.id for held in manager.pinned()] == [one]
        # What its title was drawn from goes with the title, as before.
        conn = manager._get_connection()
        try:
            conn.execute("UPDATE conversations SET title_turn = 'settled' WHERE id = ?", (one,))
            conn.commit()
            sent["conversation"]["title"] = "Named again"
            assert manager.apply_synced_conversation(sent, updated_at="2099-01-02T00:00:00") is True
            assert tuple(conn.execute("SELECT title_basis, title_turn FROM conversations WHERE id = ?", (one,)).fetchone()) == ("", "")
        finally:
            conn.close()
        # One this machine did not hold is made, with neither.
        sent["conversation"]["id"] = "another"
        assert manager.apply_synced_conversation(sent, updated_at="2099-01-01T00:00:00") is True
        assert manager.draft_of("another") is None and [held.id for held in manager.pinned()] == [one]
    finally:
        restore()


def test_cd2_a_draft_that_cannot_be_read_is_none(tmp_path):
    mod, _loaded, restore = _tt._load(tmp_path)
    try:
        path = tmp_path / "c.db"
        manager = mod.ConversationManager(path)
        one = manager.create_conversation(title="One").id
        assert manager.keep_draft(one, WORDS)
        for body in ("E:not json", 'E:{"text": "a"}', 'E:{"text": "a", "pasted": [[1]]}', "E:null"):
            conn = sqlite3.connect(path)
            conn.execute("UPDATE drafts SET body = ?", (body,))
            conn.commit()
            conn.close()
            assert manager.draft_of(one) is None, body
        assert manager.keep_draft(one, WORDS) and manager.draft_of(one)["text"] == WORDS
    finally:
        restore()


def test_cd3_nothing_is_kept_in_bulbe(tmp_path):
    from fastapi import HTTPException

    mod, _loaded, restore = _tt._load(tmp_path)
    try:
        manager = mod.ConversationManager(tmp_path / "c.db")
        one = manager.create_conversation(title="One").id
        routes, _schemas, restore_routes = _tt._routes(manager)
        # Undone before the window closes, which puts the real modules back.
        patch = pytest.MonkeyPatch()
        try:
            mode = types.ModuleType("opti_oignon.security_mode")
            mode.is_bulbe = lambda: False
            patch.setitem(sys.modules, "opti_oignon.security_mode", mode)
            package = sys.modules.get("opti_oignon")
            if package is not None:
                patch.setattr(package, "security_mode", mode, raising=False)
            body = routes.ConversationDraft(text=WORDS, pasted=[(0, 3)])

            def unreadable():
                raise RuntimeError("no mode")

            for bulbe in (lambda: True, unreadable):
                mode.is_bulbe = lambda: False
                assert routes.keep_draft(one, body) == {"kept": True}
                assert json.loads(json.dumps(routes.get_draft(one))) == {"text": WORDS, "pasted": [[0, 3]]}
                mode.is_bulbe = bulbe
                assert routes.get_draft(one)["text"] == "", "what an earlier day left is not shown"
                assert routes.keep_draft(one, body) == {"kept": False}
                assert _rows(tmp_path / "c.db") == [], "nor left behind"
            mode.is_bulbe = lambda: False
            with pytest.raises(HTTPException) as gone:
                routes.keep_draft("nobody", body)
            assert gone.value.status_code == 404
            refusal = type("EncryptionUnavailable", (RuntimeError,), {"__module__": "opti_oignon.encryption"})

            def refuse(_text):
                raise refusal("the key is locked")

            patch.setattr(mod, "_encrypt", refuse)
            with pytest.raises(HTTPException) as refused:
                routes.keep_draft(one, body)
            assert refused.value.status_code == 503 and _rows(tmp_path / "c.db") == []
            with pytest.raises(ValueError):
                routes.ConversationDraft(text="x" * 400_001)
        finally:
            patch.undo()
            restore_routes()
    finally:
        restore()


_DRIVER = r"""
const D = await import(process.env.OO_DRAFTS);
const sent = [], timers = new Map();
let n = 0, answers = [], stored = new Map(), reads = 0, slowRead = null;
const tick = () => new Promise((done) => setTimeout(done, 0));
const fire = async () => { const all = [...timers.values()]; timers.clear(); all.forEach((act) => act()); await tick(); };
const K = D.draftKeeper(
  (place, draft) => !place.startsWith('start:') && !draft.text.startsWith('/'),
  (place, draft) => { sent.push([place, draft.text]); return new Promise((ok, no) => answers.push({ ok, no })); },
  async (place) => { reads += 1; if (slowRead) await slowRead; return stored.get(place) ?? null; },
  (act) => { timers.set(++n, act); return n; }, (timer) => timers.delete(timer));
const draft = (text, pasted = []) => ({ text, pasted });
const same = (a, b, what) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${what}: ${JSON.stringify(a)} is not ${JSON.stringify(b)}`); };
const answer = async (ok = true) => { const one = answers.shift(); ok ? one.ok() : one.no(new Error('off')); await tick(); };

K.edit('a', draft('h')); K.edit('a', draft('he')); K.edit('a', draft('hel', [[0, 1]]));
same([K.held('a'), sent, timers.size], [draft('hel', [[0, 1]]), [], 1], 'held at once, one timer');
await fire(); same(sent, [['a', 'hel']], 'the words of that moment');
K.edit('a', draft('hello')); await fire();
same(sent.length, 1, 'one request at a time');
await answer(); same(sent.at(-1), ['a', 'hello'], 'the newer words go after');
await answer(false); same(sent.length, 2, 'a failure waits for the next edit or flush');
let done = K.flush(); await tick(); same(sent.length, 3, 'and goes again'); await answer(); same(await done, true, 'kept');
same(await K.flush(), true, 'nothing left');

K.edit('a', draft('hello you')); K.edit('a', draft('')); await tick();
same([sent.at(-1), timers.size, K.held('a')], [['a', ''], 0, null], 'what was sent is let go of at once');
stored.set('a', draft('hello')); const late = K.open('a'); await tick();
same(reads, 0, 'the server is asked once it was told');
stored.delete('a'); await answer(); same([await late, reads], [null, 1], 'and holds nothing');
K.edit('a', draft('x')); K.edit('a', draft('')); await tick(); stored.set('a', draft('x'));
const refused = K.open('a'); await answer(false); await tick(); await answer(false);
same(await refused, null, 'a draft sent and not let go of by the server is no draft'); same(reads, 1, 'nor asked for');
done = K.flush(); await tick(); await answer(); await done;

stored.set('b', draft('kept before', [[0, 4]])); same(await K.open('b'), draft('kept before', [[0, 4]]), 'it comes back');
same([await K.open('b'), reads], [draft('kept before', [[0, 4]]), 2], 'held then');
let free; slowRead = new Promise((ok) => (free = ok)); stored.set('c', draft('old'));
const opening = K.open('c'); await tick(); K.edit('c', draft('typed since')); free();
same((await opening).text, 'typed since', 'words typed meanwhile stay'); same(K.held('c').text, 'typed since', 'held');

const before = sent.length;
K.edit('start:home', draft('for a new chat')); await fire(); await answer();
same([sent.slice(before), K.held('start:home').text, (await K.open('start:home')).text], [[['c', 'typed since']], 'for a new chat', 'for a new chat'], 'a page that starts a chat');
same(await K.open('start:other'), null, 'its place is its own');
K.edit('c', draft('/gh auth secret')); await fire(); same([sent.at(-1), K.held('c').text], [['c', ''], '/gh auth secret'], 'a command is not kept');
await answer();
K.edit('d', draft('gone')); K.drop('d'); const many = sent.length; await fire(); same([K.held('d'), sent.length], [null, many], 'a chat that is no more');

slowRead = new Promise((ok) => (free = ok)); stored.set('e', draft('of the reader before'));
const other = K.open('e'); await tick(); K.edit('b', draft('b2')); K.forget(); free();
same([await other, K.held('e'), K.held('b'), K.held('start:home'), timers.size, await K.flush()], [null, null, null, null, 0, true], 'another reader finds nothing');
console.log('PASS keeper');
"""


def test_cd4_the_keeper_holds_at_once_and_hands_over_later():
    run_ts({"OO_DRAFTS": f"{_LIB}/chat/drafts.ts"}, _DRIVER, "keeper")


def _code(path):
    return re.sub(r"/\*.*?\*/|(?<!:)//[^\n]*|<!--.*?-->", "", read(path), flags=re.S)


def test_cd5_the_browser_holds_none_of_it():
    store, keeper = _code(f"{_LIB}/stores/chatDrafts.ts"), _code(f"{_LIB}/chat/drafts.ts")
    composer = _code(f"{_LIB}/components/chat/ChatInput.svelte")
    for name in ("localStorage", "sessionStorage", "indexedDB", "document.cookie", "caches."):
        assert name not in store + keeper + composer, name
    assert "(place, draft) => !place.startsWith(STARTS) && !looksLikeCommand(draft.text)" in store
    leaving = store.split("beforeSignOut({", 1)[1]
    assert "drafts.flush()" in leaving and "drafts.forget();" in leaving and "forEach(letFilesGo)" in leaving
    assert "$: place = home ? startsAt(from) : chat;" in composer
    assert "$: if (mounted && place !== shown) turnTo(place);" in composer
    assert "from={projectId}" in read(f"{_LIB}/components/projects/ProjectComposer.svelte")
    # Once the message is taken, before asking whether the page is still there: Home leaves as its message goes.
    sent = composer.split("async function handleSend()", 1)[1].split("let wasStreaming", 1)[0]
    assert sent.index("if (taken && at !== null) {") < sent.index("drafts.edit(at, { text: '', pasted: [] });") \
        < sent.index("if (!taken || gone) return;")
    typed = composer.split("async function handleInput", 1)[1].split("}", 1)[0]
    assert typed.index("trackEdit(event);") < typed.index("hold();")
    deleted = _code(f"{_LIB}/stores/conversations.ts").split("export async function deleteConv(", 1)[1]
    assert deleted.index("await api.deleteConversation(id);") < deleted.index("drafts.drop(id);")


def test_cd6_an_empty_field_keeps_its_height():
    field = read("frontend/src/lib/components/chat/ChatInput.svelte")
    turned = field[field.index("async function turnTo"):]
    turned = turned[:turned.index("\n\t}\n")]
    # Measured while empty, the field of Home cut the line that says what to write.
    assert "if (inputText) autoResize();" in turned and "textarea.style.height = '';" in turned, turned


def test_cd8_a_question_never_answered_is_back_in_its_chat(tmp_path, monkeypatch):
    import asyncio

    from opti_oignon import security_mode
    from opti_oignon.api import routes_chat, routes_conversations

    def unread():
        raise OSError("no mode")

    for mode, due in ((lambda: True, True), (lambda: False, False), (unread, True)):
        monkeypatch.setattr(security_mode, "is_bulbe", mode)
        assert (routes_chat._nothing_kept(), routes_conversations._nothing_kept()) == (due, due), "two rules"

    mod, _loaded, restore = _tt._load(tmp_path, opaque=True)
    try:
        manager = mod.ConversationManager(tmp_path / "c.db")
        monkeypatch.setattr(routes_chat, "conversation_manager", manager)
        bulbe = [False]
        monkeypatch.setattr(routes_chat, "_nothing_kept", lambda: bulbe[0])

        def turn(does, again=False, waiting=""):
            """A turn that ends as ``does`` says: what its chat's message field holds after it."""
            chat = manager.create_conversation(title="Chat").id
            if waiting:
                manager.keep_draft(chat, waiting)

            async def runs(_socket, conv_id, message, _request, turn):
                does(conv_id, message, turn)

            monkeypatch.setattr(routes_chat, "_stream_turn", runs)
            request = types.SimpleNamespace(pasted=[[4, 12]])
            try:
                asyncio.run(routes_chat._stream_response(object(), chat, WORDS, request, again=again))
            except RuntimeError:
                pass
            return manager.draft_of(chat)

        def left(_conv, _message, turn):
            turn.stop.set()

        def fails(*_rest):
            raise RuntimeError("no model")

        def stored(conv_id, message, turn):
            turn.results["stored_rows"] = [manager.add_message(conv_id, "user", message).id]

        def stored_unsaid(conv_id, message, _turn):
            manager.add_message(conv_id, "user", message)
            manager.add_message(conv_id, "assistant", "An answer.")

        back = {"text": WORDS, "pasted": [[4, 12]]}
        assert turn(left) == back and turn(fails) == back
        assert turn(stored) is None and turn(stored_unsaid) is None, "an answered question is asked again"
        assert turn(left, waiting="other words") == {"text": "other words", "pasted": []}
        assert turn(left, again=True) is None
        bulbe[0] = True
        assert turn(left) is None, "written down in Bulbe"
    finally:
        restore()
