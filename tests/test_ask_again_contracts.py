"""Contracts of an answer asked again, and of an answer that belongs to its chat.

  * AA1 -- an answer asked again replaces the last exchange only once a new one is stored: meanwhile every read shows
    the chat as if the exchange were gone, and nothing is deleted;
  * AA2 -- a model that fails, a Stop, or a process that ends leaves the exchange as it was;
  * AA3 -- the route settles before it says `done`, whatever way the turn ends, and never asks again the exchange
    before the one still being asked;
  * AA4 -- an answer shows in its own chat alone: another chat opened meanwhile gets neither its words nor its end,
    and the chat it belongs to shows the question again when it is opened again;
  * AA5 -- an answer asked again that fails or is stopped puts the earlier one back on screen, and keeps what was
    written of the new one;
  * AA6 -- the page: the thread, Stop and the composer are the open chat's, and a message that cannot go yet stays
    in the composer;
  * AA7 -- the thread follows what is written at its foot, whatever it is, until the reader goes up;
  * AA8 -- a question the server did not store is sent again as it was, and never the exchange before it;
  * AA9 -- what is on screen is what the server holds and what it does not, once each, and nothing of it is left to
    another reader.
"""
import asyncio
import html
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_navigation_contracts as _nav  # noqa: E402
import test_user_turn_contracts as _ut  # noqa: E402
from _frontend import run_ts, ssr  # noqa: E402

BUDGET_S = {
    "test_aa1_the_exchange_is_replaced_once_a_new_one_is_stored": 2.0,
    "test_aa2_nothing_is_lost_when_no_answer_comes": 2.0,
    "test_aa2b_another_turns_answer_replaces_nothing": 2.0,
    "test_aa2c_the_rows_the_turn_wrote_replace_the_exchange_whatever_they_say": 2.0,
    "test_aa3_the_route_settles_whatever_the_end": 3.0,
    "test_aa4_an_answer_shows_in_its_own_chat": 2.0,
    "test_aa5_the_earlier_answer_comes_back": 2.0,
    "test_aa6_the_page_is_the_open_chats": 2.0,
    "test_aa8_a_question_not_stored_is_sent_again": 2.0,
    "test_aa9_each_turn_is_shown_once_and_to_its_reader": 2.0,
    "test_aa7_the_thread_follows_until_the_reader_goes_up": 2.0,
}

_SRC = "frontend/src"
_LIB = f"{_SRC}/lib"
_CHAT = f"{_SRC}/routes/(app)/(use)/chat/[id]/+page.svelte"


def _store(tmp_path, *turns):
    from opti_oignon.conversation import ConversationManager
    store = ConversationManager(tmp_path / "c.db", publish_to_sync=False)
    conv = store.create_conversation("T").id
    for role, text in turns:
        store.add_message(conv, role, text, origin="typed" if role == "user" else "assistant")
    return store, conv


def _reads(store, conv):
    """Every read of a chat's turns, which must agree."""
    seen = [[m.content for m in store.get_messages(conv)], [m["content"] for m in store.get_context_messages(conv)],
            [m["content"] for m in store.get_mirror_messages(conv)],
            [m["content"] for m in store.get_labelled_context_messages(conv)],
            [m.content for m in store.get_conversation(conv).messages]]
    assert all(one == seen[0] for one in seen), seen
    return seen[0]


_TALK = (("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2"))


def test_aa1_the_exchange_is_replaced_once_a_new_one_is_stored(tmp_path):
    store, conv = _store(tmp_path, *_TALK)
    other = store.create_conversation("O").id
    store.add_message(other, "user", "o1", origin="typed")
    assert store.set_aside_last_turn(conv) and store.is_aside(conv) and not store.is_aside(other)
    assert _reads(store, conv) == ["q1", "a1"] and _reads(store, other) == ["o1"]
    assert not store.set_aside_last_turn(conv), "never the exchange before it"
    new = [store.add_message(conv, "user", "q2", origin="typed").id,
           store.add_message(conv, "assistant", "a2 again", origin="assistant").id]
    assert _reads(store, conv) == ["q1", "a1", "q2", "a2 again"]
    assert store.settle_aside(conv, new) is True and not store.is_aside(conv)
    assert _reads(store, conv) == ["q1", "a1", "q2", "a2 again"] and store.settle_aside(conv) is False
    fresh = type(store)(tmp_path / "c.db", publish_to_sync=False)
    assert _reads(fresh, conv) == ["q1", "a1", "q2", "a2 again"], "deleted for good"
    empty = store.create_conversation("E").id
    assert not store.set_aside_last_turn(empty) and not store.is_aside(empty)


def test_aa2_nothing_is_lost_when_no_answer_comes(tmp_path):
    store, conv = _store(tmp_path, *_TALK)
    assert store.set_aside_last_turn(conv)
    left = type(store)(tmp_path / "c.db", publish_to_sync=False)
    assert _reads(left, conv) == ["q1", "a1", "q2", "a2"], "a process that ends here has deleted nothing"
    assert store.settle_aside(conv) is False
    assert _reads(store, conv) == ["q1", "a1", "q2", "a2"]
    store.add_message(conv, "user", "q3", origin="typed")
    assert store.set_aside_last_turn(conv) and _reads(store, conv) == ["q1", "a1", "q2", "a2"], "a question left alone"
    store.settle_aside(conv)
    assert _reads(store, conv)[-1] == "q3"


def test_aa2b_another_turns_answer_replaces_nothing(tmp_path):
    store, conv = _store(tmp_path, *_TALK)
    counted = store.get_token_count(conv)
    assert store.set_aside_last_turn(conv)
    assert len(store._provenance_of(conv)) == 2 and store.get_token_count(conv) < counted, "hidden from these reads too"
    store.add_message(conv, "user", "q3", origin="typed")
    store.add_message(conv, "assistant", "a3", origin="assistant")
    assert store.settle_aside(conv) is False
    assert _reads(store, conv) == ["q1", "a1", "q2", "a2", "q3", "a3"], "another tab's turn is not the new answer"
    assert store.set_aside_last_turn(conv)
    asked = store.add_message(conv, "user", "q3", origin="typed").id
    assert store.settle_aside(conv, [asked]) is False
    assert _reads(store, conv)[4:] == ["q3", "a3", "q3"], "asked, not answered"


def test_aa2c_the_rows_the_turn_wrote_replace_the_exchange_whatever_they_say(tmp_path, monkeypatch):
    """The content column is another text at each write when it is encrypted, and a plugin may reword a question."""
    import importlib
    conversation, executor = (importlib.import_module(f"opti_oignon.{name}") for name in ("conversation", "executor"))
    writes = iter(range(100))
    monkeypatch.setattr(conversation, "_encrypt", lambda text: f"{next(writes)}|{text}")
    monkeypatch.setattr(conversation, "_decrypt", lambda text: text.split("|", 1)[-1])
    store, conv = _store(tmp_path, *_TALK)
    for question in ("q2", "q2, reworded"):
        assert store.set_aside_last_turn(conv)
        results = {}
        executor.note_stored(results, store.add_message(conv, "user", question, origin="typed"),
                             store.add_message(conv, "assistant", "a2 again", origin="assistant"))
        assert store.settle_aside(conv, results["stored_rows"]) is True
        assert _reads(store, conv) == ["q1", "a1", question, "a2 again"]
    executor.note_stored(results := {}, None, store.add_message(conv, "assistant", "alone", origin="assistant"))
    assert results == {}, "a question that was not written replaces nothing"
    source = {name: _nav.read(f"opti_oignon/{name}.py") for name in ("executor", "agentic_executor", "chat_coding_agent")}
    for name, count in (("executor", 2), ("agentic_executor", 1), ("chat_coding_agent", 1)):
        told = len(re.findall(r"note_stored\((?:_run_results|turn\.results), _?asked, _?said\)|for message in \(asked, said\)", source[name]))
        assert told == count, f"{name}: every save tells its rows"


def _again(store, conv, stream, waits=2):
    world, restore = _ut._world(store)
    try:
        rc = world.rc
        rc.CONVERSATION_AVAILABLE, rc.conversation_manager = True, store
        rc._RETRY_WAITS, rc._RETRY_WAIT_S = waits, 0.01
        if stream:
            rc._stream_turn = lambda *given: stream(rc, *given)
        ws = _ut._Socket({"conversation_id": conv})
        asyncio.run(rc.chat_retry(ws))
        return ws.sent
    finally:
        restore()


def test_aa3_the_route_settles_whatever_the_end(tmp_path):
    store, conv = _store(tmp_path, *_TALK)
    during = []

    async def fails(rc, socket, conversation, message, request, turn):
        during.append((_reads(store, conv), message, turn.again))
        raise RuntimeError("the engine is down")

    sent = _again(store, conv, fails)
    assert during == [(["q1", "a1"], "q2", True)] and "engine is down" in json.dumps(sent), sent
    assert _reads(store, conv) == ["q1", "a1", "q2", "a2"] and not store.is_aside(conv)

    seen = []

    async def answers(rc, socket, conversation, message, request, turn):
        turn.results["stored_rows"] = [store.add_message(conv, "user", message, origin="typed").id,
                                       store.add_message(conv, "assistant", "a2 again", origin="assistant").id]
        done = {}
        await rc._settle_retry(turn, done)
        assert done == {"replaced": True}, "done says the exchange was replaced"
        seen.append((store.is_aside(conv), _reads(store, conv)))

    async def leaves(rc, socket, conversation, message, request, turn):
        turn.results["stored_rows"] = [store.add_message(conv, "user", message, origin="typed").id,
                                       store.add_message(conv, "assistant", "a2 unread", origin="assistant").id]

    _again(store, conv, leaves)
    assert _reads(store, conv) == ["q1", "a1", "q2", "a2 unread"], "a client gone before done"
    _again(store, conv, answers)
    assert seen == [(False, ["q1", "a1", "q2", "a2 again"])], seen
    assert store.set_aside_last_turn(conv)
    sent = _again(store, conv, answers)
    assert len(seen) == 1 and "already being written again" in json.dumps(sent), sent
    assert store.is_aside(conv) and _reads(store, conv) == ["q1", "a1"], "the one before it is left alone"
    source = _nav.read("opti_oignon/api/routes_chat.py")
    assert source.count("    await _settle_retry(turn, done_metadata)\n    _refine_title(conversation_id)\n") == 2 == source.count('websocket, "done"')


# The real stores over a server held in the page: its sockets are answered by hand.
_STORY = r"""
<script context="module">
	import { get } from 'svelte/store';
	import * as C from '$lib/stores/conversations';
	import * as T from '$lib/stores/chat';
	import { selectedModel } from '$lib/stores/chatOptions';
	import { toasts } from '$lib/stores/notifications';
	import { dropAll } from '$lib/stores/signOut';

	const chats = { a: [], b: [] }, sockets = [], cancelled = [];
	let next = 0;
	const row = (role, content) => ({ id: ++next, role, content, timestamp: '', model: null, token_estimate: 0 });
	const answer = (value) => new Response(JSON.stringify(value), { status: 200, headers: { 'Content-Type': 'application/json' } });
	async function server(url, options = {}) {
		const path = String(url).split('?')[0];
		const read = path.match(/conversations\/(\w+)\/messages/);
		if (read) return answer(chats[read[1]]);
		if (path.endsWith('/chat/cancel')) { cancelled.push(JSON.parse(options.body).conversation_id); return answer({}); }
		if (path.endsWith('/conversations')) return answer([{ id: 'a', title: 'Leeks' }, { id: 'b', title: 'Pears' }]);
		return answer(path.endsWith('/presets') ? [] : {});
	}
	class Socket {
		static OPEN = 1;
		constructor(url) { this.url = url; this.readyState = 1; this.sent = []; sockets.push(this); setTimeout(() => this.onopen?.({}), 0); }
		send(data) { this.sent.push(JSON.parse(data)); }
		close() { this.readyState = 3; this.onclose?.({ code: 1000 }); }
		say(type, content = '', metadata = {}) { this.onmessage?.({ data: JSON.stringify({ type, content, metadata }) }); }
	}
	const turn = (ms = 5) => new Promise((yes) => setTimeout(yes, ms));
	const seen = () => get(C.messages).map((one) => one.content + (one.stopped ? '!' : ''));
	const last = () => sockets.at(-1);
	async function story() {
		const out = {}, before = [globalThis.fetch, globalThis.window, globalThis.WebSocket];
		globalThis.fetch = server; globalThis.WebSocket = Socket;
		globalThis.window = { location: { origin: 'http://here', host: 'here', protocol: 'http:', pathname: '/chat/b' } };
		try {
			chats.a = [row('user', 'q0'), row('assistant', 'a0')]; chats.b = [row('user', 'other')];
			await C.loadConversations();
			await C.selectConversation('a');
			await T.sendMessage('a', 'q1'); await turn();
			last().say('token', 'half ');
			out.here = [seen(), get(T.streamingConversation)];
			await C.selectConversation('b');
			out.there = seen();
			await C.selectConversation('a');
			out.back = seen();
			await C.selectConversation('b');
			void T.cancelCurrentGeneration('b'); await turn();
			out.stop = [...cancelled];
			last().say('done', 'half ', { cancelled: true }); await turn();
			out.cut = [seen(), get(T.isStreaming)];
			await C.selectConversation('a');
			out.kept = seen();
			// Saved by the server: said elsewhere, shown once.
			await T.sendMessage('a', 'q2'); await turn();
			await C.selectConversation('b');
			chats.a.push(row('user', 'q2'), row('assistant', 'a2'));
			await C.selectConversation('a');
			out.saving = seen();
			await C.selectConversation('b');
			last().say('done', 'a2'); await turn();
			out.said = [seen(), get(toasts).filter((one) => one.message === 'The answer in "Leeks" is ready').length];
			await C.selectConversation('a');
			out.saved = seen();
			// Asked again, and it fails: the earlier answer is back, what was written of the new one is kept.
			selectedModel.set('big');
			await T.retryLastMessage('a'); await turn();
			out.model = last().sent[0].model;
			out.asking = seen();
			last().say('token', 'new half'); last().say('error', 'down'); await turn();
			out.failed = seen();
			await C.selectConversation('a');
			out.again = seen();
			// Asked again, and stopped before a word.
			await C.selectConversation('b'); await C.selectConversation('a');
			C.holdUnsaved('a', []); await C.selectConversation('a');
			await T.retryLastMessage('a'); await turn();
			last().say('done', '', { cancelled: true }); await turn();
			out.empty = seen();
			// Asked again, and answered.
			await T.retryLastMessage('a'); await turn();
			chats.a = [...chats.a.slice(0, 2), row('user', 'q2'), row('assistant', 'a2 again')];
			last().say('done', 'a2 again'); await turn();
			out.answered = seen();
			selectedModel.set(null);
			await T.retryLastMessage('a'); await turn();
			out.none = 'model' in last().sent[0];
			last().say('error', 'down'); await turn();
			dropAll();
			out.left = [seen().length, get(C.conversations).length, get(C.activeConversationId)];
		} catch (error) {
			out.error = String(error?.stack ?? error);
		} finally {
			// The stores are the session's: no chat of this story is left open for the suites after.
			C.conversations.set([]); C.activeConversationId.set(null);
			[globalThis.fetch, globalThis.window, globalThis.WebSocket] = before;
		}
		globalThis.__ooAskStory = out;
	}
</script>
<script>
	export let go = false;
	if (go) { globalThis.__ooAskStory = null; void story(); }
</script>
<pre>{JSON.stringify(globalThis.__ooAskStory)}</pre>
"""
_TOLD = {}


def _told():
    if not _TOLD:
        path = f"{_LIB}/components/chat/__contract_ask_story.svelte"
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


def test_aa4_an_answer_shows_in_its_own_chat():
    out = _told()
    assert out["here"] == [["q0", "a0", "q1"], "a"] and out["there"] == ["other"], out
    assert out["back"] == ["q0", "a0", "q1"], "the question being answered is shown again"
    assert out["stop"] == ["a"], "Stop stops the reply being written, whatever chat is open"
    assert out["cut"] == [["other"], False] and out["kept"] == ["q0", "a0", "q1", "half !"], out
    assert out["saving"] == ["q0", "a0", "q2", "a2"] == out["saved"], "once, saved or not"
    assert out["said"] == [["other"], 1], out["said"]
    assert out["left"] == [0, 0, None], "nothing of one reader stays for the next"


def test_aa5_the_earlier_answer_comes_back():
    out = _told()
    assert out["asking"] == ["q0", "a0", "q2"] and out["failed"] == ["q0", "a0", "q2", "a2", "new half"] == out["again"], out
    assert out["empty"] == ["q0", "a0", "q2", "a2"] and out["answered"] == ["q0", "a0", "q2", "a2 again"], out
    assert out["model"] == "big" and out["none"] is False, "the model chosen answers, or the one that did before"


def test_aa6_the_page_is_the_open_chats():
    page = _nav._code(_CHAT)
    assert "$: writing = $isStreaming && $streamingConversation === convId;" in page
    assert "$: elsewhere = $isStreaming && !writing;" in page
    assert "<ChatInput isStreaming={writing} waiting={elsewhere} submit={handleSend}" in page
    markup = page.split('<div class="h-full', 1)[1]
    loose = [line.strip() for line in markup.splitlines() if "$isStreaming" in line and "isRetrying={$isStreaming}" not in line]
    assert loose == [], f"another chat's reply drawn here: {loose}"
    assert re.search(r'\{#if elsewhere && \$streamingConversation\}\s*<p[^>]*>\s*A reply is being written in <a href="/chat/', markup)


_BEGIN, _END = _STORY.split("			chats.a = [row(", 1)[0], _STORY.split("		} catch (error) {", 1)[1]
_STORY_2 = (_BEGIN + r"""			const end = async (content, meta = {}) => { last().say('done', content, meta); await turn(); };
			const open = async (id) => { await C.selectConversation(id); };
			chats.a = [row('user', 'q0'), row('assistant', 'a0')]; chats.b = [row('user', 'other')];
			await C.loadConversations(); await open('a');
			// Stopped, so never stored: asked again, it is sent again.
			await T.sendMessage('a', 'q1', { think: false }); await turn();
			last().say('token', 'half'); await end('half', { cancelled: true });
			out.cut = seen();
			selectedModel.set('big');
			await T.retryLastMessage('a'); await turn();
			out.resent = [last().url.split('/').at(-1), last().sent[0].message, last().sent[0].model, last().sent[0].think, seen()];
			await end('', { cancelled: true });
			out.back = seen();
			await open('b'); await open('a');
			out.reopened = seen();
			await T.retryLastMessage('a'); await turn();
			last().say('error', 'down'); await turn();
			out.down = seen();
			const ready = () => get(toasts).filter((one) => one.message.includes('is ready')).length, said = ready();
			// Kept after an error, then asked again and stopped before a word: still not stored, still sent again.
			await T.retryLastMessage('a'); await turn();
			last().say('token', 'part'); last().say('error', 'down'); await turn();
			await T.retryLastMessage('a'); await turn();
			await end('', { cancelled: true });
			out.kept = [seen(), ready() > said];
			const before = sockets.length;
			await Promise.all([T.retryLastMessage('a'), T.retryLastMessage('a')]); await turn();
			out.once = [sockets.length - before, last().url.split('/').at(-1)];
			chats.a.push(row('user', 'q1'), row('assistant', 'a1'));
			await end('a1');
			out.answered = seen();
			await T.retryLastMessage('a'); await turn();
			out.stored = last().url.split('/').at(-1);
			// Stopped once the new answer was stored: it is the server's, shown once.
			chats.a = [...chats.a.slice(0, 2), row('user', 'q1'), row('assistant', 'a1 new')];
			last().say('token', 'a1 new'); await end('a1 new', { cancelled: true, replaced: true });
			out.late = seen();
			await open('b'); await open('a');
			out.lateAgain = seen();
			// The connection was lost once the server had stored the turn: the server's own is asked again.
			await T.sendMessage('a', 'q2'); await turn();
			chats.a.push(row('user', 'q2'), row('assistant', 'a2'));
			last().say('error', 'lost'); await turn();
			await T.retryLastMessage('a'); await turn();
			out.lost = [last().url.split('/').at(-1), seen()];
			last().say('error', 'down'); await turn();
			// Opened again between the store and the end.
			await T.sendMessage('a', 'q3'); await turn();
			chats.a.push(row('user', 'q3'), row('assistant', 'a3'));
			await open('b'); await open('a');
			await end('a3'); await turn();
			out.between = seen().slice(-3);
			// The same words asked twice, the second stopped.
			await T.sendMessage('a', 'q3'); await turn();
			last().say('token', 'cut'); await end('cut', { cancelled: true });
			await open('b'); await open('a');
			out.same = seen().slice(-4);
			// Another reader signs in while a reply is written.
			await T.sendMessage('a', 'mine'); await turn();
			last().say('token', 'private');
			dropAll();
			out.left = [seen(), get(T.isStreaming), get(T.streamingContent), last().readyState];
		} catch (error) {""" + _END).replace("__ooAskStory", "__ooAgainStory")
_TOLD_2 = {}


def _told_again():
    if not _TOLD_2:
        path = f"{_LIB}/components/chat/__contract_again_story.svelte"
        ssr().plant(path, _STORY_2)
        ssr().render(path, {"go": True})
        out = None
        for _ in range(100):
            out = json.loads(html.unescape(re.search(r"<pre>(.*?)</pre>", ssr().render(path, {}).html, re.S).group(1)))
            if out is not None:
                break
            time.sleep(0.05)
        _TOLD_2.update(out or {"error": "the story never ended"})
    assert "error" not in _TOLD_2, _TOLD_2["error"]
    return _TOLD_2


def test_aa8_a_question_not_stored_is_sent_again():
    out = _told_again()
    assert out["cut"] == ["q0", "a0", "q1", "half!"], out
    assert out["resent"] == ["stream", "q1", "big", False, ["q0", "a0", "q1"]], out["resent"]
    assert out["back"] == ["q0", "a0", "q1", "half!"] == out["reopened"] == out["down"], out
    assert out["kept"] == [["q0", "a0", "q1", "part"], False], out["kept"]
    assert out["once"] == [1, "stream"], "one press, one question, and it is still the one not stored"
    assert out["answered"] == ["q0", "a0", "q1", "a1"] and out["stored"] == "retry", out
    assert out["lost"] == ["retry", ["q0", "a0", "q1", "a1 new", "q2"]], out["lost"]


def test_aa9_each_turn_is_shown_once_and_to_its_reader():
    out = _told_again()
    assert out["late"] == ["q0", "a0", "q1", "a1 new"] == out["lateAgain"], out
    assert out["between"] == ["a2", "q3", "a3"], out["between"]
    assert out["same"] == ["q3", "a3", "q3", "cut!"], out["same"]
    assert out["left"] == [[], False, "", 3], out["left"]


def test_aa7_the_thread_follows_until_the_reader_goes_up():
    said = run_ts({"OO_FOLLOW": f"{_LIB}/chat/follow.ts"}, """
const F = await import(process.env.OO_FOLLOW);
const at = (scrollTop, scrollHeight) => ({ scrollTop, scrollHeight, clientHeight: 500 });
console.log(JSON.stringify({ foot: F.follows(false, 0, at(450, 1000)), faster: F.follows(true, 500, at(520, 1800)),
	up: F.follows(true, 500, at(480, 1100)), still: F.follows(false, 480, at(600, 1800)),
	back: F.follows(false, 1200, at(1290, 1800)), below: F.below(at(100, 1000)) }));
console.log('PASS AA7');
""", "AA7")
    out = json.loads(said.splitlines()[0])
    assert out == {"foot": True, "faster": True, "up": False, "still": False, "back": True, "below": 400}, out
    page = _nav._code(_CHAT)
    assert "shouldAutoScroll = follows(shouldAutoScroll, lastTop, messagesContainer);" in page
    assert re.search(r"new ResizeObserver\(\(\) => \{\s*if \(shouldAutoScroll\) messagesContainer\.scrollTop = "
                     r"messagesContainer\.scrollHeight;", page), "what grows is followed, words or not"
    assert "sizes.observe(thread);" in page and "sizes.observe(messagesContainer);" in page
    inner = page.split("<div bind:this={thread}>", 1)[1]
    assert re.match(r"\s*<ErrorBoundary.*?</ErrorBoundary>\s*<div bind:this=\{bottomSentinel\} />\s*</div>", inner, re.S), (
        "the whole thread is measured")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
