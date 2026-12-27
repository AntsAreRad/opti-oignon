#!/usr/bin/env python3
"""Contracts for Home, "Today": the page the app opens on, whose composer starts a chat.

  * HM1 -- THE ROOT IS HOME'S (supersedes NV5 of tests/test_navigation_contracts.py, its other assertions kept): ``/``
    is the Use space's own page, in the shell, with no redirect; the old pages still redirect in ``load``; login and
    register land on ``/``.
  * HM2 -- HOME ASKS THROUGH THE STORES: the page and its components call no ``fetch`` and no ``lib/api`` module; the
    conversations are the sidebar's own list, which Home never asks for again.
  * HM3 -- A CHAT IS CREATED ONLY BY A MESSAGE: Home's submit is the one caller of ``createNewConversation``; New chat
    in the sidebar, its shortcut and the palette's command share ``lib/nav/newChat.ts``, which goes to Home, asks the
    composer to take the focus, and creates nothing.
  * HM4 -- THE MESSAGE IS SENT ONCE, WITH ITS OPTIONS: held for one conversation, taken once and by that one alone;
    carried over a reload by the session's storage, from which it is gone once taken; dropped after ten minutes;
    held in memory when the storage refuses it; a stored value of another shape is nothing.
  * HM5 -- THE TILES SAY WHAT IS SERVED: the newest chat that has a message, the newest project, three pinned notes
    at most, each a link; no tile for nothing; no field the server does not serve.
  * HM6 -- NOTHING WRITTEN IS LOST: the composer empties only when its message was taken; Home answers false when the
    conversation could not be created, and holds the message before it leaves the page.
  * HM7 -- THE CHAT SENDS IT WHEN IT CAN: once the conversation is the one on screen, its messages read, and no
    reply being written; Home's Send waits for a reply being written elsewhere, and says so.
  * HM9 -- A SLOW CHAT DRAWS NOTHING IN ANOTHER: messages that come back after another chat was opened are let go.
  * HM8 -- THE PAGE: a heading, the date, one composer named "Start chat" with no context gauge, the model and the
    preset, no benchmark or health card, no componion; the CHANGELOG says it.

Local-only (the public distribution ships no tests). The modules run under Node, the page through the server renderer.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_chat_surface_contracts as _cm  # noqa: E402
import test_navigation_contracts as _nav  # noqa: E402
from _frontend import files, read, run_ts, ssr  # noqa: E402
from _isolation import REPO  # noqa: E402

BUDGET_S = {
    "test_hm1_the_root_is_homes": 3.0,
    "test_hm2_home_asks_through_the_stores": 2.0,
    "test_hm3_a_chat_is_created_only_by_a_message": 3.0,
    "test_hm4_the_message_is_sent_once_with_its_options": 6.0,
    "test_hm5_the_tiles_say_what_is_served": 6.0,
    "test_hm6_nothing_written_is_lost": 2.0,
    "test_hm7_the_chat_sends_it_when_it_can": 2.0,
    "test_hm8_the_page": 10.0,
    "test_hm9_a_slow_chat_draws_nothing_in_another": 2.0,
}

_SRC = "frontend/src"
_ROUTES = f"{_SRC}/routes"
_HOME = f"{_ROUTES}/(app)/(use)/+page.svelte"
_TILES = f"{_SRC}/lib/components/home/ResumeTiles.svelte"
_COMPOSER = f"{_SRC}/lib/components/chat/ChatInput.svelte"
_CHAT = f"{_ROUTES}/(app)/(use)/chat/[id]/+page.svelte"
_NEW_CHAT = f"{_SRC}/lib/nav/newChat.ts"

_DRIVER = r"""
const P = await import(process.env.OO_PENDING);
const R = await import(process.env.OO_RESUME);
const clause = process.argv[2];
let out;
if (clause === 'pending') {
  let now = 1000;
  const disk = new Map();
  const store = { getItem: (k) => disk.get(k) ?? null, setItem: (k, v) => disk.set(k, v), removeItem: (k) => disk.delete(k) };
  const open = (s = store) => P.pendingSlot(() => s, () => now);
  const options = { web_search: true, model: 'm', images: ['aa'], pasted: [[0, 2]], documents: [{ filename: 'a', content: 'b' }] };
  out = {};
  let slot = open();
  slot.hold('c1', 'Hello', options);
  out.kept = disk.size;
  out.other = slot.take('c2');
  out.first = slot.take('c1');
  out.second = slot.take('c1');
  out.gone = disk.size;
  slot.hold('c1', 'Hello', options);
  slot = open();
  out.reloaded = slot.take('c1');
  out.reloadedTwice = open().take('c1');
  slot.hold('c1', 'Hello', options);
  now += P.PENDING_MS;
  out.atTheLimit = slot.take('c1') !== null;
  slot.hold('c1', 'Hello', options);
  now += P.PENDING_MS + 1;
  out.old = [open().take('c1'), slot.take('c1'), disk.size];
  const full = { ...store, setItem: () => { throw new Error('QuotaExceededError'); } };
  slot = open(full);
  slot.hold('c1', 'Hello', options);
  out.full = slot.take('c1')?.text ?? null;
  slot = P.pendingSlot(() => { throw new Error('SecurityError'); }, () => now);
  slot.hold('c1', 'Hello', options);
  out.refused = slot.take('c1')?.text ?? null;
  out.wrong = ['', 'x', 'null', '[]', '{"conversationId":"c1"}', '{"conversationId":"c1","text":1,"options":{},"at":1}'].map((v) => {
    disk.set(P.PENDING_KEY, v);
    return open().take('c1');
  });
  slot = open(full);
  disk.set(P.PENDING_KEY, JSON.stringify({ conversationId: 'c1', text: 'Before', options: {}, at: now }));
  slot.hold('c2', 'After', {});
  const held = (at) => { disk.set(P.PENDING_KEY, JSON.stringify({ conversationId: 'c1', text: 'Left', options: {}, at })); return open(); };
  held(now).drop(true); out.dropped = [disk.size];
  held(now - P.PENDING_MS - 1).drop(true); out.dropped.push(disk.size);
  held(now + 5000).drop(true); out.dropped.push(disk.size);
  held(now).drop(); out.dropped.push(disk.size);
  disk.set(P.PENDING_KEY, JSON.stringify({ conversationId: 'c1', text: 'Before', options: {}, at: now }));
  slot = open(full);
  slot.hold('c2', 'After', {});
  out.replaced = [slot.take('c2')?.text, open().take('c1')];
} else {
  const { chats, projects, notes } = JSON.parse(process.env.OO_INPUT);
  const tiles = (c, p, n) => R.resumeTiles(c, p, n, (item) => 'at ' + item.updated_at);
  out = { all: tiles(chats, projects, notes), none: tiles([], [], []), unpinned: tiles([], [], [{ id: 'n', title: 'x', pinned: false }]),
    empty: tiles([{ id: 'c9', title: 'Nothing said', updated_at: '2026-01-09', message_count: 0 }], [], []),
    date: R.dateLine(new Date(2026, 0, 5)) };
}
console.log('RESULT ' + JSON.stringify(out));
console.log('PASS ' + clause);
"""


def _node(clause, data=None):
    out = run_ts({"OO_PENDING": f"{_SRC}/lib/chat/pending.ts", "OO_RESUME": f"{_SRC}/lib/home/resume.ts"}, _DRIVER,
                 clause, env={"OO_INPUT": json.dumps(data)})
    return json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])


def test_hm1_the_root_is_homes():
    problems = _nav._old_page_problems()
    assert not problems, "\n".join(problems)
    pages = sorted(str(p.relative_to(REPO / _ROUTES)) for p in (REPO / _ROUTES).rglob("+page.*")
                   if all(part.startswith("(") for part in p.relative_to(REPO / _ROUTES).parts[:-1]))
    assert pages == ["(app)/(use)/+page.svelte"], f"one page answers /, in the shell: {pages}"
    assert not re.search(r"\bredirect\(", _nav._code(_HOME))
    for name in ("login", "register"):
        landed = re.findall(r"goto\('([^']*)'\)", read(f"{_ROUTES}/{name}/+page.svelte"))
        assert "/" in landed and "/chat" not in landed, (name, landed)


def test_hm2_home_asks_through_the_stores():
    for path in (_HOME, _TILES, f"{_SRC}/lib/home/resume.ts"):
        code = _nav._code(path)
        assert not re.search(r"(?<![\w.])fetch\(", code), path
        asked = [m for m in re.findall(r"import\s+(?!type\b)[^;]*?from\s*'([^']+)'", code) if "/api/" in m]
        assert not asked, (path, asked)
    assert "loadConversations" not in _nav._code(_HOME), "the sidebar reads the list; Home shares it"
    assert "$conversations" in _nav._code(_HOME)


def test_hm3_a_chat_is_created_only_by_a_message():
    callers = [p for p in files((".svelte", ".ts")) if re.search(r"\bcreateNewConversation\(", _nav._code(p))]
    assert callers == [f"{_SRC}/lib/stores/conversations.ts", _HOME] or sorted(callers) == sorted(
        [f"{_SRC}/lib/stores/conversations.ts", _HOME]), callers
    start = _cm._function_body(_nav._script(_HOME), "start")
    assert "createNewConversation()" in start and _nav._code(_HOME).count("createNewConversation(") == 1
    body = _cm._function_body(_nav._code(_NEW_CHAT), "newChat")
    assert re.search(r"await goto\(spaceHome\('use', DESTINATIONS\)\)", body), body
    assert body.index("goto(") < body.index("dispatchEvent(new CustomEvent(FOCUS_COMPOSER))"), "then the focus"
    assert "addEventListener(FOCUS_COMPOSER, takeFocus)" in _nav._code(_COMPOSER)
    for path in (f"{_SRC}/lib/components/layout/Sidebar.svelte", f"{_SRC}/lib/palette/run.ts"):
        assert _nav._imports_name(path, "newChat", _NEW_CHAT), f"{path} goes through newChat"
        assert re.search(r"\bnewChat\(\)", _nav._code(path)), path
    sidebar = read(f"{_SRC}/lib/components/layout/Sidebar.svelte")
    assert len(re.findall(r"on:click=\{startChat\}", sidebar)) == 2, "the rail's button and the open sidebar's"


def test_hm4_the_message_is_sent_once_with_its_options():
    out = _node("pending")
    options = {"web_search": True, "model": "m", "images": ["aa"], "pasted": [[0, 2]],
               "documents": [{"filename": "a", "content": "b"}]}
    want = {"conversationId": "c1", "text": "Hello", "options": options, "at": 1000}
    assert (out["kept"], out["other"], out["first"], out["second"], out["gone"]) == (1, None, want, None, 0), out
    assert (out["reloaded"], out["reloadedTwice"]) == (want, None), out
    assert out["atTheLimit"] is True and out["old"] == [None, None, 0], out
    assert (out["full"], out["refused"]) == ("Hello", "Hello"), "held in memory when the storage refuses"
    assert out["wrong"] == [None] * 6, out["wrong"]
    assert out["replaced"] == ["After", None], "an earlier message leaves the storage with the next one"
    assert out["dropped"] == [1, 0, 0, 0], "one too old goes at the next start, any at logout"
    store = _nav._code(f"{_SRC}/lib/stores/pendingMessage.ts")
    assert "slot.drop(true);" in store
    assert "dropMessage();" in _cm._function_body(_nav._code(f"{_SRC}/lib/stores/auth.ts"), "doLogout")
    assert "sessionStorage" in store and "localStorage" not in store, "the tab's own storage, never the browser's"


def test_hm5_the_tiles_say_what_is_served():
    data = {"chats": [{"id": "c1", "title": "Old", "updated_at": "2026-01-01", "message_count": 2},
                      {"id": "c 2", "title": " ", "updated_at": "2026-01-03", "message_count": 1},
                      {"id": "c3", "title": "Empty", "updated_at": "2026-01-04", "message_count": 0}],
            "projects": [{"id": "p1", "name": "Hall", "updated_at": "2026-01-02"}, {"id": "p2", "name": "Older", "updated_at": ""}],
            "notes": [{"id": f"n{n}", "title": f"Note {n}", "pinned": n != 1} for n in range(6)]}
    out = _node("tiles", data)
    assert [tile["id"] for tile in out["all"]] == ["chat", "project", "notes"], out["all"]
    chat, project, notes = (tile["links"] for tile in out["all"])
    assert chat == [{"id": "c 2", "label": "Untitled chat", "href": "/chat/c%202", "when": "at 2026-01-03"}], chat
    assert project == [{"id": "p1", "label": "Hall", "href": "/projects/p1", "when": "at 2026-01-02"}], project
    assert [n["label"] for n in notes] == ["Note 0", "Note 2", "Note 3"] and [n["href"] for n in notes] == ["/notes/n0", "/notes/n2", "/notes/n3"]
    assert out["none"] == out["unpinned"] == out["empty"] == [], out
    assert out["date"] == "Monday 5 January" or out["date"] == "Monday, 5 January", out["date"]
    types = read(f"{_SRC}/lib/types.ts") + read(f"{_SRC}/lib/api/notes.ts")
    used = set(re.findall(r"\b(?:item|chat|project|note)\.(\w+)", _nav._code(f"{_SRC}/lib/home/resume.ts")))
    assert used == {"message_count", "updated_at", "id", "title", "name", "pinned"}, used
    assert all(re.search(rf"\b{name}\??:", types) for name in used)
    html = ssr().render(_TILES, {"tiles": out["all"]}).html
    assert re.findall(r'href="([^"]+)"', html) == ["/chat/c%202", "/projects/p1", "/notes/n0", "/notes/n2", "/notes/n3"], html
    assert re.sub(r"<[^>]+>|<!--.*?-->", "", ssr().render(_TILES, {"tiles": []}).html).strip() == ""


def test_hm6_nothing_written_is_lost():
    send = _cm._function_body(_nav._script(_COMPOSER), "handleSend")
    taken = send.index("await submit(message)")
    for emptied in ("inputText = ''", "clearAttachments()", "pastedRanges = []"):
        assert taken < send.index("if (!taken || gone) return;") < send.index(emptied), emptied
    assert "!submitting" in _nav._code(_COMPOSER).split("$: canSend", 1)[1].split(";", 1)[0], "never sent twice"
    assert "readonly={submitting}" in read(_COMPOSER).split("<textarea", 1)[1].split("/>", 1)[0]
    start = _cm._function_body(_nav._script(_HOME), "start")
    assert start.index("createNewConversation()") < start.index("holdMessage(id, message.text, options)") < start.index(
        "goto(") < start.index("return true"), start
    refused = start.split("catch", 1)[1]
    assert "return false" in refused and "toastError(" in refused, refused
    assert "withAttachments(getChatOptions(), message)" in start, "with its options"


def test_hm7_the_chat_sends_it_when_it_can():
    page = _nav._script(_CHAT)
    found = re.search(r"\$: if \(([^\n]*)\) \{\s*const first = takeMessage\(convId\);\s*"
                      r"(?://[^\n]*\s*)*if \(first\) void tick\(\)\.then\(\(\) => send\(first\.text, first\.options\)\);", page)
    # Sent inside the page's own update, the reply begins after "a reply is written here" was worked out: no word
    # as it comes, no Stop, for the whole first reply of a chat.
    assert found, "the chat takes the message Home held, and sends it once its page is up to date"
    for clause in ("mounted", "convId", "$activeConversationId === convId", "!$messagesLoading", "!$isStreaming"):
        assert clause in found.group(1).split(" && "), (clause, found.group(1))
    assert "waiting={$isStreaming}" in read(_HOME) and re.search(r"\{#if \$isStreaming\}\s*<p[^>]*role=\"status\"", read(_HOME))
    assert "!waiting" in _nav._code(_COMPOSER).split("$: canSend", 1)[1].split(";", 1)[0]


def test_hm9_a_slow_chat_draws_nothing_in_another():
    code = _nav._code(f"{_SRC}/lib/stores/conversations.ts")
    body = _cm._function_body(code, "selectConversation")
    guard = "if (get(activeConversationId) !== id) return;"
    assert body.count(guard) == 2, body
    assert body.index("await api.getMessages(id)") < body.index(guard) < body.index("messages.set(msgs)")
    assert body.index("catch") < body.rindex(guard) < body.index("messages.set([])")
    assert "if (get(activeConversationId) === id) messagesLoading.set(false);" in body
    assert "messagesLoading.set(false);" in _cm._function_body(code, "createNewConversation")


def test_hm8_the_page():
    html = ssr().render(_HOME, {}).html
    assert len(re.findall(r"<h1\b", html)) == 1 and re.search(r"<h1[^>]*>Today</h1>", html), html[:400]
    assert html.count("<textarea") == 1 and 'placeholder="What would you like to do?"' in html
    assert 'aria-label="Start chat"' in html
    markup = read(_HOME)
    assert not re.search(r"benchmark|health|componion|allium", markup, re.I)
    assert "{#if !home}<ContextGauge />{/if}" in read(_COMPOSER)
    changelog = read("CHANGELOG.md")
    entry = " ".join(next((e for e in changelog.split("\n- ") if "HM1-HM8" in e), "").split())
    assert "Home" in entry and "create nothing" in entry and "sent once" in entry, entry[:300]
