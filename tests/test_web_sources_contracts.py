#!/usr/bin/env python3
"""Contracts for the pages an answer's web search gave it: kept with the answer, shown under it.

The results of a turn's web search reached the model numbered, and the answer cited ``[1]``; the chat waited for a
``search_results`` key no server frame carried, so the numbers named nothing, live or after a reload. The answer now
keeps the pages its prompt held (``opti_oignon/web_sources.py``).

  * WQ1 -- THE LIST IS CLOSED: a page is kept by its number, its title (one line, bounded, no hidden mark) and an
    ``http`` or ``https`` address with a host, no login and no hidden mark; a page outside that is left out and the
    others keep their numbers; ten at most; never an excerpt.
  * WQ2 -- THE TURN KEEPS WHAT ITS PROMPT HELD: the onion on or off, the pages laid, numbered as the prompt numbers
    them, are in the turn's results and beside the saved answer, one served from the cache too; no search, or a
    search whose results were withheld, keeps none.
  * WQ3 -- A PAGE THE WINDOW LET GO IS NOT NAMED: when the journal's window cut web results, only the pages whose
    address it laid are kept; none laid, none kept.
  * WQ4 -- A CALL'S PAGES ARE ITS OWN: a call that does not leave keeps none and hands the run back an earlier
    call's; a call that searched nothing drops an earlier call's; a pipeline that saves its answer itself keeps them.
  * WQ5 -- ENCRYPTED AT REST: no address or title of the list is in the store's file in clear, whether the answer was
    saved here or received from a peer; it reads back whole; the rest of the metadata is as before; a list that
    cannot be read leaves the message readable, without it.
  * WQ6 -- SENT AND READ BACK: the ``done`` frame carries the list, and the messages' route gives it back in its
    closed shape, None for an answer without one.
  * WQ7 -- THE REPLY CARRIES THEM: the reply a ``done`` frame describes, and the end of a reply unless it was
    stopped, which the server does not save.
  * WQ8 -- UNDER THE ANSWER: ``ChatMessage.svelte`` shows the list under every finished answer; each page by its
    number, its title (its site when it has none) and a link that opens apart and tells the site nothing of where it
    came from; nothing for no list, nothing for an address that is not ``http`` or ``https``; no image, so no site is
    asked for anything until its link is opened.
  * WQ9 -- THE DEAD PATH IS GONE: nothing in the frontend waits for ``search_results`` any more.
  * WQ10 -- THE TEXTS: the CHANGELOG and the encryption page say it.
  * WQ11 -- A STEP NAMES ITS OWN PAGES: in a pipeline of several steps, none names the pages of the step before.

Local-only (the public distribution ships no tests). The turns run in the onion window suite's world, the store over
plain SQLite with a marker cipher in the turn origin suite's, the TypeScript under Node: no engine, no network.
"""

import importlib.util
import json
import re
import sqlite3
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_off_golden as golden  # noqa: E402
import _onion_window_world as w  # noqa: E402
import test_chat_loader_contracts as _ld  # noqa: E402
import test_pipeline_step_contracts as _ps  # noqa: E402
import test_project_facts_agentic_contracts as pag  # noqa: E402
import test_project_facts_contracts as pq  # noqa: E402
import test_turn_origin_contracts as ot  # noqa: E402
from _frontend import run_ts, ssr  # noqa: E402
from _isolation import REPO  # noqa: E402

BUDGET_S = {
    "test_wq1_the_list_is_closed": 2.0,
    "test_wq2_the_turn_keeps_what_its_prompt_held[on]": 20.0,
    "test_wq2_the_turn_keeps_what_its_prompt_held[off]": 20.0,
    "test_wq3_a_page_the_window_let_go_is_not_named": 20.0,
    "test_wq4_a_calls_pages_are_its_own": 20.0,
    "test_wq5_encrypted_at_rest": 6.0,
    "test_wq6_sent_and_read_back": 8.0,
    "test_wq7_the_reply_carries_them": 8.0,
    "test_wq8_under_the_answer": 10.0,
    "test_wq9_the_dead_path_is_gone": 4.0,
    "test_wq10_the_texts": 2.0,
    "test_wq11_a_step_names_its_own_pages": 2.0,
}

_SRC = REPO / "frontend" / "src"
_COMPONENT = "frontend/src/lib/components/chat/WebSources.svelte"


def _module():
    spec = importlib.util.spec_from_file_location("web_sources_under_contract", REPO / "opti_oignon" / "web_sources.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WS = _module()
_LAID = [{"n": n, "title": page["title"], "url": page["url"]} for n, page in enumerate(golden._WEB_RESULTS, 1)]
_ONE = {"n": 1, "title": "Onion care", "url": "https://example.org/onions"}


def test_wq1_the_list_is_closed():
    hidden = chr(0x202E)
    kept = WS.sources([(1, " Onion\n care " + hidden, "https://example.org/onions"), (2, "Script", "javascript:alert(1)"),
                       (2, "Files", "ftp://example.org/onions"),
                       (3, None, "http://example.org/rows?a=1#b")])
    assert kept == [_ONE, {"n": 3, "title": "", "url": "http://example.org/rows?a=1#b"}], kept
    for url in ("", None, 7, "data:text/html,x", "file:///etc/passwd", "//example.org/x", "https://", "https:///x",
                "https://user:word@example.org/", "https://bank.example@example.org/", "https://example.org/a b",
                "https://example.org/" + hidden, "https://example.org\\@elsewhere.example/", "https://[::1",
                "https://example.org/" + "a" * WS.URL_LIMIT):
        assert WS.sources([(1, "A page", url)]) == [], url
    assert len(WS.sources([(1, "word " * 200, _ONE["url"])])[0]["title"]) <= WS.TITLE_LIMIT
    many = WS.sources([(n, "A page", f"https://example.org/{n}") for n in range(1, 30)])
    assert [page["n"] for page in many] == list(range(1, WS.LIMIT + 1))
    assert WS.clean([{**_ONE, "snippet": "Onions like sun."}]) == [_ONE], "an excerpt is never kept"
    for wrong in (None, "x", {}, [], [None], [{**_ONE, "n": 0}], [{**_ONE, "n": True}], [{**_ONE, "n": "1"}]):
        assert WS.clean(wrong) is None, wrong
    assert WS.clean([_ONE, {**_ONE, "title": "Again"}]) == [_ONE], "a number names one page"


def _world(onion, **options):
    journal = dict(options.pop("journal", {}), enabled=onion)
    world, close = w.open_world(journal=journal, web=True, gov=options.pop("gov", {}), **options)
    world.executor_module._web_sources = WS
    return world, close


def _answers(record):
    return [fields.get("metadata") for event in record["trace"] if event[0] == "store.add"
            for fields in [event[1] if len(event) > 1 else {}] if fields.get("role") == "assistant"]


def _seen(value):
    return golden.shape({"m": value})["m"]


@pytest.mark.parametrize("onion", (True, False), ids=("on", "off"))
def test_wq2_the_turn_keeps_what_its_prompt_held(onion):
    world, close = _world(onion)
    try:
        record = w.run_turns(world, (("conv-1", w.FIRST, {"web_search": True}),))[0]
        sent = repr(w.sent(world))
        assert all(page["url"] in sent for page in _LAID), "control: the pages reached the prompt"
        assert record["results"].get("web_sources") == _LAID, record["results"]
        assert _answers(record) == [_seen({"web_sources": _LAID})], _answers(record)
        record = w.run_turns(world, (("conv-2", w.SECOND, {}),))[0]
        assert "web_sources" not in record["results"] and not _answers(record)[-1], "no search, no page"
        world.executor_module.UNTRUSTED_WRAP_AVAILABLE = False
        if not onion:
            record = w.run_turns(world, (("conv-3", w.FIRST, {"web_search": True}),))[0]
            assert any("withheld" in line for line in record["statuses"]), "control: the results were withheld"
            assert "web_sources" not in record["results"], record["results"]
    finally:
        close()
    world, close = _world(onion, hit=True, engine_extra={"eval_count": 3})
    try:
        record = w.run_turns(world, (("conv-1", w.FIRST, {"web_search": True}),
                                     ("conv-2", w.FIRST, {"web_search": True})))[-1]
        assert world.rows[-1].get("outcome") == "cache_hit", ("control", world.rows)
        assert _answers(record)[-1] == _seen({"web_sources": _LAID}), _answers(record)
    finally:
        close()


def test_wq3_a_page_the_window_let_go_is_not_named():
    world, close = _world(False)
    try:
        pages = [{"n": 1, "url": "https://example.org/a/b"}, {"n": 2, "url": "https://example.org/a"}]
        window = [("user", "[1] A\ntext\nSource: https://example.org/a/b", None)]
        assert world.executor_module._pages_laid(pages, window) == pages[:1], "an address that begins another's"
    finally:
        close()
    for gone, want in ((1, _LAID[:1]), (2, None)):
        world, close = _world(True, journal={"cut": (("rag", 0), ("web", gone))})
        try:
            lay = world.journal.lay

            def shorter(inputs, lay=lay, gone=gone):
                tail = [{**part, "items": part["items"][:len(part["items"]) - gone]} if part["kind"] == "web" else part
                        for part in inputs["tail"]]
                return lay({**inputs, "tail": tail})

            world.journal.lay = shorter
            record = w.run_turns(world, (("conv-1", w.FIRST, {"web_search": True}),))[0]
            sent = repr(w.sent(world))
            assert [page["url"] in sent for page in _LAID] == [gone < 2, False], "control: the window let it go"
            assert (record["results"].get("web_sources") or None) == want, (gone, record["results"])
            assert _answers(record) == [_seen({"web_sources": want}) if want else _answers(record)[0]]
            assert want or not (_answers(record)[0] or {}).get("web_sources")
        finally:
            close()


def test_wq4_a_calls_pages_are_its_own():
    earlier = [{"n": 1, "title": "Earlier", "url": "https://example.org/earlier"}]
    for onion in (True, False):
        for options, search, want in (({"offline": True}, True, earlier), ({"gov": {"admitted": False}}, True, earlier),
                                      ({}, False, None), ({}, True, _LAID)):
            world, close = _world(onion, **dict(options))
            try:
                run = SimpleNamespace(stop=threading.Event(), results={"web_sources": earlier})
                world.run, world.turn = run, 0
                run.user_turn = world.executor_module.user_turn(w.FIRST, w.FIRST, (), ())
                world.requests.append([])
                for _token in world.executor_module.Executor().execute(
                        w.FIRST, w.routing(), refine=False, conversation_id="conv-1", run=run, web_search=search):
                    pass
                assert run.results.get("web_sources") == want, (onion, options, search, run.results)
            finally:
                close()
    store = pag._Store()
    mod, restore = pag.uo._agentic(store)
    try:
        turn = mod._Turn(SimpleNamespace(stop=threading.Event(), results={"web_sources": _LAID}))
        pag.uo._quiet(mod.AgenticExecutor(executor=pag.uo._Reasoner()))._save_to_conversation(
            pag.CONV, "do a thing", "An answer.", "m", turn=turn)
        assert store.saved[-1]["metadata"] == {"model": "m", "web_sources": _LAID}, store.saved[-1]
    finally:
        restore()


def test_wq5_encrypted_at_rest(tmp_path):
    mod, restore = ot._store(tmp_path)
    try:
        assert [mod._sealed_metadata(odd) for odd in ("text", ["a"], None)] == ["{}"] * 3, "a peer's odd metadata"
        mod._encrypt = lambda text: "E:" + text.encode("utf-8").hex()
        mod._decrypt = lambda text: bytes.fromhex(text[2:]).decode("utf-8") if str(text).startswith("E:") else text
        path = tmp_path / "c.db"
        manager = mod.ConversationManager(db_path=path, publish_to_sync=False)
        conv = manager.create_conversation()
        manager.add_message(conv.id, "user", "Where do onions grow?", origin="typed")
        kept = {"model": "m", "web_sources": _LAID}
        manager.add_message(conv.id, "assistant", "In the sun [1].", metadata=kept)
        assert kept == {"model": "m", "web_sources": _LAID}, "the caller's own metadata is left as it was"
        landed = manager.apply_synced_conversation({"user_id": mod._sync_owner_id(), "conversation": {
            "id": "11111111-2222-4333-8444-555555555555", "title": "Received", "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00", "metadata": {}, "messages": [
                {"role": "assistant", "content": "In the sun [1].", "timestamp": "2026-01-01T00:00:00",
                 "metadata": kept}]}}, updated_at="2026-01-01T00:00:00")
        assert landed, "control: the peer's conversation landed"
        raw = sqlite3.connect(str(path))
        rows = [row[0] for row in raw.execute("SELECT metadata FROM messages WHERE role = 'assistant'")]
        assert len(rows) == 2 and all(json.loads(row)["model"] == "m" for row in rows), rows
        assert not any("example.org" in row or "Onion care" in row for row in rows), f"in clear: {rows}"
        for conv_id in (conv.id, "11111111-2222-4333-8444-555555555555"):
            assert manager.get_messages(conv_id)[-1].metadata == kept, conv_id
        raw.execute("UPDATE messages SET metadata = ? WHERE role = 'assistant'",
                    (json.dumps({"model": "m", "web_sources": "E:not hex"}),))
        raw.commit()
        raw.close()
        read = manager.get_messages(conv.id)[-1]
        assert (read.content, read.metadata) == ("In the sun [1].", {"model": "m"}), read
    finally:
        restore()


def test_wq6_sent_and_read_back():
    def script(run, on_status):
        run.results["web_sources"] = _LAID
        yield "An answer."

    sent = pq.relay._stream(pq.relay._Runner(script))
    assert next(f for f in sent if f.get("type") == "done")["metadata"].get("web_sources") == _LAID

    def searched_first(run, on_status):
        run.results["run_web_sources"] = _LAID
        yield "An answer."

    sent = pq.relay._stream(pq.relay._Runner(searched_first))
    assert next(f for f in sent if f.get("type") == "done")["metadata"].get("web_sources") == _LAID, "a run's search"
    assert "web_sources" not in pq._done(None), "a turn without a search sends none"
    read = pq._messages([{"web_sources": _LAID}, {"model": "m"}, None,
                         {"web_sources": [{**_ONE, "url": "javascript:alert(1)"}, {**_ONE, "snippet": "x"}]}])
    assert [m["web_sources"] for m in read] == [_LAID, None, None, [_ONE]], read


_DRIVER = r"""
const S = await import(process.env.OO_STREAM);
const R = await import(process.env.OO_ROWS);
const input = JSON.parse(process.env.OO_INPUT);
const clause = process.argv[2];
const out = clause === 'reply'
  ? input.map((metadata) => S.responseOf({ type: 'done', content: 'x', metadata }, 'c1').web_sources ?? null)
  : input.map((value) => R.sourceRows(value));
console.log('RESULT ' + JSON.stringify(out));
console.log('PASS ' + clause);
"""


def _node(clause, data):
    out = run_ts({"OO_STREAM": _ld._MODULES["OO_STREAM"], "OO_ROWS": f"{_ld._LIB}/chat/webSources.ts"}, _DRIVER, clause,
                 env={"OO_INPUT": json.dumps(data)})
    return json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])


def test_wq7_the_reply_carries_them():
    assert _node("reply", [{"web_sources": _LAID}, {}, {"web_sources": "x"}]) == [_LAID, None, None]
    store = (_SRC / "lib" / "stores" / "chat.ts").read_text(encoding="utf-8")
    end = store.split("function endOf(", 1)[1].split("\n}\n", 1)[0]
    assert "if (response.web_sources && !end.stopped) end.web_sources = response.web_sources;" in end, end


def _text(html):
    return " ".join(re.sub(r"<[^>]+>", " ", re.sub(r"<!--.*?-->", "", html)).split())


def test_wq8_under_the_answer():
    message = (_SRC / "lib" / "components" / "chat" / "ChatMessage.svelte").read_text(encoding="utf-8")
    footer = message.split("{#if !isUser && !isStreaming}\n\t\t\t<RunSummary", 1)
    assert len(footer) == 2, "control: the run's summary sits under every finished answer"
    assert footer[1].split("{/if}", 1)[0].count("<WebSources sources={message.web_sources} />") == 1
    untitled = {"n": 4, "title": " ", "url": "https://www.example.net/x"}
    html = ssr().render(_COMPONENT, {"sources": [*_LAID, untitled]}).html
    assert _text(html) == ("3 web sources [1] Onion care example.org [2] Garden rows example.org [4] example.net"), html
    links = re.findall(r"<a\b[^>]*>", html)
    assert len(links) == 3 and all('rel="noopener noreferrer"' in a and 'target="_blank"' in a for a in links), links
    assert [re.search(r'href="([^"]+)"', a).group(1) for a in links] == [*(p["url"] for p in _LAID), untitled["url"]]
    source = (REPO / _COMPONENT).read_text(encoding="utf-8")
    assert not re.search(r"<img|<iframe|favicon|\{@html|fetch\(|preconnect", source + html), "no site is asked anything"
    assert _text(ssr().render(_COMPONENT, {"sources": [_ONE]}).html).startswith("1 web source ")
    for nothing in (None, [], "x", [{**_ONE, "url": "javascript:alert(1)"}], [None], [{**_ONE, "n": "1"}]):
        assert _text(ssr().render(_COMPONENT, {"sources": nothing}).html) == "", nothing
    assert [row["site"] for row in _node("rows", [_LAID])[0]] == ["example.org", "example.org"]


def test_wq9_the_dead_path_is_gone():
    left = [str(path.relative_to(REPO)) for path in sorted(_SRC.rglob("*")) if path.suffix in (".ts", ".svelte")
            and re.search(r"search_results|lastSearchMetadata|searchMetadata", path.read_text(encoding="utf-8"))]
    assert left == [], left


def test_wq10_the_texts():
    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    entry = " ".join(next((e for e in changelog.split("\n- ") if "WQ1-WQ10" in e), "").split())
    assert "web search" in entry and "encrypted" in entry and "number" in entry, entry[:300]
    page = " ".join((REPO / "docs" / "security" / "encryption.md").read_text(encoding="utf-8").split())
    assert "the pages a web search gave an answer" in page


def test_wq11_a_step_names_its_own_pages(monkeypatch):
    """Each step starts with no page of the step before; the run's reply keeps those of its last search."""
    seen = []

    def searches(world, run, message, routing):
        run.results["web_sources"] = _LAID
        yield "Found."

    def writes(world, run, message, routing):
        seen.append(run.results.get("web_sources"))
        yield "Written."

    world = _ps._World(monkeypatch, [searches, writes])
    world.go(_ps._steps("web_search", "direct"))
    assert world.states(1)[-1] == "done", "control: the second step ran"
    assert seen == [None], "the answer of a step that searched nothing names no page"
    assert world.run.results.get("web_sources") is None and world.run.results["run_web_sources"] == _LAID
