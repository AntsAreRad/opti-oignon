"""Pinned chats, and chats by the project they are in.

  * PN1 -- THE STORE KEEPS THE PINS: each once, the last pinned first, with the conversation's own date unchanged and no
    peer told; gone with the conversation, and none for a conversation it does not hold.
  * PN2 -- THE PROJECTS GIVE A NAME to each conversation linked to one: of several, the one linked last.
  * PN3 -- THE ROUTES: both in one answer, the chats still told when the projects cannot be read; 404 for a chat that is
    no more.
  * PN4 -- THE INDEX: the pinned first, each chat once, the others by day or by project; a search by day alone.

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_auto_title_contracts as _tt  # noqa: E402
from _frontend import read, run_ts  # noqa: E402

BUDGET_S = {
    "test_pn1_the_store_keeps_the_pins": 6.0,
    "test_pn2_the_projects_give_a_name": 6.0,
    "test_pn3_the_routes": 8.0,
    "test_pn4_the_index": 6.0,
}
_LIB = "frontend/src/lib"
_DRIVER = r"""
const { sections } = await import(process.env.OO_INDEX);
const now = new Date('2026-12-28T12:00:00');
const chat = (id, updated_at = '2026-12-28T09:00:00') => ({ id, updated_at });
const same = (a, b, what) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${what}: ${JSON.stringify(a)} is not ${JSON.stringify(b)}`); };
const told = (all) => all.map((one) => [one.label, one.items.map((item) => item.id).join('')]);
const listed = [chat('a'), chat('b'), chat('c', '2026-12-27T09:00:00'), chat('d', '2020-01-01T09:00:00')];
const none = { pinned: [], projects: {} };
const places = { pinned: [chat('z', '2019-01-01T09:00:00'), chat('b')], projects: { a: 'Zinnia', c: 'Apple', b: 'Apple' } };
const shown = (of, by, searching = false) => told(sections(listed, of, { by, searching, now }));
same(shown(none, 'day'), [['Today', 'ab'], ['Yesterday', 'c'], ['Earlier', 'd']], 'by day');
same(shown(places, 'day'), [['Pinned', 'zb'], ['Today', 'a'], ['Yesterday', 'c'], ['Earlier', 'd']], 'pinned first');
same(shown(places, 'project'), [['Pinned', 'zb'], ['Apple', 'c'], ['Zinnia', 'a'], ['In no project', 'd']], 'by project');
same(shown(places, 'project', true), [['Today', 'ab'], ['Yesterday', 'c'], ['Earlier', 'd']], 'a search');
same(told(sections([chat('constructor')], { pinned: [], projects: {} }, { by: 'project', searching: false, now })), [['In no project', 'constructor']], 'a name of its own');
same(told(sections([], places, { by: 'day', searching: false, now })), [['Pinned', 'zb']], 'pinned alone');
const keys = sections(listed, places, { by: 'project', searching: false, now }).map((one) => one.key);
same(new Set(keys).size, keys.length, 'one key each');
console.log('PASS index');
"""


def test_pn1_the_store_keeps_the_pins(tmp_path):
    mod, _loaded, restore = _tt._load(tmp_path, opaque=True)
    try:
        path = tmp_path / "c.db"
        manager = mod.ConversationManager(path)
        one, two, three = (manager.create_conversation(title=name).id for name in ("One", "Two", "Three"))
        told, before = _tt._spy(mod), _tt._row(path, one)
        assert manager.pinned() == []
        assert manager.pin(one, True) is True and manager.pin(two, True) is True and manager.pin(one, True) is True
        assert [(held.id, held.title) for held in manager.pinned()] == [(two, "Two"), (one, "One")]
        assert [held.metadata["_message_count"] for held in manager.pinned()] == [0, 0]
        assert _tt._row(path, one) == before and told == [], "the conversation is as it was, and nobody is told"
        assert manager.pin("nobody", True) is False and manager.pin(three, False) is True
        assert manager.delete_conversation(two) and [held.id for held in manager.pinned()] == [one]
        assert manager.pin(one, False) is True and manager.pinned() == []
    finally:
        restore()


def test_pn2_the_projects_give_a_name(tmp_path):
    from opti_oignon import projects

    store = projects.ProjectStore(db_path=tmp_path / "projects.db", storage_base=tmp_path / "files")
    assert store.names_by_conversation() == {}
    growth, other = store.create_project(name="Growth trial"), store.create_project(name="Another")
    assert store.link_conversation(growth.id, "c1") and store.link_conversation(growth.id, "c2")
    assert store.link_conversation(other.id, "c2")
    assert store.names_by_conversation() == {"c1": "Growth trial", "c2": "Another"}
    assert store.get_project_for_conversation("c2") == other.id, "as the chat's own project is read"


def test_pn3_the_routes(tmp_path):
    from fastapi import HTTPException

    mod, _loaded, restore = _tt._load(tmp_path)
    try:
        manager = mod.ConversationManager(tmp_path / "c.db")
        one = manager.create_conversation(title="One").id
        routes, _schemas, restore_routes = _tt._routes(manager)
        try:
            deps = sys.modules[routes.__package__ + ".deps"]
            deps.project_store = types.SimpleNamespace(names_by_conversation=lambda: {one: "Growth trial"})
            assert routes.pin_conversation(one, routes.ConversationPin(pinned=True)) == {"pinned": True}
            told = routes.conversation_places()
            assert [held["id"] for held in told["pinned"]] == [one] and told["projects"] == {one: "Growth trial"}
            routes.ConversationPlaces(**told)

            def locked():
                raise RuntimeError("the store is locked")

            deps.project_store = types.SimpleNamespace(names_by_conversation=locked)
            told = routes.conversation_places()
            assert len(told["pinned"]) == 1 and told["projects"] == {}
            with pytest.raises(HTTPException) as gone:
                routes.pin_conversation("nobody", routes.ConversationPin(pinned=True))
            assert gone.value.status_code == 404
            paths = [route.path for route in routes.router.routes]
            assert paths.index("/api/conversations/places") < paths.index("/api/conversations/{conv_id}")
        finally:
            restore_routes()
    finally:
        restore()


def test_pn4_the_index():
    run_ts({"OO_INDEX": f"{_LIB}/chat/chatsIndex.ts"}, _DRIVER, "index")
    page = read("frontend/src/routes/(app)/(use)/chat/+page.svelte")
    assert "sections(chats, places, { by: inProjects ? by : 'day', searching: query !== '', now })" in page
    assert "label: pins.has(chat.id) ? 'Unpin' : 'Pin'" in page and "{#if inProjects && !query}" in page
    gone = page.split("await deleteConv(chat.id);", 1)[1].split("busy = false", 1)[0]
    assert "pinned: places.pinned.filter((c) => c.id !== chat.id)" in gone
