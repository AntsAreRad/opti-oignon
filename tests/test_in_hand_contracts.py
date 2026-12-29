"""What the model has in hand, said above the message field before anything is sent.

  * IH1 -- THE SERVER COUNTS IT: the project the conversation belongs to, its files that are indexed and no other,
    whether it has instructions, whether the messages fit beside the answer; nothing invented when one is not known.
  * IH2 -- IN ONE LINE, nothing said for a chat alone that fits.
  * IH3 -- ON THE CHAT'S PAGE, from the one store that asks, and what is unknown not drawn.

Local-only. Needs Node >= 22.6.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import read, run_ts  # noqa: E402

from opti_oignon.api import routes_context as route  # noqa: E402

BUDGET_S = {
    "test_ih1_the_server_counts_it": 6.0,
    "test_ih2_in_one_line": 6.0,
    "test_ih3_on_the_chats_page": 2.0,
}
_LIB = "frontend/src/lib"
_DRIVER = r"""
const { inHand } = await import(process.env.OO_IN_HAND);
const same = (a, b) => { if (a !== b) throw new Error(`${JSON.stringify(a)} is not ${JSON.stringify(b)}`); };
const now = (more) => ({ project: '', files: 0, instructions: false, whole: true, ...more });
const LONG = ' The chat is longer than the model reads at once: some of its oldest messages may be left out.';
same(inHand(null), null);
same(inHand(undefined), null);
same(inHand(now()), null);
same(inHand(now({ whole: null })), null);
same(inHand(now({ files: 3 })), null);
same(inHand(now({ whole: false })), `this chat.${LONG}`);
same(inHand(now({ project: 'Growth trial' })), null);
same(inHand(now({ project: 'Growth trial', files: 1 })), 'this chat, 1 file of Growth trial to look in.');
same(inHand(now({ project: 'Growth trial', files: 3, whole: false })), `this chat, 3 files of Growth trial to look in.${LONG}`);
same(inHand(now({ project: ' Growth trial ', files: 3, instructions: true })), 'this chat, the instructions of Growth trial, 3 files of it to look in.');
same(inHand(now({ project: 'Growth trial', instructions: true })), 'this chat, the instructions of Growth trial.');
console.log('PASS words');
"""


class _Projects:
    def get_project_for_conversation(self, conv_id):
        if conv_id == "broken":
            raise RuntimeError("the store is locked")
        return {"c1": "p1", "c3": "gone"}.get(conv_id)

    def get_project(self, project_id):
        return SimpleNamespace(name="Growth trial", system_instructions=" \n") if project_id == "p1" else None

    def list_files(self, project_id):
        assert project_id == "p1"
        return [SimpleNamespace(indexed=True), SimpleNamespace(indexed=False), SimpleNamespace(indexed=True)]


def test_ih1_the_server_counts_it(monkeypatch):
    monkeypatch.setattr(route, "PROJECT_CONTEXT_AVAILABLE", True)
    monkeypatch.setattr(route, "project_store", _Projects())
    budget = {"context_window": 1000, "reserved_for_response": 200}

    def held(conv_id, tokens=800, budget=budget):
        return route._in_hand({"conversation_id": conv_id, "estimated_tokens": tokens}, budget)

    none = {"project": "", "files": 0, "instructions": False, "whole": True}
    assert held("c1") == {**none, "project": "Growth trial", "files": 2}
    assert held("c1", 801)["whole"] is False
    assert held("c2") == held("c3") == held("broken") == held(None) == none
    assert held("c2", budget={"context_window": 0, "reserved_for_response": 0})["whole"] is None
    monkeypatch.setattr(route.project_store, "get_project",
                        lambda _id: SimpleNamespace(name="A", system_instructions="Answer in French."), raising=False)
    assert held("c1")["instructions"] is True
    monkeypatch.setattr(route, "PROJECT_CONTEXT_AVAILABLE", False)
    assert held("c1") == none, "no file is looked in without the part that looks"
    monkeypatch.setattr(route, "_get_conversation_context", lambda _id: {
        "conversation_id": "c2", "estimated_tokens": 5, "model": None})
    monkeypatch.setattr(route, "_get_budget_allocation", lambda _model: dict(budget))
    assert route.context_health("c2", None)["in_hand"] == none


def test_ih2_in_one_line():
    run_ts({"OO_IN_HAND": f"{_LIB}/chat/inHand.ts"}, _DRIVER, "words")


def test_ih3_on_the_chats_page():
    page = read("frontend/src/routes/(app)/(use)/chat/[id]/+page.svelte")
    assert page.index("<InHand />") < page.index("<ComposerCompanion {loader} />") < page.index("<ChatInput ")
    shown = read(f"{_LIB}/components/chat/InHand.svelte")
    assert "$: line = inHand($contextHealth.data?.in_hand);" in shown and "{#if line}" in shown
    assert "$lib/api" not in shown and "fetch" not in shown, "one place asks: stores/contextHealth.ts"
