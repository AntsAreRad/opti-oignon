#!/usr/bin/env python3
"""Contracts for the notebook a person reads: what the agent noted, and a line they take back.

  * NR1 -- the lines are shown the last first; one taken back stays, struck, and the next task reads it so.
  * NR2 -- only the workspace's owner reads or strikes; nothing is struck while a run is at work, and a notebook that
    cannot be read is never written over.
  * NR3 -- both terminals and the page show it, and take a line back.

Local-only (the public distribution ships no tests).
"""

from types import SimpleNamespace

import pytest
from _frontend import read
from fastapi import HTTPException

from opti_oignon import file_tools
from opti_oignon.agent import compaction, notebook
from opti_oignon.api import routes_agent as R
from opti_oignon.api import routes_sandbox as S
from opti_oignon.cli import code

BUDGET_S = {
    "test_nr1_a_line_taken_back_stays_struck": 5.0,
    "test_nr2_only_its_owner_and_never_under_a_run": 5.0,
    "test_nr3_the_terminals_and_the_page_show_it": 5.0,
}


@pytest.fixture
def place(monkeypatch):
    """A workspace of ``local`` with a notebook of two lines, reached through the routes' own way."""
    files, running = {}, R.AgentRunManager()
    book = notebook.Notebook()
    book.read(1, "Decided: one pass because it is short.\nOpen: the encoding.", [])
    files[notebook.PATH] = book.file({"web"})
    monkeypatch.setattr(file_tools, "_handle_sandbox_view", lambda _s, path, **_k: files.get(
        path, f"Error: Path not found: {path}"))
    monkeypatch.setattr(file_tools, "_handle_sandbox_create_file", lambda _s, path, text, **_k: files.update(
        {path: text}) or f"Created {path}")
    session = SimpleNamespace(owner_user_id="local", active=True)
    monkeypatch.setattr(S, "SANDBOX_AVAILABLE", True)
    monkeypatch.setattr(S, "sandbox_manager", SimpleNamespace(get_session=lambda sid: session if sid == "s1" else None))
    monkeypatch.setattr(R, "get_run_manager", lambda: running)
    return SimpleNamespace(files=files, running=running, session=session)


ME = {"sub": "local"}


def test_nr1_a_line_taken_back_stays_struck(place, monkeypatch):
    monkeypatch.setattr(notebook, "handed", lambda: True)
    lines = S.read_notebook("s1", ME)["lines"]
    assert [(one["number"], one["kind"], one["struck"]) for one in lines] == [(2, "Open", ""), (1, "Decided", "")]
    after = S.take_back_a_note("s1", 1, ME)["lines"]
    assert after[1]["struck"] == "taken back by the person" and after == S.read_notebook("s1", ME)["lines"]
    box = SimpleNamespace(view=lambda path: place.files[path])
    remembered = compaction.Keeper(8192, sandbox=box).remembered()
    assert "#1 (taken back by the person) Decided" in remembered[0][1]
    assert "web" in {kind for kind, _text in remembered}, "the sources are lost with the line"
    with pytest.raises(HTTPException) as refused:
        S.take_back_a_note("s1", 1, ME)
    assert refused.value.status_code == 404
    place.files.clear()
    assert S.read_notebook("s1", ME) == {"lines": []}


def test_nr2_only_its_owner_and_never_under_a_run(place, monkeypatch):
    kept = dict(place.files)
    for session, status in (("s2", 404), ("s1", 403)):
        place.session.owner_user_id = "another"
        for asked in (lambda s=session: S.read_notebook(s, ME), lambda s=session: S.take_back_a_note(s, 1, ME)):
            with pytest.raises(HTTPException) as refused:
                asked()
            assert refused.value.status_code == status
    place.session.owner_user_id = "local"
    place.running._running = True
    with pytest.raises(HTTPException) as refused:
        S.take_back_a_note("s1", 1, ME)
    assert refused.value.status_code == 409 and place.files == kept
    assert S.read_notebook("s1", ME)["lines"], "it can be read while a run is at work"
    place.running._running = False
    place.files[notebook.PATH] = "Error: too large"
    with pytest.raises(HTTPException) as refused:
        S.take_back_a_note("s1", 1, ME)
    assert refused.value.status_code == 409 and place.files[notebook.PATH] == "Error: too large"
    # No run starts between the reading and the writing.
    place.files.update(kept)
    held, seen = place.running._lock, []
    view = notebook.held
    monkeypatch.setattr(notebook, "held", lambda files: seen.append(held._is_owned()) or view(files))
    S.take_back_a_note("s1", 1, ME)
    assert seen == [True], "a run could write its last line, and lose it"


def test_nr3_the_terminals_and_the_page_show_it(tmp_path, monkeypatch):
    lines = [{"number": 2, "kind": "Open", "text": "the encoding.", "struck": ""},
             {"number": 1, "kind": "Decided", "text": "one pass.", "struck": "taken back by the person"}]
    asked, said = [], []
    server = SimpleNamespace(get=lambda path: asked.append(path) or {"lines": lines},
                             post=lambda path, _body=None: asked.append(path) or {"lines": []})
    session = code.CodeSession(server, tmp_path)
    monkeypatch.setattr(session, "say", said.append)
    session.session = "s1"
    session.notes([])
    assert said == ["#1 (taken back by the person) Decided: one pass.", "#2 Open: the encoding."], said
    for words, path in ((["drop", "2"], "/api/sandbox/s1/notebook/2/take-back"), (["drop", "../x"], None), (["x"], None)):
        asked.clear()
        session.notes(words)
        assert asked == ([path] if path else []), words
    rust = read("rust/oo_code/src/session.rs")
    assert '"/notes" => self.notes(rest)?' in rust and '["drop", number] if number.bytes().all(' in rust
    assert "/notes     " in rust and "/notes     " in code.HELP
    panel = read("frontend/src/lib/components/panels/AgentPanel.svelte")
    card = panel.split("{#if notes.length > 0}", 1)[1].split("</Card>", 1)[0]
    assert "disabled={running || settling}" in card and "takeBack(line.number)" in card and "line.struck" in card
    settled = panel.split("async function settle(", 1)[1].split("\n\t}\n", 1)[0]
    assert "await readNotes();" in settled, "what a run noted is not shown at its end"
