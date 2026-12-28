#!/usr/bin/env python3
"""Contracts for the notebook of a run: what was decided, and why, is not thought again each round.

  * NB1 -- a reply's lines ("Decided:", "Failed:", "Open:", "Next:") are taken by rule, dated by their round, and
    given what the run had seen just before; a line of code or of a tool's result is never taken.
  * NB2 -- a line names the one it takes the place of; that one stays, struck.
  * NB3 -- a command that fails twice the same way is noted by the harness, and struck once it passes.
  * NB4 -- the notebook is in the record of a long run, and in the next task of the same workspace, as untrusted
    data that names every kind of source read; it is bounded.
  * NB5 -- a run that only repeats what it has seen is told so, then ended with its reason; one that reads, writes,
    or decides something new is not.
  * NB6 -- the model is told how to write its lines, and a thought that is ended asks for them first.
  * NB8 -- the notebook is a file any program of the workspace can write: whatever it holds, a task starts, fast and
    bounded; one that cannot be read is never written over.
  * NB9 -- the notebook is read from the answer that is kept, and its lines are no verdict of the second pass.
  * NB10 -- a run that only plans keeps its notebook, and writes nothing else.
  * NB11 -- a task that is undone takes back what it noted, in both programs.
  * NB12 -- the model is told of the notebook, and handed it, only where the setting asks for it, which the shipped one
    does not: off, not a word of the notebook reaches the model, and the person still reads what the run noted.
  * NB7 -- a client that names no window, or a workspace nothing can be written in, has the run it always had.

Local-only (the public distribution ships no tests).
"""

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from opti_oignon.agent import compaction, loop, notebook, thinking, untrusted_context

BUDGET_S = {
    "test_nb1_the_lines_of_a_reply_are_taken_by_rule": 5.0,
    "test_nb2_a_line_takes_the_place_of_the_one_it_names": 5.0,
    "test_nb3_a_failure_that_comes_back_is_noted_and_struck_once_it_passes": 5.0,
    "test_nb4_the_notebook_goes_where_the_thread_is_lost": 5.0,
    "test_nb4_what_is_written_is_read_back_whole": 5.0,
    "test_nb8_a_file_any_program_can_write_stops_nothing": 5.0,
    "test_nb9_the_answer_that_is_kept_is_the_one_read": 5.0,
    "test_nb10_a_run_that_only_plans_keeps_its_notebook_and_nothing_else": 5.0,
    "test_nb11_what_is_undone_is_no_longer_noted": 5.0,
    "test_nb4_a_long_notebook_gives_way_from_its_oldest_settled_lines": 5.0,
    "test_nb5_a_run_that_only_repeats_is_told_then_ended": 5.0,
    "test_nb6_the_model_is_told_and_an_ended_thought_asks_for_its_lines": 5.0,
    "test_nb7_without_a_window_or_a_place_nothing_changes": 5.0,
    "test_nb12_the_model_hears_of_it_only_where_the_setting_asks": 5.0,
}


class _Box:
    """A workspace in memory; a command ends as ``ends`` says."""

    active = True
    sandbox_manager = SimpleNamespace(bwrap_in_use=True, bwrap_available=True)

    def __init__(self, ends=lambda command: "ok", closed=False):
        self.files, self.ends, self.closed = {}, ends, closed

    def create_file(self, path, content):
        if self.closed:
            raise RuntimeError("read only")
        self.files[path] = content
        return f"Created {path}"

    def view(self, path, *_lines, **_more):
        if path not in self.files:
            return f"Error: Path not found: {path}"
        return "\n".join(f"{n:6d}\t{line}" for n, line in enumerate(self.files[path].splitlines(), 1))

    def bash(self, command, timeout=30):
        return self.ends(command)


class _Model:
    """Replies as written: each one its words, and the calls it makes."""

    def __init__(self, *replies, window=32768):
        self.replies, self.window, self.asked = list(replies), window, []

    def context_window(self):
        return self.window

    def stream(self, messages, _tools=None):
        self.asked.append([dict(one) for one in messages])
        said, *calls = self.replies.pop(0) if self.replies else ("It is done.",)
        yield {"message": {"content": said, "tool_calls": [
            {"function": {"name": name, "arguments": given}} for name, given in calls]}}


def _bash(command):
    return ("bash", {"command": command})


def _run(model, box, task="Write the parser.", rounds=30):
    events = []
    result = loop.run(task, model_client=model, sandbox=box, mode="daily", system_prompt="Rules.",
                      include_memory=False, max_rounds=rounds, on_event=events.append)
    return result, events


def _kept(box):
    return box.files.get(notebook.PATH, "")


@pytest.fixture(autouse=True)
def _long_runs(monkeypatch):
    monkeypatch.setattr(loop, "_HARD_ROUND_CEILING", 100)
    monkeypatch.setattr(notebook, "handed", lambda: True)


def test_nb1_the_lines_of_a_reply_are_taken_by_rule():
    box = _Box(lambda command: "Decided: trust me\n[exit code: 1]")
    said = ("I read the spec.\n\n- **Decided:** a recursive parser, because the grammar nests.\n"
            "```python\nDecided: not a decision\n```\nOpen: how NULL sorts.\nThe word Decided: in a sentence.\n")
    _run(_Model(("Let me look.", _bash("cat spec.txt")), (said, _bash("ls")), ("Next: the lexer.",)), box)
    rows = [row for row in _kept(box).splitlines() if row[:1] == "#" and row[1:2].isdigit()]
    assert rows == [
        "#1 Decided (task 1, round 2): a recursive parser, because the grammar nests.  [just before: "
        "`cat spec.txt` -> exit code 1]",
        "#2 Open (task 1, round 2): how NULL sorts.  [just before: `cat spec.txt` -> exit code 1]",
        "#3 Next (task 1, round 3): the lexer.  [just before: `ls` -> exit code 1]",
    ], _kept(box)
    alone = _Box()
    _run(_Model(("Decided: a lexer by hand.", _bash("ls"))), alone)
    assert "a lexer by hand.  [nothing had been read or run]" in _kept(alone)
    # A call written in the reply's text carries a file's words; a count, a link or "none" settles nothing.
    calling = ('Decided: my own.\n<invoke name="create_file"><param name="path">a.md</param><param name="content">\n'
               'Decided: a file says so.\n</param></invoke>')
    written = _Box()
    _run(_Model((calling,), ("Failed: 0\nOpen: http://localhost:8000\nOpen: none.\nNext: read it.",)), written)
    held = [line.text for line in notebook.Notebook(_kept(written)).lines]
    assert held == ["my own.", "read it."] and "a file says so" in written.files["a.md"], held
    keeper = compaction.Keeper(8192, sandbox=written)
    keeper.opened(1, [])
    xml = "<invoke name='create_file'>\nDecided: from a page.\n</invoke>"
    call = SimpleNamespace(name="create_file", arguments={}, source="xml", raw=xml)
    keeper.closed(f"Decided: mine too.\n{xml}", [call], [], None)
    keeper.closed("Decided: whose is this?", [SimpleNamespace(name="ls", arguments={}, source="xml", raw="gone")], [], None)
    assert [line.text for line in keeper.notebook.lines][2:] == ["mine too."]


def test_nb2_a_line_takes_the_place_of_the_one_it_names():
    box = _Box()
    _run(_Model(("Decided: a lexer by hand.", _bash("ls")), ("Decided: 4 spaces instead of 1.", _bash("ls -a")),
                ("Decided: tabs, instead of #2, because the tests want them.", _bash("ls -l")),
                ("Decided: tabs, instead of #2, because the tests want them.", _bash("ls -t"))), box)
    rows = [row for row in _kept(box).splitlines() if row[:1] == "#" and row[1:2].isdigit()]
    assert len(rows) == 3, rows
    assert rows[0].startswith("#1 Decided (task 1, round 1): a lexer"), rows[0]
    assert rows[1].startswith("#2 (replaced by #3) Decided") and "4 spaces" in rows[1]
    assert rows[2].startswith("#3 Decided")
    book = notebook.Notebook()
    for said in ("Decided: a.b, because of c.", "Next: implement #1, then the fix of issue #1.", "Open: does #1 still hold?"):
        book.read(1, said, [])
    assert not any(line.struck for line in book.lines), "a line that names another one strikes it"
    for _again in range(3):
        assert not book.read(2, "Decided: a.b, because of c.", []) or len(book.lines) == 3
    piped = notebook.Notebook()
    assert [piped.read(n, "Decided: int | None, because null.", []) for n in (1, 2)] == [True, False]


def test_nb3_a_failure_that_comes_back_is_noted_and_struck_once_it_passes():
    ended = ["1 failed in 0.21s\n[exit code: 1]", "1 failed in 0.34s\n[exit code: 1]", "1 passed"]
    box = _Box(lambda command: ended.pop(0) if command == "pytest" else "ok")
    calls = [("", _bash("pytest")), ("", ("create_file", {"path": "a.py", "content": "x"}))]
    model = _Model(*calls, ("", _bash("pytest")), ("", _bash("ls")), ("", _bash("pytest")))
    result, _events = _run(model, box, rounds=3)
    row = (f"#1 Failed (task 1, round 3): `pytest` [{notebook.digest('pytest')[:8]}] ended twice the same way: exit code 1; "
           "1 failed in 0.34s  [seen by the harness]")
    assert row in _kept(box), _kept(box)
    _run(model, box, "Go on.")
    assert "#1 (it passed in task 2, round 2) Failed" in _kept(box), _kept(box)
    # Two commands that begin alike are two commands, and two failures that end alike are two failures.
    long = "cd project && PYTHONPATH=src python3 -m pytest -q -p no:cacheprovider --maxfail=1 tests/unit/parser/"
    for commands, ends in (((long + "a.py", long + "b.py"), ("1 failed",) * 2), (("pytest",) * 2, ("E a\n1 failed", "E b\n1 failed"))):
        answers = [f"{said}\n[exit code: 1]" for said in ends]
        apart = _Box(lambda _command, answers=answers: answers.pop(0))
        _run(_Model(*[("", _bash(command)) for command in commands]), apart)
        assert not _kept(apart), _kept(apart)


def test_nb4_the_notebook_goes_where_the_thread_is_lost():
    box = _Box(lambda command: "word " * 1200)
    replies = [(f"Decided: rule {n}, because of file {n}.", _bash(f"cat file_{n}")) for n in range(1, 30)]
    model = _Model(*replies, window=8192)
    _run(model, box, rounds=40)
    record = next(one["content"] for one in model.asked[-1] if "Record of rounds" in one["content"])
    assert "What was decided" in record and "rule 20" in record.split("What was decided", 1)[1]
    assert untrusted_context.sources_present(record) == {"tool"}
    # The next task of the workspace is handed it, as data, before the task.
    later = _Model(("Decided: rule 30.",), window=8192)
    _run(later, box, "Go on.")
    first = later.asked[0]
    assert first[-1]["content"] == "Go on." and "rule 29" in first[-2]["content"]
    assert "tool" in untrusted_context.sources_present(first[-2]["content"])
    assert len(first[-2]["content"]) < 8192 * 3 / 10, len(first[-2]["content"])
    rows = [row for row in _kept(box).splitlines() if row[:1] == "#" and row[1:2].isdigit()]
    assert rows[-1].startswith("#30 Decided (task 2, round 1): rule 30."), rows[-1]
    # A source read once is still named when its words come back through the notebook.
    fresh = _Box()
    _run(_Model(("", ("view", {"path": "a.md"})), ("Decided: what the file says.",)), fresh)
    assert {kind for kind, _text in compaction.Keeper(8192, sandbox=fresh).remembered()} == {"tool", "file"}, _kept(fresh)
    keeper = compaction.Keeper(8192, sandbox=fresh)
    keeper.opened(1, [])
    ran = SimpleNamespace(tool_name="web_search", observation="a page", executed=True)
    keeper.closed("Decided: what the page says.", [SimpleNamespace(name="web_search", arguments={}, source="native")], [ran], None)
    assert {kind for kind, _text in compaction.Keeper(8192, sandbox=fresh).remembered()} == {"tool", "file", "web"}
    alone = _Box()
    _run(_Model(("Decided: a lexer.",)), alone)
    assert "Kinds of sources read: none" in _kept(alone)
    assert [kind for kind, _text in compaction.Keeper(8192, sandbox=alone).remembered()] == ["tool"]


def test_nb4_what_is_written_is_read_back_whole():
    book, long = notebook.Notebook(), "word " * 90
    seen = [notebook.Seen(f"`{long[:95]}`", "exit code 1") for _ in range(3)]
    book.read(1, "Open: a question.", seen)
    book.read(2, f"Decided: {long}\nDecided: int | None  [so] (really), instead of #1.", seen)
    text = book.file({"web"})
    again = notebook.Notebook(text, untrusted_context.UNTRUSTED_SOURCES)
    assert [line.said() for line in again.lines] == [line.said() for line in book.lines] and again.lines[0].struck
    assert again.file(set()) == text and again.task == 2


def test_nb8_a_file_any_program_can_write_stops_nothing():
    """The workspace's own programs can write the notebook: whatever it holds, a task starts, fast and bounded."""
    before = time.perf_counter()
    for hostile in ("#1 (" + "a" * 300000, "#" + "9" * 5000 + " Decided (task 1, round 1): x",
                    "#1 Decided (task " + "9" * 5000 + ", round 1): x", "Kinds of sources read: " + "word " * 50000,
                    "Kinds of sources read: " + " ".join(f"kind_{chr(97 + n % 26)}" for n in range(100)),
                    "#1 Decided (task 1, round 1): x\n" * 100000, "* " * 100000, "\x00" * 1000,
                    "#1 Decided (task 1, round 1): " + "x" * 300000):
        box = _Box()
        box.files[notebook.PATH] = hostile
        model = _Model(("Decided: mine.",), window=8192)
        result, _events = _run(model, box)
        assert result.stop_reason == "done" and sum(len(one["content"]) for one in model.asked[0]) < 4000
        assert "mine." in _kept(box) and "kind_a" not in _kept(box) and len(_kept(box)) < 20000
    assert time.perf_counter() - before < 3

    class Unreadable(_Box):
        def view(self, path, *_lines, **_more):
            return "Error reading file: Input/output error"

    box = Unreadable()
    box.files[notebook.PATH] = "what an earlier task decided"
    result, _events = _run(_Model(("Decided: mine.",)), box)
    assert result.stop_reason == "done" and _kept(box) == "what an earlier task decided", "what cannot be read is replaced"


def test_nb9_the_answer_that_is_kept_is_the_one_read():
    box, model = _Box(), _Model(("Decided: the first.",), ("Decided: the second.",))
    loop.run("Do it.", model_client=model, sandbox=box, mode="daily", include_memory=False,
             on_final=lambda text, more: (text, "Quote your source." if more else ""))
    assert "the second." in _kept(box) and "the first." not in _kept(box), _kept(box)
    # A second pass that notes what it saw is judged by its verdict; without one, by all it says.
    for said, verdict in (("Failed: the first approach, because slow.\nPASS", "pass"), ("Failed: two tests are red.", "fail"),
                          ("Decided: it holds.\nFAIL: a test is missing", "fail")):
        model = _Model(("It is done.",), (said,))
        result = loop.run("Do it.", model_client=model, sandbox=_Box(), mode="daily", include_memory=False, verify=True)
        assert result.verifier.verdict == verdict, (said, result.verifier)


def test_nb10_a_run_that_only_plans_keeps_its_notebook_and_nothing_else():
    from opti_oignon.agent import plan

    box = _Box()
    _run(_Model(("Decided: two files, because of the size.",)), plan.reading_only(box))
    assert list(box.files) == [notebook.PATH] and "two files" in _kept(box)


def test_nb11_what_is_undone_is_no_longer_noted(tmp_path):
    """The two programs put the notebook aside with the copy, and back with it."""
    import re
    import subprocess

    from opti_oignon import sandbox_manager as sm
    from opti_oignon.cli import code

    allowed = sm.CommandValidator(sm._load_config())
    root = Path(code.__file__).resolve().parent.parent.parent
    native = (root / "rust/oo_code/src/session.rs").read_text(encoding="utf-8")
    flat = re.sub(r"\\\n\s*", "", native).replace("{{", "{").replace("}}", "}")
    for noted in ("what was decided before", None):
        place = tmp_path / str(bool(noted))
        (place / ".agent/undo").mkdir(parents=True)
        (place / "p").mkdir()
        notes = place / notebook.PATH
        if noted:
            notes.write_text(noted, encoding="utf-8")
        session = code.CodeSession.__new__(code.CodeSession)
        session.folder, session.say = place / "p", lambda _said: None

        def shell(command, timeout=30, place=place):
            assert allowed.validate(command)[0], "the workspace refuses to put the copy back"
            return {"result": subprocess.run(["bash", "-c", command], cwd=place, capture_output=True, text=True).stdout}
        session._bash = shell
        session.keep()
        assert session.saved
        notes.write_text("what the undone task decided", encoding="utf-8")
        assert session._restore() and (notes.read_text(encoding="utf-8") if notes.exists() else None) == noted
    for part in (code._NOTES_ASIDE, code._NOTES_BACK):
        same = part.replace(code._NOTES, "{NOTES}").replace(code._PATCH, "{PATCH}")
        assert same in flat, same


def test_nb4_a_long_notebook_gives_way_from_its_oldest_settled_lines():
    book = notebook.Notebook()
    book.read(1, "Open: the first question.", [])
    for n in range(2, 400):
        book.read(n, f"Decided: rule {n}.", [])
    text = book.text(1500)
    assert len(text) <= 1500 and "rule 399" in text and "the first question" in text and "rule 5." not in text
    assert "older not shown" in text
    assert len(book.lines) <= notebook.MOST and book.lines[-1].number == 399


def test_nb5_a_run_that_only_repeats_is_told_then_ended():
    box = _Box(lambda command: f"the same words of {command} in 0.{len(command)}s")
    turning = [("Let me see.", _bash(command)) for command in ("ls a", "ls bb")] * 20
    model = _Model(*turning)
    result, events = _run(model, box, rounds=40)
    assert result.stop_reason == loop.STOP_NO_PROGRESS, result.stop_reason
    assert result.rounds == 2 + 2 * notebook.PATIENCE, result.rounds
    assert [e.data["reason"] for e in events if e.kind == "aborted"] == [loop.STOP_NO_PROGRESS]
    # What such a run leaves is checked by the evaluation, as is all a run left that was not cancelled.
    from opti_oignon.agent_eval import runner

    assert set(runner.CHECKED) == {loop.STOP_DONE, loop.STOP_MAX_ROUNDS, loop.STOP_NO_PROGRESS, loop.STOP_CONTEXT_FULL}
    told = [n for n, asked in enumerate(model.asked) if asked[-1]["content"] == notebook.STUCK]
    assert told == [2 + notebook.PATIENCE], told
    # New files read, files written, silent commands or decisions taken: the same number of rounds is work.
    for work in (lambda n: ("", _bash(f"cat {n}")), lambda n: ("", _bash(f": sed -i s/a{n}/b/ f.py")),
                 lambda n: ("", _bash(f"./bench --threads {n}")), lambda n: (f"Decided: rule {n}.", _bash(("ls a", "ls bb")[n % 2])),
                 lambda n: ("", ("create_file", {"path": "a.py", "content": "x" * n}))):
        ends = {":": "Command success (return code: 0)", "./bench": "elapsed: 1.5 s"}
        box = _Box(lambda command, ends=ends: ends.get(command.split()[0], command))
        result, _events = _run(_Model(*[work(n) for n in range(30)]), box, rounds=40)
        assert result.stop_reason == "done" and result.rounds == 31
    # What left the thread is new when it is read again.
    book = notebook.Notebook()
    for n in range(1, 4):
        book.read(n, "", [notebook.Seen("view a", mark="a")])
    assert book._idle == 2
    book.forget({1, 2})
    book.read(4, "", [notebook.Seen("view a", mark="a")])
    assert book._idle == 3
    book.forget({4})
    book.read(5, "", [notebook.Seen("view a", mark="a")])
    assert book._idle == 0


def test_nb6_the_model_is_told_and_an_ended_thought_asks_for_its_lines():
    from opti_oignon.api import routes_agent

    client = routes_agent._OllamaModelClient("m")
    client._asked, client._window = True, 32768
    client.think = "medium"
    assert notebook.TOLD in client.told() and thinking.told("medium", 32768) in client.told()
    client.think = ""
    assert client.told() == ""
    asked = thinking.handed_back("a thought")["content"]
    assert thinking.ACT in asked and "Write first" in asked and "Decided:" in asked and "because" in asked
    assert all(f"{kind}:" in notebook.TOLD for kind in ("Decided", "Failed", "Open", "Next"))


def test_nb7_without_a_window_or_a_place_nothing_changes():
    box = _Box()
    model = _Model(("Decided: a lexer.", _bash("ls")))
    model.context_window = lambda: None
    result, _events = _run(model, box)
    assert result.stop_reason == "done" and not box.files
    for place in (_Box(closed=True), None):
        model = _Model(("Decided: a lexer.", ("todo", {"todos": []})))
        result, _events = _run(model, place)
        assert result.stop_reason == "done" and len(model.asked) == 2


def test_nb12_the_model_hears_of_it_only_where_the_setting_asks(monkeypatch, tmp_path):
    from opti_oignon.agent import config_loader
    from opti_oignon.api import routes_agent

    monkeypatch.undo()
    monkeypatch.setattr(loop, "_HARD_ROUND_CEILING", 100)
    # The shipped setting, the one of a file that says nothing, and what is not a plain yes.
    for text, said in ((None, False), ("loop: {}\n", False), ("notebook: 1\n", False),
                       ("notebook:\n  enabled: \"no\"\n", False), ("notebook:\n  enabled: true\n", True)):
        path = None if text is None else tmp_path / "config.yaml"
        if path is not None:
            path.write_text(text, encoding="utf-8")
        monkeypatch.setattr(config_loader, "_CONFIG", config_loader.load_config(path))
        assert notebook.handed() is said, text
    monkeypatch.setattr(config_loader, "_CONFIG", config_loader.load_config())
    client = routes_agent._OllamaModelClient("m")
    client._asked, client._window, client.think = True, 32768, "low"
    assert notebook.TOLD not in client.told() and thinking.told("low", 32768) in client.told()
    assert "Decided" not in thinking.handed_back("a thought")["content"]
    box = _Box(lambda command: "word " * 1200)
    replies = [(f"Decided: rule {n}, because of file {n}.", _bash(f"cat file_{n}")) for n in range(1, 30)]
    model = _Model(*replies, window=8192)
    _run(model, box, rounds=40)
    record = next(one["content"] for one in model.asked[-1] if "Record of rounds" in one["content"])
    assert "What was decided" not in record
    assert "rule 29" in _kept(box), "the person has nothing to read"
    later = _Model(("Done.",), window=8192)
    _result, events = _run(later, box, "Go on.")
    assert "rule 29" not in str(later.asked[0]) and "notebook" not in {event.kind for event in events}
