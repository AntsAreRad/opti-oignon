#!/usr/bin/env python3
"""Contracts for the names an agent's answer gives that are nowhere (``agent.named``).

  * NA1 -- WHAT IS LOOKED FOR: names of code and files alone between backquotes; not a word, a command, a name of
    Python itself, nor one the answer writes in a code block of its own.
  * NA2 -- WHERE: every path and every file of the copy, letters of two bytes too, whole names alone, across the parts a
    large file is read in; no link is followed, Git's own folder is left; what the model was given counts.
  * NA3 -- CANNOT LOOK IS NOT ABSENT: a file that cannot be read, no time left or more given than kept tell nothing.
  * NA4 -- A RUN SAYS IT after its answer, over its own copy: never of a plan, nor without a copy, and a look that
    fails changes nothing.
  * NA6 -- GIVEN: every message the model was sent and the tools it was offered, each once, but its own words and its
    answer given back to be judged; the client answers as it did.
  * NA5 -- THE TERMINAL SAYS IT, once.

Local-only (the public distribution ships no tests). No engine, no network."""
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_citation_gate_contracts as ci  # noqa: E402
import test_oo_code_contracts as co  # noqa: E402
import test_sandbox_workspace_ownership_contracts as ws  # noqa: E402

from opti_oignon.agent import named  # noqa: E402

BUDGET_S = {
    "test_na1_what_is_looked_for": 1.0,
    "test_na2_where_it_is_looked_for": 2.0,
    "test_na3_cannot_look_is_not_absent": 2.0,
    "test_na6_what_a_model_was_given": 1.0,
    "test_na4_a_run_says_it": 15.0,
    "test_na5_the_terminal_says_it": 4.0,
}


def _absent(answer, root, *given, **more):
    return named.absent(answer, given, root, **more)


def test_na1_what_is_looked_for():
    names = named.said(
        "`parse_header()` calls `HeaderReader` and `self.next_line`, then `std::mem::take(&mut x)`; `readAll(a, b)`. See "
        "`src/io.py:12-14`, `./notes.md`. But `word`, `git status`, `--dry-run`, `isinstance(x, y)`, `ValueError`, `__init__`, "
        "`self.__enter__()`, `3.14`, `../up.py`, `/etc/x.toml`, `e.g.` and plain_name are not.\n```python\ndef made_here(): "
        "open('made.py')\n```\nThen `made_here()` in `made.py`.")
    assert names == {"parse_header": "parse_header()", "HeaderReader": "HeaderReader", "next_line": "self.next_line",
                     "take": "std::mem::take()", "readAll": "readAll()", "src/io.py": "src/io.py", "notes.md": "notes.md"}, names
    assert named.said(None) == {} == named.said("")
    assert len(named.said(" ".join(f"`a_{n}`" for n in range(100)))) == named.MOST
    # A name reaches the person as a name: nothing else of the answer does.
    assert named.said("`a_b(\x1b[2J)` `x_y\x1b[2J`") == {"a_b": "a_b()"}
    assert named.told([]) == "" and "`n7` and 2 more" in named.told([f"n{i}" for i in range(10)])


def test_na2_where_it_is_looked_for(tmp_path, monkeypatch):
    root = ci._folder(tmp_path / "copy", {
        "src/io.py": "def read_header(x):\n    return my_read_line_2(x)\n", "node_modules/pkg/index.js": "const deepName = 1\n",
        ".agent/spill/obs_1.txt": "spilled_name\n", ".git/x": "git_name\n", "logo.bin": "binary_name",
        "src/target/deep.py": "def in_target(): pass\n", "tests/test_new_feature.py": "", "my_package/__init__.py": "",
        "app.py": "open('summary_out.json', 'w')\nself.cfg = response.json\nimport Vue.js\n", "documentation/guide.md": "x"})
    (root / "wide.cs").write_bytes("class WideName { int wide_field; }".encode("utf-16"))
    (root / "wide_be.cs").write_bytes("OtherWide".encode("utf-16-be"))
    secret = tmp_path / "outside.py"
    secret.write_text("outside_name = 1\n")
    (root / "link.py").symlink_to(secret)
    (root / "away").symlink_to(tmp_path)
    (root / "docs").symlink_to("documentation")
    # In a file's text or in a path, whatever the folder, a name of code or of a file.
    for there in ("`read_header()` in `io.py`, `src/io.py`, `binary_name`", "`deepName` in `node_modules/pkg/index.js`",
                  "`spilled_name` in `.agent/spill/obs_1.txt`", "`in_target()` of `src/target/deep.py`",
                  "`summary_out.json`, `self.cfg`, `response.json`, `Vue.js`", "`tests.test_new_feature`, `my_package`",
                  "`WideName`, `wide_field`, `OtherWide`", "`docs/guide.md`"):
        assert _absent(there, root) == [], there
    # Whole names alone; nothing out of the copy, and nothing of Git's own.
    said = "`read_head` `read_line` `my_read_line` `git_name` `outside_name` `o.py` `lib/io.py` `outside.py` `documentation/guides.md`"
    assert _absent(said, root) == said.replace("`", "").split(), "found where it is not, or lost where it is"
    # What the model was given; a name alone in it, never a part of one.
    assert _absent("`read_head` `lib/io.py` `odd_one`", root, "see read_head(x)", "in ./lib/io.py:3", "an_odd_one") == ["odd_one"]
    # A name cut by the end of a part, and one that only seems whole there.
    monkeypatch.setattr(named, "CHUNK", 200)
    monkeypatch.setattr(named, "OVERLAP", 100)
    for at in range(180, 202):
        (root / "big.txt").write_text(" " * at + "split_name" + " " * 300 + "x" * 95 + "_tail_name")
        assert _absent("`split_name` `tail_name`", root) == ["tail_name"], at
        (root / "big.txt").write_text(" " * at + "split_name_and_more" + " " * 300)
        assert _absent("`split_name`", root) == ["split_name"], at


def test_na3_cannot_look_is_not_absent(tmp_path, monkeypatch):
    root = ci._folder(tmp_path / "copy", {"a.py": "x = 1\n", "b/c.py": "y = 2\n"})
    assert _absent("`gone_name` `gone.py`", root) == ["gone_name", "gone.py"]
    assert _absent("`gone_name`", root, seconds=-1) == [] == _absent("`gone.py`", root, seconds=-1), "no time left"
    blank = ci._folder(tmp_path / "blank", {"a.py": "", "b.py": ""})
    assert _absent("`gone.py`", blank, seconds=-1) == [], "no time left, and nothing to read"
    assert named.absent("`gone_name`", None, root) == [], "more was given than was kept"
    if os.geteuid() != 0:
        for path in (root / "a.py", root / "b"):
            path.chmod(0)
            try:
                assert _absent("`gone_name`", root) == [], path
            finally:
                path.chmod(0o755)
    os.mkfifo(root / "pipe")
    found = []
    look = threading.Thread(target=lambda: found.extend(_absent("`gone_name`", root)), daemon=True)
    look.start()
    look.join(3)
    if look.is_alive():
        os.close(os.open(root / "pipe", os.O_RDWR | os.O_NONBLOCK))     # let it go
    assert found == ["gone_name"], "a pipe is no file, and is not waited for"
    # One long word that holds the name at each letter is passed once.
    text, began = "A" * 30_000, time.monotonic()
    assert not named._there(text, "AAAA") and not named._there(text.encode(), b"AAAA") and time.monotonic() - began < 0.05


def test_na6_what_a_model_was_given(monkeypatch):
    heard = []
    given = named.Given(SimpleNamespace(stream=lambda messages, tools=None: heard.append((messages, tools)) or "reply", window=7))
    answer = "It calls `never_there()` " + "of the file " * 10
    sent = [{"role": "system", "content": "the sys_name"}, {"role": "assistant", "content": "I say own_word"},
            {"role": "tool", "content": "tool_name failed"}, {"role": "user", "content": f"Judge this:\n{answer}\nas a judge_name"},
            {"role": "user", "content": [{"text": "part_name"}]}]
    for _ in range(3):
        assert given.stream(sent, tools=[{"name": "offered_tool"}]) == "reply" and given.window == 7
    assert heard[0] == (sent, [{"name": "offered_tool"}]) and len(given._texts) == 5, "kept again at each round"
    held = " ".join(given.besides(answer))
    assert all(word in held for word in ("sys_name", "tool_name", "judge_name", "part_name", "offered_tool")), held
    assert "own_word" not in held and "never_there" not in held, "the model's own words are no source"
    assert "judge_name" in " ".join(given.besides("judge_name")), "a short answer hides what was given"
    # A client that is called, and one that takes no tools.
    assert named.Given(lambda messages: "plain").stream(sent, tools=None) == "plain"
    monkeypatch.setattr(named, "MAX_GIVEN", 10)
    small = named.Given(lambda messages, tools=None: "x")
    small.stream(sent)
    assert small.besides(answer) is None and len(small._texts) == 1


def _said(monkeypatch, sandbox, answers, **more):
    """The last event of a run of the real loop, its model giving ``answers`` in turn."""
    from opti_oignon import sandbox_workspace
    from opti_oignon.api import routes_agent

    monkeypatch.setattr(sandbox_workspace, "attach_session_for_conversation", lambda *_a, **_k: sandbox)
    runs, recorder, left = routes_agent.AgentRunManager(), ci._Recorder(), list(answers)
    runs.subscribe(recorder)
    assert runs.start("Look at old_name.", model_client=lambda messages, tools=None: {"message": left.pop(0)}, mode="daily",
                      conversation_id="c1", include_memory=False, consult=False, **more).get("started") is True
    runs.join(timeout=10.0)
    assert runs._names is None, "kept past its run"
    [done] = recorder.done()
    return done["data"]


def test_na4_a_run_says_it(tmp_path, monkeypatch):
    from opti_oignon import sandbox_manager as sm

    monkeypatch.setattr(sm, "_detect_bwrap", sm._detect_bwrap)      # given back after the stand-in's
    manager = ws._manager(sm, tmp_path / "spaces")
    session = manager.create_sandbox("chat")
    Path(session.workspace_path, "io.py").write_text("def read_header(x):\n    pass\n")
    # The real manager reads the copy; its commands, none of which runs here, are said to be isolated.
    held = SimpleNamespace(in_use=manager.in_use, bwrap_in_use=True)
    sandbox = SimpleNamespace(active=True, session_id=session.session_id, sandbox_manager=held, detach=lambda: None, view=lambda path, *_a: f"{path}: never_there = 2",
                              handlers=lambda: {})
    answer = "`read_header` calls `old_name()` and `never_there()` of `io.py`."
    one = {"content": answer, "tool_calls": None}
    done = _said(monkeypatch, sandbox, [one])
    assert done["named"] == ["never_there()"] and done["final_text"].startswith(answer + "\n\nNamed in the answer"), done
    assert "`never_there()`" in done["final_text"].partition("\n\n")[2]
    # Nothing to say, nothing said; no copy, or a plan: what it names is not looked for.
    for same in (_said(monkeypatch, sandbox, [{"content": "`read_header` is fine.", "tool_calls": None}]),
                 _said(monkeypatch, None, [one]), _said(monkeypatch, sandbox, [one], plan=True)):
        assert "named" not in same and "Named in" not in same["final_text"], same
    # What the model was given counts, a call's refusal as much as a file; what the look cannot do leaves the answer.
    def calls(tool):
        return {"content": "", "tool_calls": [{"function": {"name": tool, "arguments": {"path": "b.py"}}}]}

    assert "named" not in _said(monkeypatch, sandbox, [calls("view"), one])
    assert "named" not in _said(monkeypatch, sandbox, [calls("never_there"), one]), "what a refusal said was given"
    manager.destroy_sandbox(session.session_id)
    assert _said(monkeypatch, sandbox, [one])["final_text"] == answer


def test_na5_the_terminal_says_it(tmp_path):
    session, said = co._session(tmp_path, co._Server())
    session._print([{"kind": "model_output", "data": {"content": "It is `a_b`."}},
                    {"kind": "done", "data": {"final_text": "It is `a_b`.\n\nNamed in the answer: `a_b`", "named": ["a_b"]}}], 0)
    assert [one.strip() for one in said] == ["It is `a_b`.", "Named in the answer: `a_b`"], said


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
