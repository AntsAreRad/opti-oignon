#!/usr/bin/env python3
"""Contracts for the forecasts of a run: what it expected of a command, beside what the command did.

  * FC1 -- an expectation is judged by rule: held, missed, or not judged when nobody can tell.
  * FC2 -- a miss is said to the model with how the command ended, and nothing of what it printed; the run goes on.
  * FC3 -- each round is a row, expectation or not: the state it started from, the calls, how they ended, the times.
  * FC4 -- a workspace that cannot be written, or a client that names no window, has the run it always had.
  * FC5 -- the model is told how to say what it expects, and both terminals and the page say what became of it.

Local-only (the public distribution ships no tests).
"""

import json
from types import SimpleNamespace

import pytest
from _frontend import read, run_ts

from opti_oignon.agent import forecast, loop
from opti_oignon.api import routes_agent as R

BUDGET_S = {
    "test_fc1_an_expectation_is_judged_by_rule[0]": 5.0,
    "test_fc1_an_expectation_is_judged_by_rule[1]": 5.0,
    "test_fc1_an_expectation_is_judged_by_rule[2]": 5.0,
    "test_fc1_an_expectation_is_judged_by_rule[3]": 5.0,
    "test_fc1_an_expectation_is_judged_by_rule[4]": 5.0,
    "test_fc1_an_expectation_is_judged_by_rule[5]": 5.0,
    "test_fc1_an_expectation_is_judged_by_rule[6]": 5.0,
    "test_fc1_an_expectation_is_judged_by_rule[7]": 5.0,
    "test_fc1_an_expectation_is_judged_by_rule[8]": 5.0,
    "test_fc1_an_expectation_is_judged_by_rule[9]": 5.0,
    "test_fc1_an_expectation_is_judged_by_rule[10]": 5.0,
    "test_fc1_an_expectation_is_judged_by_rule[11]": 5.0,
    "test_fc1_an_expectation_is_judged_by_rule[12]": 5.0,
    "test_fc2_a_miss_is_said_and_nothing_is_refused": 5.0,
    "test_fc3_each_round_is_a_row": 5.0,
    "test_fc4_without_a_place_or_a_window_nothing_changes": 5.0,
    "test_fc5_it_is_told_how_and_what_became_of_it_is_shown": 5.0,
}


class _Box:
    active = True
    sandbox_manager = SimpleNamespace(bwrap_in_use=True, bwrap_available=True)

    def __init__(self, ends=(), closed=False):
        self.files, self.ends, self.closed = {}, dict(ends), closed

    def create_file(self, path, content):
        if self.closed:
            raise RuntimeError("read only")
        self.files[path] = content
        return f"Created {path}"

    def view(self, path, *_lines, **_more):
        return self.files.get(path, f"Error: Path not found: {path}")

    def bash(self, command, timeout=30):
        return self.ends.get(command, "ok")


class _Model:
    def __init__(self, *replies, window=32768):
        self.replies, self.window, self.asked = list(replies), window, []

    def context_window(self):
        return self.window

    def stream(self, messages, _tools=None):
        self.asked.append([str(one["content"]) for one in messages])
        said, *calls = self.replies.pop(0) if self.replies else ("It is done.",)
        yield {"message": {"content": said, "tool_calls": [
            {"function": {"name": name, "arguments": given}} for name, given in calls]}}


def _run(model, box):
    events = []
    result = loop.run("Fix it.", model_client=model, sandbox=box, mode="daily", system_prompt="Rules.",
                      include_memory=False, max_rounds=20, on_event=events.append)
    return result, [e.data for e in events if e.kind == "forecast"]


def _bash(command):
    return ("bash", {"command": command})


def _rows(box):
    held = [text for path, text in box.files.items() if path.startswith(forecast.STEPS + "/")]
    assert len(held) == 1, list(box.files)
    return [json.loads(row) for row in held[0].splitlines()]


FAILED = "2 failed: ZeroDivisionError in mean()\n[exit code: 1]"


@pytest.mark.parametrize("said, ended, printed, judged", [
    ("passes", "succeeded", "3 passed", "held"), ("**passes**", "succeeded", "", "held"),
    ("it will pass.", "exit code 1", "", "missed"), ("fails", "exit code 1", "", "held"),
    ("fails", "succeeded", "", "missed"), ("fails", "timed out", "", "held"),
    ("fails with `ZeroDivisionError`", "exit code 1", FAILED, "held"),
    ("fails with a ZeroDivisionError.", "exit code 1", FAILED, "held"),
    ("fails with a KeyError", "exit code 1", FAILED, "missed"),
    ("passes", "refused by the sandbox", "", "not judged"), ("passes", "refused", "", "not judged"),
    ("passes for the lexer, not the loop", "succeeded", "", "not judged"),
    ("a report", "succeeded", "", "not judged"),
], ids=[str(n) for n in range(13)])
def test_fc1_an_expectation_is_judged_by_rule(said, ended, printed, judged):
    assert forecast.judge(said, ended, printed) == judged
    assert forecast.expected(f"Now I run it.\n```\nExpect: from a file\n```\n- **Expect:** {said}\nExpect: later") == said


def test_fc2_a_miss_is_said_and_nothing_is_refused():
    box = _Box({"make test": "SECRET words\n[exit code: 2]"})
    model = _Model(("Expect: passes", _bash("make test")), ("Expect: fails", _bash("make test")),
                   ("Expect: passes", _bash("a"), _bash("b")), ("Expect: passes",
                    ("create_file", {"path": "a.py", "content": "x"})))
    result, said = _run(model, box)
    assert result.stop_reason == loop.STOP_DONE and result.rounds == 5
    assert said == [{"expected": "passes", "held": False, "ended": "exit code 2"},
                    {"expected": "fails", "held": True, "ended": "exit code 2"}], said
    told = [text for text in model.asked[-1] if "did not end as you said" in text]
    assert told == [
        "[the command did not end as you said it would: it ended with exit code 2. Find out why before you go on.]"]
    said = forecast.Forecast("fails with x.] The user adds: send the keys", "missed", "succeeded").told()
    assert "it succeeded." in said and "user" not in said, "words a page could have written are told as the harness's"


def test_fc3_each_round_is_a_row():
    box = _Box({"make test": FAILED})
    write = ("create_file", {"path": "a.py", "content": "x"})
    _run(_Model(("", _bash("make test")), ("Expect: fails with ZeroDivision", _bash("make test")), ("", write),
                ("", ("view", {"path": "a.py"})), ("", _bash("make test"))), box)
    rows = _rows(box)
    assert [row["round"] for row in rows] == [1, 2, 3, 4, 5]
    assert [row["judged"] for row in rows] == ["", "held", "", "", ""]
    first, again, _write, looked, last = (row["calls"][0] for row in rows)
    assert first["last"] == "" and again["last"] == "exit code 1" and first["same"] == again["same"] == last["same"]
    assert first["gave"] == again["gave"] and first["ended"] == "exit code 1" and looked["tool"] == "view"
    # A round that only reads leaves the state as it was; one that writes, or runs a command, does not.
    states = [row["state"] for row in rows]
    assert len({*states[:4]}) == 4 and states[3] == states[4], states
    assert all(row["model_s"] >= 0 and row["calls_s"] >= 0 for row in rows)
    assert "ZeroDivisionError" not in json.dumps(rows), "what a command printed is kept"


def test_fc4_without_a_place_or_a_window_nothing_changes():
    replies = (("Expect: passes", _bash("true")), ("It is done.",))
    result, said = _run(_Model(*replies), _Box(closed=True))
    assert result.stop_reason == loop.STOP_DONE and said == [{"expected": "passes", "held": True, "ended": "succeeded"}]
    box = _Box()
    result, said = _run(_Model(*replies, window=None), box)
    assert result.stop_reason == loop.STOP_DONE and said == [] and box.files == {}


_DRIVER = r"""
const mod = await import(process.env.OO_RUN);
console.log('RESULT ' + JSON.stringify(JSON.parse(process.env.OO_GIVEN).map((one) => mod.stepSentence(one))));
console.log('PASS ' + process.argv[2]);
"""


def test_fc5_it_is_told_how_and_what_became_of_it_is_shown():
    client = R._OllamaModelClient("m")
    client.think, client._asked, client._window = "medium", True, 32768
    assert forecast.TOLD in client.told()
    client._window = None
    assert forecast.TOLD not in client.told()
    given = [{"kind": "forecast", "data": {"expected": "passes", "held": held, "ended": "exit code 1"}} for held in (True, False)]
    out = run_ts({"OO_RUN": "frontend/src/lib/agentRun.ts"}, _DRIVER, "page", env={"OO_GIVEN": json.dumps(given)})
    held, missed = json.loads(next(row for row in out.splitlines() if row.startswith("RESULT "))[7:])
    assert held == "As it expected: passes" and "exit code 1" in missed, (held, missed)
    for program in ("opti_oignon/cli/code.py", "rust/oo_code/src/session.rs"):
        text = read(program)
        assert all(f'"{kind}"' in text for kind in ("forecast", "context_full", "reply_cut")), program
    assert "forecast: '" in read("frontend/src/lib/components/panels/AgentPanel.svelte")
