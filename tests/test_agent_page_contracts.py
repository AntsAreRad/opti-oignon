#!/usr/bin/env python3
"""The agent page: how long the model may think, the methods for code, a plan to read and then do, and every step said.

AR1  the levels of thought the page offers are the server's own, its default included
AR2  the methods are the program's, each under a plain name; one the page does not know keeps its own, and the hint
     says when it is the right one
AR3  a thought ended at its limit, a transcript shortened and a citation asked again are each said in words
AR4  the run's own list of steps is read whole, and nothing else is taken for it
AR5  a run is asked the level, the method and the plan the person chose, and nothing it did not choose
AR6  the server keeps the plan of a run that ended well, for its task and its chat, until a run of that chat takes its
     place; the page asks for it once the run is over, shows it whole, and hands it back as data
AR9  a run is over when the server says so, not when its answer comes: a second pass or a stop may still be at work
AR8  a run that ended with no word is said so, as a run and as a plan, never as plain done
AR7  the page renders its choices, and draws no step before a run has any

The logic is a module with no import (``agentRun.ts``), run by Node; the page is read, and rendered by the server.
"""

import json
import threading
from types import SimpleNamespace

from _frontend import read, run_ts, ssr

from opti_oignon.agent import coding, thinking
from opti_oignon.api import routes_agent as R

BUDGET_S = {
    "test_ar1_the_levels_of_thought_are_the_servers": 5.0,
    "test_ar2_the_methods_are_the_programs_under_plain_names": 5.0,
    "test_ar3_each_quiet_step_is_said_in_words": 5.0,
    "test_ar4_the_runs_list_of_steps_is_read_whole_and_nothing_else": 5.0,
    "test_ar5_a_run_is_asked_what_the_person_chose": 5.0,
    "test_ar6_a_plan_is_kept_by_the_server_for_its_task_and_its_chat": 5.0,
    "test_ar6_the_page_asks_for_the_plan_and_does_it_in_its_chat": 5.0,
    "test_ar9_a_run_is_over_when_the_server_says_so": 5.0,
    "test_ar7_the_page_renders_its_choices": 30.0,
    "test_ar8_a_run_that_ended_with_no_word_is_said_so": 5.0,
}

_RUN = "frontend/src/lib/agentRun.ts"
_PANEL = "frontend/src/lib/components/panels/AgentPanel.svelte"
_API = "frontend/src/lib/api/agent.ts"
_DRIVER = r"""
const mod = await import(process.env.OO_RUN);
const { skills, events, plan } = JSON.parse(process.env.OO_GIVEN);
console.log('RESULT ' + JSON.stringify({
  thinking: mod.THINKING, usual: mod.THINKING_DEFAULT,
  options: mod.methodOptions(skills), hints: skills.map((one) => mod.methodHint(skills, one.name)),
  none: mod.methodHint(skills, '') ?? null,
  said: events.map((event) => mod.stepSentence(event)), steps: events.map((event) => mod.agentSteps(event)),
  documents: mod.planDocuments(plan),
}));
console.log('PASS ' + process.argv[2]);
"""


def _asked(events=(), plan="", skills=()):
    given = {"skills": list(skills), "events": list(events), "plan": plan}
    out = run_ts({"OO_RUN": _RUN}, _DRIVER, "page", env={"OO_GIVEN": json.dumps(given)})
    return json.loads(next(row for row in out.splitlines() if row.startswith("RESULT "))[len("RESULT "):])


def _body(name):
    return read(_PANEL).split(f"function {name}(", 1)[1].split("\n\t}\n", 1)[0]


def test_ar1_the_levels_of_thought_are_the_servers():
    said = _asked()
    assert [one["value"] for one in said["thinking"]] == list(thinking.LEVELS), said["thinking"]
    assert said["usual"] == thinking.DEFAULT
    assert len({one["label"] for one in said["thinking"]}) == len(thinking.LEVELS)


def test_ar2_the_methods_are_the_programs_under_plain_names():
    skills = [{"name": name, "when": coding.when(name)} for name in coding.NAMES]
    said = _asked(skills=[*skills, {"name": "mine", "when": "Often."}])
    assert [one["value"] for one in said["options"]] == ["", *coding.NAMES, "mine"]
    labels = [one["label"] for one in said["options"][1:-1]]
    assert not set(labels) & set(coding.NAMES), ("a method is shown under its file's name", labels)
    assert said["options"][-1]["label"] == "mine"
    assert said["hints"] == [*(one["when"] for one in skills), "Often."] and said["none"] is None


def test_ar3_each_quiet_step_is_said_in_words():
    said = _asked([{"kind": "thought_ended", "data": {"tokens": 614, "chars": 2400, "cut": False}},
                   {"kind": "thought_ended", "data": {"tokens": 900, "cut": True}},
                   {"kind": "compaction", "data": {"window": 32768, "after": 12000}},
                   {"kind": "compaction", "data": {"pruned": 3}}, {"kind": "asked_again"},
                   {"kind": "round_start", "data": {}}])["said"]
    assert "614 tokens, its limit" in said[0] and "middle of a line" not in said[0]
    assert "middle of a line" in said[1]
    assert "12000 of 32768 tokens" in said[2] and "workspace" not in said[2], "nothing is kept without a workspace"
    assert "undefined" not in said[3] and said[3]
    assert said[4] and said[5] == "", said
    panel = read(_PANEL)
    assert "return stepSentence(event);" in panel.split("function summary(", 1)[1].split("\n\t}\n", 1)[0]
    names = panel.split("const KIND_NAME", 1)[1].split("};", 1)[0]
    assert all(f"{kind}:" in names for kind in ("thought_ended", "compaction", "asked_again")), names


def test_ar4_the_runs_list_of_steps_is_read_whole_and_nothing_else():
    todos = [{"content": "Read the spec", "status": "completed", "priority": "high"},
             {"content": "Write the parser", "status": "in_progress", "priority": "high"}]
    steps = _asked([{"kind": "todo_updated", "data": {"todos": todos}}, {"kind": "todo_updated", "data": {}},
                    {"kind": "tool_result", "data": {"todos": todos}}])["steps"]
    assert steps == [[{"content": one["content"], "status": one["status"]} for one in todos], None, None]
    push = _body("pushEvent")
    assert push.index("agentSteps(event)") < push.index("const item ="), "the list is drawn apart from the stream"
    listed = push.split("if (listed) {", 1)[1].split("return;", 1)[0]
    assert "event.data.task === undefined" in listed, "a subtask's list takes the place of the run's"


def test_ar5_a_run_is_asked_what_the_person_chose():
    start, api = _body("start"), read(_API)
    asked = start.split("await runAgent({", 1)[1].split("});", 1)[0]
    assert "think," in asked and "...(skill ? { skill } : {})" in asked and "...(plan ? { plan } : {})" in asked, asked
    request = api.split("export interface AgentRunRequest {", 1)[1].split("\n}", 1)[0]
    assert all(f"{name}?:" in request for name in ("think", "skill", "plan", "documents")), request
    assert "'/api/agent/coding-skills'" in api
    assert "bind:value={think}" in read(_PANEL) and "bind:value={skill}" in read(_PANEL)


class _Loop:
    """A stand-in for the loop: a run ends as told, once it is let go."""

    def __init__(self):
        self.go, self.ends = threading.Event(), ("done", "1. Read.\n2. Correct.")

    def run(self, **_given):
        assert self.go.wait(10)
        reason, text = self.ends
        return SimpleNamespace(stop_reason=reason, final_text=text, rounds=2)


def _manager(monkeypatch):
    loop = _Loop()
    monkeypatch.setattr(R.agent_loop, "run", loop.run)
    monkeypatch.setattr(R.AgentRunManager, "_teacher_post_run", lambda *_a: None)
    return R.AgentRunManager(), loop


def _over(manager, loop, task, *, ends=("done", "1. Read.\n2. Correct."), chat="a", plan=True):
    loop.go.clear()
    loop.ends = ends
    said = manager.start(task, model_client=lambda *_a, **_k: None, consult=False, conversation_id=chat, plan=plan)
    held = manager.planned(chat) or manager.planned("a")
    loop.go.set()
    manager._thread.join(10)
    return said, held


def test_ar6_a_plan_is_kept_by_the_server_for_its_task_and_its_chat(monkeypatch):
    manager, loop = _manager(monkeypatch)
    assert manager.planned("a") is None
    _said, held = _over(manager, loop, "Correct the sum")
    assert held is None, "a plan is offered before its run is over"
    plan = {"task": "Correct the sum", "plan": "1. Read.\n2. Correct."}
    assert manager.planned("a") == plan and manager.planned("b") is None and manager.planned("") is None
    # Another chat's run leaves it; one refused does too.
    _said, held = _over(manager, loop, "Something else", chat="b", plan=False)
    assert held is None, "a plan is offered while another run works"
    assert manager.start("x", model_client=None, conversation_id="a", skill="nothing")["started"] is False
    assert manager.planned("a") == plan
    # What ends badly, or with no word, is no plan; a run of the same chat takes the place of its plan.
    for ends in (("cancelled", "half"), ("error", ""), ("done", "  ")):
        _over(manager, loop, "Correct the sum")
        assert manager.planned("a") == plan
        _over(manager, loop, "Correct it again", ends=ends)
        assert manager.planned("a") is None, ends
    _over(manager, loop, "Correct the sum")
    _over(manager, loop, "Correct the sum", plan=False)
    assert manager.planned("a") is None, "a plan already done is offered again"


def test_ar6_the_page_asks_for_the_plan_and_does_it_in_its_chat():
    panel, api, start = read(_PANEL), read(_API), _body("start")
    assert "/api/agent/plan?conversation_id=${encodeURIComponent(conversationId)}" in api
    settle = _body("settle")
    assert settle.index("status?.running") < settle.index("await readPlan()"), "the plan is asked before the run is over"
    assert "$: void readPlan($activeConversationId);" in panel, "the plan stays when the chat changes"
    asked = _body("readPlan")
    assert asked.index("await getAgentPlan(") < asked.index("if (chat === ($activeConversationId ?? ''))"), asked
    assert "const asked = given ? given.task : task.trim();" in start and "planDocuments(given.plan)" in start
    assert "planned = null" not in start, "a start that was refused loses the plan"
    card = panel.split("{#if planned}", 1)[1].split("{/if}", 1)[0]
    assert card.index("{planned.task}") < card.index("{planned.plan}") < card.index("on:click={doPlan}"), "read, then done"
    long = _asked(plan="p" * 50000)["documents"]
    assert len(long) == 1 and long[0]["kind"] == "retrieved", long[0]["kind"]
    assert len(long[0]["content"]) + len(long[0]["name"]) < 40000, "the server refuses the plan it is handed back"


def test_ar9_a_run_is_over_when_the_server_says_so():
    """The second pass goes on after the answer, and a stopped run winds down: nothing else is started meanwhile."""
    panel, push = read(_PANEL), _body("pushEvent")
    assert "if (ended) void settle();" in push and "void settle();" in _body("handleCancel")
    assert "{#if running || settling}" in panel and "if (starting || running || settling || !asked) return;" in panel
    assert "if (listed) {\n\t\t\tif (event.data.task === undefined && !settling) steps = listed;" in push, (
        "the second pass writes over the run's list")
    assert "event.round === 1 && event.data.task === undefined) steps = [];" in push, "a run shows another's list"


def test_ar7_the_page_renders_its_choices():
    html = ssr().render(_PANEL, {}).html
    for words in ("Thinking before each reply", "Method", "Only plan"):
        assert words in html, words
    assert "agent-steps" not in html and "Do this plan" not in html


def test_ar8_a_run_that_ended_with_no_word_is_said_so():
    said = _asked([{"kind": "done", "data": {"final_text": " \n"}}, {"kind": "done", "data": {}},
                   {"kind": "done", "data": {"final_text": "The sum is right now."}}])["said"]
    assert said[0] == said[1] == "It ended without a word. Ask it again, or try another model.", said
    assert said[2] == "The sum is right now."
    assert "if (event.kind === 'done')" not in _body("summary"), "the page has words of its own for it"
