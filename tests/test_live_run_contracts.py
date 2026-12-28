"""Contracts of what a run says of itself while it goes.

  * LV1 -- each tool's call is said as it begins, before its result, with what it works on and, for a change to a file,
    the change; a call that is refused is said the same way;
  * LV2 -- the status says what is being done now -- reading, thinking, writing, a tool -- how far and how fast; once the
    run has ended, the tokens it took, its last answer's among them, and nothing of the run before it;
  * LV3 -- the pieces of an answer, its counts and how sure the model was reach whoever watches, from our own engine;
  * LV4 -- a watcher that fails changes nothing of an answer nor of a call;
  * LV5 -- how full the thread is is said each round, and what cannot be sent is not said;
  * LV6 -- the page lists no call twice.
"""
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_own_engine_contracts as _oe  # noqa: E402
import test_run_journal_contracts as _rj  # noqa: E402
from _isolation import REPO  # noqa: E402

world = _oe.world

BUDGET_S = {
    "test_lv1_a_call_is_said_as_it_begins": 3.0,
    "test_lv2_the_status_says_what_is_being_done": 1.0,
    "test_lv2b_the_status_of_a_run_and_of_none": 3.0,
    "test_lv3_the_engine_is_heard": 4.0,
    "test_lv4_a_watcher_that_fails_changes_nothing": 4.0,
    "test_lv5_what_is_said_can_be_sent": 1.0,
    "test_lv5b_how_full_the_thread_is": 1.0,
    "test_lv6_the_page_lists_no_call_twice": 1.0,
}


def _live(clock=None):
    from opti_oignon.agent import live

    return live, live.Live(**({"clock": clock} if clock else {}))


@pytest.fixture(autouse=True)
def _with_the_view(monkeypatch):
    """The agent's own modules, and the one this file is about."""
    monkeypatch.setattr(_rj, "_AGENT_TARGETS", (*_rj._AGENT_TARGETS, ("opti_oignon.agent.live", ("agent", "live.py"))))


def _events(tmp_path, script, **kwargs):
    made = _rj._world(tmp_path, journal=None)
    events = []
    try:
        manager = made.routes.get_run_manager()
        manager.subscribe(events.append)
        _rj._run(made, script, **kwargs)
        return [json.loads(one) for one in events], manager.status()
    finally:
        made.restore()


def test_lv1_a_call_is_said_as_it_begins(tmp_path):
    script = [[("create_file", {"path": "a.py", "content": "x = 1\n"})], [("bash", {"command": "ls  -l\n"}), ("nothing", {"path": "p"})], "Done."]
    events, _ = _events(tmp_path, script)
    told = [(one["kind"], one["data"]["tool_name"]) for one in events if one["kind"] in ("tool_started", "tool_result")]
    assert told == [("tool_started", "create_file"), ("tool_result", "create_file"), ("tool_started", "bash"), ("tool_started", "nothing"),
                    ("tool_result", "bash"), ("tool_result", "nothing")], told
    begun = [one["data"] for one in events if one["kind"] == "tool_started"]
    assert begun[0]["edit"] == {"path": "a.py", "old": "", "new": "x = 1\n", "whole": True} and begun[0]["on"] == "a.py"
    assert begun[1]["on"] == "ls -l" and "edit" not in begun[1]


def test_lv2_the_status_says_what_is_being_done():
    now = [0.0]
    live, one = _live(lambda: now[0])
    one.begins("m", 25)
    assert one.view()["doing"] == "starting" and one.view()["most_rounds"] == 25
    one.event("round_start", {})
    one.heard("engine", {"name": "oo"})
    one.heard("reading", {"read": 512, "of": 900})
    assert one.view()["reading"] == {"read": 512, "of": 900} and one.view()["engine"] == "oo"
    one.heard("read", {"read": 900, "held": 100})
    one.heard("limit", {"tokens": 600})
    one.heard("piece", {"text": "a" * 40, "thought": True, "sure": 0.5})
    now[0] = 2.0
    one.heard("piece", {"text": "b" * 40, "thought": True, "sure": 1.0})
    seen = one.view()
    assert (seen["doing"], seen["written"], seen["speed"], seen["sure"], seen["limit"]) == ("thinking", 20, 10.0, 0.75, 600)
    one.heard("piece", {"text": "\u6a21\u578b", "thought": False, "sure": None})
    assert one.view()["doing"] == "writing" and one.view()["written"] == 22 and "limit" not in one.view()
    one.heard("ended", {})
    assert "last" not in one.view()
    one.heard("ended", {"prompt_eval_count": 900, "prompt_eval_duration": 5e8, "eval_count": 30, "eval_duration": 3e8})
    assert one.view()["last"] == {"read": 800, "read_speed": 1600.0, "written": 30, "written_speed": 100.0}
    assert one.view()["total"] == {"read": 800, "written": 30}
    one.tool("bash", {"command": "pytest -q", "timeout": 5})
    now[0] = 5.0
    seen = one.view()
    assert (seen["doing"], seen["tool"], seen["on"], seen["seconds"]) == ("tool", "bash", "pytest -q", 3.0) and "said" not in seen
    one.tool_ended()
    assert "tool" not in one.view() and one.view()["doing"] == "reading"
    one.event("context", {"used": 5000, "room": 14000, "window": 16000, "full": 11200})
    one.event("compaction", {"before": 12000, "after": 6000, "window": 16000})
    assert one.view()["context"] == {"used": 6000, "room": 14000, "window": 16000, "full": 11200, "compacted": 1}


def test_lv2b_the_status_of_a_run_and_of_none(tmp_path, monkeypatch):
    made = _rj._world(tmp_path, journal=None)
    held, go = threading.Event(), threading.Event()
    made.sandbox.on_bash = lambda command: (held.set(), go.wait(10))
    try:
        manager = made.routes.get_run_manager()
        assert "live" not in manager.status()
        model = _rj._Model([[("bash", {"command": "sleep 9"})], "Done."], made.loop.VERIFIER_PROMPT)
        assert manager.start(_rj._TASK, model_client=model, mode="daily", sandbox=made.sandbox, consult=False, include_memory=False,
                             turn_origin="typed", model="m") == {"started": True}
        assert held.wait(10)
        now = manager.status()["live"]
        manager._live.heard("ended", {"prompt_eval_count": 900, "eval_count": 30, "eval_duration": 500_000_000})
        go.set()
        manager.join(timeout=20)
        assert (now["doing"], now["tool"], now["on"], now["model"]) == ("tool", "bash", "sleep 9", "m")
        ended = manager.status()
        assert "live" not in ended
        # What the whole run took, its last answer counted: numbers alone, and those of this run.
        assert ended["spent"] == {"last": {"written": 30, "written_speed": 60.0, "read": 900}, "total": {"read": 900, "written": 30}}
        begun = made.routes.agent_tools.build_tool_set
        seen = []
        monkeypatch.setattr(made.routes.agent_tools, "build_tool_set", lambda mode: seen.append(manager.status()) or begun(mode))
        manager._live.heard("piece", {"text": "words of another conversation"})
        _rj._run(made, ["Done."])
        assert "said" not in seen[0]["live"] and seen[0]["live"]["doing"] == "starting", "a run that begins shows the one before"
    finally:
        go.set()
        made.restore()


def test_lv3_the_engine_is_heard(world):
    heard = []
    with world.engine.turn_call(stopped=lambda: False, heard=lambda what, data: heard.append((what, data))):
        whole = world.backend().generate("a.gguf", _oe._say("go"))
    assert whole.content == "w0 w1"
    names = [what for what, _ in heard]
    assert names[:3] == ["engine", "reading", "read"] and names[-1] == "ended" and heard[0][1] == {"name": "oo"}
    assert heard[1][1] == {"read": 512, "of": 900} and heard[2][1] == {"read": 900, "held": 100}
    pieces = [(data["text"], data["thought"], data["sure"]) for what, data in heard if what == "piece"]
    assert pieces == [("hm", True, 0.5), ("w0 ", False, 0.5), ("w1", False, 0.5)], pieces
    assert heard[-1][1]["eval_count"] == 3 and heard[-1][1]["eval_duration"] == 250_000_000


def test_lv4_a_watcher_that_fails_changes_nothing(world):
    def broken(*_):
        raise OSError("gone")

    with world.engine.turn_call(stopped=lambda: False, heard=broken):
        assert world.backend().generate("a.gguf", _oe._say("go")).content == "w0 w1"
    from opti_oignon.agent import dispatch

    call = dispatch.ToolCall("nothing", {"a": 1})
    alone = dispatch.dispatch_tool_call(call, mode="daily").to_dict()

    def meddles(one, begins):
        one.arguments["a"] = 2
        raise OSError("gone")

    with dispatch.watched(meddles):
        assert dispatch.dispatch_tool_call(call, mode="daily").to_dict() == alone
    assert call.arguments == {"a": 1}


def test_lv5_what_is_said_can_be_sent():
    live, one = _live()
    one.begins("m", 1)
    one.heard("piece", {"text": "\ud83d", "thought": False})
    one.tool("b\ud83dash" * 99, {"command": "echo \ud83d " + "x" * 10 ** 6})
    json.dumps(one.view(), ensure_ascii=False).encode()
    assert len(one.view()["on"]) <= 200 and len(one.view()["tool"]) <= 80
    assert live.edit("create_file", {"path": "a", "content": "x" * (live.EDIT + 1)}) is None
    assert live.edit("create_file", {"path": "a"}) is None and live.edit("bash", {"command": "ls"}) is None
    assert live.edit("str_replace", {"path": "a", "old_str": "x"}) == {"path": "a", "old": "x", "new": "", "whole": False}
    assert live.works_on({"timeout": 5}) == "" and live.works_on("ls") == ""


def test_lv5b_how_full_the_thread_is():
    from opti_oignon.agent import compaction

    keeper = object.__new__(compaction.Keeper)
    keeper.window, keeper.room, keeper.used = 16000, 14000, lambda messages: 5000.7
    assert keeper.fill([]) == {"used": 5000, "room": 14000, "window": 16000, "full": 11200}


def test_lv6_the_page_lists_no_call_twice():
    page = (REPO / "frontend/src/lib/components/panels/AgentPanel.svelte").read_text(encoding="utf-8")
    body = page.split("function pushEvent(event: AgentEvent) {", 1)[1]
    assert body.index("event.kind === 'tool_started' || event.kind === 'context') return;") < body.index("items = next")
