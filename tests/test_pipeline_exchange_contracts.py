#!/usr/bin/env python3
"""Contracts for a pipeline's run as one exchange of the conversation.

A pipeline asks the model several times to answer one message. The user sent one message and reads one answer: the
conversation keeps those two, under the labels of every step behind the answer, and the steps' own texts beside it.
A step whose model fails is a failed step, its words handed to no later step; a step runs on an installed model, and
on the user's own when they picked one.

Local-only (the public distribution ships no tests).
"""

from __future__ import annotations

import contextlib
import importlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import opti_oignon.pipelines as P
from opti_oignon import pipeline_record as PR
from opti_oignon import smart_router as SR
from opti_oignon import tool_executor as TE

_TREE = Path(__file__).resolve().parent.parent
_PACKAGE = _TREE / "opti_oignon"

BUDGET_S = {
    "test_qe1_the_conversation_gets_the_message_and_the_last_answer": 5.0,
    "test_qe2_the_answer_carries_the_labels_of_every_step_behind_it": 5.0,
    "test_qe3_the_steps_show_as_drafts_and_the_reply_is_the_answer_alone": 5.0,
    "test_qe4_a_failed_step_never_stands_for_the_answer": 5.0,
    "test_qe5_a_stopped_run_saves_nothing_and_gives_the_rows_back": 5.0,
    "test_qe6_both_executors_hand_their_rows_to_the_run": 20.0,
    "test_qe7_a_tool_answer_the_engine_could_not_write_is_a_failure": 5.0,
    "test_qe8_only_an_installed_model_is_chosen": 5.0,
    "test_qe9_the_model_the_user_picked_answers_every_step": 5.0,
    "test_qe10_a_steps_instructions_reach_its_prompt_and_its_file": 5.0,
    "test_qe11_the_built_in_pipelines_say_what_each_step_does": 5.0,
    "test_qe12_the_record_reads_back_in_its_closed_shape_and_is_encrypted": 5.0,
    "test_qe13_the_page_reads_the_record_and_nothing_else_of_the_metadata": 20.0,
    "test_qe14_the_two_rows_of_a_run_name_their_origin": 30.0,
    "test_qe15_the_runs_are_listed_newest_first_without_their_texts": 10.0,
    "test_qe16_every_tool_path_case_does_what_the_v4_golden_holds": 60.0,
    "test_qe17_a_check_on_an_absent_v4_golden_file_fails_by_name_and_creates_nothing": 60.0,
    "test_qe18_a_web_search_refused_once_is_refused_for_the_whole_turn": 10.0,
    "test_qe19_what_the_turn_sets_reaches_a_tool_run_on_the_journal": 20.0,
    "test_qe20_a_step_with_no_answer_costs_the_run_nothing_of_what_it_has": 5.0,
    "test_qe21_a_step_whose_call_raises_is_a_failed_step": 5.0,
    "test_qe22_a_reasoning_no_model_answered_is_a_failed_step": 5.0,
    "test_qe23_an_answer_a_pipeline_wrote_is_asked_of_it_again": 20.0,
}


class _Store:
    def __init__(self):
        self.rows, self.updates = [], []

    def add_message(self, conv_id, role, content, model=None, metadata=None, **labels):
        self.rows.append({"conv": conv_id, "role": role, "content": content, "model": model,
                          "metadata": metadata or {}, **labels})
        return SimpleNamespace(id=len(self.rows))

    def update_conversation_metadata(self, conv_id, **fields):
        self.updates.append(fields)


class _Steps:
    """The agentic executor as the runner sees it: one scripted answer a step, saved where the run says."""

    def __init__(self, store, *script):
        self.store, self.script, self.calls = store, list(script), []

    def execute(self, *, message, routing, conversation_id=None, run=None, **_):
        said = self.script[len(self.calls)]
        self.calls.append({"message": message, "model": routing.model})
        for piece in said["words"]:
            yield piece
        if said.get("fails"):
            run.results["stream_failed"] = True
            return
        if said.get("stops"):
            run.stop.set()
            return
        run.results.update(said.get("sets") or {})
        if said.get("no_row"):
            return
        rows = getattr(run, "rows", None) or self.store
        rows.add_message(conversation_id, "user", message, origin="legacy", segments=[])
        rows.add_message(conversation_id, "assistant", "".join(said["words"]), model=routing.model,
                         metadata={"model": routing.model}, origin=said.get("origin", "assistant"),
                         context=said.get("context", ["user"]), lineage=said.get("lineage", []))


class _Claim:
    def __init__(self, content):
        self.content = content

    def parts_for(self, text):
        return ("typed", [[0, len(text), "typed"]]) if text == self.content else ("legacy", [])


def _pipe(*steps):
    return P.ExecutionPipeline(id="garden", name="Garden notes", steps=list(steps))


def _turn(drafts=None):
    draft = None if drafts is None else (lambda text, first: drafts.append((text, first)))
    return SimpleNamespace(stop=threading.Event(), results={}, steps=None, user_turn=_Claim("Where do shallots go?"),
                           draft=draft, rows=None)


def _run(monkeypatch, script, *, steps=None, drafts=None, turn=None, store=None, **kwargs):
    import opti_oignon.conversation as conversation

    store = store or _Store()
    monkeypatch.setattr(conversation, "conversation_manager", store)
    monkeypatch.setattr(P, "_resolve_emergency_stop", lambda: None)
    monkeypatch.setattr(P, "_resolve_resource_governor", lambda: None)
    executor = _Steps(store, *script)
    turn = turn or _turn(drafts)
    steps = steps or [P.ExecutionStep("direct", label=f"step {n}") for n, _ in enumerate(script, 1)]
    router = kwargs.pop("router", SimpleNamespace(enabled=False))
    said = list(P.PipelineRunner(agentic_executor=executor, smart_router=router).execute(
        _pipe(*steps), "Where do shallots go?", SimpleNamespace(model="base"), conversation_id="c1", run=turn,
        **kwargs))
    return SimpleNamespace(store=store, turn=turn, calls=executor.calls, said=[c for c in said if isinstance(c, str)])


def _says(*words, **more):
    return {"words": words, **more}


def test_qe1_the_conversation_gets_the_message_and_the_last_answer(monkeypatch):
    ran = _run(monkeypatch, [_says("A plan."), _says("In the ", "sun.")], drafts=[])
    user, answer = ran.store.rows
    assert (user["role"], user["content"], user["origin"]) == ("user", "Where do shallots go?", "typed"), user
    assert user["segments"] == [[0, 21, "typed"]], user
    assert (answer["role"], answer["content"], answer["model"]) == ("assistant", "In the sun.", "base"), answer
    record = answer["metadata"][PR.KEY]
    assert [(s["label"], s["state"], s["output"]) for s in record["steps"]] == [
        ("step 1", "done", "A plan."), ("step 2", "done", "In the sun.")], record
    assert ran.turn.results["pipeline_run"] == record and ran.turn.results["stored_rows"] == [1, 2]
    assert ran.turn.rows is None, "the turn's next save would be held"


def test_qe2_the_answer_carries_the_labels_of_every_step_behind_it(monkeypatch):
    ran = _run(monkeypatch, [
        _says("Pages say sun.", origin="assistant+web", context=["user", "web"], lineage=["web:1"]),
        _says("The file agrees.", origin="assistant+tool", context=["tool"], lineage=["tool:a"]),
        _says("In the sun.", context=["user"])], drafts=[])
    answer = ran.store.rows[-1]
    assert answer["origin"] == "assistant+tool+web", answer["origin"]
    assert (answer["context"], answer["lineage"]) == (["tool", "user", "web"], ["tool:a", "web:1"]), answer
    ran = _run(monkeypatch, [_says("In the sun."), _says("Broken", origin="assistant+tool", context=["tool"],
                                                       fails=True)], drafts=[])
    assert ran.store.rows[-1]["origin"] == "assistant", "a step the answer does not rest on labelled it"
    held = PR.HeldRows()
    held.begin(0)
    held.add_message("c", "assistant", "x", origin="assistant+web", context=None)
    assert held.label(0)[1] == ["legacy", "web"], "an answer whose sources no one named was vouched for"
    held.begin(1)
    held.add_message("c", "assistant", "y", origin="assistant+tool", context=["tool"], lineage=["tool:a"])
    assert held.label(0) == ("assistant+web", ["legacy", "web"], []), "a step after the answer labelled it"
    assert held.label(1) == ("assistant+tool+web", ["legacy", "tool", "web"], ["tool:a"])


def test_qe3_the_steps_show_as_drafts_and_the_reply_is_the_answer_alone(monkeypatch):
    drafts = []
    ran = _run(monkeypatch, [_says("A ", "plan."), _says("In the ", "sun.")], drafts=drafts)
    assert drafts == [("A ", True), ("plan.", False), ("In the ", True), ("sun.", False)], drafts
    assert ran.said == ["In the sun."], ran.said
    ran = _run(monkeypatch, [_says("A plan."), _says("In the sun.")])
    assert ran.said == ["A plan.", "In the sun."], "a run with no draft shows its steps as they come"


def test_qe4_a_failed_step_never_stands_for_the_answer(monkeypatch):
    ran = _run(monkeypatch, [_says("A plan."), _says("Error: no such model", fails=True), _says("In the sun.")],
               drafts=[])
    assert "no such model" not in ran.calls[2]["message"] and "A plan." in ran.calls[2]["message"], ran.calls[2]
    assert [s["state"] for s in ran.turn.results["pipeline_run"]["steps"]] == ["done", "failed", "done"]
    ran = _run(monkeypatch, [_says("In the sun."), _says("Error: no such model", fails=True)], drafts=[])
    assert ran.said == ["In the sun."] and ran.store.rows[-1]["content"] == "In the sun.", ran.said
    ran = _run(monkeypatch, [_says("Error: no such model", fails=True)], drafts=[])
    assert ran.said == ["Error: no such model"] and ran.store.rows == [], "an error was saved as an answer"


def test_qe5_a_stopped_run_saves_nothing_and_gives_the_rows_back(monkeypatch):
    ran = _run(monkeypatch, [_says("A plan."), _says("In the", stops=True)], drafts=[])
    assert ran.store.rows == [] and ran.turn.rows is None
    assert "pipeline_run" not in ran.turn.results
    turn = _turn([])
    store = _Store()
    gen = P.PipelineRunner(agentic_executor=_Steps(store, _says("a", "b")), smart_router=SimpleNamespace(enabled=False))
    monkeypatch.setattr(P, "_resolve_emergency_stop", lambda: None)
    monkeypatch.setattr(P, "_resolve_resource_governor", lambda: None)
    stream = gen.execute(_pipe(P.ExecutionStep("direct")), "q", SimpleNamespace(model="m"), conversation_id="c1",
                         run=turn)
    next(stream)
    assert turn.rows is not None, "control: the rows are held while a step runs"
    stream.close()
    assert turn.rows is None and store.rows == []


def test_qe6_both_executors_hand_their_rows_to_the_run():
    import test_turn_label_contracts as tl

    mod, _wrapper, _scripted, store, _librarian, restore = tl._executor()
    try:
        offered = []
        mod._offer_to_memory = lambda *a, **k: offered.append(a)
        held = PR.HeldRows()
        run = SimpleNamespace(stop=threading.Event(), results={}, rows=held)
        tl._drive(mod.Executor().execute(tl._QUESTION, tl._routing(), refine=False, conversation_id="conv-1", run=run))
        assert list(held.pairs) == [0] and held.pairs[0]["context"] is not None, held.pairs
        assert "stored_rows" not in run.results and offered == [] and callable(held.offer)
        held.offer()
        assert len(offered) == 1, "the run's exchange is offered to the memory once it is saved"
        assert store.saved == [], "the step wrote its own exchange"
    finally:
        restore()
    from opti_oignon.agentic_executor import AgenticExecutor

    held = PR.HeldRows()
    turn = SimpleNamespace(rows=held, results={}, user_turn=None)
    agent = AgenticExecutor.__new__(AgenticExecutor)
    agent._answer_label = lambda *a, **k: (["tool"], ["tool:a"])
    agent._save_to_conversation("no-such-conversation", "q", "An answer.", "m", turn=turn, journal=False)
    assert held.pairs[0]["origin"] == "assistant+tool" and held.pairs[0]["lineage"] == ["tool:a"], held.pairs


def test_qe7_a_tool_answer_the_engine_could_not_write_is_a_failure(monkeypatch):
    class Broken:
        def generate(self, **_):
            raise RuntimeError("model 'phi' not found")

        stream = generate

    monkeypatch.setattr(TE, "_resolve_backend", lambda model: Broken())
    monkeypatch.setattr(TE, "_with_context", lambda model, messages, options: contextlib.nullcontext(options))
    executor = TE.ToolExecutor.__new__(TE.ToolExecutor)
    (words,) = executor._stream_final_response([{"role": "user", "content": "q"}], "phi")
    assert isinstance(words, TE.FailedAnswer) and "phi" in words, words
    monkeypatch.setattr(TE.ToolExecutor, "_final_messages", lambda *a, **k: [{"role": "user", "content": "q"}])
    assert isinstance(executor._generate_final_response("q", "phi", [], [], []), TE.FailedAnswer)
    source = (_PACKAGE / "agentic_executor.py").read_text(encoding="utf-8")
    assert source.count('if turn.rows is not None and getattr(result, "failed", ""):') == 2, "a tool path no longer reads the failure"
    assert source.count('and not getattr(result, "failed", "")') == 1
    for block in source.split('if turn.rows is not None and getattr(result, "failed", ""):')[1:]:
        assert block.lstrip().startswith('turn.results["stream_failed"] = True\n'), block[:80]
        assert block.split("\n")[2].strip() == "return", "the failure went on to be saved"


def _profiles(*names):
    made = [SimpleNamespace(name=name, capabilities=["general"], parameter_count=None, context_window=32768,
                            speed_tier="medium", display_name=name, task_scores={},
                            quality_tier="medium", recommended_for=[]) for name in names]
    return SimpleNamespace(loaded=True, count=len(made), list_profiles=lambda: made, get_profile=lambda name: None)


def _router(monkeypatch, installed, *names):
    monkeypatch.setattr(SR, "_installed_names", lambda: installed[0])
    router = SR.SmartRouter(profile_manager=_profiles(*names), health_monitor=None)
    monkeypatch.setattr(router, "_compute_task_score", lambda profile, task: 1.0 / len(profile.name))
    router._feedback_adapter, router._enabled = None, True
    return router


def test_qe8_only_an_installed_model_is_chosen(monkeypatch):
    installed = [frozenset({"long-name:7b"})]
    router = _router(monkeypatch, installed, "a:1b", "long-name:7b")
    assert router.select_model("direct").model == "long-name:7b", "a model that is not installed was chosen"
    installed[0] = frozenset({"a:1b", "long-name:7b"})
    assert router.select_model("direct").model == "a:1b", "the choice made before a model came was served again"
    installed[0] = None
    assert router.select_model("direct").model == "a:1b", "an unread catalogue ruled a model out"
    installed[0] = frozenset({"other:1b"})
    routing = SimpleNamespace(model="other:1b")
    assert router.override_routing(routing, "direct") is routing, "no profile is installed: the routed model stays"
    monkeypatch.undo()
    from opti_oignon import registry_clients

    monkeypatch.setattr(registry_clients, "installed_model_names", lambda: ["phi", "hf.co/x/y:Q4"])
    assert SR._installed_names() == {"phi:latest", "hf.co/x/y:Q4"}
    monkeypatch.setattr(registry_clients, "installed_model_names", lambda: None)
    assert SR._installed_names() is None


def test_qe9_the_model_the_user_picked_answers_every_step(monkeypatch):
    swap = SimpleNamespace(enabled=True, override_routing=lambda routing, kind: SimpleNamespace(model=f"best-{kind}"))
    steps = [P.ExecutionStep("direct", label="a"), P.ExecutionStep("direct", label="b", model_override="named")]
    script = [_says("one"), _says("two")]
    ran = _run(monkeypatch, script, steps=steps, drafts=[], router=swap, keep_model=True)
    assert [call["model"] for call in ran.calls] == ["base", "named"], ran.calls
    assert [s["model"] for s in ran.turn.results["pipeline_run"]["steps"]] == ["base", "named"]
    ran = _run(monkeypatch, script, steps=steps, drafts=[], router=swap)
    assert [call["model"] for call in ran.calls] == ["best-direct", "named"], ran.calls
    route = (_PACKAGE / "api" / "routes_chat.py").read_text(encoding="utf-8")
    assert route.count('keep_model=bool(getattr(request, "model", None)),') == 1


def test_qe10_a_steps_instructions_reach_its_prompt_and_its_file(monkeypatch):
    steps = [P.ExecutionStep("direct", label="Plan", instructions="Plan it."),
             P.ExecutionStep("direct", label="Write", instructions="Write it whole.")]
    ran = _run(monkeypatch, [_says("A plan."), _says("Text.")], steps=steps, drafts=[])
    first, last = (call["message"] for call in ran.calls)
    assert "Where do shallots go?" in first and "Plan it." in first and "alone" not in first, first
    assert "Where do shallots go?" in last and "A plan." in last and "Write it whole." in last, last
    assert "The user reads this answer alone" in last, last
    apart = [steps[0], P.ExecutionStep("direct", label="Write", instructions="Write it.", pass_previous_output=False)]
    ran = _run(monkeypatch, [_says("A plan."), _says("Text.")], steps=apart, drafts=[])
    assert "A plan." not in ran.calls[1]["message"], "a step that asked for no earlier output got it"
    again = P.ExecutionStep.from_dict(steps[0].to_dict())
    assert again.instructions == "Plan it." and "instructions" not in P.ExecutionStep("direct").to_dict()
    assert P.ExecutionStep("direct", instructions="x" * (P.INSTRUCTIONS_LIMIT + 1)).validate()
    from opti_oignon.api import routes_exec_pipelines as routes

    info = routes._pipeline_to_info(_pipe(*steps))
    assert [step.instructions for step in info.steps] == ["Plan it.", "Write it whole."]
    source = Path(routes.__file__).read_text(encoding="utf-8")
    assert source.count("instructions=s.instructions,") == 3, "a route drops the instructions"


def test_qe11_the_built_in_pipelines_say_what_each_step_does(tmp_path):
    store = P.PipelineStore(data_dir=tmp_path)
    built = {one.id: one for one in store.list_builtin()}
    assert set(built) == {"code-expert", "creative-writer", "research-assistant", "thorough-analyst",
                          "code-with-tests", "data-analysis", "complex-debug", "scientific-writing"}, sorted(built)
    for one in built.values():
        assert one.validate() == [] and one.description.strip(), one.id
        for step in one.steps:
            own = step.step_type in P._OWN_ENGINE_STEPS
            assert own or step.instructions.strip(), f"{one.id}: {step.label} has no instructions"


def test_qe12_the_record_reads_back_in_its_closed_shape_and_is_encrypted(monkeypatch):
    import opti_oignon.conversation as conversation

    step = {"index": 0, "label": "Plan", "step_type": "direct", "state": "done", "model": "m", "reason": None,
            "duration_ms": 12, "output": "A plan."}
    record = {"id": "garden", "name": "Garden notes", "steps": [step]}
    assert PR.clean(record) == record
    assert PR.clean({**record, "other": 1, "steps": [{**step, "path": "/x"}, {**step, "state": "eaten"}, 3]}) == record
    for wrong in (None, [], {}, {"steps": "x"}, {"steps": []}, {"steps": [{"state": "done"}]}):
        assert PR.clean(wrong) is None, wrong
    monkeypatch.setattr(conversation, "_encrypt", lambda text: "sealed:" + text[::-1])
    monkeypatch.setattr(conversation, "_decrypt", lambda text: text[len("sealed:"):][::-1])
    kept = conversation._sealed_metadata({PR.KEY: record, "model": "m"})
    assert "A plan." not in kept and '"model": "m"' in kept, kept
    assert conversation._opened_metadata(json.loads(kept)) == {PR.KEY: record, "model": "m"}


def test_qe13_the_page_reads_the_record_and_nothing_else_of_the_metadata():
    import test_project_facts_contracts as pq

    facts = pq.PF.facts("rag", 2, "")
    assert pq._done(facts).get("project_context") == facts and "project_context" not in pq._done(None)
    assert pq._plain_done(facts).get("project_context") == facts
    read = pq._messages([{"model": "m", "project_context": facts, "secret": 1}, {"model": "m"}, None])
    assert [m["project_context"] for m in read] == [facts, None, None], read
    assert all(set(m) == {"id", "role", "content", "timestamp", "model", "token_estimate", "project_context",
                          "web_sources", "plugin_text", "pipeline_run"} for m in read), read[0]
    from opti_oignon.api import routes_conversations as routes

    record = {"id": "g", "name": "G", "steps": [{"index": 0, "state": "done", "output": "A plan.", "path": "/x"}]}
    got = routes._pipeline_run_of(SimpleNamespace(metadata={PR.KEY: record}))
    assert got == PR.clean(record) and "path" not in got["steps"][0], got
    assert routes._pipeline_run_of(SimpleNamespace(metadata=None)) is None


def test_qe14_the_two_rows_of_a_run_name_their_origin():
    import test_turn_origin_contracts as ot

    named, defaulted, forwarded, _selftest, inserts = ot._census()
    expected = {**ot._NAMED, "opti_oignon/executor.py": 6, "opti_oignon/pipeline_record.py": 2}
    assert dict(named) == expected, f"the sites that name an origin: {dict(named)}"
    assert set(defaulted) == ot._DEFAULTED, dict(defaulted)
    assert dict(forwarded) == {"opti_oignon/conversation.py": 1}, dict(forwarded)
    assert len(inserts) >= 5 and all(has for _rel, _line, has in inserts), inserts


def test_qe15_the_runs_are_listed_newest_first_without_their_texts(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import opti_oignon.conversation as conversation
    import opti_oignon.conversation_branches as branches
    from opti_oignon.api import routes_exec_pipelines as routes

    # A deleted chat is forgotten by its branches too: a store of this test's own, whatever ran before it.
    monkeypatch.setattr(branches, "branch_manager", branches.ConversationBranchManager(db_path=tmp_path / "b.db"))
    # And by the audit of the sandbox: one of this test's own, never the one an application that runs beside it keeps.
    audit = importlib.import_module("opti_oignon.sandbox_manager").AuditLog(str(tmp_path / "audit.db"))
    monkeypatch.setattr("opti_oignon.sandbox_manager.forget_conversation", audit.forget_conversation)
    store = conversation.ConversationManager(db_path=tmp_path / "c.db")
    steps = [{"index": 0, "label": "Plan", "step_type": "direct", "state": "done", "model": "m", "reason": None,
              "duration_ms": 12, "output": "A plan."}]
    names, chats = ("First", "Second", "Third"), []
    for name in names:
        chat = store.create_conversation(title=f"About {name}")
        chats.append(chat.id)
        store.add_message(chat.id, "user", 'I typed "pipeline_run" myself.')
        store.add_message(chat.id, "assistant", "Answer.", metadata={PR.KEY: {"id": "g", "name": name, "steps": steps}})
    store.add_message(chats[0], "user", "And then?")
    store.add_message(chats[0], "assistant", "A plain answer.", metadata={"note": "pipeline_run"})
    runs = PR.recent(store)
    assert [run["name"] for run in runs] == ["Third", "Second", "First"], runs
    assert [run["title"] for run in runs] == ["About Third", "About Second", "About First"]
    assert [run["conversation_id"] for run in runs] == chats[::-1]
    assert all(step["output"] == "" and step["state"] == "done" for run in runs for step in run["steps"])
    assert [run["name"] for run in PR.recent(store, 1)] == ["Third"]
    assert store.set_aside_last_turn(chats[2]) and [r["name"] for r in PR.recent(store)] == ["Second", "First"]
    store.delete_conversation(chats[1])
    assert [run["name"] for run in PR.recent(store)] == ["First"]

    monkeypatch.setattr(conversation, "conversation_manager", store)
    app = FastAPI()
    app.include_router(routes.router)
    got = TestClient(app).get("/api/execution-pipelines/runs")
    assert got.status_code == 200 and [run["name"] for run in got.json()] == ["First"], got.text
    assert "A plan." not in got.text and "output" not in got.text
    monkeypatch.setattr(store, "answers_keeping", lambda *_: 1 / 0)
    assert TestClient(app).get("/api/execution-pipelines/runs").status_code == 503


_V3, _V4 = (f"tests/executor_golden/{one}/tool_path_off.json" for one in ("v3", "v4"))
_TOOL_PATH_OFF_V4 = "bf457941cda45847035987634bb1e5217570fb587e91be266f1e2f3d024ad8d1"


def _tool_path_off(monkeypatch):
    import test_tool_path_off_golden_contracts as suite

    monkeypatch.setattr(suite, "_GOLDEN_SHA256", _TOOL_PATH_OFF_V4)
    assert suite._FIXTURE.relative_to(_TREE).as_posix() == _V4
    return suite


def test_qe16_every_tool_path_case_does_what_the_v4_golden_holds(monkeypatch):
    """sw8 of tests/test_shown_while_written_contracts.py on the v4 golden, and what moved from v3, case by case."""
    _tool_path_off(monkeypatch).test_jw33a_every_case_sends_admits_asks_saves_and_yields_what_the_golden_holds()
    was, now = (json.loads((_TREE / one).read_text(encoding="ascii"))["cases"] for one in (_V3, _V4))
    assert list(was) == list(now)
    assert [name for name in was if was[name] != now[name]] == ["exec-pipeline/one-step"], "a chat moved with it"
    step = now["exec-pipeline/one-step"]["turns"][0]
    assert step["results"].pop("pipeline_run")["steps"][0]["label"] == "Read the notes"
    held = json.dumps(now["exec-pipeline/one-step"])
    assert held.count('"instructions": "", ') == 2
    assert json.loads(held.replace('"instructions": "", ', "")) == was["exec-pipeline/one-step"], "nothing else moved"


def test_qe17_a_check_on_an_absent_v4_golden_file_fails_by_name_and_creates_nothing(tmp_path, monkeypatch, capsys):
    """sw9 of tests/test_shown_while_written_contracts.py, its assertions kept, the v4 file named."""
    import sys

    suite = _tool_path_off(monkeypatch)
    golden, fixture = suite.golden, suite._FIXTURE
    captured = dict(suite._capture())
    monkeypatch.setattr(golden, "capture_in_children", lambda *args, **kwargs: dict(captured))
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    missing = tmp_path / "executor_golden" / "v4" / fixture.name
    monkeypatch.setattr(golden, "FIXTURE", missing)
    assert golden.main(["--check"]) == 1, "a check on an absent golden file did not fail"
    assert capsys.readouterr().out.splitlines()[-1:] == ["golden: ABSENT"], "the check did not name the absence"
    assert list(tmp_path.iterdir()) == [], "a check created something where the golden file would be"
    text = fixture.read_text(encoding="ascii")
    assert golden.compare(text, missing) == "absent"
    with pytest.raises(AssertionError, match="the golden file is missing"):
        suite._pinned(missing)
    monkeypatch.setattr(golden, "FIXTURE", fixture)
    assert golden.main(["--check"]) == 0 and capsys.readouterr().out.splitlines()[-1:] == ["golden: same"], (
        "control: a check on the golden file in the tree agrees")
    assert golden.compare(text + "\n") == "differs", "control: a different text is a difference"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_qe18_a_web_search_refused_once_is_refused_for_the_whole_turn(monkeypatch):
    import importlib

    from opti_oignon import provenance
    from opti_oignon.api import routes_chat as rc
    from opti_oignon.tool_call_approval import ToolCallApprovalManager

    # The package gives its shared instance under the module's name.
    executor = importlib.import_module("opti_oignon.executor")
    monkeypatch.setattr(provenance, "machine_mode", lambda: provenance.MODE_DAILY)
    words = "Two sentences about a shallot in winter."
    claim = SimpleNamespace(content=words, origin="typed", segments=((0, len(words), "typed"),),
                            parts_for=lambda text: ("typed", []))
    for answer, sends in (("deny", False), ("approve", True), ("no answer", False)):
        manager = ToolCallApprovalManager()
        manager._reaper_active = True
        turn = rc.ChatTurn("c1")
        turn.user_turn = claim

        def emit(event, manager=manager, answer=answer):
            if event[0] == "tool_call_pending" and answer != "no answer":
                getattr(manager, answer)(event[1]["approval_id"])

        turn.demand = rc._make_approval_hook(manager, turn, "c1", emit, 0.05 if answer == "no answer" else 30)
        assert executor._gated_search_query(words, claim, turn) == (words, None), "control: typed words are sent"
        assert turn.demand("read_file", {"path": "a"}) is sends
        assert executor._gated_search_query(words, claim, turn) == (words, None), "another tool's refusal stopped it"
        assert turn.demand("web_search", {"query": "winter shallots"}) is sends
        query, refusal = executor._gated_search_query(words, claim, turn)
        assert query == words and (refusal is None) is sends, (answer, refusal)
        assert sends or "not allowed" in refusal, refusal
        # What the model asks for by itself reads the same refusal, even in the user's own words.
        asked = provenance.check("web_search", {"query": words}, provenance.TurnProvenance.of_user_turn(
            claim, demand=turn.demand), mode=provenance.MODE_DAILY)
        assert asked.allowed is sends and (sends or "did not allow" in asked.message), (answer, asked)
        assert provenance.check("current_time", {}, provenance.TurnProvenance(demand=turn.demand),
                                mode=provenance.MODE_DAILY).allowed, "a tool that sends nothing was refused too"
        again = rc.ChatTurn("c1")
        again.demand = rc._make_approval_hook(manager, again, "c1", emit, 30)
        assert executor._gated_search_query(words, claim, again)[1] is None, "the next message kept the refusal"


def test_qe19_what_the_turn_sets_reaches_a_tool_run_on_the_journal():
    """With the onion on, the tools run in the thread that streams: the turn's sandbox is there too."""
    from contextvars import ContextVar

    import _onion_tool_world as tw

    sandbox, seen = ContextVar("a_turns_sandbox", default=None), []
    world, close = tw.open_tools(script=(tw.call(tw.READ), tw.say(tw.FINAL)), gov={})
    try:
        tool = world.tools.registry.get("read_file")
        scripted = tool.handler

        def reads(**arguments):
            seen.append((sandbox.get(), threading.current_thread() is caller))
            return scripted(**arguments)

        tool.handler = reads
        caller, mark = threading.current_thread(), sandbox.set("this turn's")
        try:
            tw.run_turns(world, (("conv-1", "What do my notes say?", {}),))
        finally:
            sandbox.reset(mark)
    finally:
        close()
    assert seen == [("this turn's", False)], ("the tool ran without what the turn set for it", seen)


def test_qe20_a_step_with_no_answer_costs_the_run_nothing_of_what_it_has(monkeypatch):
    queued = _says("[Ollama is offline]", sets={"offline_queued": True}, no_row=True)
    ran = _run(monkeypatch, [_says("A plan."), queued, _says("In the sun.")])
    assert [step["state"] for step in ran.store.rows[1]["metadata"][PR.KEY]["steps"]] == ["done", "failed", "done"]
    assert "offline" not in ran.calls[2]["message"], "the notice was handed to the next step"
    assert ran.store.rows[1]["content"] == "In the sun."
    ran = _run(monkeypatch, [_says("A plan."), queued])
    assert [row["content"] for row in ran.store.rows] == ["Where do shallots go?", "A plan."]
    # A step said done that kept no row: the run keeps the answer before it.
    ran = _run(monkeypatch, [_says("A plan."), _says("Lost.", no_row=True)])
    assert [row["content"] for row in ran.store.rows] == ["Where do shallots go?", "A plan."]
    assert _run(monkeypatch, [_says("Lost.", no_row=True)]).store.rows == []


def test_qe21_a_step_whose_call_raises_is_a_failed_step(monkeypatch):
    from opti_oignon import inference_backend
    from opti_oignon.agentic_executor import AgenticExecutor, _Turn

    monkeypatch.setattr(inference_backend.OllamaBackend, "health_check", lambda self: False)

    class Raises:
        def execute(self, **_):
            raise RuntimeError("the engine left")
            yield

    agent = AgenticExecutor(executor=Raises(), default_model="m")
    agent._journal_switch = lambda conversation_id: False
    routing = SimpleNamespace(model="m", images=None)
    ways = {
        "direct": lambda turn: agent._execute_direct_pipeline("q", routing, None, None, think=False,
                                                              web_search=False, verify_code=False, turn=turn),
        "think": lambda turn: agent._execute_think_tools_pipeline("q", routing, None, None, None, turn=turn),
        "correct": lambda turn: agent._execute_self_correct_pipeline("q", routing, None, None, turn=turn),
    }
    for name, way in ways.items():
        for rows in (PR.HeldRows(), None):
            run = SimpleNamespace(stop=threading.Event(), results={}, rows=rows)
            said = "".join(piece for piece in way(_Turn(run)) if isinstance(piece, str))
            assert "the engine left" in said, (name, said)
            assert bool(run.results.get("stream_failed")) is (rows is not None), (name, rows, run.results)


def test_qe22_a_reasoning_no_model_answered_is_a_failed_step(monkeypatch):
    from opti_oignon import inference_backend, reasoning
    from opti_oignon.agentic_executor import AgenticExecutor, _Turn

    monkeypatch.setattr(inference_backend.OllamaBackend, "health_check", lambda self: False)

    plan = json.dumps([{"title": "Soil", "question": "Soil?"}])

    def engine(answer):
        made = reasoning.ReasoningEngine(config=reasoning.ReasoningConfig(), default_model="m")
        calls = []

        def call(messages, model=None, temperature=None, **_):
            calls.append(messages)
            said = answer(len(calls))
            if isinstance(said, Exception):
                raise said
            return said

        made._call_llm = call
        return made

    gone = RuntimeError("model 'phi' not found")
    assert engine(lambda n: gone).decompose_and_solve("q").failed == str(gone)
    assert engine(lambda n: gone).tree_of_thought("q").failed == str(gone)
    assert engine(lambda n: gone).self_consistency("q").failed
    whole = engine(lambda n: plan if n == 1 else f"answer {n}").decompose_and_solve("q")
    assert whole.failed == "" and whole.final_answer == "answer 3", whole
    kept = engine(lambda n: {1: plan, 2: "In the sun."}.get(n, gone)).decompose_and_solve("q")
    assert kept.failed == "" and "In the sun." in kept.final_answer, "what was solved is an answer"
    for answer, fails in ((lambda n: gone, True), (lambda n: plan if n == 1 else "fine", False)):
        agent = AgenticExecutor(executor=SimpleNamespace(), reasoning_engine=engine(answer), default_model="m")
        held = PR.HeldRows()
        # The run carries an earlier step's result.
        run = SimpleNamespace(stop=threading.Event(), rows=held, user_turn=None,
                              results={"reasoning_result": SimpleNamespace(failed="an earlier step's")})
        list(agent._execute_reasoning_pipeline("q", SimpleNamespace(model="m"), "c1", None, turn=_Turn(run)))
        assert bool(run.results.get("stream_failed")) is fails and bool(held.pairs) is not fails, run.results


def test_qe23_an_answer_a_pipeline_wrote_is_asked_of_it_again(monkeypatch):
    import asyncio

    from opti_oignon.api import routes_auth
    from opti_oignon.api import routes_chat as rc

    record = {"id": "garden", "name": "Garden notes", "steps": [{"index": 0, "state": "done", "output": "A plan."}]}
    asked, sent, aside = [], [], []

    class Socket:
        client = headers = query_params = cookies = None

        def __init__(self, payload):
            self.payload = payload

        async def accept(self, *a, **k): ...
        async def close(self, *a, **k): ...

        async def receive_json(self):
            return self.payload

        async def send_json(self, data):
            sent.append(data)

    def conversation(metadata):
        rows = [SimpleNamespace(role="user", content="Where do shallots go?", model=None, metadata={}),
                SimpleNamespace(role="assistant", content="In the sun.", model="phi", metadata=metadata)]
        return SimpleNamespace(
            get_conversation=lambda c: SimpleNamespace(id=c, model="phi"), is_aside=lambda c: False,
            get_messages=lambda c: rows, set_aside_last_turn=lambda c: aside.append(c) or True)

    async def let_in(websocket):
        return {"username": "local"}

    async def stream(websocket, conv_id, message, request, **_):
        asked.append((message, request.exec_pipeline, request.model))

    monkeypatch.setattr(routes_auth, "authenticate_websocket", let_in)
    monkeypatch.setattr(rc, "_stream_response", stream)
    monkeypatch.setattr(rc, "_stored_user_turn", lambda *a: None)
    monkeypatch.setattr(rc, "CONVERSATION_AVAILABLE", True)
    monkeypatch.setattr(rc, "_emergency_stop", None)

    def retry(metadata, known=("garden",), **more):
        monkeypatch.setattr(rc, "conversation_manager", conversation(metadata))
        monkeypatch.setattr(rc, "get_pipeline_store",
                            lambda: SimpleNamespace(get=lambda i: SimpleNamespace(id=i) if i in known else None))
        asyncio.run(rc.chat_retry(Socket({"conversation_id": "c1", **more})))

    question = "Where do shallots go?"
    retry({PR.KEY: record})
    retry({PR.KEY: record}, model="big")
    retry({})
    assert asked == [(question, "garden", None), (question, "garden", "big"), (question, None, "phi")], asked
    asked.clear(), aside.clear(), sent.clear()
    retry({PR.KEY: record}, known=())
    assert asked == [] and aside == [], "the answer was set aside for a pipeline that is gone"
    assert "Garden notes" in str(sent) and "nothing was asked again" in str(sent), sent
