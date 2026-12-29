#!/usr/bin/env python3
"""Contracts for the one more request made of a model whose answer cites without its complete sentences.

  * WA1 -- WHAT IS ASKED: each lacking citation by its number, its file and what the answer stated; a sentence given
    whole, or in part, asks nothing.
  * WA2 -- ONLY A PROOF IS KEPT of the reply: a complete sentence found in a passage takes the entry's place, said
    ``asked``; NONE, invented words, a part of a sentence, or a number never asked change nothing.
  * WA3 -- THE TURN ASKS ONCE, the onion on or off: same model, same context, same messages, no thinking; the answer
    is saved as it was given, and what was found beside it.
  * WA4 -- WHAT DOES NOT ASK: the preference off, a window with no room; a request that fails, or a stop while it
    runs, leaves the answer whole and saved.
  * WA5 -- SAID ON THE PAGE: the status line, the sentence given afterwards, the switch on like the server.
  * WA6 -- THE AGENT'S LOOP takes one round more for ``on_final``, inside its cap, never two; the first answer stands
    when nothing comes of it; without ``on_final`` the run is as it was.
  * WA7 -- THE AGENT'S RUN ASKS for citations that do not hold, names them without the files' words, keeps the better
    of the two answers, and says it asked; not when the preference is off.
  * WA8 -- THE TERMINAL SAYS IT: that it asked, and the check's verdict after the answer.
  * WA9 -- A MODEL WITH TOOLS IS ASKED TOO, the onion on or off, thinking first or not, a tool run or not: over what
    its answer was given, the same tools offered where they were, none run, the answer saved once and as given.

Local-only (the public distribution ships no tests). No engine, no network."""
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_tool_world as tw  # noqa: E402
import _onion_window_world as w  # noqa: E402
import test_answer_quotations_contracts as aq  # noqa: E402
import test_chat_loader_contracts as _ld  # noqa: E402
import test_citation_gate_contracts as ci  # noqa: E402
import test_oo_code_contracts as co  # noqa: E402
import test_project_facts_contracts as pq  # noqa: E402
import test_web_sources_contracts as wq  # noqa: E402
from _frontend import ssr  # noqa: E402
from _isolation import REPO  # noqa: E402
from test_citation_gate_contracts import no_engine, owned  # noqa: E402,F401

from opti_oignon import quotations  # noqa: E402
from opti_oignon.agent import loop as agent_loop  # noqa: E402
from opti_oignon.mycelium import gate, passage  # noqa: E402

BUDGET_S = {
    "test_wa1_what_is_asked": 2.0,
    "test_wa2_only_a_proof_is_kept": 2.0,
    "test_wa3_the_turn_asks_once[on]": 20.0,
    "test_wa3_the_turn_asks_once[off]": 20.0,
    "test_wa4_what_does_not_ask": 30.0,
    "test_wa5_said_on_the_page": 15.0,
    "test_wa6_the_loop_takes_one_round_more": 4.0,
    "test_wa7_the_agents_run_asks": 20.0,
    "test_wa8_the_terminal_says_it": 4.0,
    "test_wa9_a_model_with_tools_is_asked_too[on-tools]": 20.0,
    "test_wa9_a_model_with_tools_is_asked_too[on-think]": 20.0,
    "test_wa9_a_model_with_tools_is_asked_too[off-tools]": 20.0,
    "test_wa9_a_model_with_tools_is_asked_too[off-think]": 20.0,
}
PAPER = "My paper (v2).pdf"
LACKS = 'They sleep by day [notes.docx]. The calls "were heard from very far" [My paper (v2).pdf]. ' + aq.ANSWER
REPLY = '1. "Bats sleep by day." [notes.docx]\n2. "The calls were loud." [My paper (v2).pdf, lines 13-13]'


def _checked(answer):
    held, told = quotations.given(aq._messages()), []
    return quotations.check(answer, held, told), told, held


def test_wa1_what_is_asked():
    found, told, _held = _checked(LACKS)
    assert [one["state"] for one in found] == ["unquoted", "absent", "whole"] and len(told) == 3, (found, told)
    rows = [row for row in quotations.ask(found, told).splitlines() if row[:2] in ("1.", "2.", "3.")]
    assert len(rows) == 2 and rows[0].startswith("1. your quotation number 1: They sleep by day"), rows
    assert rows[1].startswith("2. your quotation number 2: The calls") and "sleep" not in rows[1], rows
    assert "notes.docx" not in quotations.ask(found, told), "a file's name, anyone's words, spoken as the application"
    for whole in (aq.ANSWER, 'Loud: "calls were loud" [My paper (v2).pdf, lines 13-13].'):
        assert quotations.ask(*_checked(whole)[:2]) == "", whole
    found, told, _held = _checked("It is a good question.")
    assert "1. your whole answer" in quotations.ask(found, told), quotations.ask(found, told)
    many = [dict(found[0], name=f"f{n}.md") for n in range(20)]
    assert "6. your quotation number 6" in quotations.ask(many, []) and "7." not in quotations.ask(many, [])


def test_wa2_only_a_proof_is_kept():
    found, told, held = _checked(LACKS)
    # The words of no passage the answer quoted stay said: the sentence given afterwards comes beside them.
    assert found[1]["state"] == "absent" and quotations.completed(found, told, REPLY, held) == [
        dict(aq._entry("whole", "notes.docx", "Bats sleep by day.", at=found[0]["at"]), asked=True), found[1],
        dict(aq._entry("whole", PAPER, "The calls were loud.", 13, 13, "page 4", at=found[1]["at"]), asked=True), found[2]]
    for nothing in ("", None, "1. NONE\n2. NONE", '1. "Bats sleep all winter long." [notes.docx]',
                    '1. "sleep by day" [notes.docx]', '7. "Bats sleep by day." [notes.docx]',
                    '3. "The calls were loud." [My paper (v2).pdf]', "Bats sleep by day."):
        assert quotations.completed(found, told, nothing, held) is found, nothing
    one = quotations.completed(found, told, '1. NONE\n2) "They fly at night." [notes.docx]', held)
    assert [e["state"] for e in one] == ["unquoted", "absent", "whole", "whole"] and one[2]["moved"], one
    twice = quotations.completed(found, told, REPLY.splitlines()[0] + '\n2. "Bats sleep by day." [notes.docx]', held)
    assert [e["state"] for e in twice] == ["whole", "absent", "whole", "whole"], twice
    # What the answer stated is still set beside the sentence it was given.
    found, told, held = _checked("The roost held 50 animals [My paper (v2).pdf].")
    [kept] = quotations.completed(found, told, '1. "The roost held forty animals." [My paper (v2).pdf]', held)
    assert kept["asked"] and [(d["statement"], d["sentence"]) for d in kept["differs"]] == [("50", "")], kept
    assert quotations.clean([kept]) == [kept] and "asked" not in quotations.clean([dict(kept, asked="yes")])[0]


def _turn(monkeypatch, answer, reply, onion=False, preference=None, leaves=False, **more):
    """One project turn: the engine's first answer, then what it replies when asked again (called when callable)."""
    rules = (gate, passage)
    monkeypatch.setattr(quotations, "_rules", lambda: rules)      # the turn's world holds no Mycelium of its own
    monkeypatch.setattr(quotations, "asks_again", (lambda: True) if preference is None else preference)
    world, close = w.open_world(journal={"enabled": onion}, gov={}, projects=True, web=True, **more)
    try:
        module = world.executor_module
        module._project_facts, module._web_sources, module._quotations = pq.PF, wq.WS, quotations
        world.projects.build_context = lambda *a, **k: SimpleNamespace(
            context_text=aq.TEXT, chunks_used=2, total_tokens_estimate=12, source="mycelium", said="",
            passage_starts=aq.STARTS)
        chat, texts = type(world.scripted).chat, [answer, reply]

        def answered(self, *args, **kwargs):
            list(chat(self, *args, **kwargs))
            text = texts.pop(0)
            text = text(world) if callable(text) else text
            return iter([{"message": {"content": text}, "done": True}])

        type(world.scripted).chat = answered
        try:
            if leaves:
                monkeypatch.setattr(module, "_KEEPALIVE_S", 0.1)
                monkeypatch.setattr(module, "time", time)       # the world's clock stands still
                run = SimpleNamespace(stop=threading.Event(), results={})
                run.user_turn = module.user_turn(w.FIRST, w.FIRST, (), ())
                stream = module.Executor().execute(w.FIRST, w.routing(), refine=False, conversation_id="conv-1", run=run,
                                                   on_status=lambda line: None)
                while next(stream) != answer:
                    pass
                assert next(stream) == "" and len(w.sent(world)) == 2, "it does not wait there"
                stream.close()
                return {"trace": world.trace.turns[-1], "results": run.results}, w.sent(world)
            record = w.run_turns(world, (("conv-1", w.FIRST, {}),))[0]
        finally:
            type(world.scripted).chat = chat
        return record, w.sent(world)
    finally:
        close()


ASKED = [dict(aq._entry("whole", "notes.docx", "Bats sleep by day.", at=[0, 17]), asked=True)]
SHORT = "They sleep by day [notes.docx]."


@pytest.mark.parametrize("onion", (True, False), ids=("on", "off"))
def test_wa3_the_turn_asks_once(onion, monkeypatch):
    record, sent = _turn(monkeypatch, SHORT, REPLY.splitlines()[0], onion)
    assert len(sent) == 2, [len(one["messages"]) for one in sent]
    first, second = sent
    assert second["messages"][:-2] == first["messages"], "the context is read again"
    assert second["messages"][-2] == {"role": "assistant", "content": SHORT}
    assert second["messages"][-1]["role"] == "user" and "1. your quotation number 1" in second["messages"][-1]["content"]
    assert second["model"] == first["model"] and second["options"]["num_ctx"] == first["options"]["num_ctx"], sent
    assert second.get("keep_alive") == first.get("keep_alive") and not second.get("think"), second
    assert second["options"]["num_predict"] <= 700 and second["options"]["temperature"] == 0.0, second["options"]
    assert record["results"]["quotations"] == ASKED, record["results"]
    assert "".join(record["yields"]).strip() == SHORT, record["yields"]
    [kept] = wq._answers(record)
    assert kept["quotations"] == ASKED, kept
    assert record["statuses"].count("[>] Asking for the sentences the answer cites") == 1, record["statuses"]
    record, sent = _turn(monkeypatch, aq.ANSWER, "never asked", onion)
    assert len(sent) == 1 and record["results"]["quotations"] == aq.KEPT, record["results"]


def test_wa4_what_does_not_ask(monkeypatch):
    plain = [aq._entry("unquoted", "notes.docx", at=[0, 17])]

    def fails(world):
        raise RuntimeError("the engine went away")

    def stops(world):
        world.run.stop.set()
        return REPLY

    for said, count, more in (("never asked", 1, {"preference": lambda: False}), (fails, 2, {}), (stops, 2, {}),
                              ("1. NONE", 2, {})):
        record, sent = _turn(monkeypatch, SHORT, said, **more)
        assert len(sent) == count, (said, len(sent))
        assert record["results"]["quotations"] == plain, (said, record["results"])
        assert "".join(record["yields"]).strip() == SHORT and [
            one["quotations"] for one in wq._answers(record)] == [plain], (said, record["yields"])
    long = SHORT + " word" * 20000
    record, sent = _turn(monkeypatch, long, "never asked")
    assert len(sent) == 1 and record["results"]["quotations"] == plain, len(sent)
    # A caller that leaves while it waits: the answer is saved all the same.
    record, sent = _turn(monkeypatch, SHORT, lambda world: time.sleep(0.6) or REPLY, leaves=True)
    assert len(sent) == 2 and [one["quotations"] for one in wq._answers(record)] == [plain], record
    from opti_oignon.config import config

    monkeypatch.undo()
    for stored, want in ((None, True), (True, True), (False, False)):
        monkeypatch.setattr(config, "get_user_preference",
                            lambda key, default=None, stored=stored: default if stored is None else stored)
        assert quotations.asks_again() is want, stored


def test_wa5_said_on_the_page():
    html = ssr().render("frontend/src/lib/components/chat/Quotations.svelte", {"entries": ASKED}).html
    assert "found by asking the model once more" in html and "Bats sleep by day." in html, html
    plain = ssr().render("frontend/src/lib/components/chat/Quotations.svelte", {"entries": aq.KEPT}).html
    assert "once more" not in plain, plain
    words = (REPO / _ld._WORDS).read_text(encoding="utf-8")
    assert r"Asking for the sentences the answer cites$/, 'citing']" in words and "citing: '" in words
    # Under the reply, already written, while its model is asked; gone once it ends, and said once.
    status = {"type": "status", "metadata": {"message": "[>] Asking for the sentences the answer cites"}}
    events = [["start", 0, None], ["frame", 10, {"type": "token", "content": "They"}], ["frame", 20, status],
              ["frame", 30, status], ["frame", 40, {"type": "done", "metadata": {}}]]
    said = [step["said"] for step in _ld._node("replay", events)]
    line = "Asking for the sentences the reply cites"
    assert [sum(line in one for one in step) for step in said] == [0, 0, 1, 0, 0], said
    states = _ld._node("states", {"before": events[:2], "asks": events[:4], "ended": events})
    shown = {name: line in ssr().render("frontend/src/lib/components/chat/CitingLine.svelte", {"loader": state}).html
             for name, state in states.items()}
    assert shown == {"before": False, "asks": True, "ended": False}, shown
    page = (REPO / "frontend/src/routes/(app)/(use)/chat/[id]/+page.svelte").read_text(encoding="utf-8")
    assert page.index("isStreaming={true}") < page.index("<CitingLine {loader} />") < page.index("<ReplyBeetle {loader}")
    screen = (REPO / "frontend/src/lib/components/settings/sections/ConversationDefaults.svelte").read_text(
        encoding="utf-8")
    key = quotations.PREFERENCE
    for part in ("let citationsAskAgain = true;", f"(data.user?.{key} as boolean) ?? true;",
                 f"updateSetting('{key}', true)", "bind:checked={citationsAskAgain}",
                 f"saveSetting('{key}', citationsAskAgain,"):
        assert screen.count(part) == 1, part


def _loop(replies, on_final=None, **more):
    left, seen, events = list(replies), [], []

    def model(messages, tools=None):
        seen.append([dict(one) for one in messages])
        said = left.pop(0)
        if isinstance(said, Exception):
            raise said
        return {"message": said if isinstance(said, dict) else {"content": said, "tool_calls": None}}

    kwargs = {"on_final": on_final} if on_final is not None else {}
    result = agent_loop.run("task", model_client=model, mode="daily", include_memory=False,
                            on_event=lambda event: events.append((event.kind, event.data)), **kwargs, **more)
    return result, seen, events


def test_wa6_the_loop_takes_one_round_more():
    asked = []

    def again(text, more):
        asked.append((text, more))
        return ("first" if text == "worse" else text), "cite it"

    result, seen, events = _loop(["first", "second"], again, max_rounds=6)
    assert (result.final_text, result.stop_reason, result.rounds) == ("second", "done", 2), result
    assert asked == [("first", True), ("second", False)] and len(seen) == 2, "asked more than once"
    assert seen[1][-2:] == [{"role": "assistant", "content": "first"}, {"role": "user", "content": "cite it"}], seen[1]
    kinds = [kind for kind, _data in events]
    assert kinds.count("asked_again") == 1 and kinds.count("done") == 1, kinds
    assert [data for kind, data in events if kind == "done"] == [{"final_text": "second"}], events
    assert result.messages[-1]["content"] == "second"

    # Nothing better comes of it: the first answer stands, the run is no failure, and nothing more is done.
    ran = []
    call = {"content": "", "tool_calls": [{"function": {"name": "bash", "arguments": {"command": "touch x"}}}]}
    for second in ("worse", RuntimeError("gone"), "", call):
        result, seen, events = _loop(["first", second, "third"], again, max_rounds=12,
                                     tool_handlers={"bash": lambda arguments: ran.append(arguments) or "ok"})
        assert (result.final_text, result.stop_reason, len(seen)) == ("first", "done", 2) and not ran, (second, result)
        assert [k for k, _ in events if k in ("error", "aborted", "done", "tool_result")] == ["done"], events
        assert result.messages[-1] == {"role": "assistant", "content": "first"}, "the verifier would read another answer"

    # No round left, a hook that fails, no hook.
    result, seen, _events = _loop(["first"], again, max_rounds=1)
    assert (result.final_text, len(seen)) == ("first", 1), result

    def broken(text, more):
        raise RuntimeError("no")

    for hook in (broken, None):
        result, seen, events = _loop(["first"], hook, max_rounds=6)
        assert (result.final_text, len(seen)) == ("first", 1) and "asked_again" not in [k for k, _ in events], result


def _agent(owned, tmp_path, monkeypatch, answers, corpus, preference=True):  # noqa: F811
    """A run of the real loop: its model searches once, then gives ``answers`` in turn."""
    from opti_oignon.api import routes_agent

    root = ci._folder(tmp_path / "src", {"budget.py": ci.BUDGET})
    ci._index(owned, corpus, root)
    monkeypatch.setattr(quotations, "asks_again", lambda: preference)
    sent, left = [], list(answers)

    def model(messages, tools=None):
        sent.append([dict(one) for one in messages])
        if len(sent) == 1:
            return {"message": {"content": "", "tool_calls": [
                {"function": {"name": "mycelium_search", "arguments": {"query": "turn_budget", "k": 1}}}]}}
        return {"message": {"content": left.pop(0), "tool_calls": None}}

    manager, recorder = routes_agent.AgentRunManager(), ci._Recorder()
    manager.subscribe(recorder)
    assert manager.start("find the budget", model_client=model, mode="daily", sandbox=ci._cloned(tmp_path, "s1", root),
                         include_memory=False, consult=False).get("started") is True
    manager.join(timeout=10.0)
    [done] = recorder.done()
    return done["data"]["final_text"], [one[-1]["content"] for one in sent[2:]], manager


def test_wa7_the_agents_run_asks(owned, tmp_path, monkeypatch):  # noqa: F811
    line = ci.BUDGET.splitlines()[5].strip()
    bare = "The limit is set there [budget.py:6]."
    whole = f'The limit is set there: "{line}" [budget.py:6].'
    final, asked, manager = _agent(owned, tmp_path / "a", monkeypatch, [bare, whole], "wa_a")
    assert final.startswith(whole + "\n\n") and "its second answer is kept" in final, final
    [request] = asked
    assert "your citation number 1, lines 6: no complete sentence is quoted" in request, request
    assert line not in request and "budget.py" not in request and "quote the complete source sentence" in request, request
    assert manager._first_answer is None and not manager._second_kept, "the first answer outlived its run"
    # The second is worse: it dropped its citation, or answers in a word, or says nothing.
    for n, second in enumerate(("The limit is what it is, and the budget too.", "Sorry.", "")):
        final, asked, _ = _agent(owned, tmp_path / f"b{n}", monkeypatch, [bare, second], f"wa_b{n}")
        assert final.startswith(bare + "\n\n") and len(asked) == 1 and "its first answer is kept" in final, final
    final, asked, _ = _agent(owned, tmp_path / "c", monkeypatch, ["The budget is fine.", whole], "wa_c")
    assert final.startswith(whole) and "the answer cites nothing" in asked[0], (final, asked)
    final, asked, _ = _agent(owned, tmp_path / "d", monkeypatch, [whole], "wa_d")
    assert asked == [] and "asked once more" not in final, final
    final, asked, _ = _agent(owned, tmp_path / "e", monkeypatch, [bare], "wa_e", preference=False)
    assert asked == [] and final.startswith(bare) and "asked once more" not in final, final
    # Lines read with another tool are no fault: they are not asked for, and an answer that drops them is no better.
    final, asked, _ = _agent(owned, tmp_path / "f", monkeypatch, [whole + " It is on [conf.ini:3]."], "wa_f")
    assert asked == [] and "[conf.ini:3]" in final, (final, asked)
    both = bare + " It is on, as the other file says [conf.ini:3]."
    final, asked, _ = _agent(owned, tmp_path / "g", monkeypatch, [both, whole], "wa_g")
    assert final.startswith(both) and "conf.ini" not in asked[0] and "number 2" not in asked[0], (final, asked)
    final, asked, _ = _agent(owned, tmp_path / "h", monkeypatch, [both, both.replace(bare, whole)], "wa_h")
    assert final.startswith(whole) and "[conf.ini:3]" in final, final


def test_wa8_the_terminal_says_it(tmp_path):
    session, said = co._session(tmp_path, co._Server())
    verdict = "Citations checked: 1 of 1"
    session._print([{"kind": "model_output", "data": {"content": "First."}}, {"kind": "asked_again", "data": {}},
                    {"kind": "model_output", "data": {"content": "Second."}},
                    {"kind": "done", "data": {"final_text": "Second.\n\n" + verdict, "citations": {"checked": []}}}], 0)
    assert [one.strip() for one in said] == [
        "First.", "citations: asked once more for their sentences", "Second.", verdict], said
    said.clear()
    session._print([{"kind": "model_output", "data": {"content": "Second."}},
                    {"kind": "done", "data": {"final_text": "First.\n\n" + verdict, "citations": {"checked": []}}}], 0)
    assert said == ["Second.", "First.\n\n" + verdict], said
    said.clear()
    session._print([{"kind": "model_output", "data": {"content": "It is done."}},
                    {"kind": "done", "data": {"final_text": "It is done."}}], 0)
    assert said == ["It is done."], said
    rust = (REPO / "rust/oo_code/src/session.rs").read_text(encoding="utf-8")
    assert '"asked_again" => self.screen.say("  citations: asked once more for their sentences")' in rust


def _tool_turn(monkeypatch, onion, think, script, preference=True, stops=False):
    """One project turn of a model with tools, through the real pipelines, rounds and tools."""
    rules = (gate, passage)
    monkeypatch.setattr(quotations, "_rules", lambda: rules)
    monkeypatch.setattr(quotations, "asks_again", lambda: preference)
    world, close = tw.open_tools(script=script, enabled=onion, gov={}, model=tw.NATIVE)
    try:
        module = world.executor_module
        module._project_facts, module._quotations = pq.PF, quotations

        def composed(self, question, conversation_id, on_status=None, facts=None, **kwargs):
            facts.update(source="mycelium", passages=3, said=None, passage_labels=quotations.labels(aq.TEXT, aq.STARTS))
            return aq.TEXT

        monkeypatch.setattr(module.Executor, "_compose_project_context", composed)
        if stops:
            said = world.on_status
            world.on_status = lambda line: (said(line), world.run.stop.set() if "Asking for" in line else None)
        [record] = tw.run_turns(world, (("conv-1", "Where do they sleep?", {"think": think}),))
        return record
    finally:
        close()


@pytest.mark.parametrize("path", ("tools", "think"))
@pytest.mark.parametrize("onion", (True, False), ids=("on", "off"))
def test_wa9_a_model_with_tools_is_asked_too(onion, path, monkeypatch):
    think, reply = path == "think", tw.say(REPLY.splitlines()[0])
    line = "[>] Asking for the sentences the answer cites"
    passes = [tw.say("They sleep.")] if think else []         # thinking first: its pass, then the tools' rounds
    ran = [tw.call(("read_file", {"path": "a.txt"})), tw.say(SHORT)] if onion else [
        tw.call(("read_file", {"path": "a.txt"})), tw.say("done"), tw.say(SHORT)]
    direct = [tw.say(SHORT)] * (2 if think else 1)
    for script, tools in ((direct, 0), ([*passes, *ran], 1)):
        record = _tool_turn(monkeypatch, onion, think, [*script, reply])
        sent, results = record["requests"], record["results"]
        assert results["pipeline"] == ("think_tools" if think else "tools"), results
        assert record["statuses"].count(line) == 1 and len(results.get("tool_calls") or []) == tools, record["statuses"]
        [asked] = results["quotations"]
        assert {**asked, "at": [0, 17]} == ASKED[0] and "answer_whole" not in results, results
        *_, last = sent
        assert last["messages"][-2]["role"] == "assistant" and SHORT in last["messages"][-2]["content"], last
        assert "1. your quotation number 1" in last["messages"][-1]["content"], last["messages"][-1]
        assert any("Bats sleep by day." in str(one.get("content")) for one in last["messages"][:-2]), "no passage"
        assert last["options"]["num_predict"] == 700 and last["options"]["num_ctx"] >= 1024, last["options"]
        if onion and not think:
            assert last["messages"][:len(sent[0]["messages"])] == sent[0]["messages"], "the context is read again"
            offered = [one["options"].get("tools") for one in (sent[0], last)]
            assert offered[0] and offered[0] == offered[1], "another head than its answer's"
            assert last["options"]["num_ctx"] == sent[0]["options"]["num_ctx"], last["options"]
        answers = [one for one in record["writes"] if one["role"] == "assistant"]
        assert len(answers) == 1 and answers[0]["content"].endswith(SHORT), record["writes"]
        # The place is counted in the answer as it is saved, whatever was written before its last words.
        assert answers[0]["content"][slice(*asked["at"])] == SHORT[:17], (answers[0]["content"], asked)
        assert "Bats sleep by day." not in "".join(str(one) for one in record["yields"]), record["yields"]
    # The preference off asks nothing; a stop while it is asked leaves the answer whole, and saved.
    record = _tool_turn(monkeypatch, onion, think, direct, preference=False)
    assert line not in record["statuses"] and record["results"]["quotations"][0]["state"] == "unquoted", record
    record = _tool_turn(monkeypatch, onion, think, [*direct, reply], stops=True)
    assert record["results"]["answer_whole"] is True and [
        one["content"] for one in record["writes"] if one["role"] == "assistant"] == [SHORT], record["writes"]
