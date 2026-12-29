#!/usr/bin/env python3
"""Contracts for the thought an agent's model may spend before it acts.

A local model given a hard task thought for an hour in one answer and wrote no file; a stop asked in the meantime
was answered "cancelled" and reached nobody.

  * TB1 -- the budget is told before the run starts, in the run's own card, and is never more than an eighth of the
    window; with no thought allowed, none is spoken of.
  * TB2 -- a thought within its budget is left alone; past it, it is ended at the end of a paragraph, then of a line,
    and anywhere only when neither came: that one is said to be cut. Whatever the size of the pieces, none is lost.
  * TB3 -- what was thought is handed back whole, with the request to act on it, and that request does not think. A
    model that thinks all the same is bounded there too, and said so. What was handed back is not counted in the conversation.
  * TB9 -- an engine that ends a thought itself is asked to, with the words that end it: the reply goes on in the same
    request, the thought is said to be ended, and one that goes on all the same is ended as by any other engine.
  * TB4 -- an answer or a call that has begun is never ended for its thought.
  * TB5 -- a stop closes the request being answered, and the run ends as stopped, not as failed.
  * TB6 -- a level is one of four names, from the request to the client; another is refused.
  * TB8 -- a subtask is told its budget, and a thought ended in it, in the second pass or in the run is said.
  * TB7 -- ``oo code`` sends the level it was asked for, and none when it was asked for none; it says when a thought
    was ended.

Local-only (the public distribution ships no tests).
"""

import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from opti_oignon import inference_backend as engine
from opti_oignon.agent import compaction, loop, thinking
from opti_oignon.api import routes_agent as R
from opti_oignon.cli import code as C

CALLS = [{"function": {"name": "create_file", "arguments": {"path": "a"}}}]


def _pieces(text, size=4):
    return [text[at:at + size] for at in range(0, len(text), size)]


def _thought(budget, text):
    """What of ``text`` a budget keeps, handed to it piece by piece, and whether it ended it."""
    ended = any(budget(piece) for piece in _pieces(text))
    assert text.startswith(budget.text)
    return budget.text, ended


def _breaks_last(kept, what):
    """The break that ended it is in the last piece handed over, which is kept with the rest."""
    return kept.rfind(what) >= len(kept) - 5


def test_tb1_the_budget_is_told_before_and_fits_the_window():
    assert [thinking.budget(level, 32768) for level in ("off", "low", "medium", "high")] == [0, 600, 1500, 4000]
    assert thinking.budget("high", 8192) == 1024 and thinking.budget("medium", None) == 1500
    told = thinking.told("medium", 32768)
    assert "1100 words" in told and "act" in told, told
    assert thinking.told("off", 32768) == ""


def test_tb2_a_thought_ends_where_it_can_be_ended():
    short = "One idea.\n\nAnother.\n\n"
    assert _thought(thinking.Budget(100), short) == (short, False)
    paragraphs = ("word " * 30 + "end.\n\n") * 20
    budget = thinking.Budget(200)
    kept, ended = _thought(budget, paragraphs)
    assert ended and _breaks_last(kept, "\n\n") and 800 <= len(kept) <= 1000 and not budget.cut
    lines = ("word " * 30 + "end.\n") * 20
    budget = thinking.Budget(200)
    kept, ended = _thought(budget, lines)
    assert ended and _breaks_last(kept, "\n") and 1000 <= len(kept) <= 1200 and not budget.cut
    budget = thinking.Budget(200)
    kept, ended = _thought(budget, "word " * 2000)
    assert ended and 1200 <= len(kept) <= 1210 and budget.cut
    # One large piece: its early breaks are no place to end it, and nothing of it is lost.
    large = "Plan.\n\n" + "word " * 2000
    budget = thinking.Budget(600)
    assert budget(large) and budget.text == large and budget.cut
    budget = thinking.Budget(600)
    assert budget(large + "\n\nThen") and budget.text == large + "\n\nThen" and not budget.cut
    # A script written without spaces takes a token a sign, not a quarter of one.
    budget = thinking.Budget(200)
    assert any(budget(piece) for piece in _pieces("\u601d\u8003" * 200)) and len(budget.text) <= 310


class _Engine:
    """A backend's transport: each request is answered by the next script, piece by piece."""

    def __init__(self, *scripts):
        self.scripts, self.asked, self.read = list(scripts), [], 0

    def chat(self, **kwargs):
        self.asked.append(kwargs)
        script = self.scripts.pop(0)

        def pieces():
            for piece in script:
                self.read += 1
                yield {"message": piece}
            yield {"message": {"content": ""}, "done": True, "done_reason": "stop", "prompt_eval_count": 7}
        return pieces()


def _client(monkeypatch, served, think="low", stopped=None, window=8192):
    backend = engine.OllamaBackend()
    monkeypatch.setattr(engine, "OLLAMA_AVAILABLE", True)
    monkeypatch.setattr(engine, "_governor_admission", lambda *_a, **_k: None)
    monkeypatch.setattr(engine, "_governor_note_threads", lambda *_a, **_k: None)
    monkeypatch.setattr(backend, "_transport", lambda _timeout: served)
    monkeypatch.setattr(backend, "_provenance_gate", lambda _model: None)
    monkeypatch.setattr(backend, "_with_batch", lambda _model, options: options)
    monkeypatch.setattr(backend, "_declares_thinking", lambda _model: True)
    monkeypatch.setattr("opti_oignon.registry_clients._resolve_backend", lambda _model: backend)
    monkeypatch.setattr(R, "_granted_window", lambda _model: window)
    client = R._OllamaModelClient("m")
    client.think, client.stopped = think, stopped or (lambda: False)
    return client


def _asked(client, messages=None):
    return loop._consume_stream(client.stream(messages or [{"role": "user", "content": "Do it"}], None))


def test_tb3_the_thought_is_handed_back_whole_and_acted_on(monkeypatch):
    long = [{"thinking": piece} for piece in _pieces(("word " * 30 + "end.\n\n") * 60)]
    served = _Engine(long, [{"content": "Done."}, {"content": "", "tool_calls": CALLS}])
    client = _client(monkeypatch, served)
    content, calls = _asked(client)
    assert content == "Done." and calls and len(served.asked) == 2 and served.read < len(long)
    first, second = served.asked
    assert "think" not in first and second["think"] is False
    assert second["messages"][:-1] == first["messages"]
    thought = "".join(piece["thinking"] for piece in long)[:client.thought["chars"]]
    assert thought.strip() in second["messages"][-1]["content"] and thinking.ACT in second["messages"][-1]["content"]
    assert client.thought["cut"] is False and client.thought["tokens"] >= 600
    # The next answer is within its budget: nothing of the last one is left.
    served.scripts.append([{"thinking": "Short.\n\n"}, {"content": "Yes."}])
    assert _asked(client)[0] == "Yes." and client.thought is None and len(served.asked) == 3
    served.scripts.append([{"content": "No thought."}])
    client.think = "off"
    assert _asked(client)[0] == "No thought." and served.asked[-1]["think"] is False


def test_tb3_one_that_thinks_all_the_same_is_bounded_and_said(monkeypatch):
    long = [{"thinking": piece} for piece in _pieces(("word " * 30 + "end.\n\n") * 200)]
    for level in ("low", "off"):
        served = _Engine(long, long)
        with pytest.raises(RuntimeError, match="thought past its limit twice"):
            _asked(_client(monkeypatch, served, think=level))
        assert len(served.asked) == 2 and served.read < len(long), level


def _own(monkeypatch, knows, scripts):
    """The engine of our own, whose process answers each request with the next script."""
    from opti_oignon import own_engine

    asked = []
    own = own_engine.OwnEngineBackend()
    monkeypatch.setattr(own, "_process", lambda: object())
    monkeypatch.setattr(own, "_opened", {"knows": knows}, raising=False)

    def ask(what, _timeout):
        asked.append(what["write"])
        yield from scripts.pop(0)
        yield {"written": {"words": 9, "why": "end", "seconds": 0.1, "cut": bool(what["write"].get("thought"))}}
    monkeypatch.setattr(own, "_ask", ask)
    return own, asked


def test_tb9_an_engine_that_can_ends_the_thought_itself(monkeypatch):
    long = [{"thought": piece, "sure": 0.9} for piece in _pieces(("word " * 30 + "end.\n\n") * 18)]
    messages = [{"role": "user", "content": "Do it"}]

    def reply(knows, scripts, tokens=600):
        own, asked = _own(monkeypatch, knows, scripts)
        spent = thinking.Budget(tokens)
        with engine.turn_call(enough=spent):
            turn = engine._TURN_CALL.get()
            said = engine._said_as_written(own._pieces({"messages": messages}, 5.0, {}), turn, False, None)
        return said, spent, asked

    # As long as an engine that counts better may let it be: read to its end, and the answer comes after it.
    said, spent, asked = reply(["thought"], [[*long, {"text": "Done.", "sure": 0.9}]])
    assert said["message"]["content"] == "Done." and spent.closed and not spent.ended and spent.report()["tokens"] > 600
    assert asked[0]["thought"]["most"] == 600 and "act now" in asked[0]["thought"]["say"]
    # One that never ends it is ended all the same, and one built before is asked nothing.
    said, spent, asked = reply(["thought"], [long * 4])
    assert spent.ended and len(said["message"]["thinking"]) < len("".join(one["thought"] for one in long)) * 3
    said, spent, asked = reply([], [[*long, {"text": "Done.", "sure": 0.9}]])
    assert spent.ended and not spent.closed and "thought" not in asked[0] and said["message"]["content"] == ""


def test_tb9_a_thought_the_engine_ended_is_said_and_not_handed_back(monkeypatch):
    client = R._OllamaModelClient("m")
    client.think, client.stopped = "low", lambda: False
    asked = []

    class Closing:
        def stream(self, messages, _tools):
            asked.append(messages)
            spent = engine._TURN_CALL.get().enough
            spent.leave()
            assert spent("thought " * 400) is False
            spent.closed = True
            yield {"content": "Done."}
    assert client._answer(Closing(), [{"role": "user", "content": "x"}], None, 32768) == [{"content": "Done."}]
    assert len(asked) == 1 and client.thought == {"tokens": 800, "chars": 3200, "cut": False, "handed": 0}


def test_tb3_what_was_handed_back_is_not_counted(monkeypatch):
    long = [{"thinking": piece} for piece in _pieces(("word " * 30 + "end.\n\n") * 60)]

    class Counting(_Engine):
        def chat(self, **kwargs):
            sent = sum(len(one["content"]) for one in kwargs["messages"]) // compaction.CHARS_PER_TOKEN
            for piece in super().chat(**kwargs):
                yield {**piece, **({"prompt_eval_count": int(sent)} if piece.get("done") else {})}

    client = _client(monkeypatch, Counting(long, [{"content": "Done."}]))
    _asked(client, [{"role": "user", "content": "x" * 8000}])
    assert abs(client.prompt_tokens - 8000 / compaction.CHARS_PER_TOKEN) <= 5, client.prompt_tokens


def test_tb4_what_is_being_answered_is_not_ended(monkeypatch):
    spent = [{"thinking": "word " * 460}]
    for begun in ({"content": "I write"}, {"content": "", "tool_calls": CALLS}):
        served = _Engine([*spent, begun, {"thinking": "word " * 900}, {"content": " it."}])
        assert _asked(_client(monkeypatch, served))[0].endswith(" it.") and len(served.asked) == 1


def test_tb5_a_stop_closes_the_request_and_is_a_stop(monkeypatch):
    stop = threading.Event()

    class Stopping(_Engine):
        def chat(self, **kwargs):
            pieces = super().chat(**kwargs)

            def until():
                for at, piece in enumerate(pieces):
                    if at == 3:
                        stop.set()
                    yield piece
            return until()

    served = Stopping([{"thinking": "word "}] * 500)
    client = _client(monkeypatch, served, stopped=stop.is_set)
    said = []
    result = loop.run("Do it", model_client=client, mode="daily", include_memory=False,
                      should_continue=lambda: not stop.is_set(),
                      on_event=lambda event: said.append(event.kind))
    assert result.stop_reason == loop.STOP_CANCELLED and served.read < 10 and "error" not in said, (said, result)


def test_tb5_a_stop_between_the_two_requests_or_in_a_subtask_is_a_stop(monkeypatch):
    long = [{"thinking": piece} for piece in _pieces(("word " * 30 + "end.\n\n") * 60)]
    served = _Engine(long, [{"content": "Too late."}])
    client = _client(monkeypatch, served, stopped=lambda: client.thought is not None)
    with pytest.raises(engine.CallStoppedError):
        _asked(client)
    assert len(served.asked) == 1
    said, stop = [], threading.Event()

    def closed(*_a, **_k):
        stop.set()
        raise engine.CallStoppedError("the turn was stopped")
    halt = loop._run_stop(None, lambda: not stop.is_set())
    loop._run_task_child("look", "Look", model_client=closed, child_cap=3, mode="daily", conversation_id="",
                         sandbox=None, approval_fn=None, on_event=lambda event: said.append(event.kind), halt=halt)
    assert "error" not in said, said
    # The answer asked for once more, stopped: the run is a stopped one, with the answer it had.
    stop.clear()
    answers = iter([lambda: iter([{"message": {"content": "First."}}]), closed])
    result = loop.run("Do it", model_client=lambda *_a, **_k: next(answers)(), mode="daily", include_memory=False,
                      should_continue=lambda: not stop.is_set(),
                      on_final=lambda text, more: (text, "Again" if more else ""))
    assert (result.stop_reason, result.final_text) == (loop.STOP_CANCELLED, "First.")


class _Thinker:
    """A client whose every reply was ended for its thought."""

    def __init__(self, *said):
        self.said, self.thought, self.asked = list(said), None, []

    def told(self):
        return "- Think briefly."

    def stream(self, messages, tools=None):
        self.asked.append(messages)
        self.thought = {"tokens": 700, "chars": 2800, "cut": False}
        yield {"message": {"content": self.said.pop(0)}}


def test_tb8_every_thought_ended_is_said_and_a_subtask_is_told():
    said, client = [], _Thinker("Done.", "PASS")
    loop.run("Do it", model_client=client, mode="daily", include_memory=False, verify=True,
             on_event=lambda event: said.append(event.kind))
    assert said.count("thought_ended") == 2, said
    said, client = [], _Thinker("Found.")
    loop._run_task_child("look", "Look", model_client=client, child_cap=3, mode="daily", conversation_id="",
                         sandbox=None, approval_fn=None, on_event=lambda event: said.append((event.kind, event.data)))
    assert client.told() in client.asked[0][0]["content"]
    assert [data["task"] for kind, data in said if kind == "thought_ended"] == ["look"]
    # The same words close a round of work and a second pass, which is asked for a verdict and has no tool.
    assert "tool" not in thinking.ACT


def test_tb6_the_request_hands_on_its_level_and_its_skill(monkeypatch):
    seen = {}
    monkeypatch.setattr(R, "_resolve_model_client", lambda _model: object())
    monkeypatch.setattr(R, "_model_capability_refusal", lambda _model: None)
    monkeypatch.setattr(R, "get_run_manager", lambda: SimpleNamespace(
        start=lambda task, **given: seen.update(given) or {"started": True}))
    route = next(route for route in R.router.routes if route.path.endswith("/run"))
    model = getattr(route.body_field, "type_", None) or route.body_field.field_info.annotation
    route.endpoint(model(task="x", model="m", think="high", skill="review"))
    assert (seen["think"], seen["skill"]) == ("high", "review")


def test_tb5_a_run_binds_its_stop_and_its_level_to_its_model(monkeypatch):
    seen = {}
    manager = R.AgentRunManager()

    def run(**given):
        client = given["model_client"]
        seen.update(think=client.think, prompt=given["system_prompt"], before=client.stopped())
        manager.cancel()
        seen["after"] = client.stopped()
        return SimpleNamespace(stop_reason="cancelled", rounds=1)

    monkeypatch.setattr(R.agent_loop, "run", run)
    monkeypatch.setattr(R, "_granted_window", lambda _model: 8192)
    assert manager.start("Do it", model_client=R._OllamaModelClient("m"), think="low")["started"]
    manager._thread.join(10)
    assert seen["think"] == "low" and seen["before"] is False and seen["after"] is True
    assert thinking.told("low", 8192) in seen["prompt"]


def test_tb6_a_level_is_one_of_four_names():
    assert tuple(thinking.LEVELS) == ("off", "low", "medium", "high")
    with pytest.raises(ValueError):
        thinking.budget("forever", 8192)
    fields = next(route for route in R.router.routes if route.path.endswith("/run")).body_field
    model = getattr(fields, "type_", None) or fields.field_info.annotation
    assert model(task="x").think == "medium"
    with pytest.raises(ValueError):
        model(task="x", think="forever")


class _Server:
    def __init__(self):
        self.asked = []

    def post(self, path, body=None, **_kwargs):
        self.asked.append(body)
        return {}

    def get(self, _path, **_params):
        return {"running": False, "rounds": 1, "stop_reason": "done", "entries": []}

    def follow_agent(self, on_event, ready, _closing):
        on_event({"kind": "thought_ended", "data": {"tokens": 1620, "chars": 6480, "cut": False}})
        on_event({"kind": "thought_ended", "data": {"tokens": 2250, "chars": 9000, "cut": True}})
        on_event({"kind": "done", "data": {"final_text": "Done."}})
        ready.set()


def test_tb7_oo_code_sends_the_level_and_says_what_was_ended(tmp_path):
    server, said = _Server(), []
    session = C.CodeSession(server, tmp_path, color=False, say=said.append, pause=0.0)
    lines = iter(["/think forever", "/think low", "/think"])
    C.converse(session, None, lambda: next(lines, None))
    assert said[-3:] == ["/think off or low or medium or high; it is now medium.",
                         "The model may think at the level low before each reply.",
                         "/think off or low or medium or high; it is now low."], said
    assert session.run("Do it") == "done" and server.asked[-1]["think"] == "low"
    assert "  thought: about 1620 tokens, then asked to act on it" in said
    assert "  thought: about 2250 tokens, then asked to act on it (ended in the middle of a line)" in said
    C.CodeSession(server, tmp_path, color=False, say=said.append, pause=0.0).run("Do it")
    assert "think" not in server.asked[-1]
    # The two programs and the server name the same levels.
    rust = (Path(C.__file__).parents[2] / "rust/oo_code/src/session.rs").read_text(encoding="utf-8")
    named = re.search(r"pub const THINKING: \[&str; 4\] = \[(.*)\];", rust).group(1)
    assert tuple(re.findall(r'"(\w+)"', named)) == C.THINKING == tuple(thinking.LEVELS)
