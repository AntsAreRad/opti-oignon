#!/usr/bin/env python3
"""An answer is not left unfinished.

A model stops for three reasons that are not the end of what it had to say: the room its answer was given is used up,
its thought took all of that room, or a clock ran out. The first two are gone on with in the same turn, from the last
word written; the third no longer counts what loading and reading took, and counts nothing where the room bounds the
answer already.

The real hub runs in an isolation window over a scripted engine: no model, no database, no network.
"""

import re
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _isolation import isolate, source  # noqa: E402

BUDGET_S = {
    "test_go1_a_cut_answer_goes_on_from_its_last_word": 2.0,
    "test_go2_a_thought_that_took_all_the_room_is_answered": 2.0,
    "test_go3_the_clock_starts_at_the_first_word_and_not_where_the_room_is_known": 2.0,
    "test_go4_what_no_longer_fits_goes_from_the_oldest": 2.0,
    "test_go5_it_ends_when_going_on_brings_nothing": 2.0,
    "test_go6_a_stop_ends_the_rest_too": 2.0,
    "test_go7_every_time_asked_for_is_one_the_settings_name": 2.0,
    "test_go8_our_engine_is_told_what_was_written": 2.0,
    "test_go9_the_engine_in_process_has_no_hidden_limit": 2.0,
    "test_go10_an_answer_nothing_can_go_on_with_is_still_told_as_cut": 8.0,
    "test_go13_nothing_is_lost_or_said_twice_where_it_is_joined": 2.0,
    "test_go14_only_an_engine_that_can_is_asked_to_go_on": 2.0,
    "test_go15_a_picture_is_still_seen": 2.0,
    "test_go16_a_limit_the_model_was_given_is_kept": 2.0,
    "test_go17_a_stop_then_a_close_leaves_one_record": 2.0,
    "test_go18_a_tool_turns_rest_shows_no_mark": 2.0,
    "test_go12_an_answer_a_clock_ended_is_not_given_again": 2.0,
    "test_go11_an_engine_that_says_nothing_of_its_end_is_read_by_its_count": 2.0,
}
ROOT = Path(__file__).resolve().parents[1]
_HUB = "opti_oignon.executor"


def _piece(content="", thinking="", why=None, **counts):
    extra = {} if why is None else {"done_reason": why, **counts}
    return SimpleNamespace(content=content, thinking=thinking, done=why is not None, model="m", extra=extra)


class _Engine:
    """Plays one list of pieces a request, and keeps what each was asked."""

    name = "scripted"

    def goes_on(self):
        return True

    def __init__(self, *turns):
        self.turns, self.asked = list(turns), []

    def stream(self, *, model, messages, options=None, keep_alive=None, think=None, images=None):
        self.asked.append(SimpleNamespace(messages=[dict(one) for one in messages], options=dict(options or {}), think=think, images=images))
        for piece in self.turns.pop(0) if self.turns else [_piece(why="stop")]:
            if isinstance(piece, Exception):
                raise piece
            if callable(piece):
                piece()
                continue
            yield piece


def _hub(engine, num_ctx=4096, **seeded):
    registry = SimpleNamespace(active=engine, resolve_backend=lambda model: engine, get=lambda name: engine)
    inference = types.ModuleType("opti_oignon.inference_backend")
    inference.get_backend_registry = lambda: registry
    config = types.ModuleType("opti_oignon.config")
    config.config = SimpleNamespace(get_model=lambda *a, **k: "m", get_temperature=lambda *a, **k: 0.2)
    router = types.ModuleType("opti_oignon.router")
    router.RoutingResult = type("RoutingResult", (), {})
    sys.modules.setdefault("ollama", types.ModuleType("ollama"))
    loaded, restore = isolate(
        targets={"opti_oignon.context_dedup": source("context_dedup.py"), _HUB: source("executor.py")}, blocked=[],
        seeded={"opti_oignon.inference_backend": inference, "opti_oignon.config": config, "opti_oignon.router": router, **seeded})
    hub = loaded[_HUB]
    hub._governor_admit = lambda *a, **k: SimpleNamespace(
        admitted=True, num_ctx=num_ctx, keep_alive=None, num_gpu=None, action="admit", reason="", refused=False)
    return hub, restore


def _turn(hub, *, timeout=30, think=False, question="Name the planets.", **more):  # more: of the routing
    told, pieces = [], []
    routing = SimpleNamespace(model="m", task_type="general", temperature=0.2, prompt_variant="standard", timeout=timeout, **more)
    run = hub.Executor().execute(question, routing, refine=False, think=think, on_status=told.append)
    try:
        while True:
            pieces.append(next(run))
    except StopIteration as end:
        return end.value[1], told, pieces


def test_go1_a_cut_answer_goes_on_from_its_last_word():
    engine = _Engine([_piece("Mercury, Ven"), _piece(why="length")], [_piece("us, Ear"), _piece(why="length")],
                     [_piece("th."), _piece(why="stop")])
    hub, restore = _hub(engine)
    try:
        said, told, _ = _turn(hub)
    finally:
        restore()
    assert said == "Mercury, Venus, Earth."
    first, second, third = engine.asked
    assert second.messages == [*first.messages, {"role": "assistant", "content": "Mercury, Ven"}]
    assert third.messages[-1] == {"role": "assistant", "content": "Mercury, Venus, Ear"}
    assert second.options["num_ctx"] == first.options["num_ctx"] and second.options["num_predict"] > 2000, "nothing is loaded again"
    assert second.think is False and sum("it goes on" in one for one in told) == 2
    # One that ends by itself is asked nothing more.
    engine = _Engine([_piece("All eight."), _piece(why="stop")])
    hub, restore = _hub(engine)
    try:
        assert _turn(hub)[0] == "All eight." and len(engine.asked) == 1
    finally:
        restore()


def test_go2_a_thought_that_took_all_the_room_is_answered():
    engine = _Engine([_piece(thinking="There are eight, "), _piece(thinking="Pluto is none."), _piece(why="length")],
                     [_piece("Eight planets."), _piece(why="stop")])
    hub, restore = _hub(engine)
    try:
        said, told, _ = _turn(hub, think=True)
    finally:
        restore()
    assert said == "Eight planets."
    asked = engine.asked[1]
    assert asked.think is False and [one["role"] for one in asked.messages] == [one["role"] for one in engine.asked[0].messages]
    assert "Pluto is none." in asked.messages[-1]["content"] and "Name the planets." in asked.messages[-1]["content"]
    assert any("thinking took all the room" in one for one in told)


def test_go3_the_clock_starts_at_the_first_word_and_not_where_the_room_is_known():
    clock = SimpleNamespace(now=1000.0)

    def later(seconds):
        return lambda: setattr(clock, "now", clock.now + seconds)

    def said(before=0, between=0):
        engine = _Engine([later(before), _piece("One, "), later(between), _piece("two."), _piece(why="stop")])
        hub, restore = _hub(engine)
        real = hub.time
        hub.time = SimpleNamespace(**{name: getattr(real, name) for name in ("sleep", "monotonic", "perf_counter", "strftime", "localtime")},
                                   time=lambda: clock.now)
        try:
            return _turn(hub, timeout=60)[0]
        finally:
            hub.time = real
            restore()

    assert said(before=5000) == "One, two.", "what loading and reading took is not the answer's"
    assert "[Timeout reached]" in said(between=61)
    assert said(between=59) == "One, two."
    text = source("executor.py").read_text(encoding="utf-8")
    assert "if not bounded and time.time() - first_word > routing.timeout:" in text
    assert re.search(r'bounded = type\(options\.get\("num_predict"\)\) is int', text)


def test_go4_what_no_longer_fits_goes_from_the_oldest():
    hub, restore = _hub(_Engine())
    try:
        one = object.__new__(hub.Executor)
        one._estimate_tokens = lambda text, model="": len(text) // 4
        system, old = {"role": "system", "content": "You help."}, {"role": "user", "content": "x" * 4000}
        asked = {"role": "user", "content": "Write the report."}
        answer = "".join(f"# Part {n}\n" + "word " * 200 + "\n" for n in range(12)) + "the last li"
        messages, room = one._gone_on("m", [system, old, {"role": "assistant", "content": "y" * 4000}, asked], answer, "", 4096)
        assert [m["role"] for m in messages] == ["system", "user", "assistant"] and messages[0] == system
        assert messages[1]["content"].startswith("Write the report.") and "# Part 0; # Part 1;" in messages[1]["content"]
        tail = messages[2]["content"]
        assert answer.endswith(tail) and 1000 < len(tail) < len(answer) and room >= hub._GO_ON_ROOM
        assert sum(len(m["content"]) // 4 for m in messages) + room <= 4096, "all of it holds in the window"
        # All of it stays while it fits, and what tools brought is never left out.
        messages, _ = one._gone_on("m", [system, old, asked], "Short", "", 8192)
        assert len(messages) == 4 and messages[1] == old
        brought = [system, old, asked, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read"}}]},
                   {"role": "tool", "content": "z" * 800}]
        assert one._gone_on("m", brought, answer, "", 4096) is None
        assert one._gone_on("m", brought, "Short", "", 8192)[0][-2]["role"] == "tool"
        assert one._gone_on("m", [system, {"role": "user", "content": "q" * 15000}], answer, "", 4096) is None, "a question as long as the window"
        assert one._gone_on("m", [system], "Short", "", 4096) is None, "no question"
    finally:
        restore()


def test_go5_it_ends_when_going_on_brings_nothing():
    def run(*turns):
        engine = _Engine([_piece("Begun"), _piece(why="length")], *turns)
        hub, restore = _hub(engine)
        try:
            return _turn(hub)[0], len(engine.asked)
        finally:
            restore()

    assert run([_piece(why="stop")]) == ("Begun", 2), "its engine had nothing to add"
    assert run([_piece(why="length")]) == ("Begun", 2), "nothing more was said"
    assert run([_piece(" and"), RuntimeError("gone")]) == ("Begun and", 2), "what was said before a fault stays"
    endless = [[_piece(f" {n}"), _piece(why="length")] for n in range(30)]
    said, asked = run(*endless)
    assert asked == 9 and said == "Begun 0 1 2 3 4 5 6 7"
    circle = "This sentence is the same as the one before it, and the one after it will be the same again, word for word. "
    assert run([_piece("\n" + "=" * 500), _piece(why="length")], [_piece(" done"), _piece(why="stop")])[1] == 3, "a ruler is no circle"
    assert run([_piece(circle * 6), _piece(why="length")], *endless)[1] == 2, "a model that turns in circles is left there"


def test_go6_a_stop_ends_the_rest_too():
    engine = _Engine([_piece("Begun"), _piece(why="length")], [])
    hub, restore = _hub(engine)
    try:
        runner = hub.Executor()
        gate = threading.Event()
        engine.turns[1] = [_piece(" and" * 30), lambda: gate.wait(10), _piece(" never said"), _piece(why="stop")]
        routing = SimpleNamespace(model="m", task_type="general", temperature=0.2, prompt_variant="standard", timeout=30)
        said = []
        for piece in runner.execute("Go", routing, refine=False, on_status=lambda _line: None):
            said.append(piece)
            if " and" in piece:
                runner.cancel()
                gate.set()
        text = "".join(said)
    finally:
        restore()
    assert text.startswith("Begun and") and text.endswith("[Generation cancelled]") and "never said" not in text


def test_go7_every_time_asked_for_is_one_the_settings_name():
    import yaml

    named = yaml.safe_load((ROOT / "opti_oignon/config/models.yaml").read_text(encoding="utf-8"))["timeouts"]
    asked = set(re.findall(r'get_timeout\("(\w+)"\)', (ROOT / "opti_oignon/router.py").read_text(encoding="utf-8")))
    assert asked == set(named) == {"default", "quick", "long"}
    assert named["quick"] >= 600 and named["long"] > named["default"] >= 1800, "a slow model may write a long answer"


def test_go8_our_engine_is_told_what_was_written():
    from opti_oignon.own_engine import OwnEngineBackend

    one = object.__new__(OwnEngineBackend)
    one._ahead = True
    question, begun = {"role": "user", "content": "Go"}, {"role": "assistant", "content": "Begun"}
    for knows, last, told in ((["thought", "on"], begun, "Begun"), (["thought"], begun, None),
                              (["on"], {**begun, "tool_calls": [{"function": {"name": "read"}}]}, None),
                              (["on"], {**begun, "content": ""}, None), (["on"], question, None)):
        one._opened = {"knows": knows}
        asked = one._asked({"messages": [question, last]})
        assert asked.get("on") == told and asked["messages"] == ([question] if told else [question, last]), (knows, last)


def test_go9_the_engine_in_process_has_no_hidden_limit():
    from opti_oignon.inference_backend import LlamaCppBackend

    asked = []

    class Llama:
        def create_chat_completion(self, **given):
            asked.append(given)
            if given["stream"]:
                return iter([{"choices": [{"delta": {"content": "One"}, "finish_reason": None}]},
                             {"choices": [{"delta": {}, "finish_reason": "length"}]}])
            return {"choices": [{"message": {"content": "One"}}]}

    one = LlamaCppBackend.__new__(LlamaCppBackend)
    one._inference_locks = {}
    one._unsplittable = lambda model: None
    one._lock_for = lambda locks, model: threading.Lock()
    one._admit_load = lambda model, decision: None
    one._get_or_load = lambda model: Llama()
    said = [{"role": "user", "content": "Go"}]
    last = list(one.stream("m", said))[-1]
    one.generate("m", said)
    assert [given["max_tokens"] for given in asked] == [None, None], "its context bounds it, as it does elsewhere"
    assert last.done and last.extra == {"done_reason": "length"}
    list(one.stream("m", said, {"num_predict": 7}))
    assert asked[-1]["max_tokens"] == 7


def test_go10_an_answer_nothing_can_go_on_with_is_still_told_as_cut(monkeypatch):
    """The contract written when a cut answer was left there, whole, where going on is not possible."""
    import _onion_window_world as world
    import test_llama_server_counts_contracts as counts

    opened, reached = world.open_world, []

    def open_world(**given):
        made, close = opened(**given)
        made.executor_module._GO_ON_TIMES = 0
        reached.append(made)
        return made, close

    monkeypatch.setattr(world, "open_world", open_world)
    counts.test_jw31_the_llama_server_streams_last_chunk_carries_the_servers_counts_and_the_request_is_unchanged()
    assert reached, "control: the worlds of this contract are the ones opened here"


def test_go11_an_engine_that_says_nothing_of_its_end_is_read_by_its_count():
    hub, restore = _hub(_Engine())
    try:
        cut = hub._cut_for_room
        assert cut({"done_reason": "length"}, None) and not cut({"done_reason": "stop", "eval_count": 900}, 900)
        assert cut({"eval_count": 900}, 900) and not cut({"eval_count": 899}, 900)
        assert not cut({"eval_count": 900}, None) and not cut({"eval_count": True}, 1) and not cut({}, 900)
    finally:
        restore()


def test_go12_an_answer_a_clock_ended_is_not_given_again():
    def kept(timeout, *pieces):
        puts = []
        module = types.ModuleType("opti_oignon.response_cache")
        module.response_cache = SimpleNamespace(
            enabled=True, make_cache_key=lambda *_a, **_k: "key", make_conversation_cache_key=lambda *_a, **_k: "key", get=lambda *a, **k: None,
            put=lambda **given: puts.append(given["response"]))
        near = types.ModuleType("opti_oignon.semantic_cache")
        near.semantic_cache = near.response_cache = SimpleNamespace(
            enabled=True, get=lambda *a, **k: None, put=lambda **given: puts.append("near: " + given["response"]))
        hub, restore = _hub(_Engine([*pieces]), **{"opti_oignon.response_cache": module, "opti_oignon.semantic_cache": near})
        try:
            assert hub.RESPONSE_CACHE_AVAILABLE and hub.SEMANTIC_CACHE_AVAILABLE, "control: the caches are there"
            said = _turn(hub, timeout=timeout)[0]
        finally:
            restore()
        return said, puts

    assert kept(30, _piece("Whole."), _piece(why="stop")) == ("Whole.", ["Whole.", "near: Whole."]), "control: a whole answer is kept"
    said, puts = kept(0, _piece("Cut"), _piece("more"), _piece(why="stop"))
    assert "[Timeout reached]" in said and puts == []


def test_go13_nothing_is_lost_or_said_twice_where_it_is_joined():
    hub, restore = _hub(_Engine())
    try:
        for before, rest, whole in (
                ("def f():\n", "\n    return 1", "def f():\n    return 1"), ("def f():", "\n    return 1", "def f():\n    return 1"),
                ("One.\n", "\n\n## Next", "One.\n\n## Next"), ("One.\n\n", "\n\n## Next", "One.\n\n## Next"), ("- a ", "\n- b", "- a \n- b"),
                ("one ", " two", "one two"), ("one ", "two", "one two"), ("Ven", "us", "Venus"), ("x\n    ", "\n    y", "x\n    y"),
                ("", "\n\nYes", "Yes"), ("One", "  \n", "One")):
            assert before + hub._joined(before, rest) == whole, (before, rest)
        long = "The planets of our system are eight, and each of them has a fact that is worth being told here: Mercury"
        assert hub._joined(long, long) is None, "an answer begun again is not glued to itself"
    finally:
        restore()
    pieces = [_piece("\n"), _piece("    "), _piece("return 1"), _piece(why="stop")]
    hub, restore = _hub(_Engine([_piece("def f():\n"), _piece(why="length")], pieces))
    try:
        assert _turn(hub)[0] == "def f():\n    return 1", "its blanks come in pieces of their own"
    finally:
        restore()


def test_go14_only_an_engine_that_can_is_asked_to_go_on():
    from opti_oignon.inference_backend import LlamaCppBackend, LlamaServerBackend, OllamaBackend
    from opti_oignon.own_engine import OwnEngineBackend

    own = object.__new__(OwnEngineBackend)
    for knows, can in ((["thought", "on"], True), (["thought"], False), (None, False)):
        own._opened = {"knows": knows}
        assert own.goes_on() is can
    can = [object.__new__(kind).goes_on() for kind in (OllamaBackend, LlamaServerBackend, LlamaCppBackend)]
    assert can == [True, True, False]
    engine = _Engine([_piece("Begun"), _piece(why="length")])
    engine.goes_on = lambda: False
    hub, restore = _hub(engine)
    try:
        assert _turn(hub)[0] == "Begun" and len(engine.asked) == 1
    finally:
        restore()
    engine = _Engine([_piece(thinking="Hm"), _piece(why="length")], [_piece("Yes."), _piece(why="stop")])
    engine.goes_on = lambda: False
    hub, restore = _hub(engine)
    try:
        assert _turn(hub, think=True)[0] == "Yes.", "one never begun is asked for whole"
    finally:
        restore()


def test_go15_a_picture_is_still_seen():
    engine = _Engine([_piece("A cat on"), _piece(why="length")], [_piece(" a mat."), _piece(why="stop")])
    hub, restore = _hub(engine)
    try:
        assert _turn(hub, images=["aW1n"])[0] == "A cat on a mat."
    finally:
        restore()
    assert [asked.images for asked in engine.asked] == [["aW1n"], ["aW1n"]]
    assert engine.asked[1].options["num_predict"] < 4096 - 1500, "the picture has its place in the window"


def test_go16_a_limit_the_model_was_given_is_kept():
    def asked(**counts):
        engine = _Engine([_piece("Short"), _piece(why="length", **counts)], [_piece(" and long"), _piece(why="stop")])
        hub, restore = _hub(engine)
        try:
            return _turn(hub)[0]
        finally:
            restore()

    assert asked(prompt_eval_count=100, eval_count=50) == "Short", "its window had room: a setting ended it"
    assert asked(prompt_eval_count=100, eval_count=3990) == "Short and long"
    engine = _Engine([_piece(thinking="Hm"), _piece(why="length", prompt_eval_count=100, eval_count=50)], [_piece("Yes."), _piece(why="stop")])
    hub, restore = _hub(engine)
    try:
        assert _turn(hub, think=True)[0] == "Yes.", "a limit that leaves no answer is not what was wanted"
    finally:
        restore()
    assert asked() == "Short and long", "an engine that counts nothing is believed"


def test_go17_a_stop_then_a_close_leaves_one_record():
    rows = []
    ledger = types.ModuleType("opti_oignon.context_ledger")
    ledger.get_context_ledger = lambda: SimpleNamespace(record=lambda **fields: rows.append(fields["outcome"]) or True)
    engine = _Engine([_piece("Begun"), _piece(why="length")], [_piece(" and" * 40), _piece(" more"), _piece(why="stop")])
    hub, restore = _hub(engine, **{"opti_oignon.context_ledger": ledger})
    try:
        runner = hub.Executor()
        routing = SimpleNamespace(model="m", task_type="general", temperature=0.2, prompt_variant="standard", timeout=30)
        run = runner.execute("Go", routing, refine=False)
        for piece in run:
            if " and" in piece:
                runner.cancel()
                break
        run.close()
    finally:
        restore()
    assert rows == ["cancelled"]


def test_go18_a_tool_turns_rest_shows_no_mark():
    text = source("executor.py").read_text(encoding="utf-8")
    assert "_marks = _stream_marks() if _tool_rounds is not None else None" in text and "_piece = _marks.feed(_piece)" in text
    hub, restore = _hub(_Engine(), **{"opti_oignon.response_hygiene": SimpleNamespace(StreamMarkerFilter=lambda: "the filter")})
    try:
        assert hub._stream_marks() == "the filter"
    finally:
        restore()
