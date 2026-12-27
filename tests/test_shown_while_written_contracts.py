"""Contracts of an answer shown while it is written, when it can only be used whole.

A turn that offers tools asks the model for its whole answer, since a model that calls no tool has answered: the
reader saw nothing until the last word, a Stop reached nobody, and a model that thinks by default thought unseen.

  * SW1 -- inside a turn a whole answer is read from its stream and is the one the engine would have returned; its
    words are handed on as they come, a constrained decision's never; outside a turn the request is as it was;
  * SW2 -- inside a turn a call that says nothing of thinking says what the turn says, on both heads, and one that
    says something keeps it;
  * SW3 -- a Stop closes the request at the next piece, and one already pressed asks nothing;
  * SW4 -- a turn with tools shows each decision's words as they are written, sends no request after a Stop, and
    saves nothing of it;
  * SW5 -- a model a tool asks for itself is outside the turn: its words are no draft;
  * SW6 -- the route sends the draft apart from the answer, which holds none of it;
  * SW7 -- the page shows the draft until the answer is there: begun anew at each request, gone at a tool call, kept
    as what was written when the reader stops;
  * SW10 -- the reasoning, consensus and self-correction stages' calls are closed by a Stop too, their threads'
    included, and a call bounded in time stays so;
  * SW8, SW9 -- the tool path off the journal does what the v3 golden holds: v2 with the engine's requests read as
    streams and thinking left off (they take over dl22 and dl23 of tests/test_deletion_leaves_nothing_contracts.py).
"""
import html
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_tool_world as tw  # noqa: E402
import test_ask_again_contracts as _aa  # noqa: E402
import test_think_switch_contracts as _th  # noqa: E402
import test_user_turn_contracts as _ut  # noqa: E402
from _frontend import ssr  # noqa: E402
from _isolation import REPO  # noqa: E402

BUDGET_S = {
    "test_sw1_the_answer_is_the_same_and_its_words_come_as_written": 2.0,
    "test_sw2_the_turn_says_whether_its_calls_think": 2.0,
    "test_sw3_a_stop_closes_the_request": 2.0,
    "test_sw4_a_turn_with_tools_shows_what_is_being_written[journal]": 2.0,
    "test_sw4_a_turn_with_tools_shows_what_is_being_written[rows]": 2.0,
    "test_sw5_a_models_words_inside_a_tool_are_no_draft": 2.0,
    "test_sw6_the_route_sends_the_draft_apart": 2.0,
    "test_sw7_the_page_shows_the_draft_until_the_answer_is_there": 2.0,
    "test_sw10_the_other_stages_hear_the_stop_too": 2.0,
}

_CALLS = [{"function": {"name": "read_file", "arguments": {"path": "a"}}}]
_COUNTS = {"done_reason": "stop", "eval_count": 7, "prompt_eval_count": 3, "total_duration": 9}
_PIECES = ({"message": {"thinking": "hm"}}, {"message": {"content": "One "}}, {"message": {"content": "two"}},
           {"message": {"content": "", "tool_calls": _CALLS}, "done": True, **_COUNTS})
_WHOLE = {"message": {"content": "One two", "thinking": "hm", "tool_calls": _CALLS}, "done": True, **_COUNTS}


class _Pieces:
    """A stream of the client library's, which says how far it was read and whether it was closed."""

    def __init__(self):
        self.read, self.closed = 0, False

    def __iter__(self):
        return self

    def __next__(self):
        if self.read == len(_PIECES):
            raise StopIteration
        self.read += 1
        return _PIECES[self.read - 1]

    def close(self):
        self.closed = True


def _backend(monkeypatch):
    mod, backend, fake, restore = _open(monkeypatch)
    streams = []

    def chat(**kwargs):
        fake.chats.append(dict(kwargs))
        if kwargs.get("stream"):
            streams.append(_Pieces())
            return streams[-1]
        return _WHOLE

    fake.chat = chat
    fake.Client = lambda **given: fake
    return mod, backend, fake, streams, restore


def _open(monkeypatch):
    opened = _th._open({"thinks": ("completion", "thinking"), "plain": ("completion",)}, monkeypatch)
    mod, fake = opened[0], opened[1]
    monkeypatch.setattr(mod.OllamaBackend, "_bulbe_refusal", lambda self: None)  # whatever mode a suite before left
    return mod, mod.OllamaBackend(), fake, opened[-1]


def _said(response):
    return response.content, response.thinking, response.tool_calls, response.extra


def test_sw1_the_answer_is_the_same_and_its_words_come_as_written(monkeypatch):
    mod, backend, fake, streams, restore = _backend(monkeypatch)
    try:
        whole = backend.generate("plain", _th._MSGS)
        assert "stream" not in fake.chats[-1] and streams == [], "outside a turn the request is as it was"
        drafts = []
        with mod.turn_call(stopped=lambda: False, draft=lambda text, first: drafts.append((text, first))):
            read = backend.generate("plain", _th._MSGS)
            assert fake.chats[-1]["stream"] is True and drafts == [("One ", True), ("two", False)], drafts
            backend.generate("plain", _th._MSGS, options={"schema": {"type": "object"}})
            assert len(drafts) == 2, "a constrained decision is no answer to show"
        assert _said(read) == _said(whole) and read.tool_calls, (_said(read), _said(whole))
        assert streams[0].closed
        backend.generate("plain", _th._MSGS)
        assert "stream" not in fake.chats[-1], "the turn ends with its scope"
    finally:
        restore()


def test_sw2_the_turn_says_whether_its_calls_think(monkeypatch):
    mod, backend, fake, _streams, restore = _backend(monkeypatch)
    try:
        def flags(model, **given):
            backend.generate(model, _th._MSGS, **given)
            list(backend.stream(model, _th._MSGS, **given))
            return [chat.get("think") for chat in fake.chats[-2:]]

        assert flags("thinks") == [None, None]
        with mod.turn_call(think=False, stopped=lambda: False):
            assert flags("thinks") == [False, False] and flags("plain") == [None, None]
            assert flags("thinks", think=True) == [True, True], "a call that says something keeps it"
        with mod.turn_call(think=None, stopped=lambda: False):
            assert flags("thinks") == [None, None]
    finally:
        restore()


def test_sw3_a_stop_closes_the_request(monkeypatch):
    mod, backend, fake, streams, restore = _backend(monkeypatch)
    try:
        heard = []
        with mod.turn_call(stopped=lambda: bool(heard), draft=lambda text, first: heard.append(text)):
            with pytest.raises(mod.CallStoppedError):
                backend.generate("plain", _th._MSGS)
            assert heard == ["One "] and streams[0].closed and streams[0].read == 3, (heard, streams[0].read)
            asked = len(fake.chats)
            with pytest.raises(mod.CallStoppedError):
                backend.generate("plain", _th._MSGS)
            assert len(fake.chats) == asked, "a turn already stopped asks nothing"
        ended = []
        monkeypatch.setattr(mod, "_get_telemetry", lambda: SimpleNamespace(
            on_inference_start=lambda model, messages: ended.append("start") or "r1",
            on_inference_end=lambda **given: ended.append(given["request_id"])))
        heard.clear()
        with mod.turn_call(stopped=lambda: bool(heard), draft=lambda text, first: heard.append(text)):
            for _ in range(2):
                with pytest.raises(mod.CallStoppedError):
                    backend.generate("plain", _th._MSGS)
        assert ended == ["start", "r1"], ("a stopped request is counted ended, one never asked is not begun", ended)
    finally:
        restore()


def _turn(script, draft=None, journal=True, tool=None):
    """One turn with tools, its drafts beside its record; the draft hook may stop it."""
    world, close = tw.open_tools(script=script, enabled=journal, gov={})
    drafts = []

    def show(text, first):
        drafts.append((text, first))
        if draft is not None:
            draft(world)

    world.draft = show
    if tool is not None:
        world.stop_at = lambda where, before=world.stop_at: tool(world) if where == "tool" else before(where)
    try:
        (record,) = tw.run_turns(world, (("conv-1", "Where do the onions grow in notes.txt?", {}),))
    finally:
        close()
    return world, record, drafts


@pytest.mark.parametrize("journal", [True, False], ids=["journal", "rows"])
def test_sw4_a_turn_with_tools_shows_what_is_being_written(journal):
    script = [tw.call(tw.READ, content="Let me look."), tw.say("In the east beds."), tw.say("In the east beds.")]
    _world, record, drafts = _turn(script, journal=journal)
    starts = [place for place, (_text, first) in enumerate(drafts) if first]
    assert len(starts) == 2 and "".join(text for text, _first in drafts[:starts[1]]) == "Let me look.", drafts
    assert "".join(text for text, _first in drafts[starts[1]:]) == "In the east beds.", drafts
    assert "".join(record["yields"]) == "In the east beds.", record["yields"]
    assert {chat.get("think") for chat in _world.engine if chat["stream"]} <= {False, None}
    world, record, drafts = _turn(script, draft=lambda world: world.run.stop.set(), journal=journal)
    assert len(record["requests"]) == 1 or len(world.engine) == 1, "no request reaches the engine after a Stop"
    assert len(world.engine) == 1 and len(drafts) == 1, (len(world.engine), drafts)
    assert record["writes"] == [] and record["calls"] == [], record
    # The answer asked for once a decision said nothing: a Stop there is a Stop, no failure.
    words = []

    def second(world):
        words.append(1)
        world.run.stop.set()

    world, record, _drafts = _turn([tw.say(""), tw.say("In the east beds.")], draft=second, journal=journal)
    assert words == [1] and "[ERR]" not in "".join(record["yields"]) and record["writes"] == [], record["yields"]
    assert "stream_failed" not in record["results"], record["results"]


def test_sw5_a_models_words_inside_a_tool_are_no_draft():
    seen = []

    def tool(world):
        backend_module = world.loaded[tw.tp._BACKEND]
        seen.append(backend_module._TURN_CALL.get())

    script = [tw.call(tw.READ), tw.say("In the east beds."), tw.say("In the east beds.")]
    for journal in (True, False):
        _turn(script, journal=journal, tool=tool)
    assert seen == [None, None], seen


def test_sw6_the_route_sends_the_draft_apart():
    world, restore = _ut._world()
    try:
        def execute(**given):
            run = given["run"]
            run.draft("Half an ", True)
            run.draft("answer", False)
            yield "The answer."

        world.rc.executor.execute = execute
        ws = _ut._stream(world, "Where do onions grow?")
    finally:
        restore()
    drafts = [(frame["content"], frame["metadata"]) for frame in ws.sent if frame["type"] == "draft"]
    assert drafts == [("Half an ", {"start": True}), ("answer", {"start": False})], ws.sent
    (done,) = [frame for frame in ws.sent if frame["type"] == "done"]
    tokens = "".join(frame["content"] for frame in ws.sent if frame["type"] == "token")
    assert done["content"] == "The answer." == tokens, (done, tokens)
    chunks = [("draft", ("a", True)), ("draft", ("b", False)), ("draft", ("c", True)), ("draft", ("d", False))]
    world.rc._trim_backlog(chunks, 0, 1)
    assert [piece for _kind, piece in chunks] == [("a", True), ("c", True)], "a slow reader still learns where one begins"


_BEGIN, _END = _aa._STORY.split("			chats.a = [row(", 1)[0], _aa._STORY.split("		} catch (error) {", 1)[1]
_STORY = (_BEGIN + r"""			chats.a = [row('user', 'q0'), row('assistant', 'a0')];
			await C.loadConversations();
			await C.selectConversation('a');
			const now = () => [get(T.streamingDraft), get(T.streamingContent)];
			await T.sendMessage('a', 'q1'); await turn();
			last().say('draft', 'Let me', { start: true }); last().say('draft', ' look', { start: false });
			out.first = now();
			last().say('tool_call', '', { tool_name: 'read_file', success: true });
			out.called = now();
			last().say('draft', 'In the', { start: true }); last().say('draft', 'In', { start: true });
			out.anew = now();
			last().say('token', 'In the beds'); last().say('done', 'In the beds', { cancelled: false }); await turn();
			out.done = [seen(), now()];
			await T.sendMessage('a', 'q2'); await turn();
			last().say('draft', 'Half an answer', { start: true });
			void T.cancelCurrentGeneration('a'); await turn();
			last().say('done', '', { cancelled: true }); await turn();
			out.stopped = [seen(), now()];
			await T.sendMessage('a', 'q3'); await turn();
			last().say('draft', 'Not saved', { start: true });
			last().say('done', '', { cancelled: false }); await turn();
			out.ended = seen();
		} catch (error) {""" + _END).replace("__ooAskStory", "__ooDraftStory")


def test_sw7_the_page_shows_the_draft_until_the_answer_is_there():
    path = f"{_aa._LIB}/components/chat/__contract_draft_story.svelte"
    ssr().plant(path, _STORY)
    ssr().render(path, {"go": True})
    out = None
    for _ in range(100):
        out = json.loads(html.unescape(re.search(r"<pre>(.*?)</pre>", ssr().render(path, {}).html, re.S).group(1)))
        if out is not None:
            break
        time.sleep(0.05)
    assert out and "error" not in out, out
    assert out["first"] == ["Let me look", ""] and out["called"] == ["", ""] and out["anew"] == ["In", ""], out
    assert out["done"][0][-1] == "In the beds" and out["done"][1] == ["", ""], out
    assert out["stopped"][0][-1] == "Half an answer!" and out["stopped"][1] == ["", ""], out
    assert "Not saved" not in " ".join(out["ended"]), "a draft is never an answer the reader did not stop"
    page = _aa._nav._code(_aa._CHAT)
    assert "$: words = $streamingContent || $streamingDraft;" in page and "streamContent={words}" in page
    assert "{#if writing && (words || $streamingThinking)}" in page


def test_sw10_the_other_stages_hear_the_stop_too(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    mod, backend, fake, streams, restore = _backend(monkeypatch)
    try:
        now = [0.0]
        monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: now.__setitem__(0, now[0] + 40) or now[0],
                                                         time=lambda: now[0]))
        with mod.turn_call(stopped=lambda: False), pytest.raises(TimeoutError):
            backend.generate("plain", _th._MSGS, options={"timeout": 60})
        assert streams[-1].closed and streams[-1].read < len(_PIECES)
        with mod.turn_call(stopped=lambda: True), ThreadPoolExecutor(1) as pool:
            told = pool.submit(copy_context().run, backend.generate, "plain", _th._MSGS)
            assert isinstance(told.exception(), mod.CallStoppedError), "a stage's own thread is told of the turn"
    finally:
        restore()
    world, close = tw.open_tools(script=())
    try:
        turn = world.loaded["opti_oignon.agentic_executor"]._Turn()
        calls = world.loaded[tw.tp._BACKEND]._TURN_CALL

        def engine():
            for _ in range(2):
                yield calls.get().stopped()
            assert False, "read past its close"

        seen = []
        for one in turn.within(engine()):
            seen.append((one, calls.get()))
            turn.stop.set()
            if len(seen) == 2:
                break
        assert seen == [(False, None), (True, None)], "told inside the engine, and nowhere else"
    finally:
        close()
    source = (REPO / "opti_oignon/reasoning.py").read_text(encoding="utf-8")
    cut = re.findall(r"except Exception as e:\n\s+if _stop_requested\(should_stop\):\n\s+return self\._finish_stopped\(", source)
    assert len(cut) == 7, "a step cut by the Stop is no failed step"
    source = (REPO / "opti_oignon/agentic_executor.py").read_text(encoding="utf-8")
    assert source.count("for chunk in turn.within(gen):") == 3
    consensus = (REPO / "opti_oignon/consensus.py").read_text(encoding="utf-8")
    assert "pool.submit(copy_context().run, self._query_model," in consensus


# The digest of tests/executor_golden/v3/tool_path_off.json, written by ``tests/_tool_path_off_golden.py --write``.
_TOOL_PATH_OFF_V3 = "df04c7f8e80ca0dec29e32783f3c265bc34b01fb400c95343999c2f2dafc5ec6"
_V3 = "tests/executor_golden/v3/tool_path_off.json"


def _tool_path_off(monkeypatch):
    import test_tool_path_off_golden_contracts as suite

    monkeypatch.setattr(suite, "_GOLDEN_SHA256", _TOOL_PATH_OFF_V3)
    assert suite._FIXTURE.relative_to(REPO).as_posix() == _V3
    return suite


def _but_the_engine(path):
    """A golden without what the engine was handed: the requests' digests there, and the reads of what a model can do."""
    whole = json.loads((REPO / path).read_text(encoding="ascii"))
    for case in whole["cases"].values():
        for turn in case["turns"]:
            turn["trace"] = [event for event in turn["trace"] if event[0] != "engine.show"]
            for request in turn["requests"]:
                request.pop("engine", None)
    return whole


def test_sw8_every_tool_path_case_does_what_the_v3_golden_holds(monkeypatch):
    """jw33a of tests/test_tool_path_off_golden_contracts.py, word for word, on the v3 golden."""
    _tool_path_off(monkeypatch).test_jw33a_every_case_sends_admits_asks_saves_and_yields_what_the_golden_holds()
    assert _but_the_engine(_V3) == _but_the_engine(_V3.replace("v3", "v2")), "only what the engine is handed changed"


def test_sw9_a_check_on_an_absent_v3_golden_file_fails_by_name_and_creates_nothing(tmp_path, monkeypatch, capsys):
    """dl23 of tests/test_deletion_leaves_nothing_contracts.py, its assertions kept, the v3 file named."""
    suite = _tool_path_off(monkeypatch)
    golden, fixture = suite.golden, suite._FIXTURE
    captured = dict(suite._capture())
    monkeypatch.setattr(golden, "capture_in_children", lambda *args, **kwargs: dict(captured))
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    missing = tmp_path / "executor_golden" / "v3" / fixture.name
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
    sys.exit(pytest.main([__file__, "-q"]))
