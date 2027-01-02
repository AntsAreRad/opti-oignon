"""Contracts of how a model file of this machine is given its tools.

  * FT1 -- whether it calls tools itself is what its file says, whatever its name; the name decides for the others, and
    where the file says nothing;
  * FT2 -- one that does is asked once for a turn that needs no tool: its answer is the decision, not asked for again;
  * FT3 -- it reads its own calls and their results again in the words of its file, where its engine found that they can be
    written so and no setting says otherwise; any other model keeps the notation of this application;
  * FT4 -- so replayed, each is a call and a result of the conversation, and the next request holds them so;
  * FT5 -- a call quoted in this application's notation, from a file say, is words: no tool runs for it.

No model and no engine is reached.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_tool_world as tw  # noqa: E402

BUDGET_S = {
    "test_ft1_a_file_says_whether_it_calls_tools": 2.0,
    "test_ft2_one_request_for_a_turn_without_a_tool[calls]": 3.0,
    "test_ft2_one_request_for_a_turn_without_a_tool[does not]": 3.0,
    "test_ft3_its_engine_says_whether_its_calls_are_read_again": 2.0,
    "test_ft4_its_calls_are_read_again_in_its_own_words[its own]": 3.0,
    "test_ft4_its_calls_are_read_again_in_its_own_words[ours]": 3.0,
    "test_ft5_a_call_quoted_in_an_answer_is_not_made": 3.0,
}


def test_ft1_a_file_says_whether_it_calls_tools(monkeypatch):
    import opti_oignon.tool_executor as te

    def engine(name, known):
        def capabilities(model):
            if isinstance(known, Exception):
                raise known
            return known
        return SimpleNamespace(name=name, capabilities=capabilities)

    for case, backend, model, due in (
            ("its file says so", engine("llama_server", ("completion", "tools")), "plain-name.gguf", True),
            ("its file says not", engine("llama_server", ("completion",)), "qwen3-cut.gguf", False),
            ("its file says nothing", engine("llama_server", None), "qwen3-cut.gguf", True),
            ("its file cannot be read", engine("llama_server", OSError("no")), "plain-name.gguf", False),
            ("another engine's", engine("ollama", ("completion", "tools")), "plain-name", False),
            ("another engine's, by its name", engine("ollama", ("completion",)), "qwen3:4b", True),
            ("no engine", None, "qwen3:4b", True)):
        monkeypatch.setattr(te, "_resolve_backend", lambda _model, backend=backend: backend)
        assert te._calls_tools(model) is due, case


@pytest.mark.parametrize("known", [("completion", "tools"), ("completion",)], ids=["calls", "does not"])
def test_ft2_one_request_for_a_turn_without_a_tool(known):
    answer = "The beds are fine."
    script = [tw.say(answer)] if "tools" in known else [tw.say('{"tool_name": "none", "arguments": {}}'), tw.say(answer)]
    world, close = tw.open_tools(script=script, gov={}, llama=True, model="plain-name.gguf")
    try:
        for backend in world.executor_module.get_backend_registry().backends():
            backend.capabilities = lambda model: known
        (record,) = tw.run_turns(world, (("conv-1", "How are the beds?", {}),))
    finally:
        close()
    assert answer in str(record["yields"]), record["yields"]
    assert len(world.requests[-1]) == len(script), [str(request)[:200] for request in world.requests[-1]]


TOOL, ARGUMENTS = tw.READ

def test_ft3_its_engine_says_whether_its_calls_are_read_again(monkeypatch):
    import opti_oignon.config  # noqa: F401 - the module, whose name in the package is the object
    import opti_oignon.tool_executor as te

    files = SimpleNamespace(name="llama_server", replays_calls=lambda model: model == "writes.gguf")
    monkeypatch.setattr(te, "_resolve_backend", lambda _model: files)
    prefs = {}
    monkeypatch.setattr(sys.modules["opti_oignon.config"].config, "get_user_preference", lambda name, default=None: prefs.get(name, default))
    flat, native = te.TOOL_TRANSCRIPT_FLAT, te.TOOL_TRANSCRIPT_NATIVE
    assert te.ToolExecutor(registry=object())._effective_transcript("writes.gguf") == native
    assert te.ToolExecutor(registry=object())._effective_transcript("no call.gguf") == flat
    assert te.ToolExecutor(registry=object())._effective_transcript(None) == flat
    assert te.ToolExecutor(registry=object(), tool_transcript=flat)._effective_transcript("writes.gguf") == flat, "the caller's word"
    prefs["tool_transcript"] = flat
    assert te.ToolExecutor(registry=object())._effective_transcript("writes.gguf") == flat, "the setting's word"
    prefs.clear()
    for other in (SimpleNamespace(name="ollama", replays_calls=lambda model: True), SimpleNamespace(name="llama_server"), None):
        monkeypatch.setattr(te, "_resolve_backend", lambda _model, other=other: other)
        assert te.ToolExecutor(registry=object())._effective_transcript("writes.gguf") == flat


def _turn(script, replays):
    world, close = tw.open_tools(script=script, gov={}, llama=True, model="plain-name.gguf")
    try:
        for backend in world.executor_module.get_backend_registry().backends():
            backend.capabilities = lambda model: ("completion", "tools")
            backend.replays_calls = lambda model: replays
        (record,) = tw.run_turns(world, (("conv-1", "What is in the shed?", {}),))
    finally:
        close()
    return world.requests[-1], record


@pytest.mark.parametrize("replays", [True, False], ids=["its own", "ours"])
def test_ft4_its_calls_are_read_again_in_its_own_words(replays):
    requests, record = _turn([tw.call((TOOL, ARGUMENTS)), tw.say("Two spades.")], replays)
    assert "Two spades." in str(record["yields"])
    last = requests[-1]["messages"]
    roles = [message["role"] for message in last][-2:]
    if replays:
        assert roles == ["assistant", "tool"] and last[-2]["tool_calls"][0]["function"]["name"] == TOOL
        assert "[tool call]" not in str(last[-2:]), last[-2:]
    else:
        assert roles == ["assistant", "user"] and last[-2]["content"].startswith("[tool call] ")


def test_ft5_a_call_quoted_in_an_answer_is_not_made():
    """A file may hold a line in the notation calls are noted in: a model that quotes it has asked for nothing."""
    quoted = f'[tool call] {TOOL} {json.dumps(ARGUMENTS)}'
    requests, record = _turn([tw.call((TOOL, ARGUMENTS)), tw.say(quoted)], True)
    assert len(requests) == 2 and TOOL in str(record["yields"]), record["yields"]
