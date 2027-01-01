"""Contracts of how a model file of this machine is given its tools.

  * FT1 -- whether it calls tools itself is what its file says, whatever its name; the name decides for the others, and
    where the file says nothing;
  * FT2 -- one that does is asked once for a turn that needs no tool: its answer is the decision, not asked for again.

No model and no engine is reached.
"""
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
