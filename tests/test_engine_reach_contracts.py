"""Contracts of when a turn is said to be out of reach.

  * ER1 -- with Ollama away, a model that another engine of this machine runs is asked of it, with the onion and without,
    with tools and without;
  * ER2 -- with Ollama away, one of its models is refused as before, whatever other engine is there, and so is one whose
    engine cannot be asked; Ollama there, no engine is looked up.

No model and no engine is reached.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _onion_tool_world as tw  # noqa: E402
import _onion_window_world as ow  # noqa: E402

BUDGET_S = {
    "test_er1_an_engine_of_this_machine_answers_with_ollama_away[onion]": 3.0,
    "test_er1_an_engine_of_this_machine_answers_with_ollama_away[without]": 3.0,
    "test_er1_an_engine_of_this_machine_answers_with_ollama_away[tools]": 3.0,
    "test_er2_a_model_of_ollama_stays_out_of_reach": 2.0,
}


def _knows(world, module):
    """The world's engine recognises the turn's model, as the one that runs a file does."""
    for backend in module.get_backend_registry().backends():
        backend.model_info = lambda name: SimpleNamespace(name=name)


@pytest.mark.parametrize("how", ["onion", "without", "tools"])
def test_er1_an_engine_of_this_machine_answers_with_ollama_away(how):
    if how == "tools":
        world, close = tw.open_tools(script=[tw.say("All is well.")], gov={}, offline=True, llama=True)
    else:
        world, close = ow.open_world(journal={} if how == "onion" else {"enabled": False}, gov={}, offline=True,
                                     backend="llama_server", slots=[{"n_ctx": 32768}])
    try:
        _knows(world, world.executor_module)
        (record,) = (tw if how == "tools" else ow).run_turns(world, (("conv-1", "How is the garden?", {}),))
    finally:
        close()
    said = str(record["yields"])
    assert "ffline" not in said and "refused" not in said, said
    assert world.requests[-1], "the engine was asked"


def test_er2_a_model_of_ollama_stays_out_of_reach(monkeypatch):
    import opti_oignon.executor  # noqa: F401

    module = sys.modules["opti_oignon.executor"]
    online, looked = [False], []
    monkeypatch.setattr(module, "NETWORK_MANAGER_AVAILABLE", True)
    monkeypatch.setattr(module, "_network_manager", type("N", (), {"is_online": property(lambda self: online[0])})())
    monkeypatch.setattr(module, "INFERENCE_BACKEND_AVAILABLE", True)

    def registry(backend):
        def resolve(model):
            looked.append(model)
            if isinstance(backend, Exception):
                raise backend
            return backend
        monkeypatch.setattr(module, "get_backend_registry", lambda: SimpleNamespace(resolve_backend=resolve))

    def engine(name, known):
        return SimpleNamespace(name=name, model_info=lambda model: SimpleNamespace(name=model) if known else None)

    for name, backend, away in (
            ("the file's own engine", engine("llama_server", True), False),
            ("in this very process", engine("llama_cpp", True), False),
            ("another engine is there, and does not know it", engine("llama_server", False), True),
            ("Ollama's", engine("ollama", True), True),
            ("no engine at all", None, True),
            ("the registry cannot say", RuntimeError("no"), True)):
        registry(backend)
        assert module._out_of_reach("some-model") is away, name
    online[0] = True
    looked.clear()
    assert module._out_of_reach("some-model") is False and not looked, "nothing is looked up with Ollama there"
    online[0] = False
    monkeypatch.setattr(module, "INFERENCE_BACKEND_AVAILABLE", False)
    assert module._out_of_reach("some-model") is True
    monkeypatch.setattr(module, "NETWORK_MANAGER_AVAILABLE", False)
    assert module._out_of_reach("some-model") is False, "nobody reads the network: nothing is refused for it"
