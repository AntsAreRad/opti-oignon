"""Contracts of the window a conversation has on a GGUF file of this machine.

  * LW1 -- the onion plans under what the file was made for, loaded or not, never under the context its server starts
    with when nobody asks; the server is started again with the context the turn is admitted at;
  * LW2 -- a server someone else started is held to its slots, and a file that says nothing to the context it is
    started with;
  * LW3 -- a file no engine could name yet has the default limits for that time only.

The server is a stand-in program; no model and no engine is reached.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_gguf_files_contracts import _gguf, _say, world  # noqa: E402, F401

BUDGET_S = {
    "test_lw1_the_onion_plans_under_what_the_file_was_made_for": 3.0,
    "test_lw2_another_server_keeps_its_slots": 3.0,
    "test_lw3_a_file_not_named_yet_is_asked_about_again": 2.0,
}


def _planned(world, monkeypatch, held, known):  # noqa: F811
    """The window the onion plans ``far.gguf`` under, in an application whose only engine is ``held``."""
    from types import SimpleNamespace

    import opti_oignon.executor  # noqa: F401

    module = sys.modules["opti_oignon.executor"]
    registry = world.engine.BackendRegistry()
    registry.register(held)
    monkeypatch.setattr(module, "INFERENCE_BACKEND_AVAILABLE", True)
    monkeypatch.setattr(module, "get_backend_registry", lambda: registry)
    monkeypatch.setattr(module, "CONTEXT_MANAGER_AVAILABLE", True)
    monkeypatch.setattr(module, "cm_get_model_limits", lambda _model: SimpleNamespace(context_window=known))
    return module.Executor._onion_model_window(SimpleNamespace(), "far.gguf")


def test_lw1_the_onion_plans_under_what_the_file_was_made_for(world, monkeypatch):  # noqa: F811
    _gguf(world.folder / "far.gguf", context=262144)
    held = world.backend(n_ctx=2048)
    assert _planned(world, monkeypatch, held, 262144) == (262144, 262144, True, None), "not loaded"
    assert held.generate("far.gguf", _say("hi")).content
    assert held.context_for("far.gguf") == 2048
    assert _planned(world, monkeypatch, held, 262144) == (262144, 262144, True, None), "loaded with less"
    assert held.generate("far.gguf", _say("hi"), options={"num_ctx": 16384}).content
    assert held.slots()[0]["n_ctx"] == 16384, "the context asked is the one it is started again with"


def test_lw2_another_server_keeps_its_slots(world, monkeypatch):  # noqa: F811
    _gguf(world.folder / "far.gguf", context=262144)
    held = world.backend(n_ctx=2048)
    monkeypatch.setattr(held, "_someone_elses", lambda: True)
    monkeypatch.setattr(world.engine.LlamaServerBackend, "health_check", lambda self: True)
    monkeypatch.setattr(held, "slots", lambda: [{"n_ctx": 6000}, {"n_ctx": 4096}])
    assert held.context_most("far.gguf") is None
    assert _planned(world, monkeypatch, held, 262144) == (4096, 4096, True, None)
    monkeypatch.undo()
    silent = world.backend(n_ctx=2048)
    monkeypatch.setattr(silent, "_header", lambda _path: {})
    assert silent.context_most("far.gguf") is None and _planned(world, monkeypatch, silent, 262144)[0] == 2048


def test_lw3_a_file_not_named_yet_is_asked_about_again(monkeypatch):
    from opti_oignon import context_manager as module

    said = []
    held = module.ContextManager()
    monkeypatch.setattr(held, "_fetch_ollama_info", lambda _model: None)
    monkeypatch.setattr(type(held), "_file_context", staticmethod(lambda _model: said[-1] if said else None))
    assert held.get_model_limits("new.gguf").context_window < 100000, "control: nobody knows it"
    said.append(262144)
    assert held.get_model_limits("new.gguf").context_window == 262144
