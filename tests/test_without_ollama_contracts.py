"""Contracts of the application where Ollama is not running: GGUF files of this machine answer.

  * WO1 -- the automatic choice takes one of them when the active engine is away or lists nothing, the preferred name
    first, then the file being served, then the largest that leaves room in memory; while that engine lists models, only
    those are chosen from;
  * WO2 -- the launcher goes on without Ollama, and says that it is missing;
  * WO3 -- the status line names the engine that answers, and the active one as unavailable only when none does.
"""
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
import test_first_use_contracts as _fu  # noqa: E402
import test_launcher_frontend_install_contracts as _li  # noqa: E402
import test_sheet_style_contracts as _st  # noqa: E402
from _frontend import run_ts  # noqa: E402

_GB = 1024 ** 3
BUDGET_S = {
    "test_wo1_the_automatic_choice_takes_a_file[the preferred one]": 2.0,
    "test_wo1_the_automatic_choice_takes_a_file[the one served]": 2.0,
    "test_wo1_the_automatic_choice_takes_a_file[the largest with room]": 2.0,
    "test_wo1_the_automatic_choice_takes_a_file[the lightest when none has]": 2.0,
    "test_wo1_the_automatic_choice_takes_a_file[never one that does not talk]": 2.0,
    "test_wo1_the_automatic_choice_takes_a_file[never one of vectors]": 2.0,
    "test_wo1_the_automatic_choice_takes_a_file[an engine with none]": 2.0,
    "test_wo1_the_automatic_choice_takes_a_file[an engine with models]": 2.0,
    "test_wo1_the_automatic_choice_takes_a_file[no file either]": 2.0,
    "test_wo1b_every_automatic_choice_does": 2.0,
    "test_wo2_the_launcher_goes_on": 3.0,
    "test_wo3_the_line_names_who_answers": 4.0,
}

_FILES = {"big.gguf": 17 * _GB, "mid.gguf": 6 * _GB, "small.gguf": _GB}
_CASES = {
    # what the active engine lists (None: it is away), the files, the one served, the preferred name; what is chosen
    "the preferred one": (None, _FILES, None, "small.gguf", ("small.gguf", "primary")),
    "the one served": (None, _FILES, "/models/big.gguf", "gone", ("big.gguf", "emergency")),
    "the largest with room": (None, _FILES, None, "gone", ("mid.gguf", "emergency")),
    "the lightest when none has": (None, {"big.gguf": 17 * _GB, "huge.gguf": 40 * _GB}, None, "gone", ("big.gguf", "emergency")),
    "never one that does not talk": (None, {"pictures.gguf": 7 * _GB, "small.gguf": _GB}, None, "gone", ("small.gguf", "emergency")),
    "never one of vectors": (None, {"vectors.gguf": 7 * _GB, "small.gguf": _GB}, None, "gone", ("small.gguf", "emergency")),
    "an engine with none": ([], _FILES, None, "gone", ("mid.gguf", "emergency")),
    "an engine with models": (["chat"], _FILES, "/models/big.gguf", "gone", ("chat", "emergency")),
    "no file either": (None, {}, None, "gone", ("gone", "unavailable")),
}


@pytest.mark.parametrize("case", _CASES)
def test_wo1_the_automatic_choice_takes_a_file(case, monkeypatch):
    lists, files, served, preferred, due = _CASES[case]
    mod, restore = _fu._router({"chat": ("4B", _fu._WRITES)})
    held = types.ModuleType("opti_oignon.gguf_server")
    held.gguf_backend = lambda: SimpleNamespace(
        list_models=lambda: [SimpleNamespace(name=name, extra={"size_bytes": size}) for name, size in files.items()],
        served_path=lambda: served, talks=lambda name: not name.startswith("pictures"))
    try:
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "opti_oignon.gguf_server", held)
            clients = sys.modules["opti_oignon.registry_clients"]
            patch.setattr(clients, "installed_model_names", lambda: lists)
            patch.setattr(clients, "writes_text", lambda model, backend=None: not model.startswith("vectors"))
            patch.setattr(mod.os, "sysconf", lambda name: {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 32 * _GB // 4096}[name])
            router = mod.ModelRouter()
            # What an engine that is away listed before is what it no longer serves.
            router._available_models = ["before"] if lists is None and files else []
            assert router.find_best_available(preferred, ["before"]) == due
    finally:
        restore()


def test_wo1b_every_automatic_choice_does(monkeypatch):
    """The choice by profile and the one of a model that sees too; and the engine is asked again until it is back."""
    mod, restore = _fu._router({"chat": ("4B", _fu._WRITES)})
    held = types.ModuleType("opti_oignon.gguf_server")
    held.gguf_backend = lambda: SimpleNamespace(
        list_models=lambda: [SimpleNamespace(name="eyes.gguf", extra={"size_bytes": _GB})], served_path=lambda: None, talks=lambda name: True)
    profiles = [SimpleNamespace(name=name, has_capability=lambda what: True) for name in ("before", "eyes.gguf")]
    known = SimpleNamespace(_ensure_loaded=lambda: None, count=2, find_best_for_task=lambda *_, **__: profiles)
    lists = None
    try:
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "opti_oignon.gguf_server", held)
            patch.setattr(sys.modules["opti_oignon.registry_clients"], "installed_model_names", lambda: lists)
            patch.setattr(mod, "profile_manager", known)
            patch.setattr(mod, "MODEL_PROFILES_AVAILABLE", True)
            router = mod.ModelRouter()
            chosen = lambda: (router._select_model_with_profiles("general", "general", "balanced")[0], router.find_best_vision_model()[0])  # noqa: E731
            router._available_models = ["before"]
            assert chosen() == ("eyes.gguf", "eyes.gguf")
            lists = ["before"]
            assert chosen() == ("before", "before"), "it answers again"
            lists = None
            router.get_available_models(force_refresh=True)
            assert chosen() == ("eyes.gguf", "eyes.gguf")
            lists = ["before"]
            assert chosen() == ("before", "before"), "one missed answer is not kept for a minute"
    finally:
        restore()


def test_wo2_the_launcher_goes_on(tmp_path, capsys):
    without = _st._again(_li, "_launch", {"ui._check_ollama = lambda: True": "ui._check_ollama = lambda: False"})
    assert without(_li._project(tmp_path, hidden=_li._hidden(_li._LOCK)), _li._Run()) == "ports"
    said = capsys.readouterr().out
    assert "not reachable" in said and "GGUF" in said and "ollama serve" in said


_DRIVER = """
const { answering } = await import(process.env.OO_ANSWERING);
const one = (name, healthy, count, active = false) => ({ name, healthy, active, model_count: count });
const said = JSON.parse(process.env.OO_CASES).map(([rows, chosen]) => answering(rows.map((row) => one(...row)), chosen)?.name ?? null);
console.log('GOT ' + JSON.stringify(said));
console.log('PASS line');
"""


def test_wo3_the_line_names_who_answers():
    cases = [
        ([["ollama", True, 4, True], ["llama_server", True, 2]], "ollama", "ollama"),
        ([["ollama", False, None, True], ["llama_server", True, 2]], "ollama", "llama_server"),
        ([["ollama", False, None, True], ["llama_server", True, 0]], "ollama", "ollama"),
        ([["ollama", False, None, True], ["llama_server", False, 2]], "ollama", "ollama"),
        ([["ollama", False, None, True], ["other", True, None]], None, "ollama"),
        ([], None, None),
    ]
    out = run_ts({"OO_ANSWERING": "frontend/src/lib/stores/answering.ts"}, _DRIVER, "line",
                 env={"OO_CASES": json.dumps([case[:2] for case in cases])})
    (got,) = [json.loads(line[4:]) for line in out.splitlines() if line.startswith("GOT ")]
    assert got == [case[2] for case in cases]
    store = Path(__file__).resolve().parents[1] / "frontend/src/lib/stores/backendStatus.ts"
    assert "backend: answering(backends, list.active_backend)" in store.read_text(encoding="utf-8")
