"""Contracts of the models Ollama keeps, run by the application's own engine: no Ollama has to run.

  * KM1 -- a model named for this engine runs from the folder it is kept in, with its settings, its system words and the
    file that sees for it; Ollama is asked nothing of what it is, and need not be there;
  * KM2 -- a pattern gives every model that is kept, and no name that is not; one kept nowhere is still asked of Ollama;
  * KM3 -- a model made for vectors, which says nothing of how it is spoken to, gives them, beside the one that writes;
  * KM4 -- without Ollama the models kept are listed here; with it they are in its own list, once;
  * KM6 -- a model of Ollama's that this engine refuses to open is run by Ollama: the same request, whole, and those
    that follow; a file of the user's that is refused, or an engine that fell, is an error said in its words;
  * KM7 -- a model that sees keeps its eyes, whichever engine opened it first;
  * KM5 -- the engine that starts from the configuration is given the patterns and the folder.

The engine is a stand-in program; no model, no Ollama and no folder of this machine is read.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_gguf_files_contracts import _Lender  # noqa: E402
from test_model_shelf_contracts import shelf  # noqa: E402, F401
from test_own_engine_contracts import _heard, world  # noqa: E402, F401

BUDGET_S = {
    "test_km1_a_model_kept_runs_without_ollama": 5.0,
    "test_km2_a_pattern_gives_those_that_are_kept": 5.0,
    "test_km3_vectors_of_a_model_kept": 5.0,
    "test_km4_who_lists_them": 2.0,
    "test_km6_what_is_refused_goes_back": 6.0,
    "test_km5_the_configuration_gives_them": 2.0,
    "test_km7_a_search_first_leaves_it_its_eyes": 5.0,
}


@pytest.fixture
def kept(shelf):  # noqa: F811
    model, eyes, vectors = shelf.file(), shelf.file(arch="clip"), shelf.file(arch="bert", template="")
    shelf.old("mine", shelf.manifest(shelf.layer("model", model), shelf.layer("projector", eyes), shelf.layer("system", "You are Ada."),
                                     shelf.layer("params", {"top_k": 20, "num_ctx": 1024})), tag="4b")
    shelf.old("vectors", shelf.manifest(shelf.layer("model", vectors)))
    shelf.model, shelf.eyes, shelf.vectors = shelf.at(model), shelf.at(eyes), [shelf.at(vectors)]
    return shelf


def test_km1_a_model_kept_runs_without_ollama(world, kept):  # noqa: F811
    for lender in (None, _Lender({})):
        held = world.backend(lent=["mine:4b"], lender=lender, shelf=kept.module)
        assert held.capabilities("mine:4b") == ("completion", "tools", "thinking", "vision") and held.context_for("mine:4b") == 1024
        opened = json.loads(_heard(held, "mine:4b", "see")[0])["open"]
        assert opened["model"] == f"/model/{kept.model.name}" and opened["eyes"] == f"/model/{kept.eyes.name}" and opened["room"] == 1024
        assert [one.name for one in held.loaded_models()] == ["mine:4b"] and "mine:4b" not in getattr(lender, "asked", [])
        written = held._payload("mine:4b", [{"role": "user", "content": "x"}], {}, None, None, None)
        assert written["messages"][0] == {"role": "system", "content": "You are Ada."} and written["top_k"] == 20
        assert held.delete("mine:4b")["success"] is False and kept.model.exists()
        assert held.unload_model("mine:4b") is True


def test_km7_a_search_first_leaves_it_its_eyes(world, kept):  # noqa: F811
    from opti_oignon.inference_backend import aside
    held = world.backend(lent=["mine:4b"], lender=None, shelf=kept.module)
    assert "vision" in held.capabilities("mine:4b")
    with aside():
        assert json.loads(_heard(held, "mine:4b", "see")[0])["open"]["eyes"] == f"/model/{kept.eyes.name}"
    assert json.loads(_heard(held, "mine:4b", "see")[0])["open"]["eyes"] == f"/model/{kept.eyes.name}"


def test_km2_a_pattern_gives_those_that_are_kept(world, kept, tmp_path):  # noqa: F811
    from test_gguf_files_contracts import _blob

    lender = _Lender({"far:latest": f"FROM {_blob(tmp_path, 'aa')}\n", "other:latest": "FROM nowhere\n"})
    held = world.backend(lent=["*", "far"], lender=lender, shelf=kept.module)
    assert held.model_info("mine:4b") is not None and held.model_info("mine") is None is held.model_info("other")
    assert held.model_info("far") is not None and lender.asked == ["far:latest"], "Ollama is asked of the one it was named for alone"
    assert sorted(set(held.files()) - set(held.own_files())) == ["far:latest", "mine:4b", "vectors:latest"]
    assert _heard(held, "a.gguf", "go")[0] == "w0 w1" and held._named("a.gguf") == "a.gguf"
    with pytest.raises(RuntimeError, match="in no model directory"):
        _heard(held, "other", "go")
    some = world.backend(lent=["mi*"], lender=lender, shelf=kept.module)
    assert some.model_info("mine:4b") is not None and some.model_info("vectors") is None


def test_km3_vectors_of_a_model_kept(world, kept):  # noqa: F811
    held = world.backend(lent=["*"], lender=None, shelf=kept.module)
    _heard(held, "mine:4b", "go")
    assert held.capabilities("vectors") == ("embedding",) and held.embed_many("vectors", ["ab", "c"]) == [[2, 1.0], [1, 1.0]]
    assert sorted(one.name for one in held.loaded_models()) == ["mine:4b", "vectors"]


def test_km4_who_lists_them(world, kept):  # noqa: F811
    lender = _Lender({})
    held = world.backend(lent=["*"], lender=lender, shelf=kept.module)
    own = sorted(held.own_files())
    assert sorted(one.name for one in held.list_models()) == own
    lender.health_check = lambda: False
    assert sorted(one.name for one in held.list_models()) == sorted([*own, "mine:4b", "vectors:latest"])


def test_km6_what_is_refused_goes_back(world, kept, monkeypatch):  # noqa: F811
    from opti_oignon import own_engine

    seen = []

    class Lender(_Lender):
        def stream(self, *given):
            seen.append(("stream", *given))
            yield SimpleNamespace(content="from Ollama")

        def generate(self, *given):
            seen.append(("generate", *given))
            return SimpleNamespace(content="from Ollama")

        def embed_many(self, *given):
            seen.append(("vectors", *given))
            return [[9.0]]

        def chances(self, *given):
            return None

    said = [{"role": "user", "content": "go"}]
    refused = own_engine.OwnEngineBackend._launch

    def fails(self, path, *rest):
        if path in broken:
            raise own_engine.NotOpened("a family of no graph")
        return refused(self, path, *rest)
    monkeypatch.setattr(own_engine.OwnEngineBackend, "_launch", fails)
    broken = {kept.model, *kept.vectors}
    lender = Lender({})
    held = world.backend(lent=["*"], lender=lender, shelf=kept.module)
    assert [one.content for one in held.stream("mine:4b", said, {"num_ctx": 512}, "5m", False)] == ["from Ollama"]
    assert seen == [("stream", "mine:4b", said, {"num_ctx": 512}, "5m", False, None)]
    # The choice of an engine then passes this one over, until it is tried again.
    assert held.model_info("mine:4b") is None is held._file("mine:4b") and "mine:4b" not in held.files()
    monkeypatch.setattr(own_engine.time, "monotonic", lambda now=own_engine.time.monotonic: now() + own_engine.GIVEN_BACK_FOR_S + 1)
    assert held.model_info("mine:4b") is not None
    assert held.generate("mine:4b", said).content == "from Ollama" and seen[-1][:3] == ("generate", "mine:4b", said)
    held._lent_said.clear()
    assert held.chances("mine:4b", said, ["A"]) is None and held.model_info("mine:4b") is None
    assert held.embed_many("vectors", ["ab"]) == [[9.0]] and seen[-1] == ("vectors", "vectors", ["ab"], None)
    # The user's own file is no model of Ollama's; and nothing is given to an Ollama that is not there.
    broken = {world.folder / "a.gguf"}
    with pytest.raises(own_engine.NotOpened, match="no graph"):
        list(held.stream("a.gguf", said))
    broken, lender.health_check = {kept.model}, lambda: False
    held._lent_said.clear()
    with pytest.raises(own_engine.NotOpened, match="no graph"):
        held.generate("mine:4b", said)
    # What the engine itself says: a refusal is one, a fall is not.
    broken, count = set(), len(seen)
    for name, error in (("broken.gguf", own_engine.NotOpened), ("crash.gguf", RuntimeError)):
        (world.folder / name).write_bytes((world.folder / "a.gguf").read_bytes())
        with pytest.raises(error, match="could not be loaded") as why:
            held.generate(name, said)
        assert isinstance(why.value, own_engine.NotOpened) is (name == "broken.gguf")
    assert len(seen) == count


def test_km5_the_configuration_gives_them(world, kept, tmp_path, monkeypatch):  # noqa: F811
    from opti_oignon import inference_backend as engine

    written = tmp_path / "backends.yaml"
    written.write_text(json.dumps({"llama_server": {"start": True, "engine": "llama.cpp"}, "llama_cpp": {"model_dirs": [str(world.folder)]},
                                   "per_model_overrides": {"*": "llama_server", "*.gguf": "llama_server"}}))
    held = engine.init_backends_from_config(str(written)).get("llama_server")
    assert held._shelf is kept.module and held._lent == ["*"] and held.model_info("mine:4b") is not None
