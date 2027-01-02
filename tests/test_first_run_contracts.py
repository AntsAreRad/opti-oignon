"""Contracts of what a person is told the first time a model runs on their card, which its driver gets ready for a minute.

  * FR1 -- the engine tells it once: as long as the driver kept nothing for the file, never after, and never where no such
    card runs it;
  * FR2 -- a turn of the chat shows it among its statuses, whichever way it asks the model, and nothing else of what the
    engine tells; the page has words for it.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
from _frontend import run_ts  # noqa: E402
from test_own_engine_contracts import _heard, world  # noqa: E402, F401

BUDGET_S = {
    "test_fr1_the_engine_tells_it_once": 6.0,
    "test_fr2_a_turn_shows_it": 3.0,
    "test_fr2b_the_page_has_words_for_it": 4.0,
}


def test_fr1_the_engine_tells_it_once(world, tmp_path, monkeypatch):  # noqa: F811
    module, told = world.module, []
    for folder in ("cuda_v13", "vulkan"):
        (world.libraries / folder).mkdir()
    monkeypatch.setattr(module, "CARDS", {"cuda_v13": str(tmp_path), "vulkan": str(tmp_path)})
    monkeypatch.setenv("CUDA_CACHE_PATH", str(tmp_path / "none"))

    def starts(cards):
        held = world.backend(cards=cards)
        del told[:]
        with world.engine.turn_call(heard=lambda what, data: told.append(what)):
            _heard(held, "a.gguf", "go")
        held.unload_all()
        return told.count("building")

    assert (starts("none"), starts("vulkan")) == (0, 0)
    assert (starts("cuda_v13"), starts("cuda_v13")) == (1, 1), "nothing was kept: it is built again"
    for kept in ("own", "over"):
        place = module.built_for([world.folder / "a.gguf"], world.libraries) / kept / "index"
        place.write_text("built")
        assert starts("cuda_v13") == 0, kept
        place.unlink()


def test_fr2_a_turn_shows_it(monkeypatch):
    import opti_oignon.agentic_executor as ae
    from opti_oignon import inference_backend as engine

    shown, begun = [], []

    class _Begun(Exception):
        pass

    def begins(turn):
        begun.append(turn)
        raise _Begun

    monkeypatch.setattr(ae, "_begin_cached_turn", begins)
    with pytest.raises(_Begun):
        for _ in ae.AgenticExecutor().execute("How are the beds?", None, on_status=shown.append):
            pass
    (turn,), deaf = begun, ae._Turn(None)

    def asked():
        call = engine._TURN_CALL.get()
        for what in ("engine", "building", "piece"):
            call.heard(what)
        yield "word"

    with deaf.calling():
        assert list(asked()) == ["word"]
    with turn.calling(draft=False):
        assert list(asked()) == ["word"]
    assert list(turn.within(asked())) == ["word"]
    assert shown == [ae._BUILDING] * 2


_DRIVER = """
const words = await import(process.env.OO_WORDS);
const line = words.statusLine(process.env.OO_SAID);
console.log('GOT ' + JSON.stringify({ line, word: words.WORDS.building }));
console.log('PASS words');
"""


def test_fr2b_the_page_has_words_for_it():
    import opti_oignon.agentic_executor as ae

    out = run_ts({"OO_WORDS": "frontend/src/lib/chat/loaderWords.ts"}, _DRIVER, "words", env={"OO_SAID": ae._BUILDING})
    (got,) = [json.loads(line[4:]) for line in out.splitlines() if line.startswith("GOT ")]
    assert got["line"]["key"] == "building" and "once" in got["word"]
