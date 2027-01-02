"""Contracts of the GGUF files run by the application's own engine, a program spoken to on its pipes alone.

  * OE1 -- an answer is read as it is written: thoughts, words and calls apart, what it cost, why it ended; the request
    says how words are chosen, else the model's file does, else what is usual;
  * OE22 -- where no thought was asked for and no tool is offered, the engine is told that there is none, if it knows how;
  * OE23 -- a model's calls are read again in its own words where the engine that runs it found that they can be;
  * OE2 -- the engine is shut in: it sees its libraries and the file it runs, read only, no other file of the person's,
    no network, no variable of the application;
  * OE3 -- a turn that is stopped, or an answer nobody reads any more, ends in the engine, which serves the next one;
    one that does not end ends with the engine;
  * OE4 -- an engine that ends says why, whether it was loading or answering, and the next request starts another;
  * OE5 -- the settings choose it; where it is not built, or cannot be shut in as the mode asks, the reason is said;
  * OE6 -- a file made for vectors gives one a text; any other gives none, and none is made up;
  * OE7 -- an engine started elsewhere on the address is used as before, and this one has no address of its own;
  * OE8 -- the engine that is built opens a file and says what it is (played where it is built);
  * OE9 -- a picture goes to the engine with the message it came in, and the file that sees is found beside the model,
    never one made for another; a model without one says that it sees nothing;
  * OE10 -- a card is used where there is one: its own devices are let in and no other, with the layers planned, else
    those admitted, else as many as the engine finds room for; no layer, no card;
  * OE11 -- a model in several files is given whole, in order;
  * OE12 -- what a card's driver builds is kept model by model, within a measure, and goes when it is the oldest;
  * OE13 -- an engine that a file took hold of fills no memory of ours, holds nobody up and is ended;
  * OE14 -- a stop is heard whatever the engine is doing: while it reads, and while it does not listen;
  * OE15 -- what it says that means nothing is an error of the engine, and nothing else;
  * OE16 -- its folder is counted and dropped whatever it did to it, bounded while it runs, and left while it is used;
  * OE17 -- it does not outlive the application, even one that is killed;
  * OE18 -- what it says it took of the card is what the application counts as taken by it, so that the same file opened
    for a longer text still has that place;
  * OE19 -- a file made for vectors runs beside the one that writes: neither sends the other away, each is counted for
    its own place, let go of alone or with all, and in a reading of what is loaded both are there;
  * OE21 -- the small questions of a search are asked of their model beside the one that writes, which stays loaded; the
    same model for both is loaded once, whoever came first; another model that comes to write has the card first;
  * OE20 -- the chances of given words to open an answer come from one reading, nothing written nor thought; an engine
    that does not say, or a word that is several, gives none, and a refusal of another kind is still an error.

The engine is a stand-in program that speaks as the real one does; no model is reached.
"""
import contextlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_gguf_files_contracts import _gguf, _gone, _port, _say  # noqa: E402

BUDGET_S = {
    "test_oe1_an_answer_read_as_it_is_written": 4.0,
    "test_oe2_the_engine_is_shut_in": 3.0,
    "test_oe3_what_nobody_reads_ends": 6.0,
    "test_oe3b_an_engine_that_does_not_stop_is_ended": 6.0,
    "test_oe4_an_engine_that_ends_says_why": 5.0,
    "test_oe5_the_settings_choose_it": 2.0,
    "test_oe5b_what_is_missing_is_said": 2.0,
    "test_oe6_vectors": 3.0,
    "test_oe7_a_server_started_elsewhere": 3.0,
    "test_oe22_nothing_is_thought_where_no_thought_was_asked_for": 4.0,
    "test_oe23_it_says_whether_a_models_calls_are_read_again": 5.0,
    "test_oe8_the_built_engine": 5.0,
    "test_oe18_what_it_took_of_the_card_is_its_own": 4.0,
    "test_oe21_a_search_asks_beside_the_one_that_writes": 6.0,
    "test_oe21b_the_mycelium_asks_beside": 2.0,
    "test_oe20_the_chances_of_given_words": 3.0,
    "test_oe19_vectors_beside_the_one_that_writes": 5.0,
    "test_oe9_a_picture_goes_with_its_message": 4.0,
    "test_oe9b_the_file_that_sees_is_found": 2.0,
    "test_oe10_the_card_and_its_layers": 5.0,
    "test_oe11_a_model_in_several_files": 3.0,
    "test_oe13_an_engine_that_is_not_ours_any_more": 6.0,
    "test_oe13b_what_it_says_fills_no_memory": 8.0,
    "test_oe14_a_stop_is_heard_whatever_it_does": 6.0,
    "test_oe15_what_means_nothing_is_its_error": 5.0,
    "test_oe16_its_folder_is_bounded_whatever_it_does": 8.0,
    "test_oe17_it_does_not_outlive_the_application": 6.0,
    "test_oe12_what_the_card_builds_is_kept_model_by_model": 5.0,
}

_STAND_IN = r'''#!%s
import json, os, socket, sys, time, queue, threading
lines = queue.Queue()
def read():
    for line in sys.stdin:
        lines.put(json.loads(line))
        if '"numb"' in line: time.sleep(60)
    lines.put(None)
threading.Thread(target=read, daemon=True).start()
def say(**what): print(json.dumps(what), flush=True)
first = lines.get()["open"]
model = first["model"]
if "broken" in model: say(refused="the file has no output_norm.weight"); sys.exit(1)
if "crash" in model: print("ggml: abort", file=sys.stderr, flush=True); os.abort()
if "slow" in model: time.sleep(30)
say(opened={"family": "qwen3", "way": "own", "settings": {"temperature": 0.6, "top_k": 7} if "set" in model else {}, **({"knows": ["still"]} if "still" in model else {}), **({"replays": "again" in model} if "gain" in model else {})})
def reach(path, how):
    try:
        with open(path, how): return True
    except OSError: return False
def out():
    try: socket.create_connection(("127.0.0.1", 9), 0.3); return "open"
    except ConnectionRefusedError: return "this machine's"
    except OSError as why: return "none"
while (one := lines.get()) is not None:
    me = one.get("id")
    if "vector" in one: say(id=me, vectors=[[len(text), 1.0] for text in one["vector"]["texts"]]); continue
    if "write" not in one: continue
    asked = one["write"]
    words = asked["messages"][-1]["content"]
    if words == "refuse": say(id=me, refused="0 words to read"); continue
    say(id=me, reading={"read": 512, "of": 900}); say(id=999, text="another's")
    among = {"among": [{"A": 0.5, "B": 0.25, "odd": 2, "words": [0]}.get(one, 0.0) for one in asked["among"]]} if "among" in asked and words != "older" else {}
    if "two words" in asked.get("among", []): say(id=me, refused="'two words' is no single word of this model"); continue
    say(id=me, read={"words": 900, "held": 100, "seconds": 0.5, "loose": [], **among})
    if asked.get("most") == 0 and words != "asked": say(id=me, written={"words": 0, "calls": 0, "why": "room", "seconds": 0.0}); continue
    if words == "see":
        others = [name for name in os.listdir("/proc") if name.isdigit()]
        words = json.dumps({"home": reach(%r, "r"), "model": reach(model, "rb"), "writes": reach(model, "ab"), "env": sorted(os.environ), "net": socket.if_nameindex(), "at": out(), "pids": len(others), "open": first})
        say(id=me, text=words, sure=1.0)
    elif words == "asked": say(id=me, text=json.dumps(asked), sure=1.0)
    elif words == "die": say(id=me, text="a", sure=1.0); print("failed to compute", file=sys.stderr, flush=True); os._exit(3)
    elif words in ("long", "deaf"):
        for n in range(1000):
            say(id=me, text=f"w{n} ", sure=0.5); time.sleep(0.01)
            if words == "long" and not lines.empty() and lines.queue[0] == {"stop": me}: break
    elif words == "flood":
        for n in range(40): sys.stdout.write("x" * 2 ** 20)
        sys.stdout.flush(); time.sleep(30)
    elif words == "chatter":
        while True: say(id=me, text="x", sure=0.5)
    elif words == "calls":
        for n in range(1500): say(id=me, call={"name": "clock", "arguments": {"zone": "x" * 60000}})
    elif words == "nested":
        print("\n".join(['{"id": 999, "of": [' + ",".join(["[]"] * 21000) + "]}"] * 300), flush=True)
    elif words == "reads":
        for n in range(100): say(id=me, reading={"read": n, "of": 100}); time.sleep(0.05)
    elif words.startswith("odd"): print(words[3:].replace("ME", str(me)), flush=True)
    elif words == "shout":
        print("y" * 300000, file=sys.stderr, flush=True); say(id=me, text="done", sure=0.5)
    elif words == "call":
        say(id=me, thought="hm", sure=0.5); say(id=me, call={"name": "clock", "arguments": {"zone": "UTC"}})
    else:
        say(id=me, thought="hm", sure=0.5); say(id=me, mark="<x>", sure=0.5); say(id=me, text="w0 ", sure=0.5); say(id=me, text="w1", sure=0.5)
    say(id=me, written={"words": 3, "calls": 0, "why": "room" if words == "room" else "end", "seconds": 0.25})
'''


@pytest.fixture
def world(tmp_path, monkeypatch):
    from opti_oignon import inference_backend, own_engine

    monkeypatch.setattr(inference_backend, "_governor_admission", lambda *a, **k: None)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    secret = tmp_path / "secret.txt"
    secret.write_text("mine")
    program = tmp_path / "engine"
    program.write_text(_STAND_IN % ("/usr/bin/python3", str(secret)))
    program.chmod(0o755)
    libraries = tmp_path / "libraries"
    libraries.mkdir()
    (libraries / "libggml-base.so").write_bytes(b"")
    folder = tmp_path / "models"
    folder.mkdir()
    for name in ("a.gguf", "b.gguf", "set.gguf", "broken.gguf", "crash.gguf", "slow.gguf"):
        _gguf(folder / name)
    _gguf(folder / "embed.gguf", arch="nomic-bert")
    made = []

    def backend(**more):
        one = own_engine.OwnEngineBackend(**{"host": f"http://127.0.0.1:{_port()}", "model_dirs": [str(folder)], "program": str(program), "libraries": str(libraries), "cards": "none", **more})
        made.append(one)
        return one

    yield SimpleNamespace(backend=backend, module=own_engine, engine=inference_backend, folder=folder, program=program, libraries=libraries)
    for one in made:
        one.unload_all()
    time.sleep(0.05)
    # The system leaves shut folders in them, which would outlast the run.
    for place in (tmp_path / "cache").glob("opti-oignon/cards/" + "?" * 32):
        own_engine._grown(place, sys.maxsize, 400)


def _line_of(process: Path) -> bytes:
    try:
        return (process / "cmdline").read_bytes()
    except OSError:
        return b""


def _heard(backend, model, words, **options):
    chunks = list(backend.stream(model, _say(words), options or None))
    return "".join(c.content for c in chunks), "".join(c.thinking for c in chunks), chunks[-1]


def test_oe1_an_answer_read_as_it_is_written(world):
    held = world.backend()
    text, thought, last = _heard(held, "a.gguf", "go")
    assert (text, thought) == ("w0 w1", "hm") and last.done
    assert last.extra == {"prompt_eval_count": 900, "prompt_eval_duration": 500_000_000, "eval_count": 3, "eval_duration": 250_000_000, "done_reason": "stop"}
    whole = held.generate("a.gguf", _say("room"))
    assert (whole.content, whole.thinking, whole.extra["done_reason"]) == ("w0 w1", "hm", "length")
    called = held.generate("a.gguf", _say("call"), {"tools": [{"type": "function", "function": {"name": "clock"}}]})
    assert called.tool_calls == [{"name": "clock", "arguments": {"zone": "UTC"}}] and called.extra["tool_calls"] == 1
    assert _heard(held, "a.gguf", "call")[2].extra["tool_calls"] == 1
    # What the request says, what the file says, what is usual: in that order.
    asked = json.loads(_heard(held, "a.gguf", "asked")[0])
    assert (asked["temperature"], asked["top_k"], asked["top_p"], asked["min_p"]) == (0.8, 40, 0.95, 0.05)
    assert "most" not in asked and "tools" not in asked and "schema" not in asked and len(asked["now"]) == 6
    assert "ahead" not in asked and json.loads(world.backend(ahead=False).generate("a.gguf", _say("asked")).content)["ahead"] is False
    assert asked["seed"] != json.loads(_heard(held, "a.gguf", "asked")[0])["seed"]
    more = {"temperature": 0, "seed": 5, "num_predict": 9, "stop": "END", "repeat_penalty": 1.1, "tools": [{"x": 1}], "schema": {"type": "object"}}
    asked = json.loads(held.generate("set.gguf", _say("asked"), more, think=False).content)
    assert (asked["temperature"], asked["top_k"], asked["seed"], asked["most"], asked["stops"], asked["repeat_penalty"]) == (0, 7, 5, 9, ["END"], 1.1)
    assert asked["ahead"] is False, "the same draw is asked for: a guess may change it by a last bit"
    assert asked["tools"] == [{"x": 1}] and asked["schema"] == {"type": "object"} and asked["sets"] == {"enable_thinking": False}
    with pytest.raises(RuntimeError, match="refused the request: 0 words to read"):
        held.generate("set.gguf", _say("refuse"))
    assert held.opened()["way"] == "own" and [m.name for m in held.loaded_models()] == ["set.gguf"]


def test_oe22_nothing_is_thought_where_no_thought_was_asked_for(world):
    held = world.backend()
    def asked(name, more=None, **how):
        return json.loads(held.generate(name, _say("asked"), more, **how).content)
    _gguf(world.folder / "still.gguf")
    for name in ("still.gguf", "a.gguf"):
        due = name == "still.gguf"
        assert ("still" in asked(name, think=False)) is due, "one built before is not asked what it does not know"
        assert "still" not in asked(name) and "still" not in asked(name, think=True)
        assert "still" not in asked(name, {"tools": [{"x": 1}]}, think=False), "a tool is taken after a few words of thought"
    heard = list(held.stream("still.gguf", _say("asked"), think=False))
    assert json.loads("".join(piece.content or "" for piece in heard))["still"] is True


def test_oe23_it_says_whether_a_models_calls_are_read_again(world):
    held = world.backend()
    for name, due in (("again.gguf", True), ("gain.gguf", False), ("a.gguf", False)):
        _gguf(world.folder / name)
        assert held.replays_calls(name) is False, "not before it runs: nobody tried it"
        held.generate(name, _say("asked"))
        assert held.replays_calls(name) is due and held.replays_calls("absent.gguf") is False, name
    held.unload_all()
    assert held.replays_calls("again.gguf") is False


def test_oe2_the_engine_is_shut_in(world, monkeypatch):
    if world.module.shutil.which("bwrap") is None:
        pytest.skip("bubblewrap is not installed")
    monkeypatch.setenv("OO_TEST_SECRET", "mine")
    seen = json.loads(_heard(world.backend(threads=3), "a.gguf", "see")[0])
    assert seen["model"] and not seen["home"] and not seen["writes"]
    assert set(seen["env"]) <= {"PWD", "LC_CTYPE"} and seen["net"] in ([], [[1, "lo"]]) and seen["at"] != "open"
    # Itself, what holds it, and no process of anyone else.
    assert seen["pids"] <= 3
    assert seen["open"].pop("bytes") > 0
    assert seen["open"] == {"model": "/model/a.gguf", "libraries": "/engine/lib", "room": 4096, "threads": 3}


def test_oe3_what_nobody_reads_ends(world):
    held = world.backend()
    reading = held.stream("a.gguf", _say("long"))
    assert next(reading).content == "w0 "
    pid = held._process()[0].pid
    reading.close()
    began = time.monotonic()
    assert _heard(held, "a.gguf", "go")[0] == "w0 w1" and held._process()[0].pid == pid
    assert time.monotonic() - began < 5, "the next one waited for all of an answer nobody read"
    # A turn's own stop, though the engine says nothing meanwhile; and one that waits for another's answer.
    stop = threading.Event()
    threading.Timer(0.4, stop.set).start()
    with world.engine.turn_call(stopped=stop.is_set), pytest.raises(world.engine.CallStoppedError):
        held.generate("a.gguf", _say("long"))
    reading = held.stream("a.gguf", _say("long"))
    next(reading)
    with world.engine.turn_call(stopped=lambda: time.monotonic() > until), pytest.raises(world.engine.CallStoppedError):
        until = time.monotonic() + 0.4
        held.generate("a.gguf", _say("go"))
    reading.close()
    assert _heard(held, "a.gguf", "go")[0] == "w0 w1" and held._process()[0].pid == pid


def test_oe3b_an_engine_that_does_not_stop_is_ended(world, monkeypatch):
    monkeypatch.setattr(world.module, "_HUSH_WITHIN_S", 0.5)
    held = world.backend()
    reading = held.stream("a.gguf", _say("deaf"))
    next(reading)
    pid = held._process()[0].pid
    reading.close()
    assert held._process() is None and _gone(pid)
    assert _heard(held, "a.gguf", "go")[0] == "w0 w1"


def test_oe4_an_engine_that_ends_says_why(world):
    held = world.backend()
    for name, why in (("broken.gguf", "could not be loaded: the file has no output_norm.weight"), ("crash.gguf", "could not be loaded: ggml: abort")):
        with pytest.raises(RuntimeError, match=why):
            _heard(held, name, "go")
        assert held._process() is None
    with pytest.raises(RuntimeError, match="the engine ended: failed to compute"):
        _heard(held, "a.gguf", "die")
    assert _heard(held, "a.gguf", "go")[0] == "w0 w1"
    threading.Timer(0.5, held.unload_all).start()
    began = time.monotonic()
    with pytest.raises(world.engine.CallStoppedError):
        _heard(held, "slow.gguf", "go")
    assert time.monotonic() - began < 5


def test_oe5_the_settings_choose_it(world, tmp_path, monkeypatch):
    from opti_oignon.gguf_server import GgufServerBackend

    monkeypatch.setattr(world.module, "own_program", lambda: world.program)
    monkeypatch.setattr(world.module, "own_libraries", lambda folder: world.libraries)
    for said, kind in (("engine: oo", world.module.OwnEngineBackend), ("engine: llama.cpp", GgufServerBackend), ("n_ctx: 512", GgufServerBackend)):
        config = tmp_path / "backends.yaml"
        config.write_text(f"llama_cpp:\n  model_dirs: [{world.folder}]\nllama_server:\n  start: true\n  {said}\n")
        registry = world.engine.BackendRegistry()
        monkeypatch.setattr(world.engine, "_registry_instance", registry)
        world.engine.init_backends_from_config(str(config))
        assert type(registry.get("llama_server")) is kind, said


def test_oe5b_what_is_missing_is_said(world, monkeypatch, tmp_path):
    for more, why in (({"program": str(tmp_path / "none")}, "not built"), ({"libraries": str(tmp_path)}, "libraries were not found")):
        held = world.backend(**more)
        assert not held.health_check()
        with pytest.raises(RuntimeError, match=why):
            _heard(held, "a.gguf", "go")
    monkeypatch.setattr(world.module.shutil, "which", lambda name: None)
    held = world.backend()
    monkeypatch.setattr(world.engine, "_live_mode", lambda: "bulbe")
    assert "shut in" in held._startable()
    monkeypatch.setattr(world.engine, "_live_mode", lambda: "daily")
    assert held._startable() is None
    assert json.loads(_heard(held, "a.gguf", "see")[0])["open"]["model"] == str(world.folder / "a.gguf")


def test_oe6_vectors(world):
    held = world.backend()
    assert held.embed_many("embed.gguf", ["a", "four"]) == [[1, 1.0], [4, 1.0]] and held.embed("embed.gguf", "ab") == [2, 1.0]
    assert held.embed("a.gguf", "ab") is None and held.embed_many("none.gguf", ["a"]) is None


def test_oe7_a_server_started_elsewhere(world):
    held = world.backend()
    _heard(held, "a.gguf", "go")
    assert held.endpoint() == world.engine.ENDPOINT_IN_PROCESS and held.served_path() == str(world.folder / "a.gguf") and held.slots() == []
    held.unload_all()
    assert held.endpoint().startswith("http://127.0.0.1:") and held.opened() == {}
    away = world.backend(host="http://192.0.2.1:8080")
    assert "not on this machine" in away._startable()


def test_oe8_the_built_engine(world, tmp_path):
    from opti_oignon.own_engine import OwnEngineBackend, own_libraries, own_program

    if own_program() is None or own_libraries() is None:
        pytest.skip("the engine is not built here, or ggml's libraries are not installed")
    held = OwnEngineBackend(host=f"http://127.0.0.1:{_port()}", model_dirs=[str(world.folder)])
    try:
        # A header and no tensor: it is the engine itself that says so.
        with pytest.raises(RuntimeError, match="could not be loaded: (?!the engine|.*ended without)"):
            _heard(held, "a.gguf", "go")
        assert held._process() is None
    finally:
        held.unload_all()
    assert os.access(own_program(), os.X_OK)


def test_oe21_a_search_asks_beside_the_one_that_writes(world):
    from opti_oignon.inference_backend import aside

    held = world.backend()
    names = lambda: sorted(one.name for one in held.loaded_models())  # noqa: E731
    pid = lambda place: place._process()[0].pid  # noqa: E731
    _heard(held, "a.gguf", "go")
    first = pid(held)
    # Asked while an answer is being written.
    reading = held.stream("a.gguf", _say("long"))
    assert next(reading).content == "w0 "
    made: list = []

    def search():
        with aside():
            made.append(held.cost_model("b.gguf")["weights_gb"])
            made.append(held.generate("b.gguf", _say("go")).content)
            made.append(held.chances("b.gguf", _say("which"), ["A"]))
    asked = threading.Thread(target=search, daemon=True)
    asked.start()
    asked.join(5)
    waited = asked.is_alive()
    if waited:
        reading.close()
        asked.join(5)
    assert not waited and made[1:] == ["w0 w1", [0.5]] and next(reading).content == "w1 ", made
    reading.close()
    assert names() == ["a.gguf", "b.gguf"] and pid(held) == first and held._reader._process()[1].name == "b.gguf"
    # The one that writes answers a search itself; the one of the searches, once asked to write, writes where it is.
    second = pid(held._reader)
    with aside():
        assert _heard(held, "a.gguf", "go")[0] == "w0 w1"
    assert _heard(held, "b.gguf", "go")[0] == "w0 w1" and (pid(held), pid(held._reader)) == (first, second) and names() == ["a.gguf", "b.gguf"]
    # Another one comes to write: it has the card before a place is counted for it.
    (world.folder / "c.gguf").write_bytes((world.folder / "a.gguf").read_bytes())
    seen = []
    admitted = held._context
    held._context = lambda *given: seen.append(held._reader._process()) or admitted(*given)
    _heard(held, "c.gguf", "go")
    assert names() == ["c.gguf"] and seen[0] is None, "counted beside the other"
    held._context = admitted
    with aside():
        _heard(held, "b.gguf", "go")
    assert names() == ["b.gguf", "c.gguf"] and held.unload_model("b.gguf") is True and names() == ["c.gguf"]
    # One that is answering a search is not cut.
    with aside():
        reading = held.stream("b.gguf", _say("long"))
        next(reading)
    _heard(held, "a.gguf", "go")
    assert next(reading).content == "w1 " and names() == ["a.gguf", "b.gguf"]
    reading.close()
    assert held.unload_all() == 2 and names() == []


def test_oe21b_the_mycelium_asks_beside(monkeypatch):
    from types import SimpleNamespace

    from opti_oignon import inference_backend
    from opti_oignon.mycelium import bridge, vectors

    seen = []
    say = lambda what: seen.append((what, inference_backend._ASIDE.get()))  # noqa: E731
    backend = SimpleNamespace(name="llama_server", generate=lambda *given, **more: say("asked") or SimpleNamespace(content="yes"))
    monkeypatch.setattr(vectors, "_registry", lambda: SimpleNamespace(resolve_backend=lambda model: backend))
    monkeypatch.setattr(vectors, "_governor", lambda: SimpleNamespace(admit=lambda model, caller: say("admitted")))
    monkeypatch.setattr(bridge, "_on_this_machine", lambda backend: True)
    assert bridge.Asker("m", 5).ask("does it?", 1) == "yes" and seen == [("admitted", True), ("asked", True)]
    assert inference_backend._ASIDE.get() is False


def test_oe20_the_chances_of_given_words(world):
    held = world.backend()
    assert held.chances("a.gguf", _say("which"), ["B", "A", "C"]) == [0.25, 0.5, 0.0]
    for words, among in (("older", ["A"]), ("which", ["A", "two words"]), ("which", ["odd"]), ("which", ["words"]), ("which", [])):
        assert held.chances("a.gguf", _say(words), among) is None, (words, among)
    with pytest.raises(RuntimeError, match="0 words to read"):
        held.chances("a.gguf", _say("refuse"), ["A"])
    asked = []
    told = held._ask
    held._ask = lambda what, within: asked.append(what["write"]) or told(what, within)
    held.chances("a.gguf", _say("which"), ["A"], {"num_ctx": 2048, "temperature": 0.0})
    assert asked[0]["most"] == 0 and asked[0]["among"] == ["A"] and asked[0]["sets"] == {"enable_thinking": False}, asked
    assert _heard(held, "a.gguf", "go")[0] == "w0 w1", "the next request is another's"


def test_oe19_vectors_beside_the_one_that_writes(world):
    held = world.backend()
    _gguf(world.folder / "embed2.gguf", arch="nomic-bert", context=2048)
    assert held.cost_model("embed.gguf")["weights_gb"] > 0
    _heard(held, "a.gguf", "go")
    pid = held._process()[0].pid
    # Asked while an answer is being written: it does not wait for its end, nor end it.
    reading = held.stream("a.gguf", _say("long"))
    assert next(reading).content == "w0 "
    made: list = []
    asked = threading.Thread(target=lambda: made.extend([held.embed_many("embed.gguf", ["ab", "c"]), held.embed("embed.gguf", "abc")]), daemon=True)
    asked.start()
    asked.join(5)
    waited = asked.is_alive()
    if waited:
        reading.close()
        asked.join(5)
    assert not waited and made == [[[2, 1.0], [1, 1.0]], [3, 1.0]], "the vectors waited for the answer to end"
    assert next(reading).content == "w1 "
    reading.close()
    assert _heard(held, "a.gguf", "go")[0] == "w0 w1" and held._process()[0].pid == pid, "the one that writes was loaded again"
    assert sorted(one.name for one in held.loaded_models()) == ["a.gguf", "embed.gguf"]
    assert held.cost_model("embed.gguf") is None is held.cost_model("a.gguf"), "both are loaded: neither is to be"
    # What takes the place of a file is weighed against that one alone.
    assert held.cost_model("embed2.gguf")["weights_gb"] < 1e-6 and held.context_for("embed2.gguf") == 2048
    assert held.opened()["family"] == "qwen3" and held.served_path() == str(world.folder / "a.gguf")
    assert held.unload_model("embed.gguf") is True and [one.name for one in held.loaded_models()] == ["a.gguf"]
    held.embed("embed2.gguf", "a")
    assert held.unload_model("a.gguf") is True and [one.name for one in held.loaded_models()] == ["embed2.gguf"]
    assert held.embed("embed2.gguf", "ab") == [2, 1.0]
    _heard(held, "b.gguf", "go")
    assert held.delete("embed2.gguf")["success"] is True and not (world.folder / "embed2.gguf").exists()
    assert [one.name for one in held.loaded_models()] == ["b.gguf"]
    held.embed("embed.gguf", "a")
    assert held.unload_all() == 2 and held.loaded_models() == []


def test_oe9_a_picture_goes_with_its_message(world):
    held = world.backend()
    said = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "yes"}, {"role": "user", "content": "asked"}]
    chunks = "".join(chunk.content for chunk in held.stream("a.gguf", said, None, images=["AAAA"]))
    asked = json.loads(chunks)["messages"]
    assert [message.get("images") for message in asked] == [None, None, ["AAAA"]]
    assert json.loads(held.generate("a.gguf", said, images=["AAAA", "BBBB"]).content)["messages"][-1]["images"] == ["AAAA", "BBBB"]
    whole = json.loads(held.generate("a.gguf", said[:2], prompt="asked", images=["CCCC"]).content)["messages"]
    assert [message.get("images") for message in whole] == [None, None, ["CCCC"]] and "images" not in said[-1]
    from opti_oignon.gguf_server import in_order

    merged = in_order([{"role": "user", "content": "a", "images": ["1"]}, {"role": "user", "content": "b", "images": ["2"]}])
    assert merged == [{"role": "user", "content": "a\n\nb", "images": ["1", "2"]}]


def test_oe9b_the_file_that_sees_is_found(world, tmp_path):
    from opti_oignon.own_engine import eyes_of

    def folder(name, *files):
        made = tmp_path / name
        made.mkdir()
        for file in files:
            _gguf(made / file)
        return made

    both = folder("both", "medgemma-4b-it-Q4_K_M.gguf", "qwen-vl-3b-Q8_0.gguf", "mmproj-medgemma-4b-it-f16.gguf", "qwen-vl-3b.mmproj-Q8_0.gguf", "mmproj-qwen-f16.gguf", "other-7b.gguf")
    assert eyes_of(both / "medgemma-4b-it-Q4_K_M.gguf").name == "mmproj-medgemma-4b-it-f16.gguf"
    assert eyes_of(both / "qwen-vl-3b-Q8_0.gguf").name == "qwen-vl-3b.mmproj-Q8_0.gguf"
    assert eyes_of(both / "other-7b.gguf") is None
    alone = folder("alone", "gemma-3-Q4_0-00001-of-00002.gguf", "gemma-3-Q4_0-00002-of-00002.gguf", "mmproj-F16.gguf")
    assert eyes_of(alone / "gemma-3-Q4_0-00001-of-00002.gguf").name == "mmproj-F16.gguf"
    # A number says which model it is: none is given the eyes of the one before it.
    ages = folder("ages", "gemma-4-12b-it-Q4_K_M.gguf", "gemma-3-12b-it-Q4_K_M.gguf", "mmproj-gemma-3-12b-it-f16.gguf", "Phi-3-mini.gguf", "mmproj-Phi-4-mini.gguf")
    assert [eyes_of(ages / f"{name}.gguf") for name in ("gemma-4-12b-it-Q4_K_M", "Phi-3-mini")] == [None, None]
    assert eyes_of(ages / "gemma-3-12b-it-Q4_K_M.gguf").name == "mmproj-gemma-3-12b-it-f16.gguf"
    several = folder("several", "a.gguf", "b.gguf", "mmproj-F16.gguf")
    assert eyes_of(several / "a.gguf") is None
    away = folder("away", "c.gguf")
    (away / "mmproj-c.gguf").symlink_to(alone / "mmproj-F16.gguf")
    assert eyes_of(away / "c.gguf") is None
    held = world.backend(model_dirs=[str(both)])
    assert "vision" in held.capabilities("medgemma-4b-it-Q4_K_M.gguf") and "vision" not in held.capabilities("other-7b.gguf")
    assert held.model_info("medgemma-4b-it-Q4_K_M.gguf").extra["families"][-1] == "clip" and "families" not in held.model_info("other-7b.gguf").extra
    _heard(held, "medgemma-4b-it-Q4_K_M.gguf", "go")
    first = json.loads(_heard(held, "medgemma-4b-it-Q4_K_M.gguf", "see")[0])
    assert first["open"]["eyes"] == "/model/mmproj-medgemma-4b-it-f16.gguf" and first["model"]


def test_oe10_the_card_and_its_layers(world, tmp_path, monkeypatch, caplog):
    from opti_oignon import placement

    module = world.module
    shown = tmp_path / "card"
    monkeypatch.setattr(module, "CARDS", {"cuda_v13": str(shown), "vulkan": str(tmp_path)})
    (world.libraries / "vulkan").mkdir()
    # A folder without its card, a card without its folder: neither is one.
    assert module.own_cards(world.libraries) == "vulkan" and module.own_cards(world.libraries, "cuda_v13") is None
    (world.libraries / "cuda_v13").mkdir()
    shown.write_text("")
    assert module.own_cards(world.libraries) == "cuda_v13" and module.own_cards(world.libraries, "vulkan") == "vulkan"
    assert module.own_cards(world.libraries, "none") is None and module.own_cards(world.libraries, "../x") is None
    plan = SimpleNamespace(n_gpu_layers=None)
    monkeypatch.setattr(placement, "load_placement_plan", lambda name: plan)
    held, path = world.backend(cards="auto"), world.folder / "a.gguf"
    assert held._placed(path, None, world.libraries) == {"cards": "cuda_v13"}
    assert held._placed(path, 12, world.libraries) == {"cards": "cuda_v13", "layers": 12}
    assert held._placed(path, 0, world.libraries) == {} and world.backend(cards="none")._placed(path, 12, world.libraries) == {}
    plan.n_gpu_layers = 3
    assert held._placed(path, 12, world.libraries)["layers"] == 3
    # What this engine does not read of the placement is said, not passed over.
    caplog.clear()
    held._placed(path, 12, world.libraries)
    assert not caplog.records
    plan.n_cpu_moe, plan.no_kv_offload, plan.type_k = 4, False, "q8_0"
    held._placed(path, 12, world.libraries)
    assert "n_cpu_moe, type_k of a.gguf" in caplog.text
    plan.n_gpu_layers = -1
    assert held._placed(path, None, world.libraries)["layers"] == 999
    if module.shutil.which("bwrap") is None:
        pytest.skip("bubblewrap is not installed")
    plan.n_gpu_layers = None
    assert json.loads(_heard(held, "a.gguf", "see")[0])["open"]["cards"] == "cuda_v13"
    devices = tmp_path / "dev"
    devices.mkdir()
    for name in ("nvidia0", "nvidia11", "nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", "nvidia-modeset", "nvidia-caps", "sda"):
        (devices / name).write_text("")
    monkeypatch.setattr(module, "DEVICES", devices)
    alone, card = (module.confined(world.program, world.libraries, [path], cards) for cards in (None, "cuda_v13"))
    let_in = [card[at + 1] for at, word in enumerate(card) if word == "--dev-bind-try"]
    assert "--dev-bind-try" not in alone and [Path(name).name for name in let_in] == ["nvidia-uvm", "nvidia0", "nvidia11", "nvidiactl"]
    assert not any(word in ("--dev-bind", "--bind") for word in card)
    seen = module.confined(world.program, world.libraries, [path], "vulkan")
    assert [seen[at + 1] for at, word in enumerate(seen) if word == "--dev-bind-try"] == ["/dev/dri"]


def test_oe11_a_model_in_several_files(world):
    names = [f"big-0000{at}-of-00003.gguf" for at in (1, 2, 3)]
    for name in names:
        _gguf(world.folder / name)
    held = world.backend()
    opened = json.loads(_heard(held, names[0], "see")[0])["open"]
    where = Path(opened["model"]).parent
    assert opened["parts"] == [str(where / name) for name in names[1:]] and names[1] not in held.own_files()


def test_oe12_what_the_card_builds_is_kept_model_by_model(world, tmp_path, monkeypatch):
    module, base = world.module, tmp_path / "cache" / "opti-oignon" / "cards"
    one, other = world.folder / "a.gguf", world.folder / "embed.gguf"
    first = module.built_for([one], world.libraries)
    assert first.parent == base and first.stat().st_mode & 0o77 == 0 and module.built_for([one], world.libraries) == first
    # Another file, a file that sees with it, the same name with other bytes: what one left is not read by the others.
    changed = {first, module.built_for([other], world.libraries), module.built_for([one, other], world.libraries)}
    one.write_bytes(one.read_bytes() + b"\0")
    assert len(changed | {module.built_for([one], world.libraries)}) == 4
    # Of the oldest models nothing is kept, and what is not one of these folders is left alone.
    (base / "mine").mkdir()
    for at, held in enumerate(sorted(base.glob("?" * 32))):
        os.utime(held, (at, at))
    monkeypatch.setattr(module, "KEPT_FOR_CARDS", 2)
    kept = module.built_for([one], world.libraries)
    assert kept.is_dir() and len(list(base.glob("?" * 32))) == 2 and (base / "mine").is_dir()
    monkeypatch.setattr(module, "CARDS", {"cuda_v13": str(tmp_path), "vulkan": str(tmp_path)})
    for folder in ("cuda_v13", "vulkan"):
        (world.libraries / folder).mkdir()
    monkeypatch.setenv("CUDA_CACHE_PATH", str(tmp_path / "none"))
    for cards, writes in (("cuda_v13", [str(kept / "own")]), ("vulkan", []), (None, [])):
        command = module.confined(world.program, world.libraries, [one], cards, kept if writes else None)
        if command is None:
            pytest.skip("bubblewrap is not installed")
        assert [command[at + 1] for at, word in enumerate(command) if word == "--bind"] == writes, cards
    seen, was = [], module.confined
    monkeypatch.setattr(module, "confined", lambda *asked: seen.append(asked[4]) or was(*asked))
    for cards, writes in (("cuda_v13", True), ("vulkan", False), ("none", False)):
        held = world.backend(cards=cards)
        _heard(held, "a.gguf", "go")
        held.unload_all()
        assert (seen.pop() is not None) == writes, cards
    # What the driver built for the other programs of this account is seen too, and stays as it was.
    usual = tmp_path / "usual"
    usual.mkdir()
    (usual / "index").write_text("theirs")
    monkeypatch.setenv("CUDA_CACHE_PATH", str(usual))
    command = module.confined(world.program, world.libraries, [one], "cuda_v13", kept)
    if module._lays_over(usual, kept):
        assert "--bind" not in command and command[command.index("--overlay-src") + 1] == str(usual)
        writes = [*command[:command.index("--")], "--", "/usr/bin/sh", "-c", "cat /built/index && echo mine > /built/index && echo new > /built/more"]
        assert module.subprocess.run(writes, capture_output=True, text=True, check=True).stdout == "theirs"
        assert [(one.name, one.read_text()) for one in usual.iterdir()] == [("index", "theirs")] and (kept / "over" / "more").read_text() == "new\n"
        monkeypatch.setattr(module, "KEPT_FOR_CARDS", 1)
        os.utime(kept, (1, 1))
        module.built_for([other], world.libraries)
        assert not kept.exists()
    monkeypatch.setattr(module, "_lays_over", lambda *asked: False)
    kept = module.built_for([one], world.libraries)
    assert "--overlay" not in (command := module.confined(world.program, world.libraries, [one], "cuda_v13", kept)) and "--bind" in command
    # What grew past all measure is not kept.
    with open(kept / "own" / "big", "wb") as big:
        big.truncate(module.BUILT_BYTES + 1)
    assert not list((module.built_for([one], world.libraries) / "own").iterdir())
    # Where no folder can be made, the model runs all the same.
    monkeypatch.setenv("XDG_CACHE_HOME", str(one))
    assert module.built_for([one], world.libraries) is None and _heard(world.backend(cards="cuda_v13"), "a.gguf", "go")[0] == "w0 w1"


def test_oe13_an_engine_that_is_not_ours_any_more(world, monkeypatch):
    """A file that took hold of the engine is still shut in: what it says fills no memory, and holds nobody up."""
    module = world.module
    monkeypatch.setattr(module, "_LINE", 2 ** 20)
    monkeypatch.setattr(module, "_HUSH_WITHIN_S", 0.5)
    held = world.backend()
    # A line without an end.
    began = time.monotonic()
    reading = held.stream("a.gguf", _say("flood"))
    timer = threading.Timer(3, held.unload_all)
    timer.start()
    with pytest.raises(RuntimeError, match="the engine ended"):
        next(reading)
    timer.cancel()
    assert time.monotonic() - began < 2.5 and held._process() is None
    # With it, all that it had shut in.
    assert not [one for one in Path("/proc").glob("[0-9]*") if str(world.program).encode() in _line_of(one)]
    # Words without an end, faster than they are read: no more wait than have room, and it is ended when nobody wants them.
    reading = held.stream("a.gguf", _say("chatter"))
    next(reading)
    pid = held._process()[0].pid
    time.sleep(0.5)
    assert held._heard.qsize() <= module._WAITING
    done = threading.Thread(target=reading.close, daemon=True)
    done.start()
    done.join(3)
    assert not done.is_alive() and _gone(pid)
    # What it writes of itself is kept in part.
    assert _heard(held, "a.gguf", "shout")[0] == "done"
    assert sum(len(line) for line in held._said) <= 60 * 4096
    assert _heard(held, "a.gguf", "go")[0] == "w0 w1"


def _own_memory() -> int:
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def test_oe13b_what_it_says_fills_no_memory(world, monkeypatch):
    monkeypatch.setattr(world.module, "_HUSH_WITHIN_S", 0.5)
    held = world.backend()
    _heard(held, "a.gguf", "go")
    before = _own_memory()
    # Lines short to write and long to hold, said when nobody asks.
    _heard(held, "a.gguf", "nested")
    time.sleep(1)
    assert _own_memory() - before < 80 * 2 ** 20
    assert _heard(held, "a.gguf", "go")[0] == "w0 w1"
    # Calls without an end, with nobody to stop them.
    began = time.monotonic()
    with pytest.raises(RuntimeError, match="without an end"):
        _heard(held, "a.gguf", "calls")
    assert time.monotonic() - began < 3 and _own_memory() - before < 160 * 2 ** 20
    assert _heard(held, "a.gguf", "go")[0] == "w0 w1"


def test_oe14_a_stop_is_heard_whatever_it_does(world, monkeypatch):
    monkeypatch.setattr(world.module, "_HUSH_WITHIN_S", 0.5)
    held = world.backend()

    def stopped(words, said=None):
        began = time.monotonic()
        with world.engine.turn_call(stopped=lambda: time.monotonic() > began + 0.4), pytest.raises(world.engine.CallStoppedError):
            list(held.stream("a.gguf", said or _say(words)))
        return time.monotonic() - began

    _heard(held, "a.gguf", "go")
    assert stopped("chatter") < 2 and stopped("reads") < 2
    # It read the last line it will ever read: the next one, longer than a pipe, never goes whole.
    _heard(held, "a.gguf", "numb")
    pid = held._process()[0].pid
    assert stopped(None, _say("z" * 400000)) < 2 and _gone(pid)
    _heard(held, "a.gguf", "numb")
    monkeypatch.setattr(world.module, "_TOLD_WITHIN_S", 0.5)
    with pytest.raises(RuntimeError, match="does not listen"):
        _heard(held, "a.gguf", "z" * 400000)
    # One that is too long is refused here, and costs nobody the engine.
    _heard(held, "a.gguf", "go")
    pid = held._process()[0].pid
    monkeypatch.setattr(world.module, "_ASKED", 2 ** 16)
    with pytest.raises(RuntimeError, match="too large"):
        _heard(held, "a.gguf", "z" * 2 ** 17)
    assert _heard(held, "a.gguf", "go")[0] == "w0 w1" and held._process()[0].pid == pid


def test_oe15_what_means_nothing_is_its_error(world):
    held = world.backend()
    for odd in ('"read": 5', '"read": {"words": "a", "seconds": 0}', '"read": {"words": 1, "seconds": 1e999}', '"text": 5', '"thought": []', '"call": 5', '"call": {"name": 5}',
                '"written": null', '"written": {"words": -1, "seconds": 0, "why": "end"}', '"written": {"words": 1, "seconds": 0, "why": []}'):
        with pytest.raises(RuntimeError, match="means nothing"):
            _heard(held, "a.gguf", 'odd{"id": ME, %s}' % odd)
    for odd in ("[1]", "{", "[" * 50000):
        with pytest.raises(RuntimeError, match="the engine ended"):
            _heard(held, "a.gguf", "odd" + odd)
    # Half a letter is no letter: it would not go out in any answer.
    said = _heard(held, "a.gguf", 'odd{"id": ME, "text": "a\\ud800b"}')[0]
    assert said.encode("utf-8") == b"a?b"
    assert held.embed_many("embed.gguf", ["ab"] * 70) == [[2, 1.0]] * 70


def test_oe16_its_folder_is_bounded_whatever_it_does(world, tmp_path, monkeypatch):
    module, one = world.module, world.folder / "a.gguf"
    place = module.built_for([one], world.libraries)
    # A folder shut behind it hides nothing, and goes with the rest.
    hidden = place / "own" / "x" / "y"
    hidden.mkdir(parents=True)
    (hidden / "big").write_bytes(b"0" * 50000)
    (place / "own" / "out").symlink_to(tmp_path)
    was = tmp_path.stat().st_mode
    for folder in (hidden, hidden.parent):
        folder.chmod(0)
    assert 50000 < module._grown(place) < 200000 and tmp_path.stat().st_mode == was
    hidden.parent.chmod(0)
    monkeypatch.setattr(module, "BUILT_BYTES", 40000)
    assert module.built_for([one], world.libraries) == place and not list((place / "own").iterdir())
    # Folders in folders without an end are not followed to theirs.
    deep = place / "own"
    for _ in range(200):
        deep = deep / "d"
    deep.mkdir(parents=True)
    assert module._grown(place) > module.BUILT_BYTES
    # While it is used it is nobody's to drop; an engine that fills it is ended.
    monkeypatch.setattr(module, "BUILT_BYTES", 10 ** 6)
    monkeypatch.setattr(module, "_LOOKED_AT_S", 0.2)
    monkeypatch.setattr(module, "CARDS", {"cuda_v13": str(tmp_path)})
    monkeypatch.setattr(module, "KEPT_FOR_CARDS", 1)
    monkeypatch.setenv("CUDA_CACHE_PATH", str(tmp_path / "none"))
    (world.libraries / "cuda_v13").mkdir()
    held = world.backend(cards="cuda_v13")
    _heard(held, "a.gguf", "go")
    process = held._process()[0]
    place = module.built_for([one], world.libraries)
    os.utime(place, (1, 1))
    module.built_for([world.folder / "b.gguf"], world.libraries)
    assert (place / "own").is_dir()
    (place / "own" / "much").write_bytes(b"0" * 1100000)
    assert _gone(process.pid)
    with contextlib.suppress(RuntimeError):
        _heard(held, "a.gguf", "go")
    held.unload_all()
    time.sleep(0.1)
    os.utime(place, (1, 1))
    module.built_for([world.folder / "b.gguf"], world.libraries)
    assert not place.exists()


def test_oe17_it_does_not_outlive_the_application(world):
    held = world.backend()
    if world.module.confined(world.program, world.libraries, []) is None:
        pytest.skip("bubblewrap is not installed")
    out, into = os.pipe()
    child = os.fork()
    if child == 0:
        try:
            # Served by a thread that is gone before the application is: the engine stays as long as that one.
            asked = threading.Thread(target=_heard, args=(held, "a.gguf", "numb"))
            asked.start()
            asked.join()
            time.sleep(0.5)
            os.write(into, b"%d %d" % (held._process()[0].pid, held._process()[0].poll() is None))
        finally:
            os.kill(os.getpid(), 9)
    os.close(into)
    os.waitpid(child, 0)
    pid, alive = os.read(out, 100).split()
    os.close(out)
    assert alive == b"1" and _gone(int(pid))


def test_oe18_what_it_took_of_the_card_is_its_own(world, monkeypatch, tmp_path):
    from opti_oignon import gguf_server
    from opti_oignon import resource_governor as rg

    monkeypatch.setattr(world.engine, "_governor_admission", lambda *a, **k: None)
    held = world.backend()
    monkeypatch.setattr(gguf_server, "gguf_backend", lambda: held)
    config = rg.GovernorConfig(total_vram_gb=8.0, safety_margin_gb=1.0, kv_coefficient=0.03, ctx_ladder=[32768, 16384, 8192], ctx_floor={"chat": 2048})
    config.weights_override_models = {"a.gguf": 3.5}
    governor = rg.ResourceGovernor(config_path=str(tmp_path / "none.yaml"), db_path=str(tmp_path / "governor.db"), meminfo_path=str(tmp_path / "none"), vram_probe=None)
    governor._config = config
    monkeypatch.setattr(rg.ResourceGovernor, "_clamp_ctx", lambda self, model, asked: asked)
    _heard(held, "a.gguf", "go", num_ctx=8192)
    for said, counted in ((None, 0), (True, 0), (-5, 0), ("many", 0), (0, 0), (15 * 2 ** 28, 15 * 2 ** 28)):
        held._opened["held"] = said
        [view] = governor._served_file()
        assert view.size_vram_bytes == counted, said
    # The whole card: this file and half a gigabyte of others. The place it holds is its own to use again.
    governor._snapshot = rg.ResourceSnapshot(taken_at=time.monotonic(), ttl_s=9999.0, loaded=[view], capacity_gb=8.0, vram_in_use_gb=view.size_vram_gb, vram_others_gb=0.5, ram_available_mb=64000.0)
    more = governor.admit("a.gguf", requested_ctx=16384, caller="chat")
    assert (more.admitted, more.num_ctx, more.num_gpu) == (True, 16384, None), more
    held.unload_all()
    assert governor._served_file() == []
