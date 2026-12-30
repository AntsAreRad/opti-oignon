"""Contracts of the GGUF files of this machine: each a model like any other, run by a llama-server the app starts.

  * GG1 -- the files of the model directories are the models, by name: not the later parts of one, a projector, nor a
    link out of the directory; what a file does is read from the file;
  * GG2 -- the first request starts the server on the file, the next ones use it, another file or a longer context
    starts it again; its address answers this app alone; nothing is left of it once stopped;
  * GG3 -- the server ends with the process that started it, killed or not, and leaves the memory when idle;
  * GG4 -- a file that cannot be loaded says why, and a stop ends a load;
  * GG5 -- an answer is read as it is written: its calls whole, its thinking apart, the turn's choice of thinking and
    its stop heard; the messages have the shape and the order the server takes; a model told how hard to think thinks
    the least it can where it is asked not to;
  * GG6 -- a server someone else started is used as it is, never stopped nor replaced;
  * GG7 -- a link to a file is downloaded with its progress, refused without room, cancelled whole; a file is deleted
    out of memory first;
  * GG8 -- a file is listed beside the engine's models, may be chosen, and runs in the server rather than in process;
  * GG11 -- a file is served with words written ahead, by its own head when it has one; where the server ends for
    want of it, without, once, and a server that knows none of it is not asked again.
  * GG12 -- a model of Ollama's given to this engine runs from Ollama's own file, with its settings and its system
    words, once Ollama has let go of it, and is never deleted from here; GG12b -- ``per_model_overrides`` chooses the
    engine, a name with no tag being ``:latest``, and an eviction goes to that engine; GG12c -- two names of one file
    keep their own context, and take each other's place; GG12d -- an Ollama that is silent holds up no file of the
    person's; GG12e -- nor does one that is slow, and a model let go of stops no request but its own; GG12f -- where
    only pinned files run, Ollama's models stay with it.
  * GG10 -- in Bulbe an address off this machine is asked nothing, and in any mode no server is started for one;
  * GG13 -- a file says how much it can read: the agent's window, the governor's bound and the limits the chat keeps to
    are the file's own, not those of a model nobody knows;
  * GG9 -- the page takes a link, calls a file by its name, and offers no update of it.

The server is a stand-in program, on a free port of this machine; no model and no engine is reached.
"""
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _frontend import run_ts  # noqa: E402

BUDGET_S = {
    "test_gg1_the_files_are_the_models": 2.0,
    "test_gg2_one_server_one_file_at_a_time": 2.0,
    "test_gg2b_a_change_of_file_waits_for_the_answers_under_way": 2.0,
    "test_gg3_nothing_outlives_its_use": 10.0,
    "test_gg4_a_load_that_fails_says_why": 2.0,
    "test_gg4b_a_stop_is_heard_wherever_the_request_waits": 5.0,
    "test_gg4c_two_processes_of_the_app_do_not_meet": 2.0,
    "test_gg4d_the_executor_lets_the_engine_hear_the_stop": 2.0,
    "test_gg2c_the_governor_reads_the_file_served": 2.0,
    "test_gg1b_a_model_in_several_files_is_one": 2.0,
    "test_gg13_a_file_says_how_much_it_can_read": 2.0,
    "test_gg16_the_applications_own_engine_is_the_one_shipped": 2.0,
    "test_gg15_the_card_is_found_beside_the_server": 4.0,
    "test_gg14_a_chat_that_grows_keeps_its_context": 2.0,
    "test_gg7d_a_download_cut_short_is_no_file": 2.0,
    "test_gg5_an_answer_read_as_it_is_written": 2.0,
    "test_gg5b_the_messages_the_server_takes": 2.0,
    "test_gg5c_a_model_that_thinks_by_effort": 2.0,
    "test_gg6_someone_elses_server_is_left_alone": 2.0,
    "test_gg7_a_link_is_downloaded": 2.0,
    "test_gg7b_a_download_is_cancelled_whole": 2.0,
    "test_gg7c_a_file_is_deleted_out_of_memory_first": 2.0,
    "test_gg8_a_file_is_a_model_like_any_other": 2.0,
    "test_gg8b_the_configuration_starts_it": 2.0,
    "test_gg10_nothing_leaves_the_machine": 2.0,
    "test_gg11_words_are_written_ahead_where_they_can_be": 4.0,
    "test_gg12_a_model_of_ollamas_runs_here_when_it_is_given": 4.0,
    "test_gg12c_two_names_of_one_file": 5.0,
    "test_gg12d_ollama_away_or_silent_holds_nothing_up": 12.0,
    "test_gg12e_a_model_let_go_of_stops_no_other": 6.0,
    "test_gg12f_where_only_pinned_files_run_ollamas_models_stay_there": 3.0,
    "test_gg12b_the_settings_choose_the_engine": 2.0,
    "test_gg9_the_page_takes_a_link": 2.0,
    "test_gg9b_a_file_has_no_update": 2.0,
}

_STAND_IN = r'''#!%s
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
given = sys.argv
at = lambda flag: given[given.index(flag) + 1]
model = at("-m")
size = os.path.getsize(model)
if "broken" in model:
    print("load_model: failed to read the tensors of", os.path.basename(model), "in", model, file=sys.stderr); sys.exit(1)
if "old" in model and "--spec-type" in given:
    print("error: invalid argument: --spec-type", file=sys.stderr); sys.exit(1)
if "headless-server" in model and "draft-mtp" in " ".join(given):
    print("error: unknown speculative type: draft-mtp", file=sys.stderr); sys.exit(1)
if "full" in model and "--spec-type" in given:
    print("ggml: failed to allocate CUDA0 buffer", file=sys.stderr); sys.exit(1)
if "headstrong" in model and "--spec-type" in given:
    print("srv load_model: error, no context for the MTP head", file=sys.stderr); sys.exit(1)
if "slow" in model:
    print("srv load_model: failed to load the draft model", file=sys.stderr, flush=True); time.sleep(30)
key = os.environ.get("LLAMA_API_KEY")
log = open(os.path.join(os.path.dirname(model), "asked.jsonl"), "a", buffering=1)
log.write(json.dumps({"argv": given[1:], "pid": os.getpid(), "card": os.environ.get("GGML_BACKEND_PATH")}) + "\n")
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def say(self, code, body):
        body = json.dumps(body).encode(); self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def let(self):
        if key and self.headers.get("Authorization") != "Bearer " + key:
            self.say(401, {"error": {"message": "Invalid API Key"}}); return False
        return True
    def do_GET(self):
        if self.path == "/health": return self.say(200, {"status": "ok"})
        if not self.let(): return
        self.say(200, {"/props": {"model_path": model}, "/v1/models": {"data": [{"id": at("--alias")}]}, "/slots": [{"id": 0, "n_ctx": int(at("-c"))}]}.get(self.path, []))
    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.let(): return
        log.write(json.dumps({"asked": asked}) + "\n")
        words = asked["messages"][-1]["content"]
        if words == "refuse": return self.say(500, {"error": {"message": "System message must be at the beginning."}})
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        def piece(delta, **more):
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": delta, **more}]}).encode() + b"\n\n"); self.wfile.flush()
        piece({"reasoning_content": "hm"})
        if words == "call":
            piece({"tool_calls": [{"index": 0, "function": {"name": "clock", "arguments": "{\"zone\""}}]})
            piece({"tool_calls": [{"index": 0, "function": {"arguments": ": \"UTC\"}"}}]})
        for n in range(400 if words == "long" else 2):
            piece({"content": f"w{n} "}); time.sleep(0.02 if words == "long" else 0)
        piece({}, finish_reason="stop")
        self.wfile.write(b"data: [DONE]\n\n")
ThreadingHTTPServer((at("--host"), int(at("--port"))), H).serve_forever()
'''


def _gguf(path, arch="qwen3", template="{{ tools }} enable_thinking raise_exception", context=4096, **more):
    """A file with a header and no tensor."""
    def text(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw
    held = {"general.architecture": arch, "general.file_type": 7, f"{arch}.context_length": context, "tokenizer.chat_template": template, **more}
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(held))
    for key, value in held.items():
        out += text(key) + (struct.pack("<I", 8) + text(value) if isinstance(value, str) else struct.pack("<II", 4, value))
    path.write_bytes(out)
    return path


def _port():
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        return held.getsockname()[1]


@pytest.fixture
def world(tmp_path, monkeypatch):
    import opti_oignon.gguf_server as gguf_server
    from opti_oignon import inference_backend

    monkeypatch.setattr(inference_backend, "_governor_admission", lambda *a, **k: None)
    program = tmp_path / "llama-server"
    program.write_text(_STAND_IN % sys.executable)
    program.chmod(0o755)
    folder = tmp_path / "models"
    folder.mkdir()
    _gguf(folder / "a.gguf")
    _gguf(folder / "b.gguf", template="plain")
    made = []

    def backend(**more):
        one = gguf_server.GgufServerBackend(**{"host": f"http://127.0.0.1:{_port()}", "model_dirs": [str(folder)], "binary": str(program), **more})
        made.append(one)
        return one

    def asked():
        lines = [json.loads(line) for line in (folder / "asked.jsonl").read_text().splitlines()] if (folder / "asked.jsonl").exists() else []
        return [x["argv"] for x in lines if "argv" in x], [x["asked"] for x in lines if "asked" in x]

    yield SimpleNamespace(backend=backend, folder=folder, asked=asked, module=gguf_server, engine=inference_backend, program=program)
    for one in made:
        one.unload_all()


def _say(words):
    return [{"role": "user", "content": words}]


def _until(seen):
    until = time.monotonic() + 10
    while not seen() and time.monotonic() < until:
        time.sleep(0.02)
    assert seen()


def _gone(pid):
    """Whether no process of the group is left."""
    until = time.monotonic() + 8
    while time.monotonic() < until:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_gg1_the_files_are_the_models(world, tmp_path):
    outside = _gguf(tmp_path / "outside.gguf")
    (world.folder / "link.gguf").symlink_to(outside)
    for name in ("c-00001-of-00002.gguf", "c-00002-of-00002.gguf", "mmproj-c.gguf", "c-mmproj-f16.gguf"):
        _gguf(world.folder / name)
    _gguf(world.folder / "embed.gguf", arch="nomic-bert")
    (world.folder / "not.gguf").write_bytes(b"nothing")
    held = world.backend()
    assert [m.name for m in held.list_models()] == ["a.gguf", "b.gguf", "c-00001-of-00002.gguf", "embed.gguf", "not.gguf"]
    assert held.model_info("a.gguf").quantization_level == "Q8_0" and held.model_info("a.gguf").family == "qwen3"
    assert held.model_info("../outside.gguf") is None and held.model_info("link.gguf") is None
    assert held.capabilities("a.gguf") == ("completion", "tools", "thinking") and held.capabilities("b.gguf") == ("completion",)
    assert held.capabilities("embed.gguf") == ("embedding",) and held.capabilities("not.gguf") is None
    assert held.health_check() and not world.backend(model_dirs=[]).health_check()
    assert not world.backend(binary=str(tmp_path / "none")).health_check()


def test_gg2_one_server_one_file_at_a_time(world):
    held = world.backend(n_ctx=2048)
    assert held.loaded_models() == [] and held.context_for("a.gguf") == 2048 and held.context_for("x") is None
    assert held.generate("a.gguf", _say("hi")).content == "w0 w1 "
    first = held._up[0]
    assert held.generate("a.gguf", _say("hi")).content and held._up[0] is first, "the second request starts nothing"
    argv = world.asked()[0][0]
    assert [argv[argv.index(f) + 1] for f in ("-c", "--parallel", "--alias", "--host")] == ["2048", "1", "a.gguf", "127.0.0.1"]
    assert [(m.name, m.context_length) for m in held.loaded_models()] == [("a.gguf", 2048)] and held.slots()[0]["n_ctx"] == 2048
    assert held.cost_model("a.gguf") is None and held.cost_model("b.gguf")["weights_gb"] == 0.0, "it takes the served one's place"
    assert held.context_for("a.gguf") == 2048
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(held.endpoint() + "/v1/models", timeout=5)
    # A longer context starts it again, never past what the file was made for; a shorter one does not.
    held.generate("a.gguf", _say("hi"), {"num_ctx": 9000})
    assert held._up[2] == 4096 and _gone(first.pid)
    second = held._up[0]
    held.generate("a.gguf", _say("hi"), {"num_ctx": 1024})
    assert held._up[0] is second
    held.generate("b.gguf", _say("hi"))
    assert _gone(second.pid) and [m.name for m in held.loaded_models()] == ["b.gguf"]
    third = held._up[0]
    assert held.unload_all() == 1 and _gone(third.pid) and held.unload_all() == 0
    with pytest.raises(RuntimeError, match="no model directory"):
        held.generate("absent.gguf", _say("hi"))


def test_gg2b_a_change_of_file_waits_for_the_answers_under_way(world):
    held = world.backend()
    pieces = held.stream("a.gguf", _say("hi"))
    next(pieces)
    other = []
    thread = threading.Thread(target=lambda: other.append(held.generate("b.gguf", _say("hi")).content))
    thread.start()
    time.sleep(0.7)
    assert not other and held._up[1].name == "a.gguf"
    assert "".join(p.content for p in pieces) == "w0 w1 "
    thread.join(20)
    assert other == ["w0 w1 "] and held._up[1].name == "b.gguf"


def test_gg3_nothing_outlives_its_use(world, monkeypatch):
    held = world.backend(idle_minutes=0.005)
    held.generate("a.gguf", _say("hi"))
    idle = held._up[0].pid
    assert _gone(idle) and held.loaded_models() == [], "idle, it leaves the memory"
    # An app killed on the spot runs nothing of its own: its end closes the pipe, and the server goes.
    code = ("import os, signal, subprocess, sys; sys.path.insert(0, sys.argv[1]); from opti_oignon import gguf_server as g\n"
            "p = subprocess.Popen(['/bin/sh', '-c', g._TIED, 'x', 'sleep', '60'], stdin=subprocess.PIPE, start_new_session=True)\n"
            "print(p.pid, flush=True); os.kill(os.getpid(), signal.SIGKILL)")
    root = str(Path(world.module.__file__).resolve().parents[1])
    ended = subprocess.run([sys.executable, "-c", code, root], capture_output=True, text=True, timeout=60)
    assert ended.returncode == -signal.SIGKILL, ended.stderr[-500:]
    assert _gone(int(ended.stdout))


def test_gg4_a_load_that_fails_says_why(world):
    _gguf(world.folder / "broken.gguf")
    _gguf(world.folder / "slow.gguf")
    held = world.backend()
    with pytest.raises(RuntimeError, match="broken.gguf could not be loaded: load_model: failed to read the tensors"):
        held.generate("broken.gguf", _say("hi"))
    assert held.loaded_models() == []
    threading.Timer(0.6, held.unload_all).start()
    began = time.monotonic()
    with pytest.raises(world.engine.CallStoppedError):
        held.generate("slow.gguf", _say("hi"))
    asks = iter([False, False])
    with pytest.raises(world.engine.CallStoppedError), world.engine.turn_call(stopped=lambda: next(asks, True)):
        held.generate("slow.gguf", _say("hi"))
    assert time.monotonic() - began < 15 and held.loaded_models() == []
    with pytest.raises(RuntimeError, match="is not a program"):
        world.backend(binary="/nowhere/llama-server").generate("a.gguf", _say("hi"))


def test_gg4b_a_stop_is_heard_wherever_the_request_waits(world, monkeypatch):
    """While the file is checked, while another one answers, and while another one loads."""
    held = world.backend()
    guard = world.engine._provenance_guard
    checking = threading.Event()
    monkeypatch.setattr(world.engine, "_provenance_guard", lambda path: (checking.set(), time.sleep(0.6)))
    said = []

    def ask(name, stopped=None):
        def run():
            try:
                with world.engine.turn_call(stopped=stopped) if stopped else world.engine.no_turn_call():
                    said.append((name, held.generate(name, _say("hi")).content))
            except world.engine.CallStoppedError:
                said.append((name, "stopped"))
        thread = threading.Thread(target=run)
        thread.start()
        return thread

    first = ask("a.gguf")
    assert checking.wait(5)
    held.unload_all()
    first.join(10)
    assert said == [("a.gguf", "stopped")] and held._up is None
    monkeypatch.setattr(world.engine, "_provenance_guard", guard)
    pieces = held.stream("a.gguf", _say("long"))
    next(pieces)
    queued = ask("b.gguf")
    time.sleep(0.5)
    held.unload_all()
    with pytest.raises(Exception):  # noqa: B017 - the answer is cut, by whichever word the transport has
        list(pieces)
    queued.join(10)
    assert said[1:] == [("b.gguf", "stopped")] and held._up is None, "nothing starts after everything was stopped"
    _gguf(world.folder / "slow.gguf")
    loading = ask("slow.gguf")
    until = time.monotonic() + 5
    while held._up is None and time.monotonic() < until:
        time.sleep(0.02)
    began = time.monotonic()
    ask("b.gguf", stopped=lambda: time.monotonic() > began + 0.5).join(3)
    assert said[2:] == [("b.gguf", "stopped")], "it hears its own stop while it waits for its turn"
    assert held.delete("b.gguf")["success"] and "loading" in held.delete("slow.gguf")["error"] and time.monotonic() - began < 4
    held.unload_all()
    loading.join(10)
    assert said[2:] == [("b.gguf", "stopped"), ("slow.gguf", "stopped")]


def test_gg4c_two_processes_of_the_app_do_not_meet(world):
    port = _port()
    one, two = (world.backend(host=f"http://127.0.0.1:{port}") for _ in range(2))
    assert one.generate("a.gguf", _say("hi")).content == two.generate("a.gguf", _say("hi")).content == "w0 w1 "
    assert one.endpoint() != two.endpoint() and one.unload_all() == two.unload_all() == 1
    assert one.endpoint() == f"http://127.0.0.1:{port}"


def test_gg5c_a_model_that_thinks_by_effort(world):
    held = world.backend()
    ways = {"map": ("{% set effort = {'low': 8, 'high': 256}[reasoning_effort | default('high')] %}", "low"),
            "none": ("{% if reasoning_effort not in ['none', 'high'] %}{{ raise_exception('no') }}{% endif %}", "none"),
            "quiet": ("{% if reasoning_effort in ['low', 'high', 'no_think'] %}{% endif %}", "no_think"),
            "usual": ('{% set reasoning_effort = "medium" %}', "low"),
            "tools": ("{% if tool_choice == 'none' %}{% endif %}\n{% if reasoning_effort == 'low' %}{% endif %}", "low"),
            "unsaid": ("{{ reasoning_effort }}", None)}
    for name, (template, least) in ways.items():
        _gguf(world.folder / f"{name}.gguf", template=template)
        assert "thinking" in held.capabilities(f"{name}.gguf"), name
        for think, due in [(False, least and {"reasoning_effort": least}), (True, None), (None, None)]:
            held.generate(f"{name}.gguf", _say("hi"), think=think)
            assert world.asked()[1][-1].get("chat_template_kwargs") == due, (name, think)
    held.generate("a.gguf", _say("hi"), think=False)
    assert world.asked()[1][-1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_gg4d_the_executor_lets_the_engine_hear_the_stop():
    source = (Path(__file__).resolve().parents[1] / "opti_oignon/executor.py").read_text()
    before = source[:source.index("stream_iter = backend.stream(")]
    assert before.rstrip().endswith("with _turn_call(think=bool(think), stopped=stop.is_set) if _turn_call is not None else nullcontext():")


def test_gg2c_the_governor_reads_the_file_served(world, monkeypatch):
    from opti_oignon import resource_governor as rg

    held = world.backend(n_ctx=2048)
    monkeypatch.setattr(world.module, "gguf_backend", lambda: held)
    governor = rg.ResourceGovernor.__new__(rg.ResourceGovernor)
    governor.estimate_kv_cache_gb = lambda ctx, model: 1.0
    assert governor._served_file() == []
    held.generate("a.gguf", _say("hi"))
    [view] = governor._served_file()
    assert (view.name, view.context_length, view.resident) == ("a.gguf", 2048, True)
    assert view.size_bytes == (world.folder / "a.gguf").stat().st_size + 1024 ** 3


def test_gg1b_a_model_in_several_files_is_one(world, monkeypatch):
    for n in (1, 2, 3):
        _gguf(world.folder / f"c-0000{n}-of-00003.gguf")
    held = world.backend()
    whole = sum(p.stat().st_size for p in world.folder.glob("c-*"))
    name = "c-00001-of-00003.gguf"
    assert held.model_info(name).extra["size_bytes"] == whole and held.cost_model(name)["weights_gb"] == whole / 1024 ** 3
    checked = []
    monkeypatch.setattr(world.engine, "_provenance_guard", lambda path: checked.append(path.name))
    held.generate(name, _say("hi"))
    assert checked == [f"c-0000{n}-of-00003.gguf" for n in (1, 2, 3)]


def test_gg7d_a_download_cut_short_is_no_file(monkeypatch, tmp_path):
    from opti_oignon import egress, model_manager

    monkeypatch.setattr(egress, "require_web", lambda *a, **k: None)
    monkeypatch.setattr(model_manager.ModelManager, "_validate_download_url", staticmethod(lambda url: None))

    class Cut:
        headers = {"Content-Length": "10"}
        left = [b"GGUF"]
        __enter__ = lambda self: self  # noqa: E731
        __exit__ = lambda self, *a: None  # noqa: E731
        read = lambda self, n: self.left.pop() if self.left else b""  # noqa: E731

    monkeypatch.setattr(model_manager, "urlopen_ssrf_safe", lambda *a, **k: Cut())
    said = model_manager.ModelManager([str(tmp_path)], str(tmp_path)).download_model("https://h/x.gguf")
    assert said["status"] == "error" and "stopped at" in said["message"] and list(tmp_path.iterdir()) == []


def test_gg5_an_answer_read_as_it_is_written(world):
    held = world.backend()
    answer = held.generate("a.gguf", _say("call"), {"tools": [], "num_predict": 50, "top_k": 5}, think=True)
    assert answer.tool_calls == [{"name": "clock", "arguments": {"zone": "UTC"}}] and answer.thinking == "hm"
    assert answer.extra["done_reason"] == "stop" and answer.extra["tool_calls"] == 1
    sent = world.asked()[1][-1]
    assert (sent["max_tokens"], sent["top_k"], sent["chat_template_kwargs"], sent["stream"]) == (50, 5, {"enable_thinking": True}, True)
    streamed = list(held.stream("a.gguf", _say("hi")))
    assert [p.thinking for p in streamed if p.thinking] == ["hm"] and "chat_template_kwargs" not in world.asked()[1][-1]
    drafts = []
    with world.engine.turn_call(think=False, stopped=lambda: False, draft=lambda text, first: drafts.append((text, first))):
        held.generate("a.gguf", _say("hi"))
        assert world.asked()[1][-1]["chat_template_kwargs"] == {"enable_thinking": False}
        list(held.stream("a.gguf", _say("hi")))
        assert world.asked()[1][-1]["chat_template_kwargs"] == {"enable_thinking": False}, "a stream has the turn's choice too"
    assert drafts == [("w0 ", True), ("w1 ", False)]
    began = time.monotonic()
    with pytest.raises(world.engine.CallStoppedError), world.engine.turn_call(stopped=lambda: time.monotonic() - began > 1):
        held.generate("a.gguf", _say("long"))
    assert time.monotonic() - began < 5
    with pytest.raises(RuntimeError, match="refused the request: System message must be"):
        held.generate("a.gguf", _say("refuse"))


def test_gg5b_the_messages_the_server_takes(world):
    called = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "clock", "arguments": {"zone": "UTC"}}}]}
    result = {"role": "tool", "content": "15:02", "tool_name": "clock"}
    system = lambda words: {"role": "system", "content": words}  # noqa: E731
    talk = [system("one"), *_say("q"), *_say("r"), called, result, system("two")]
    given = json.dumps(talk)
    shaped = world.engine._openai_messages(talk)
    assert shaped[3]["tool_calls"] == [{"id": "call_1", "type": "function", "function": {"name": "clock", "arguments": '{"zone": "UTC"}'}}]
    assert shaped[4]["tool_call_id"] == "call_1" and [shaped[i] for i in (0, 1, 2, 5)] == [talk[i] for i in (0, 1, 2, 5)]
    assert json.dumps(talk) == given, "the caller's messages are left as they are"
    ordered = world.module.in_order(talk)
    assert [(m["role"], m["content"]) for m in ordered] == [("system", "one\n\ntwo"), ("user", "q\n\nr"), ("assistant", ""), ("tool", "15:02")]
    parts = [{"type": "text", "text": "s"}]
    assert world.module.in_order([*_say("q"), {"role": "user", "content": parts}])[0]["content"] == [{"type": "text", "text": "q"}, *parts]
    held = world.backend()
    held.generate("a.gguf", talk)
    assert [m["role"] for m in world.asked()[1][-1]["messages"]] == ["system", "user", "assistant", "tool"], "a strict template"
    held.generate("b.gguf", talk)
    assert len(world.asked()[1][-1]["messages"]) == 6, "a template that refuses nothing gets the order as laid"


def test_gg6_someone_elses_server_is_left_alone(world):
    port = _port()
    theirs = subprocess.Popen([str(world.program), "-m", str(world.folder / "b.gguf"), "--host", "127.0.0.1", "--port", str(port),
                               "-c", "512", "--alias", "theirs"], env={k: v for k, v in os.environ.items() if k != "LLAMA_API_KEY"})
    try:
        held = world.backend(host=f"http://127.0.0.1:{port}")
        until = time.monotonic() + 10
        while not held._someone_elses() and time.monotonic() < until:
            time.sleep(0.05)
        assert [m.name for m in held.list_models()] == ["theirs"] and held.model_info("a.gguf") is None
        assert held.generate("theirs", _say("hi")).content == "w0 w1 " and held.loaded_models() is None
        assert held.unload_all() == 0 and theirs.poll() is None and held._up is None
    finally:
        theirs.kill()
        theirs.wait(5)


def _jobs(monkeypatch, tmp_path, download):
    from opti_oignon import model_lifecycle, model_manager

    manager = SimpleNamespace(default_dir=tmp_path, download_model=download)
    monkeypatch.setattr(model_manager, "get_model_manager", lambda: manager)
    monkeypatch.setattr(model_lifecycle, "_models_changed", lambda: None)
    return model_lifecycle.ModelLifecycleManager(), model_lifecycle


def _ended(held, job):
    until = time.monotonic() + 10
    while job.status not in ("complete", "failed", "cancelled") and time.monotonic() < until:
        time.sleep(0.01)
    return job.status


_LINK = "https://huggingface.co/o/r/blob/main/x.gguf"


def test_gg7_a_link_is_downloaded(monkeypatch, tmp_path):
    asked = []

    def download(url, progress_callback=None):
        asked.append(url)
        for done in (0, 40, 100):
            progress_callback({"status": "downloading", "downloaded": done, "total": 100})
        return {"status": "completed"}

    held, module = _jobs(monkeypatch, tmp_path, download)
    job = held.start_pull(_LINK)
    assert _ended(held, job) == "complete" and (job.progress.completed_bytes, job.progress.total_bytes) == (100, 100)
    assert asked == ["https://huggingface.co/o/r/resolve/main/x.gguf"]
    page = held.start_pull("https://huggingface.co/o/r")
    assert _ended(held, page) == "failed" and ".gguf" in page.error and len(asked) == 1
    monkeypatch.setattr(module.shutil, "disk_usage", lambda path: SimpleNamespace(free=module._ROOM_KEPT + 50))

    def refuses(url, progress_callback=None):
        try:
            download(url, progress_callback)
        except Exception as exc:  # noqa: BLE001 - as the manager reports it
            return {"status": "error", "message": f"Unexpected error: {exc}"}
    held, module = _jobs(monkeypatch, tmp_path, refuses)
    full = held.start_pull(_LINK)
    assert _ended(held, full) == "failed" and full.error == "It takes 100 B and the disk has 1.1 GB left.", full.error
    held, _ = _jobs(monkeypatch, tmp_path, lambda url, progress_callback=None: {"status": "exists"})
    again = held.start_pull(_LINK)
    assert _ended(held, again) == "failed" and "already here" in again.error


def test_gg7b_a_download_is_cancelled_whole(monkeypatch, tmp_path):
    def endless(url, progress_callback=None):
        try:
            for done in range(100_000):
                progress_callback({"status": "downloading", "downloaded": done, "total": 0})
                time.sleep(0.005)
        except Exception as exc:  # noqa: BLE001 - as the manager reports it
            return {"status": "error", "message": str(exc)}

    held, _ = _jobs(monkeypatch, tmp_path, endless)
    job = held.start_pull(_LINK)
    time.sleep(0.05)
    assert held.start_pull(_LINK.replace("/blob/", "/resolve/")) is job, "one address, one download"
    other = held.start_pull(_LINK.replace("/o/", "/p/"))
    assert other.status == "failed" and "Another x.gguf" in other.error
    assert held.cancel_pull(job.job_id) and _ended(held, job) == "cancelled" and not job.error


def test_gg7c_a_file_is_deleted_out_of_memory_first(world, monkeypatch, tmp_path):
    held = world.backend()
    monkeypatch.setattr(world.module, "gguf_backend", lambda: held)
    lifecycle, _ = _jobs(monkeypatch, tmp_path, None)
    pieces = held.stream("a.gguf", _say("hi"))
    next(pieces)
    refused = lifecycle.delete_model("a.gguf")
    assert not refused["success"] and "answering" in refused["error"] and (world.folder / "a.gguf").exists()
    list(pieces)
    served = held._up[0].pid
    assert lifecycle.delete_model("a.gguf")["success"] and _gone(served) and not (world.folder / "a.gguf").exists()
    for name in ("c-00001-of-00002.gguf", "c-00002-of-00002.gguf", "cc-00002-of-00002.gguf"):
        _gguf(world.folder / name)
    assert lifecycle.delete_model("c-00001-of-00002.gguf")["success"]
    assert sorted(p.name for p in world.folder.glob("*.gguf")) == ["b.gguf", "cc-00002-of-00002.gguf"]


def test_gg8_a_file_is_a_model_like_any_other(world, monkeypatch, tmp_path):
    from opti_oignon.api import routes_models
    from opti_oignon.router import ModelRouter

    held = world.backend()
    record = world.engine.BackendModelInfo(name="m:1", backend="ollama")
    engine = SimpleNamespace(name="ollama", display_name="Ollama", health_check=lambda: True, model_info=lambda name: None, list_models=lambda: [record],
                             capabilities=lambda name: ("completion",))
    monkeypatch.setattr(routes_models, "get_ollama_models", lambda: [record])
    monkeypatch.setattr(routes_models, "backend_for", lambda: engine)
    monkeypatch.setattr(routes_models, "gguf_backend", lambda: held)
    assert [(m["name"], m["engine"], m["writes_text"]) for m in routes_models.list_models()["models"]] == [
        ("m:1", "ollama", True), ("a.gguf", "llama_server", True), ("b.gguf", "llama_server", True)]
    router = ModelRouter.__new__(ModelRouter)
    router.get_available_models = lambda *a: ["m:1"]
    monkeypatch.setattr(world.module, "gguf_backend", lambda: held)
    assert router.is_model_available("a.gguf") and router.is_model_available("m:1") and not router.is_model_available("c.gguf")
    registry = world.engine.BackendRegistry()
    registry.register(engine)
    registry.register(world.engine.LlamaCppBackend(model_dirs=[str(world.folder)]))
    monkeypatch.setattr(world.engine, "LLAMA_CPP_AVAILABLE", True)
    registry.register(held)
    registry.activate("ollama")
    assert registry.resolve_backend("a.gguf") is held and registry.resolve_backend("m:1") is engine


def test_gg13_a_file_says_how_much_it_can_read(world, monkeypatch):
    from opti_oignon import context_manager, resource_governor
    from opti_oignon.api import routes_agent

    _gguf(world.folder / "far.gguf", context=262144)
    _gguf(world.folder / "near.gguf", context=16384)
    (world.folder / "not.gguf").write_bytes(b"nothing")
    registry = world.engine.BackendRegistry()
    registry.register(world.backend())
    monkeypatch.setattr(world.engine, "_registry_instance", registry)
    limits = context_manager.ContextManager()
    monkeypatch.setattr(limits, "_fetch_ollama_info", lambda _model: None)
    monkeypatch.setattr(context_manager, "_context_manager", limits)
    asked = []

    def admit(model, wanted, **_more):
        asked.append((model, wanted))
        return SimpleNamespace(admitted=True, num_ctx=min(wanted, limits.get_model_limits(model).context_window))

    monkeypatch.setattr(resource_governor, "get_resource_governor", lambda: SimpleNamespace(admit=admit))
    assert routes_agent._granted_window("far.gguf") == routes_agent._AGENT_WINDOW
    assert routes_agent._granted_window("near.gguf") == 16384 and asked[-1] == ("near.gguf", 16384)
    far = limits.get_model_limits("far.gguf")
    assert (far.context_window, far.max_output, far.source) == (262144, 32768, "file")
    near = limits.get_model_limits("near.gguf")
    assert (near.context_window, near.max_output, near.recommended_input) == (16384, 4096, 16384 - 4096 - 1000)
    # What a file does not say is not made up.
    assert limits.get_model_limits("not.gguf").source == "default" and routes_agent._granted_window("not.gguf") is None


def test_gg15_the_card_is_found_beside_the_server(world, monkeypatch, tmp_path):
    from opti_oignon import own_engine

    def told(binary):
        backend = world.backend(binary=str(binary))
        list(backend.stream("a.gguf", _say("hi")))
        return json.loads([line for line in (world.folder / "asked.jsonl").read_text().splitlines() if '"argv"' in line][-1])["card"]

    shown = tmp_path / "nvidiactl"
    monkeypatch.setattr(own_engine, "CARDS", {"cuda_v13": str(shown), "cuda_v12": str(shown)})
    # Ollama lays the card's library in a folder its server does not look in: untold, it reads on the processor alone.
    shipped = world.program.parent / "cuda_v12"
    shipped.mkdir()
    (shipped / "libggml-cuda.so").write_bytes(b"")
    assert told(world.program) is None, "a card this machine does not have"
    shown.touch()
    assert told(world.program) == str(shipped / "libggml-cuda.so")
    link = tmp_path / "bin"
    link.mkdir()
    (link / "llama-server").symlink_to(world.program)
    assert told(link / "llama-server") == str(shipped / "libggml-cuda.so")
    # A folder without it, or none: a server of the user's own finds its card itself.
    (shipped / "libggml-cuda.so").unlink()
    assert told(world.program) is None


def test_gg14_a_chat_that_grows_keeps_its_context():
    from opti_oignon.context_manager import ContextManager
    from opti_oignon.executor import _turn_context

    ladder = [32768, 16384, 8192, 4096]
    far, near = (ContextManager._limits_of("x.gguf", window, "file") for window in (262144, 16384))
    # Each longer context loads the file again: twelve turns ask for one, and an hour of talk for few.
    assert {_turn_context(600 * turn, far, ladder) for turn in range(1, 13)} == {32768}
    assert sorted({_turn_context(held, far, ladder) for held in range(100, 80000, 700)}) == [32768, 65536, 98304]
    assert _turn_context(300, near, ladder) == 8192 and _turn_context(16000, near, ladder) == 16384
    for held in (100, 5000, 40000):
        assert _turn_context(held, far, ladder) >= held + 16384, "no room left for the answer"
    assert _turn_context(500, far, []) == 500 + 16384
    # What Ollama serves is asked for as it was.
    other = ContextManager._limits_of("a:1b", 262144, "ollama")
    assert _turn_context(600, other, ladder) == 600 + 32768


def test_gg8b_the_configuration_starts_it(world, monkeypatch, tmp_path):
    import yaml

    shipped = yaml.safe_load((Path(world.engine.__file__).parent / "config" / "backends.yaml").read_text())
    assert shipped["llama_server"]["start"] is True
    for start, kind in ((True, world.module.GgufServerBackend), (False, world.engine.LlamaServerBackend)):
        monkeypatch.setattr(world.engine, "_registry_instance", world.engine.BackendRegistry())
        path = tmp_path / "backends.yaml"
        path.write_text(yaml.safe_dump({"llama_cpp": {"model_dirs": [str(world.folder)]}, "llama_server": {"start": start, "n_ctx": 1024}}))
        held = world.engine.init_backends_from_config(str(path)).get("llama_server")
        assert type(held) is kind
        if start:
            assert set(held.files()) == {"a.gguf", "b.gguf"} and held._n_ctx == 1024


def test_gg16_the_applications_own_engine_is_the_one_shipped(world, monkeypatch, tmp_path, caplog):
    import yaml

    from opti_oignon import own_engine

    shipped = yaml.safe_load((Path(world.engine.__file__).parent / "config" / "backends.yaml").read_text())["llama_server"]
    assert shipped["engine"] == "oo"
    path = tmp_path / "backends.yaml"
    path.write_text(yaml.safe_dump({"llama_cpp": {"model_dirs": [str(world.folder)]}, "llama_server": shipped}))
    # Not built yet, or without its libraries, it leaves the files to llama-server, and says what to do.
    for program, libraries, kind in ((tmp_path / "oo-engine", tmp_path, own_engine.OwnEngineBackend), (None, tmp_path, world.module.GgufServerBackend),
                                     (tmp_path / "oo-engine", None, world.module.GgufServerBackend)):
        monkeypatch.setattr(world.engine, "_registry_instance", world.engine.BackendRegistry())
        monkeypatch.setattr(own_engine, "own_program", lambda program=program: program)
        monkeypatch.setattr(own_engine, "own_libraries", lambda _asked=None, libraries=libraries: libraries)
        caplog.clear()
        assert type(world.engine.init_backends_from_config(str(path)).get("llama_server")) is kind
        assert ("build_oo_engine.sh" in caplog.text) is (kind is world.module.GgufServerBackend), caplog.text


def test_gg10_nothing_leaves_the_machine(world, monkeypatch):
    reached = []
    monkeypatch.setattr(world.module.urllib.request, "urlopen", lambda *a, **k: reached.append(a) or (_ for _ in ()).throw(OSError("no")))
    monkeypatch.setattr(world.module.subprocess, "Popen", lambda *a, **k: reached.append(a))
    away = world.backend(host="http://192.0.2.1:8080")
    assert not away.health_check()
    with pytest.raises(RuntimeError, match="not on this machine"):
        away.generate("a.gguf", _say("hi"))
    reached.clear()
    monkeypatch.setattr(world.engine, "_live_mode", lambda: "bulbe")
    for ask in (lambda: away.generate("a.gguf", _say("hi")), lambda: list(away.stream("a.gguf", _say("hi"))),
                lambda: away._start(world.folder / "a.gguf", 512, None, 0, None), lambda: list(away._pieces({}, 1, {}))):
        with pytest.raises(RuntimeError, match="(?i)bulbe"):
            ask()
    assert not away.health_check() and reached == []
    every = world.backend(host="http://0.0.0.0:8080").command(world.folder / "a.gguf", 512, 1)
    assert every[every.index("--host") + 1] == "127.0.0.1", "never listened for from another machine"


_DRIVER = r"""
const W = await import(process.env.OO_WORDS);
const link = 'https://huggingface.co/o/r/resolve/main/x-Q4.gguf';
console.log('RESULT ' + JSON.stringify([
  W.wantedName(` ${link}?download=true `), W.nameProblem(link), W.nameProblem('https://huggingface.co/o/r'), W.nameProblem('http://a/x.gguf'),
  W.calledName(link), W.calledName('qwen3:4b'),
  W.aboutModel({ size: '1GB', engine: 'llama_server' }), W.aboutJob({ status: 'cancelled', model_name: link }),
]));
console.log('PASS files');
"""


def test_gg9_the_page_takes_a_link():
    lib = "frontend/src/lib"
    out = run_ts({"OO_WORDS": f"{lib}/models/words.ts"}, _DRIVER, "files")
    said = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    wrong = "A link starts with https:// and ends with .gguf."
    link = "https://huggingface.co/o/r/resolve/main/x-Q4.gguf"
    assert said == [link, None, wrong, wrong, "x-Q4.gguf", "qwen3:4b", "1GB, GGUF file", "Stopped"]


def test_gg9b_a_file_has_no_update():
    import test_installed_models_contracts as page

    html = page._drawn("files", [{"name": "x.gguf", "size": "1GB", "engine": "llama_server", "writes_text": True}],
                       [{"job_id": "1", "model_name": _LINK, "status": "downloading", "progress": {}, "started_at": 1, "error": ""}])
    assert "GGUF file" in page._words(html) and "Stop the download of x.gguf" in html and _LINK not in page._words(html)
    source = (Path(__file__).resolve().parents[1] / "frontend/src/lib/components/workshop/InstalledModels.svelte").read_text()
    assert "isFile(model) ? [] : [{ id: 'update'" in source


def test_gg11_words_are_written_ahead_where_they_can_be(world, monkeypatch):
    _gguf(world.folder / "head.gguf", arch="qwen35", **{"qwen35.nextn_predict_layers": 1})
    _gguf(world.folder / "old.gguf")
    _gguf(world.folder / "full.gguf")
    _gguf(world.folder / "headstrong.gguf")
    for name in ("broken.gguf", "broken-draft-MTP.gguf"):
        _gguf(world.folder / name)
    held = world.backend()

    def given(name):
        """The words the server took for ``name``, each start of it."""
        return [argv[argv.index("--spec-type"):] if "--spec-type" in argv else [] for argv in world.asked()[0]
                if argv[argv.index("--alias") + 1] == name]

    for name, words in (("a.gguf", ["--spec-type", "ngram-map-k"]),
                        ("head.gguf", ["--spec-type", "ngram-map-k,draft-mtp", "--spec-draft-n-max", "3"]), ("full.gguf", []),
                        ("headstrong.gguf", [])):
        assert held.generate(name, _say("hi")).content == "w0 w1 " and given(name) == [words], name
    assert held.cost_model("head.gguf")["state_gb"] > 0 == held.cost_model("a.gguf")["state_gb"]
    # A file that cannot be loaded is not loaded twice for it, whatever its name; nor is one that was stopped, or
    # that took too long.
    starts = []
    launch = held._launch
    held._launch = lambda *a: starts.append(a[5]) or launch(*a)
    for name in ("broken.gguf", "broken-draft-MTP.gguf"):
        with pytest.raises(RuntimeError, match="failed to read the tensors"):
            held.generate(name, _say("hi"))
    assert len(starts) == 2
    _gguf(world.folder / "slow-draft-failed.gguf")
    monkeypatch.setattr(world.module, "LOAD_WITHIN_S", 0.5)
    with pytest.raises(RuntimeError, match="was not loaded within"):
        held.generate("slow-draft-failed.gguf", _say("hi"))
    assert len(starts) == 3
    monkeypatch.undo()
    # A server that knows none of it is not asked again.
    monkeypatch.setattr(world.engine, "_governor_admission", lambda *a, **k: None)
    held.generate("old.gguf", _say("hi"))
    held.generate("a.gguf", _say("hi"))
    assert given("old.gguf") == [[]] and given("a.gguf")[-1] == [] and starts[3:] == [["--spec-type", "ngram-map-k"], [], []]
    # One that knows no head still repeats what it has read, for every file.
    _gguf(world.folder / "headless-server.gguf", arch="qwen35", **{"qwen35.nextn_predict_layers": 1})
    some = world.backend()
    some.generate("headless-server.gguf", _say("hi"))
    some.generate("a.gguf", _say("hi"))
    assert given("headless-server.gguf") == given("a.gguf")[-1:] == [["--spec-type", "ngram-map-k"]]
    assert some.cost_model("headless-server.gguf")["state_gb"] == 0
    off = world.backend(ahead=False)
    off.generate("head.gguf", _say("hi"))
    assert given("head.gguf")[-1] == []


class _Lender:
    """An Ollama that says what each model is, holds some in memory, and lets go of them after a while."""

    name = "ollama"

    def __init__(self, said, held=(), after=0):
        self.said, self.held, self.after, self.asked, self.wait = said, list(held), after, [], None

    def _answer(self, what):
        self.asked.append(what)
        if self.wait is not None:
            self.wait.wait(30)

    def health_check(self):
        return True

    def model_info(self, name):
        self._answer(name)
        return SimpleNamespace(name=name, extra={"modelfile": self.said[name]}) if name in self.said else None

    def loaded_models(self):
        self._answer("held")
        if "let go" in self.asked and self.asked[self.asked.index("let go"):].count("held") > self.after:
            self.held = []
        return [SimpleNamespace(name=name) for name in self.held]

    def unload_model(self, name):
        self._answer("let go")
        return True


def _blob(tmp_path, name, **more):
    folder = tmp_path / "ollama" / "blobs"
    folder.mkdir(parents=True, exist_ok=True)
    return _gguf(folder / f"sha256-{name}", **more)


def _heard(file):
    lines = [json.loads(line) for line in (file.parent / "asked.jsonl").read_text().splitlines()]
    return [x["argv"] for x in lines if "argv" in x], [x["asked"] for x in lines if "asked" in x]


def test_gg12_a_model_of_ollamas_runs_here_when_it_is_given(world, tmp_path):
    file, bare = _blob(tmp_path, "aa"), _blob(tmp_path, "bb", template="")
    settings = ('PARAMETER temperature 1\nPARAMETER top_k 20\nPARAMETER num_ctx 1024\nPARAMETER num_predict 77\n'
                'PARAMETER stop "<|end|>"\nTEMPLATE """{{ .Prompt }}\nFROM nowhere\nPARAMETER top_k 3"""\n'
                'PARAMETER stop "\nUser:"\nSYSTEM "You are Ada.\nFrom here on, be brief.\nMessage nobody."\n'
                'LICENSE """MIT "as is"\nADAPTER none"""\n')
    lender = _Lender({"mine:latest": f"# FROM mine\nFROM {file}\n{settings}", "bare:latest": f"FROM {bare}\n",
                      "seer:latest": f"FROM {file}\nFROM {file}\n", "tuned:latest": f"FROM {file}\nADAPTER {file}\n",
                      "talks:latest": f"FROM {file}\nMESSAGE user hi\n", "out:latest": f"FROM {world.folder / 'a.gguf'}\n"},
                     held=["mine:latest"], after=2)
    held = world.backend(lent=["mine", "bare", "seer", "tuned", "talks", "out", "none"], lender=lender)
    assert set(held.files()) == {"a.gguf", "b.gguf", "mine:latest"}, "one that is not one file, or says no layout, does not run here"
    assert [m.name for m in held.list_models()] == ["a.gguf", "b.gguf"], "it is in Ollama's own list"
    assert held.model_info("mine").name == "mine" and held.capabilities("mine:latest") == ("completion", "tools", "thinking")
    assert held.context_for("mine") == 1024 and held.context_for("none") is None
    assert held.generate("mine", _say("hi"), {"top_k": 5}).content == "w0 w1 "
    assert lender.asked.count("let go") == 1 and lender.held == [], "it is loaded while Ollama still holds it"
    (argv,), (asked,) = _heard(file)
    assert [argv[argv.index(flag) + 1] for flag in ("-m", "-c", "--alias")] == [str(file), "1024", "mine"]
    assert (asked["temperature"], asked["top_k"], asked["stop"], asked["max_tokens"]) == (1, 5, ["<|end|>", "\nUser:"], 77)
    assert asked["messages"][0] == {"role": "system", "content": "You are Ada.\nFrom here on, be brief.\nMessage nobody."}
    read = world.module.read_modelfile
    for words, kept in (('Always answer "yes"', 'Always answer "yes"'), ('"never closed', '"never closed'),
                        ('""" a "b"\nc """', ' a "b"\nc '), ('""', None)):
        assert read(f"FROM {file}\nSYSTEM {words}\nPARAMETER top_k 7\n")[1] == {"top_k": 7, **({"system": kept} if kept else {})}, words
    assert "num_ctx" not in asked and "system" not in asked
    # The governor looks for a model it need not load by the very name it was asked with.
    assert [(m.name, m.context_length) for m in held.loaded_models()] == [("mine", 1024)] and held.cost_model("mine") is None
    assert held.cost_model("mine:latest")["weights_gb"] == 0.0
    held.generate("mine", [{"role": "system", "content": "Be Bob."}, *_say("hi")])
    assert _heard(file)[1][1]["messages"][0]["content"] == "Be Bob." and lender.asked.count("let go") == 1
    # The file is Ollama's: it is never deleted from here.
    said = held.delete("mine")
    assert said["success"] is False and "Ollama" in said["error"] and file.exists()
    assert held.unload_model("mine") and held.loaded_models() == []


def test_gg12c_two_names_of_one_file(world, tmp_path):
    file = _blob(tmp_path, "aa")
    lender = _Lender({"short:latest": f"FROM {file}\nPARAMETER num_ctx 1024\n", "long:latest": f"FROM {file}\nPARAMETER num_ctx 3072\n"})
    held = world.backend(lent=["short", "long"], lender=lender)
    held.generate("short", _say("hi"))
    assert held.context_for("long") == 3072 and held.cost_model("long")["weights_gb"] == 0.0, "it takes the other's place"
    held.generate("long", _say("hi"))
    assert [(m.name, m.context_length) for m in held.loaded_models()] == [("long", 3072)]
    held.generate("short", _say("hi"))
    assert [m.name for m in held.loaded_models()] == ["short"] and len(_heard(file)[0]) == 2, "enough room: not loaded again"
    assert held.unload_model("long") is False and held.unload_model("short")
    # Ollama holding the same file under a name nobody gave it lets go of it too; what is not that file stays.
    lender.said |= {"base:latest": f"FROM {file}\n", "far:latest": f"FROM {file}x\n"}
    lender.held = ["base:latest"]
    held.generate("short", _say("hi"))
    assert lender.held == [] and lender.asked.count("let go") == 1
    held.unload_all()
    lender.held = ["far:latest"]
    lender.asked.clear()
    held.generate("short", _say("hi"))
    assert lender.held == ["far:latest"] and "let go" not in lender.asked


def test_gg12e_a_model_let_go_of_stops_no_other(world, tmp_path):
    file = _blob(tmp_path, "aa")
    lender = _Lender({"mine:latest": f"FROM {file}\n"}, held=["mine:latest"], after=4)
    held = world.backend(lent=["mine"], lender=lender)
    held.generate("a.gguf", _say("hi"))
    said, first = [], held._up[0]
    one = threading.Thread(target=lambda: said.append(held.generate("mine", _say("hi")).content))
    one.start()
    _until(lambda: "held" in lender.asked)
    # The other model is served while Ollama takes its time, and let go of without a word to the one that waits.
    began = time.monotonic()
    assert held.generate("a.gguf", _say("hi")).content and time.monotonic() - began < 0.6 and held._up[0] is first
    assert held.unload_model("a.gguf") and _gone(first.pid)
    one.join(20)
    assert said == ["w0 w1 "]


def test_gg12f_where_only_pinned_files_run_ollamas_models_stay_there(world, tmp_path, monkeypatch):
    file = _blob(tmp_path, "aa")
    held = world.backend(lent=["mine"], lender=_Lender({"mine:latest": f"FROM {file}\n"}))
    assert held.model_info("mine") is not None
    monkeypatch.setattr(world.engine, "_live_mode", lambda: "bulbe")
    assert held.model_info("mine") is None
    with pytest.raises(RuntimeError, match="cannot run in this engine now"):
        held.generate("mine", _say("hi"))

    monkeypatch.setattr(world.engine, "_live_mode", lambda: "daily")
    assert held.model_info("mine") is not None
    from opti_oignon import model_provenance

    def broken(**_more):
        raise RuntimeError("no settings")

    monkeypatch.setattr(model_provenance, "enforcement_mode", broken)
    assert held.model_info("mine") is None, "what cannot be read is the strict one"


def test_gg12d_ollama_away_or_silent_holds_nothing_up(world, tmp_path, monkeypatch):
    monkeypatch.setattr(world.module, "_ANSWER_WITHIN_S", 0.3)
    monkeypatch.setattr(world.module, "_LET_GO_WITHIN_S", 1.0)
    file, shut = _blob(tmp_path, "aa"), _blob(tmp_path / "shut", "bb")
    lender = _Lender({"mine:latest": f"FROM {file}\n", "shut:latest": f"FROM {shut}\n"})
    held = world.backend(lent=["mine", "shut", "never"], lender=lender)
    shut.parent.parent.chmod(0)
    try:
        assert set(held.files()) == {"a.gguf", "b.gguf", "mine:latest"}, "a folder that may not be entered breaks the others"
    finally:
        shut.parent.parent.chmod(0o755)
    later = lambda: [held._lent_said.update({name: (0.0, said)}) for name, (_at, said) in list(held._lent_said.items())]  # noqa: E731
    # Silent: the person's own files are served without a question, and what is known of the model holds.
    lender.wait = threading.Event()
    lender.asked.clear()
    later()
    began = time.monotonic()
    assert held.generate("a.gguf", _say("hi")).content == "w0 w1 " and lender.asked == []
    assert held._file("mine") == file and held._file("mine") == file and lender.asked == ["mine:latest"]
    with pytest.raises(RuntimeError, match="Ollama does not answer"):
        held.generate("mine", _say("hi"))
    assert time.monotonic() - began < 5 and lender.asked.count("held") == 1, "one that hangs is asked once at a time"
    with pytest.raises(RuntimeError, match="Ollama does not answer"):
        held.generate("mine", _say("hi"))
    assert lender.asked.count("held") == 1, "it is asked again before it has answered"
    # A stop is heard meanwhile, by the next load.
    lender.wait.set()
    lender.wait = None
    lender.held, lender.after = ["mine:latest"], 10 ** 6
    began = time.monotonic()
    with pytest.raises(RuntimeError, match="still in Ollama's memory"):
        held.generate("mine", _say("hi"))
    with pytest.raises(world.engine.CallStoppedError):
        held._take_over("mine:latest", file, held._at("mine:latest"), lambda: True)
    # Gone from Ollama, its file with it.
    lender.said.clear()
    file.unlink()
    later()
    lender.asked.clear()
    assert held._file("mine") is None is held._file("mine") and lender.asked == ["mine:latest"], "it is asked at every step"


def test_gg12b_the_settings_choose_the_engine(world, monkeypatch, tmp_path):
    import yaml

    file = _blob(tmp_path, "aa")
    monkeypatch.setattr(world.engine, "_registry_instance", world.engine.BackendRegistry())
    path = tmp_path / "backends.yaml"
    path.write_text(yaml.safe_dump({"llama_cpp": {"model_dirs": [str(world.folder)]}, "llama_server": {
        "start": True, "binary": str(world.program), "host": f"http://127.0.0.1:{_port()}"},
        "per_model_overrides": {"mine": "llama_server", "gone:7b": "llama_server", "theirs": "ollama", "big*": "absent"}}))
    world.engine._registry_instance.register(world.engine.OllamaBackend())
    held = world.engine.init_backends_from_config(str(path))
    files, ollama = held.get("llama_server"), held.get("ollama")
    assert set(files._lent) == {"mine:latest", "gone:7b"} and files._lender is ollama
    modelfile = {"mine:latest": f"FROM {file}\n"}
    for name, value in (("health_check", lambda: True), ("loaded_models", lambda: []), ("unload_model", lambda _name: True),
                        ("model_info", lambda name: SimpleNamespace(name=name, extra={"modelfile": modelfile.get(name, "")}))):
        monkeypatch.setattr(ollama, name, value, raising=False)
    held.activate("ollama")
    for name in ("mine", "mine:latest", "mine"):
        assert held.resolve_backend(name) is files, name
    for left in ("other", "gone:7b", "bigger", "mine:7b"):
        assert held.resolve_backend(left) is ollama, left
    # It could not run at first: the engine named for it is asked again, after a while.
    modelfile["gone:7b"] = f"FROM {file}\n"
    files._lent_said.clear()
    assert held.resolve_backend("gone:7b") is ollama, "it is asked at each request"
    clock = time.monotonic
    monkeypatch.setattr(world.engine.time, "monotonic", lambda: clock() + world.engine.PASSED_OVER_S + 1)
    assert held.resolve_backend("gone:7b") is files
    # Made again as something this engine cannot run, it goes back to Ollama.
    modelfile["mine:latest"] = f"FROM {file}\nMESSAGE user hi\n"
    files._lent_said.clear()
    assert held.resolve_backend("mine") is ollama
    modelfile["mine:latest"] = f"FROM {file}\n"
    files._lent_said.clear()
    held.overrides = {"m*": "ollama", "mine": "llama_server"}
    held._route_cache.clear()
    assert held.resolve_backend("mine") is files, "a pattern wins over the name"
    # The first engine that can, in their order; a pattern reads the name with its tag.
    held.overrides = {"mine": "absent", "mine:*": "llama_server", "*": "ollama"}
    held._route_cache.clear()
    assert held.named_backend("mine") is files and held.named_backend("other") is ollama
    # Let go of where it is, not where only its name is known.
    from opti_oignon import resource_governor

    governor = resource_governor.ResourceGovernor.__new__(resource_governor.ResourceGovernor)
    asked = []
    monkeypatch.setattr(files, "unload_model", lambda name: asked.append(name) or True)
    for name, value in (("_resolve_registry", lambda: held), ("invalidate_on_evict", lambda _m: None),
                        ("_audit_eviction_async", lambda *_a: None), ("_cache_lock", threading.Lock()),
                        ("_processor_state", SimpleNamespace(ordered=set()))):
        monkeypatch.setattr(governor, name, value, raising=False)
    assert governor.evict_model("mine") and asked == ["mine"]
