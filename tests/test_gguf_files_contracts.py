"""Contracts of the GGUF files of this machine: each a model like any other, run by a llama-server the app starts.

  * GG1 -- the files of the model directories are the models, by name: not the later parts of one, a projector, nor a
    link out of the directory; what a file does is read from the file;
  * GG2 -- the first request starts the server on the file, the next ones use it, another file or a longer context
    starts it again; its address answers this app alone; nothing is left of it once stopped;
  * GG3 -- the server ends with the process that started it, killed or not, and leaves the memory when idle;
  * GG4 -- a file that cannot be loaded says why, and a stop ends a load;
  * GG5 -- an answer is read as it is written: its calls whole, its thinking apart, the turn's choice of thinking and
    its stop heard; the messages have the shape and the order the server takes;
  * GG6 -- a server someone else started is used as it is, never stopped nor replaced;
  * GG7 -- a link to a file is downloaded with its progress, refused without room, cancelled whole; a file is deleted
    out of memory first;
  * GG8 -- a file is listed beside the engine's models, may be chosen, and runs in the server rather than in process;
  * GG10 -- in Bulbe an address off this machine is asked nothing, and in any mode no server is started for one;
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
    "test_gg7d_a_download_cut_short_is_no_file": 2.0,
    "test_gg5_an_answer_read_as_it_is_written": 2.0,
    "test_gg5b_the_messages_the_server_takes": 2.0,
    "test_gg6_someone_elses_server_is_left_alone": 2.0,
    "test_gg7_a_link_is_downloaded": 2.0,
    "test_gg7b_a_download_is_cancelled_whole": 2.0,
    "test_gg7c_a_file_is_deleted_out_of_memory_first": 2.0,
    "test_gg8_a_file_is_a_model_like_any_other": 2.0,
    "test_gg8b_the_configuration_starts_it": 2.0,
    "test_gg10_nothing_leaves_the_machine": 2.0,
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
    print("load_model: failed to read the tensors", file=sys.stderr); sys.exit(1)
if "slow" in model:
    time.sleep(30)
key = os.environ.get("LLAMA_API_KEY")
log = open(os.path.join(os.path.dirname(model), "asked.jsonl"), "a", buffering=1)
log.write(json.dumps({"argv": given[1:], "pid": os.getpid()}) + "\n")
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
