"""Contracts of ``opti_oignon/spare_memory.py``: a model that runs in a process of its own never takes the machine down.

  * MM1 -- an engine is ended when the machine runs short and it is a part of why, with words that say so;
  * MM2 -- one that holds little is left alone, whoever fills the machine; and nothing is ended while there is room;
  * MM3 -- none starts where there is no room, and the engine is told how much it may take;
  * MM2b -- one low reading ends nothing, and a reading that fails ends no watch;
  * MM3b -- what was ended for want of memory is not begun again until there is more than it had;
  * MM4b -- an answer cut short that way says so;
  * MM4 -- both engines are the first the system would stop, and both are watched.

The machine's memory is a number the contracts give: none of them fills it.
"""
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_gguf_files_contracts import _say  # noqa: E402
from test_own_engine_contracts import _heard, world  # noqa: E402, F401

BUDGET_S = {
    "test_mm1_what_fills_the_machine_is_ended": 5.0,
    "test_mm2_the_others_are_left_alone": 5.0,
    "test_mm3_no_start_without_room": 5.0,
    "test_mm2b_one_reading_decides_nothing": 5.0,
    "test_mm3b_it_is_not_begun_again_at_once": 5.0,
    "test_mm4b_a_cut_answer_says_why": 5.0,
    "test_mm4_both_engines_are_held": 6.0,
}

GB = 1 << 30


@pytest.fixture
def machine(monkeypatch):
    from opti_oignon import spare_memory

    now = SimpleNamespace(free=50 * GB, kept=2 * GB, module=spare_memory)
    monkeypatch.setattr(spare_memory, "free_and_kept", lambda: (now.free, now.kept))
    return now


def _holds(size: int) -> subprocess.Popen:
    """A process that holds ``size`` bytes in a child of its own, as an engine shut in does."""
    child = f"import time; held = bytearray(b'x') * {size}; print('held', flush=True); time.sleep(20)"
    one = subprocess.Popen(["/bin/sh", "-c", '"$@" & wait', "x", "/usr/bin/python3", "-c", child], stdout=subprocess.PIPE, start_new_session=True)
    assert one.stdout.readline() == b"held\n"
    return one


def _ends(process: subprocess.Popen, within: float) -> bool:
    try:
        process.wait(within)
        return True
    except subprocess.TimeoutExpired:
        return False


def test_mm1_what_fills_the_machine_is_ended(machine, monkeypatch):
    monkeypatch.setattr(machine.module, "ITS_PART", 32 << 20)
    one, said = _holds(48 << 20), []
    try:
        assert machine.module.written_by(one.pid) >= 48 << 20
        machine.free = 3 * GB
        machine.module.watch(one, said.append)
        assert not _ends(one, 0.5) and not said, "ended where there was room"
        machine.free = 1 * GB
        assert _ends(one, 2) and len(said) == 1 and said[0] >= 48 << 20
    finally:
        subprocess.run(["/usr/bin/pkill", "-KILL", "-g", str(one.pid)], check=False)


def test_mm2_the_others_are_left_alone(machine):
    one, said = _holds(8 << 20), []
    try:
        machine.free = 1 * GB
        machine.module.watch(one, said.append)
        assert not _ends(one, 0.6) and not said
    finally:
        subprocess.run(["/usr/bin/pkill", "-KILL", "-g", str(one.pid)], check=False)
        one.wait()


def test_mm3_no_start_without_room(world, machine):  # noqa: F811
    held = world.backend()
    assert json.loads(_heard(held, "a.gguf", "see")[0])["open"]["bytes"] == 48 * GB
    machine.free = 2 * GB
    with pytest.raises(RuntimeError, match=r"b\.gguf was not started: this computer has 2\.0 GB of memory free"):
        held.generate("b.gguf", _say("go"))
    assert held.loaded_models() == [] or held.loaded_models()[0].name == "a.gguf"
    machine.free = 50 * GB
    assert held.generate("b.gguf", _say("go")).content == "w0 w1"


def test_mm4_both_engines_are_held(world, machine, monkeypatch):  # noqa: F811
    from opti_oignon import gguf_server

    monkeypatch.setattr(machine.module, "ITS_PART", 1)
    held = world.backend()
    held.generate("a.gguf", _say("go"))
    process = held._process()[0]
    group = subprocess.run(["/usr/bin/pgrep", "-g", str(process.pid)], capture_output=True, text=True, check=True).stdout.split()
    assert {Path(f"/proc/{one}/oom_score_adj").read_text().strip() for one in group} == {"900"}
    machine.free = 1 * GB
    assert _ends(process, 3)
    machine.free = 50 * GB
    time.sleep(0.15)
    assert "running out of memory" in held._reason()
    # The other engine: its own launch, with a program that only waits.
    waits = world.folder.parent / "waits"
    waits.write_text("#!/bin/sh\ncat /proc/self/oom_score_adj >&2\nsleep 20\n")
    waits.chmod(0o755)
    monkeypatch.setattr(gguf_server, "LOAD_WITHIN_S", 4.0)
    other = gguf_server.GgufServerBackend(host="http://127.0.0.1:9", model_dirs=[str(world.folder)], binary=str(waits))
    monkeypatch.setattr(gguf_server.time, "sleep", lambda s, wait=time.sleep: (setattr(machine, "free", 1 * GB) if "900" in other._said else None, wait(s)))
    with pytest.raises(RuntimeError, match="running out of memory"):
        other._launch(world.folder / "a.gguf", 4096, 0, other._at("a.gguf"), None, [], "a.gguf")
    machine.free = 2 * GB
    with pytest.raises(RuntimeError, match="was not started"):
        other._launch(world.folder / "a.gguf", 4096, 0, other._at("a.gguf"), None, [], "a.gguf")


def test_mm2b_one_reading_decides_nothing(machine, monkeypatch):
    monkeypatch.setattr(machine.module, "ITS_PART", 1 << 20)
    one, said = _holds(8 << 20), []
    # A dip, a reading that fails, then a machine that does run short.
    read = iter([(2 * GB - 1, 2 * GB), (2 * GB - 1, 2 * GB), (3 * GB, 2 * GB), None, (3 * GB, 2 * GB)])
    monkeypatch.setattr(machine.module, "free_and_kept", lambda: next(read, (machine.free, machine.kept)))
    try:
        machine.module.watch(one, said.append)
        assert not _ends(one, 1.5) and not said
        machine.free = 1 * GB + 1
        assert _ends(one, 3) and len(said) == 1
    finally:
        subprocess.run(["/usr/bin/pkill", "-KILL", "-g", str(one.pid)], check=False)


def test_mm3b_it_is_not_begun_again_at_once(world, machine):  # noqa: F811
    held = world.backend()
    held.generate("a.gguf", _say("go"))
    path, context = held._process()[1:3]
    held._ran_short(path, context, 5 * GB)
    held.unload_all()
    machine.free = 6 * GB
    with pytest.raises(RuntimeError, match=r"it held 5\.0 GB when it was last ended"):
        held.generate("a.gguf", _say("go"))
    assert held.generate("b.gguf", _say("go")).content == "w0 w1"
    machine.free = 8 * GB
    assert held.generate("a.gguf", _say("go")).content == "w0 w1"


def test_mm4b_a_cut_answer_says_why(world, monkeypatch):  # noqa: F811
    from opti_oignon import gguf_server

    other = gguf_server.GgufServerBackend(host="http://127.0.0.1:9", model_dirs=[str(world.folder)])

    def cut(*_):
        yield {"message": {"content": "a"}}
        if short:
            other._ran_short(world.folder / "a.gguf", 4096, GB)
        raise ConnectionResetError("reset")

    monkeypatch.setattr(other, "_streamed", cut)
    short = False
    with pytest.raises(ConnectionResetError):
        list(other._pieces({}, 1.0, {}))
    short = True
    with pytest.raises(RuntimeError, match="The answer stopped: this computer was running out of memory"):
        list(other._pieces({}, 1.0, {}))
